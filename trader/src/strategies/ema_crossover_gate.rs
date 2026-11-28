use crate::broker::Bar;
use crate::strategies::PositionSide;
use crate::strategies::ema_cross::ema_series;
use serde::{Deserialize, Serialize};

/// Optional EMA direction/relative-position filter for EMA or HMA trigger crosses.
///
/// It does not create entries or alter protection for an open position. The
/// trigger pair must be wholly above/below the gate pair, as in the Pine gate.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct EmaCrossoverGateConfig {
    pub enabled: bool,
    pub fast_length: usize,
    pub slow_length: usize,
    /// Swap which execution side is permitted by the gate. EMA state and
    /// trigger-vs-gate relative-position checks remain unchanged.
    pub inverted: bool,
    /// Only enter on execution crosses while flat. Crosses during an open
    /// position are ignored so TP, SL, or trailing protection exits it.
    pub flat_only_entries: bool,
    /// Close an existing position on an opposite execution cross rejected by
    /// the directional/relative-position gate, matching the optional Pine
    /// `exitOnBlockedCross` behavior.
    pub exit_on_blocked_cross: bool,
}

impl Default for EmaCrossoverGateConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            fast_length: 50,
            slow_length: 200,
            inverted: false,
            // Pine's pyramiding=0 entry logic reverses on an allowed opposite
            // cross, so flat-only is an opt-in extension rather than default.
            flat_only_entries: false,
            exit_on_blocked_cross: false,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EmaCrossoverGateEvaluation {
    pub ready: bool,
    pub fast_ema: Option<f64>,
    pub slow_ema: Option<f64>,
    pub bullish: bool,
    pub bearish: bool,
}

impl EmaCrossoverGateConfig {
    pub fn warmup_bars(&self) -> usize {
        self.fast_length.max(self.slow_length).max(2) + 1
    }

    pub fn evaluate(&self, bars: &[Bar]) -> EmaCrossoverGateEvaluation {
        if !self.enabled || self.fast_length == 0 || self.slow_length == 0 {
            return EmaCrossoverGateEvaluation::default();
        }
        let Some(last_bar) = bars.last() else {
            return EmaCrossoverGateEvaluation::default();
        };
        if bars.len() < self.warmup_bars() {
            return EmaCrossoverGateEvaluation::default();
        }

        let closes: Vec<f64> = bars.iter().map(|bar| bar.close).collect();
        let fast = ema_series(&closes, self.fast_length).last().copied();
        let slow = ema_series(&closes, self.slow_length).last().copied();
        let (Some(fast_ema), Some(slow_ema)) = (fast, slow) else {
            return EmaCrossoverGateEvaluation::default();
        };
        if !last_bar.close.is_finite() || !fast_ema.is_finite() || !slow_ema.is_finite() {
            return EmaCrossoverGateEvaluation::default();
        }
        EmaCrossoverGateEvaluation {
            ready: fast_ema != slow_ema,
            fast_ema: Some(fast_ema),
            slow_ema: Some(slow_ema),
            bullish: fast_ema > slow_ema,
            bearish: fast_ema < slow_ema,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.enabled && (self.fast_length == 0 || self.slow_length == 0) {
            return Err(
                "directional EMA gate fast_length and slow_length must be greater than zero"
                    .to_string(),
            );
        }
        if self.enabled && self.fast_length >= self.slow_length {
            return Err(
                "directional EMA gate fast_length must be less than slow_length".to_string(),
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmaGateFilterResult {
    pub buy: bool,
    pub sell: bool,
    pub exit_position: bool,
    pub hold_reason: Option<&'static str>,
}

/// Apply the gate to already-oriented execution cross signals. `buy` and
/// `sell` must reflect the execution strategy's inversion setting first.
/// The trigger pair is the EMA/HMA pair which produced the crossover.
pub fn filter_position_entry_signals(
    config: &EmaCrossoverGateConfig,
    gate: EmaCrossoverGateEvaluation,
    buy: bool,
    sell: bool,
    current_side: Option<PositionSide>,
    trigger_fast: Option<f64>,
    trigger_slow: Option<f64>,
) -> EmaGateFilterResult {
    if !config.enabled {
        return EmaGateFilterResult {
            buy,
            sell,
            exit_position: false,
            hold_reason: None,
        };
    }

    let gate_fast = gate.fast_ema.filter(|value| value.is_finite());
    let gate_slow = gate.slow_ema.filter(|value| value.is_finite());
    let trigger_fast = trigger_fast.filter(|value| value.is_finite());
    let trigger_slow = trigger_slow.filter(|value| value.is_finite());
    let geometry = gate_fast.zip(gate_slow).zip(trigger_fast.zip(trigger_slow));
    let (mut allow_long, mut allow_short) = if gate.ready {
        if let Some(((gate_fast, gate_slow), (trigger_fast, trigger_slow))) = geometry {
            let gate_top = gate_fast.max(gate_slow);
            let gate_bottom = gate_fast.min(gate_slow);
            (
                gate.bullish && trigger_fast.min(trigger_slow) > gate_top,
                gate.bearish && trigger_fast.max(trigger_slow) < gate_bottom,
            )
        } else {
            (false, false)
        }
    } else {
        (false, false)
    };
    if config.inverted {
        std::mem::swap(&mut allow_long, &mut allow_short);
    }

    let blocked_buy = buy && !allow_long;
    let blocked_sell = sell && !allow_short;
    let exit_position = config.exit_on_blocked_cross
        && matches!(
            (current_side, blocked_buy, blocked_sell),
            (Some(PositionSide::Long), _, true) | (Some(PositionSide::Short), true, _)
        );
    if exit_position {
        return EmaGateFilterResult {
            buy: false,
            sell: false,
            exit_position: true,
            hold_reason: Some("directional_ema_gate_exit_on_blocked_cross"),
        };
    }

    let hold_reason = if !gate.ready {
        Some("directional_ema_gate_warming_up")
    } else if geometry.is_none() {
        Some("directional_ema_gate_unresolved")
    } else {
        blocked_buy
            .then_some("directional_ema_gate_blocks_long")
            .or_else(|| blocked_sell.then_some("directional_ema_gate_blocks_short"))
    };

    let buy = buy && allow_long;
    let sell = sell && allow_short;

    if config.flat_only_entries && current_side.is_some() && (buy || sell) {
        EmaGateFilterResult {
            buy: false,
            sell: false,
            exit_position: false,
            hold_reason: Some("directional_ema_gate_ignores_cross_while_position_open"),
        }
    } else {
        EmaGateFilterResult {
            buy,
            sell,
            exit_position: false,
            hold_reason,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bar(ts: i64, close: f64) -> Bar {
        Bar {
            ts_ns: ts,
            open: close,
            high: close,
            low: close,
            close,
            volume: Some(1.0),
        }
    }

    fn bullish_gate() -> EmaCrossoverGateEvaluation {
        EmaCrossoverGateEvaluation {
            ready: true,
            fast_ema: Some(12.0),
            slow_ema: Some(10.0),
            bullish: true,
            ..EmaCrossoverGateEvaluation::default()
        }
    }

    fn bearish_gate() -> EmaCrossoverGateEvaluation {
        EmaCrossoverGateEvaluation {
            ready: true,
            fast_ema: Some(10.0),
            slow_ema: Some(12.0),
            bearish: true,
            ..EmaCrossoverGateEvaluation::default()
        }
    }

    #[test]
    fn bullish_gate_allows_only_long_entries() {
        let config = EmaCrossoverGateConfig {
            enabled: true,
            fast_length: 2,
            slow_length: 3,
            ..EmaCrossoverGateConfig::default()
        };
        let bars = [bar(1, 10.0), bar(2, 11.0), bar(3, 12.0), bar(4, 13.0)];
        let gate = config.evaluate(&bars);
        assert!(gate.ready && gate.bullish);
        assert_eq!(
            filter_position_entry_signals(&config, gate, true, false, None, Some(14.0), Some(13.0)),
            EmaGateFilterResult {
                buy: true,
                sell: false,
                exit_position: false,
                hold_reason: None,
            }
        );
        assert_eq!(
            filter_position_entry_signals(&config, gate, false, true, None, Some(14.0), Some(13.0)),
            EmaGateFilterResult {
                buy: false,
                sell: false,
                exit_position: false,
                hold_reason: Some("directional_ema_gate_blocks_short"),
            }
        );
    }

    #[test]
    fn bearish_gate_allows_only_short_entries_and_inversion_is_applied_before_filtering() {
        let config = EmaCrossoverGateConfig {
            enabled: true,
            fast_length: 2,
            slow_length: 3,
            ..EmaCrossoverGateConfig::default()
        };
        let bars = [bar(1, 13.0), bar(2, 12.0), bar(3, 11.0), bar(4, 10.0)];
        let gate = config.evaluate(&bars);
        assert!(gate.ready && gate.bearish);
        // A raw buy cross on an inverted execution strategy is an effective
        // short, and the bearish gate permits that effective direction.
        assert_eq!(
            filter_position_entry_signals(&config, gate, false, true, None, Some(8.0), Some(9.0)),
            EmaGateFilterResult {
                buy: false,
                sell: true,
                exit_position: false,
                hold_reason: None,
            }
        );
        assert_eq!(
            filter_position_entry_signals(&config, gate, true, false, None, Some(8.0), Some(9.0)),
            EmaGateFilterResult {
                buy: false,
                sell: false,
                exit_position: false,
                hold_reason: Some("directional_ema_gate_blocks_long"),
            }
        );
    }

    #[test]
    fn inverted_gate_swaps_the_permitted_execution_side_without_changing_geometry() {
        let config = EmaCrossoverGateConfig {
            enabled: true,
            ..EmaCrossoverGateConfig::default()
        };

        let normal = filter_position_entry_signals(
            &config,
            bullish_gate(),
            true,
            false,
            None,
            Some(14.0),
            Some(13.0),
        );
        assert!(normal.buy);
        assert!(!normal.sell);

        let inverted_config = EmaCrossoverGateConfig {
            inverted: true,
            ..config
        };
        let inverted = filter_position_entry_signals(
            &inverted_config,
            bullish_gate(),
            false,
            true,
            None,
            Some(14.0),
            Some(13.0),
        );
        assert!(!inverted.buy);
        assert!(inverted.sell);
        assert_eq!(inverted.hold_reason, None);

        let inverted_short_setup = filter_position_entry_signals(
            &inverted_config,
            bearish_gate(),
            true,
            false,
            None,
            Some(8.0),
            Some(9.0),
        );
        assert!(inverted_short_setup.buy);
        assert!(!inverted_short_setup.sell);
    }

    #[test]
    fn missing_inversion_field_defaults_off_for_saved_configs() {
        let config: EmaCrossoverGateConfig = serde_json::from_value(serde_json::json!({
            "enabled": true,
            "fast_length": 10,
            "slow_length": 30
        }))
        .unwrap();
        assert!(!config.inverted);
    }

    #[test]
    fn trigger_pair_must_be_entirely_beyond_the_gate_pair() {
        let config = EmaCrossoverGateConfig {
            enabled: true,
            ..EmaCrossoverGateConfig::default()
        };
        let straddling = filter_position_entry_signals(
            &config,
            bullish_gate(),
            true,
            false,
            None,
            Some(11.0),
            Some(13.0),
        );
        assert!(!straddling.buy);
        assert_eq!(
            straddling.hold_reason,
            Some("directional_ema_gate_blocks_long")
        );

        let below_upper_gate = filter_position_entry_signals(
            &config,
            bullish_gate(),
            true,
            false,
            None,
            Some(11.0),
            Some(11.5),
        );
        assert!(!below_upper_gate.buy);

        let touching_gate_edge = filter_position_entry_signals(
            &config,
            bullish_gate(),
            true,
            false,
            None,
            Some(12.0),
            Some(13.0),
        );
        assert!(!touching_gate_edge.buy, "Pine uses strict >, not >=");
    }

    #[test]
    fn gate_blocks_entries_until_both_ema_periods_are_warm() {
        let config = EmaCrossoverGateConfig {
            enabled: true,
            fast_length: 2,
            slow_length: 3,
            ..EmaCrossoverGateConfig::default()
        };
        let bars = [bar(1, 10.0), bar(2, 11.0), bar(3, 12.0)];
        let gate = config.evaluate(&bars);
        assert!(!gate.ready);
        assert_eq!(
            filter_position_entry_signals(&config, gate, true, false, None, Some(14.0), Some(13.0)),
            EmaGateFilterResult {
                buy: false,
                sell: false,
                exit_position: false,
                hold_reason: Some("directional_ema_gate_warming_up"),
            }
        );
    }

    #[test]
    fn flat_only_mode_ignores_crosses_in_position_but_allows_entries_when_flat() {
        let config = EmaCrossoverGateConfig {
            enabled: true,
            flat_only_entries: true,
            ..EmaCrossoverGateConfig::default()
        };
        assert_eq!(
            filter_position_entry_signals(
                &config,
                bullish_gate(),
                true,
                false,
                Some(PositionSide::Long),
                Some(14.0),
                Some(13.0),
            ),
            EmaGateFilterResult {
                buy: false,
                sell: false,
                exit_position: false,
                hold_reason: Some("directional_ema_gate_ignores_cross_while_position_open"),
            }
        );
        assert_eq!(
            filter_position_entry_signals(
                &config,
                bullish_gate(),
                true,
                false,
                None,
                Some(14.0),
                Some(13.0),
            )
            .buy,
            true
        );
    }

    #[test]
    fn optional_blocked_opposite_cross_exits_only_the_open_position() {
        let config = EmaCrossoverGateConfig {
            enabled: true,
            exit_on_blocked_cross: true,
            ..EmaCrossoverGateConfig::default()
        };
        assert_eq!(
            filter_position_entry_signals(
                &config,
                bullish_gate(),
                false,
                true,
                Some(PositionSide::Long),
                Some(14.0),
                Some(13.0),
            ),
            EmaGateFilterResult {
                buy: false,
                sell: false,
                exit_position: true,
                hold_reason: Some("directional_ema_gate_exit_on_blocked_cross"),
            }
        );
        assert!(
            filter_position_entry_signals(
                &config,
                bearish_gate(),
                true,
                false,
                Some(PositionSide::Short),
                Some(8.0),
                Some(9.0),
            )
            .exit_position
        );
        assert!(
            !filter_position_entry_signals(
                &config,
                bullish_gate(),
                false,
                true,
                None,
                Some(14.0),
                Some(13.0),
            )
            .exit_position
        );
    }
}
