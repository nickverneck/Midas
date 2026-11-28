//! Causal, replay-only minute regime context for range-bar research.
//!
//! Minute timestamps are bucket starts. A context becomes observable at
//! `ts_ns + 60s`; callers must use `context_before_decision`, which excludes
//! equal-time completions. Only observed one-minute bars are included: missing
//! minutes do not create synthetic rows or reset Wilder indicators. ADX(14)
//! uses the same Wilder smoothing and seed schedule as the shared strategy
//! implementation, with one replay-specific convention: when smoothed TR is
//! valid but the sum of +DI and -DI is at or below epsilon, DX is defined as
//! zero. This lets a flat initial tape seed ADX and later directional movement
//! update it instead of leaving the series undefined forever.

use crate::broker::Bar;

const MINUTE_NS: i64 = 60_000_000_000;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MinuteRegimeContext {
    pub(crate) completion_ns: i64,
    pub(crate) atr100: Option<f64>,
    pub(crate) previous_atr100: Option<f64>,
    pub(crate) adx14: Option<f64>,
    pub(crate) previous_adx14: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RegimeMode {
    /// A closed gate suppresses only this signal's entry/reversal.
    #[default]
    Permission,
    /// Rising preserves direction; falling swaps buy and sell.
    Orientation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SlopeDirection {
    Rising,
    Falling,
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize, Default)]
#[serde(tag = "indicator", rename_all = "snake_case")]
pub(crate) enum RegimeGate {
    #[default]
    Off,
    Atr100Slope {
        permission: SlopeDirection,
    },
    Adx14Slope {
        permission: SlopeDirection,
        minimum: Option<f64>,
    },
    /// Permit entries only at/above this ADX level; direction is unchanged.
    Adx14Level {
        minimum: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize, Default)]
#[serde(default)]
pub(crate) struct ReplayRegimeSweepConfig {
    pub(crate) enabled: bool,
    pub(crate) mode: RegimeMode,
    pub(crate) gate: RegimeGate,
}

/// Validate numeric thresholds on a resolved regime gate, independently of
/// whether the gate is currently enabled. Sweep overrides are deserialized
/// after the base spec is validated, so callers must validate each resolved
/// gate as well.
pub(crate) fn validate_regime_gate(gate: RegimeGate) -> anyhow::Result<()> {
    match gate {
        RegimeGate::Adx14Level { minimum } if !minimum.is_finite() || minimum < 0.0 => {
            anyhow::bail!("ADX14 level minimum must be finite and nonnegative");
        }
        RegimeGate::Adx14Slope {
            minimum: Some(minimum),
            ..
        } if !minimum.is_finite() || minimum < 0.0 => {
            anyhow::bail!("ADX14 slope minimum must be finite and nonnegative");
        }
        _ => {}
    }
    Ok(())
}

/// Build ATR(100) and ADX(14) on observed minute bars only. Missing minutes do
/// not create synthetic OHLC bars or reset the series; the next observed bar
/// uses the previous observed close, matching chart-bar Wilder calculations.
pub(crate) fn build_minute_regime_contexts(bars: &[Bar]) -> Vec<MinuteRegimeContext> {
    // Raw parquet streams are expected to be ordered, but sorting here makes
    // the context schedule deterministic if an upstream cache concatenates
    // files out of order. Stable ordering preserves timestamp ties.
    let mut sorted = bars.to_vec();
    sorted.sort_by_key(|bar| bar.ts_ns);
    let bars = sorted.as_slice();
    let atr = atr_wilder(bars, 100);
    let adx = adx_wilder(bars, 14);
    (0..bars.len())
        .map(|index| MinuteRegimeContext {
            completion_ns: bars[index].ts_ns.saturating_add(MINUTE_NS),
            atr100: atr[index],
            previous_atr100: index.checked_sub(1).and_then(|i| atr[i]),
            adx14: adx.get(index).copied().filter(|v| v.is_finite()),
            previous_adx14: index
                .checked_sub(1)
                .and_then(|i| adx.get(i).copied())
                .filter(|v| v.is_finite()),
        })
        .collect()
}

/// Return the latest completed context strictly before a strategy decision.
/// `partition_point` intentionally leaves ties on the prior context.
pub(crate) fn context_before_decision(
    contexts: &[MinuteRegimeContext],
    decision_ns: i64,
) -> Option<&MinuteRegimeContext> {
    let index = contexts.partition_point(|context| context.completion_ns < decision_ns);
    index.checked_sub(1).map(|index| &contexts[index])
}

/// Require the selected indicator to be warmed at the start of evaluation.
/// This prevents a short dataset-view pre-roll from silently suppressing the
/// early evaluation signals while appearing to run a valid regime-gated sweep.
pub(crate) fn validate_regime_warmup(
    contexts: &[MinuteRegimeContext],
    evaluation_start_ns: i64,
    gate: RegimeGate,
) -> anyhow::Result<()> {
    let context = context_before_decision(contexts, evaluation_start_ns);
    let warmed = match gate {
        RegimeGate::Off => true,
        RegimeGate::Atr100Slope { .. } => context
            .and_then(|context| context.atr100.zip(context.previous_atr100))
            .is_some(),
        RegimeGate::Adx14Slope { .. } => context
            .and_then(|context| context.adx14.zip(context.previous_adx14))
            .is_some(),
        RegimeGate::Adx14Level { .. } => context.and_then(|context| context.adx14).is_some(),
    };
    let requirement = match gate {
        RegimeGate::Off => "no regime history",
        RegimeGate::Atr100Slope { .. } => {
            "at least 101 observed one-minute bars before evaluation for ATR100 slope"
        }
        RegimeGate::Adx14Slope { .. } => {
            "sufficient observed one-minute bars before evaluation for ADX14 slope (current and prior values)"
        }
        RegimeGate::Adx14Level { .. } => {
            "sufficient observed one-minute bars before evaluation for ADX14 level"
        }
    };
    anyhow::ensure!(
        warmed,
        "replay regime gate is not warmed at evaluation start; provide {requirement}"
    );
    Ok(())
}

/// Filter/transform one signal. Call only at the entry/reversal decision;
/// protection and session-exit handling remain in their normal replay path.
/// A suppressed signal is consumed here and must not be queued for later.
pub(crate) fn gate_entry_signal(
    buy: bool,
    sell: bool,
    gate: RegimeGate,
    mode: RegimeMode,
    context: Option<&MinuteRegimeContext>,
) -> (bool, bool) {
    if gate == RegimeGate::Off {
        return (buy, sell);
    }
    let Some(context) = context else {
        return (false, false);
    };
    if let RegimeGate::Adx14Level { minimum } = gate {
        return if context.adx14.is_some_and(|value| value >= minimum) {
            (buy, sell)
        } else {
            (false, false)
        };
    }
    let (slope, strength, minimum, permission) = match gate {
        RegimeGate::Off => unreachable!(),
        RegimeGate::Atr100Slope { permission } => (
            context.atr100.zip(context.previous_atr100),
            None,
            None,
            permission,
        ),
        RegimeGate::Adx14Slope {
            permission,
            minimum,
        } => (
            context.adx14.zip(context.previous_adx14),
            context.adx14,
            minimum,
            permission,
        ),
        RegimeGate::Adx14Level { .. } => unreachable!("handled as a level-only gate above"),
    };
    let Some((current, previous)) = slope else {
        return (false, false);
    };
    if minimum.is_some_and(|threshold| strength.is_none_or(|value| value < threshold)) {
        return (false, false);
    }
    let is_rising = current > previous;
    let is_falling = current < previous;
    match mode {
        RegimeMode::Permission => {
            let open = match permission {
                SlopeDirection::Rising => is_rising,
                SlopeDirection::Falling => is_falling,
            };
            if open { (buy, sell) } else { (false, false) }
        }
        RegimeMode::Orientation => {
            if is_rising {
                (buy, sell)
            } else if is_falling {
                (sell, buy)
            } else {
                (false, false)
            }
        }
    }
}

fn atr_wilder(bars: &[Bar], period: usize) -> Vec<Option<f64>> {
    let period = period.max(1);
    let mut result = vec![None; bars.len()];
    if bars.len() < period {
        return result;
    }
    let true_ranges = (0..bars.len())
        .map(|index| {
            let bar = &bars[index];
            if ![bar.high, bar.low, bar.close]
                .iter()
                .all(|value| value.is_finite())
            {
                return None;
            }
            let tr = if index == 0 {
                (bar.high - bar.low).abs()
            } else {
                let previous_close = bars[index - 1].close;
                if !previous_close.is_finite() {
                    return None;
                }
                (bar.high - bar.low)
                    .abs()
                    .max((bar.high - previous_close).abs())
                    .max((bar.low - previous_close).abs())
            };
            tr.is_finite().then_some(tr)
        })
        .collect::<Vec<_>>();
    let Some(seed) = true_ranges
        .iter()
        .take(period)
        .copied()
        .collect::<Option<Vec<_>>>()
    else {
        return result;
    };
    let mut value = seed.iter().sum::<f64>() / period as f64;
    result[period - 1] = Some(value);
    for index in period..bars.len() {
        let Some(tr) = true_ranges[index] else {
            value = f64::NAN;
            continue;
        };
        if !value.is_finite() {
            // Restart after invalid data rather than silently bridging it.
            let Some(window) = true_ranges[index + 1 - period..=index]
                .iter()
                .copied()
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            value = window.iter().sum::<f64>() / period as f64;
        } else {
            value = (value * (period - 1) as f64 + tr) / period as f64;
        }
        result[index] = Some(value);
    }
    result
}

/// Replay-local Wilder ADX. The smoothing and seed indices match the shared
/// ADX series, but a valid zero-direction observation contributes DX=0.0
/// rather than NaN, so flat/quiet observed bars cannot permanently poison the
/// initial ADX seed window.
fn adx_wilder(bars: &[Bar], period: usize) -> Vec<f64> {
    let period = period.max(1);
    let len = bars.len();
    let mut tr = vec![f64::NAN; len];
    let mut plus_dm = vec![f64::NAN; len];
    let mut minus_dm = vec![f64::NAN; len];
    for index in 0..len {
        let bar = &bars[index];
        if index == 0 {
            if [bar.high, bar.low].iter().all(|value| value.is_finite()) {
                tr[index] = (bar.high - bar.low).abs();
                plus_dm[index] = 0.0;
                minus_dm[index] = 0.0;
            }
            continue;
        }
        let previous = &bars[index - 1];
        if [
            bar.high,
            bar.low,
            bar.close,
            previous.high,
            previous.low,
            previous.close,
        ]
        .iter()
        .all(|value| value.is_finite())
        {
            tr[index] = (bar.high - bar.low)
                .abs()
                .max((bar.high - previous.close).abs())
                .max((bar.low - previous.close).abs());
            let up_move = bar.high - previous.high;
            let down_move = previous.low - bar.low;
            plus_dm[index] = if up_move > down_move && up_move > 0.0 {
                up_move
            } else {
                0.0
            };
            minus_dm[index] = if down_move > up_move && down_move > 0.0 {
                down_move
            } else {
                0.0
            };
        }
    }

    let mut smooth_tr = vec![f64::NAN; len];
    let mut smooth_plus = vec![f64::NAN; len];
    let mut smooth_minus = vec![f64::NAN; len];
    if len >= period {
        for (source, output) in [
            (&tr, &mut smooth_tr),
            (&plus_dm, &mut smooth_plus),
            (&minus_dm, &mut smooth_minus),
        ] {
            let seed = &source[..period];
            if seed.iter().all(|value| value.is_finite()) {
                output[period - 1] = seed.iter().sum::<f64>();
            }
        }
        for index in period..len {
            if smooth_tr[index - 1].is_finite() && tr[index].is_finite() {
                smooth_tr[index] =
                    smooth_tr[index - 1] - smooth_tr[index - 1] / period as f64 + tr[index];
            }
            if smooth_plus[index - 1].is_finite() && plus_dm[index].is_finite() {
                smooth_plus[index] = smooth_plus[index - 1]
                    - smooth_plus[index - 1] / period as f64
                    + plus_dm[index];
            }
            if smooth_minus[index - 1].is_finite() && minus_dm[index].is_finite() {
                smooth_minus[index] = smooth_minus[index - 1]
                    - smooth_minus[index - 1] / period as f64
                    + minus_dm[index];
            }
        }
    }

    let mut dx = vec![f64::NAN; len];
    for index in 0..len {
        let (true_range, plus, minus) = (smooth_tr[index], smooth_plus[index], smooth_minus[index]);
        if true_range.is_finite() && true_range >= 0.0 && plus.is_finite() && minus.is_finite() {
            if true_range <= f64::EPSILON {
                // A genuinely motionless but valid bar has no directional
                // movement. Define its DX as zero so a flat opening cannot
                // poison ADX's initial seed window forever.
                dx[index] = 0.0;
            } else {
                let plus_di = 100.0 * plus / true_range;
                let minus_di = 100.0 * minus / true_range;
                let denominator = plus_di + minus_di;
                dx[index] = if denominator > f64::EPSILON {
                    100.0 * (plus_di - minus_di).abs() / denominator
                } else {
                    0.0
                };
            }
        }
    }

    let mut adx = vec![f64::NAN; len];
    let seed_start = period.saturating_sub(1);
    let seed_end = seed_start.saturating_add(period);
    if seed_end <= len {
        let seed = &dx[seed_start..seed_end];
        if seed.iter().all(|value| value.is_finite()) {
            adx[seed_end - 1] = seed.iter().sum::<f64>() / period as f64;
            for index in seed_end..len {
                if adx[index - 1].is_finite() && dx[index].is_finite() {
                    adx[index] =
                        (adx[index - 1] * (period as f64 - 1.0) + dx[index]) / period as f64;
                }
            }
        }
    }
    adx
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bars(count: usize) -> Vec<Bar> {
        (0..count)
            .map(|i| {
                let close = 100.0 + (i as f64 * 0.37).sin() * 3.0 + i as f64 * 0.02;
                Bar {
                    ts_ns: i as i64 * MINUTE_NS,
                    open: close - 0.1,
                    high: close + 1.0,
                    low: close - 1.0,
                    close,
                    volume: None,
                }
            })
            .collect()
    }

    #[test]
    fn atr100_gate_requires_warmed_pre_evaluation_context() {
        let gate = RegimeGate::Atr100Slope {
            permission: SlopeDirection::Rising,
        };
        let short = build_minute_regime_contexts(&bars(100));
        assert!(validate_regime_warmup(&short, 101 * MINUTE_NS, gate).is_err());

        let warmed = build_minute_regime_contexts(&bars(101));
        assert!(validate_regime_warmup(&warmed, 102 * MINUTE_NS, gate).is_ok());
    }

    #[test]
    fn adx_level_gate_warms_without_a_prior_slope_value() {
        let gate = RegimeGate::Adx14Level { minimum: 20.0 };
        let contexts = build_minute_regime_contexts(&bars(27));
        assert!(validate_regime_warmup(&contexts, 27 * MINUTE_NS + 1, gate).is_ok());
        let too_short = build_minute_regime_contexts(&bars(26));
        assert!(validate_regime_warmup(&too_short, 26 * MINUTE_NS + 1, gate).is_err());
    }

    #[test]
    fn context_is_strictly_causal_and_ties_use_prior_minute() {
        let contexts = build_minute_regime_contexts(&bars(4));
        assert_eq!(context_before_decision(&contexts, MINUTE_NS), None);
        assert_eq!(
            context_before_decision(&contexts, MINUTE_NS + 1)
                .unwrap()
                .completion_ns,
            MINUTE_NS
        );
        assert_eq!(
            context_before_decision(&contexts, 2 * MINUTE_NS)
                .unwrap()
                .completion_ns,
            MINUTE_NS
        );
    }

    #[test]
    fn missing_minutes_do_not_create_rows_or_reset_indicator_sequence() {
        let continuous = build_minute_regime_contexts(&bars(105));
        let mut data = bars(105);
        data[104].ts_ns += MINUTE_NS;
        let contexts = build_minute_regime_contexts(&data);
        assert_eq!(contexts.len(), data.len());
        assert!(contexts[99].atr100.is_some());
        assert!(contexts[104].atr100.is_some());
        assert!(contexts[104].adx14.is_some());
        assert_eq!(contexts[104].atr100, continuous[104].atr100);
        assert_eq!(contexts[104].adx14, continuous[104].adx14);
        assert_eq!(contexts[104].completion_ns, data[104].ts_ns + MINUTE_NS);
    }

    #[test]
    fn minute_gap_keeps_observed_rows_and_uses_prior_observed_close_for_true_range() {
        let mut data = (0..101)
            .map(|index| Bar {
                ts_ns: index as i64 * MINUTE_NS,
                open: 100.0,
                high: 101.0,
                low: 99.0,
                close: 100.0,
                volume: None,
            })
            .collect::<Vec<_>>();
        data[100].ts_ns = 110 * MINUTE_NS;
        data[100].high = 106.0;
        data[100].low = 104.0;
        data[100].close = 105.0;

        let contexts = build_minute_regime_contexts(&data);
        assert_eq!(
            contexts.len(),
            101,
            "missing minutes must not be synthesized"
        );
        assert_eq!(contexts[100].completion_ns, 111 * MINUTE_NS);
        // The 10-minute gap does not reset the series. TR is max(2, 6, 4)=6
        // using the prior observed close (100), so Wilder ATR is 2.04.
        assert!((contexts[100].atr100.unwrap() - 2.04).abs() < 1e-12);
    }

    #[test]
    fn flat_then_trending_tape_warms_adx_level_and_slope_context() {
        let period = 14;
        let mut data = (0..80)
            .map(|index| Bar {
                ts_ns: index as i64 * MINUTE_NS,
                open: 100.0,
                high: 101.0,
                low: 99.0,
                close: 100.0,
                volume: None,
            })
            .collect::<Vec<_>>();
        for index in 80..160 {
            let close = 100.0 + (index - 79) as f64;
            data.push(Bar {
                ts_ns: index as i64 * MINUTE_NS,
                open: close - 0.5,
                high: close + 1.0,
                low: close - 1.0,
                close,
                volume: None,
            });
        }

        let contexts = build_minute_regime_contexts(&data);
        assert_eq!(contexts[2 * period - 2].adx14, Some(0.0));
        assert!(
            contexts[2 * period - 1..]
                .iter()
                .any(|context| context.adx14.is_some_and(|value| value > 0.0))
        );
        let level_gate = RegimeGate::Adx14Level { minimum: 20.0 };
        let slope_gate = RegimeGate::Adx14Slope {
            permission: SlopeDirection::Rising,
            minimum: None,
        };
        let evaluation_start = 140 * MINUTE_NS;
        assert!(validate_regime_warmup(&contexts, evaluation_start, level_gate).is_ok());
        assert!(validate_regime_warmup(&contexts, evaluation_start, slope_gate).is_ok());
        assert!(
            contexts[80..]
                .windows(2)
                .any(|pair| pair[0].adx14.zip(pair[1].adx14).is_some_and(|(a, b)| b > a))
        );
        let trending = contexts.last().unwrap();
        assert_eq!(
            gate_entry_signal(
                true,
                false,
                level_gate,
                RegimeMode::Permission,
                Some(trending)
            ),
            (true, false)
        );
        assert_eq!(
            gate_entry_signal(
                true,
                false,
                slope_gate,
                RegimeMode::Permission,
                Some(trending)
            ),
            (true, false)
        );
    }

    #[test]
    fn zero_range_opening_then_trend_does_not_poison_adx_seed() {
        let mut data = (0..27)
            .map(|index| Bar {
                ts_ns: index as i64 * MINUTE_NS,
                open: 100.0,
                high: 100.0,
                low: 100.0,
                close: 100.0,
                volume: None,
            })
            .collect::<Vec<_>>();
        data.extend((27..75).map(|index| {
            let close = 100.0 + (index - 26) as f64 * 0.5;
            Bar {
                ts_ns: index as i64 * MINUTE_NS,
                open: close,
                high: close + 0.25,
                low: close - 0.25,
                close,
                volume: None,
            }
        }));

        let contexts = build_minute_regime_contexts(&data);
        assert_eq!(contexts.len(), 75);
        assert_eq!(contexts[26].adx14, Some(0.0));
        let last = contexts.last().expect("trending context");
        assert!(last.adx14.is_some_and(|value| value > 20.0));
        assert!(last.previous_adx14.is_some());
        let slope_gate = RegimeGate::Adx14Slope {
            permission: SlopeDirection::Rising,
            minimum: Some(20.0),
        };
        assert_eq!(
            gate_entry_signal(true, false, slope_gate, RegimeMode::Permission, Some(last)),
            (true, false)
        );
    }

    #[test]
    fn atr_and_adx_warmup_then_slope_and_strength_equality_are_defined() {
        let contexts = build_minute_regime_contexts(&bars(140));
        assert!(contexts[98].atr100.is_none());
        assert!(contexts[99].atr100.is_some());
        assert!(contexts.iter().any(|context| context.adx14.is_some()));
        assert_eq!(
            contexts.iter().position(|context| context.adx14.is_some()),
            Some(26)
        );
        let equality = MinuteRegimeContext {
            completion_ns: 1,
            atr100: Some(2.0),
            previous_atr100: Some(2.0),
            adx14: Some(20.0),
            previous_adx14: Some(19.0),
        };
        assert_eq!(
            gate_entry_signal(
                true,
                false,
                RegimeGate::Adx14Slope {
                    permission: SlopeDirection::Rising,
                    minimum: Some(20.0)
                },
                RegimeMode::Permission,
                Some(&equality)
            ),
            (true, false)
        );
        assert_eq!(
            gate_entry_signal(
                true,
                false,
                RegimeGate::Atr100Slope {
                    permission: SlopeDirection::Rising
                },
                RegimeMode::Permission,
                Some(&MinuteRegimeContext {
                    atr100: Some(2.0),
                    previous_atr100: Some(2.0),
                    ..equality
                })
            ),
            (false, false)
        );
    }

    #[test]
    fn gate_off_is_exact_identity_and_orientation_and_permission_are_distinct() {
        assert_eq!(
            gate_entry_signal(true, false, RegimeGate::Off, RegimeMode::Permission, None),
            (true, false)
        );
        let falling = MinuteRegimeContext {
            completion_ns: 0,
            atr100: Some(1.0),
            previous_atr100: Some(2.0),
            adx14: None,
            previous_adx14: None,
        };
        assert_eq!(
            gate_entry_signal(
                true,
                false,
                RegimeGate::Atr100Slope {
                    permission: SlopeDirection::Rising
                },
                RegimeMode::Orientation,
                Some(&falling)
            ),
            (false, true)
        );
        assert_eq!(
            gate_entry_signal(
                true,
                false,
                RegimeGate::Atr100Slope {
                    permission: SlopeDirection::Rising
                },
                RegimeMode::Permission,
                Some(&falling)
            ),
            (false, false)
        );
    }

    #[test]
    fn adx_level_passes_orientation_through_and_skips_missing_or_low_values() {
        let gate = RegimeGate::Adx14Level { minimum: 20.0 };
        let high = MinuteRegimeContext {
            completion_ns: 0,
            adx14: Some(20.0),
            previous_adx14: None,
            atr100: None,
            previous_atr100: None,
        };
        assert_eq!(
            gate_entry_signal(true, false, gate, RegimeMode::Orientation, Some(&high)),
            (true, false)
        );
        assert_eq!(
            gate_entry_signal(false, true, gate, RegimeMode::Orientation, Some(&high)),
            (false, true)
        );
        let low = MinuteRegimeContext {
            adx14: Some(19.99),
            ..high
        };
        assert_eq!(
            gate_entry_signal(true, false, gate, RegimeMode::Permission, Some(&low)),
            (false, false)
        );
        let missing = MinuteRegimeContext {
            adx14: None,
            ..high
        };
        assert_eq!(
            gate_entry_signal(true, false, gate, RegimeMode::Permission, Some(&missing)),
            (false, false)
        );
    }

    #[test]
    fn missing_warmup_context_skips_permission_and_orientation() {
        let context = MinuteRegimeContext {
            completion_ns: 0,
            ..bars_context_default()
        };
        assert_eq!(
            gate_entry_signal(
                true,
                false,
                RegimeGate::Atr100Slope {
                    permission: SlopeDirection::Rising
                },
                RegimeMode::Permission,
                Some(&context)
            ),
            (false, false)
        );
        assert_eq!(
            gate_entry_signal(
                true,
                false,
                RegimeGate::Atr100Slope {
                    permission: SlopeDirection::Rising
                },
                RegimeMode::Orientation,
                Some(&context)
            ),
            (false, false)
        );
    }

    #[test]
    fn out_of_order_minutes_are_sorted_before_context_schedule_is_built() {
        let mut input = bars(4);
        input.swap(1, 3);
        let contexts = build_minute_regime_contexts(&input);
        assert!(
            contexts
                .windows(2)
                .all(|pair| pair[0].completion_ns <= pair[1].completion_ns)
        );
        assert_eq!(
            context_before_decision(&contexts, 3 * MINUTE_NS)
                .unwrap()
                .completion_ns,
            2 * MINUTE_NS
        );
    }

    fn bars_context_default() -> MinuteRegimeContext {
        MinuteRegimeContext {
            completion_ns: 0,
            atr100: None,
            previous_atr100: None,
            adx14: None,
            previous_adx14: None,
        }
    }
}
