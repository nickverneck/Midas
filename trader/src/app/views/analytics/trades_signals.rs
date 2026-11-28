use super::super::super::*;

impl App {
    #[cfg(feature = "replay")]
    pub(in crate::app) fn analytics_trade_sort_label(&self) -> &'static str {
        match self.replay_analytics.trade_sort {
            AnalyticsTradeSort::TradeId => "trade id",
            AnalyticsTradeSort::LargestGiveback => "largest giveback",
            AnalyticsTradeSort::LowestCapture => "lowest MFE capture",
        }
    }

    #[cfg(feature = "replay")]
    pub(in crate::app) fn analytics_signal_filter_label(&self) -> &'static str {
        self.replay_analytics.signal_filter.label()
    }

    #[cfg(feature = "replay")]
    pub(in crate::app) fn analytics_trade_table_rows(&self) -> Vec<Row<'static>> {
        self.replay_analytics
            .sorted_trades()
            .into_iter()
            .enumerate()
            .map(|(index, trade)| {
                let selected = self.replay_analytics.selected_trade == index
                    && self.replay_analytics.focus == AnalyticsFocus::Trades;
                let style = if selected {
                    Style::default()
                        .fg(Color::Black)
                        .bg(Color::Cyan)
                        .add_modifier(Modifier::BOLD)
                } else {
                    pnl_style(trade.giveback)
                };
                Row::new(vec![
                    Cell::from(trade.trade_id.to_string()),
                    Cell::from(trade.side.clone()),
                    Cell::from(format_signed_money(Some(trade.realized_gross_pnl))),
                    Cell::from(format_excursion_value(trade.mfe_pnl, trade.mfe_points)),
                    Cell::from(format_excursion_value(trade.mae_pnl, trade.mae_points)),
                    Cell::from(format_money(trade.giveback)),
                    Cell::from(
                        trade
                            .mfe_capture_ratio
                            .map(|value| format!("{:.1}%", value * 100.0))
                            .unwrap_or_else(|| "n/a".to_string()),
                    ),
                    Cell::from(format_money(trade.post_exit_favorable_pnl)),
                    Cell::from(trade.path_precision.clone()),
                ])
                .style(style)
            })
            .collect()
    }

    #[cfg(feature = "replay")]
    pub(in crate::app) fn analytics_selected_trade_lines(&self) -> Vec<Line<'static>> {
        let trades = self.replay_analytics.sorted_trades();
        let Some(trade) = trades.get(self.replay_analytics.selected_trade) else {
            return vec![Line::from(
                "No per-trade excursion rows are saved for this result.",
            )];
        };
        vec![
            Line::from(format!(
                "Trade {} {} {} @ {:.4}",
                trade.trade_id, trade.side, trade.quantity, trade.entry_price
            )),
            Line::from(format!(
                "MFE {} ({}pt) @ {:.4} | MAE {} ({}pt) @ {:.4}",
                format_money(trade.mfe_pnl),
                format_points(trade.mfe_points),
                trade.mfe_price,
                format_money(trade.mae_pnl),
                format_points(trade.mae_points),
                trade.mae_price
            )),
            Line::from(format!(
                "Giveback {} | Capture {} | To MFE {}",
                format_money(trade.giveback),
                trade
                    .mfe_capture_ratio
                    .map(|value| format!("{:.1}%", value * 100.0))
                    .unwrap_or_else(|| "n/a".to_string()),
                trade
                    .time_to_mfe_ns
                    .map(format_duration_ns)
                    .unwrap_or_else(|| "n/a".to_string())
            )),
            Line::from(format!(
                "Post-exit favorable: {} | {} bars observed",
                format_money(trade.post_exit_favorable_pnl),
                trade
                    .post_exit_bars_observed
                    .map(|bars| bars.to_string())
                    .unwrap_or_else(|| "n/a".to_string())
            )),
        ]
    }

    #[cfg(feature = "replay")]
    pub(in crate::app) fn analytics_signal_table_rows(&self) -> Vec<Row<'static>> {
        self.replay_analytics
            .filtered_signals()
            .into_iter()
            .enumerate()
            .map(|(index, signal)| {
                let selected = self.replay_analytics.selected_signal == index
                    && self.replay_analytics.focus == AnalyticsFocus::Signals;
                let style = if selected {
                    Style::default()
                        .fg(Color::Black)
                        .bg(Color::Cyan)
                        .add_modifier(Modifier::BOLD)
                } else if signal.order_action.is_some() {
                    Style::default().fg(Color::Green)
                } else if !signal.signal.eq_ignore_ascii_case("hold") {
                    Style::default().fg(Color::Yellow)
                } else {
                    Style::default()
                };
                let position = signal
                    .target_qty
                    .map(|target| format!("{}>{target}", signal.effective_position_qty))
                    .unwrap_or_else(|| signal.effective_position_qty.to_string());
                Row::new(vec![
                    Cell::from(
                        signal
                            .bar_index
                            .map(|value| value.to_string())
                            .unwrap_or_else(|| "?".to_string()),
                    ),
                    Cell::from(format_signal_timestamp(signal.bar_timestamp_ns)),
                    Cell::from(format!("{:.4}", signal.bar_close)),
                    Cell::from(signal.raw_signal.clone()),
                    Cell::from(signal.effective_signal.clone()),
                    Cell::from(position),
                    Cell::from(signal.decision.clone()),
                    Cell::from(compact_signal_text(&signal.gate_reason, 24)),
                ])
                .style(style)
            })
            .collect()
    }

    #[cfg(feature = "replay")]
    pub(in crate::app) fn analytics_selected_signal_lines(&self) -> Vec<Line<'static>> {
        let Some(signal) = self.replay_analytics.selected_signal() else {
            return if let Some(error) = self.replay_analytics.signal_load_error.as_deref() {
                vec![Line::from(format!(
                    "Signal diagnostics unavailable: {error}"
                ))]
            } else if self.replay_analytics.signals.is_empty() {
                vec![Line::from(
                    "No signal diagnostics are saved for this result. Enable replay_signal_diagnostics for future runs.",
                )]
            } else {
                vec![Line::from("No signal row matches the current filter.")]
            };
        };
        let indicator_values = format!(
            "{} prev {:.4}/{:.4} current {:.4}/{:.4}",
            signal.indicator_name,
            signal.previous_fast_indicator.unwrap_or(f64::NAN),
            signal.previous_slow_indicator.unwrap_or(f64::NAN),
            signal.fast_indicator.unwrap_or(f64::NAN),
            signal.slow_indicator.unwrap_or(f64::NAN)
        )
        .replace("NaN", "n/a");
        let position = signal
            .target_qty
            .map(|target| format!("{} -> {target}", signal.effective_position_qty))
            .unwrap_or_else(|| signal.effective_position_qty.to_string());
        vec![
            Line::from(format!(
                "Bar {} @ {} | OHLC {:.4}/{:.4}/{:.4}/{:.4}",
                signal
                    .bar_index
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "?".to_string()),
                format_signal_timestamp(signal.bar_timestamp_ns),
                signal.bar_open,
                signal.bar_high,
                signal.bar_low,
                signal.bar_close
            )),
            Line::from(format!(
                "{} | path {} | {} | delay {}",
                signal.strategy,
                signal.execution_path,
                signal.signal_timing,
                signal.signal_delay_bars
            )),
            Line::from(format!(
                "Indicator: {indicator_values}{}",
                signal
                    .auxiliary_name
                    .as_ref()
                    .zip(signal.auxiliary_value)
                    .map(|(name, value)| format!(" | {name} {:.4}", value))
                    .unwrap_or_default()
            )),
            Line::from(format!(
                "Signal: {} | raw {} | effective {} | position {} (actual {})",
                signal.signal,
                signal.raw_signal,
                signal.effective_signal,
                position,
                signal.current_position_qty
            )),
            Line::from(format!(
                "Decision: {} | order {} {} | gate: {}",
                signal.decision,
                signal.order_action.as_deref().unwrap_or("n/a"),
                signal
                    .order_qty
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "".to_string()),
                signal.gate_reason
            )),
            Line::from(format!(
                "Hold reason: {} | fingerprint: {}",
                signal.hold_reason.as_deref().unwrap_or("n/a"),
                signal
                    .fingerprint
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "n/a".to_string())
            )),
            Line::from(format!("Detail: {}", signal.strategy_detail)),
        ]
    }
}

#[cfg(feature = "replay")]
fn format_duration_ns(value: i64) -> String {
    let seconds = value.max(0) as f64 / 1_000_000_000.0;
    if seconds >= 60.0 {
        format!("{:.1}m", seconds / 60.0)
    } else {
        format!("{seconds:.1}s")
    }
}

#[cfg(feature = "replay")]
fn format_excursion_value(pnl: Option<f64>, points: f64) -> String {
    pnl.map(|value| format!("{value:.2}"))
        .unwrap_or_else(|| format_points(points))
}

#[cfg(feature = "replay")]
fn format_points(value: f64) -> String {
    format!("{value:.2}pt")
}

#[cfg(feature = "replay")]
fn format_signal_timestamp(timestamp_ns: i64) -> String {
    chrono::DateTime::<chrono::Utc>::from_timestamp(
        timestamp_ns.div_euclid(1_000_000_000),
        timestamp_ns.rem_euclid(1_000_000_000) as u32,
    )
    .map(|timestamp| timestamp.format("%m-%d %H:%M:%S").to_string())
    .unwrap_or_else(|| timestamp_ns.to_string())
}

#[cfg(feature = "replay")]
fn compact_signal_text(value: &str, max_chars: usize) -> String {
    if value.chars().count() <= max_chars {
        return value.to_string();
    }
    let mut compact = value
        .chars()
        .take(max_chars.saturating_sub(1))
        .collect::<String>();
    compact.push('…');
    compact
}
