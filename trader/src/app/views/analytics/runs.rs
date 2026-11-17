use super::super::super::*;

impl App {
    #[cfg(feature = "replay")]
    pub(in crate::app) fn analytics_selected_run_lines(&self) -> Vec<Line<'static>> {
        let Some(entry) = self.replay_analytics.selected_entry() else {
            return vec![Line::from("No saved replay result selected.")];
        };
        let document = &entry.document;
        let strategy =
            serde_json::to_string(&document.metadata.strategy).unwrap_or_else(|_| "{}".to_string());
        let strategy = compact_analytics_text(&strategy, 120);
        let mut lines = vec![
            Line::from(format!(
                "{} | {} | {}",
                document.run_id,
                document.metadata.contract_name,
                document.completed_at_utc.format("%Y-%m-%d %H:%M UTC")
            )),
            Line::from(format!(
                "View: {} | window {} -> {}",
                document
                    .metadata
                    .dataset_view
                    .as_deref()
                    .unwrap_or("full source"),
                document
                    .metadata
                    .evaluation_start_utc
                    .map(|value| value.format("%m-%d %H:%M").to_string())
                    .unwrap_or_else(|| "n/a".to_string()),
                document
                    .metadata
                    .evaluation_end_utc
                    .map(|value| value.format("%m-%d %H:%M").to_string())
                    .unwrap_or_else(|| "n/a".to_string())
            )),
            Line::from(format!(
                "Source: {} | {} {}",
                document.metadata.source_label,
                document.metadata.source_record_count,
                document.metadata.source_record_kind
            )),
            Line::from(format!(
                "Bars: {} total | {} warmup / {} evaluated | {} {}",
                document.metadata.source_bar_count,
                document.metadata.warmup_rows,
                document.metadata.evaluation_rows_processed,
                document
                    .metadata
                    .bar_type
                    .mode_label(document.metadata.candle_mode),
                document.metadata.candle_mode.label()
            )),
            Line::from(format!(
                "Fill: {} | signal {} | latency {} {}ms",
                document.metadata.fill_model.label(),
                document.metadata.signal_source,
                document.metadata.latency_model.label(),
                document.metadata.fixed_latency_ms
            )),
            Line::from(format!("Strategy config: {strategy}")),
        ];
        if let Some(error) = self.replay_analytics.equity_load_error.as_deref() {
            lines.push(Line::from(format!("Equity: unavailable ({error})")));
        } else if let Some(first) = self.replay_analytics.equity.first() {
            let last = self.replay_analytics.equity.last().unwrap_or(first);
            lines.push(Line::from(format!(
                "Equity points: {} | {:.2} -> {:.2} | net {}",
                self.replay_analytics.equity.len(),
                first.equity,
                last.equity,
                format_signed_money(Some(last.cumulative_net_pnl))
            )));
            let hourly = hourly_equity_changes(&self.replay_analytics.equity);
            if hourly.is_empty() {
                lines.push(Line::from("Hourly: no intraday checkpoints."));
            } else {
                let preview = hourly
                    .iter()
                    .take(3)
                    .map(|(hour, change)| format!("{hour} {change:+.2}"))
                    .collect::<Vec<_>>()
                    .join(" | ");
                lines.push(Line::from(format!(
                    "Hourly UTC: {}{}",
                    preview,
                    if hourly.len() > 3 { " | …" } else { "" }
                )));
            }
        } else {
            lines.push(Line::from("Equity: no checkpoints saved."));
        }
        if let Some(liquidation) = document.liquidation_analysis.as_ref() {
            lines.push(Line::from(format!(
                "Liquidation overlay: {} | {} event(s) | equity {:.2}",
                if liquidation.triggered {
                    "triggered"
                } else {
                    "not triggered"
                },
                liquidation.event_count,
                liquidation.equity_after
            )));
        }
        lines
    }

    #[cfg(feature = "replay")]
    pub(in crate::app) fn analytics_run_items(&self) -> Vec<ListItem<'static>> {
        if self.replay_analytics.entries.is_empty() {
            return vec![ListItem::new(vec![
                Line::from("No saved replay results."),
                Line::from("Press r to rescan the result directory."),
            ])];
        }
        self.replay_analytics
            .entries
            .iter()
            .enumerate()
            .map(|(index, entry)| {
                let document = &entry.document;
                // The list widget supplies its highlight symbol while Runs is
                // focused. Keep the inline marker only when another Analytics
                // pane has focus, so the selected run remains visible without
                // showing two markers at once.
                let marker = if self.replay_analytics.focus == AnalyticsFocus::Runs {
                    ""
                } else if self.replay_analytics.selected_run == index {
                    "> "
                } else {
                    "  "
                };
                let status = match document.status {
                    crate::tradovate::replay::ReplayResultStatus::Completed => "ok",
                    crate::tradovate::replay::ReplayResultStatus::Failed => "failed",
                };
                ListItem::new(vec![
                    Line::from(format!("{marker}{} [{status}]", document.run_id)),
                    Line::from(format!(
                        "  {} {} | {} trades | {} signals",
                        document.metadata.contract_name,
                        document.completed_at_utc.format("%Y-%m-%d %H:%M"),
                        document.summary.trade_count,
                        document.metadata.signal_diagnostic_count
                    )),
                    Line::from(format!(
                        "  PnL {} | {}",
                        format_signed_money(Some(document.summary.net_pnl)),
                        entry
                            .path
                            .parent()
                            .unwrap_or(entry.path.as_path())
                            .display()
                    )),
                ])
            })
            .collect()
    }

    #[cfg(feature = "replay")]
    pub(in crate::app) fn analytics_summary_lines(&self) -> Vec<Line<'static>> {
        let Some(entry) = self.replay_analytics.selected_entry() else {
            return vec![
                Line::from("No saved replay result selected."),
                Line::from(format!(
                    "Result root: {}",
                    self.replay_analytics.root.display()
                )),
                Line::from("Run a replay, then press r to reload saved results."),
            ];
        };
        let document = &entry.document;
        let scenario = self.replay_analytics.selected_fee_scenario();
        let (scenario_name, scenario_net, scenario_fees) = scenario
            .map(|scenario| {
                (
                    scenario.schedule.name.as_str(),
                    scenario.net_pnl,
                    scenario.fees,
                )
            })
            .unwrap_or((
                document.active_fee_scenario.as_str(),
                document.summary.net_pnl,
                document.summary.fees,
            ));
        let scenario_overlay = scenario
            .map(|scenario| scenario.schedule.name != document.active_fee_scenario)
            .unwrap_or(false);
        let status = match document.status {
            crate::tradovate::replay::ReplayResultStatus::Completed => "completed",
            crate::tradovate::replay::ReplayResultStatus::Failed => "failed",
        };
        let mut lines = vec![
            Line::from(format!("Run: {} ({status})", document.run_id)),
            Line::from(format!(
                "Completed: {}",
                document.completed_at_utc.format("%Y-%m-%d %H:%M:%S UTC")
            )),
            Line::from(format!(
                "Instrument: {} ({})",
                document.metadata.contract_name, document.metadata.contract_id
            )),
            Line::from(format!(
                "Account: {} ({}) | Strategy: {}",
                document.metadata.account_name,
                document.metadata.account_id,
                format!(
                    "{} / {}",
                    document.metadata.strategy.kind.label(),
                    document.metadata.strategy.native_strategy.label()
                )
            )),
            Line::from(format!(
                "Path: {} | Precision: {}",
                document.metadata.signal_source,
                document
                    .summary
                    .precision
                    .first()
                    .map(String::as_str)
                    .unwrap_or("n/a")
            )),
            Line::from(format!(
                "Signals: {} | {} row(s){}",
                if document.metadata.signal_diagnostics_enabled {
                    "captured"
                } else {
                    "not captured"
                },
                document.metadata.signal_diagnostic_count,
                document
                    .artifacts
                    .signals_csv
                    .as_deref()
                    .map(|path| format!(" | {path}"))
                    .unwrap_or_default()
            )),
            Line::from(format!(
                "Fee path: {}{}",
                if document.metadata.path_dependence.fee_path_independent {
                    "independent"
                } else {
                    "rerun required"
                },
                if document.metadata.path_dependence.reasons.is_empty() {
                    String::new()
                } else {
                    format!(
                        " | {}",
                        document.metadata.path_dependence.reasons.join("; ")
                    )
                }
            )),
            Line::from(format!(
                "Scenario: {}{} | Net PnL: {} | Fees: {:.2}",
                scenario_name,
                if scenario_overlay {
                    " (accounting overlay)"
                } else {
                    ""
                },
                format_signed_money(Some(scenario_net)),
                scenario_fees
            )),
            Line::from(format!(
                "Capital: initial {:.2} | Ending equity: {:.2} | Return: {}",
                document.summary.initial_capital,
                document.summary.ending_equity,
                format_percent(document.summary.return_on_initial_capital_pct)
            )),
            Line::from(format!(
                "Gross: {} | Net: {} | Fees: {:.2}",
                format_signed_money(Some(document.summary.gross_pnl)),
                format_signed_money(Some(scenario_net)),
                scenario_fees
            )),
            Line::from(format!(
                "Trades: {} ({} closed) | Win rate: {} | PF: {}",
                document.summary.trade_count,
                document.summary.closed_trade_count,
                format_percent(document.summary.win_rate_pct),
                format_ratio(document.summary.profit_factor)
            )),
            Line::from(format!(
                "Drawdown: {:.2} ({}) | Max open: {:.2}",
                document.summary.max_drawdown,
                format_percent(document.summary.max_drawdown_pct),
                document.summary.max_open_position
            )),
            Line::from(format!(
                "MFE/MAE avg: {} / {} | Giveback avg/median: {} / {}",
                format_money(document.summary.average_mfe_pnl),
                format_money(document.summary.average_mae_pnl),
                format_money(document.summary.average_giveback),
                format_money(document.summary.median_giveback)
            )),
            Line::from(format!(
                "Largest giveback: {} | MFE capture avg: {}",
                format_money(document.summary.largest_giveback),
                format_percent(
                    document
                        .summary
                        .average_mfe_capture_ratio
                        .map(|value| value * 100.0)
                )
            )),
        ];
        if let Some(analysis) = document.margin_analysis.as_ref() {
            lines.push(Line::from(format!(
                "Margin: peak {:.2} | Required {:.2} | Buffer {:.2} | Initial {}",
                analysis.peak_margin_requirement,
                analysis.required_starting_capital,
                analysis.minimum_equity_buffer_over_margin,
                if analysis.initial_capital_sufficient {
                    "sufficient"
                } else {
                    "insufficient"
                }
            )));
        } else {
            lines.push(Line::from("Margin: not configured for this result."));
        }
        if let Some(error) = document.error.as_deref() {
            lines.push(Line::from(format!("Run error: {error}")));
        }
        if document.metadata.post_exit_continuation_horizon_bars > 0 {
            lines.push(Line::from(format!(
                "Post-exit continuation: {} bars | Avg favorable PnL: {} | Largest: {}",
                document.metadata.post_exit_continuation_horizon_bars,
                format_money(document.summary.average_post_exit_favorable_pnl),
                format_money(document.summary.largest_post_exit_favorable_pnl)
            )));
        }
        if let Some(comparison) = self.replay_analytics.comparison_entry() {
            if comparison.path != entry.path {
                lines.push(Line::from(format!(
                    "Compare vs {}: net {} | trades {} | drawdown {}",
                    comparison.document.run_id,
                    format_signed_money(Some(
                        document.summary.net_pnl - comparison.document.summary.net_pnl,
                    )),
                    signed_usize_delta(
                        document.summary.trade_count,
                        comparison.document.summary.trade_count,
                    ),
                    format_signed_money(Some(
                        document.summary.max_drawdown - comparison.document.summary.max_drawdown,
                    ))
                )));
            }
        }
        if !self.replay_analytics.warnings.is_empty() {
            lines.push(Line::from(format!(
                "Warnings: {} invalid result file(s) skipped",
                self.replay_analytics.warnings.len()
            )));
        }
        lines
    }
}

#[cfg(feature = "replay")]
fn signed_usize_delta(left: usize, right: usize) -> String {
    if left >= right {
        format!("+{}", left - right)
    } else {
        format!("-{}", right - left)
    }
}

#[cfg(feature = "replay")]
fn compact_analytics_text(value: &str, max_chars: usize) -> String {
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

#[cfg(feature = "replay")]
fn hourly_equity_changes(
    points: &[crate::tradovate::replay::ReplayEquityPoint],
) -> Vec<(String, f64)> {
    let mut grouped = std::collections::BTreeMap::<String, (f64, f64)>::new();
    for point in points {
        let Some(timestamp) = chrono::DateTime::<chrono::Utc>::from_timestamp(
            point.timestamp_ns.div_euclid(1_000_000_000),
            point.timestamp_ns.rem_euclid(1_000_000_000) as u32,
        ) else {
            continue;
        };
        let key = timestamp.format("%m-%d %Hh").to_string();
        let entry = grouped.entry(key).or_insert((point.equity, point.equity));
        entry.1 = point.equity;
    }
    grouped
        .into_iter()
        .map(|(hour, (first, last))| (hour, last - first))
        .collect()
}
