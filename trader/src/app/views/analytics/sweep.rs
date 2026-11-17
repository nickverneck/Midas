use super::super::super::*;

impl App {
    #[cfg(feature = "replay")]
    pub(in crate::app) fn analytics_sweep_items(&self) -> Vec<ListItem<'static>> {
        if self.replay_analytics.sweep_entries.is_empty() {
            return vec![ListItem::new(vec![
                Line::from("No sweep-ranking.json artifacts."),
                Line::from("Run rank-replay-sweep with --output, then press r."),
            ])];
        }
        self.replay_analytics
            .sweep_entries
            .iter()
            .enumerate()
            .map(|(index, entry)| {
                let marker = if self.replay_analytics.selected_sweep == index {
                    ">"
                } else {
                    " "
                };
                ListItem::new(vec![
                    Line::from(format!(
                        "{marker} {} [{}]",
                        entry.document.sweep_id,
                        entry.document.metric.label()
                    )),
                    Line::from(format!("  {}", entry.document.name)),
                    Line::from(format!(
                        "  {} | {} rows",
                        entry.document.fee_scenario,
                        entry.document.rows.len()
                    )),
                ])
            })
            .collect()
    }

    #[cfg(feature = "replay")]
    pub(in crate::app) fn analytics_sweep_summary_lines(&self) -> Vec<Line<'static>> {
        let Some(entry) = self.replay_analytics.selected_sweep_entry() else {
            return vec![
                Line::from("No saved sweep ranking selected."),
                Line::from("Create sweep-ranking.json with rank-replay-sweep."),
            ];
        };
        let Some(document) = self.replay_analytics.sweep_ranking.as_ref() else {
            return vec![Line::from("Sweep ranking is unavailable.")];
        };
        let mut lines = vec![
            Line::from(format!("Sweep: {} ({})", document.sweep_id, document.name)),
            Line::from(format!(
                "Source: {}",
                entry
                    .path
                    .parent()
                    .unwrap_or(entry.path.as_path())
                    .display()
            )),
            Line::from(format!(
                "Metric: {} | Fee scenario: {}",
                document.metric.label(),
                document.fee_scenario
            )),
            Line::from(format!(
                "Candidates: {} completed | {} after filters | {} shown",
                document.total_completed_candidates,
                document.filtered_candidates,
                document.rows.len()
            )),
            Line::from(format!(
                "Filters: min trades {} | max drawdown {}",
                document.options.min_closed_trades,
                document
                    .options
                    .max_drawdown_pct
                    .map(|value| format!("{value:.1}%"))
                    .unwrap_or_else(|| "none".to_string())
            )),
            Line::from("m metric | f fee | d drawdown | t trades | [/] sweep"),
            Line::from("i stage candidate import | Enter confirm and replace setup | Esc cancel"),
        ];
        if let Some(error) = self.replay_analytics.sweep_ranking_error.as_deref() {
            lines.push(Line::from(format!("Re-rank error: {error}")));
        }
        if !self.replay_analytics.sweep_warnings.is_empty() {
            lines.push(Line::from(format!(
                "Warnings: {} ranking artifact issue(s)",
                self.replay_analytics.sweep_warnings.len()
            )));
        }
        lines
    }

    #[cfg(feature = "replay")]
    pub(in crate::app) fn analytics_sweep_table_rows(&self) -> Vec<Row<'static>> {
        let Some(document) = self.replay_analytics.sweep_ranking.as_ref() else {
            return Vec::new();
        };
        document
            .rows
            .iter()
            .enumerate()
            .map(|(index, row)| {
                let selected = self.replay_analytics.selected_sweep_row == index
                    && self.replay_analytics.focus == AnalyticsFocus::Sweeps;
                let style = if selected {
                    Style::default()
                        .fg(Color::Black)
                        .bg(Color::Cyan)
                        .add_modifier(Modifier::BOLD)
                } else if row.robustness_score.unwrap_or_default() >= 0.0 {
                    Style::default().fg(Color::Green)
                } else {
                    Style::default().fg(Color::Red)
                };
                Row::new(vec![
                    Cell::from(row.rank.to_string()),
                    Cell::from(row.run_id.clone()),
                    Cell::from(format_sweep_value(row.metric_value)),
                    Cell::from(format_sweep_value(row.net_pnl)),
                    Cell::from(format_sweep_value(row.max_drawdown_pct)),
                    Cell::from(
                        row.closed_trade_count
                            .map(|value| value.to_string())
                            .unwrap_or_else(|| "n/a".to_string()),
                    ),
                    Cell::from(row.neighborhood_count.to_string()),
                    Cell::from(format_sweep_value(row.robustness_score)),
                ])
                .style(style)
            })
            .collect()
    }

    #[cfg(feature = "replay")]
    pub(in crate::app) fn analytics_selected_sweep_lines(&self) -> Vec<Line<'static>> {
        let Some(row) = self.replay_analytics.selected_sweep_row() else {
            return vec![Line::from("No candidate selected.")];
        };
        let parameters = serde_json::to_string(&row.parameter_values).unwrap_or_default();
        let overrides = serde_json::to_string(&row.overrides).unwrap_or_default();
        let mut lines = vec![
            Line::from(format!(
                "{} | rank {} | {}",
                row.run_id, row.rank, row.fee_scenario
            )),
            Line::from(format!(
                "Metric {} | robustness {} | neighbors {} (median {})",
                format_sweep_value(row.metric_value),
                format_sweep_value(row.robustness_score),
                row.neighborhood_count,
                format_sweep_value(row.neighborhood_median_quality)
            )),
            Line::from(format!(
                "Net {} | Gross {} | Fees {} | Return/required {}",
                format_sweep_value(row.net_pnl),
                format_sweep_value(row.gross_pnl),
                format_sweep_value(row.fees),
                format_sweep_value(row.return_on_required_account_size_pct)
            )),
            Line::from(format!(
                "Drawdown {} ({}) | Required account {} | PF {}",
                format_sweep_value(row.max_drawdown),
                format_sweep_value(row.max_drawdown_pct),
                format_sweep_value(row.required_starting_capital),
                format_sweep_value(row.profit_factor)
            )),
            Line::from(format!(
                "Trades {} | win {} | avg giveback {} | MFE capture {}",
                row.closed_trade_count
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "n/a".to_string()),
                format_sweep_value(row.win_rate_pct),
                format_sweep_value(row.average_giveback),
                format_sweep_value(row.average_mfe_capture_ratio)
            )),
            Line::from(format!("Parameters: {parameters}")),
            Line::from(format!("Overrides: {overrides}")),
        ];
        if let Some(candidate) = self.replay_analytics.pending_candidate_import.as_ref() {
            lines.push(Line::from(format!(
                "IMPORT READY: {} rank {} from {}. Enter replaces Strategy setup; Esc cancels.",
                candidate.provenance.run_id,
                candidate.provenance.rank,
                candidate.provenance.sweep_id
            )));
        }
        lines
    }
}

#[cfg(feature = "replay")]
fn format_sweep_value(value: Option<f64>) -> String {
    value
        .filter(|value| value.is_finite())
        .map(|value| format!("{value:.4}"))
        .unwrap_or_else(|| "n/a".to_string())
}
