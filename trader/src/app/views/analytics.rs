use super::super::*;

#[cfg(feature = "replay")]
mod candidate_import;
#[cfg(feature = "replay")]
mod runs;
#[cfg(feature = "replay")]
mod sweep;
#[cfg(feature = "replay")]
mod trades_signals;

impl App {
    pub(in crate::app) fn handle_analytics_key(&mut self, key: KeyEvent) {
        #[cfg(feature = "replay")]
        {
            if self.replay_analytics.pending_candidate_import.is_some()
                && !matches!(key.code, KeyCode::Enter | KeyCode::Esc)
            {
                self.replay_analytics.pending_candidate_import = None;
            }
            if matches!(
                key.code,
                KeyCode::Tab
                    | KeyCode::BackTab
                    | KeyCode::Up
                    | KeyCode::Down
                    | KeyCode::Left
                    | KeyCode::Right
                    | KeyCode::Char(
                        'g' | 'G'
                            | 's'
                            | 'S'
                            | 'm'
                            | 'M'
                            | 'f'
                            | 'F'
                            | 'd'
                            | 'D'
                            | 't'
                            | 'T'
                            | 'j'
                            | 'J'
                            | 'k'
                            | 'K'
                            | '['
                            | ']'
                    )
            ) {
                self.replay_analytics.compact_scroll = 0;
            }
            match key.code {
                KeyCode::Tab | KeyCode::BackTab => {
                    self.replay_analytics.focus = match self.replay_analytics.focus {
                        AnalyticsFocus::Runs => AnalyticsFocus::Trades,
                        AnalyticsFocus::Trades => AnalyticsFocus::Signals,
                        AnalyticsFocus::Signals => AnalyticsFocus::Sweeps,
                        AnalyticsFocus::Sweeps => AnalyticsFocus::Runs,
                    };
                    if self.replay_analytics.focus == AnalyticsFocus::Signals {
                        self.replay_analytics.load_selected_signals();
                    } else if self.replay_analytics.focus == AnalyticsFocus::Runs {
                        self.replay_analytics.clear_selected_signals();
                    }
                    self.replay_analytics.clamp_selection();
                }
                KeyCode::Up => match self.replay_analytics.focus {
                    AnalyticsFocus::Runs => {
                        self.replay_analytics.selected_run =
                            self.replay_analytics.selected_run.saturating_sub(1);
                        self.replay_analytics.selected_trade = 0;
                        self.replay_analytics.selected_signal = 0;
                        self.replay_analytics.selected_fee_scenario = 0;
                        self.replay_analytics.clear_selected_signals();
                        self.replay_analytics.load_selected_equity();
                    }
                    AnalyticsFocus::Trades => {
                        self.replay_analytics.selected_trade =
                            self.replay_analytics.selected_trade.saturating_sub(1);
                    }
                    AnalyticsFocus::Signals => {
                        self.replay_analytics.selected_signal =
                            self.replay_analytics.selected_signal.saturating_sub(1);
                    }
                    AnalyticsFocus::Sweeps => {
                        self.replay_analytics.cycle_sweep_source(-1);
                    }
                },
                KeyCode::Down => match self.replay_analytics.focus {
                    AnalyticsFocus::Runs => {
                        if self.replay_analytics.selected_run + 1
                            < self.replay_analytics.entries.len()
                        {
                            self.replay_analytics.selected_run += 1;
                        }
                        self.replay_analytics.selected_trade = 0;
                        self.replay_analytics.selected_signal = 0;
                        self.replay_analytics.selected_fee_scenario = 0;
                        self.replay_analytics.clear_selected_signals();
                        self.replay_analytics.load_selected_equity();
                    }
                    AnalyticsFocus::Trades => {
                        let trade_count = self.replay_analytics.sorted_trades().len();
                        if self.replay_analytics.selected_trade + 1 < trade_count {
                            self.replay_analytics.selected_trade += 1;
                        }
                    }
                    AnalyticsFocus::Signals => {
                        let signal_count = self.replay_analytics.filtered_signals().len();
                        if self.replay_analytics.selected_signal + 1 < signal_count {
                            self.replay_analytics.selected_signal += 1;
                        }
                    }
                    AnalyticsFocus::Sweeps => {
                        self.replay_analytics.cycle_sweep_source(1);
                    }
                },
                KeyCode::Char('g') | KeyCode::Char('G') => {
                    if self.replay_analytics.focus == AnalyticsFocus::Signals {
                        self.replay_analytics.cycle_signal_filter();
                        self.status = format!(
                            "Analytics signal filter: {}.",
                            self.replay_analytics.signal_filter.label()
                        );
                    }
                }
                KeyCode::Left => {
                    if self.replay_analytics.focus == AnalyticsFocus::Sweeps {
                        self.replay_analytics.cycle_sweep_fee_scenario(-1);
                    } else {
                        self.replay_analytics.cycle_fee_scenario(-1);
                    }
                }
                KeyCode::Right => {
                    if self.replay_analytics.focus == AnalyticsFocus::Sweeps {
                        self.replay_analytics.cycle_sweep_fee_scenario(1);
                    } else {
                        self.replay_analytics.cycle_fee_scenario(1);
                    }
                }
                KeyCode::PageUp => {
                    self.replay_analytics.compact_scroll =
                        self.replay_analytics.compact_scroll.saturating_sub(5);
                }
                KeyCode::PageDown => {
                    self.replay_analytics.compact_scroll =
                        self.replay_analytics.compact_scroll.saturating_add(5);
                }
                KeyCode::Char('[') => {
                    if self.replay_analytics.focus == AnalyticsFocus::Sweeps {
                        self.replay_analytics.cycle_sweep_source(-1);
                    }
                }
                KeyCode::Char(']') => {
                    if self.replay_analytics.focus == AnalyticsFocus::Sweeps {
                        self.replay_analytics.cycle_sweep_source(1);
                    }
                }
                KeyCode::Char('m') | KeyCode::Char('M') => {
                    if self.replay_analytics.focus == AnalyticsFocus::Sweeps {
                        self.replay_analytics.cycle_sweep_metric(1);
                        self.status = format!(
                            "Sweep ranking metric: {}.",
                            self.replay_analytics.sweep_metric.label()
                        );
                    }
                }
                KeyCode::Char('f') | KeyCode::Char('F') => {
                    if self.replay_analytics.focus == AnalyticsFocus::Sweeps {
                        self.replay_analytics.cycle_sweep_fee_scenario(1);
                        self.status = format!(
                            "Sweep fee scenario: {}.",
                            self.replay_analytics
                                .sweep_fee_scenario
                                .as_deref()
                                .unwrap_or("active")
                        );
                    }
                }
                KeyCode::Char('d') | KeyCode::Char('D') => {
                    if self.replay_analytics.focus == AnalyticsFocus::Sweeps {
                        self.replay_analytics.cycle_sweep_filter(true, 1);
                        self.status = format!(
                            "Sweep drawdown filter: {}.",
                            self.replay_analytics
                                .sweep_max_drawdown_pct
                                .map(|value| format!("{value:.1}%"))
                                .unwrap_or_else(|| "none".to_string())
                        );
                    }
                }
                KeyCode::Char('t') | KeyCode::Char('T') => {
                    if self.replay_analytics.focus == AnalyticsFocus::Sweeps {
                        self.replay_analytics.cycle_sweep_filter(false, 1);
                        self.status = format!(
                            "Sweep minimum closed trades: {}.",
                            self.replay_analytics.sweep_min_closed_trades
                        );
                    }
                }
                KeyCode::Char('j') | KeyCode::Char('J') => {
                    if self.replay_analytics.focus == AnalyticsFocus::Sweeps {
                        let count = self
                            .replay_analytics
                            .sweep_ranking
                            .as_ref()
                            .map(|document| document.rows.len())
                            .unwrap_or_default();
                        if self.replay_analytics.selected_sweep_row + 1 < count {
                            self.replay_analytics.selected_sweep_row += 1;
                        }
                    }
                }
                KeyCode::Char('k') | KeyCode::Char('K') => {
                    if self.replay_analytics.focus == AnalyticsFocus::Sweeps {
                        self.replay_analytics.selected_sweep_row =
                            self.replay_analytics.selected_sweep_row.saturating_sub(1);
                    }
                }
                KeyCode::Char('i') | KeyCode::Char('I') => {
                    if self.replay_analytics.focus == AnalyticsFocus::Sweeps {
                        match candidate_import::stage_selected_candidate_import(self) {
                            Ok(()) => self.status = "Candidate loaded and validated. Press Enter to replace the current strategy setup, or Esc to cancel.".to_string(),
                            Err(error) => self.status = format!("Candidate import unavailable: {error}"),
                        }
                    }
                }
                KeyCode::Enter => {
                    if self.replay_analytics.focus == AnalyticsFocus::Sweeps {
                        if let Some(candidate) =
                            self.replay_analytics.pending_candidate_import.take()
                        {
                            match self.commit_candidate_import(candidate) {
                                Ok(path) => {
                                    self.screen = Screen::Strategy;
                                    self.focus = Focus::StrategyKind;
                                    self.status = format!(
                                        "Imported replay candidate into Strategy setup and saved provenance to {}. Not armed.",
                                        path.display()
                                    );
                                }
                                Err(error) => {
                                    self.status = format!("Candidate import failed: {error}")
                                }
                            }
                        }
                    }
                }
                KeyCode::Esc => {
                    if self
                        .replay_analytics
                        .pending_candidate_import
                        .take()
                        .is_some()
                    {
                        self.status =
                            "Candidate import cancelled; current strategy setup is unchanged."
                                .to_string();
                    }
                }
                KeyCode::Char('s') | KeyCode::Char('S') => {
                    if self.replay_analytics.focus == AnalyticsFocus::Trades {
                        self.replay_analytics.cycle_sort();
                        self.status = format!(
                            "Analytics trade sort: {}.",
                            self.analytics_trade_sort_label()
                        );
                    }
                }
                KeyCode::Char('c') | KeyCode::Char('C') => {
                    if self.replay_analytics.entries.is_empty() {
                        self.status = "No saved replay runs to compare.".to_string();
                    } else {
                        self.replay_analytics.comparison_run =
                            Some(self.replay_analytics.selected_run);
                        let run_id = self
                            .replay_analytics
                            .selected_entry()
                            .map(|entry| entry.document.run_id.as_str())
                            .unwrap_or("selected run");
                        self.status = format!("Analytics comparison baseline set to {run_id}.");
                    }
                }
                KeyCode::Char('r') | KeyCode::Char('R') => {
                    self.replay_analytics.refresh();
                    self.status = format!(
                        "Loaded {} saved replay result(s) from {}.",
                        self.replay_analytics.entries.len(),
                        self.replay_analytics.root.display()
                    );
                }
                _ => {}
            }
        }
        #[cfg(not(feature = "replay"))]
        let _ = key;
    }
}
