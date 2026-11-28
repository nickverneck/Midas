use super::*;

impl App {
    pub(in crate::app) fn replay_market_control_compact_lines(&self) -> Vec<Line<'static>> {
        let mut lines = self.replay_selected_identity_lines();
        lines.extend([
            replay_edit_line(
                "Bar Type",
                format!("{} (Left/Right)", self.bar_type.kind().label()),
                self.focus == Focus::BarTypeToggle,
            ),
            replay_edit_line(
                self.replay_value_label(),
                format!("{} (digits)", self.bar_value_text()),
                self.focus == Focus::BarValue,
            ),
        ]);
        if self.candle_mode_controls_visible() {
            lines.push(replay_edit_line(
                "Candles",
                format!("{} (Left/Right)", self.candle_mode.label()),
                self.focus == Focus::CandleModeToggle,
            ));
        }
        lines.push(replay_metadata_line(
            "Selection",
            self.bar_type.mode_label(self.effective_candle_mode()),
        ));
        lines.push(replay_metadata_line(
            "Data",
            if self.replay_dataset_available() {
                "ready"
            } else {
                "missing"
            },
        ));
        lines
    }

    pub(in crate::app) fn replay_run_control_compact_lines(&self) -> Vec<Line<'static>> {
        let mut lines = self.replay_selected_identity_lines();
        lines.extend([
            replay_action_line(
                self.replay_start_action_compact_label(),
                self.focus == Focus::ReplayMode,
            ),
            replay_edit_line(
                format!("Capital ({})", self.base_config.replay_account_currency,),
                self.replay_initial_capital_text(),
                self.replay_initial_capital_focused(),
            ),
            replay_edit_line(
                "Margin",
                self.replay_margin_per_contract_text(),
                self.replay_margin_per_contract_focused(),
            ),
            replay_edit_line(
                "Safety",
                self.replay_safety_buffer_text(),
                self.replay_safety_buffer_focused(),
            ),
            replay_edit_line(
                "Safety buffer %",
                self.replay_safety_buffer_percent_text(),
                self.replay_safety_buffer_percent_focused(),
            ),
            replay_metadata_line(
                "Bar",
                if self.replay_selected_bar_supported() {
                    "supported"
                } else {
                    "unsupported"
                },
            ),
            replay_hint_line("Up/Down | digits | Enter"),
        ]);
        lines
    }

    pub(in crate::app) fn replay_market_control_lines(&self) -> Vec<Line<'static>> {
        let mut lines = self.replay_selected_identity_lines();
        lines.extend([
            replay_edit_line(
                "Bar Type",
                format!("{} (Left/Right)", self.bar_type.kind().label()),
                self.focus == Focus::BarTypeToggle,
            ),
            replay_edit_line(
                self.replay_value_label(),
                format!("{} (digits)", self.bar_value_text()),
                self.focus == Focus::BarValue,
            ),
        ]);

        if self.candle_mode_controls_visible() {
            lines.push(replay_edit_line(
                "Candles",
                format!("{} (Left/Right)", self.candle_mode.label()),
                self.focus == Focus::CandleModeToggle,
            ));
        }

        if !self.replay_selected_bar_supported() {
            lines.push(replay_metadata_line(
                "Readiness",
                "Volume needs per-trade size; this Last file only has price.",
            ));
        } else if self.replay_cache_can_serve_selected_bar() {
            lines.push(replay_metadata_line(
                "Readiness",
                self.replay_selected_source_readiness(),
            ));
        }
        if self.bar_type.kind() == BarKind::Tick {
            lines.push(replay_hint_line(
                "Replay tick-count is local; live Tick Count needs Tradovate validation with a valid token.",
            ));
        }

        lines.extend([
            replay_metadata_line(
                "Effective chart",
                self.bar_type.mode_label(self.effective_candle_mode()),
            ),
            replay_metadata_line(
                "Interval",
                format!(
                    "{}ms between derived bars at 1x",
                    self.base_config.replay_bar_interval_ms
                ),
            ),
            replay_hint_line("Up/Down navigates | Tab/Shift-Tab also moves focus"),
        ]);
        lines
    }

    pub(in crate::app) fn replay_run_control_lines(&self) -> Vec<Line<'static>> {
        let mut lines = self.replay_selected_identity_lines();
        lines.push(replay_action_line(
            self.replay_start_action_label(),
            self.focus == Focus::ReplayMode,
        ));
        lines.extend([
            replay_edit_line(
                format!(
                    "Initial capital ({})",
                    self.base_config.replay_account_currency
                ),
                self.replay_initial_capital_text(),
                self.replay_initial_capital_focused(),
            ),
            replay_edit_line(
                "Margin/contract",
                self.replay_margin_per_contract_text(),
                self.replay_margin_per_contract_focused(),
            ),
            replay_edit_line(
                "Safety buffer",
                self.replay_safety_buffer_text(),
                self.replay_safety_buffer_focused(),
            ),
            replay_edit_line(
                "Safety buffer %",
                self.replay_safety_buffer_percent_text(),
                self.replay_safety_buffer_percent_focused(),
            ),
            replay_metadata_line(
                "Margin model",
                format!(
                    "{} | analysis {}",
                    self.base_config.replay_margin_model,
                    if self.base_config.replay_margin_per_contract > 0.0 {
                        "enabled"
                    } else {
                        "disabled (set margin/contract > 0)"
                    }
                ),
            ),
        ]);
        lines.push(replay_metadata_line(
            "Replay source",
            self.replay_selected_source_readiness(),
        ));
        lines.push(replay_metadata_line(
            "Replay engine",
            self.base_config.replay_engine_mode.label(),
        ));
        lines.push(replay_metadata_line(
            "Fill model",
            match self.base_config.replay_engine_mode {
                ReplayEngineMode::Legacy => {
                    ReplayFillModel::LegacyReferencePrice.label().to_string()
                }
                ReplayEngineMode::Deterministic => {
                    self.base_config.replay_fill_model.label().to_string()
                }
            },
        ));
        lines.push(replay_metadata_line(
            "Latency model",
            match self.base_config.replay_engine_mode {
                ReplayEngineMode::Legacy => "ignored in Legacy".to_string(),
                ReplayEngineMode::Deterministic => {
                    let detail = match self.base_config.replay_latency_model {
                        ReplayLatencyModel::Fixed => {
                            format!("{}ms", self.base_config.replay_fixed_latency_ms)
                        }
                        ReplayLatencyModel::SeededObserved => format!(
                            "{} samples, seed {}",
                            self.base_config.replay_observed_latency_ms.len(),
                            self.base_config.replay_latency_seed
                        ),
                        _ => format!(
                            "{} samples",
                            self.base_config.replay_observed_latency_ms.len()
                        ),
                    };
                    format!(
                        "{} ({detail})",
                        self.base_config.replay_latency_model.label()
                    )
                }
            },
        ));
        lines.push(replay_metadata_line(
            "Bar protection",
            self.base_config.replay_bar_protection_policy.label(),
        ));
        #[cfg(feature = "replay")]
        lines.push(replay_metadata_line(
            "Dataset window",
            self.replay_selected_view_label(),
        ));
        lines.push(replay_metadata_line(
            "Bar selection",
            if self.replay_selected_bar_supported() {
                "supported"
            } else {
                "unsupported for selected source"
            },
        ));
        lines.push(replay_hint_line(
            "Up/Down navigates | digits edit | Enter starts",
        ));
        lines.push(replay_hint_line("Esc returns to cached contracts"));
        lines
    }

    fn replay_selected_identity_lines(&self) -> Vec<Line<'static>> {
        #[cfg(feature = "replay")]
        {
            let Some(dataset) = self.replay_selected_dataset() else {
                return Vec::new();
            };
            vec![
                replay_metadata_line("Instrument", dataset.manifest.instrument.symbol.clone()),
                replay_metadata_line("Contract", dataset.manifest.contract.symbol.clone()),
                replay_metadata_line("Dataset", dataset.manifest.display_name.clone()),
            ]
        }
        #[cfg(not(feature = "replay"))]
        {
            Vec::new()
        }
    }

    pub(in crate::app) fn replay_dataset_available(&self) -> bool {
        if self.replay_dataset_index_is_selected() {
            self.replay_selected_cache_can_serve_bar()
        } else {
            self.replay_selected_cache_can_serve_bar() || self.local_replay_dataset_available()
        }
    }

    pub(in crate::app) fn replay_selected_bar_supported(&self) -> bool {
        if self.replay_dataset_index_is_selected() {
            self.replay_cache_can_serve_selected_bar()
        } else {
            self.replay_cache_can_serve_selected_bar() || self.bar_type.kind() != BarKind::Volume
        }
    }

    fn local_replay_dataset_available(&self) -> bool {
        replay_dataset_file_metadata(&self.base_config.replay_file_path).is_some()
    }

    pub(in crate::app) fn replay_cache_can_serve_selected_bar(&self) -> bool {
        self.replay_selected_cache_can_serve_bar()
    }

    #[cfg(feature = "replay")]
    fn replay_selected_source_readiness(&self) -> String {
        let Some(dataset) = self.replay_selected_dataset() else {
            return if self.local_replay_dataset_available() {
                "local text-file replay"
            } else {
                "missing replay data"
            }
            .to_string();
        };
        if dataset
            .server_bars_file_for(self.bar_type, self.effective_candle_mode(), None)
            .is_some()
        {
            "exact cached server bars".to_string()
        } else if dataset.raw_ticks_parquet_file_for(None).is_some() {
            "bars derived from cached raw ticks".to_string()
        } else {
            "selected cache does not support this bar".to_string()
        }
    }

    #[cfg(not(feature = "replay"))]
    fn replay_selected_source_readiness(&self) -> String {
        if self.local_replay_dataset_available() {
            "local text-file replay".to_string()
        } else {
            "missing replay data".to_string()
        }
    }

    #[cfg(feature = "replay")]
    fn replay_dataset_index_is_selected(&self) -> bool {
        self.replay_dataset_index.is_some()
    }

    #[cfg(not(feature = "replay"))]
    fn replay_dataset_index_is_selected(&self) -> bool {
        false
    }

    #[cfg(feature = "replay")]
    pub(in crate::app) fn replay_selected_dataset(
        &self,
    ) -> Option<&crate::replay_cache::ReplayCacheDataset> {
        self.replay_dataset_index
            .and_then(|index| self.replay_cache_library.datasets.get(index))
    }

    #[cfg(feature = "replay")]
    fn replay_selected_cache_can_serve_bar(&self) -> bool {
        if let Some(dataset) = self.replay_selected_dataset() {
            return dataset.can_serve(self.bar_type, self.effective_candle_mode(), None)
                || dataset.raw_ticks_parquet_file_for(None).is_some();
        }
        #[cfg(feature = "replay")]
        {
            self.replay_cache_library
                .first_server_bars(self.bar_type, self.effective_candle_mode(), None)
                .is_some()
                || self
                    .replay_cache_library
                    .raw_ticks_parquet_datasets(None)
                    .len()
                    == 1
        }

        #[cfg(not(feature = "replay"))]
        {
            false
        }
    }

    #[cfg(not(feature = "replay"))]
    fn replay_selected_cache_can_serve_bar(&self) -> bool {
        false
    }

    fn replay_value_label(&self) -> &'static str {
        match self.bar_type.kind() {
            BarKind::Minute => "Minutes per bar",
            BarKind::Second => "Seconds per bar",
            BarKind::Tick => "Ticks per bar",
            BarKind::Volume => "Volume per bar",
            BarKind::Range => "Range ticks",
        }
    }

    fn replay_start_action_label(&self) -> String {
        if !self.replay_dataset_available() {
            "[Enter] Start Replay (missing dataset)".to_string()
        } else if !self.replay_selected_bar_supported() {
            "[Enter] Start Replay (volume unavailable)".to_string()
        } else if self.replay_cache_can_serve_selected_bar() {
            if self
                .replay_selected_source_readiness()
                .contains("raw ticks")
            {
                "[Enter] Start Replay (derive from raw ticks)".to_string()
            } else {
                "[Enter] Start Replay (cached server bars)".to_string()
            }
        } else {
            "[Enter] Start Local Replay".to_string()
        }
    }

    fn replay_start_action_compact_label(&self) -> String {
        if !self.replay_dataset_available() {
            "Enter: replay (missing)".to_string()
        } else if !self.replay_selected_bar_supported() {
            "Enter: replay (unsupported)".to_string()
        } else if self.replay_cache_can_serve_selected_bar() {
            if self
                .replay_selected_source_readiness()
                .contains("raw ticks")
            {
                "Enter: replay (raw ticks)".to_string()
            } else {
                "Enter: replay (cached bars)".to_string()
            }
        } else {
            "Enter: local replay".to_string()
        }
    }

    #[cfg(feature = "replay")]
    fn replay_initial_capital_focused(&self) -> bool {
        self.focus == Focus::ReplayInitialCapital
    }

    #[cfg(not(feature = "replay"))]
    fn replay_initial_capital_focused(&self) -> bool {
        false
    }

    #[cfg(feature = "replay")]
    fn replay_margin_per_contract_focused(&self) -> bool {
        self.focus == Focus::ReplayMarginPerContract
    }

    #[cfg(not(feature = "replay"))]
    fn replay_margin_per_contract_focused(&self) -> bool {
        false
    }

    #[cfg(feature = "replay")]
    fn replay_safety_buffer_focused(&self) -> bool {
        self.focus == Focus::ReplaySafetyBuffer
    }

    #[cfg(not(feature = "replay"))]
    fn replay_safety_buffer_focused(&self) -> bool {
        false
    }

    #[cfg(feature = "replay")]
    fn replay_safety_buffer_percent_focused(&self) -> bool {
        self.focus == Focus::ReplaySafetyBufferPercent
    }

    #[cfg(not(feature = "replay"))]
    fn replay_safety_buffer_percent_focused(&self) -> bool {
        false
    }

    #[cfg(feature = "replay")]
    pub(in crate::app) fn replay_initial_capital_text(&self) -> String {
        self.strategy_numeric_value(
            Focus::ReplayInitialCapital,
            format_float_input(self.base_config.replay_initial_capital),
        )
    }

    #[cfg(not(feature = "replay"))]
    fn replay_initial_capital_text(&self) -> String {
        format_float_input(self.base_config.replay_initial_capital)
    }

    #[cfg(feature = "replay")]
    fn replay_margin_per_contract_text(&self) -> String {
        self.strategy_numeric_value(
            Focus::ReplayMarginPerContract,
            format_float_input(self.base_config.replay_margin_per_contract),
        )
    }

    #[cfg(not(feature = "replay"))]
    fn replay_margin_per_contract_text(&self) -> String {
        format_float_input(self.base_config.replay_margin_per_contract)
    }

    #[cfg(feature = "replay")]
    fn replay_safety_buffer_text(&self) -> String {
        self.strategy_numeric_value(
            Focus::ReplaySafetyBuffer,
            format_float_input(self.base_config.replay_safety_buffer),
        )
    }

    #[cfg(not(feature = "replay"))]
    fn replay_safety_buffer_text(&self) -> String {
        format_float_input(self.base_config.replay_safety_buffer)
    }

    #[cfg(feature = "replay")]
    fn replay_safety_buffer_percent_text(&self) -> String {
        self.strategy_numeric_value(
            Focus::ReplaySafetyBufferPercent,
            format_float_input(self.base_config.replay_safety_buffer_percent),
        )
    }

    #[cfg(not(feature = "replay"))]
    fn replay_safety_buffer_percent_text(&self) -> String {
        format_float_input(self.base_config.replay_safety_buffer_percent)
    }

    #[cfg(feature = "replay")]
    fn replay_selected_view_label(&self) -> String {
        self.replay_dataset_view_path
            .as_ref()
            .and_then(|path| path.file_stem())
            .and_then(|value| value.to_str())
            .map(|id| format!("saved view `{id}`"))
            .unwrap_or_else(|| "full source coverage".to_string())
    }
}
