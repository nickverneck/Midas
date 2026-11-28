use super::*;

impl App {
    #[cfg(feature = "replay")]
    pub(in crate::app) fn replay_filtered_dataset_indices(&self) -> Vec<usize> {
        let query = self.replay_instrument_query.trim().to_ascii_lowercase();
        self.replay_cache_library
            .datasets
            .iter()
            .enumerate()
            .filter_map(|(index, dataset)| {
                if query.is_empty() {
                    return Some(index);
                }
                let manifest = &dataset.manifest;
                let instrument = manifest.instrument.symbol.to_ascii_lowercase();
                let contract = manifest.contract.symbol.to_ascii_lowercase();
                let name = manifest.display_name.to_ascii_lowercase();
                let instrument_name = manifest
                    .instrument
                    .name
                    .as_deref()
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                (instrument.contains(&query)
                    || contract.contains(&query)
                    || name.contains(&query)
                    || instrument_name.contains(&query))
                .then_some(index)
            })
            .collect()
    }

    /// Return one picker option per exact cached server-bar shape.  A cache
    /// manifest is intentionally shared by several shapes, but the user must
    /// still be able to select `500 Vol` independently from `1000 Vol`.
    #[cfg(feature = "replay")]
    pub(in crate::app) fn replay_dataset_options(&self) -> Vec<(usize, Option<BarType>)> {
        let query = self.replay_instrument_query.trim().to_ascii_lowercase();
        let mut options = Vec::new();
        for (index, dataset) in self.replay_cache_library.datasets.iter().enumerate() {
            let manifest = &dataset.manifest;
            let instrument = manifest.instrument.symbol.to_ascii_lowercase();
            let contract = manifest.contract.symbol.to_ascii_lowercase();
            let name = manifest.display_name.to_ascii_lowercase();
            let instrument_name = manifest
                .instrument
                .name
                .as_deref()
                .unwrap_or_default()
                .to_ascii_lowercase();
            if !query.is_empty()
                && !(instrument.contains(&query)
                    || contract.contains(&query)
                    || name.contains(&query)
                    || instrument_name.contains(&query))
            {
                continue;
            }

            if manifest.available_bar_shapes.is_empty() {
                // Raw-tick-only datasets have no fixed provider bar shape;
                // retain one option so they remain selectable.
                options.push((index, None));
            } else {
                options.extend(
                    manifest
                        .available_bar_shapes
                        .iter()
                        .copied()
                        .map(|bar_type| (index, Some(bar_type))),
                );
            }
        }
        options
    }

    #[cfg(feature = "replay")]
    pub(in crate::app) fn select_replay_dataset_option(
        &mut self,
        dataset_index: usize,
        bar_type: Option<BarType>,
    ) {
        self.replay_dataset_index = Some(dataset_index);
        self.replay_dataset_bar_type = bar_type;
        self.replay_dataset_view_path = None;
        if let Some(bar_type) = bar_type {
            self.bar_type = bar_type;
            self.candle_mode = self.bar_type.effective_candle_mode(self.candle_mode);
        }
    }

    #[cfg(feature = "replay")]
    pub(in crate::app) fn replay_selected_option_is(
        &self,
        dataset_index: usize,
        bar_type: Option<BarType>,
    ) -> bool {
        self.replay_dataset_index == Some(dataset_index) && self.replay_dataset_bar_type == bar_type
    }

    #[cfg(feature = "replay")]
    pub(in crate::app) fn replay_selected_option_position(
        &self,
        options: &[(usize, Option<BarType>)],
    ) -> Option<usize> {
        options
            .iter()
            .position(|(index, bar_type)| self.replay_selected_option_is(*index, *bar_type))
    }

    #[cfg(feature = "replay")]
    pub(in crate::app) fn replay_selected_choice_label(&self) -> String {
        let Some(dataset) = self.replay_selected_dataset() else {
            return "none".to_string();
        };
        self.replay_dataset_bar_type
            .map(|bar_type| {
                format!(
                    "{} / {}",
                    dataset.manifest.contract.symbol,
                    bar_type.label()
                )
            })
            .unwrap_or_else(|| dataset.manifest.display_name.clone())
    }

    #[cfg(feature = "replay")]
    pub(in crate::app) fn sync_replay_dataset_filter(&mut self) {
        let options = self.replay_dataset_options();
        if let Some((index, bar_type)) = options
            .iter()
            .copied()
            .find(|(index, bar_type)| self.replay_selected_option_is(*index, *bar_type))
        {
            self.select_replay_dataset_option(index, bar_type);
        } else if let Some((index, bar_type)) = options.first().copied() {
            self.select_replay_dataset_option(index, bar_type);
        } else {
            self.replay_dataset_index = None;
            self.replay_dataset_bar_type = None;
            self.replay_dataset_view_path = None;
        }
    }

    #[cfg(feature = "replay")]
    fn replay_dataset_row_line(
        &self,
        position: usize,
        index: usize,
        selected_bar_type: Option<BarType>,
    ) -> Line<'static> {
        let dataset = &self.replay_cache_library.datasets[index];
        let manifest = &dataset.manifest;
        let selected = self.replay_selected_option_is(index, selected_bar_type);
        let marker = if selected { ">" } else { " " };
        let coverage = if manifest.coverage.start.date_naive() == manifest.coverage.end.date_naive()
        {
            manifest.coverage.start.format("%Y-%m-%d").to_string()
        } else {
            format!(
                "{}..{}",
                manifest.coverage.start.format("%m-%d"),
                manifest.coverage.end.format("%m-%d")
            )
        };
        let row = match (manifest.available_bar_shapes.len() > 1, selected_bar_type) {
            (true, Some(bar_type)) => format!(
                "{marker} [{position}] {} | {} | {} | {coverage} | {} rows",
                manifest.contract.symbol,
                bar_type.label(),
                manifest.source_kind.label(),
                manifest
                    .files
                    .iter()
                    .find(|file| file.market_shape.bar_type == Some(bar_type))
                    .map(|file| file.row_count)
                    .unwrap_or_else(|| manifest.preferred_row_count_total()),
            ),
            _ => format!(
                "{marker} [{position}] {} | {} | {coverage} | {} rows",
                manifest.contract.symbol,
                manifest.source_kind.label(),
                manifest.preferred_row_count_total(),
            ),
        };
        if selected && self.focus == Focus::ReplayDataset {
            Line::from(Span::styled(
                row,
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ))
        } else if selected {
            Line::from(Span::styled(
                row,
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            ))
        } else {
            Line::from(Span::styled(row, Style::default().fg(Color::White)))
        }
    }

    #[cfg(feature = "replay")]
    fn replay_dataset_compact_row_line(
        &self,
        position: usize,
        index: usize,
        selected_bar_type: Option<BarType>,
    ) -> Line<'static> {
        let dataset = &self.replay_cache_library.datasets[index];
        let manifest = &dataset.manifest;
        let selected = self.replay_selected_option_is(index, selected_bar_type);
        let marker = if selected { ">" } else { " " };
        let source = match manifest.source_kind {
            crate::replay_cache::ReplayCacheSourceKind::ServerBars => "bars",
            crate::replay_cache::ReplayCacheSourceKind::RawTicks => "raw",
            crate::replay_cache::ReplayCacheSourceKind::Mixed => "mixed",
            crate::replay_cache::ReplayCacheSourceKind::DerivedBars => "derived",
            crate::replay_cache::ReplayCacheSourceKind::DomStream => "L2",
            crate::replay_cache::ReplayCacheSourceKind::LocalText => "text",
        };
        let coverage = manifest.coverage.start.format("%m-%d");
        let row = match (manifest.available_bar_shapes.len() > 1, selected_bar_type) {
            (true, Some(bar_type)) => format!(
                "{marker} [{position}] {} | {} | {source} | {coverage} | {}",
                manifest.contract.symbol,
                bar_type.label(),
                manifest
                    .files
                    .iter()
                    .find(|file| file.market_shape.bar_type == Some(bar_type))
                    .map(|file| file.row_count)
                    .unwrap_or_else(|| manifest.preferred_row_count_total()),
            ),
            _ => format!(
                "{marker} [{position}] {} | {source} | {coverage} | {}",
                manifest.contract.symbol,
                manifest.preferred_row_count_total(),
            ),
        };
        if selected && self.focus == Focus::ReplayDataset {
            Line::from(Span::styled(
                row,
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ))
        } else if selected {
            Line::from(Span::styled(
                row,
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            ))
        } else {
            Line::from(Span::styled(row, Style::default().fg(Color::White)))
        }
    }

    #[cfg(feature = "replay")]
    pub(in crate::app) fn replay_dataset_metadata_lines(&self) -> Vec<Line<'static>> {
        let Some(dataset) = self.replay_selected_dataset() else {
            let configured_path = &self.base_config.replay_file_path;
            return vec![
                Line::from("No cached contract selected."),
                Line::from("Select a cached row to inspect its metadata."),
                Line::from(""),
                replay_metadata_line(
                    "Local fallback",
                    if replay_dataset_file_metadata(&self.base_config.replay_file_path).is_some() {
                        "ready"
                    } else {
                        "missing"
                    },
                ),
                replay_metadata_line("File", display_path_name(configured_path)),
                Line::from("Enter on an empty search opens contract download."),
            ];
        };

        let manifest = &dataset.manifest;
        let raw_ticks =
            manifest.has_source_kind(crate::replay_cache::ReplayCacheSourceKind::RawTicks);
        let shapes = if raw_ticks && manifest.available_bar_shapes.is_empty() {
            "derived from raw ticks (time, tick-count, range)".to_string()
        } else {
            manifest.available_shapes_label()
        };
        let modes = if raw_ticks && manifest.available_chart_modes.is_empty() {
            "derived OHLC / Heikin Ashi".to_string()
        } else {
            manifest.available_chart_modes_label()
        };
        let mut lines = vec![
            replay_metadata_line("Instrument", manifest.instrument.symbol.clone()),
            replay_metadata_line("Contract", manifest.contract.symbol.clone()),
            replay_metadata_line(
                "Description",
                manifest
                    .instrument
                    .name
                    .clone()
                    .unwrap_or_else(|| manifest.display_name.clone()),
            ),
            replay_metadata_line("Dataset", manifest.display_name.clone()),
            replay_metadata_line(
                "Selected shape",
                self.replay_dataset_bar_type
                    .map(|bar_type| bar_type.label())
                    .unwrap_or_else(|| "raw ticks".to_string()),
            ),
            replay_metadata_line(
                "Provider",
                format!("{} / {}", manifest.provider.label(), manifest.env.label()),
            ),
            replay_metadata_line("Coverage", manifest.coverage.label()),
            replay_metadata_line("Source", manifest.source_kind.label()),
            replay_metadata_line("Rows", manifest.preferred_row_count_total().to_string()),
            replay_metadata_line("Granular", if raw_ticks { "yes" } else { "no" }),
            replay_metadata_line("Shapes", shapes),
            replay_metadata_line("Modes", modes),
            replay_metadata_line("Badges", manifest.badges_label()),
            replay_metadata_line("Manifest", dataset.manifest_path.display().to_string()),
        ];
        if !manifest.tags.is_empty() {
            lines.push(replay_metadata_line("Tags", manifest.tags.join(", ")));
        }
        if let Some(notes) = manifest.notes.as_deref() {
            lines.push(replay_metadata_line("Notes", notes.to_string()));
        }
        lines.push(Line::from(""));
        lines.push(Line::from("Enter/Right: replay setup"));
        lines.push(Line::from("Select row, then D: extend | V: saved views"));
        lines
    }

    #[cfg(feature = "replay")]
    pub(in crate::app) fn replay_dataset_metadata_compact_lines(&self) -> Vec<Line<'static>> {
        let Some(dataset) = self.replay_selected_dataset() else {
            return self.replay_dataset_metadata_lines();
        };
        let manifest = &dataset.manifest;
        let raw_ticks =
            manifest.has_source_kind(crate::replay_cache::ReplayCacheSourceKind::RawTicks);
        vec![
            replay_metadata_line("Contract", manifest.contract.symbol.clone()),
            replay_metadata_line("Source", manifest.source_kind.label()),
            replay_metadata_line(
                "Selected shape",
                self.replay_dataset_bar_type
                    .map(|bar_type| bar_type.label())
                    .unwrap_or_else(|| "raw ticks".to_string()),
            ),
            replay_metadata_line("Coverage", manifest.coverage.label()),
            replay_metadata_line("Rows", manifest.preferred_row_count_total().to_string()),
            replay_metadata_line("Granular", if raw_ticks { "yes" } else { "no" }),
            replay_metadata_line(
                "Shapes",
                if raw_ticks && manifest.available_bar_shapes.is_empty() {
                    "derived from raw ticks (time, tick-count, range)".to_string()
                } else {
                    manifest.available_shapes_label()
                },
            ),
            Line::from("Enter/Right: replay setup"),
            Line::from("Select row, then D/V for dataset actions"),
        ]
    }

    #[cfg(not(feature = "replay"))]
    pub(in crate::app) fn replay_dataset_metadata_lines(&self) -> Vec<Line<'static>> {
        vec![Line::from("Replay cache support is disabled.")]
    }

    #[cfg(not(feature = "replay"))]
    pub(in crate::app) fn replay_dataset_metadata_compact_lines(&self) -> Vec<Line<'static>> {
        vec![Line::from("Replay cache support is disabled.")]
    }

    pub(in crate::app) fn replay_dataset_library_compact_lines(&self) -> Vec<Line<'static>> {
        #[cfg(feature = "replay")]
        {
            let mut lines = vec![Line::from("Cached Contracts")];
            lines.push(Line::from(format!(
                "Search: {}{}",
                if self.replay_instrument_query.is_empty() {
                    "<all>".to_string()
                } else {
                    self.replay_instrument_query.clone()
                },
                if self.focus == Focus::ReplayInstrumentQuery {
                    " *"
                } else {
                    ""
                }
            )));
            let indices = self.replay_filtered_dataset_indices();
            let options = self.replay_dataset_options();
            if options.is_empty() {
                lines.extend([
                    Line::from("No cached contract matches."),
                    Line::from("Enter: search/download | Tab: run setup"),
                ]);
                return lines;
            }

            lines.push(Line::from(format!(
                "{} cached | selected {}",
                indices.len(),
                self.replay_selected_choice_label()
            )));
            lines.push(Line::from("Up/Down select shape | Enter/Right setup"));
            const VISIBLE_DATASETS: usize = 8;
            let selected_position = self.replay_selected_option_position(&options).unwrap_or(0);
            let visible_start = selected_position
                .saturating_sub(VISIBLE_DATASETS - 1)
                .min(options.len().saturating_sub(VISIBLE_DATASETS));
            for (position, (index, bar_type)) in options
                .iter()
                .copied()
                .enumerate()
                .skip(visible_start)
                .take(VISIBLE_DATASETS)
            {
                lines.push(self.replay_dataset_compact_row_line(position + 1, index, bar_type));
            }
            lines.push(Line::from(if self.focus == Focus::ReplayDataset {
                "N download | D extend | V views"
            } else {
                "Select row: N/D/V actions"
            }));
            lines
        }

        #[cfg(not(feature = "replay"))]
        {
            vec![Line::from("Replay cache support is disabled.")]
        }
    }
    pub(in crate::app) fn replay_dataset_library_lines(&self) -> Vec<Line<'static>> {
        self.replay_cache_library_lines()
    }
    #[cfg(feature = "replay")]
    fn replay_cache_library_lines(&self) -> Vec<Line<'static>> {
        let mut lines = vec![
            Line::from("Cached Instruments / Contracts"),
            Line::from(format!(
                "Cache root: {}",
                self.base_config.replay_cache_dir.display()
            )),
            styled_line(
                format!(
                    "Search instruments: {}",
                    if self.replay_instrument_query.is_empty() {
                        "<all>"
                    } else {
                        &self.replay_instrument_query
                    }
                ),
                self.focus == Focus::ReplayInstrumentQuery,
            ),
        ];

        let indices = self.replay_filtered_dataset_indices();
        if indices.is_empty() {
            lines.extend([
                Line::from(if self.replay_cache_library.datasets.is_empty() {
                    "Status: no manifest.json datasets found"
                } else {
                    "Status: no cached contract matches the search"
                }),
                Line::from(
                    "Enter searches/downloads when empty; Tab reviews run setup.",
                ),
                Line::from(
                    "The Replay downloader uses read-only REST and market-data history without user or order streams.",
                ),
            ]);
            if !self.replay_cache_library.warnings.is_empty() {
                lines.push(Line::from(format!(
                    "Manifest warnings: {}",
                    self.replay_cache_library.warnings.len()
                )));
            }
            return lines;
        }

        let selected = self.replay_selected_dataset();
        let options = self.replay_dataset_options();
        let selection_hint = if options.len() == indices.len() {
            "Up/Down selects a cached contract; Enter/Right opens replay setup."
        } else {
            "Up/Down selects a cached contract shape; Enter/Right opens replay setup."
        };
        lines.push(Line::from(format!(
            "Status: {} cached contract(s), selected {}",
            indices.len(),
            if selected.is_some() {
                self.replay_selected_choice_label()
            } else {
                "none".to_string()
            }
        )));
        lines.push(Line::from(selection_hint));
        lines.push(Line::from(if self.focus == Focus::ReplayDataset {
            "N downloads from the list; D extends; V manages saved ranges."
        } else {
            "Select a row first; N/D/V manage the selected dataset."
        }));

        const VISIBLE_DATASETS: usize = 8;
        let selected_position = self.replay_selected_option_position(&options).unwrap_or(0);
        let visible_start = selected_position
            .saturating_sub(VISIBLE_DATASETS - 1)
            .min(options.len().saturating_sub(VISIBLE_DATASETS));
        let visible_end = (visible_start + VISIBLE_DATASETS).min(options.len());
        lines.push(Line::from(format!(
            "Showing cached shapes {}-{} of {}",
            visible_start + 1,
            visible_end,
            options.len()
        )));
        for (position, (index, bar_type)) in options
            .iter()
            .copied()
            .enumerate()
            .skip(visible_start)
            .take(VISIBLE_DATASETS)
        {
            lines.push(self.replay_dataset_row_line(position + 1, index, bar_type));
        }
        for warning in self.replay_cache_library.warnings.iter().take(2) {
            lines.push(Line::from(format!("Warning: {warning}")));
        }
        lines
    }

    #[cfg(not(feature = "replay"))]
    fn replay_cache_library_lines(&self) -> Vec<Line<'static>> {
        Vec::new()
    }
}
