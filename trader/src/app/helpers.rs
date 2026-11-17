fn edit_string(target: &mut String, key: KeyEvent) {
    match key.code {
        KeyCode::Backspace => {
            target.pop();
        }
        KeyCode::Char(ch)
            if !key.modifiers.contains(KeyModifiers::CONTROL)
                && !key.modifiers.contains(KeyModifiers::ALT) =>
        {
            target.push(ch);
        }
        _ => {}
    }
}

fn styled_line(text: String, focused: bool) -> Line<'static> {
    if focused {
        Line::from(Span::styled(
            text,
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ))
    } else {
        Line::from(text)
    }
}

fn focused_list_state(focused: bool, selected: usize, len: usize) -> ListState {
    let selected = if focused && selected < len {
        Some(selected)
    } else {
        None
    };
    ListState::default().with_selected(selected)
}

fn focused_paragraph_scroll_offset(lines: &[Line<'_>], area: Rect) -> u16 {
    let visible_rows = area.height.saturating_sub(2) as usize;
    if visible_rows == 0 {
        return 0;
    }

    let Some(focused_index) = focused_line_index(lines) else {
        return 0;
    };

    let inner_width = area.width.saturating_sub(2) as usize;
    let focused_top = lines[..focused_index]
        .iter()
        .map(|line| wrapped_line_height(line, inner_width))
        .sum::<usize>();
    let focused_height = wrapped_line_height(&lines[focused_index], inner_width);
    let total_height = lines
        .iter()
        .map(|line| wrapped_line_height(line, inner_width))
        .sum::<usize>();

    let max_offset = total_height.saturating_sub(visible_rows);
    let desired_offset = if focused_height > visible_rows {
        focused_top
    } else {
        focused_top
            .saturating_add(focused_height)
            .saturating_sub(visible_rows)
    };

    desired_offset.min(max_offset).min(u16::MAX as usize) as u16
}

fn focused_line_index(lines: &[Line<'_>]) -> Option<usize> {
    lines.iter().position(|line| {
        line.spans
            .iter()
            .any(|span| span.style.fg == Some(Color::Black) && span.style.bg == Some(Color::Cyan))
    })
}

fn wrapped_line_height(line: &Line<'_>, width: usize) -> usize {
    if width == 0 {
        return 1;
    }
    line.width().max(1).div_ceil(width)
}

fn pnl_style(value: Option<f64>) -> Style {
    match value {
        Some(value) if value > 0.0 => Style::default().fg(Color::Green),
        Some(value) if value < 0.0 => Style::default().fg(Color::Red),
        _ => Style::default(),
    }
}

fn format_money(value: Option<f64>) -> String {
    match value {
        Some(value) => format!("{value:.2}"),
        None => "n/a".to_string(),
    }
}

fn format_tick_value(value: f64) -> String {
    if (value - value.round()).abs() < 1e-9 {
        format!("{value:.0}")
    } else {
        format!("{value:.2}")
    }
}

fn format_signed_tick_value(value: f64) -> String {
    if value > 0.0 {
        format!("+{}", format_tick_value(value))
    } else {
        format_tick_value(value)
    }
}

fn format_auto_trail_preview(auto_trail: DisplayedAutoTrail) -> String {
    let initial_stop = if auto_trail.has_fixed_stop {
        format!(
            "fixed SL {} ticks",
            format_signed_tick_value(auto_trail.initial_stop_ticks_from_entry)
        )
    } else {
        format!(
            "broker initial SL {} ticks",
            format_signed_tick_value(auto_trail.initial_stop_ticks_from_entry)
        )
    };
    format!(
        "Auto Trail Preview: {}; arms after +{} ticks; first trail {} ticks from entry",
        initial_stop,
        format_tick_value(auto_trail.trigger_ticks),
        format_signed_tick_value(auto_trail.first_stop_ticks_from_entry),
    )
}

fn format_auto_trail_live(auto_trail: DisplayedAutoTrail) -> Option<String> {
    Some(format!(
        "Auto Trail Live: initial stop {}; arm at {}; first trail {}",
        format_money(auto_trail.initial_stop_price),
        format_money(auto_trail.trigger_price),
        format_money(auto_trail.first_stop_price),
    ))
    .filter(|_| {
        auto_trail.initial_stop_price.is_some()
            && auto_trail.trigger_price.is_some()
            && auto_trail.first_stop_price.is_some()
    })
}

fn format_signed_money(value: Option<f64>) -> String {
    match value {
        Some(value) if value > 0.0 => format!("+{value:.2}"),
        Some(value) => format!("{value:.2}"),
        None => "n/a".to_string(),
    }
}

fn format_quantity(value: Option<f64>) -> String {
    match value {
        Some(value) => format!("{value:.2}"),
        None => "n/a".to_string(),
    }
}

fn format_latency_ms(value: Option<u64>) -> String {
    match value {
        Some(value) => format!("{value}ms"),
        None => "n/a".to_string(),
    }
}

fn format_age_ms(value: Option<u64>) -> String {
    match value {
        Some(value) if value >= 1_000 => format!("{:.1}s", value as f64 / 1_000.0),
        Some(value) => format!("{value}ms"),
        None => "n/a".to_string(),
    }
}

fn format_latency_group(
    submit: Option<u64>,
    seen: Option<u64>,
    ack: Option<u64>,
    fill: Option<u64>,
) -> String {
    format!(
        "sub {} | seen {} | ack {} | fill {}",
        format_latency_ms(submit),
        format_latency_ms(seen),
        format_latency_ms(ack),
        format_latency_ms(fill),
    )
}

#[derive(Debug, Clone, Copy)]
struct OverlaySegment {
    start: (f64, f64),
    end: (f64, f64),
    color: Color,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OverlayGlyphKind {
    BuyMarker,
    SellMarker,
    BullishCross,
    BearishCross,
    GateBullishCross,
    GateBearishCross,
}

#[derive(Debug, Clone, Copy)]
struct OverlayGlyph {
    center: (f64, f64),
    color: Color,
    kind: OverlayGlyphKind,
}

#[derive(Debug, Clone, Default)]
struct DashboardVisualOverlay {
    label: String,
    indicator_segments: Vec<OverlaySegment>,
    glyphs: Vec<OverlayGlyph>,
}

fn trade_marker_matches_selection(
    marker: &TradeMarker,
    selected_account_id: Option<i64>,
    market: &MarketSnapshot,
) -> bool {
    let account_matches = selected_account_id
        .zip(marker.account_id)
        .map(|(selected, marker_account)| selected == marker_account)
        .unwrap_or(true);
    if !account_matches {
        return false;
    }

    if marker.contract_id.is_none() && marker.contract_name.is_none() {
        return true;
    }

    let contract_id_matches = marker
        .contract_id
        .zip(market.contract_id)
        .map(|(marker_contract_id, market_contract_id)| marker_contract_id == market_contract_id)
        .unwrap_or(false);
    let contract_name_matches = marker
        .contract_name
        .as_deref()
        .zip(market.contract_name.as_deref())
        .map(|(marker_contract_name, market_contract_name)| {
            marker_contract_name.eq_ignore_ascii_case(market_contract_name)
        })
        .unwrap_or(false);

    contract_id_matches || contract_name_matches
}

fn bool_label(value: bool) -> &'static str {
    if value {
        "on"
    } else {
        "off"
    }
}

fn append_overlay_series_segments(
    values: &[f64],
    visible_start: usize,
    color: Color,
    segments: &mut Vec<OverlaySegment>,
) {
    let mut previous: Option<(f64, f64)> = None;
    for (idx, value) in values.iter().copied().enumerate() {
        if !value.is_finite() {
            previous = None;
            continue;
        }

        let current = (idx as f64, value);
        if let Some(start) = previous.filter(|_| idx > visible_start) {
            segments.push(OverlaySegment {
                start: (start.0 - visible_start as f64, start.1),
                end: (current.0 - visible_start as f64, current.1),
                color,
            });
        }
        previous = Some(current);
    }
}

fn append_directional_ema_gate_overlay(
    gate: &crate::strategies::ema_crossover_gate::EmaCrossoverGateConfig,
    bars: &[crate::broker::Bar],
    closes: &[f64],
    visible_start: usize,
    overlay: &mut DashboardVisualOverlay,
) -> bool {
    if !gate.enabled || bars.len() < 2 {
        return false;
    }

    let fast = ema_series(closes, gate.fast_length.max(1));
    let slow = ema_series(closes, gate.slow_length.max(1));
    append_overlay_series_segments(
        &fast,
        visible_start,
        Color::LightCyan,
        &mut overlay.indicator_segments,
    );
    append_overlay_series_segments(
        &slow,
        visible_start,
        Color::LightMagenta,
        &mut overlay.indicator_segments,
    );

    let warmup_bars = gate.warmup_bars();
    for idx in visible_start.max(1)..closes.len() {
        if idx + 1 < warmup_bars {
            continue;
        }
        let prev_fast = fast[idx - 1];
        let curr_fast = fast[idx];
        let prev_slow = slow[idx - 1];
        let curr_slow = slow[idx];
        if !prev_fast.is_finite()
            || !curr_fast.is_finite()
            || !prev_slow.is_finite()
            || !curr_slow.is_finite()
        {
            continue;
        }

        let center = ((idx - visible_start) as f64, (curr_fast + curr_slow) / 2.0);
        if crossed_above(prev_fast, prev_slow, curr_fast, curr_slow) {
            overlay.glyphs.push(OverlayGlyph {
                center,
                color: Color::Cyan,
                kind: OverlayGlyphKind::GateBullishCross,
            });
        } else if crossed_below(prev_fast, prev_slow, curr_fast, curr_slow) {
            overlay.glyphs.push(OverlayGlyph {
                center,
                color: Color::Magenta,
                kind: OverlayGlyphKind::GateBearishCross,
            });
        }
    }

    true
}

fn crossed_above(prev_a: f64, prev_b: f64, curr_a: f64, curr_b: f64) -> bool {
    prev_a <= prev_b && curr_a > curr_b
}

fn crossed_below(prev_a: f64, prev_b: f64, curr_a: f64, curr_b: f64) -> bool {
    prev_a >= prev_b && curr_a < curr_b
}

fn mask(value: &str) -> String {
    if value.is_empty() {
        String::new()
    } else {
        "*".repeat(value.len().min(16))
    }
}

fn display_token_override(focused: bool, value: &str) -> String {
    if value.is_empty() {
        return String::new();
    }
    if focused || value.len() <= 18 {
        return value.to_string();
    }
    format!("{}...{}", &value[..8], &value[value.len() - 6..])
}

fn toggle_bool(target: &mut bool, key: KeyEvent) -> bool {
    match key.code {
        KeyCode::Left | KeyCode::Right | KeyCode::Enter | KeyCode::Char(' ') => {
            *target = !*target;
            true
        }
        _ => false,
    }
}

fn adjust_usize(target: &mut usize, key: KeyEvent, min: usize, step: usize) -> bool {
    match key.code {
        KeyCode::Left => {
            *target = target.saturating_sub(step).max(min);
            true
        }
        KeyCode::Right | KeyCode::Enter | KeyCode::Char(' ') => {
            *target = target.saturating_add(step).max(min);
            true
        }
        _ => false,
    }
}

fn adjust_float(target: &mut f64, key: KeyEvent, min: f64, step: f64) -> bool {
    match key.code {
        KeyCode::Left => {
            *target = (*target - step).max(min);
            true
        }
        KeyCode::Right | KeyCode::Enter | KeyCode::Char(' ') => {
            *target = (*target + step).max(min);
            true
        }
        _ => false,
    }
}

fn edit_strategy_usize(
    draft: &mut Option<NumericInputState>,
    focus: Focus,
    target: &mut usize,
    key: KeyEvent,
    min: usize,
    step: usize,
) -> bool {
    if matches!(
        key.code,
        KeyCode::Left | KeyCode::Right | KeyCode::Enter | KeyCode::Char(' ')
    ) {
        *draft = None;
        return adjust_usize(target, key, min, step);
    }

    match key.code {
        KeyCode::Backspace => {
            let next = numeric_backspace(draft, focus, &target.to_string());
            if let Some(value) = next.and_then(|value| value.parse::<usize>().ok()) {
                *target = value.max(min);
                return true;
            }
        }
        KeyCode::Char(ch)
            if ch.is_ascii_digit()
                && !key.modifiers.contains(KeyModifiers::CONTROL)
                && !key.modifiers.contains(KeyModifiers::ALT) =>
        {
            let next = numeric_append(draft, focus, ch, false);
            if let Ok(value) = next.parse::<usize>() {
                *target = value.max(min);
                return true;
            }
        }
        _ => {}
    }
    false
}

fn edit_strategy_i32(
    draft: &mut Option<NumericInputState>,
    focus: Focus,
    target: &mut i32,
    key: KeyEvent,
    min: i32,
    step: i32,
) -> bool {
    if matches!(
        key.code,
        KeyCode::Left | KeyCode::Right | KeyCode::Enter | KeyCode::Char(' ')
    ) {
        *draft = None;
        match key.code {
            KeyCode::Left => {
                *target = target.saturating_sub(step).max(min);
                return true;
            }
            KeyCode::Right | KeyCode::Enter | KeyCode::Char(' ') => {
                *target = target.saturating_add(step).max(min);
                return true;
            }
            _ => return false,
        }
    }

    match key.code {
        KeyCode::Backspace => {
            let next = numeric_backspace(draft, focus, &target.to_string());
            if let Some(value) = next.and_then(|value| value.parse::<i32>().ok()) {
                *target = value.max(min);
                return true;
            }
        }
        KeyCode::Char(ch)
            if ch.is_ascii_digit()
                && !key.modifiers.contains(KeyModifiers::CONTROL)
                && !key.modifiers.contains(KeyModifiers::ALT) =>
        {
            let next = numeric_append(draft, focus, ch, false);
            if let Ok(value) = next.parse::<i32>() {
                *target = value.max(min);
                return true;
            }
        }
        _ => {}
    }
    false
}

fn edit_strategy_float(
    draft: &mut Option<NumericInputState>,
    focus: Focus,
    target: &mut f64,
    key: KeyEvent,
    min: f64,
    step: f64,
) -> bool {
    if matches!(
        key.code,
        KeyCode::Left | KeyCode::Right | KeyCode::Enter | KeyCode::Char(' ')
    ) {
        *draft = None;
        return adjust_float(target, key, min, step);
    }

    match key.code {
        KeyCode::Backspace => {
            let current = format_float_input(*target);
            let next = numeric_backspace(draft, focus, &current);
            if let Some(value) = parse_float_input(next.as_deref()) {
                *target = value.max(min);
                return true;
            }
        }
        KeyCode::Char(ch)
            if !key.modifiers.contains(KeyModifiers::CONTROL)
                && !key.modifiers.contains(KeyModifiers::ALT) =>
        {
            if ch.is_ascii_digit() || ch == '.' {
                let next = numeric_append(draft, focus, ch, true);
                if let Some(value) = parse_float_input(Some(next.as_str())) {
                    *target = value.max(min);
                    return true;
                }
            }
        }
        _ => {}
    }
    false
}

fn numeric_append(
    draft: &mut Option<NumericInputState>,
    focus: Focus,
    ch: char,
    allow_decimal: bool,
) -> String {
    let entry = match draft {
        Some(entry) if entry.focus == focus => entry,
        _ => {
            *draft = Some(NumericInputState {
                focus,
                value: String::new(),
            });
            draft.as_mut().expect("draft just inserted")
        }
    };

    if ch == '.' {
        if !allow_decimal || entry.value.contains('.') {
            return entry.value.clone();
        }
        if entry.value.is_empty() {
            entry.value.push('0');
        }
    }
    entry.value.push(ch);
    entry.value.clone()
}

fn numeric_backspace(
    draft: &mut Option<NumericInputState>,
    focus: Focus,
    current: &str,
) -> Option<String> {
    let entry = match draft {
        Some(entry) if entry.focus == focus => entry,
        _ => {
            *draft = Some(NumericInputState {
                focus,
                value: current.to_string(),
            });
            draft.as_mut().expect("draft just inserted")
        }
    };
    entry.value.pop();
    Some(entry.value.clone())
}

fn format_float_input(value: f64) -> String {
    if (value.fract()).abs() < f64::EPSILON {
        format!("{value:.0}")
    } else {
        let mut text = value.to_string();
        while text.contains('.') && text.ends_with('0') {
            text.pop();
        }
        if text.ends_with('.') {
            text.push('0');
        }
        text
    }
}

fn parse_float_input(value: Option<&str>) -> Option<f64> {
    let raw = value?;
    if raw.is_empty() {
        return None;
    }
    if raw == "." {
        return Some(0.0);
    }
    raw.parse::<f64>().ok()
}

impl App {
    fn dashboard_visual_overlay_label(&self) -> String {
        if !self.dashboard_visuals_enabled {
            return "off [v toggles]".to_string();
        }

        match self.strategy.kind {
            StrategyKind::Native => match self.strategy.native_strategy {
                NativeStrategyKind::EmaCross if self.strategy.native_ema.direction_gate.enabled => {
                    "on | EMA + direction gate + fills".to_string()
                }
                NativeStrategyKind::EmaCross => "on | EMA fast/slow + fills".to_string(),
                NativeStrategyKind::HmaCross
                    if self.strategy.native_hma_cross.direction_gate.enabled =>
                {
                    "on | HMA + direction gate + fills".to_string()
                }
                NativeStrategyKind::HmaCross => "on | HMA fast/slow + fills".to_string(),
                NativeStrategyKind::HeikinAshiColor => "on | Heikin-Ashi color + fills".to_string(),
                NativeStrategyKind::VolumeAdaptiveHmaCross => {
                    let config = &self.strategy.native_volume_hma_cross;
                    if config.ema_gate.enabled || config.hma_cross.direction_gate.enabled {
                        "on | volume HMA + EMA gate(s) + fills".to_string()
                    } else {
                        "on | volume-adaptive HMA + fills".to_string()
                    }
                }
                NativeStrategyKind::VolumeAdaptiveEmaCross => {
                    let config = &self.strategy.native_volume_ema_cross;
                    if config.ema_gate.enabled || config.ema_cross.direction_gate.enabled {
                        "on | volume EMA + EMA gate(s) + fills".to_string()
                    } else {
                        "on | volume-adaptive EMA + fills".to_string()
                    }
                }
                NativeStrategyKind::HmaAngle => "on | HMA cross map + fills".to_string(),
                NativeStrategyKind::Adx => "on | ADX/+DI/-DI + fills".to_string(),
            },
            _ => "on | fills only".to_string(),
        }
    }

    fn build_dashboard_visual_overlay(
        &self,
        bars: &[crate::broker::Bar],
        visible_start: usize,
        buy_marker_points: &[(f64, f64)],
        sell_marker_points: &[(f64, f64)],
    ) -> DashboardVisualOverlay {
        let mut overlay = DashboardVisualOverlay::default();
        overlay.glyphs.extend(
            buy_marker_points
                .iter()
                .copied()
                .map(|center| OverlayGlyph {
                    center,
                    color: Color::Cyan,
                    kind: OverlayGlyphKind::BuyMarker,
                }),
        );
        overlay.glyphs.extend(
            sell_marker_points
                .iter()
                .copied()
                .map(|center| OverlayGlyph {
                    center,
                    color: Color::Magenta,
                    kind: OverlayGlyphKind::SellMarker,
                }),
        );

        if self.strategy.kind != StrategyKind::Native || bars.len() < 2 {
            overlay.label = "fills".to_string();
            return overlay;
        }

        let close = bars.iter().map(|bar| bar.close).collect::<Vec<_>>();
        match self.strategy.native_strategy {
            NativeStrategyKind::EmaCross => {
                let fast = ema_series(&close, self.strategy.native_ema.fast_length.max(1));
                let slow = ema_series(&close, self.strategy.native_ema.slow_length.max(1));
                append_overlay_series_segments(
                    &fast,
                    visible_start,
                    Color::Cyan,
                    &mut overlay.indicator_segments,
                );
                append_overlay_series_segments(
                    &slow,
                    visible_start,
                    Color::Yellow,
                    &mut overlay.indicator_segments,
                );
                let has_direction_gate = append_directional_ema_gate_overlay(
                    &self.strategy.native_ema.direction_gate,
                    bars,
                    &close,
                    visible_start,
                    &mut overlay,
                );

                let warmup_bars = self.strategy.native_ema.warmup_bars();
                for idx in visible_start.max(1)..close.len() {
                    if idx + 1 < warmup_bars {
                        continue;
                    }
                    let prev_fast = fast[idx - 1];
                    let curr_fast = fast[idx];
                    let prev_slow = slow[idx - 1];
                    let curr_slow = slow[idx];
                    if !prev_fast.is_finite()
                        || !curr_fast.is_finite()
                        || !prev_slow.is_finite()
                        || !curr_slow.is_finite()
                    {
                        continue;
                    }

                    let center = ((idx - visible_start) as f64, (curr_fast + curr_slow) / 2.0);
                    let bullish_cross = crossed_above(prev_fast, prev_slow, curr_fast, curr_slow);
                    let bearish_cross = crossed_below(prev_fast, prev_slow, curr_fast, curr_slow);
                    let show_bullish = if self.strategy.native_ema.inverted {
                        bearish_cross
                    } else {
                        bullish_cross
                    };
                    let show_bearish = if self.strategy.native_ema.inverted {
                        bullish_cross
                    } else {
                        bearish_cross
                    };
                    if show_bullish {
                        overlay.glyphs.push(OverlayGlyph {
                            center,
                            color: Color::Green,
                            kind: OverlayGlyphKind::BullishCross,
                        });
                    } else if show_bearish {
                        overlay.glyphs.push(OverlayGlyph {
                            center,
                            color: Color::Red,
                            kind: OverlayGlyphKind::BearishCross,
                        });
                    }
                }

                overlay.label = if has_direction_gate {
                    "ema + gate".to_string()
                } else {
                    "ema".to_string()
                };
            }
            NativeStrategyKind::HmaCross => {
                let fast = hma_series(&close, self.strategy.native_hma_cross.fast_length.max(1));
                let slow = hma_series(&close, self.strategy.native_hma_cross.slow_length.max(1));
                append_overlay_series_segments(
                    &fast,
                    visible_start,
                    Color::Cyan,
                    &mut overlay.indicator_segments,
                );
                append_overlay_series_segments(
                    &slow,
                    visible_start,
                    Color::Yellow,
                    &mut overlay.indicator_segments,
                );
                let has_direction_gate = append_directional_ema_gate_overlay(
                    &self.strategy.native_hma_cross.direction_gate,
                    bars,
                    &close,
                    visible_start,
                    &mut overlay,
                );

                let warmup_bars = self.strategy.native_hma_cross.warmup_bars();
                for idx in visible_start.max(1)..close.len() {
                    if idx + 1 < warmup_bars {
                        continue;
                    }
                    let prev_fast = fast[idx - 1];
                    let curr_fast = fast[idx];
                    let prev_slow = slow[idx - 1];
                    let curr_slow = slow[idx];
                    if !prev_fast.is_finite()
                        || !curr_fast.is_finite()
                        || !prev_slow.is_finite()
                        || !curr_slow.is_finite()
                    {
                        continue;
                    }

                    let center = ((idx - visible_start) as f64, (curr_fast + curr_slow) / 2.0);
                    let bullish_cross = crossed_above(prev_fast, prev_slow, curr_fast, curr_slow);
                    let bearish_cross = crossed_below(prev_fast, prev_slow, curr_fast, curr_slow);
                    let show_bullish = if self.strategy.native_hma_cross.inverted {
                        bearish_cross
                    } else {
                        bullish_cross
                    };
                    let show_bearish = if self.strategy.native_hma_cross.inverted {
                        bullish_cross
                    } else {
                        bearish_cross
                    };
                    if show_bullish {
                        overlay.glyphs.push(OverlayGlyph {
                            center,
                            color: Color::Green,
                            kind: OverlayGlyphKind::BullishCross,
                        });
                    } else if show_bearish {
                        overlay.glyphs.push(OverlayGlyph {
                            center,
                            color: Color::Red,
                            kind: OverlayGlyphKind::BearishCross,
                        });
                    }
                }

                overlay.label = if has_direction_gate {
                    "hma x + gate".to_string()
                } else {
                    "hma x".to_string()
                };
            }
            NativeStrategyKind::HeikinAshiColor => {
                let heikin_bars = transform_bars_for_candle_mode(bars, CandleMode::HeikinAshi);
                for idx in visible_start.max(1)..heikin_bars.len() {
                    let previous = &heikin_bars[idx - 1];
                    let current = &heikin_bars[idx];
                    let previous_green = previous.close > previous.open;
                    let previous_red = previous.close < previous.open;
                    let current_green = current.close > current.open;
                    let current_red = current.close < current.open;
                    let center = ((idx - visible_start) as f64, current.close);
                    if current_green && !previous_green {
                        overlay.glyphs.push(OverlayGlyph {
                            center,
                            color: if self.strategy.native_heikin_ashi.inverted {
                                Color::Red
                            } else {
                                Color::Green
                            },
                            kind: OverlayGlyphKind::BullishCross,
                        });
                    } else if current_red && !previous_red {
                        overlay.glyphs.push(OverlayGlyph {
                            center,
                            color: if self.strategy.native_heikin_ashi.inverted {
                                Color::Green
                            } else {
                                Color::Red
                            },
                            kind: OverlayGlyphKind::BearishCross,
                        });
                    }
                }
                overlay.label = "heikin-ashi".to_string();
            }
            NativeStrategyKind::VolumeAdaptiveHmaCross => {
                let config = &self.strategy.native_volume_hma_cross;
                let fast = hma_series(&close, config.hma_cross.fast_length.max(1));
                let slow = hma_series(&close, config.hma_cross.slow_length.max(1));
                append_overlay_series_segments(
                    &fast,
                    visible_start,
                    Color::Cyan,
                    &mut overlay.indicator_segments,
                );
                append_overlay_series_segments(
                    &slow,
                    visible_start,
                    Color::Yellow,
                    &mut overlay.indicator_segments,
                );
                if config.ema_gate.enabled {
                    let gate_ema = ema_series(&close, config.ema_gate.ema_length.max(1));
                    append_overlay_series_segments(
                        &gate_ema,
                        visible_start,
                        Color::Magenta,
                        &mut overlay.indicator_segments,
                    );
                }
                let has_direction_gate = append_directional_ema_gate_overlay(
                    &config.hma_cross.direction_gate,
                    bars,
                    &close,
                    visible_start,
                    &mut overlay,
                );
                let warmup_bars = config.warmup_bars();
                for idx in visible_start.max(1)..close.len() {
                    if idx + 1 < warmup_bars {
                        continue;
                    }
                    let prev_fast = fast[idx - 1];
                    let curr_fast = fast[idx];
                    let prev_slow = slow[idx - 1];
                    let curr_slow = slow[idx];
                    if !prev_fast.is_finite()
                        || !curr_fast.is_finite()
                        || !prev_slow.is_finite()
                        || !curr_slow.is_finite()
                    {
                        continue;
                    }
                    let center = ((idx - visible_start) as f64, (curr_fast + curr_slow) / 2.0);
                    let bullish_cross = crossed_above(prev_fast, prev_slow, curr_fast, curr_slow);
                    let bearish_cross = crossed_below(prev_fast, prev_slow, curr_fast, curr_slow);
                    let volume_inverted = config.volume_regime.should_invert(&bars[..=idx]);
                    let ema_inverted = config.ema_gate.evaluate(&bars[..=idx]).inverted;
                    let show_bullish = if config.hma_cross.inverted ^ volume_inverted ^ ema_inverted
                    {
                        bearish_cross
                    } else {
                        bullish_cross
                    };
                    let show_bearish = if config.hma_cross.inverted ^ volume_inverted ^ ema_inverted
                    {
                        bullish_cross
                    } else {
                        bearish_cross
                    };
                    if show_bullish {
                        overlay.glyphs.push(OverlayGlyph {
                            center,
                            color: Color::Green,
                            kind: OverlayGlyphKind::BullishCross,
                        });
                    } else if show_bearish {
                        overlay.glyphs.push(OverlayGlyph {
                            center,
                            color: Color::Red,
                            kind: OverlayGlyphKind::BearishCross,
                        });
                    }
                }
                overlay.label = match (config.ema_gate.enabled, has_direction_gate) {
                    (true, true) => "hma+rvol+ema+dir".to_string(),
                    (true, false) => "hma+rvol+ema".to_string(),
                    (false, true) => "hma+rvol+dir".to_string(),
                    (false, false) => "hma+rvol".to_string(),
                };
            }
            NativeStrategyKind::VolumeAdaptiveEmaCross => {
                // Keep the compact overlay intentionally separate from the
                // legacy EMA path; detailed gate values remain in strategy
                // diagnostics and replay artifacts.
                let config = &self.strategy.native_volume_ema_cross;
                let fast = ema_series(&close, config.ema_cross.fast_length.max(1));
                let slow = ema_series(&close, config.ema_cross.slow_length.max(1));
                append_overlay_series_segments(
                    &fast,
                    visible_start,
                    Color::Cyan,
                    &mut overlay.indicator_segments,
                );
                append_overlay_series_segments(
                    &slow,
                    visible_start,
                    Color::Yellow,
                    &mut overlay.indicator_segments,
                );
                let has_direction_gate = append_directional_ema_gate_overlay(
                    &config.ema_cross.direction_gate,
                    bars,
                    &close,
                    visible_start,
                    &mut overlay,
                );
                overlay.label = match (config.ema_gate.enabled, has_direction_gate) {
                    (true, true) => "ema+rvol+2gates".to_string(),
                    (true, false) => "ema+rvol+gate".to_string(),
                    (false, true) => "ema+rvol+dir".to_string(),
                    (false, false) => "ema+rvol".to_string(),
                };
            }
            NativeStrategyKind::HmaAngle => {
                let hma = zero_lag_hma_series(&close, self.strategy.native_hma.hma_length.max(1));
                append_overlay_series_segments(
                    &hma,
                    visible_start,
                    Color::Yellow,
                    &mut overlay.indicator_segments,
                );

                for idx in visible_start.max(1)..close.len() {
                    let prev_close = close[idx - 1];
                    let curr_close = close[idx];
                    let prev_hma = hma[idx - 1];
                    let curr_hma = hma[idx];
                    if !prev_close.is_finite()
                        || !curr_close.is_finite()
                        || !prev_hma.is_finite()
                        || !curr_hma.is_finite()
                    {
                        continue;
                    }

                    let center = ((idx - visible_start) as f64, (curr_close + curr_hma) / 2.0);
                    if crossed_above(prev_close, prev_hma, curr_close, curr_hma) {
                        overlay.glyphs.push(OverlayGlyph {
                            center,
                            color: Color::Green,
                            kind: OverlayGlyphKind::BullishCross,
                        });
                    } else if crossed_below(prev_close, prev_hma, curr_close, curr_hma) {
                        overlay.glyphs.push(OverlayGlyph {
                            center,
                            color: Color::Red,
                            kind: OverlayGlyphKind::BearishCross,
                        });
                    }
                }

                overlay.label = "hma".to_string();
            }
            NativeStrategyKind::Adx => {
                // ADX is rendered in the strategy diagnostics; the price
                // overlay stays uncluttered because its score is not on the
                // same scale as price.
                overlay.label = "adx".to_string();
            }
        }

        overlay
    }

    fn draw_overlay_glyph(
        &self,
        ctx: &mut ratatui::widgets::canvas::Context<'_>,
        glyph: OverlayGlyph,
        dx: f64,
        dy: f64,
    ) {
        let (x, y) = glyph.center;
        match glyph.kind {
            OverlayGlyphKind::BuyMarker => {
                draw_triangle_glyph(ctx, x, y, dx, dy, true, glyph.color);
            }
            OverlayGlyphKind::SellMarker => {
                draw_triangle_glyph(ctx, x, y, dx, dy, false, glyph.color);
            }
            OverlayGlyphKind::BullishCross => {
                draw_triangle_glyph(ctx, x, y, dx, dy, true, glyph.color);
            }
            OverlayGlyphKind::BearishCross => {
                draw_triangle_glyph(ctx, x, y, dx, dy, false, glyph.color);
            }
            OverlayGlyphKind::GateBullishCross | OverlayGlyphKind::GateBearishCross => {
                draw_gate_cross_glyph(ctx, x, y, dx, dy, glyph.color);
            }
        }
    }
}

fn draw_gate_cross_glyph(
    ctx: &mut ratatui::widgets::canvas::Context<'_>,
    x: f64,
    y: f64,
    dx: f64,
    dy: f64,
    color: Color,
) {
    let marker_dx = dx * 0.7;
    let marker_dy = dy * 0.7;
    ctx.draw(&CanvasLine {
        x1: x - marker_dx,
        y1: y - marker_dy,
        x2: x + marker_dx,
        y2: y + marker_dy,
        color,
    });
    ctx.draw(&CanvasLine {
        x1: x - marker_dx,
        y1: y + marker_dy,
        x2: x + marker_dx,
        y2: y - marker_dy,
        color,
    });
}

fn draw_triangle_glyph(
    ctx: &mut ratatui::widgets::canvas::Context<'_>,
    x: f64,
    y: f64,
    dx: f64,
    dy: f64,
    points_up: bool,
    color: Color,
) {
    let apex_y = if points_up { y + dy } else { y - dy };
    let base_y = if points_up { y - dy } else { y + dy };
    ctx.draw(&CanvasLine {
        x1: x - dx,
        y1: base_y,
        x2: x,
        y2: apex_y,
        color,
    });
    ctx.draw(&CanvasLine {
        x1: x,
        y1: apex_y,
        x2: x + dx,
        y2: base_y,
        color,
    });
    ctx.draw(&CanvasLine {
        x1: x - dx,
        y1: base_y,
        x2: x + dx,
        y2: base_y,
        color,
    });
}

#[cfg(test)]
mod dashboard_visual_overlay_tests {
    use super::*;
    use crate::strategies::ema_crossover_gate::EmaCrossoverGateConfig;

    fn test_bars() -> Vec<crate::broker::Bar> {
        [
            10.0, 11.0, 12.0, 13.0, 14.0, 13.0, 11.0, 9.0, 8.0, 9.0, 11.0, 13.0, 14.0, 15.0,
        ]
        .into_iter()
        .enumerate()
        .map(|(index, close)| crate::broker::Bar {
            ts_ns: index as i64 + 1,
            open: close,
            high: close,
            low: close,
            close,
            volume: Some(1.0),
        })
        .collect()
    }

    fn overlay_for(kind: NativeStrategyKind, gate_enabled: bool) -> DashboardVisualOverlay {
        let mut app = App::new(AppConfig::default());
        app.strategy.kind = StrategyKind::Native;
        app.strategy.native_strategy = kind;
        app.strategy.native_ema.fast_length = 2;
        app.strategy.native_ema.slow_length = 3;
        app.strategy.native_ema.direction_gate = EmaCrossoverGateConfig {
            enabled: gate_enabled,
            fast_length: 2,
            slow_length: 4,
            ..EmaCrossoverGateConfig::default()
        };
        app.strategy.native_hma_cross.fast_length = 2;
        app.strategy.native_hma_cross.slow_length = 3;
        app.strategy.native_hma_cross.direction_gate = EmaCrossoverGateConfig {
            enabled: gate_enabled,
            fast_length: 2,
            slow_length: 4,
            ..EmaCrossoverGateConfig::default()
        };

        let bars = test_bars();
        app.build_dashboard_visual_overlay(&bars, 0, &[], &[])
    }

    #[test]
    fn directional_ema_gate_lines_and_crosses_are_added_for_ema_and_hma_charts() {
        let bars = test_bars();
        let expected_gate_segments = 2 * (bars.len() - 1);

        for kind in [NativeStrategyKind::EmaCross, NativeStrategyKind::HmaCross] {
            let with_gate = overlay_for(kind, true);
            let without_gate = overlay_for(kind, false);

            assert!(
                with_gate.label.contains("gate"),
                "{kind:?}: {}",
                with_gate.label
            );
            assert!(
                with_gate.indicator_segments.len()
                    >= without_gate.indicator_segments.len() + expected_gate_segments,
                "{kind:?}: gate should contribute both EMA lines"
            );
            assert!(
                with_gate.glyphs.iter().any(|glyph| matches!(
                    glyph.kind,
                    OverlayGlyphKind::GateBullishCross | OverlayGlyphKind::GateBearishCross
                )),
                "{kind:?}: expected a distinct gate-cross marker"
            );
            assert!(
                with_gate
                    .glyphs
                    .iter()
                    .any(|glyph| matches!(glyph.kind, OverlayGlyphKind::GateBullishCross)),
                "{kind:?}: expected a bullish gate-cross marker"
            );
            assert!(
                with_gate
                    .glyphs
                    .iter()
                    .any(|glyph| matches!(glyph.kind, OverlayGlyphKind::GateBearishCross)),
                "{kind:?}: expected a bearish gate-cross marker"
            );
            assert!(with_gate.glyphs.iter().any(|glyph| {
                glyph.kind == OverlayGlyphKind::GateBullishCross && glyph.color == Color::Cyan
            }));
            assert!(with_gate.glyphs.iter().any(|glyph| {
                glyph.kind == OverlayGlyphKind::GateBearishCross && glyph.color == Color::Magenta
            }));
        }
    }
}
