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
    if value { "on" } else { "off" }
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
