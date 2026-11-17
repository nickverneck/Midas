#[cfg(all(feature = "replay", feature = "tradovate"))]
pub(super) fn print_walk_forward_window(window: &crate::tradovate::ReplayWalkForwardWindow) {
    println!(
        "  {:<10} {} to {} (warmup from {}) -> {}",
        match window.phase {
            crate::tradovate::ReplayWalkForwardPhase::Train => "train",
            crate::tradovate::ReplayWalkForwardPhase::Validation => "validation",
            crate::tradovate::ReplayWalkForwardPhase::Test => "test",
        },
        window.evaluation_start,
        window.evaluation_end,
        window.warmup_start,
        window.spec_path.display(),
    );
}

#[cfg(all(feature = "replay", feature = "tradovate"))]
pub(super) fn display_estimate_value(value: Option<u64>) -> String {
    value
        .map(|value| value.to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

#[cfg(all(feature = "replay", feature = "tradovate"))]
pub(super) fn display_estimate_bytes(value: Option<u64>) -> String {
    let Some(value) = value else {
        return "unknown".to_string();
    };
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut scaled = value as f64;
    let mut unit = 0;
    while scaled >= 1024.0 && unit + 1 < UNITS.len() {
        scaled /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{} {}", value, UNITS[unit])
    } else {
        format!("{scaled:.1} {}", UNITS[unit])
    }
}

#[cfg(all(feature = "replay", feature = "tradovate"))]
pub(super) fn display_estimate_duration(value: Option<u64>) -> String {
    let Some(seconds) = value else {
        return "unknown".to_string();
    };
    if seconds < 60 {
        format!("{seconds}s")
    } else {
        format!("{}m {}s", seconds / 60, seconds % 60)
    }
}

#[cfg(all(feature = "replay", feature = "tradovate"))]
pub(super) fn display_estimate_f64(value: Option<f64>) -> String {
    value
        .map(|value| format!("{value:.4}"))
        .unwrap_or_else(|| "n/a".to_string())
}
