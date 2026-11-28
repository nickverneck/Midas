use super::App;
#[cfg(test)]
use super::AppConfig;
use crate::broker::{Bar, CandleMode, transform_bars_for_candle_mode};
use crate::strategies::ema_cross::ema_series;
use crate::strategies::ema_crossover_gate::EmaCrossoverGateConfig;
use crate::strategies::hma_angle::zero_lag_hma_series;
use crate::strategies::hma_cross::hma_series;
use crate::strategy::{NativeStrategyKind, StrategyKind};
use ratatui::style::Color;
use ratatui::widgets::canvas::{Context, Line as CanvasLine};

#[derive(Debug, Clone, Copy)]
pub(super) struct OverlaySegment {
    pub(super) start: (f64, f64),
    pub(super) end: (f64, f64),
    pub(super) color: Color,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OverlayGlyphKind {
    BuyMarker,
    SellMarker,
    BullishCross,
    BearishCross,
    GateBullishCross,
    GateBearishCross,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct OverlayGlyph {
    pub(super) center: (f64, f64),
    pub(super) color: Color,
    pub(super) kind: OverlayGlyphKind,
}

#[derive(Debug, Clone, Default)]
pub(super) struct DashboardVisualOverlay {
    pub(super) label: String,
    pub(super) indicator_segments: Vec<OverlaySegment>,
    pub(super) glyphs: Vec<OverlayGlyph>,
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
    gate: &EmaCrossoverGateConfig,
    bars: &[Bar],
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

impl App {
    pub(super) fn dashboard_visual_overlay_label(&self) -> String {
        if !self.dashboard_visuals_enabled {
            return "off [v toggles]".to_string();
        }

        match self.strategy.kind {
            StrategyKind::Native => match self.strategy.native_strategy {
                NativeStrategyKind::EmaCross
                    if self.strategy.native_ema.direction_gate.enabled
                        && self.strategy.native_ema.direction_gate.inverted =>
                {
                    "on | EMA + inverted direction gate + fills".to_string()
                }
                NativeStrategyKind::EmaCross if self.strategy.native_ema.direction_gate.enabled => {
                    "on | EMA + direction gate + fills".to_string()
                }
                NativeStrategyKind::EmaCross => "on | EMA fast/slow + fills".to_string(),
                NativeStrategyKind::HmaCross
                    if self.strategy.native_hma_cross.direction_gate.enabled =>
                {
                    if self.strategy.native_hma_cross.direction_gate.inverted {
                        "on | HMA + inverted direction gate + fills".to_string()
                    } else {
                        "on | HMA + direction gate + fills".to_string()
                    }
                }
                NativeStrategyKind::HmaCross => "on | HMA fast/slow + fills".to_string(),
                NativeStrategyKind::HeikinAshiColor => "on | Heikin-Ashi color + fills".to_string(),
                NativeStrategyKind::VolumeAdaptiveHmaCross => {
                    let config = &self.strategy.native_volume_hma_cross;
                    if config.hma_cross.direction_gate.enabled
                        && config.hma_cross.direction_gate.inverted
                    {
                        "on | volume HMA + inverted direction gate + fills".to_string()
                    } else if config.ema_gate.enabled || config.hma_cross.direction_gate.enabled {
                        "on | volume HMA + EMA gate(s) + fills".to_string()
                    } else {
                        "on | volume-adaptive HMA + fills".to_string()
                    }
                }
                NativeStrategyKind::VolumeAdaptiveEmaCross => {
                    let config = &self.strategy.native_volume_ema_cross;
                    if config.ema_cross.direction_gate.enabled
                        && config.ema_cross.direction_gate.inverted
                    {
                        "on | volume EMA + inverted direction gate + fills".to_string()
                    } else if config.ema_gate.enabled || config.ema_cross.direction_gate.enabled {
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

    pub(super) fn build_dashboard_visual_overlay(
        &self,
        bars: &[Bar],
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

                overlay.label =
                    if has_direction_gate && self.strategy.native_ema.direction_gate.inverted {
                        "ema + inverted gate".to_string()
                    } else if has_direction_gate {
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

                overlay.label = if has_direction_gate
                    && self.strategy.native_hma_cross.direction_gate.inverted
                {
                    "hma x + inverted gate".to_string()
                } else if has_direction_gate {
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
                    (true, true) => "hma+rvol+ema+dir gate".to_string(),
                    (true, false) => "hma+rvol+ema gate".to_string(),
                    (false, true) => "hma+rvol+dir gate".to_string(),
                    (false, false) => "hma+rvol".to_string(),
                };
                if has_direction_gate && config.hma_cross.direction_gate.inverted {
                    overlay.label.push_str(" + inverted gate");
                }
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
                    (true, true) => "ema+rvol+ema+dir gates".to_string(),
                    (true, false) => "ema+rvol+ema gate".to_string(),
                    (false, true) => "ema+rvol+dir gate".to_string(),
                    (false, false) => "ema+rvol".to_string(),
                };
                if has_direction_gate && config.ema_cross.direction_gate.inverted {
                    overlay.label.push_str(" + inverted gate");
                }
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

    pub(super) fn draw_overlay_glyph(
        &self,
        ctx: &mut Context<'_>,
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

fn draw_gate_cross_glyph(ctx: &mut Context<'_>, x: f64, y: f64, dx: f64, dy: f64, color: Color) {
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
    ctx: &mut Context<'_>,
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

    fn test_bars() -> Vec<Bar> {
        [
            10.0, 11.0, 12.0, 13.0, 14.0, 13.0, 11.0, 9.0, 8.0, 9.0, 11.0, 13.0, 14.0, 15.0,
        ]
        .into_iter()
        .enumerate()
        .map(|(index, close)| Bar {
            ts_ns: index as i64 + 1,
            open: close,
            high: close,
            low: close,
            close,
            volume: Some(1.0),
        })
        .collect()
    }

    fn overlay_for(
        kind: NativeStrategyKind,
        gate_enabled: bool,
        gate_inverted: bool,
    ) -> DashboardVisualOverlay {
        let mut app = App::new(AppConfig::default());
        app.strategy.kind = StrategyKind::Native;
        app.strategy.native_strategy = kind;
        app.strategy.native_ema.fast_length = 2;
        app.strategy.native_ema.slow_length = 3;
        app.strategy.native_ema.direction_gate = EmaCrossoverGateConfig {
            enabled: gate_enabled,
            fast_length: 2,
            slow_length: 4,
            inverted: gate_inverted,
            ..EmaCrossoverGateConfig::default()
        };
        app.strategy.native_hma_cross.fast_length = 2;
        app.strategy.native_hma_cross.slow_length = 3;
        app.strategy.native_hma_cross.direction_gate = EmaCrossoverGateConfig {
            enabled: gate_enabled,
            fast_length: 2,
            slow_length: 4,
            inverted: gate_inverted,
            ..EmaCrossoverGateConfig::default()
        };
        app.strategy
            .native_volume_ema_cross
            .ema_cross
            .direction_gate = EmaCrossoverGateConfig {
            enabled: gate_enabled,
            fast_length: 2,
            slow_length: 4,
            inverted: gate_inverted,
            ..EmaCrossoverGateConfig::default()
        };
        app.strategy
            .native_volume_hma_cross
            .hma_cross
            .direction_gate = EmaCrossoverGateConfig {
            enabled: gate_enabled,
            fast_length: 2,
            slow_length: 4,
            inverted: gate_inverted,
            ..EmaCrossoverGateConfig::default()
        };

        let bars = test_bars();
        app.build_dashboard_visual_overlay(&bars, 0, &[], &[])
    }

    #[test]
    fn directional_ema_gate_lines_and_crosses_are_added_for_ema_and_hma_charts() {
        let bars = test_bars();
        let expected_gate_segments = 2 * (bars.len() - 1);

        for kind in [
            NativeStrategyKind::EmaCross,
            NativeStrategyKind::HmaCross,
            NativeStrategyKind::VolumeAdaptiveEmaCross,
            NativeStrategyKind::VolumeAdaptiveHmaCross,
        ] {
            let with_gate = overlay_for(kind, true, false);
            let without_gate = overlay_for(kind, false, false);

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

            let inverted_gate = overlay_for(kind, true, true);
            assert!(
                inverted_gate.label.contains("inverted gate"),
                "{kind:?}: inverted gate state should be visible in overlay label"
            );
        }
    }
}
