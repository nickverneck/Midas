use super::*;

impl App {
    pub(in crate::app) fn handle_strategy_key(
        &mut self,
        key: KeyEvent,
        cmd_tx: &ServiceCommandSender,
    ) {
        match key.code {
            KeyCode::Up | KeyCode::BackTab => {
                self.clear_strategy_numeric_input();
                self.focus = self.prev_strategy_focus();
                return;
            }
            KeyCode::Down | KeyCode::Tab => {
                self.clear_strategy_numeric_input();
                self.focus = self.next_strategy_focus();
                return;
            }
            _ => {}
        }

        match self.focus {
            Focus::StrategyKind => match key.code {
                KeyCode::Left => {
                    self.strategy.kind = self.prev_visible_strategy_kind();
                }
                KeyCode::Right | KeyCode::Enter | KeyCode::Char(' ') => {
                    self.strategy.kind = self.next_visible_strategy_kind();
                }
                _ => {}
            },
            Focus::NativeStrategy => match key.code {
                KeyCode::Left => {
                    self.strategy.native_strategy = self.strategy.native_strategy.prev();
                }
                KeyCode::Right | KeyCode::Enter | KeyCode::Char(' ') => {
                    self.strategy.native_strategy = self.strategy.native_strategy.next();
                }
                _ => {}
            },
            Focus::NativeSignalTiming => match key.code {
                KeyCode::Left | KeyCode::Right | KeyCode::Enter | KeyCode::Char(' ') => {
                    self.strategy.native_signal_timing =
                        self.strategy.native_signal_timing.toggle();
                }
                _ => {}
            },
            Focus::NativeSignalDelayBars => {
                let _ = edit_strategy_usize(
                    &mut self.strategy_numeric_input,
                    Focus::NativeSignalDelayBars,
                    &mut self.strategy.native_signal_delay_bars,
                    key,
                    0,
                    1,
                );
            }
            Focus::NativeExecutionPath => match key.code {
                KeyCode::Left | KeyCode::Right | KeyCode::Enter | KeyCode::Char(' ') => {
                    self.strategy.native_execution_path =
                        self.strategy.native_execution_path.toggle();
                }
                _ => {}
            },
            Focus::NativeReversalMode => match key.code {
                KeyCode::Left => {
                    self.strategy.native_reversal_mode = self.strategy.native_reversal_mode.prev();
                }
                KeyCode::Right | KeyCode::Enter | KeyCode::Char(' ') => {
                    self.strategy.native_reversal_mode = self.strategy.native_reversal_mode.next();
                }
                _ => {}
            },
            Focus::NativeBlockoutEnabled => {
                let _ = toggle_bool(&mut self.strategy.blockout_enabled, key);
            }
            Focus::DailyWindowEnabled => {
                let _ = toggle_bool(&mut self.strategy.daily_window.enabled, key);
            }
            Focus::FlattenAtSessionEnd => {
                let _ = toggle_bool(&mut self.strategy.daily_window.flatten_at_session_end, key);
            }
            Focus::DailyWindowTimezone | Focus::DailyWindowStart | Focus::DailyWindowEnd => {
                let field = match self.focus {
                    Focus::DailyWindowTimezone => &mut self.strategy.daily_window.timezone,
                    Focus::DailyWindowStart => &mut self.strategy.daily_window.start_local,
                    _ => &mut self.strategy.daily_window.end_local,
                };
                match key.code {
                    KeyCode::Enter => field.clear(),
                    KeyCode::Char(ch)
                        if ch.is_ascii_alphanumeric()
                            || matches!(ch, '/' | '_' | '-' | ':' | '+') =>
                    {
                        field.push(ch)
                    }
                    KeyCode::Backspace => {
                        field.pop();
                    }
                    _ => {}
                }
            }
            Focus::NativeBlockoutMinutes => {
                let _ = edit_strategy_float(
                    &mut self.strategy_numeric_input,
                    Focus::NativeBlockoutMinutes,
                    &mut self.strategy.blockout_minutes_before_close,
                    key,
                    0.0,
                    5.0,
                );
            }
            Focus::OrderQty => {
                let _ = edit_strategy_i32(
                    &mut self.strategy_numeric_input,
                    Focus::OrderQty,
                    &mut self.strategy.order_qty,
                    key,
                    1,
                    1,
                );
            }
            Focus::HmaLength => {
                let _ = edit_strategy_usize(
                    &mut self.strategy_numeric_input,
                    Focus::HmaLength,
                    &mut self.strategy.native_hma.hma_length,
                    key,
                    2,
                    1,
                );
            }
            Focus::HmaMinAngle => {
                let _ = edit_strategy_float(
                    &mut self.strategy_numeric_input,
                    Focus::HmaMinAngle,
                    &mut self.strategy.native_hma.min_angle,
                    key,
                    0.0,
                    0.5,
                );
            }
            Focus::HmaAngleLookback => {
                let _ = edit_strategy_usize(
                    &mut self.strategy_numeric_input,
                    Focus::HmaAngleLookback,
                    &mut self.strategy.native_hma.angle_lookback,
                    key,
                    1,
                    1,
                );
            }
            Focus::HmaBarsRequired => {
                let _ = edit_strategy_usize(
                    &mut self.strategy_numeric_input,
                    Focus::HmaBarsRequired,
                    &mut self.strategy.native_hma.bars_required_to_trade,
                    key,
                    1,
                    1,
                );
            }
            Focus::HmaLongsOnly => {
                let _ = toggle_bool(&mut self.strategy.native_hma.longs_only, key);
            }
            Focus::HmaInverted => {
                let _ = toggle_bool(&mut self.strategy.native_hma.inverted, key);
            }
            Focus::HmaTakeProfitTicks => {
                let _ = edit_strategy_float(
                    &mut self.strategy_numeric_input,
                    Focus::HmaTakeProfitTicks,
                    &mut self.strategy.native_hma.take_profit_ticks,
                    key,
                    0.0,
                    1.0,
                );
            }
            Focus::HmaStopLossTicks => {
                let _ = edit_strategy_float(
                    &mut self.strategy_numeric_input,
                    Focus::HmaStopLossTicks,
                    &mut self.strategy.native_hma.stop_loss_ticks,
                    key,
                    0.0,
                    1.0,
                );
            }
            Focus::HmaTrailingStop => {
                let _ = toggle_bool(&mut self.strategy.native_hma.use_trailing_stop, key);
            }
            Focus::HmaTrailTriggerTicks => {
                let _ = edit_strategy_float(
                    &mut self.strategy_numeric_input,
                    Focus::HmaTrailTriggerTicks,
                    &mut self.strategy.native_hma.trail_trigger_ticks,
                    key,
                    0.0,
                    1.0,
                );
            }
            Focus::HmaTrailOffsetTicks => {
                let _ = edit_strategy_float(
                    &mut self.strategy_numeric_input,
                    Focus::HmaTrailOffsetTicks,
                    &mut self.strategy.native_hma.trail_offset_ticks,
                    key,
                    0.0,
                    1.0,
                );
            }
            Focus::EmaFastLength => {
                let _ = match self.strategy.native_strategy {
                    NativeStrategyKind::HmaCross => edit_strategy_usize(
                        &mut self.strategy_numeric_input,
                        Focus::EmaFastLength,
                        &mut self.strategy.native_hma_cross.fast_length,
                        key,
                        1,
                        1,
                    ),
                    NativeStrategyKind::VolumeAdaptiveHmaCross => edit_strategy_usize(
                        &mut self.strategy_numeric_input,
                        Focus::EmaFastLength,
                        &mut self.strategy.native_volume_hma_cross.hma_cross.fast_length,
                        key,
                        1,
                        1,
                    ),
                    NativeStrategyKind::VolumeAdaptiveEmaCross => edit_strategy_usize(
                        &mut self.strategy_numeric_input,
                        Focus::EmaFastLength,
                        &mut self.strategy.native_volume_ema_cross.ema_cross.fast_length,
                        key,
                        1,
                        1,
                    ),
                    _ => edit_strategy_usize(
                        &mut self.strategy_numeric_input,
                        Focus::EmaFastLength,
                        &mut self.strategy.native_ema.fast_length,
                        key,
                        1,
                        1,
                    ),
                };
            }
            Focus::EmaSlowLength => {
                let _ = match self.strategy.native_strategy {
                    NativeStrategyKind::HmaCross => edit_strategy_usize(
                        &mut self.strategy_numeric_input,
                        Focus::EmaSlowLength,
                        &mut self.strategy.native_hma_cross.slow_length,
                        key,
                        1,
                        1,
                    ),
                    NativeStrategyKind::VolumeAdaptiveHmaCross => edit_strategy_usize(
                        &mut self.strategy_numeric_input,
                        Focus::EmaSlowLength,
                        &mut self.strategy.native_volume_hma_cross.hma_cross.slow_length,
                        key,
                        1,
                        1,
                    ),
                    NativeStrategyKind::VolumeAdaptiveEmaCross => edit_strategy_usize(
                        &mut self.strategy_numeric_input,
                        Focus::EmaSlowLength,
                        &mut self.strategy.native_volume_ema_cross.ema_cross.slow_length,
                        key,
                        1,
                        1,
                    ),
                    _ => edit_strategy_usize(
                        &mut self.strategy_numeric_input,
                        Focus::EmaSlowLength,
                        &mut self.strategy.native_ema.slow_length,
                        key,
                        1,
                        1,
                    ),
                };
            }
            Focus::EmaInverted => {
                let _ = match self.strategy.native_strategy {
                    NativeStrategyKind::HmaCross => {
                        toggle_bool(&mut self.strategy.native_hma_cross.inverted, key)
                    }
                    NativeStrategyKind::VolumeAdaptiveHmaCross => toggle_bool(
                        &mut self.strategy.native_volume_hma_cross.hma_cross.inverted,
                        key,
                    ),
                    NativeStrategyKind::VolumeAdaptiveEmaCross => toggle_bool(
                        &mut self.strategy.native_volume_ema_cross.ema_cross.inverted,
                        key,
                    ),
                    NativeStrategyKind::HeikinAshiColor => {
                        toggle_bool(&mut self.strategy.native_heikin_ashi.inverted, key)
                    }
                    _ => toggle_bool(&mut self.strategy.native_ema.inverted, key),
                };
            }
            Focus::EmaDirectionGateEnabled => {
                let _ = match self.strategy.native_strategy {
                    NativeStrategyKind::HmaCross => toggle_bool(
                        &mut self.strategy.native_hma_cross.direction_gate.enabled,
                        key,
                    ),
                    NativeStrategyKind::VolumeAdaptiveHmaCross => toggle_bool(
                        &mut self
                            .strategy
                            .native_volume_hma_cross
                            .hma_cross
                            .direction_gate
                            .enabled,
                        key,
                    ),
                    NativeStrategyKind::VolumeAdaptiveEmaCross => toggle_bool(
                        &mut self
                            .strategy
                            .native_volume_ema_cross
                            .ema_cross
                            .direction_gate
                            .enabled,
                        key,
                    ),
                    _ => toggle_bool(&mut self.strategy.native_ema.direction_gate.enabled, key),
                };
            }
            Focus::EmaDirectionGateFlatOnly => {
                if let Some(gate) = self.native_direction_gate_mut() {
                    let _ = toggle_bool(&mut gate.flat_only_entries, key);
                }
            }
            Focus::EmaDirectionGateFastLength => {
                let _ = match self.strategy.native_strategy {
                    NativeStrategyKind::HmaCross => edit_strategy_usize(
                        &mut self.strategy_numeric_input,
                        Focus::EmaDirectionGateFastLength,
                        &mut self.strategy.native_hma_cross.direction_gate.fast_length,
                        key,
                        1,
                        1,
                    ),
                    NativeStrategyKind::VolumeAdaptiveHmaCross => edit_strategy_usize(
                        &mut self.strategy_numeric_input,
                        Focus::EmaDirectionGateFastLength,
                        &mut self
                            .strategy
                            .native_volume_hma_cross
                            .hma_cross
                            .direction_gate
                            .fast_length,
                        key,
                        1,
                        1,
                    ),
                    NativeStrategyKind::VolumeAdaptiveEmaCross => edit_strategy_usize(
                        &mut self.strategy_numeric_input,
                        Focus::EmaDirectionGateFastLength,
                        &mut self
                            .strategy
                            .native_volume_ema_cross
                            .ema_cross
                            .direction_gate
                            .fast_length,
                        key,
                        1,
                        1,
                    ),
                    _ => edit_strategy_usize(
                        &mut self.strategy_numeric_input,
                        Focus::EmaDirectionGateFastLength,
                        &mut self.strategy.native_ema.direction_gate.fast_length,
                        key,
                        1,
                        1,
                    ),
                };
            }
            Focus::EmaDirectionGateSlowLength => {
                let _ = match self.strategy.native_strategy {
                    NativeStrategyKind::HmaCross => edit_strategy_usize(
                        &mut self.strategy_numeric_input,
                        Focus::EmaDirectionGateSlowLength,
                        &mut self.strategy.native_hma_cross.direction_gate.slow_length,
                        key,
                        1,
                        1,
                    ),
                    NativeStrategyKind::VolumeAdaptiveHmaCross => edit_strategy_usize(
                        &mut self.strategy_numeric_input,
                        Focus::EmaDirectionGateSlowLength,
                        &mut self
                            .strategy
                            .native_volume_hma_cross
                            .hma_cross
                            .direction_gate
                            .slow_length,
                        key,
                        1,
                        1,
                    ),
                    NativeStrategyKind::VolumeAdaptiveEmaCross => edit_strategy_usize(
                        &mut self.strategy_numeric_input,
                        Focus::EmaDirectionGateSlowLength,
                        &mut self
                            .strategy
                            .native_volume_ema_cross
                            .ema_cross
                            .direction_gate
                            .slow_length,
                        key,
                        1,
                        1,
                    ),
                    _ => edit_strategy_usize(
                        &mut self.strategy_numeric_input,
                        Focus::EmaDirectionGateSlowLength,
                        &mut self.strategy.native_ema.direction_gate.slow_length,
                        key,
                        1,
                        1,
                    ),
                };
            }
            Focus::EmaTakeProfitTicks => {
                let _ = match self.strategy.native_strategy {
                    NativeStrategyKind::HmaCross => edit_strategy_float(
                        &mut self.strategy_numeric_input,
                        Focus::EmaTakeProfitTicks,
                        &mut self.strategy.native_hma_cross.take_profit_ticks,
                        key,
                        0.0,
                        1.0,
                    ),
                    NativeStrategyKind::VolumeAdaptiveHmaCross => edit_strategy_float(
                        &mut self.strategy_numeric_input,
                        Focus::EmaTakeProfitTicks,
                        &mut self
                            .strategy
                            .native_volume_hma_cross
                            .hma_cross
                            .take_profit_ticks,
                        key,
                        0.0,
                        1.0,
                    ),
                    NativeStrategyKind::VolumeAdaptiveEmaCross => edit_strategy_float(
                        &mut self.strategy_numeric_input,
                        Focus::EmaTakeProfitTicks,
                        &mut self
                            .strategy
                            .native_volume_ema_cross
                            .ema_cross
                            .take_profit_ticks,
                        key,
                        0.0,
                        1.0,
                    ),
                    _ => edit_strategy_float(
                        &mut self.strategy_numeric_input,
                        Focus::EmaTakeProfitTicks,
                        &mut self.strategy.native_ema.take_profit_ticks,
                        key,
                        0.0,
                        1.0,
                    ),
                };
            }
            Focus::EmaStopLossTicks => {
                let _ = match self.strategy.native_strategy {
                    NativeStrategyKind::HmaCross => edit_strategy_float(
                        &mut self.strategy_numeric_input,
                        Focus::EmaStopLossTicks,
                        &mut self.strategy.native_hma_cross.stop_loss_ticks,
                        key,
                        0.0,
                        1.0,
                    ),
                    NativeStrategyKind::VolumeAdaptiveHmaCross => edit_strategy_float(
                        &mut self.strategy_numeric_input,
                        Focus::EmaStopLossTicks,
                        &mut self
                            .strategy
                            .native_volume_hma_cross
                            .hma_cross
                            .stop_loss_ticks,
                        key,
                        0.0,
                        1.0,
                    ),
                    NativeStrategyKind::VolumeAdaptiveEmaCross => edit_strategy_float(
                        &mut self.strategy_numeric_input,
                        Focus::EmaStopLossTicks,
                        &mut self
                            .strategy
                            .native_volume_ema_cross
                            .ema_cross
                            .stop_loss_ticks,
                        key,
                        0.0,
                        1.0,
                    ),
                    _ => edit_strategy_float(
                        &mut self.strategy_numeric_input,
                        Focus::EmaStopLossTicks,
                        &mut self.strategy.native_ema.stop_loss_ticks,
                        key,
                        0.0,
                        1.0,
                    ),
                };
            }
            Focus::EmaTrailingStop => {
                let _ = match self.strategy.native_strategy {
                    NativeStrategyKind::HmaCross => {
                        toggle_bool(&mut self.strategy.native_hma_cross.use_trailing_stop, key)
                    }
                    NativeStrategyKind::VolumeAdaptiveHmaCross => toggle_bool(
                        &mut self
                            .strategy
                            .native_volume_hma_cross
                            .hma_cross
                            .use_trailing_stop,
                        key,
                    ),
                    NativeStrategyKind::VolumeAdaptiveEmaCross => toggle_bool(
                        &mut self
                            .strategy
                            .native_volume_ema_cross
                            .ema_cross
                            .use_trailing_stop,
                        key,
                    ),
                    _ => toggle_bool(&mut self.strategy.native_ema.use_trailing_stop, key),
                };
            }
            Focus::EmaTrailTriggerTicks => {
                let _ = match self.strategy.native_strategy {
                    NativeStrategyKind::HmaCross => edit_strategy_float(
                        &mut self.strategy_numeric_input,
                        Focus::EmaTrailTriggerTicks,
                        &mut self.strategy.native_hma_cross.trail_trigger_ticks,
                        key,
                        0.0,
                        1.0,
                    ),
                    NativeStrategyKind::VolumeAdaptiveHmaCross => edit_strategy_float(
                        &mut self.strategy_numeric_input,
                        Focus::EmaTrailTriggerTicks,
                        &mut self
                            .strategy
                            .native_volume_hma_cross
                            .hma_cross
                            .trail_trigger_ticks,
                        key,
                        0.0,
                        1.0,
                    ),
                    NativeStrategyKind::VolumeAdaptiveEmaCross => edit_strategy_float(
                        &mut self.strategy_numeric_input,
                        Focus::EmaTrailTriggerTicks,
                        &mut self
                            .strategy
                            .native_volume_ema_cross
                            .ema_cross
                            .trail_trigger_ticks,
                        key,
                        0.0,
                        1.0,
                    ),
                    _ => edit_strategy_float(
                        &mut self.strategy_numeric_input,
                        Focus::EmaTrailTriggerTicks,
                        &mut self.strategy.native_ema.trail_trigger_ticks,
                        key,
                        0.0,
                        1.0,
                    ),
                };
            }
            Focus::EmaTrailOffsetTicks => {
                let _ = match self.strategy.native_strategy {
                    NativeStrategyKind::HmaCross => edit_strategy_float(
                        &mut self.strategy_numeric_input,
                        Focus::EmaTrailOffsetTicks,
                        &mut self.strategy.native_hma_cross.trail_offset_ticks,
                        key,
                        0.0,
                        1.0,
                    ),
                    NativeStrategyKind::VolumeAdaptiveHmaCross => edit_strategy_float(
                        &mut self.strategy_numeric_input,
                        Focus::EmaTrailOffsetTicks,
                        &mut self
                            .strategy
                            .native_volume_hma_cross
                            .hma_cross
                            .trail_offset_ticks,
                        key,
                        0.0,
                        1.0,
                    ),
                    NativeStrategyKind::VolumeAdaptiveEmaCross => edit_strategy_float(
                        &mut self.strategy_numeric_input,
                        Focus::EmaTrailOffsetTicks,
                        &mut self
                            .strategy
                            .native_volume_ema_cross
                            .ema_cross
                            .trail_offset_ticks,
                        key,
                        0.0,
                        1.0,
                    ),
                    _ => edit_strategy_float(
                        &mut self.strategy_numeric_input,
                        Focus::EmaTrailOffsetTicks,
                        &mut self.strategy.native_ema.trail_offset_ticks,
                        key,
                        0.0,
                        1.0,
                    ),
                };
            }
            Focus::VolumeHmaLookbackBars => match self.strategy.native_strategy {
                NativeStrategyKind::VolumeAdaptiveEmaCross => {
                    let _ = edit_strategy_usize(
                        &mut self.strategy_numeric_input,
                        Focus::VolumeHmaLookbackBars,
                        &mut self
                            .strategy
                            .native_volume_ema_cross
                            .volume_regime
                            .lookback_bars,
                        key,
                        1,
                        1,
                    );
                }
                _ => {
                    let _ = edit_strategy_usize(
                        &mut self.strategy_numeric_input,
                        Focus::VolumeHmaLookbackBars,
                        &mut self
                            .strategy
                            .native_volume_hma_cross
                            .volume_regime
                            .lookback_bars,
                        key,
                        1,
                        1,
                    );
                }
            },
            Focus::VolumeHmaInvertBelowRatio => match self.strategy.native_strategy {
                NativeStrategyKind::VolumeAdaptiveEmaCross => {
                    let _ = edit_strategy_float(
                        &mut self.strategy_numeric_input,
                        Focus::VolumeHmaInvertBelowRatio,
                        &mut self
                            .strategy
                            .native_volume_ema_cross
                            .volume_regime
                            .invert_below_relative_volume,
                        key,
                        0.0,
                        0.05,
                    );
                }
                _ => {
                    let _ = edit_strategy_float(
                        &mut self.strategy_numeric_input,
                        Focus::VolumeHmaInvertBelowRatio,
                        &mut self
                            .strategy
                            .native_volume_hma_cross
                            .volume_regime
                            .invert_below_relative_volume,
                        key,
                        0.0,
                        0.05,
                    );
                }
            },
            Focus::AdxLength => {
                let _ = edit_strategy_usize(
                    &mut self.strategy_numeric_input,
                    Focus::AdxLength,
                    &mut self.strategy.native_adx.adx_length,
                    key,
                    1,
                    1,
                );
            }
            Focus::AdxEntryThreshold => {
                let _ = edit_strategy_float(
                    &mut self.strategy_numeric_input,
                    Focus::AdxEntryThreshold,
                    &mut self.strategy.native_adx.adx_entry_threshold,
                    key,
                    0.0,
                    1.0,
                );
            }
            Focus::AdxExitThreshold => {
                let _ = edit_strategy_float(
                    &mut self.strategy_numeric_input,
                    Focus::AdxExitThreshold,
                    &mut self.strategy.native_adx.adx_exit_threshold,
                    key,
                    0.0,
                    1.0,
                );
            }
            Focus::AdxDiImbalance => {
                let _ = edit_strategy_float(
                    &mut self.strategy_numeric_input,
                    Focus::AdxDiImbalance,
                    &mut self.strategy.native_adx.di_imbalance_threshold,
                    key,
                    0.0,
                    0.01,
                );
            }
            Focus::AdxSlopeLookback => {
                let _ = edit_strategy_usize(
                    &mut self.strategy_numeric_input,
                    Focus::AdxSlopeLookback,
                    &mut self.strategy.native_adx.slope_lookback,
                    key,
                    1,
                    1,
                );
            }
            Focus::AdxDominanceBars => {
                let _ = edit_strategy_usize(
                    &mut self.strategy_numeric_input,
                    Focus::AdxDominanceBars,
                    &mut self.strategy.native_adx.dominance_bars,
                    key,
                    1,
                    1,
                );
            }
            Focus::AdxBreakoutLookback => {
                let _ = edit_strategy_usize(
                    &mut self.strategy_numeric_input,
                    Focus::AdxBreakoutLookback,
                    &mut self.strategy.native_adx.breakout_lookback,
                    key,
                    0,
                    1,
                );
            }
            Focus::AdxInverted => {
                let _ = toggle_bool(&mut self.strategy.native_adx.inverted, key);
            }
            Focus::AdxTakeProfitTicks => {
                let _ = edit_strategy_float(
                    &mut self.strategy_numeric_input,
                    Focus::AdxTakeProfitTicks,
                    &mut self.strategy.native_adx.take_profit_ticks,
                    key,
                    0.0,
                    1.0,
                );
            }
            Focus::AdxStopLossTicks => {
                let _ = edit_strategy_float(
                    &mut self.strategy_numeric_input,
                    Focus::AdxStopLossTicks,
                    &mut self.strategy.native_adx.stop_loss_ticks,
                    key,
                    0.0,
                    1.0,
                );
            }
            Focus::AdxTrailingStop => {
                let _ = toggle_bool(&mut self.strategy.native_adx.use_trailing_stop, key);
            }
            Focus::AdxTrailTriggerTicks => {
                let _ = edit_strategy_float(
                    &mut self.strategy_numeric_input,
                    Focus::AdxTrailTriggerTicks,
                    &mut self.strategy.native_adx.trail_trigger_ticks,
                    key,
                    0.0,
                    1.0,
                );
            }
            Focus::AdxTrailOffsetTicks => {
                let _ = edit_strategy_float(
                    &mut self.strategy_numeric_input,
                    Focus::AdxTrailOffsetTicks,
                    &mut self.strategy.native_adx.trail_offset_ticks,
                    key,
                    0.0,
                    1.0,
                );
            }
            Focus::LuaSourceMode => match key.code {
                KeyCode::Left | KeyCode::Right | KeyCode::Enter | KeyCode::Char(' ') => {
                    self.strategy.lua_source_mode = self.strategy.lua_source_mode.toggle();
                }
                _ => {}
            },
            Focus::LuaFilePath => {
                if key.code == KeyCode::Enter {
                    match self.strategy.load_lua_file() {
                        Ok(lines) => self.push_log(format!(
                            "Loaded Lua file `{}` ({} lines)",
                            self.strategy.lua_file_path, lines
                        )),
                        Err(err) => self.push_log(format!(
                            "ERROR: failed to load Lua file `{}`: {}",
                            self.strategy.lua_file_path, err
                        )),
                    }
                } else {
                    edit_string(&mut self.strategy.lua_file_path, key);
                }
            }
            Focus::LuaEditor => {
                let _ = self.strategy.lua_editor.handle_key(key);
            }
            Focus::StrategyContinue => {
                if key.code == KeyCode::Enter {
                    let readiness = self.strategy_readiness();
                    if readiness.status == StrategyReadinessStatus::AwaitingHostedReplay {
                        #[cfg(feature = "replay")]
                        {
                            self.screen = Screen::Replay;
                            if self.replay_downloader.ninja_stream {
                                self.replay_view = ReplayView::StreamSetup;
                                self.replay_downloader.stream_stage = StreamReplayStage::Session;
                                self.focus = Focus::ReplayDownloadStart;
                            } else {
                                self.open_ninjatrader_stream_setup();
                            }
                            self.status = readiness.blockers.first().cloned().unwrap_or_else(|| {
                                "Start a hosted Replay stream before evaluating strategy readiness."
                                    .to_string()
                            });
                            self.push_log(self.status.clone());
                        }
                        #[cfg(not(feature = "replay"))]
                        {
                            self.screen = Screen::Dashboard;
                            self.status = "Hosted Replay is unavailable in this build.".to_string();
                        }
                        return;
                    }
                    if readiness.status == StrategyReadinessStatus::NeedsAttention {
                        self.status = readiness.blockers.first().cloned().unwrap_or_else(|| {
                            "Review strategy setup before continuing.".to_string()
                        });
                        self.push_log(format!("Strategy setup needs attention: {}", self.status));
                        return;
                    }

                    self.screen = Screen::Dashboard;
                    self.focus = Focus::AccountList;
                    self.sync_selected_account(cmd_tx);
                    if readiness.can_arm() {
                        self.arm_native_strategy(cmd_tx);
                        #[cfg(feature = "replay")]
                        if self.session_kind.is_ninjatrader_replay()
                            && let Some(speed) = self.ninja_replay_resume_speed
                        {
                            let _ =
                                cmd_tx.send(ServiceCommand::SetNinjaTraderReplaySpeed { speed });
                        }
                    } else {
                        self.push_log(format!(
                            "Opening the dashboard in {} mode.",
                            readiness.status.label().to_ascii_lowercase()
                        ));
                    }
                    self.push_log(format!(
                        "Strategy selected: {}",
                        self.strategy.summary_label()
                    ));
                    if self.strategy.kind == StrategyKind::Native {
                        self.push_log(format!(
                            "Strategy config: {}",
                            self.native_summary_for_display()
                        ));
                    }
                }
            }
            Focus::EngineList
            | Focus::Env
            | Focus::AuthMode
            | Focus::LogMode
            | Focus::TokenOverride
            | Focus::Username
            | Focus::Password
            | Focus::ApiKey
            | Focus::AppId
            | Focus::AppVersion
            | Focus::Cid
            | Focus::Secret
            | Focus::TokenPath
            | Focus::BrokerList
            | Focus::Connect
            | Focus::ReplayMode
            | Focus::AccountList
            | Focus::InstrumentQuery
            | Focus::BarTypeToggle
            | Focus::BarValue
            | Focus::CandleModeToggle
            | Focus::ContractList => {}
            #[cfg(feature = "replay")]
            Focus::ReplayInstrumentQuery
            | Focus::ReplayDataset
            | Focus::ReplayInitialCapital
            | Focus::ReplayMarginPerContract
            | Focus::ReplaySafetyBuffer
            | Focus::ReplaySafetyBufferPercent
            | Focus::ReplayViewList
            | Focus::ReplayViewId
            | Focus::ReplayViewPreset
            | Focus::ReplayViewTradingDate
            | Focus::ReplayViewStart
            | Focus::ReplayViewEnd
            | Focus::ReplayViewTimezone
            | Focus::ReplayViewWarmupMinutes
            | Focus::ReplayViewSave
            | Focus::ReplayDownloadProvider
            | Focus::ReplayDownloadEnv
            | Focus::ReplayDownloadInstrument
            | Focus::ReplayDownloadContract
            | Focus::ReplayDownloadStart
            | Focus::ReplayDownloadStartTime
            | Focus::ReplayDownloadEnd
            | Focus::ReplayDownloadEndTime
            | Focus::ReplayDownloadSource
            | Focus::ReplayDownloadSpeed
            | Focus::ReplayDownloadBarType
            | Focus::ReplayDownloadBarValue
            | Focus::ReplayDownloadCandleMode
            | Focus::ReplayDownloadName
            | Focus::ReplayDownloadTags
            | Focus::ReplayDownloadCacheRoot
            | Focus::ReplayDownloadSubmit => {}
        }
    }

    pub(in crate::app) fn render_strategy_screen(&self, frame: &mut Frame<'_>, area: Rect) {
        let columns = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(38), Constraint::Percentage(62)])
            .split(area);

        let notes_lines = self.strategy_notes_lines();
        let notes_height = (notes_lines.len() as u16).saturating_add(2);
        let left = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(10), Constraint::Length(notes_height)])
            .split(columns[0]);

        let setup_lines = self.strategy_setup_lines();
        let setup_scroll = focused_paragraph_scroll_offset(&setup_lines, left[0]);
        let setup = Paragraph::new(setup_lines)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title("Strategy Setup"),
            )
            .scroll((setup_scroll, 0))
            .wrap(Wrap { trim: false });
        frame.render_widget(setup, left[0]);

        let notes = Paragraph::new(notes_lines)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title("Execution Priority"),
            )
            .wrap(Wrap { trim: true });
        frame.render_widget(notes, left[1]);

        let right = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(16), Constraint::Length(10)])
            .split(columns[1]);

        let editor = Paragraph::new(self.strategy_detail_lines())
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(self.strategy_detail_title()),
            )
            .wrap(Wrap { trim: false });
        frame.render_widget(editor, right[0]);

        let preview = Paragraph::new(self.strategy_preview_lines())
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title("Strategy Draft + Engine"),
            )
            .wrap(Wrap { trim: true });
        frame.render_widget(preview, right[1]);
    }
}
