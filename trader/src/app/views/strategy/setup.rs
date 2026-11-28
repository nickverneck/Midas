use super::super::super::*;

impl App {
    pub(in crate::app) fn strategy_setup_lines(&self) -> Vec<Line<'static>> {
        let mut lines = vec![styled_line(
            format!("Strategy Type: {}", self.strategy.kind.label()),
            self.focus == Focus::StrategyKind,
        )];

        lines.push(styled_line(
            format!(
                "Order Qty: {}",
                self.strategy_numeric_value(Focus::OrderQty, self.strategy.order_qty.to_string(),)
            ),
            self.focus == Focus::OrderQty,
        ));

        if self.strategy.kind == StrategyKind::Native {
            lines.push(styled_line(
                format!("Native Strategy: {}", self.strategy.native_strategy.label()),
                self.focus == Focus::NativeStrategy,
            ));
            lines.push(styled_line(
                format!(
                    "Signal Timing: {}",
                    self.strategy.native_signal_timing.label()
                ),
                self.focus == Focus::NativeSignalTiming,
            ));
            lines.push(styled_line(
                format!(
                    "Signal Delay Bars: {}",
                    self.strategy_numeric_value(
                        Focus::NativeSignalDelayBars,
                        self.strategy.native_signal_delay_bars.to_string(),
                    )
                ),
                self.focus == Focus::NativeSignalDelayBars,
            ));
            lines.push(styled_line(
                format!(
                    "Execution Path: {}",
                    self.strategy.native_execution_path.label()
                ),
                self.focus == Focus::NativeExecutionPath,
            ));
            lines.push(styled_line(
                format!(
                    "Reversal Mode: {}",
                    self.strategy.native_reversal_mode.label()
                ),
                self.focus == Focus::NativeReversalMode,
            ));
            lines.push(styled_line(
                format!("Blockout: {}", bool_label(self.strategy.blockout_enabled)),
                self.focus == Focus::NativeBlockoutEnabled,
            ));
            lines.push(styled_line(
                format!(
                    "Blockout Minutes Before Close: {}",
                    self.strategy_numeric_value(
                        Focus::NativeBlockoutMinutes,
                        format!("{:.0}", self.strategy.blockout_minutes_before_close),
                    )
                ),
                self.focus == Focus::NativeBlockoutMinutes,
            ));
            lines.push(styled_line(
                format!(
                    "Daily Window: {}",
                    bool_label(self.strategy.daily_window.enabled)
                ),
                self.focus == Focus::DailyWindowEnabled,
            ));
            if self.strategy.daily_window.enabled {
                lines.push(styled_line(
                    format!("Window Timezone: {}", self.strategy.daily_window.timezone),
                    self.focus == Focus::DailyWindowTimezone,
                ));
                lines.push(styled_line(
                    format!(
                        "Window Start (HH:MM): {}",
                        self.strategy.daily_window.start_local
                    ),
                    self.focus == Focus::DailyWindowStart,
                ));
                lines.push(styled_line(
                    format!(
                        "Window End (HH:MM): {}",
                        self.strategy.daily_window.end_local
                    ),
                    self.focus == Focus::DailyWindowEnd,
                ));
                lines.push(styled_line(
                    format!(
                        "Flatten At Session End: {}",
                        bool_label(self.strategy.daily_window.flatten_at_session_end)
                    ),
                    self.focus == Focus::FlattenAtSessionEnd,
                ));
            }

            let show_protection_controls = self.native_protection_controls_visible();
            match self.strategy.native_strategy {
                NativeStrategyKind::HmaAngle => {
                    lines.push(styled_line(
                        format!(
                            "HMA Length: {}",
                            self.strategy_numeric_value(
                                Focus::HmaLength,
                                self.strategy.native_hma.hma_length.to_string(),
                            )
                        ),
                        self.focus == Focus::HmaLength,
                    ));
                    lines.push(styled_line(
                        format!(
                            "Min Angle: {}",
                            self.strategy_numeric_value(
                                Focus::HmaMinAngle,
                                format!("{:.1}", self.strategy.native_hma.min_angle),
                            )
                        ),
                        self.focus == Focus::HmaMinAngle,
                    ));
                    lines.push(styled_line(
                        format!(
                            "Angle Lookback: {}",
                            self.strategy_numeric_value(
                                Focus::HmaAngleLookback,
                                self.strategy.native_hma.angle_lookback.to_string(),
                            )
                        ),
                        self.focus == Focus::HmaAngleLookback,
                    ));
                    lines.push(styled_line(
                        format!(
                            "Bars Required: {}",
                            self.strategy_numeric_value(
                                Focus::HmaBarsRequired,
                                self.strategy.native_hma.bars_required_to_trade.to_string(),
                            )
                        ),
                        self.focus == Focus::HmaBarsRequired,
                    ));
                    lines.push(styled_line(
                        format!(
                            "Longs Only: {}",
                            bool_label(self.strategy.native_hma.longs_only)
                        ),
                        self.focus == Focus::HmaLongsOnly,
                    ));
                    lines.push(styled_line(
                        format!(
                            "Inverted: {}",
                            bool_label(self.strategy.native_hma.inverted)
                        ),
                        self.focus == Focus::HmaInverted,
                    ));
                    if show_protection_controls {
                        lines.push(styled_line(
                            format!(
                                "Take Profit Ticks: {}",
                                self.strategy_numeric_value(
                                    Focus::HmaTakeProfitTicks,
                                    format!("{:.0}", self.strategy.native_hma.take_profit_ticks),
                                )
                            ),
                            self.focus == Focus::HmaTakeProfitTicks,
                        ));
                        lines.push(styled_line(
                            format!(
                                "Stop Loss Ticks: {}",
                                self.strategy_numeric_value(
                                    Focus::HmaStopLossTicks,
                                    format!("{:.0}", self.strategy.native_hma.stop_loss_ticks),
                                )
                            ),
                            self.focus == Focus::HmaStopLossTicks,
                        ));
                        lines.push(styled_line(
                            format!(
                                "Trailing Stop: {}",
                                bool_label(self.strategy.native_hma.use_trailing_stop)
                            ),
                            self.focus == Focus::HmaTrailingStop,
                        ));
                        if self.strategy.native_hma.use_trailing_stop {
                            lines.push(styled_line(
                                format!(
                                    "Trail Trigger Ticks: {}",
                                    self.strategy_numeric_value(
                                        Focus::HmaTrailTriggerTicks,
                                        format!(
                                            "{:.0}",
                                            self.strategy.native_hma.trail_trigger_ticks
                                        ),
                                    )
                                ),
                                self.focus == Focus::HmaTrailTriggerTicks,
                            ));
                            lines.push(styled_line(
                                format!(
                                    "Trail Offset Ticks: {}",
                                    self.strategy_numeric_value(
                                        Focus::HmaTrailOffsetTicks,
                                        format!(
                                            "{:.0}",
                                            self.strategy.native_hma.trail_offset_ticks
                                        ),
                                    )
                                ),
                                self.focus == Focus::HmaTrailOffsetTicks,
                            ));
                        }
                    }
                }
                NativeStrategyKind::EmaCross
                | NativeStrategyKind::HmaCross
                | NativeStrategyKind::VolumeAdaptiveHmaCross
                | NativeStrategyKind::VolumeAdaptiveEmaCross => {
                    let (
                        label,
                        fast_length,
                        slow_length,
                        inverted,
                        take_profit_ticks,
                        stop_loss_ticks,
                        use_trailing_stop,
                        trail_trigger_ticks,
                        trail_offset_ticks,
                    ) = match self.strategy.native_strategy {
                        NativeStrategyKind::EmaCross => (
                            "EMA",
                            self.strategy.native_ema.fast_length,
                            self.strategy.native_ema.slow_length,
                            self.strategy.native_ema.inverted,
                            self.strategy.native_ema.take_profit_ticks,
                            self.strategy.native_ema.stop_loss_ticks,
                            self.strategy.native_ema.use_trailing_stop,
                            self.strategy.native_ema.trail_trigger_ticks,
                            self.strategy.native_ema.trail_offset_ticks,
                        ),
                        NativeStrategyKind::HmaCross => (
                            "HMA",
                            self.strategy.native_hma_cross.fast_length,
                            self.strategy.native_hma_cross.slow_length,
                            self.strategy.native_hma_cross.inverted,
                            self.strategy.native_hma_cross.take_profit_ticks,
                            self.strategy.native_hma_cross.stop_loss_ticks,
                            self.strategy.native_hma_cross.use_trailing_stop,
                            self.strategy.native_hma_cross.trail_trigger_ticks,
                            self.strategy.native_hma_cross.trail_offset_ticks,
                        ),
                        NativeStrategyKind::VolumeAdaptiveHmaCross => (
                            "HMA+RVOL",
                            self.strategy.native_volume_hma_cross.hma_cross.fast_length,
                            self.strategy.native_volume_hma_cross.hma_cross.slow_length,
                            self.strategy.native_volume_hma_cross.hma_cross.inverted,
                            self.strategy
                                .native_volume_hma_cross
                                .hma_cross
                                .take_profit_ticks,
                            self.strategy
                                .native_volume_hma_cross
                                .hma_cross
                                .stop_loss_ticks,
                            self.strategy
                                .native_volume_hma_cross
                                .hma_cross
                                .use_trailing_stop,
                            self.strategy
                                .native_volume_hma_cross
                                .hma_cross
                                .trail_trigger_ticks,
                            self.strategy
                                .native_volume_hma_cross
                                .hma_cross
                                .trail_offset_ticks,
                        ),
                        NativeStrategyKind::VolumeAdaptiveEmaCross => (
                            "EMA+RVOL",
                            self.strategy.native_volume_ema_cross.ema_cross.fast_length,
                            self.strategy.native_volume_ema_cross.ema_cross.slow_length,
                            self.strategy.native_volume_ema_cross.ema_cross.inverted,
                            self.strategy
                                .native_volume_ema_cross
                                .ema_cross
                                .take_profit_ticks,
                            self.strategy
                                .native_volume_ema_cross
                                .ema_cross
                                .stop_loss_ticks,
                            self.strategy
                                .native_volume_ema_cross
                                .ema_cross
                                .use_trailing_stop,
                            self.strategy
                                .native_volume_ema_cross
                                .ema_cross
                                .trail_trigger_ticks,
                            self.strategy
                                .native_volume_ema_cross
                                .ema_cross
                                .trail_offset_ticks,
                        ),
                        NativeStrategyKind::HmaAngle => unreachable!(),
                        NativeStrategyKind::HeikinAshiColor => unreachable!(),
                        NativeStrategyKind::Adx => unreachable!(),
                    };
                    lines.push(styled_line(
                        format!(
                            "Fast {label} Length: {}",
                            self.strategy_numeric_value(
                                Focus::EmaFastLength,
                                fast_length.to_string(),
                            )
                        ),
                        self.focus == Focus::EmaFastLength,
                    ));
                    lines.push(styled_line(
                        format!(
                            "Slow {label} Length: {}",
                            self.strategy_numeric_value(
                                Focus::EmaSlowLength,
                                slow_length.to_string(),
                            )
                        ),
                        self.focus == Focus::EmaSlowLength,
                    ));
                    lines.push(styled_line(
                        format!("Inverted: {}", bool_label(inverted)),
                        self.focus == Focus::EmaInverted,
                    ));
                    if matches!(
                        self.strategy.native_strategy,
                        NativeStrategyKind::EmaCross
                            | NativeStrategyKind::HmaCross
                            | NativeStrategyKind::VolumeAdaptiveEmaCross
                            | NativeStrategyKind::VolumeAdaptiveHmaCross
                    ) {
                        let gate = self
                            .native_direction_gate()
                            .expect("cross strategies have a direction gate");
                        lines.push(styled_line(
                            format!("EMA Direction Gate: {}", bool_label(gate.enabled)),
                            self.focus == Focus::EmaDirectionGateEnabled,
                        ));
                        if gate.enabled {
                            lines.push(styled_line(
                                format!("Invert EMA Gate: {}", bool_label(gate.inverted)),
                                self.focus == Focus::EmaDirectionGateInverted,
                            ));
                            lines.push(styled_line(
                                format!(
                                    "Only Enter When Flat: {}",
                                    bool_label(gate.flat_only_entries)
                                ),
                                self.focus == Focus::EmaDirectionGateFlatOnly,
                            ));
                            lines.push(styled_line(
                                format!(
                                    "Exit on Opposite Cross Blocked by Gate: {}",
                                    bool_label(gate.exit_on_blocked_cross)
                                ),
                                self.focus == Focus::EmaDirectionGateExitBlockedCross,
                            ));
                            lines.push(styled_line(
                                format!(
                                    "Gate Fast EMA Length: {}",
                                    self.strategy_numeric_value(
                                        Focus::EmaDirectionGateFastLength,
                                        gate.fast_length.to_string(),
                                    )
                                ),
                                self.focus == Focus::EmaDirectionGateFastLength,
                            ));
                            lines.push(styled_line(
                                format!(
                                    "Gate Slow EMA Length: {}",
                                    self.strategy_numeric_value(
                                        Focus::EmaDirectionGateSlowLength,
                                        gate.slow_length.to_string(),
                                    )
                                ),
                                self.focus == Focus::EmaDirectionGateSlowLength,
                            ));
                        }
                    }
                    if matches!(
                        self.strategy.native_strategy,
                        NativeStrategyKind::VolumeAdaptiveHmaCross
                            | NativeStrategyKind::VolumeAdaptiveEmaCross
                    ) {
                        let config = if self.strategy.native_strategy
                            == NativeStrategyKind::VolumeAdaptiveEmaCross
                        {
                            &self.strategy.native_volume_ema_cross.volume_regime
                        } else {
                            &self.strategy.native_volume_hma_cross.volume_regime
                        };
                        lines.push(styled_line(
                            format!(
                                "Volume Lookback Bars: {}",
                                self.strategy_numeric_value(
                                    Focus::VolumeHmaLookbackBars,
                                    config.lookback_bars.to_string(),
                                )
                            ),
                            self.focus == Focus::VolumeHmaLookbackBars,
                        ));
                        lines.push(styled_line(
                            format!(
                                "Invert Below Relative Volume: {}",
                                self.strategy_numeric_value(
                                    Focus::VolumeHmaInvertBelowRatio,
                                    format!("{:.2}", config.invert_below_relative_volume),
                                )
                            ),
                            self.focus == Focus::VolumeHmaInvertBelowRatio,
                        ));
                    }
                    if show_protection_controls {
                        lines.push(styled_line(
                            format!(
                                "Take Profit Ticks: {}",
                                self.strategy_numeric_value(
                                    Focus::EmaTakeProfitTicks,
                                    format!("{:.0}", take_profit_ticks),
                                )
                            ),
                            self.focus == Focus::EmaTakeProfitTicks,
                        ));
                        lines.push(styled_line(
                            format!(
                                "Stop Loss Ticks: {}",
                                self.strategy_numeric_value(
                                    Focus::EmaStopLossTicks,
                                    format!("{:.0}", stop_loss_ticks),
                                )
                            ),
                            self.focus == Focus::EmaStopLossTicks,
                        ));
                        lines.push(styled_line(
                            format!("Trailing Stop: {}", bool_label(use_trailing_stop)),
                            self.focus == Focus::EmaTrailingStop,
                        ));
                        if use_trailing_stop {
                            lines.push(styled_line(
                                format!(
                                    "Trail Trigger Ticks: {}",
                                    self.strategy_numeric_value(
                                        Focus::EmaTrailTriggerTicks,
                                        format!("{:.0}", trail_trigger_ticks),
                                    )
                                ),
                                self.focus == Focus::EmaTrailTriggerTicks,
                            ));
                            lines.push(styled_line(
                                format!(
                                    "Trail Offset Ticks: {}",
                                    self.strategy_numeric_value(
                                        Focus::EmaTrailOffsetTicks,
                                        format!("{:.0}", trail_offset_ticks),
                                    )
                                ),
                                self.focus == Focus::EmaTrailOffsetTicks,
                            ));
                        }
                    }
                }
                NativeStrategyKind::HeikinAshiColor => {
                    lines.push(Line::from("Completed Heikin-Ashi color transitions"));
                    lines.push(Line::from("Green transition: Buy | Red transition: Sell"));
                    lines.push(styled_line(
                        format!(
                            "Inverted: {}",
                            bool_label(self.strategy.native_heikin_ashi.inverted)
                        ),
                        self.focus == Focus::EmaInverted,
                    ));
                }
                NativeStrategyKind::Adx => {
                    let config = &self.strategy.native_adx;
                    lines.push(styled_line(
                        format!(
                            "ADX Length: {}",
                            self.strategy_numeric_value(
                                Focus::AdxLength,
                                config.adx_length.to_string(),
                            )
                        ),
                        self.focus == Focus::AdxLength,
                    ));
                    lines.push(styled_line(
                        format!(
                            "ADX Entry Threshold: {}",
                            self.strategy_numeric_value(
                                Focus::AdxEntryThreshold,
                                format!("{:.1}", config.adx_entry_threshold),
                            )
                        ),
                        self.focus == Focus::AdxEntryThreshold,
                    ));
                    lines.push(styled_line(
                        format!(
                            "ADX Exit Threshold: {}",
                            self.strategy_numeric_value(
                                Focus::AdxExitThreshold,
                                format!("{:.1}", config.adx_exit_threshold),
                            )
                        ),
                        self.focus == Focus::AdxExitThreshold,
                    ));
                    lines.push(styled_line(
                        format!(
                            "DI Imbalance Threshold: {}",
                            self.strategy_numeric_value(
                                Focus::AdxDiImbalance,
                                format!("{:.2}", config.di_imbalance_threshold),
                            )
                        ),
                        self.focus == Focus::AdxDiImbalance,
                    ));
                    lines.push(styled_line(
                        format!(
                            "Slope Lookback: {}",
                            self.strategy_numeric_value(
                                Focus::AdxSlopeLookback,
                                config.slope_lookback.to_string(),
                            )
                        ),
                        self.focus == Focus::AdxSlopeLookback,
                    ));
                    lines.push(styled_line(
                        format!(
                            "Dominance Bars: {}",
                            self.strategy_numeric_value(
                                Focus::AdxDominanceBars,
                                config.dominance_bars.to_string(),
                            )
                        ),
                        self.focus == Focus::AdxDominanceBars,
                    ));
                    lines.push(styled_line(
                        format!(
                            "Breakout Lookback: {} (0 disables)",
                            self.strategy_numeric_value(
                                Focus::AdxBreakoutLookback,
                                config.breakout_lookback.to_string(),
                            )
                        ),
                        self.focus == Focus::AdxBreakoutLookback,
                    ));
                    lines.push(styled_line(
                        format!("Inverted: {}", bool_label(config.inverted)),
                        self.focus == Focus::AdxInverted,
                    ));
                    if show_protection_controls {
                        lines.push(styled_line(
                            format!(
                                "Take Profit Ticks: {}",
                                self.strategy_numeric_value(
                                    Focus::AdxTakeProfitTicks,
                                    format!("{:.0}", config.take_profit_ticks),
                                )
                            ),
                            self.focus == Focus::AdxTakeProfitTicks,
                        ));
                        lines.push(styled_line(
                            format!(
                                "Stop Loss Ticks: {}",
                                self.strategy_numeric_value(
                                    Focus::AdxStopLossTicks,
                                    format!("{:.0}", config.stop_loss_ticks),
                                )
                            ),
                            self.focus == Focus::AdxStopLossTicks,
                        ));
                        lines.push(styled_line(
                            format!("Trailing Stop: {}", bool_label(config.use_trailing_stop)),
                            self.focus == Focus::AdxTrailingStop,
                        ));
                        if config.use_trailing_stop {
                            lines.push(styled_line(
                                format!(
                                    "Trail Trigger Ticks: {}",
                                    self.strategy_numeric_value(
                                        Focus::AdxTrailTriggerTicks,
                                        format!("{:.0}", config.trail_trigger_ticks),
                                    )
                                ),
                                self.focus == Focus::AdxTrailTriggerTicks,
                            ));
                            lines.push(styled_line(
                                format!(
                                    "Trail Offset Ticks: {}",
                                    self.strategy_numeric_value(
                                        Focus::AdxTrailOffsetTicks,
                                        format!("{:.0}", config.trail_offset_ticks),
                                    )
                                ),
                                self.focus == Focus::AdxTrailOffsetTicks,
                            ));
                        }
                    }
                }
            }

            if let Some(auto_trail) = self.displayed_auto_trail() {
                lines.push(Line::from(format_auto_trail_preview(auto_trail)));
                if let Some(live_line) = format_auto_trail_live(auto_trail) {
                    lines.push(Line::from(live_line));
                }
            }

            let controls_hint = if show_protection_controls {
                "Type numbers or use Left/Right for numeric fields. Left/Right/Enter toggles timing and reversal mode. Zero TP/SL disables them."
            } else {
                "Type numbers or use Left/Right for numeric fields. Left/Right/Enter toggles timing and reversal mode."
            };
            lines.push(Line::from(controls_hint));
        } else if self.strategy.kind == StrategyKind::Lua {
            lines.push(styled_line(
                format!("Lua Input: {}", self.strategy.lua_source_mode.label()),
                self.focus == Focus::LuaSourceMode,
            ));
            if self.strategy.lua_source_mode == LuaSourceMode::File {
                lines.push(styled_line(
                    format!("Lua File: {}", self.strategy.lua_file_path),
                    self.focus == Focus::LuaFilePath,
                ));
                lines.push(Line::from(
                    "Press Enter on Lua File to load it into the preview/editor.",
                ));
            } else {
                lines.push(styled_line(
                    format!(
                        "Lua Editor: {} mode, {} lines",
                        self.strategy.lua_editor.mode().label(),
                        self.strategy.lua_editor.line_count()
                    ),
                    self.focus == Focus::LuaEditor,
                ));
                lines.push(Line::from(
                    "Normal mode: h j k l move, i insert, a append, o new line, x delete.",
                ));
            }
        }

        lines.push(Line::from(""));
        lines.push(styled_line(
            self.strategy_continue_label(),
            self.focus == Focus::StrategyContinue,
        ));
        lines
    }

    pub(in crate::app) fn strategy_notes_lines(&self) -> Vec<Line<'static>> {
        let mut lines = vec![Line::from(
            "Strategy edits are a draft until you press Enter on Continue.",
        )];

        match self.strategy.kind {
            StrategyKind::Native => {
                lines.extend([
                    Line::from("Native can run on closed bars or live bars."),
                    Line::from("Closed-bar delay waits extra completed bars before entry."),
                    Line::from("Direct reversal is fastest."),
                    Line::from("Flatten > Confirm > Enter is safer."),
                    Line::from(
                        "Flatten > Enter (No Confirm) is Simulation-only and may race the flatten fill.",
                    ),
                    Line::from("CloseAll > Enter submits close-all and the broker-owned reverse entry immediately."),
                ]);
                if self.native_protection_controls_visible() {
                    lines.push(Line::from("TP/SL/trailing stop settings are in ticks."));
                }
                lines.extend([
                    Line::from("Blockout can flatten before close and hold until reopen."),
                    Line::from("Controls: Up/Down move, Left/Right edit."),
                ]);
                match self.strategy_readiness().status {
                    StrategyReadinessStatus::ReadyToArm => {
                        if self.session_kind.is_ninjatrader_replay() {
                            lines.push(Line::from(
                                "Continue applies and explicitly arms this strategy on the hosted Replay account; the paused provider clock then resumes.",
                            ));
                        } else if self.session_kind == SessionKind::Replay {
                            lines.push(Line::from(
                                "Continue applies this draft and arms it for local Replay.",
                            ));
                        } else {
                            lines.push(Line::from(
                                "Continue applies this draft and arms the strategy.",
                            ));
                        }
                    }
                    StrategyReadinessStatus::AwaitingHostedReplay => {
                        lines.push(Line::from(
                            "Start the hosted Replay stream first; readiness will be checked after its account loads.",
                        ));
                    }
                    StrategyReadinessStatus::NeedsAttention => {
                        lines.push(Line::from(
                            "Continue stays here until setup is ready; engine config is unchanged.",
                        ));
                    }
                    StrategyReadinessStatus::MonitorOnly | StrategyReadinessStatus::PreviewOnly => {
                        lines.push(Line::from(
                            "Continue opens the dashboard without applying or arming this draft.",
                        ));
                    }
                }
            }
            StrategyKind::Lua => lines.extend([
                Line::from("Lua can load from file or editor."),
                Line::from("Controls: Up/Down move, Enter loads or continues."),
                Line::from("Lua normal: h/j/k/l move, i/a/o/x edit."),
                Line::from("Lua insert: type, Enter newline, Esc exit."),
            ]),
            StrategyKind::MachineLearning => lines.extend([
                Line::from("Machine Learning strategies are not available in the TUI."),
                Line::from("Controls: Up/Down move, Enter continues."),
            ]),
        }

        lines
    }

    pub(in crate::app) fn strategy_preview_lines(&self) -> Vec<Line<'static>> {
        let readiness = self.strategy_readiness();
        let mut lines = vec![
            Line::from(format!(
                "Draft: {} (pending until Continue)",
                self.strategy.summary_label()
            )),
            Line::from(format!("Engine: {}", self.engine_strategy_label())),
            Line::from(match self.strategy.kind {
                StrategyKind::Native if self.automated_strategy_affordance_visible() => {
                    format!(
                        "Native Rust {} is selected in this draft.",
                        self.strategy.native_strategy.label()
                    )
                }
                StrategyKind::Native if self.ninjatrader_replay_awaiting_account() => format!(
                    "Native Rust {} is selected for the upcoming hosted Replay stream.",
                    self.strategy.native_strategy.label()
                ),
                StrategyKind::Native => format!(
                    "Native Rust {} is selected for monitor-only observation.",
                    self.strategy.native_strategy.label()
                ),
                StrategyKind::Lua => {
                    if self.session_kind == SessionKind::Replay
                        && self.selected_broker == BrokerKind::Tradovate
                    {
                        "Lua runs in the guarded cached replay simulator; live and hosted Replay execution are disabled.".to_string()
                    } else {
                        "Lua runs only in cached Tradovate replay.".to_string()
                    }
                }
                StrategyKind::MachineLearning => {
                    "Machine Learning remains lowest execution priority.".to_string()
                }
            }),
            Line::from(format!("Runtime: {}", self.strategy_runtime_summary())),
            Line::from(format!("Readiness: {}", readiness.status.label())),
        ];

        let blocker_prefix = match readiness.status {
            StrategyReadinessStatus::NeedsAttention => "Needs attention",
            StrategyReadinessStatus::AwaitingHostedReplay => "Waiting for Replay",
            StrategyReadinessStatus::PreviewOnly => "Preview only",
            _ => "Monitor",
        };
        for reason in readiness.blockers.iter().take(2) {
            lines.push(Line::from(format!("{blocker_prefix}: {reason}")));
        }
        for adjustment in readiness.adjustments.iter().take(2) {
            lines.push(Line::from(format!("Will adjust on arm: {adjustment}")));
        }
        for warning in readiness.warnings.iter().take(2) {
            lines.push(Line::from(format!("Warning: {warning}")));
        }

        if self.strategy.kind == StrategyKind::Native {
            lines.push(Line::from(self.native_summary_for_display()));
        } else if self.strategy.kind == StrategyKind::Lua {
            lines.push(Line::from(format!(
                "Lua editor mode: {}",
                self.strategy.lua_editor.mode().label()
            )));
            lines.push(Line::from(format!(
                "Lua text size: {} chars",
                self.strategy.lua_editor.text().len()
            )));
        }

        lines
    }
}
