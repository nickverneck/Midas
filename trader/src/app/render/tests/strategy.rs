use super::support::*;

#[test]
fn strategy_reversal_mode_cycles_through_all_options() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, _cmd_rx) = unbounded_channel();
    app.screen = Screen::Strategy;
    app.focus = Focus::NativeReversalMode;

    assert_eq!(
        app.strategy.native_reversal_mode,
        NativeReversalMode::Direct
    );

    app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
    assert_eq!(
        app.strategy.native_reversal_mode,
        NativeReversalMode::FlattenConfirmEnter
    );

    app.handle_strategy_key(key(KeyCode::Left), &cmd_tx);
    assert_eq!(
        app.strategy.native_reversal_mode,
        NativeReversalMode::Direct
    );

    app.handle_strategy_key(key(KeyCode::Left), &cmd_tx);
    assert_eq!(
        app.strategy.native_reversal_mode,
        NativeReversalMode::CloseAllEnter
    );

    app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
    assert_eq!(
        app.strategy.native_reversal_mode,
        NativeReversalMode::Direct
    );

    app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
    assert_eq!(
        app.strategy.native_reversal_mode,
        NativeReversalMode::FlattenConfirmEnter
    );

    app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
    assert_eq!(
        app.strategy.native_reversal_mode,
        NativeReversalMode::FlattenEnter
    );

    app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
    assert_eq!(
        app.strategy.native_reversal_mode,
        NativeReversalMode::CloseAllEnter
    );

    app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
    assert_eq!(
        app.strategy.native_reversal_mode,
        NativeReversalMode::Direct
    );
}

#[test]
fn no_confirm_reversal_is_limited_to_tradovate_sim_with_broker_protection() {
    let mut app = App::new(AppConfig::default());
    enable_tradovate_controls(&mut app);
    app.form.env = TradingEnvironment::Live;
    app.strategy.native_strategy = NativeStrategyKind::EmaCross;
    app.strategy.native_reversal_mode = NativeReversalMode::FlattenEnter;
    app.strategy.native_ema.take_profit_ticks = 8.0;

    let readiness = app.strategy_readiness();

    assert_eq!(readiness.status, StrategyReadinessStatus::NeedsAttention);
    assert!(
        readiness
            .blockers
            .iter()
            .any(|blocker| blocker.contains("restricted to Simulation"))
    );

    app.form.env = TradingEnvironment::Sim;
    app.strategy.native_ema.take_profit_ticks = 0.0;
    let readiness = app.strategy_readiness();
    assert!(
        readiness
            .blockers
            .iter()
            .any(|blocker| blocker.contains("requires broker-owned TP/SL"))
    );
}

#[test]
fn strategy_setup_scrolls_focused_option_into_short_panel() {
    let mut app = App::new(AppConfig::default());
    enable_tradovate_controls(&mut app);
    app.strategy.native_strategy = NativeStrategyKind::EmaCross;
    app.strategy.native_reversal_mode = NativeReversalMode::FlattenConfirmEnter;
    app.strategy.native_ema.use_trailing_stop = true;
    app.focus = Focus::EmaTrailOffsetTicks;

    let lines = app.strategy_setup_lines();
    let offset = focused_paragraph_scroll_offset(&lines, Rect::new(0, 0, 120, 7));

    assert!(
        offset > 0,
        "short setup panel should scroll down to the focused strategy option"
    );
    assert_focused_line_visible(&lines, Rect::new(0, 0, 120, 7));
}

#[test]
fn daily_window_controls_render_and_are_keyboard_editable() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, _cmd_rx) = unbounded_channel();
    app.screen = Screen::Strategy;
    app.strategy.kind = StrategyKind::Native;
    app.strategy.native_strategy = NativeStrategyKind::EmaCross;

    let order = app.strategy_focus_order();
    let enabled = order
        .iter()
        .position(|focus| *focus == Focus::DailyWindowEnabled)
        .expect("daily window toggle should be focusable");
    let timezone = order
        .iter()
        .position(|focus| *focus == Focus::DailyWindowTimezone)
        .expect("daily window timezone should be focusable");
    let start = order
        .iter()
        .position(|focus| *focus == Focus::DailyWindowStart)
        .expect("daily window start should be focusable");
    let end = order
        .iter()
        .position(|focus| *focus == Focus::DailyWindowEnd)
        .expect("daily window end should be focusable");
    let flatten = order
        .iter()
        .position(|focus| *focus == Focus::FlattenAtSessionEnd)
        .expect("daily window flatten toggle should be focusable");
    assert!(enabled < timezone && timezone < start && start < end && end < flatten);

    let setup = strategy_setup_text(&app);
    for label in [
        "Daily Window: off",
        "Window Timezone: America/New_York",
        "Window Start (HH:MM): 08:30",
        "Window End (HH:MM): 11:15",
        "Flatten At Session End: off",
    ] {
        assert!(
            setup.iter().any(|line| line.contains(label)),
            "missing daily window control: {label}"
        );
    }

    app.focus = Focus::DailyWindowEnabled;
    app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
    assert!(app.strategy.daily_window.enabled);
    app.focus = Focus::FlattenAtSessionEnd;
    app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
    assert!(app.strategy.daily_window.flatten_at_session_end);

    app.focus = Focus::DailyWindowStart;
    app.handle_strategy_key(key(KeyCode::Enter), &cmd_tx);
    for ch in ['0', '9', ':', '0', '0'] {
        app.handle_strategy_key(key(KeyCode::Char(ch)), &cmd_tx);
    }
    assert_eq!(app.strategy.daily_window.start_local, "09:00");
}

#[test]
fn volume_cross_direction_gate_controls_are_keyboard_focusable_and_rendered() {
    for native_strategy in [
        NativeStrategyKind::VolumeAdaptiveEmaCross,
        NativeStrategyKind::VolumeAdaptiveHmaCross,
    ] {
        let mut app = App::new(AppConfig::default());
        let (cmd_tx, _cmd_rx) = unbounded_channel();
        app.screen = Screen::Strategy;
        app.strategy.kind = StrategyKind::Native;
        app.strategy.native_strategy = native_strategy;
        let gate = crate::strategies::ema_crossover_gate::EmaCrossoverGateConfig {
            enabled: false,
            fast_length: 3,
            slow_length: 8,
            ..crate::strategies::ema_crossover_gate::EmaCrossoverGateConfig::default()
        };
        match native_strategy {
            NativeStrategyKind::VolumeAdaptiveEmaCross => {
                app.strategy
                    .native_volume_ema_cross
                    .ema_cross
                    .direction_gate = gate;
            }
            NativeStrategyKind::VolumeAdaptiveHmaCross => {
                app.strategy
                    .native_volume_hma_cross
                    .hma_cross
                    .direction_gate = gate;
            }
            _ => unreachable!("loop contains only volume cross strategies"),
        }

        app.focus = Focus::EmaDirectionGateEnabled;
        app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
        assert!(app.native_direction_gate().expect("volume gate").enabled);

        let order = app.strategy_focus_order();
        let enabled_index = order
            .iter()
            .position(|focus| *focus == Focus::EmaDirectionGateEnabled)
            .expect("direction gate toggle should be keyboard-focusable");
        let fast_index = order
            .iter()
            .position(|focus| *focus == Focus::EmaDirectionGateFastLength)
            .expect("direction gate fast length should be keyboard-focusable");
        let slow_index = order
            .iter()
            .position(|focus| *focus == Focus::EmaDirectionGateSlowLength)
            .expect("direction gate slow length should be keyboard-focusable");
        let flat_only_index = order
            .iter()
            .position(|focus| *focus == Focus::EmaDirectionGateFlatOnly)
            .expect("flat-only entry toggle should be keyboard-focusable");
        assert!(
            enabled_index < flat_only_index
                && flat_only_index < fast_index
                && fast_index < slow_index
        );

        app.focus = Focus::EmaDirectionGateFastLength;
        app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
        let gate = app.native_direction_gate().expect("volume gate");
        assert_eq!(gate.fast_length, 4);
        assert_eq!(gate.slow_length, 8);

        let lines = app.strategy_setup_lines();
        for label in [
            "EMA Direction Gate: on",
            "Only Enter When Flat: on",
            "Gate Fast EMA Length: 4",
            "Gate Slow EMA Length: 8",
        ] {
            assert!(
                lines.iter().any(|line| line.to_string().contains(label)),
                "missing rendered volume gate control: {label}"
            );
        }
        app.focus = Focus::EmaDirectionGateFlatOnly;
        app.handle_strategy_key(key(KeyCode::Left), &cmd_tx);
        assert!(
            !app.native_direction_gate()
                .expect("volume gate")
                .flat_only_entries
        );
        assert_focused_line_visible(&lines, Rect::new(0, 0, 120, 30));
    }
}

#[test]
fn focused_list_state_selects_only_visible_focused_lists() {
    assert_eq!(focused_list_state(true, 7, 10).selected(), Some(7));
    assert_eq!(focused_list_state(false, 7, 10).selected(), None);
    assert_eq!(focused_list_state(true, 10, 10).selected(), None);
}

#[test]
fn strategy_setting_edit_updates_draft_without_service_command() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, mut cmd_rx) = unbounded_channel();
    enable_tradovate_controls(&mut app);
    app.screen = Screen::Strategy;
    app.focus = Focus::NativeReversalMode;

    app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);

    assert_eq!(
        app.strategy.native_reversal_mode,
        NativeReversalMode::FlattenConfirmEnter
    );
    assert!(
        cmd_rx.try_recv().is_err(),
        "strategy edits should stay draft-only until arm"
    );
}

#[test]
fn adx_focus_order_and_setup_expose_editable_fields() {
    let mut app = App::new(AppConfig::default());
    enable_tradovate_controls(&mut app);
    app.strategy.kind = StrategyKind::Native;
    app.strategy.native_strategy = NativeStrategyKind::Adx;
    app.strategy.native_execution_path = NativeExecutionPath::Guarded;
    app.strategy.native_reversal_mode = NativeReversalMode::FlattenConfirmEnter;
    app.strategy.native_adx.use_trailing_stop = true;

    let order = app.strategy_focus_order();
    let expected = [
        Focus::AdxLength,
        Focus::AdxEntryThreshold,
        Focus::AdxExitThreshold,
        Focus::AdxDiImbalance,
        Focus::AdxSlopeLookback,
        Focus::AdxDominanceBars,
        Focus::AdxBreakoutLookback,
        Focus::AdxInverted,
        Focus::AdxTakeProfitTicks,
        Focus::AdxStopLossTicks,
        Focus::AdxTrailingStop,
        Focus::AdxTrailTriggerTicks,
        Focus::AdxTrailOffsetTicks,
    ];
    let start = order
        .iter()
        .position(|focus| *focus == Focus::AdxLength)
        .expect("ADX controls should be in strategy focus order");
    assert_eq!(&order[start..start + expected.len()], expected);

    let setup = strategy_setup_text(&app);
    for label in [
        "ADX Length",
        "ADX Entry Threshold",
        "ADX Exit Threshold",
        "DI Imbalance Threshold",
        "Slope Lookback",
        "Dominance Bars",
        "Breakout Lookback",
        "Inverted",
        "Take Profit Ticks",
        "Stop Loss Ticks",
        "Trailing Stop",
        "Trail Trigger Ticks",
        "Trail Offset Ticks",
    ] {
        assert!(
            setup.iter().any(|line| line.contains(label)),
            "missing {label}"
        );
    }
}

#[test]
fn adx_controls_edit_and_toggle_without_commands() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, mut cmd_rx) = unbounded_channel();
    enable_tradovate_controls(&mut app);
    app.screen = Screen::Strategy;
    app.strategy.kind = StrategyKind::Native;
    app.strategy.native_strategy = NativeStrategyKind::Adx;

    app.focus = Focus::AdxLength;
    app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
    assert_eq!(app.strategy.native_adx.adx_length, 15);

    app.focus = Focus::AdxEntryThreshold;
    app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
    assert_eq!(app.strategy.native_adx.adx_entry_threshold, 26.0);

    app.focus = Focus::AdxDiImbalance;
    app.handle_strategy_key(key(KeyCode::Left), &cmd_tx);
    assert!((app.strategy.native_adx.di_imbalance_threshold - 0.09).abs() < 1e-9);

    app.focus = Focus::AdxBreakoutLookback;
    app.strategy.native_adx.breakout_lookback = 1;
    app.handle_strategy_key(key(KeyCode::Left), &cmd_tx);
    assert_eq!(app.strategy.native_adx.breakout_lookback, 0);

    app.focus = Focus::AdxInverted;
    assert!(!app.strategy.native_adx.inverted);
    app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
    assert!(app.strategy.native_adx.inverted);

    app.focus = Focus::AdxTrailingStop;
    assert!(!app.strategy.native_adx.use_trailing_stop);
    app.handle_strategy_key(key(KeyCode::Enter), &cmd_tx);
    assert!(app.strategy.native_adx.use_trailing_stop);

    assert!(
        cmd_rx.try_recv().is_err(),
        "draft edits must not send commands"
    );
}

#[test]
fn adx_focus_navigation_skips_disabled_trailing_detail() {
    let mut app = App::new(AppConfig::default());
    enable_tradovate_controls(&mut app);
    app.strategy.kind = StrategyKind::Native;
    app.strategy.native_strategy = NativeStrategyKind::Adx;
    app.strategy.native_reversal_mode = NativeReversalMode::FlattenConfirmEnter;
    app.strategy.native_adx.use_trailing_stop = false;

    let order = app.strategy_focus_order();
    assert!(order.contains(&Focus::AdxTrailingStop));
    assert!(!order.contains(&Focus::AdxTrailTriggerTicks));
    assert!(!order.contains(&Focus::AdxTrailOffsetTicks));

    app.focus = Focus::AdxTrailingStop;
    assert_eq!(app.next_strategy_focus(), Focus::StrategyContinue);

    app.strategy.native_adx.use_trailing_stop = true;
    assert_eq!(app.next_strategy_focus(), Focus::AdxTrailTriggerTicks);
}

#[test]
fn adx_config_is_dispatched_when_strategy_is_armed() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, mut cmd_rx) = unbounded_channel();
    enable_tradovate_controls(&mut app);
    app.accounts = vec![account(1, "DEMO4769136")];
    select_ready_contract(&mut app);
    app.screen = Screen::Strategy;
    app.focus = Focus::StrategyContinue;
    app.strategy.native_strategy = NativeStrategyKind::Adx;
    app.strategy.native_adx.adx_length = 7;
    app.strategy.native_adx.adx_entry_threshold = 20.0;
    app.strategy.native_adx.adx_exit_threshold = 10.0;
    app.strategy.native_adx.di_imbalance_threshold = 0.05;
    app.strategy.native_adx.slope_lookback = 1;
    app.strategy.native_adx.dominance_bars = 2;
    app.strategy.native_adx.breakout_lookback = 20;
    app.strategy.native_adx.take_profit_ticks = 70.0;

    app.handle_strategy_key(key(KeyCode::Enter), &cmd_tx);

    expect_select_account(&mut cmd_rx, 1);
    match cmd_rx.try_recv().expect("expected config sync command") {
        ServiceCommand::SetExecutionStrategyConfig(config) => {
            assert_eq!(config.native_strategy, NativeStrategyKind::Adx);
            assert_eq!(config.native_adx.adx_length, 7);
            assert_eq!(config.native_adx.adx_entry_threshold, 20.0);
            assert_eq!(config.native_adx.take_profit_ticks, 70.0);
        }
        _ => panic!("expected execution-config command"),
    }
    assert!(matches!(
        cmd_rx.try_recv().expect("expected arm command"),
        ServiceCommand::ArmExecutionStrategy
    ));
}

#[test]
fn lua_strategy_can_only_arm_from_cached_tradovate_replay_and_transports_source() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, mut cmd_rx) = unbounded_channel();
    enable_tradovate_controls(&mut app);
    app.session_kind = crate::broker::SessionKind::Replay;
    app.accounts = vec![account(1, "SIM")];
    select_ready_contract(&mut app);
    app.screen = Screen::Strategy;
    app.focus = Focus::StrategyContinue;
    app.strategy.kind = StrategyKind::Lua;
    app.strategy
        .lua_editor
        .set_text("function on_bar(ctx, bar) return 'buy' end");

    assert_eq!(
        app.strategy_readiness().status,
        StrategyReadinessStatus::ReadyToArm
    );
    app.handle_strategy_key(key(KeyCode::Enter), &cmd_tx);
    expect_select_account(&mut cmd_rx, 1);
    match cmd_rx
        .try_recv()
        .expect("Lua execution config should be sent")
    {
        ServiceCommand::SetExecutionStrategyConfig(config) => {
            assert_eq!(config.kind, StrategyKind::Lua);
            assert_eq!(
                config.lua.source,
                "function on_bar(ctx, bar) return 'buy' end"
            );
            assert_eq!(config.native_execution_path, NativeExecutionPath::Guarded);
        }
        _ => panic!("expected Lua execution config"),
    }
    assert!(matches!(
        cmd_rx.try_recv(),
        Ok(ServiceCommand::ArmExecutionStrategy)
    ));

    app.session_kind = crate::broker::SessionKind::Live;
    assert_eq!(
        app.strategy_readiness().status,
        StrategyReadinessStatus::PreviewOnly
    );
}

#[test]
fn invalid_adx_values_need_attention() {
    let mut app = App::new(AppConfig::default());
    enable_tradovate_controls(&mut app);
    app.accounts = vec![account(1, "DEMO4769136")];
    select_ready_contract(&mut app);
    app.strategy.native_strategy = NativeStrategyKind::Adx;
    app.strategy.native_adx.adx_entry_threshold = f64::NAN;
    app.strategy.native_adx.slope_lookback = 0;

    let readiness = app.strategy_readiness();
    assert_eq!(readiness.status, StrategyReadinessStatus::NeedsAttention);
    assert!(
        readiness
            .blockers
            .iter()
            .any(|blocker| blocker.contains("Entry Threshold"))
    );
    assert!(
        readiness
            .blockers
            .iter()
            .any(|blocker| blocker.contains("Slope Lookback"))
    );
}

#[test]
fn strategy_type_hides_lua_and_machine_learning_options() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, _cmd_rx) = unbounded_channel();
    app.screen = Screen::Strategy;
    app.focus = Focus::StrategyKind;

    app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
    assert_eq!(app.strategy.kind, StrategyKind::Native);

    app.handle_strategy_key(key(KeyCode::Left), &cmd_tx);
    assert_eq!(app.strategy.kind, StrategyKind::Native);

    let notes = rendered_text(app.strategy_notes_lines());
    assert!(notes.iter().all(|line| !line.contains("Lua")));
    assert!(notes.iter().all(|line| !line.contains("Machine Learning")));
}

#[test]
fn monitor_only_strategy_setup_removes_arm_wording() {
    let app = App::new(AppConfig::default());

    let setup = strategy_setup_text(&app);
    let notes = rendered_text(app.strategy_notes_lines());
    let preview = rendered_text(app.strategy_preview_lines());

    assert!(
        setup
            .iter()
            .any(|line| line.contains("Continue / Monitor Only"))
    );
    assert!(setup.iter().all(|line| !line.contains("Arm Strategy")));
    assert!(
        notes
            .iter()
            .any(|line| line.contains("without applying or arming this draft"))
    );
    assert!(
        preview
            .iter()
            .any(|line| line.contains("selected for monitor-only observation"))
    );
    assert!(
        preview
            .iter()
            .all(|line| !line.contains("automated market orders"))
    );
}

#[test]
fn replay_strategy_setup_distinguishes_pending_draft_from_engine_strategy() {
    let mut app = App::new(AppConfig::default());
    enable_tradovate_controls(&mut app);
    app.session_kind = crate::broker::SessionKind::Replay;
    app.strategy.kind = StrategyKind::Native;
    app.strategy.native_strategy = NativeStrategyKind::EmaCross;
    app.accounts = vec![account(1, "Replay")];
    select_ready_contract(&mut app);

    let engine = running_engine(41, true);
    let key = engine_key(engine.id);
    let mut summary = crate::app::EngineSummary::from_running_engine(&engine);
    let mut engine_config = crate::strategy::ExecutionStrategyConfig::default();
    engine_config.kind = StrategyKind::Native;
    engine_config.native_strategy = NativeStrategyKind::HmaAngle;
    summary.apply_event(&ServiceEvent::ExecutionState(ExecutionStateSnapshot {
        config: engine_config,
        runtime: ExecutionRuntimeSnapshot::default(),
        ..ExecutionStateSnapshot::default()
    }));
    app.engine_summaries.push(summary);
    app.active_engine_key = Some(key);

    let preview = rendered_text(app.strategy_preview_lines());
    let notes = rendered_text(app.strategy_notes_lines());

    assert!(preview.iter().any(|line| {
        line.contains("Draft: Native Rust / EMA Crossover (pending until Continue)")
    }));
    assert!(
        preview
            .iter()
            .any(|line| line.contains("Engine: HMA Angle idle"))
    );
    assert!(
        notes.iter().any(|line| {
            line.contains("Continue applies this draft and arms it for local Replay")
        })
    );
}

#[test]
fn replay_strategy_detail_uses_runtime_neutral_status_label() {
    let mut app = App::new(AppConfig::default());
    enable_tradovate_controls(&mut app);
    app.session_kind = crate::broker::SessionKind::Replay;
    app.strategy.kind = StrategyKind::Native;

    let detail = rendered_text(app.strategy_detail_lines());

    assert!(detail.iter().any(|line| line == "Runtime status: Disarmed"));
    assert!(detail.iter().all(|line| !line.starts_with("Live status:")));
}

#[test]
fn strategy_readiness_reports_ready_to_arm_with_account_and_contract() {
    let mut app = App::new(AppConfig::default());
    enable_tradovate_controls(&mut app);
    app.accounts = vec![account(1, "DEMO4769136")];
    select_ready_contract(&mut app);

    let readiness = app.strategy_readiness();
    let setup = strategy_setup_text(&app);
    let preview = rendered_text(app.strategy_preview_lines());

    assert_eq!(readiness.status, StrategyReadinessStatus::ReadyToArm);
    assert!(
        setup
            .iter()
            .any(|line| line.contains("Continue / Arm Native Strategy"))
    );
    assert!(preview.iter().any(|line| line == "Readiness: Ready to arm"));
}

#[cfg(feature = "replay")]
#[test]
fn ninjatrader_strategy_setup_explains_pre_stream_readiness_and_returns_to_setup() {
    let mut app = App::new(AppConfig::default());
    app.screen = Screen::Strategy;
    app.session_kind = crate::broker::SessionKind::NinjaTraderReplay;

    let readiness = app.strategy_readiness();
    let preview = rendered_text(app.strategy_preview_lines());
    let notes = rendered_text(app.strategy_notes_lines());

    assert_eq!(
        readiness.status,
        StrategyReadinessStatus::AwaitingHostedReplay
    );
    assert!(readiness.blockers.iter().any(|line| {
        line.contains("Start a hosted Replay stream and load its account")
            && line.contains("readiness can be evaluated")
    }));
    assert!(
        preview
            .iter()
            .any(|line| { line.contains("waiting for hosted stream/account") })
    );
    assert!(
        preview
            .iter()
            .any(|line| { line.contains("selected for the upcoming hosted Replay stream") })
    );
    assert!(
        preview
            .iter()
            .any(|line| line == "Readiness: Waiting for hosted Replay")
    );
    assert!(
        notes
            .iter()
            .any(|line| { line.contains("Start the hosted Replay stream first") })
    );
    assert!(
        preview
            .iter()
            .all(|line| !line.contains("Tradovate automation is unavailable"))
    );
    assert!(preview.iter().all(|line| line != "Readiness: Monitor only"));

    let (cmd_tx, mut cmd_rx) = unbounded_channel();
    app.focus = Focus::StrategyContinue;
    app.handle_strategy_key(key(KeyCode::Enter), &cmd_tx);

    assert_eq!(app.screen, Screen::Replay);
    assert_eq!(app.replay_view, ReplayView::StreamSetup);
    assert_eq!(app.focus, Focus::ReplayDownloadStart);
    assert_eq!(
        app.replay_downloader.stream_stage,
        StreamReplayStage::Session
    );
    assert!(cmd_rx.try_recv().is_err(), "pre-stream setup must not arm");
}

#[cfg(feature = "replay")]
#[test]
fn ninjatrader_automation_still_requires_hydrated_replay_capability() {
    let mut app = App::new(AppConfig::default());
    app.session_kind = crate::broker::SessionKind::NinjaTraderReplay;
    app.accounts = vec![account(1, "NinjaTrader Replay")];
    select_ready_contract(&mut app);
    app.hosted_replay_clock = Some(chrono::DateTime::from_timestamp(1_800_000_000, 0).unwrap());
    app.capabilities.automated_orders = false;

    let readiness = app.strategy_readiness();

    assert_eq!(readiness.status, StrategyReadinessStatus::MonitorOnly);
    assert!(
        readiness
            .blockers
            .iter()
            .any(|line| line == "Tradovate automation is unavailable.")
    );
}

#[test]
fn strategy_continue_without_selected_contract_opens_monitor_only_without_arming() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, mut cmd_rx) = unbounded_channel();
    enable_tradovate_controls(&mut app);
    app.accounts = vec![account(1, "DEMO4769136")];
    app.focus = Focus::StrategyContinue;

    app.handle_strategy_key(key(KeyCode::Enter), &cmd_tx);

    assert_eq!(app.screen, Screen::Dashboard);
    expect_select_account(&mut cmd_rx, 1);
    assert!(cmd_rx.try_recv().is_err());
}

#[test]
fn strategy_readiness_previews_pre_arm_adjustments() {
    let mut app = App::new(AppConfig::default());
    enable_tradovate_controls(&mut app);
    app.accounts = vec![account(1, "DEMO4769136")];
    select_ready_contract(&mut app);
    app.strategy.native_strategy = NativeStrategyKind::EmaCross;
    app.strategy.native_execution_path = NativeExecutionPath::HmaDirect;
    app.strategy.native_reversal_mode = NativeReversalMode::Direct;
    app.strategy.native_ema.take_profit_ticks = 8.0;

    let preview = rendered_text(app.strategy_preview_lines());

    assert!(preview.iter().any(|line| line == "Readiness: Ready to arm"));
    assert!(preview.iter().any(|line| line.contains("CloseAll > Enter")));
    assert!(preview.iter().any(|line| line.contains("Guarded")));
}

#[test]
fn invalid_crossover_lengths_need_attention_and_do_not_arm() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, mut cmd_rx) = unbounded_channel();
    enable_tradovate_controls(&mut app);
    app.accounts = vec![account(1, "DEMO4769136")];
    select_ready_contract(&mut app);
    app.screen = Screen::Strategy;
    app.focus = Focus::StrategyContinue;
    app.strategy.native_strategy = NativeStrategyKind::EmaCross;
    app.strategy.native_ema.fast_length = 20;
    app.strategy.native_ema.slow_length = 20;

    let setup = strategy_setup_text(&app);
    let preview = rendered_text(app.strategy_preview_lines());

    assert!(
        setup
            .iter()
            .any(|line| line.contains("Review Strategy Setup"))
    );
    assert!(
        preview
            .iter()
            .any(|line| line == "Readiness: Needs attention")
    );
    assert!(preview.iter().any(|line| line.contains("Fast EMA Length")));

    app.handle_strategy_key(key(KeyCode::Enter), &cmd_tx);

    assert_eq!(app.screen, Screen::Strategy);
    assert!(cmd_rx.try_recv().is_err());
}

#[test]
fn strategy_continue_applies_draft_config_and_arms() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, mut cmd_rx) = unbounded_channel();
    enable_tradovate_controls(&mut app);
    app.accounts = vec![account(1, "DEMO4769136")];
    select_ready_contract(&mut app);
    app.screen = Screen::Strategy;
    app.focus = Focus::NativeReversalMode;

    app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);

    assert!(
        cmd_rx.try_recv().is_err(),
        "draft edit should not touch the service"
    );

    app.focus = Focus::StrategyContinue;
    app.handle_strategy_key(key(KeyCode::Enter), &cmd_tx);

    expect_select_account(&mut cmd_rx, 1);
    match cmd_rx.try_recv().expect("expected config sync command") {
        ServiceCommand::SetExecutionStrategyConfig(config) => {
            assert_eq!(
                config.native_reversal_mode,
                NativeReversalMode::FlattenConfirmEnter
            );
        }
        _ => panic!("expected execution-config command"),
    }
    match cmd_rx.try_recv().expect("expected arm command") {
        ServiceCommand::ArmExecutionStrategy => {}
        _ => panic!("expected arm-execution command"),
    }
}

#[test]
fn manual_disarm_hotkey_sends_explicit_disarm_command() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, mut cmd_rx) = unbounded_channel();
    enable_tradovate_controls(&mut app);
    app.screen = Screen::Dashboard;

    app.handle_key(key(KeyCode::Char('d')), &cmd_tx);

    match cmd_rx.try_recv().expect("expected disarm command") {
        ServiceCommand::DisarmExecutionStrategy { reason } => {
            assert_eq!(reason, "Manual strategy disarm requested.");
        }
        _ => panic!("expected disarm command"),
    }
}

#[test]
fn manual_disarm_hotkey_works_from_numeric_strategy_fields() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, mut cmd_rx) = unbounded_channel();
    enable_tradovate_controls(&mut app);
    app.screen = Screen::Strategy;
    app.focus = Focus::EmaFastLength;

    app.handle_key(key(KeyCode::Char('d')), &cmd_tx);

    match cmd_rx.try_recv().expect("expected disarm command") {
        ServiceCommand::DisarmExecutionStrategy { reason } => {
            assert_eq!(reason, "Manual strategy disarm requested.");
        }
        _ => panic!("expected disarm command"),
    }
}

#[test]
fn strategy_protection_controls_hide_for_direct_reversal() {
    let mut app = App::new(AppConfig::default());
    app.selected_broker = BrokerKind::Tradovate;
    app.strategy.kind = StrategyKind::Native;
    app.strategy.native_strategy = NativeStrategyKind::EmaCross;
    app.strategy.native_execution_path = NativeExecutionPath::Guarded;
    app.strategy.native_reversal_mode = NativeReversalMode::Direct;
    app.strategy.native_ema.take_profit_ticks = 8.0;
    app.strategy.native_ema.stop_loss_ticks = 6.0;
    app.strategy.native_ema.use_trailing_stop = true;
    app.strategy.native_ema.trail_trigger_ticks = 10.0;
    app.strategy.native_ema.trail_offset_ticks = 3.0;

    let focus_order = app.strategy_focus_order();
    assert!(!focus_order.contains(&Focus::EmaTakeProfitTicks));
    assert!(!focus_order.contains(&Focus::EmaStopLossTicks));
    assert!(!focus_order.contains(&Focus::EmaTrailingStop));
    assert!(!focus_order.contains(&Focus::EmaTrailTriggerTicks));
    assert!(!focus_order.contains(&Focus::EmaTrailOffsetTicks));

    let setup_text = strategy_setup_text(&app);
    for hidden_label in [
        "Take Profit Ticks",
        "Stop Loss Ticks",
        "Trailing Stop",
        "Trail Trigger Ticks",
        "Trail Offset Ticks",
        "Auto Trail Preview",
    ] {
        assert!(
            setup_text.iter().all(|line| !line.contains(hidden_label)),
            "{hidden_label} should be hidden for Direct reversal"
        );
    }

    let detail_text = rendered_text(app.strategy_detail_lines());
    let preview_text = rendered_text(app.strategy_preview_lines());
    for hidden_label in [
        "Risk: tp_ticks",
        "trail_trigger",
        "trail_offset",
        "TP/SL",
        "Trailing stop",
        "tp=",
        "sl=",
        "trail=",
    ] {
        assert!(
            detail_text.iter().all(|line| !line.contains(hidden_label)),
            "{hidden_label} should be hidden from detail for Direct reversal"
        );
        assert!(
            preview_text.iter().all(|line| !line.contains(hidden_label)),
            "{hidden_label} should be hidden from preview for Direct reversal"
        );
    }
}

#[test]
fn trailing_stop_tick_fields_show_only_when_trailing_stop_is_enabled() {
    let mut hma_app = App::new(AppConfig::default());
    enable_tradovate_controls(&mut hma_app);
    hma_app.strategy.kind = StrategyKind::Native;
    hma_app.strategy.native_strategy = NativeStrategyKind::HmaAngle;
    hma_app.strategy.native_execution_path = NativeExecutionPath::Guarded;
    hma_app.strategy.native_reversal_mode = NativeReversalMode::FlattenConfirmEnter;
    hma_app.strategy.native_hma.use_trailing_stop = false;

    let hma_focus_order = hma_app.strategy_focus_order();
    assert!(hma_focus_order.contains(&Focus::HmaTrailingStop));
    assert!(!hma_focus_order.contains(&Focus::HmaTrailTriggerTicks));
    assert!(!hma_focus_order.contains(&Focus::HmaTrailOffsetTicks));

    let hma_setup_text = strategy_setup_text(&hma_app);
    assert!(
        hma_setup_text
            .iter()
            .any(|line| line.contains("Trailing Stop"))
    );
    assert!(
        hma_setup_text
            .iter()
            .all(|line| !line.contains("Trail Trigger Ticks"))
    );
    assert!(
        hma_setup_text
            .iter()
            .all(|line| !line.contains("Trail Offset Ticks"))
    );

    let hma_detail_text = rendered_text(hma_app.strategy_detail_lines());
    assert!(
        hma_detail_text
            .iter()
            .all(|line| !line.contains("trail_trigger"))
    );
    assert!(
        hma_detail_text
            .iter()
            .all(|line| !line.contains("trail_offset"))
    );

    hma_app.strategy.native_hma.use_trailing_stop = true;
    let hma_focus_order = hma_app.strategy_focus_order();
    assert!(hma_focus_order.contains(&Focus::HmaTrailTriggerTicks));
    assert!(hma_focus_order.contains(&Focus::HmaTrailOffsetTicks));
    let hma_setup_text = strategy_setup_text(&hma_app);
    assert!(
        hma_setup_text
            .iter()
            .any(|line| line.contains("Trail Trigger Ticks"))
    );
    assert!(
        hma_setup_text
            .iter()
            .any(|line| line.contains("Trail Offset Ticks"))
    );

    let mut ema_app = App::new(AppConfig::default());
    enable_tradovate_controls(&mut ema_app);
    ema_app.strategy.kind = StrategyKind::Native;
    ema_app.strategy.native_strategy = NativeStrategyKind::EmaCross;
    ema_app.strategy.native_execution_path = NativeExecutionPath::Guarded;
    ema_app.strategy.native_reversal_mode = NativeReversalMode::FlattenConfirmEnter;
    ema_app.strategy.native_ema.use_trailing_stop = false;

    let ema_focus_order = ema_app.strategy_focus_order();
    assert!(ema_focus_order.contains(&Focus::EmaTrailingStop));
    assert!(!ema_focus_order.contains(&Focus::EmaTrailTriggerTicks));
    assert!(!ema_focus_order.contains(&Focus::EmaTrailOffsetTicks));

    let ema_setup_text = strategy_setup_text(&ema_app);
    assert!(
        ema_setup_text
            .iter()
            .any(|line| line.contains("Trailing Stop"))
    );
    assert!(
        ema_setup_text
            .iter()
            .all(|line| !line.contains("Trail Trigger Ticks"))
    );
    assert!(
        ema_setup_text
            .iter()
            .all(|line| !line.contains("Trail Offset Ticks"))
    );

    ema_app.strategy.native_ema.use_trailing_stop = true;
    let ema_focus_order = ema_app.strategy_focus_order();
    assert!(ema_focus_order.contains(&Focus::EmaTrailTriggerTicks));
    assert!(ema_focus_order.contains(&Focus::EmaTrailOffsetTicks));
    let ema_setup_text = strategy_setup_text(&ema_app);
    assert!(
        ema_setup_text
            .iter()
            .any(|line| line.contains("Trail Trigger Ticks"))
    );
    assert!(
        ema_setup_text
            .iter()
            .any(|line| line.contains("Trail Offset Ticks"))
    );

    let mut hma_cross_app = App::new(AppConfig::default());
    enable_tradovate_controls(&mut hma_cross_app);
    hma_cross_app.strategy.kind = StrategyKind::Native;
    hma_cross_app.strategy.native_strategy = NativeStrategyKind::HmaCross;
    hma_cross_app.strategy.native_execution_path = NativeExecutionPath::Guarded;
    hma_cross_app.strategy.native_reversal_mode = NativeReversalMode::FlattenConfirmEnter;
    hma_cross_app.strategy.native_hma_cross.use_trailing_stop = false;

    let hma_cross_focus_order = hma_cross_app.strategy_focus_order();
    assert!(hma_cross_focus_order.contains(&Focus::EmaTrailingStop));
    assert!(!hma_cross_focus_order.contains(&Focus::EmaTrailTriggerTicks));
    assert!(!hma_cross_focus_order.contains(&Focus::EmaTrailOffsetTicks));

    hma_cross_app.strategy.native_hma_cross.use_trailing_stop = true;
    let hma_cross_focus_order = hma_cross_app.strategy_focus_order();
    assert!(hma_cross_focus_order.contains(&Focus::EmaTrailTriggerTicks));
    assert!(hma_cross_focus_order.contains(&Focus::EmaTrailOffsetTicks));
}

#[test]
fn strategy_protection_controls_show_for_broker_owned_reversal_modes() {
    for reversal_mode in [
        NativeReversalMode::FlattenConfirmEnter,
        NativeReversalMode::FlattenEnter,
        NativeReversalMode::CloseAllEnter,
    ] {
        let mut app = App::new(AppConfig::default());
        enable_tradovate_controls(&mut app);
        app.strategy.kind = StrategyKind::Native;
        app.strategy.native_strategy = NativeStrategyKind::HmaAngle;
        app.strategy.native_execution_path = NativeExecutionPath::Guarded;
        app.strategy.native_reversal_mode = reversal_mode;
        app.strategy.native_hma.use_trailing_stop = true;

        let focus_order = app.strategy_focus_order();
        assert!(focus_order.contains(&Focus::HmaTakeProfitTicks));
        assert!(focus_order.contains(&Focus::HmaStopLossTicks));
        assert!(focus_order.contains(&Focus::HmaTrailingStop));
        assert!(focus_order.contains(&Focus::HmaTrailTriggerTicks));
        assert!(focus_order.contains(&Focus::HmaTrailOffsetTicks));

        let setup_text = strategy_setup_text(&app);
        for visible_label in [
            "Take Profit Ticks",
            "Stop Loss Ticks",
            "Trailing Stop",
            "Trail Trigger Ticks",
            "Trail Offset Ticks",
        ] {
            assert!(
                setup_text.iter().any(|line| line.contains(visible_label)),
                "{visible_label} should be visible for {}",
                reversal_mode.label()
            );
        }

        let detail_text = rendered_text(app.strategy_detail_lines());
        let preview_text = rendered_text(app.strategy_preview_lines());
        assert!(
            detail_text
                .iter()
                .any(|line| line.contains("Risk: tp_ticks"))
        );
        assert!(detail_text.iter().any(|line| line.contains("TP/SL")));
        assert!(preview_text.iter().any(|line| line.contains("tp=")));
        assert!(preview_text.iter().any(|line| line.contains("trail=")));
    }
}

#[test]
fn strategy_protection_controls_hide_for_non_guarded_paths() {
    for execution_path in [
        NativeExecutionPath::SimpleDiagnostic,
        NativeExecutionPath::HmaDirect,
    ] {
        let mut app = App::new(AppConfig::default());
        app.selected_broker = BrokerKind::Tradovate;
        app.strategy.kind = StrategyKind::Native;
        app.strategy.native_strategy = NativeStrategyKind::HmaCross;
        app.strategy.native_execution_path = execution_path;
        app.strategy.native_reversal_mode = NativeReversalMode::CloseAllEnter;
        app.strategy.native_hma_cross.take_profit_ticks = 8.0;
        app.strategy.native_hma_cross.stop_loss_ticks = 6.0;
        app.strategy.native_hma_cross.use_trailing_stop = true;
        app.strategy.native_hma_cross.trail_trigger_ticks = 10.0;
        app.strategy.native_hma_cross.trail_offset_ticks = 3.0;

        let focus_order = app.strategy_focus_order();
        assert!(!focus_order.contains(&Focus::EmaTakeProfitTicks));
        assert!(!focus_order.contains(&Focus::EmaStopLossTicks));
        assert!(!focus_order.contains(&Focus::EmaTrailingStop));
        assert!(!focus_order.contains(&Focus::EmaTrailTriggerTicks));
        assert!(!focus_order.contains(&Focus::EmaTrailOffsetTicks));

        let setup_text = strategy_setup_text(&app);
        for hidden_label in [
            "Take Profit Ticks",
            "Stop Loss Ticks",
            "Trailing Stop",
            "Trail Trigger Ticks",
            "Trail Offset Ticks",
            "Auto Trail Preview",
        ] {
            assert!(
                setup_text.iter().all(|line| !line.contains(hidden_label)),
                "{hidden_label} should be hidden for {}",
                execution_path.label()
            );
        }

        let detail_text = rendered_text(app.strategy_detail_lines());
        let preview_text = rendered_text(app.strategy_preview_lines());
        for hidden_label in [
            "Risk: tp_ticks",
            "trail_trigger",
            "trail_offset",
            "TP/SL",
            "Trailing stop",
            "tp=",
            "sl=",
            "trail=",
        ] {
            assert!(
                detail_text.iter().all(|line| !line.contains(hidden_label)),
                "{hidden_label} should be hidden from detail for {}",
                execution_path.label()
            );
            assert!(
                preview_text.iter().all(|line| !line.contains(hidden_label)),
                "{hidden_label} should be hidden from preview for {}",
                execution_path.label()
            );
        }
    }
}

#[test]
fn strategy_protection_controls_hide_when_capability_is_unavailable() {
    let mut app = App::new(AppConfig::default());
    app.selected_broker = BrokerKind::Tradovate;
    app.capabilities.native_protection = false;
    app.strategy.kind = StrategyKind::Native;
    app.strategy.native_strategy = NativeStrategyKind::EmaCross;
    app.strategy.native_execution_path = NativeExecutionPath::Guarded;
    app.strategy.native_reversal_mode = NativeReversalMode::FlattenConfirmEnter;
    app.strategy.native_ema.take_profit_ticks = 8.0;
    app.strategy.native_ema.stop_loss_ticks = 6.0;
    app.strategy.native_ema.use_trailing_stop = true;

    let focus_order = app.strategy_focus_order();
    assert!(!focus_order.contains(&Focus::EmaTakeProfitTicks));
    assert!(!focus_order.contains(&Focus::EmaStopLossTicks));
    assert!(!focus_order.contains(&Focus::EmaTrailingStop));

    let setup_text = strategy_setup_text(&app);
    assert!(
        setup_text
            .iter()
            .all(|line| !line.contains("Take Profit Ticks"))
    );
    assert!(
        setup_text
            .iter()
            .all(|line| !line.contains("Stop Loss Ticks"))
    );
}

#[test]
fn strategy_protection_controls_remain_visible_for_ironbeam_app_managed_protection() {
    let mut app = App::new(AppConfig::default());
    app.selected_broker = BrokerKind::Ironbeam;
    app.capabilities.native_protection = true;
    app.strategy.kind = StrategyKind::Native;
    app.strategy.native_strategy = NativeStrategyKind::EmaCross;
    app.strategy.native_execution_path = NativeExecutionPath::HmaDirect;
    app.strategy.native_reversal_mode = NativeReversalMode::Direct;
    app.strategy.native_ema.take_profit_ticks = 8.0;
    app.strategy.native_ema.stop_loss_ticks = 6.0;
    app.strategy.native_ema.use_trailing_stop = true;
    app.strategy.native_ema.trail_trigger_ticks = 10.0;
    app.strategy.native_ema.trail_offset_ticks = 3.0;

    let focus_order = app.strategy_focus_order();
    assert!(focus_order.contains(&Focus::EmaTakeProfitTicks));
    assert!(focus_order.contains(&Focus::EmaStopLossTicks));
    assert!(focus_order.contains(&Focus::EmaTrailingStop));
    assert!(focus_order.contains(&Focus::EmaTrailTriggerTicks));
    assert!(focus_order.contains(&Focus::EmaTrailOffsetTicks));

    let setup_text = strategy_setup_text(&app);
    for visible_label in [
        "Take Profit Ticks",
        "Stop Loss Ticks",
        "Trailing Stop",
        "Trail Trigger Ticks",
        "Trail Offset Ticks",
    ] {
        assert!(
            setup_text.iter().any(|line| line.contains(visible_label)),
            "{visible_label} should remain visible for Ironbeam app-managed protection"
        );
    }

    let detail_text = rendered_text(app.strategy_detail_lines());
    let preview_text = rendered_text(app.strategy_preview_lines());
    assert!(
        detail_text
            .iter()
            .any(|line| line.contains("Risk: tp_ticks"))
    );
    assert!(detail_text.iter().any(|line| line.contains("TP/SL")));
    assert!(preview_text.iter().any(|line| line.contains("tp=")));
    assert!(preview_text.iter().any(|line| line.contains("trail=")));
}

#[test]
fn native_trade_levels_project_tp_sl_until_broker_sync() {
    let mut app = App::new(AppConfig::default());
    app.accounts = vec![account(42, "SIM")];
    app.account_snapshots = vec![account_snapshot(42, Some(1.0), Some(100.0), None, None)];
    app.selected_account = 0;
    app.market.tick_size = Some(0.25);
    app.strategy.kind = StrategyKind::Native;
    app.strategy.native_strategy = NativeStrategyKind::EmaCross;
    app.strategy.native_ema.take_profit_ticks = 8.0;
    app.strategy.native_ema.stop_loss_ticks = 6.0;

    let levels = app.displayed_trade_levels();

    assert_eq!(levels.entry_price, Some(100.0));
    assert_eq!(levels.take_profit_price, Some(102.0));
    assert_eq!(levels.stop_price, Some(98.5));
    assert!(levels.take_profit_projected);
    assert!(levels.stop_price_projected);
}

#[test]
fn synced_native_trade_levels_override_projected_values() {
    let mut app = App::new(AppConfig::default());
    app.accounts = vec![account(42, "SIM")];
    app.account_snapshots = vec![account_snapshot(
        42,
        Some(-1.0),
        Some(100.0),
        Some(98.0),
        Some(101.5),
    )];
    app.selected_account = 0;
    app.market.tick_size = Some(0.25);
    app.strategy.kind = StrategyKind::Native;
    app.strategy.native_strategy = NativeStrategyKind::EmaCross;
    app.strategy.native_ema.take_profit_ticks = 12.0;
    app.strategy.native_ema.stop_loss_ticks = 10.0;

    let levels = app.displayed_trade_levels();

    assert_eq!(levels.entry_price, Some(100.0));
    assert_eq!(levels.take_profit_price, Some(98.0));
    assert_eq!(levels.stop_price, Some(101.5));
    assert!(!levels.take_profit_projected);
    assert!(!levels.stop_price_projected);
}

#[test]
fn execution_state_syncs_selected_account_index_from_engine() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, _cmd_rx) = unbounded_channel();
    app.handle_service_event(
        ServiceEvent::AccountsLoaded(vec![account(1, "DEMO4769136"), account(2, "CHMMMLE422")]),
        &cmd_tx,
    );

    let snapshot = ExecutionStateSnapshot {
        selected_account_id: Some(2),
        ..ExecutionStateSnapshot::default()
    };
    app.handle_service_event(ServiceEvent::ExecutionState(snapshot), &cmd_tx);

    assert_eq!(app.selected_account, 1);
}

#[test]
fn strategy_continue_syncs_selected_account_before_arming() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, mut cmd_rx) = unbounded_channel();
    enable_tradovate_controls(&mut app);
    app.accounts = vec![account(1, "DEMO4769136"), account(2, "CHMMMLE422")];
    app.selected_account = 1;
    select_ready_contract(&mut app);
    app.focus = Focus::StrategyContinue;

    app.handle_strategy_key(key(KeyCode::Enter), &cmd_tx);

    expect_select_account(&mut cmd_rx, 2);
    match cmd_rx.try_recv().expect("expected config command") {
        ServiceCommand::SetExecutionStrategyConfig(_) => {}
        _ => panic!("expected execution-config command"),
    }
    match cmd_rx.try_recv().expect("expected arm command") {
        ServiceCommand::ArmExecutionStrategy => {}
        _ => panic!("expected arm-execution command"),
    }
}

#[test]
fn strategy_continue_forces_guarded_when_settings_need_order_strategy_path() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, mut cmd_rx) = unbounded_channel();
    enable_tradovate_controls(&mut app);
    app.accounts = vec![account(1, "DEMO4769136")];
    select_ready_contract(&mut app);
    app.focus = Focus::StrategyContinue;
    app.strategy.kind = StrategyKind::Native;
    app.strategy.native_strategy = NativeStrategyKind::HmaCross;
    app.strategy.native_execution_path = NativeExecutionPath::HmaDirect;
    app.strategy.native_reversal_mode = NativeReversalMode::CloseAllEnter;
    app.strategy.native_hma_cross.use_trailing_stop = true;

    app.handle_strategy_key(key(KeyCode::Enter), &cmd_tx);

    expect_select_account(&mut cmd_rx, 1);
    match cmd_rx.try_recv().expect("expected config command") {
        ServiceCommand::SetExecutionStrategyConfig(config) => {
            assert_eq!(config.native_execution_path, NativeExecutionPath::Guarded);
            assert_eq!(
                config.native_reversal_mode,
                NativeReversalMode::CloseAllEnter
            );
            assert!(config.native_hma_cross.use_trailing_stop);
        }
        _ => panic!("expected execution-config command"),
    }
    match cmd_rx.try_recv().expect("expected arm command") {
        ServiceCommand::ArmExecutionStrategy => {}
        _ => panic!("expected arm-execution command"),
    }
}

#[test]
fn strategy_continue_forces_closeall_when_protection_needs_broker_owned_reversal() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, mut cmd_rx) = unbounded_channel();
    enable_tradovate_controls(&mut app);
    app.accounts = vec![account(1, "DEMO4769136")];
    select_ready_contract(&mut app);
    app.focus = Focus::StrategyContinue;
    app.strategy.kind = StrategyKind::Native;
    app.strategy.native_strategy = NativeStrategyKind::EmaCross;
    app.strategy.native_execution_path = NativeExecutionPath::Guarded;
    app.strategy.native_reversal_mode = NativeReversalMode::Direct;
    app.strategy.native_ema.take_profit_ticks = 8.0;

    app.handle_strategy_key(key(KeyCode::Enter), &cmd_tx);

    expect_select_account(&mut cmd_rx, 1);
    match cmd_rx.try_recv().expect("expected config command") {
        ServiceCommand::SetExecutionStrategyConfig(config) => {
            assert_eq!(config.native_execution_path, NativeExecutionPath::Guarded);
            assert_eq!(
                config.native_reversal_mode,
                NativeReversalMode::CloseAllEnter
            );
            assert_eq!(config.native_ema.take_profit_ticks, 8.0);
        }
        _ => panic!("expected execution-config command"),
    }
    match cmd_rx.try_recv().expect("expected arm command") {
        ServiceCommand::ArmExecutionStrategy => {}
        _ => panic!("expected arm-execution command"),
    }
}
