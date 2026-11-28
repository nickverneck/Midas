use super::super::support::*;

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
    assert_eq!(app.focus, Focus::ReplayDownloadInstrument);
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
    app.strategy.native_reversal_mode = NativeReversalMode::Direct;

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
