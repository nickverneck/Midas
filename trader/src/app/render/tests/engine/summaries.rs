use super::super::support::*;

#[test]
fn engine_summary_updates_from_replay_state_events() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, _cmd_rx) = unbounded_channel();
    let key = engine_key(10);
    app.set_running_engines(vec![running_engine(10, true)]);

    app.handle_engine_service_event(
        key.clone(),
        connected_event(BrokerKind::Tradovate),
        false,
        &cmd_tx,
    );
    app.handle_engine_service_event(
        key.clone(),
        ServiceEvent::AccountsLoaded(vec![account(7, "SIM")]),
        false,
        &cmd_tx,
    );
    app.handle_engine_service_event(
        key.clone(),
        ServiceEvent::MarketSnapshot(MarketSnapshot {
            contract_name: Some("ESZ6".to_string()),
            status: "streaming".to_string(),
            ..MarketSnapshot::default()
        }),
        false,
        &cmd_tx,
    );
    let execution = ExecutionStateSnapshot {
        runtime: ExecutionRuntimeSnapshot {
            armed: true,
            last_summary: "armed and tracking".to_string(),
            ..ExecutionRuntimeSnapshot::default()
        },
        selected_account_id: Some(7),
        selected_contract_name: Some("ESZ6".to_string()),
        market_position_qty: 3,
        ..ExecutionStateSnapshot::default()
    };
    app.handle_engine_service_event(
        key.clone(),
        ServiceEvent::ExecutionState(execution),
        false,
        &cmd_tx,
    );
    app.handle_engine_service_event(
        key.clone(),
        ServiceEvent::Latency(LatencySnapshot {
            rest_rtt_ms: Some(42),
            ..LatencySnapshot::default()
        }),
        false,
        &cmd_tx,
    );

    let summary = app
        .engine_summaries
        .iter()
        .find(|summary| summary.key == key)
        .expect("expected engine summary");
    assert_eq!(summary.connection_state, EngineConnectionState::Connected);
    assert!(summary.broker_mode_label().contains("Tradovate"));
    assert_eq!(summary.account_label(), "SIM");
    assert_eq!(summary.instrument_label(), "ESZ6");
    assert_eq!(summary.position_label(), "3");
    assert_eq!(summary.latency_label(), "42ms");
    assert!(summary.strategy_label().contains("HMA Angle armed"));
    assert_eq!(summary.status_label(), "armed and tracking");
}

#[test]
fn engine_summary_tracks_disconnect_and_error_events() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, _cmd_rx) = unbounded_channel();
    let key = engine_key(10);
    app.set_running_engines(vec![running_engine(10, true)]);

    app.handle_engine_service_event(key.clone(), ServiceEvent::Disconnected, false, &cmd_tx);

    let summary = app
        .engine_summaries
        .iter()
        .find(|summary| summary.key == key)
        .expect("expected engine summary");
    assert_eq!(
        summary.connection_state,
        EngineConnectionState::Disconnected
    );
    assert_eq!(summary.status_label(), "Disconnected");

    app.handle_engine_service_event(
        key.clone(),
        ServiceEvent::Error("ipc failed".to_string()),
        false,
        &cmd_tx,
    );
    let summary = app
        .engine_summaries
        .iter()
        .find(|summary| summary.key == key)
        .expect("expected engine summary");
    assert_eq!(summary.connection_state, EngineConnectionState::Error);
    assert_eq!(summary.status_label(), "ipc failed");
}

#[test]
fn broker_rejection_is_prominent_without_marking_engine_connection_failed() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, _cmd_rx) = unbounded_channel();
    let key = engine_key(10);
    app.set_running_engines(vec![running_engine(10, true)]);

    app.handle_engine_service_event(
        key.clone(),
        connected_event(BrokerKind::Tradovate),
        true,
        &cmd_tx,
    );
    app.handle_engine_service_event(
        key.clone(),
        ServiceEvent::BrokerRejection("GCQ6 liquidation only".to_string()),
        true,
        &cmd_tx,
    );

    let summary = app
        .engine_summaries
        .iter()
        .find(|summary| summary.key == key)
        .expect("expected engine summary");
    assert_eq!(summary.connection_state, EngineConnectionState::Connected);
    assert_eq!(summary.status_label(), "Rejected: GCQ6 liquidation only");
    assert_eq!(app.status, "Rejected: GCQ6 liquidation only");
    assert!(
        app.persisted_logs
            .iter()
            .any(|entry| entry.message == "REJECTED: GCQ6 liquidation only")
    );
}

#[test]
fn inactive_engine_events_do_not_mutate_detail_state() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, _cmd_rx) = unbounded_channel();
    let active_key = engine_key(10);
    let inactive_key = engine_key(11);
    app.set_running_engines(vec![running_engine(10, true), running_engine(11, true)]);
    app.enter_engine_session_for_key(active_key, PathBuf::from("/tmp/trader-engine-10.sock"));
    app.screen = Screen::Dashboard;
    app.status = "detail stable".to_string();

    app.handle_engine_service_event(
        inactive_key.clone(),
        connected_event(BrokerKind::Ironbeam),
        false,
        &cmd_tx,
    );

    assert_eq!(app.screen, Screen::Dashboard);
    assert_eq!(app.status, "detail stable");
    let inactive = app
        .engine_summaries
        .iter()
        .find(|summary| summary.key == inactive_key)
        .expect("expected inactive summary");
    assert_eq!(inactive.connection_state, EngineConnectionState::Connected);
    assert!(inactive.broker_mode_label().contains("Ironbeam"));
}

#[test]
fn active_engine_events_preserve_detail_behavior() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, _cmd_rx) = unbounded_channel();
    let key = engine_key(10);
    app.set_running_engines(vec![running_engine(10, true)]);
    app.enter_engine_session_for_key(key.clone(), PathBuf::from("/tmp/trader-engine-10.sock"));

    app.handle_engine_service_event(key, connected_event(BrokerKind::Tradovate), true, &cmd_tx);

    assert_eq!(app.screen, Screen::Selection);
    assert_eq!(app.focus, Focus::AccountList);
    assert!(app.status.contains("Connected to Tradovate"));
}
