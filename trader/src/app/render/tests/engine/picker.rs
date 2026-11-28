use super::super::support::*;

#[test]
fn engine_picker_navigation_wraps_through_create_option() {
    let mut app = App::new(AppConfig::default());
    app.set_running_engines(vec![running_engine(10, true), running_engine(11, true)]);

    assert_eq!(app.selected_engine, 0);

    app.handle_engine_select_key(key(KeyCode::Down));
    assert_eq!(app.selected_engine, 1);

    app.handle_engine_select_key(key(KeyCode::Down));
    assert_eq!(app.selected_engine, 2);

    app.handle_engine_select_key(key(KeyCode::Down));
    assert_eq!(app.selected_engine, 0);

    app.handle_engine_select_key(key(KeyCode::Up));
    assert_eq!(app.selected_engine, 2);
}

#[cfg(not(feature = "replay"))]
#[test]
fn engine_picker_enter_on_create_emits_broker_create_action_without_replay() {
    let mut app = App::new(AppConfig::default());
    app.set_running_engines(vec![running_engine(10, true)]);
    app.selected_engine = app.running_engines.len();

    app.handle_engine_select_key(key(KeyCode::Enter));

    assert_eq!(
        app.take_engine_selection_action(),
        Some(EngineSelectionAction::CreateNew {
            mode: EngineCreateMode::Broker,
        })
    );
}

#[cfg(feature = "replay")]
#[test]
fn engine_picker_create_opens_safe_mode_default_before_spawning() {
    let mut app = App::new(AppConfig::default());
    app.set_running_engines(vec![running_engine(10, true)]);
    app.selected_engine = app.running_engines.len();

    app.handle_engine_select_key(key(KeyCode::Enter));

    assert_eq!(
        app.pending_engine_create_mode,
        Some(EngineCreateMode::Replay)
    );
    assert!(app.take_engine_selection_action().is_none());

    app.handle_engine_select_key(key(KeyCode::Right));
    assert_eq!(
        app.pending_engine_create_mode,
        Some(EngineCreateMode::LiveReplay)
    );
    app.handle_engine_select_key(key(KeyCode::Enter));

    assert!(app.pending_engine_create_mode.is_none());
    assert_eq!(
        app.take_engine_selection_action(),
        Some(EngineSelectionAction::CreateNew {
            mode: EngineCreateMode::LiveReplay,
        })
    );
}

#[cfg(feature = "replay")]
#[test]
fn compact_create_mode_picker_covers_underlying_panel_and_fits_80_by_24() {
    let mut app = App::new(AppConfig::default());
    app.pending_engine_create_mode = Some(EngineCreateMode::Replay);
    let mut terminal = Terminal::new(TestBackend::new(80, 24)).expect("test terminal");

    terminal
        .draw(|frame| app.draw(frame))
        .expect("draw compact create mode picker");
    let rows = rendered_terminal_rows(&terminal, 80);
    let rendered = rows.join("\n");

    assert!(rendered.contains("Choose Engine Mode"), "{rendered}");
    assert!(rendered.contains("Broker Live"), "{rendered}");
    assert!(rendered.contains("Cached Replay"), "{rendered}");
    assert!(rendered.contains("Live Replay"), "{rendered}");
    assert!(rendered.contains("Selected: Cached Replay"), "{rendered}");
    assert!(!rendered.contains("Engine Controls"), "{rendered}");
    assert!(!rendered.contains("Active Engines"), "{rendered}");
}

#[cfg(feature = "replay")]
#[test]
fn engine_picker_mode_modal_escape_does_not_spawn() {
    let mut app = App::new(AppConfig::default());
    app.set_running_engines(vec![running_engine(10, true)]);
    app.selected_engine = app.running_engines.len();

    app.handle_engine_select_key(key(KeyCode::Enter));
    app.handle_engine_select_key(key(KeyCode::Esc));

    assert!(app.pending_engine_create_mode.is_none());
    assert!(app.take_engine_selection_action().is_none());
    assert!(app.status.contains("canceled"));
}

#[test]
fn engine_picker_create_disabled_by_no_spawn_removes_create_option() {
    let mut app = App::new(AppConfig::default());
    app.set_engine_creation_enabled(false);

    app.handle_engine_select_key(key(KeyCode::Enter));

    assert!(!app.engine_create_affordance_visible());
    assert_eq!(app.engine_select_item_count(), app.engine_summaries.len());
    assert!(app.take_engine_selection_action().is_none());
    assert!(app.status.contains("No live engines"));

    app.set_running_engines(vec![running_engine(10, true)]);
    app.handle_engine_select_key(key(KeyCode::Down));
    assert_eq!(app.selected_engine, 0);
}

#[test]
fn engine_picker_enter_on_live_engine_emits_attach_action() {
    let mut app = App::new(AppConfig::default());
    app.set_running_engines(vec![running_engine(10, true)]);

    app.handle_engine_select_key(key(KeyCode::Enter));

    assert_eq!(
        app.take_engine_selection_action(),
        Some(EngineSelectionAction::Attach {
            engine_key: EngineKey::from_socket_path(
                PathBuf::from("/tmp/trader-engine-10.sock").as_path()
            ),
            socket_path: PathBuf::from("/tmp/trader-engine-10.sock")
        })
    );
}

#[test]
fn engine_picker_enter_on_stale_engine_stays_on_picker() {
    let mut app = App::new(AppConfig::default());
    app.set_running_engines(vec![running_engine(10, false)]);

    app.handle_engine_select_key(key(KeyCode::Enter));

    assert_eq!(app.screen, Screen::EngineSelect);
    assert!(app.take_engine_selection_action().is_none());
    assert!(app.status.contains("stale"));
}

#[test]
fn engine_picker_ctrl_k_opens_kill_confirmation_without_action() {
    let mut app = App::new(AppConfig::default());
    app.set_running_engines(vec![running_engine(10, true)]);

    app.handle_engine_select_key(ctrl_key('k'));

    let confirmation = app
        .pending_engine_lifecycle_confirmation
        .as_ref()
        .expect("expected kill confirmation");
    assert_eq!(confirmation.action, EngineLifecycleAction::Kill);
    assert_eq!(confirmation.id, 10);
    assert_eq!(confirmation.state, EngineConnectionState::Observing);
    assert_eq!(
        confirmation.socket_path,
        PathBuf::from("/tmp/trader-engine-10.sock")
    );
    assert!(app.take_engine_selection_action().is_none());
}

#[test]
fn engine_picker_plain_k_and_x_do_not_start_destructive_actions() {
    let mut app = App::new(AppConfig::default());
    app.set_running_engines(vec![running_engine(10, true)]);

    app.handle_engine_select_key(key(KeyCode::Char('k')));
    assert!(app.pending_engine_lifecycle_confirmation.is_none());
    assert!(app.take_engine_selection_action().is_none());

    app.handle_engine_select_key(key(KeyCode::Char('x')));
    assert!(app.pending_engine_lifecycle_confirmation.is_none());
    assert!(app.take_engine_selection_action().is_none());
}

#[test]
fn engine_picker_kill_cancel_emits_no_action() {
    let mut app = App::new(AppConfig::default());
    app.set_running_engines(vec![running_engine(10, true)]);

    app.handle_engine_select_key(ctrl_key('k'));
    app.handle_engine_select_key(key(KeyCode::Esc));

    assert!(app.pending_engine_lifecycle_confirmation.is_none());
    assert!(app.take_engine_selection_action().is_none());
    assert!(app.status.contains("Canceled kill"));
}

#[test]
fn engine_picker_kill_confirm_emits_kill_action() {
    let mut app = App::new(AppConfig::default());
    app.set_running_engines(vec![running_engine(10, true)]);

    app.handle_engine_select_key(ctrl_key('k'));
    app.handle_engine_select_key(key(KeyCode::Enter));

    assert!(app.pending_engine_lifecycle_confirmation.is_none());
    assert_eq!(
        app.take_engine_selection_action(),
        Some(EngineSelectionAction::Kill { id: 10 })
    );
}

#[test]
#[cfg(feature = "manual-orders")]
fn engine_picker_ctrl_x_opens_close_and_kill_confirmation_for_live_engine() {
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
        key,
        ServiceEvent::ExecutionState(ExecutionStateSnapshot {
            runtime: ExecutionRuntimeSnapshot {
                armed: true,
                last_summary: "armed and tracking".to_string(),
                ..ExecutionRuntimeSnapshot::default()
            },
            selected_account_id: Some(7),
            selected_contract_name: Some("ESZ6".to_string()),
            market_position_qty: 3,
            ..ExecutionStateSnapshot::default()
        }),
        false,
        &cmd_tx,
    );

    app.handle_engine_select_key(ctrl_key('x'));

    let confirmation = app
        .pending_engine_lifecycle_confirmation
        .as_ref()
        .expect("expected close-and-kill confirmation");
    assert_eq!(confirmation.action, EngineLifecycleAction::CloseAndKill);
    assert_eq!(confirmation.id, 10);
    assert!(confirmation.broker_mode.contains("Tradovate"));
    assert_eq!(confirmation.instrument, "ESZ6");
    assert_eq!(confirmation.position, "3");
    assert_eq!(confirmation.latest_status, "armed and tracking");
    assert!(app.take_engine_selection_action().is_none());
}

#[test]
#[cfg(not(feature = "manual-orders"))]
fn engine_picker_ctrl_x_disabled_without_manual_orders() {
    let mut app = App::new(AppConfig::default());
    app.set_running_engines(vec![running_engine(10, true)]);

    app.handle_engine_select_key(ctrl_key('x'));

    assert!(app.pending_engine_lifecycle_confirmation.is_none());
    assert!(app.take_engine_selection_action().is_none());
    assert!(app.status.contains("Close-and-kill is disabled"));
}

#[test]
#[cfg(feature = "manual-orders")]
fn engine_picker_close_and_kill_cancel_emits_no_action() {
    let mut app = App::new(AppConfig::default());
    app.set_running_engines(vec![running_engine(10, true)]);

    app.handle_engine_select_key(ctrl_key('x'));
    app.handle_engine_select_key(key(KeyCode::Char('n')));

    assert!(app.pending_engine_lifecycle_confirmation.is_none());
    assert!(app.take_engine_selection_action().is_none());
    assert!(app.status.contains("Canceled close and kill"));
}

#[test]
#[cfg(feature = "manual-orders")]
fn engine_picker_close_and_kill_confirm_emits_action() {
    let mut app = App::new(AppConfig::default());
    app.set_running_engines(vec![running_engine(10, true)]);

    app.handle_engine_select_key(ctrl_key('x'));
    app.handle_engine_select_key(key(KeyCode::Char('y')));

    assert!(app.pending_engine_lifecycle_confirmation.is_none());
    assert_eq!(
        app.take_engine_selection_action(),
        Some(EngineSelectionAction::CloseAndKill { id: 10 })
    );
}

#[test]
#[cfg(feature = "manual-orders")]
fn engine_picker_close_and_kill_refuses_stale_engine() {
    let mut app = App::new(AppConfig::default());
    app.set_running_engines(vec![running_engine(10, false)]);

    app.handle_engine_select_key(ctrl_key('x'));

    assert!(app.pending_engine_lifecycle_confirmation.is_none());
    assert!(app.take_engine_selection_action().is_none());
    assert!(app.status.contains("Cannot close and kill engine 10"));
    assert!(app.status.contains("stale"));
}
