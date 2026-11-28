use super::super::support::*;

#[test]
fn app_starts_on_engine_select() {
    let mut app = App::new(AppConfig::default());

    assert_eq!(app.screen, Screen::EngineSelect);
    assert_eq!(app.focus, Focus::EngineList);
    assert_eq!(app.selected_engine, 0);
    assert!(!app.awaiting_broker_selection());
    assert!(app.take_engine_selection_action().is_none());
}

#[test]
fn entering_engine_session_uses_old_broker_start_flow() {
    let mut app = App::new(AppConfig::default());

    app.enter_engine_session(PathBuf::from("/tmp/trader-engine.sock"));

    if compiled_brokers().len() > 1 {
        assert_eq!(app.screen, Screen::BrokerSelect);
        assert_eq!(app.focus, Focus::BrokerList);
        assert!(app.awaiting_broker_selection());
    } else {
        assert_eq!(app.screen, Screen::Login);
        assert_eq!(app.focus, Focus::Env);
        assert!(!app.awaiting_broker_selection());
    }
}

#[test]
fn startup_disconnected_event_keeps_broker_picker_visible() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, _cmd_rx) = unbounded_channel();

    app.enter_engine_session(PathBuf::from("/tmp/trader-engine.sock"));

    app.handle_service_event(ServiceEvent::Disconnected, &cmd_tx);

    if compiled_brokers().len() > 1 {
        assert_eq!(app.screen, Screen::BrokerSelect);
        assert_eq!(app.focus, Focus::BrokerList);
        assert!(app.awaiting_broker_selection());
    } else {
        assert_eq!(app.screen, Screen::Login);
        assert_eq!(app.focus, Focus::Env);
        assert!(!app.awaiting_broker_selection());
    }
}
