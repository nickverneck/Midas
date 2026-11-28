use super::super::support::*;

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
