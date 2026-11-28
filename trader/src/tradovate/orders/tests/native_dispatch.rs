use super::*;

fn parsed_strategy_params(strategy: &PendingOrderStrategyTransition) -> Value {
    serde_json::from_str(
        strategy
            .payload
            .get("params")
            .and_then(Value::as_str)
            .expect("strategy params should be serialized JSON"),
    )
    .expect("strategy params should parse")
}

#[test]
fn native_strategy_entry_from_flat_ignores_stale_active_order_strategy() {
    let mut session = test_session();
    session.execution_config.kind = StrategyKind::Native;
    session.execution_config.native_strategy = NativeStrategyKind::EmaCross;
    session.execution_config.native_ema.take_profit_ticks = 8.0;
    session.market.tick_size = Some(0.25);
    session.active_order_strategy = Some(TrackedOrderStrategy {
        key: StrategyProtectionKey {
            account_id: 42,
            contract_id: 3570918,
        },
        order_strategy_id: 429017060108,
        target_qty: -1,
    });
    let (broker_tx, mut broker_rx) = unbounded_channel();

    let outcome =
        dispatch_native_order_strategy_target(&mut session, &broker_tx, 1, "ema_cross signal")
            .expect("flat-to-long entry should queue order strategy");

    assert!(matches!(
        outcome,
        MarketOrderDispatchOutcome::Queued {
            target_qty: Some(1)
        }
    ));

    match broker_rx.try_recv().expect("broker command queued") {
        BrokerCommand::OrderStrategy { strategy, .. } => {
            assert_eq!(strategy.interrupt_order_strategy_id, None);
            assert_eq!(strategy.target_qty, 1);
            assert_eq!(strategy.entry_order_qty, 1);
            assert_eq!(
                strategy.payload.get("accountId").and_then(Value::as_i64),
                Some(42)
            );
        }
        _ => panic!("expected order strategy command"),
    }
}

#[test]
fn native_strategy_auto_trail_payload_uses_startorderstrategy_envelope() {
    let mut session = test_session();
    session.cfg.custom_tag50 = "MIDAS".to_string();
    session.execution_config.kind = StrategyKind::Native;
    session.execution_config.native_strategy = NativeStrategyKind::EmaCross;
    session.execution_config.native_ema.take_profit_ticks = 8.0;
    session.execution_config.native_ema.stop_loss_ticks = 8.0;
    session.execution_config.native_ema.use_trailing_stop = true;
    session.execution_config.native_ema.trail_trigger_ticks = 4.0;
    session.execution_config.native_ema.trail_offset_ticks = 2.0;
    session.market.tick_size = Some(0.25);
    let (broker_tx, mut broker_rx) = unbounded_channel();

    dispatch_target_position_order(&mut session, &broker_tx, -1, true, "ema_cross signal")
        .expect("auto-trail config should queue a startorderstrategy request");

    match broker_rx.try_recv().expect("broker command queued") {
        BrokerCommand::OrderStrategy { strategy, .. } => {
            let mut keys = strategy
                .payload
                .as_object()
                .expect("payload should be an object")
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>();
            keys.sort_unstable();
            assert_eq!(
                keys,
                vec![
                    "accountId",
                    "accountSpec",
                    "action",
                    "customTag50",
                    "orderStrategyTypeId",
                    "params",
                    "symbol",
                    "uuid",
                ]
            );
            assert_eq!(
                strategy.payload.get("accountSpec").and_then(Value::as_str),
                Some("SIM")
            );
            assert_eq!(
                strategy.payload.get("accountId").and_then(Value::as_i64),
                Some(42)
            );
            assert_eq!(
                strategy.payload.get("symbol").and_then(Value::as_str),
                Some("ESM6")
            );
            assert_eq!(
                strategy.payload.get("action").and_then(Value::as_str),
                Some("Sell")
            );
            assert_eq!(
                strategy
                    .payload
                    .get("orderStrategyTypeId")
                    .and_then(Value::as_i64),
                Some(2)
            );
            assert!(
                strategy
                    .payload
                    .get("params")
                    .and_then(Value::as_str)
                    .is_some(),
                "StartOrderStrategy params field is serialized JSON"
            );
            assert_eq!(
                strategy.payload.get("customTag50").and_then(Value::as_str),
                Some("MIDAS")
            );
            assert!(
                strategy
                    .payload
                    .get("uuid")
                    .and_then(Value::as_str)
                    .is_some()
            );

            let params = parsed_strategy_params(&strategy);
            assert_eq!(
                params
                    .get("entryVersion")
                    .and_then(|entry| entry.get("orderQty"))
                    .and_then(Value::as_i64),
                Some(1)
            );
            assert_eq!(
                params
                    .get("entryVersion")
                    .and_then(|entry| entry.get("orderType"))
                    .and_then(Value::as_str),
                Some("Market")
            );
            assert_eq!(
                params
                    .get("entryVersion")
                    .and_then(|entry| entry.get("timeInForce"))
                    .and_then(Value::as_str),
                Some("Day")
            );
            let bracket = params
                .get("brackets")
                .and_then(Value::as_array)
                .and_then(|brackets| brackets.first())
                .expect("strategy should include a bracket");
            assert_eq!(bracket.get("qty").and_then(Value::as_i64), Some(1));
            assert_eq!(
                bracket.get("trailingStop").and_then(Value::as_bool),
                Some(false)
            );
            assert_eq!(
                bracket.get("profitTarget").and_then(Value::as_f64),
                Some(-2.0)
            );
            assert_eq!(bracket.get("stopLoss").and_then(Value::as_f64), Some(2.0));
            assert_eq!(
                bracket.get("autoTrail"),
                Some(&json!({
                    "stopLoss": 0.5,
                    "trigger": 1.0,
                    "freq": 0.25,
                }))
            );
        }
        _ => panic!("expected order strategy command"),
    }
}

#[test]
fn native_strategy_entry_with_trailing_stop_uses_broker_auto_trail_strategy() {
    let mut session = test_session();
    session.execution_config.kind = StrategyKind::Native;
    session.execution_config.native_strategy = NativeStrategyKind::EmaCross;
    session.execution_config.native_ema.take_profit_ticks = 8.0;
    session.execution_config.native_ema.stop_loss_ticks = 8.0;
    session.execution_config.native_ema.use_trailing_stop = true;
    session.execution_config.native_ema.trail_trigger_ticks = 4.0;
    session.execution_config.native_ema.trail_offset_ticks = 2.0;
    session.market.tick_size = Some(0.25);
    let (broker_tx, mut broker_rx) = unbounded_channel();

    let outcome =
        dispatch_target_position_order(&mut session, &broker_tx, 1, true, "ema_cross signal")
            .expect("trailing configs should use broker-native auto-trail brackets");

    assert!(matches!(
        outcome,
        MarketOrderDispatchOutcome::Queued {
            target_qty: Some(1)
        }
    ));

    match broker_rx.try_recv().expect("broker command queued") {
        BrokerCommand::OrderStrategy { strategy, .. } => {
            assert_eq!(strategy.target_qty, 1);
            assert_eq!(strategy.entry_order_qty, 1);
            assert_eq!(
                strategy.payload.get("action").and_then(Value::as_str),
                Some("Buy")
            );
            let params = parsed_strategy_params(&strategy);
            assert_eq!(
                params
                    .get("entryVersion")
                    .and_then(|entry| entry.get("orderType"))
                    .and_then(Value::as_str),
                Some("Market")
            );
            let bracket = params
                .get("brackets")
                .and_then(Value::as_array)
                .and_then(|brackets| brackets.first())
                .expect("strategy should include a bracket");
            assert_eq!(
                bracket.get("profitTarget").and_then(Value::as_f64),
                Some(2.0)
            );
            assert_eq!(bracket.get("stopLoss").and_then(Value::as_f64), Some(-2.0));
            assert_eq!(
                bracket
                    .get("autoTrail")
                    .and_then(|auto_trail| auto_trail.get("trigger"))
                    .and_then(Value::as_f64),
                Some(1.0)
            );
            assert_eq!(
                bracket
                    .get("autoTrail")
                    .and_then(|auto_trail| auto_trail.get("stopLoss"))
                    .and_then(Value::as_f64),
                Some(0.5)
            );
            assert_eq!(
                bracket
                    .get("autoTrail")
                    .and_then(|auto_trail| auto_trail.get("freq"))
                    .and_then(Value::as_f64),
                Some(0.25)
            );
        }
        _ => panic!("expected order strategy command"),
    }
}

#[test]
fn native_strategy_auto_trail_without_fixed_stop_sends_required_initial_stop_leg() {
    let mut session = test_session();
    session.execution_config.kind = StrategyKind::Native;
    session.execution_config.native_strategy = NativeStrategyKind::EmaCross;
    session.execution_config.native_ema.use_trailing_stop = true;
    session.execution_config.native_ema.trail_trigger_ticks = 4.0;
    session.execution_config.native_ema.trail_offset_ticks = 2.0;
    session.market.tick_size = Some(0.25);
    let (broker_tx, mut broker_rx) = unbounded_channel();

    dispatch_target_position_order(&mut session, &broker_tx, 1, true, "ema_cross signal")
        .expect("auto-trail-only configs should still use an order strategy");

    match broker_rx.try_recv().expect("broker command queued") {
        BrokerCommand::OrderStrategy { strategy, .. } => {
            let params = parsed_strategy_params(&strategy);
            let bracket = params
                .get("brackets")
                .and_then(Value::as_array)
                .and_then(|brackets| brackets.first())
                .expect("strategy should include a bracket");
            assert_eq!(bracket.get("stopLoss").and_then(Value::as_f64), Some(-1.5));
            assert_eq!(
                bracket
                    .get("autoTrail")
                    .and_then(|auto_trail| auto_trail.get("trigger"))
                    .and_then(Value::as_f64),
                Some(1.0)
            );
            assert_eq!(
                bracket
                    .get("autoTrail")
                    .and_then(|auto_trail| auto_trail.get("stopLoss"))
                    .and_then(Value::as_f64),
                Some(0.5)
            );
            assert!(bracket.get("autoTrail").is_some());
        }
        _ => panic!("expected order strategy command"),
    }
}

#[test]
fn protected_direct_reversal_uses_closeall_then_broker_strategy() {
    let mut session = test_session();
    session.execution_config.kind = StrategyKind::Native;
    session.execution_config.native_strategy = NativeStrategyKind::EmaCross;
    session.execution_config.native_reversal_mode = NativeReversalMode::Direct;
    session.execution_config.native_ema.take_profit_ticks = 8.0;
    session.market.tick_size = Some(0.25);
    session.user_store.positions.insert(
        42,
        BTreeMap::from([(
            1,
            json!({
                "id": 1,
                "accountId": 42,
                "contractId": 3570918,
                "netPos": 1
            }),
        )]),
    );
    let (broker_tx, mut broker_rx) = unbounded_channel();

    let outcome =
        dispatch_native_order_strategy_target(&mut session, &broker_tx, -1, "ema_cross signal")
            .expect("protected direct reversal should queue close-all then order strategy");

    match outcome {
        MarketOrderDispatchOutcome::Queued {
            target_qty: Some(-1),
        } => {
            assert!(session.execution_runtime.pending_reversal_entry.is_none());
            match broker_rx.try_recv().expect("broker command queued") {
                BrokerCommand::LiquidateThenOrderStrategy {
                    liquidation,
                    strategy,
                    ..
                } => {
                    assert_eq!(liquidation.target_qty, Some(-1));
                    assert!(liquidation.cancel_order_ids.is_empty());
                    assert_eq!(strategy.target_qty, -1);
                    assert_eq!(strategy.entry_order_qty, 1);
                    assert_eq!(
                        strategy.payload.get("action").and_then(Value::as_str),
                        Some("Sell")
                    );
                }
                _ => panic!("expected close-all plus order strategy command"),
            }
        }
        _ => panic!("expected queued direct reversal"),
    }
}

#[test]
fn protected_reversal_clears_live_strategy_orders_before_broker_strategy_entry() {
    let mut session = test_session();
    session.execution_config.kind = StrategyKind::Native;
    session.execution_config.native_strategy = NativeStrategyKind::EmaCross;
    session.execution_config.native_reversal_mode = NativeReversalMode::Direct;
    session.execution_config.native_ema.take_profit_ticks = 8.0;
    session.market.tick_size = Some(0.25);
    session.user_store.positions.insert(
        42,
        BTreeMap::from([(
            1,
            json!({
                "id": 1,
                "accountId": 42,
                "contractId": 3570918,
                "netPos": 1
            }),
        )]),
    );
    session.active_order_strategy = Some(TrackedOrderStrategy {
        key: StrategyProtectionKey {
            account_id: 42,
            contract_id: 3570918,
        },
        order_strategy_id: 77,
        target_qty: 1,
    });
    session.user_store.orders.insert(
        42,
        BTreeMap::from([(
            1001,
            json!({
                "id": 1001,
                "accountId": 42,
                "contractId": 3570918,
                "ordStatus": "Working"
            }),
        )]),
    );
    session.user_store.order_strategy_links.insert(
        1,
        json!({
            "id": 1,
            "orderStrategyId": 77,
            "orderId": 1001
        }),
    );
    let (broker_tx, mut broker_rx) = unbounded_channel();

    let outcome =
        dispatch_native_order_strategy_target(&mut session, &broker_tx, -1, "ema_cross signal")
            .expect("live reversal should clear old orders before broker strategy entry");

    assert!(matches!(
        outcome,
        MarketOrderDispatchOutcome::Queued {
            target_qty: Some(-1)
        }
    ));
    assert!(session.execution_runtime.pending_reversal_entry.is_none());

    match broker_rx.try_recv().expect("broker command queued") {
        BrokerCommand::LiquidateThenOrderStrategy {
            liquidation,
            strategy,
            ..
        } => {
            assert_eq!(liquidation.interrupt_order_strategy_id, None);
            assert!(liquidation.cancel_order_ids.is_empty());
            assert_eq!(liquidation.target_qty, Some(-1));
            assert_eq!(strategy.target_qty, -1);
            assert_eq!(strategy.entry_order_qty, 1);
        }
        _ => panic!("expected close-all plus order strategy command"),
    }
}

#[test]
fn protected_reversal_cancels_orphan_app_protection_before_broker_strategy_entry() {
    let mut session = test_session();
    session.execution_config.kind = StrategyKind::Native;
    session.execution_config.native_strategy = NativeStrategyKind::EmaCross;
    session.execution_config.native_reversal_mode = NativeReversalMode::Direct;
    session.execution_config.native_ema.take_profit_ticks = 8.0;
    session.market.tick_size = Some(0.25);
    session.user_store.positions.insert(
        42,
        BTreeMap::from([(
            1,
            json!({
                "id": 1,
                "accountId": 42,
                "contractId": 3570918,
                "netPos": 1
            }),
        )]),
    );
    session.user_store.orders.insert(
        42,
        BTreeMap::from([
            (
                1001,
                json!({
                    "id": 1001,
                    "accountId": 42,
                    "contractId": 3570918,
                    "ordStatus": "Working",
                    "clOrdId": "midas-orphan-tp"
                }),
            ),
            (
                2001,
                json!({
                    "id": 2001,
                    "accountId": 42,
                    "contractId": 3570918,
                    "ordStatus": "Working"
                }),
            ),
        ]),
    );
    session.active_order_strategy = Some(TrackedOrderStrategy {
        key: StrategyProtectionKey {
            account_id: 42,
            contract_id: 3570918,
        },
        order_strategy_id: 77,
        target_qty: 1,
    });
    session.user_store.order_strategy_links.insert(
        1,
        json!({
            "id": 1,
            "orderStrategyId": 77,
            "orderId": 2001
        }),
    );
    let (broker_tx, mut broker_rx) = unbounded_channel();

    let outcome =
        dispatch_native_order_strategy_target(&mut session, &broker_tx, -1, "ema_cross signal")
            .expect("reversal should clear orphan protection before starting a new strategy");

    assert!(matches!(
        outcome,
        MarketOrderDispatchOutcome::Queued {
            target_qty: Some(-1)
        }
    ));

    match broker_rx.try_recv().expect("broker command queued") {
        BrokerCommand::LiquidateThenOrderStrategy {
            liquidation,
            strategy,
            ..
        } => {
            assert_eq!(liquidation.interrupt_order_strategy_id, None);
            assert_eq!(liquidation.cancel_order_ids, vec![1001]);
            assert_eq!(liquidation.target_qty, Some(-1));
            assert_eq!(strategy.target_qty, -1);
            assert_eq!(strategy.entry_order_qty, 1);
        }
        _ => panic!("expected close-all plus order strategy command"),
    }
}

#[test]
fn automated_reversal_flatten_mode_queues_flatten_before_entry() {
    let mut session = test_session();
    session.execution_config.kind = StrategyKind::Native;
    session.execution_config.native_strategy = NativeStrategyKind::EmaCross;
    session.execution_config.native_reversal_mode = NativeReversalMode::FlattenConfirmEnter;
    session.execution_config.native_ema.take_profit_ticks = 8.0;
    session.market.tick_size = Some(0.25);
    session.user_store.positions.insert(
        42,
        BTreeMap::from([(
            1,
            json!({
                "id": 1,
                "accountId": 42,
                "contractId": 3570918,
                "netPos": 1
            }),
        )]),
    );
    let key = StrategyProtectionKey {
        account_id: 42,
        contract_id: 3570918,
    };
    session.active_order_strategy = Some(TrackedOrderStrategy {
        key,
        order_strategy_id: 77,
        target_qty: 1,
    });
    session.user_store.orders.insert(
        42,
        BTreeMap::from([(
            1001,
            json!({
                "id": 1001,
                "accountId": 42,
                "contractId": 3570918,
                "ordStatus": "Working"
            }),
        )]),
    );
    session.user_store.order_strategy_links.insert(
        1,
        json!({
            "id": 1,
            "orderStrategyId": 77,
            "orderId": 1001
        }),
    );
    let (broker_tx, mut broker_rx) = unbounded_channel();

    let outcome =
        dispatch_native_order_strategy_target(&mut session, &broker_tx, -1, "ema_cross signal")
            .expect("staged reversal should queue a flatten first");

    assert!(matches!(
        outcome,
        MarketOrderDispatchOutcome::Queued {
            target_qty: Some(0)
        }
    ));
    assert_eq!(
        session
            .execution_runtime
            .pending_reversal_entry
            .as_ref()
            .map(|entry| entry.target_qty),
        Some(-1)
    );

    match broker_rx.try_recv().expect("broker command queued") {
        BrokerCommand::MarketOrder { order, .. } => {
            assert_eq!(order.interrupt_order_strategy_id, Some(77));
            assert!(order.cancel_order_ids.is_empty());
            assert_eq!(order.target_qty, Some(0));
            assert_eq!(order.order_qty, 1);
            assert_eq!(order.order_action, "Sell");
        }
        _ => panic!("expected staged flatten market order"),
    }
}

#[test]
fn automated_reversal_closeall_mode_queues_liquidation_then_entry_strategy() {
    let mut session = test_session();
    session.execution_config.kind = StrategyKind::Native;
    session.execution_config.native_strategy = NativeStrategyKind::EmaCross;
    session.execution_config.native_reversal_mode = NativeReversalMode::CloseAllEnter;
    session.execution_config.native_ema.take_profit_ticks = 8.0;
    session.market.tick_size = Some(0.25);
    session.user_store.positions.insert(
        42,
        BTreeMap::from([(
            1,
            json!({
                "id": 1,
                "accountId": 42,
                "contractId": 3570918,
                "netPos": 1
            }),
        )]),
    );
    let key = StrategyProtectionKey {
        account_id: 42,
        contract_id: 3570918,
    };
    session.active_order_strategy = Some(TrackedOrderStrategy {
        key,
        order_strategy_id: 77,
        target_qty: 1,
    });
    session.user_store.orders.insert(
        42,
        BTreeMap::from([(
            1001,
            json!({
                "id": 1001,
                "accountId": 42,
                "contractId": 3570918,
                "ordStatus": "Working"
            }),
        )]),
    );
    session.user_store.order_strategy_links.insert(
        1,
        json!({
            "id": 1,
            "orderStrategyId": 77,
            "orderId": 1001
        }),
    );
    let (broker_tx, mut broker_rx) = unbounded_channel();

    let outcome =
        dispatch_native_order_strategy_target(&mut session, &broker_tx, -1, "ema_cross signal")
            .expect("immediate close-all reversal should queue both submits");

    assert!(matches!(
        outcome,
        MarketOrderDispatchOutcome::Queued {
            target_qty: Some(-1)
        }
    ));
    assert!(session.execution_runtime.pending_reversal_entry.is_none());
    assert!(session.order_latency_tracker.is_some());

    match broker_rx.try_recv().expect("broker command queued") {
        BrokerCommand::LiquidateThenOrderStrategy {
            liquidation,
            strategy,
            ..
        } => {
            assert_eq!(liquidation.target_qty, Some(-1));
            assert_eq!(liquidation.interrupt_order_strategy_id, None);
            assert!(liquidation.cancel_order_ids.is_empty());
            assert_eq!(
                liquidation
                    .payload
                    .get("contractId")
                    .and_then(Value::as_i64),
                Some(3570918)
            );
            assert_eq!(strategy.interrupt_order_strategy_id, None);
            assert!(strategy.cancel_order_ids.is_empty());
            assert_eq!(strategy.target_qty, -1);
            assert_eq!(strategy.entry_order_qty, 1);
            assert_eq!(
                strategy.payload.get("action").and_then(Value::as_str),
                Some("Sell")
            );
        }
        _ => panic!("expected close-all plus order strategy command"),
    }
}

#[test]
fn automated_no_confirm_reversal_queues_market_flatten_then_broker_entry() {
    let mut session = test_session();
    session.execution_config.kind = StrategyKind::Native;
    session.execution_config.native_strategy = NativeStrategyKind::EmaCross;
    session.execution_config.native_reversal_mode = NativeReversalMode::FlattenEnter;
    session.execution_config.native_ema.take_profit_ticks = 8.0;
    session.market.tick_size = Some(0.25);
    session.user_store.positions.insert(
        42,
        BTreeMap::from([(
            1,
            json!({
                "id": 1,
                "accountId": 42,
                "contractId": 3570918,
                "netPos": 1
            }),
        )]),
    );
    let key = StrategyProtectionKey {
        account_id: 42,
        contract_id: 3570918,
    };
    session.active_order_strategy = Some(TrackedOrderStrategy {
        key,
        order_strategy_id: 77,
        target_qty: 1,
    });
    session.user_store.orders.insert(
        42,
        BTreeMap::from([(
            1001,
            json!({
                "id": 1001,
                "accountId": 42,
                "contractId": 3570918,
                "ordStatus": "Working"
            }),
        )]),
    );
    session.user_store.order_strategy_links.insert(
        1,
        json!({
            "id": 1,
            "orderStrategyId": 77,
            "orderId": 1001
        }),
    );
    let (broker_tx, mut broker_rx) = unbounded_channel();

    let outcome =
        dispatch_native_order_strategy_target(&mut session, &broker_tx, -1, "ema_cross signal")
            .expect("no-confirm reversal should queue the ordered pair of broker requests");

    assert!(matches!(
        outcome,
        MarketOrderDispatchOutcome::Queued {
            target_qty: Some(-1)
        }
    ));
    assert!(session.execution_runtime.pending_reversal_entry.is_none());
    let tracker = session
        .order_latency_tracker
        .as_ref()
        .expect("compound reversal should track its combined latency");

    match broker_rx.try_recv().expect("broker command queued") {
        BrokerCommand::FlattenThenOrderStrategy {
            flatten, strategy, ..
        } => {
            assert_eq!(flatten.interrupt_order_strategy_id, Some(77));
            assert_eq!(flatten.target_qty, Some(0));
            assert_eq!(flatten.order_action, "Sell");
            assert_eq!(flatten.order_qty, 1);
            assert_eq!(strategy.interrupt_order_strategy_id, None);
            assert!(strategy.cancel_order_ids.is_empty());
            assert_eq!(strategy.target_qty, -1);
            assert_eq!(strategy.entry_order_qty, 1);
            assert_eq!(strategy.order_action, "Sell");
            assert_eq!(tracker.cl_ord_id, strategy.uuid);
            assert!(strategy.payload.get("params").is_some());
        }
        _ => panic!("expected market flatten followed by broker-owned entry"),
    }
}

#[test]
fn no_confirm_reversal_is_rejected_for_live_environment() {
    let mut session = test_session();
    session.cfg.env = TradingEnvironment::Live;
    session.execution_config.kind = StrategyKind::Native;
    session.execution_config.native_strategy = NativeStrategyKind::EmaCross;
    session.execution_config.native_reversal_mode = NativeReversalMode::FlattenEnter;
    session.execution_config.native_ema.take_profit_ticks = 8.0;
    let (broker_tx, mut broker_rx) = unbounded_channel();

    let error = match dispatch_target_position_order(&mut session, &broker_tx, 1, true, "test") {
        Err(error) => error,
        Ok(_) => panic!("no-confirm reversal mode must not dispatch in Live"),
    };

    assert!(error.to_string().contains("Simulation-only"));
    assert!(broker_rx.try_recv().is_err());
}

#[test]
fn automated_native_target_uses_order_strategy_with_target_qty() {
    let mut session = test_session();
    session.execution_config.kind = StrategyKind::Native;
    session.execution_config.native_strategy = NativeStrategyKind::EmaCross;
    session.execution_config.native_ema.take_profit_ticks = 8.0;
    session.market.tick_size = Some(0.25);
    let (broker_tx, mut broker_rx) = unbounded_channel();

    let outcome =
        dispatch_target_position_order(&mut session, &broker_tx, 1, true, "ema_cross signal")
            .expect("automated target should queue order strategy");

    assert!(matches!(
        outcome,
        MarketOrderDispatchOutcome::Queued {
            target_qty: Some(1)
        }
    ));

    match broker_rx.try_recv().expect("broker command queued") {
        BrokerCommand::OrderStrategy { strategy, .. } => {
            assert_eq!(strategy.interrupt_order_strategy_id, None);
            assert_eq!(strategy.target_qty, 1);
            assert_eq!(strategy.entry_order_qty, 1);
            assert_eq!(
                strategy.payload.get("action").and_then(Value::as_str),
                Some("Buy")
            );
        }
        _ => panic!("expected order strategy command"),
    }
}
