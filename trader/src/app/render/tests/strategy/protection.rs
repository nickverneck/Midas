use super::super::support::*;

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
