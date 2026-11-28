use super::super::support::*;

#[test]
fn strategy_reversal_mode_cycles_through_all_options() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, _cmd_rx) = unbounded_channel();
    app.screen = Screen::Strategy;
    app.focus = Focus::NativeReversalMode;

    assert_eq!(
        app.strategy.native_reversal_mode,
        NativeReversalMode::FlattenConfirmEnter
    );

    app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
    assert_eq!(
        app.strategy.native_reversal_mode,
        NativeReversalMode::FlattenEnter
    );

    app.handle_strategy_key(key(KeyCode::Left), &cmd_tx);
    assert_eq!(
        app.strategy.native_reversal_mode,
        NativeReversalMode::FlattenConfirmEnter
    );

    app.handle_strategy_key(key(KeyCode::Left), &cmd_tx);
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
    for focus in [
        Focus::DailyWindowTimezone,
        Focus::DailyWindowStart,
        Focus::DailyWindowEnd,
        Focus::FlattenAtSessionEnd,
    ] {
        assert!(
            !order.contains(&focus),
            "disabled daily window child control should not be focusable: {focus:?}"
        );
    }

    let setup = strategy_setup_text(&app);
    assert!(setup.iter().any(|line| line.contains("Daily Window: off")));
    for hidden_label in [
        "Window Timezone: America/New_York",
        "Window Start (HH:MM): 08:30",
        "Window End (HH:MM): 11:15",
        "Flatten At Session End: off",
    ] {
        assert!(
            !setup.iter().any(|line| line.contains(hidden_label)),
            "disabled daily window control should be hidden: {hidden_label}"
        );
    }

    app.focus = Focus::DailyWindowEnabled;
    app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
    assert!(app.strategy.daily_window.enabled);

    let order = app.strategy_focus_order();
    let timezone = order
        .iter()
        .position(|focus| *focus == Focus::DailyWindowTimezone)
        .expect("enabled daily window timezone should be focusable");
    let start = order
        .iter()
        .position(|focus| *focus == Focus::DailyWindowStart)
        .expect("enabled daily window start should be focusable");
    let end = order
        .iter()
        .position(|focus| *focus == Focus::DailyWindowEnd)
        .expect("enabled daily window end should be focusable");
    let flatten = order
        .iter()
        .position(|focus| *focus == Focus::FlattenAtSessionEnd)
        .expect("enabled daily window flatten toggle should be focusable");
    assert!(enabled < timezone && timezone < start && start < end && end < flatten);
    let setup = strategy_setup_text(&app);
    for label in [
        "Window Timezone: America/New_York",
        "Window Start (HH:MM): 08:30",
        "Window End (HH:MM): 11:15",
        "Flatten At Session End: off",
    ] {
        assert!(
            setup.iter().any(|line| line.contains(label)),
            "enabled daily window control should render: {label}"
        );
    }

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
fn ema_cross_setup_renders_and_edits_gate_inversion() {
    let mut app = App::new(AppConfig::default());
    let (cmd_tx, _cmd_rx) = unbounded_channel();
    app.screen = Screen::Strategy;
    app.strategy.kind = StrategyKind::Native;
    app.strategy.native_strategy = NativeStrategyKind::EmaCross;
    app.strategy.native_ema.direction_gate.enabled = true;

    let setup = strategy_setup_text(&app);
    assert!(
        setup
            .iter()
            .any(|line| line.contains("EMA Direction Gate: on"))
    );
    assert!(
        setup
            .iter()
            .any(|line| line.contains("Invert EMA Gate: off"))
    );

    app.focus = Focus::EmaDirectionGateInverted;
    app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
    assert!(app.strategy.native_ema.direction_gate.inverted);
    let setup = strategy_setup_text(&app);
    assert!(
        setup
            .iter()
            .any(|line| line.contains("Invert EMA Gate: on"))
    );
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
        let inverted_index = order
            .iter()
            .position(|focus| *focus == Focus::EmaDirectionGateInverted)
            .expect("direction gate inversion should be keyboard-focusable");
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
        let exit_blocked_index = order
            .iter()
            .position(|focus| *focus == Focus::EmaDirectionGateExitBlockedCross)
            .expect("blocked-cross exit toggle should be keyboard-focusable");
        assert!(
            enabled_index < inverted_index
                && inverted_index < flat_only_index
                && flat_only_index < exit_blocked_index
                && exit_blocked_index < fast_index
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
            "Invert EMA Gate: off",
            "Only Enter When Flat: off",
            "Exit on Opposite Cross Blocked by Gate: off",
            "Gate Fast EMA Length: 4",
            "Gate Slow EMA Length: 8",
        ] {
            assert!(
                lines.iter().any(|line| line.to_string().contains(label)),
                "missing rendered volume gate control: {label}"
            );
        }
        app.focus = Focus::EmaDirectionGateInverted;
        app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
        assert!(app.native_direction_gate().expect("volume gate").inverted);
        app.focus = Focus::EmaDirectionGateFlatOnly;
        app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
        assert!(
            app.native_direction_gate()
                .expect("volume gate")
                .flat_only_entries
        );
        app.focus = Focus::EmaDirectionGateExitBlockedCross;
        app.handle_strategy_key(key(KeyCode::Right), &cmd_tx);
        assert!(
            app.native_direction_gate()
                .expect("volume gate")
                .exit_on_blocked_cross
        );
        assert_focused_line_visible(&lines, Rect::new(0, 0, 120, 30));
    }
}
