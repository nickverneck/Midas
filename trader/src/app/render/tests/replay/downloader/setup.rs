use super::*;

#[cfg(feature = "replay")]
#[test]
fn hosted_stream_setup_at_80_by_24_shows_scroll_cue_and_start_when_focused() {
    let mut app = App::new(AppConfig::default());
    app.screen = Screen::Replay;
    app.open_ninjatrader_stream_setup();
    let mut terminal = Terminal::new(TestBackend::new(80, 24)).expect("test terminal");

    terminal
        .draw(|frame| app.draw(frame))
        .expect("draw compact hosted Replay setup");
    let rows = rendered_terminal_rows(&terminal, 80);
    let initial = rows.join("\n");
    assert!(initial.contains("Hosted Replay Setup"), "{initial}");
    assert!(
        initial.contains("More settings + Start below; Tab scrolls"),
        "{initial}"
    );

    app.focus = Focus::ReplayDownloadSubmit;
    terminal
        .draw(|frame| app.draw(frame))
        .expect("draw scrolled hosted Replay setup");
    let scrolled = rendered_terminal_rows(&terminal, 80).join("\n");
    assert!(
        scrolled.contains("[Enter] Start stream (paused)"),
        "{scrolled}"
    );
}


#[cfg(feature = "replay")]
#[test]
fn direct_stream_setup_names_hosted_account_and_strategy_choice_controls() {
    let mut app = App::new(AppConfig::default());
    app.screen = Screen::Replay;
    app.open_ninjatrader_stream_setup();
    app.focus = Focus::ReplayDownloadInstrument;

    let backend = TestBackend::new(140, 44);
    let mut terminal = Terminal::new(backend).expect("test terminal");
    terminal
        .draw(|frame| app.draw(frame))
        .expect("draw stream setup");
    let rows = rendered_terminal_rows(&terminal, 140);
    let rendered = rows.join("\n");

    assert!(rendered.contains("Market data: NinjaTrader hosted Replay"));
    assert!(rendered.contains("Strategy orders/fills: hosted NinjaTrader Replay account"));
    assert!(rendered.contains("Authentication: NinjaTrader browser token"));
    assert!(
        rendered.contains("Strategy: Native Rust / HMA Angle (arm later via dashboard F3)"),
        "{rendered}"
    );
    assert!(rendered.contains("Stream starts paused; choose and arm with F3 on dashboard."));
    assert!(rendered.contains("[Enter] Start direct stream (starts paused)"));
    assert!(!rendered.contains("Continue explicitly arms"));
    assert!(rendered.contains("Tab/↑↓ move"));
    assert!(!rendered.contains("Provider: Tradovate"));
    assert!(!rendered.contains("Environment: Simulation"));
}


#[cfg(feature = "replay")]
#[test]
fn live_stream_contract_inspection_preserves_user_dates_and_open_end() {
    let mut app = App::new(AppConfig::default());
    app.screen = Screen::Replay;
    app.open_ninjatrader_stream_setup();
    app.replay_downloader.start_date = "2026-10-09".to_string();
    app.replay_downloader.start_time_utc = "14:00".to_string();
    app.replay_downloader.end_date.clear();
    app.replay_downloader.end_time_utc.clear();
    let operation_id = app.replay_downloader.begin_operation();
    let (cmd_tx, _cmd_rx) = unbounded_channel();

    app.handle_service_event(
        ServiceEvent::ReplayDownloadContractInspected {
            operation_id,
            contract: contract(3_267_314, "ESZ6"),
            suggested_start_date: Some(
                chrono::NaiveDate::from_ymd_opt(2026, 9, 18).expect("suggested start"),
            ),
            suggested_end_date: Some(
                chrono::NaiveDate::from_ymd_opt(2026, 12, 18).expect("suggested end"),
            ),
            suggestion_basis: Some("estimated contract coverage".to_string()),
        },
        &cmd_tx,
    );

    assert_eq!(app.replay_downloader.start_date, "2026-10-09");
    assert_eq!(app.replay_downloader.start_time_utc, "14:00");
    assert!(app.replay_downloader.end_date.is_empty());
    assert!(app.replay_downloader.end_time_utc.is_empty());
    assert!(
        app.replay_downloader
            .phase_message
            .contains("dates remain as entered")
    );
}


#[cfg(feature = "replay")]
#[test]
fn live_stream_allows_both_end_fields_blank_as_open_ended() {
    let mut app = App::new(AppConfig::default());
    app.screen = Screen::Replay;
    app.open_ninjatrader_stream_setup();
    app.replay_downloader.exact_contract = Some(contract(3_267_314, "ESZ6"));
    app.replay_downloader.instrument_query = "ESZ6".to_string();
    app.replay_downloader.start_date = "2026-10-09".to_string();
    app.replay_downloader.start_time_utc = "14:00".to_string();
    app.replay_downloader.end_date.clear();
    app.replay_downloader.end_time_utc.clear();
    app.focus = Focus::ReplayDownloadSubmit;
    let (cmd_tx, mut cmd_rx) = unbounded_channel();

    app.handle_replay_key(key(KeyCode::Enter), &cmd_tx);

    match cmd_rx.try_recv().expect("open-ended stream command") {
        ServiceCommand::EnterNinjaTraderReplay { end, start, .. } => {
            assert_eq!(end, None);
            assert_eq!(start.to_rfc3339(), "2026-10-09T14:00:00+00:00");
        }
        _ => panic!("expected direct NinjaTrader Replay command"),
    }
    assert_eq!(
        app.replay_downloader.phase,
        ReplayDownloadPhase::Authenticating
    );
}


#[cfg(feature = "replay")]
#[test]
fn live_stream_rejects_a_partial_end_window() {
    for (end_date, end_time) in [("2026-10-09", ""), ("", "14:30")] {
        let mut app = App::new(AppConfig::default());
        app.screen = Screen::Replay;
        app.open_ninjatrader_stream_setup();
        app.replay_downloader.exact_contract = Some(contract(3_267_314, "ESZ6"));
        app.replay_downloader.instrument_query = "ESZ6".to_string();
        app.replay_downloader.start_date = "2026-10-09".to_string();
        app.replay_downloader.start_time_utc = "14:00".to_string();
        app.replay_downloader.end_date = end_date.to_string();
        app.replay_downloader.end_time_utc = end_time.to_string();
        app.focus = Focus::ReplayDownloadSubmit;
        let (cmd_tx, mut cmd_rx) = unbounded_channel();

        app.handle_replay_key(key(KeyCode::Enter), &cmd_tx);

        assert_eq!(app.replay_downloader.phase, ReplayDownloadPhase::Failed);
        assert!(
            app.replay_downloader
                .phase_message
                .contains("Set both end fields")
        );
        assert!(cmd_rx.try_recv().is_err());
    }
}


#[cfg(feature = "replay")]
#[test]
fn replay_new_dataset_search_inspection_and_submit_stay_read_only() {
    let cache_root = replay_cache_test_root("new-download");
    let mut config = AppConfig::default();
    config.replay_cache_dir = cache_root.clone();
    let mut app = App::new(config);
    let (cmd_tx, mut cmd_rx) = unbounded_channel();
    app.screen = Screen::Replay;
    app.focus = Focus::ReplayMode;

    app.handle_replay_key(key(KeyCode::Char('n')), &cmd_tx);
    assert_eq!(app.replay_view, ReplayView::Downloader);
    assert_eq!(app.focus, Focus::ReplayDownloadInstrument);
    assert_eq!(app.replay_downloader.workflow, ReplayDownloadWorkflow::New);

    app.replay_downloader.instrument_query = "MES".to_string();
    app.handle_replay_key(key(KeyCode::Enter), &cmd_tx);
    let search_operation_id = match cmd_rx.try_recv().expect("replay contract search") {
        ServiceCommand::SearchReplayDownloadContracts {
            operation_id,
            query,
            config,
            ..
        } => {
            assert_eq!(query, "MES");
            assert_eq!(config.env, TradingEnvironment::Sim);
            assert_eq!(config.replay_cache_dir, cache_root);
            operation_id
        }
        _ => panic!("expected replay-only contract search command"),
    };
    assert_eq!(app.replay_downloader.phase, ReplayDownloadPhase::Searching);

    let contract = ContractSuggestion {
        id: 4_399_631,
        name: "MESU6".to_string(),
        description: "Micro E-mini S&P Sep 2026".to_string(),
        raw: json!({"id": 4_399_631, "name": "MESU6"}),
    };
    app.handle_service_event(
        ServiceEvent::ReplayDownloadContractSearchResults {
            operation_id: search_operation_id,
            query: "MES".to_string(),
            results: vec![contract.clone()],
        },
        &cmd_tx,
    );
    app.focus = Focus::ReplayDownloadContract;
    app.handle_replay_key(key(KeyCode::Enter), &cmd_tx);
    let inspect_operation_id = match cmd_rx.try_recv().expect("contract metadata inspection") {
        ServiceCommand::InspectReplayDownloadContract {
            operation_id,
            contract: selected,
            ..
        } => {
            assert_eq!(selected.id, contract.id);
            operation_id
        }
        _ => panic!("expected replay contract inspection command"),
    };

    app.handle_service_event(
        ServiceEvent::ReplayDownloadContractInspected {
            operation_id: inspect_operation_id,
            contract,
            suggested_start_date: Some(
                chrono::NaiveDate::from_ymd_opt(2026, 6, 18).expect("start date"),
            ),
            suggested_end_date: Some(
                chrono::NaiveDate::from_ymd_opt(2026, 9, 18).expect("end date"),
            ),
            suggestion_basis: Some("adjacent maturity expirations".to_string()),
        },
        &cmd_tx,
    );
    assert_eq!(app.replay_downloader.start_date, "2026-06-18");
    assert_eq!(app.replay_downloader.end_date, "2026-09-18");
    assert_eq!(app.replay_downloader.phase, ReplayDownloadPhase::Ready);

    app.replay_downloader.display_name = "MES U6 research".to_string();
    app.replay_downloader.tags = "baseline, hma".to_string();
    app.replay_downloader.bar_type = BarType::volume(6500);
    app.replay_downloader.candle_mode = CandleMode::HeikinAshi;
    app.focus = Focus::ReplayDownloadSubmit;
    app.handle_replay_key(key(KeyCode::Enter), &cmd_tx);
    match cmd_rx.try_recv().expect("replay download command") {
        ServiceCommand::DownloadReplayData {
            contract,
            source_kind,
            bar_type,
            candle_mode,
            display_name,
            tags,
            ..
        } => {
            assert_eq!(contract.name, "MESU6");
            assert_eq!(contract.id, 4_399_631);
            assert_eq!(source_kind, "server-bars");
            assert_eq!(bar_type, BarType::volume(6500));
            assert_eq!(candle_mode, CandleMode::HeikinAshi);
            assert_eq!(display_name.as_deref(), Some("MES U6 research"));
            assert_eq!(tags, vec!["baseline", "hma"]);
        }
        _ => panic!("expected replay download command"),
    }
}
