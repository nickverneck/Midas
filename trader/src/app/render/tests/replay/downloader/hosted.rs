use super::*;

#[cfg(feature = "replay")]
#[test]
fn hosted_market_replay_source_exposes_reset_warning_speed_and_capture_command() {
    let mut app = App::new(AppConfig::default());
    app.screen = Screen::Replay;
    app.open_new_replay_downloader();
    app.replay_downloader.exact_contract = Some(ContractSuggestion {
        id: 4_399_631,
        name: "MESU6".to_string(),
        description: "Micro E-mini S&P".to_string(),
        raw: json!({"id": 4_399_631, "name": "MESU6"}),
    });
    app.replay_downloader.instrument_query = "MES".to_string();
    app.focus = Focus::ReplayDownloadSource;
    let (cmd_tx, mut cmd_rx) = unbounded_channel();

    let local_focus_order = app.replay_focus_order();
    assert!(!local_focus_order.contains(&Focus::ReplayDownloadStartTime));
    assert!(!local_focus_order.contains(&Focus::ReplayDownloadEndTime));
    app.handle_replay_key(key(KeyCode::Right), &cmd_tx);
    assert!(!app.replay_downloader.hosted_market_replay);
    app.handle_replay_key(key(KeyCode::Right), &cmd_tx);
    assert!(app.replay_downloader.hosted_market_replay);
    let hosted_focus_order = app.replay_focus_order();
    assert!(hosted_focus_order.contains(&Focus::ReplayDownloadStartTime));
    assert!(hosted_focus_order.contains(&Focus::ReplayDownloadEndTime));
    assert_eq!(app.next_replay_focus(), Focus::ReplayDownloadSpeed);
    app.focus = Focus::ReplayDownloadSpeed;
    app.handle_replay_key(key(KeyCode::Left), &cmd_tx);
    app.handle_replay_key(key(KeyCode::Left), &cmd_tx);
    assert_eq!(app.replay_downloader.replay_speed_percent, 100);

    app.focus = Focus::ReplayDownloadSubmit;
    app.handle_replay_key(key(KeyCode::Enter), &cmd_tx);
    match cmd_rx.try_recv().expect("hosted replay capture command") {
        ServiceCommand::DownloadReplayData {
            source_kind,
            replay_speed,
            contract,
            start_date,
            end_date,
            start_time_utc,
            end_time_utc,
            ..
        } => {
            assert_eq!(source_kind, "hosted-market-replay");
            assert_eq!(replay_speed, 100);
            assert_eq!(contract.name, "MESU6");
            assert_eq!(start_date.to_string(), app.replay_downloader.start_date);
            assert_eq!(end_date.to_string(), app.replay_downloader.end_date);
            assert_eq!(
                start_time_utc,
                Some(chrono::NaiveTime::from_hms_opt(0, 0, 0).unwrap())
            );
            assert_eq!(
                end_time_utc,
                Some(chrono::NaiveTime::from_hms_opt(0, 0, 0).unwrap())
            );
        }
        _ => panic!("expected hosted replay capture command"),
    }

    app.focus = Focus::ReplayDownloadSubmit;
    let mut terminal = Terminal::new(TestBackend::new(120, 40)).expect("test terminal");
    terminal
        .draw(|frame| app.draw(frame))
        .expect("draw hosted downloader");
    let rows = rendered_terminal_rows(&terminal, 120);
    let rendered = rows.join(" ");
    assert!(rendered.contains("Hosted stream speed: 100%"));
    assert!(rendered.contains("resets hosted replay session"));
    assert!(
        rendered.contains("Capture resets your single active hosted Replay session."),
        "the TUI should show the reset warning before hosted capture"
    );
    assert!(rendered.contains("Start time UTC: 00:00 (HH:MM)"));
    assert!(rendered.contains("End time UTC: 00:00 (HH:MM, exclusive)"));
}


#[cfg(feature = "replay")]
#[test]
fn hosted_market_replay_safety_context_fits_140_by_44_job_pane() {
    let mut app = App::new(AppConfig::default());
    app.screen = Screen::Replay;
    app.open_new_replay_downloader();
    app.replay_downloader.hosted_market_replay = true;
    app.replay_downloader.phase = ReplayDownloadPhase::Ready;
    app.replay_downloader.phase_message =
        "Exact contract selected; broad estimated coverage was applied and remains editable."
            .to_string();
    app.replay_downloader.suggestion_basis = Some(
        "previous maturity expiration through selected maturity expiration; actual liquidity and provider retention may differ"
            .to_string(),
    );

    let mut terminal = Terminal::new(TestBackend::new(140, 44)).expect("test terminal");
    terminal
        .draw(|frame| app.draw(frame))
        .expect("draw hosted downloader");
    let rendered = rendered_terminal_rows(&terminal, 140).join(" ");
    for copy in [
        "Capture resets your single active hosted Replay session.",
        "Window times use UTC; the end time is exclusive.",
        "Sampled quote updates; not a complete trade tape.",
        "No orders submitted.",
        "Choose strategy and local speed after caching.",
    ] {
        assert!(
            rendered.contains(copy),
            "missing visible safety copy: {copy}"
        );
    }
    assert!(rendered.contains("Phase: Ready"));
    assert!(rendered.contains("Actual: pending"));
    assert!(!rendered.contains("Range basis:"));
}


#[cfg(feature = "replay")]
#[test]
fn hosted_market_replay_rejects_non_increasing_utc_window() {
    let mut app = App::new(AppConfig::default());
    app.screen = Screen::Replay;
    app.open_new_replay_downloader();
    app.replay_downloader.hosted_market_replay = true;
    app.replay_downloader.source_kind = Some(ReplayCacheSourceKind::RawTicks);
    app.replay_downloader.instrument_query = "MES".to_string();
    app.replay_downloader.exact_contract = Some(ContractSuggestion {
        id: 4_399_631,
        name: "MESU6".to_string(),
        description: "Micro E-mini S&P".to_string(),
        raw: json!({"id": 4_399_631, "name": "MESU6"}),
    });
    app.replay_downloader.start_date = "2026-08-17".to_string();
    app.replay_downloader.end_date = "2026-08-17".to_string();
    app.replay_downloader.start_time_utc = "09:30".to_string();
    app.replay_downloader.end_time_utc = "09:30".to_string();
    app.focus = Focus::ReplayDownloadSubmit;
    let (cmd_tx, mut cmd_rx) = unbounded_channel();

    app.handle_replay_key(key(KeyCode::Enter), &cmd_tx);

    assert_eq!(app.replay_downloader.phase, ReplayDownloadPhase::Failed);
    assert!(
        app.replay_downloader
            .phase_message
            .contains("end UTC date/time")
    );
    assert!(cmd_rx.try_recv().is_err());
}


#[cfg(feature = "replay")]
#[test]
fn hosted_market_replay_submits_short_utc_window_without_changing_local_date_semantics() {
    let mut app = App::new(AppConfig::default());
    app.screen = Screen::Replay;
    app.open_new_replay_downloader();
    let local_end_date = app.replay_downloader.end_date.clone();
    app.replay_downloader.exact_contract = Some(ContractSuggestion {
        id: 4_399_631,
        name: "MESU6".to_string(),
        description: "Micro E-mini S&P".to_string(),
        raw: json!({"id": 4_399_631, "name": "MESU6"}),
    });
    app.replay_downloader.instrument_query = "MES".to_string();
    app.focus = Focus::ReplayDownloadSource;
    let (cmd_tx, mut cmd_rx) = unbounded_channel();
    app.handle_replay_key(key(KeyCode::Right), &cmd_tx);
    app.handle_replay_key(key(KeyCode::Right), &cmd_tx);
    assert_ne!(app.replay_downloader.end_date, local_end_date);
    app.replay_downloader.start_date = "2026-08-17".to_string();
    app.replay_downloader.end_date = "2026-08-17".to_string();
    app.replay_downloader.start_time_utc = "09:30".to_string();
    app.replay_downloader.end_time_utc = "10:05".to_string();
    app.focus = Focus::ReplayDownloadSubmit;

    app.handle_replay_key(key(KeyCode::Enter), &cmd_tx);

    match cmd_rx.try_recv().expect("short-window capture command") {
        ServiceCommand::DownloadReplayData {
            start_date,
            end_date,
            start_time_utc,
            end_time_utc,
            source_kind,
            ..
        } => {
            assert_eq!(source_kind, "hosted-market-replay");
            assert_eq!(
                start_date,
                chrono::NaiveDate::from_ymd_opt(2026, 8, 17).unwrap()
            );
            assert_eq!(
                end_date,
                chrono::NaiveDate::from_ymd_opt(2026, 8, 17).unwrap()
            );
            assert_eq!(
                start_time_utc,
                Some(chrono::NaiveTime::from_hms_opt(9, 30, 0).unwrap())
            );
            assert_eq!(
                end_time_utc,
                Some(chrono::NaiveTime::from_hms_opt(10, 5, 0).unwrap())
            );
        }
        _ => panic!("expected hosted replay download command"),
    }

    app.replay_downloader.cycle_source(false);
    assert_eq!(app.replay_downloader.end_date, "2026-08-17");
}
