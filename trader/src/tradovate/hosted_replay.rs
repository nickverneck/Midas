use super::*;

use std::collections::{BTreeMap, HashMap};

type ReplaySocket =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;
type ReplayRead = futures_util::stream::SplitStream<ReplaySocket>;
type ReplayWrite = futures_util::stream::SplitSink<ReplaySocket, Message>;

const HOSTED_REPLAY_REQUEST_TIMEOUT: Duration = Duration::from_secs(20);
const HOSTED_REPLAY_HISTORY_TIMEOUT: Duration = Duration::from_secs(45);
// Startup consists of several individually bounded provider requests. Keep
// the overall guard longer than those per-request deadlines so it cannot
// mask which handshake stage actually timed out.
const HOSTED_REPLAY_STARTUP_TIMEOUT: Duration = Duration::from_secs(120);
const HOSTED_REPLAY_MAX_SPEED: u16 = NinjaTraderReplaySpeed::MAX;

pub(crate) struct HostedReplayOptions {
    pub(crate) config: AppConfig,
    pub(crate) generation: u64,
    pub(crate) contract: ContractSuggestion,
    pub(crate) start: DateTime<Utc>,
    pub(crate) end: Option<DateTime<Utc>>,
    pub(crate) speed: NinjaTraderReplaySpeed,
    pub(crate) initial_balance: f64,
    pub(crate) bar_type: BarType,
    pub(crate) candle_mode: CandleMode,
}

pub(crate) struct HostedReplayStarted {
    pub(crate) accounts: Vec<AccountInfo>,
    pub(crate) market_specs: MarketSpecs,
    pub(crate) warmup: MarketUpdate,
    pub(crate) request_tx: UserSocketCommandSender,
    pub(crate) task: JoinHandle<()>,
    pub(crate) stop_tx: tokio::sync::watch::Sender<bool>,
    pub(crate) ready_tx: oneshot::Sender<()>,
    pub(crate) tokens: TokenBundle,
}

struct HostedReplayStartup {
    accounts: Vec<AccountInfo>,
    warmup: MarketUpdate,
}

/// Initialize and join a hosted replay session. The worker performs all
/// provider operations on the authenticated replay WebSocket and waits for
/// the replay-session user sync before returning the ephemeral account.
pub(crate) async fn start_hosted_replay(
    client: &Client,
    options: HostedReplayOptions,
    internal_tx: InternalEventSender,
) -> Result<HostedReplayStarted> {
    validate_options(&options)?;
    options.config.validate()?;
    if options.config.broker != BrokerKind::Tradovate {
        bail!("NinjaTrader hosted Replay requires the Tradovate broker configuration");
    }
    if options.config.simulation_proxy.enabled {
        bail!("NinjaTrader hosted Replay is unavailable in simulation_proxy mode");
    }

    let tokens = authenticate(client, &options.config).await?;
    let market_specs = time::timeout(
        HOSTED_REPLAY_REQUEST_TIMEOUT,
        fetch_contract_specs(
            client,
            &options.config.broker_rest_url(),
            &tokens.access_token,
            &options.contract,
        ),
    )
    .await
    .context("timed out loading contract specifications for NinjaTrader hosted Replay")??;
    let market_specs = validate_replay_market_specs(market_specs)?;
    let replay_ws_url = ninja_replay_ws_url(&tokens)?;
    let user_id = tokens
        .user_id
        .context("NinjaTrader authentication did not provide a userId for Replay user sync")?;
    if user_id <= 0 {
        bail!("NinjaTrader authentication returned an invalid userId");
    }
    save_token_cache(&options.config.session_cache_path, &tokens)?;

    let (request_tx, request_rx) = user_socket_command_channel();
    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let (startup_tx, startup_rx) = oneshot::channel::<Result<HostedReplayStartup, String>>();
    let (ready_tx, ready_rx) = oneshot::channel();
    let task_tokens = tokens.clone();
    let task_internal_tx = internal_tx.clone();
    let task_market_specs = market_specs;
    let generation = options.generation;
    let mut task = tokio::spawn(async move {
        hosted_replay_worker(
            replay_ws_url,
            task_tokens,
            user_id,
            options,
            request_rx,
            stop_rx,
            startup_tx,
            ready_rx,
            task_internal_tx,
            generation,
            task_market_specs,
        )
        .await;
    });

    let startup = match time::timeout(HOSTED_REPLAY_STARTUP_TIMEOUT, startup_rx).await {
        Ok(Ok(Ok(startup))) => startup,
        Ok(Ok(Err(message))) => {
            let _ = stop_tx.send(true);
            let _ = task.await;
            bail!(message);
        }
        Ok(Err(_)) => {
            let _ = stop_tx.send(true);
            let _ = task.await;
            bail!("NinjaTrader Replay closed before its session account sync completed");
        }
        Err(_) => {
            let _ = stop_tx.send(true);
            if time::timeout(Duration::from_secs(5), &mut task)
                .await
                .is_err()
            {
                task.abort();
            }
            let _ = task.await;
            bail!("timed out waiting for the NinjaTrader Replay session account sync");
        }
    };

    Ok(HostedReplayStarted {
        accounts: startup.accounts,
        market_specs,
        warmup: startup.warmup,
        request_tx,
        task,
        stop_tx,
        ready_tx,
        tokens,
    })
}

fn validate_options(options: &HostedReplayOptions) -> Result<()> {
    if options.start.timestamp_nanos_opt().is_none() {
        bail!("NinjaTrader Replay start is outside the supported timestamp range");
    }
    if options
        .end
        .is_some_and(|end| end <= options.start || end.timestamp_nanos_opt().is_none())
    {
        bail!("NinjaTrader Replay end must be after its start");
    }
    if options.speed.percent() > HOSTED_REPLAY_MAX_SPEED {
        bail!("NinjaTrader Replay speed must be between 0 and {HOSTED_REPLAY_MAX_SPEED}");
    }
    if !options.initial_balance.is_finite() || options.initial_balance < 0.0 {
        bail!("NinjaTrader Replay initial balance must be finite and non-negative");
    }
    if options.contract.id <= 0 || options.contract.name.trim().is_empty() {
        bail!("NinjaTrader Replay requires a valid selected contract");
    }
    Ok(())
}

async fn hosted_replay_worker(
    replay_ws_url: String,
    tokens: TokenBundle,
    user_id: i64,
    options: HostedReplayOptions,
    mut request_rx: UserSocketCommandReceiver,
    mut stop_rx: tokio::sync::watch::Receiver<bool>,
    startup_tx: oneshot::Sender<Result<HostedReplayStartup, String>>,
    ready_rx: oneshot::Receiver<()>,
    internal_tx: InternalEventSender,
    generation: u64,
    market_specs: MarketSpecs,
) {
    let mut startup_tx = Some(startup_tx);
    let result = hosted_replay_worker_inner(
        &replay_ws_url,
        &tokens,
        user_id,
        &options,
        &mut request_rx,
        &mut stop_rx,
        &mut startup_tx,
        ready_rx,
        &internal_tx,
        generation,
        market_specs,
    )
    .await;

    match result {
        Ok(HostedReplayExit::Stopped) => {
            if let Some(startup_tx) = startup_tx.take() {
                let _ = startup_tx.send(Err(
                    "NinjaTrader Replay stopped before chart history and account sync completed"
                        .to_string(),
                ));
            }
        }
        Ok(HostedReplayExit::Ended(reason)) => {
            if let Some(startup_tx) = startup_tx.take() {
                let _ = startup_tx.send(Err(format!(
                    "NinjaTrader Replay ended before startup completed: {reason}"
                )));
            } else if let Some(event) =
                HostedReplayExit::Ended(reason).into_internal_event(generation)
            {
                let _ = internal_tx.send(event);
            }
        }
        Ok(HostedReplayExit::Failed(reason)) => {
            if let Some(startup_tx) = startup_tx.take() {
                let _ = startup_tx.send(Err(reason));
            } else {
                let event = HostedReplayExit::Failed(reason)
                    .into_internal_event(generation)
                    .expect("a failed Replay exit produces an end event");
                let _ = internal_tx.send(event);
            }
        }
        Err(err) => {
            let message = format!("NinjaTrader hosted Replay: {err}");
            if let Some(startup_tx) = startup_tx.take() {
                let _ = startup_tx.send(Err(message));
            } else {
                let _ = internal_tx.send(InternalEvent::HostedReplayEnded {
                    generation,
                    reason: message,
                    failed: true,
                });
            }
        }
    }
}

enum HostedReplayExit {
    Stopped,
    Ended(String),
    Failed(String),
}

impl HostedReplayExit {
    fn into_internal_event(self, generation: u64) -> Option<InternalEvent> {
        let (reason, failed) = match self {
            Self::Stopped => return None,
            Self::Ended(reason) => (reason, false),
            Self::Failed(reason) => (reason, true),
        };
        Some(InternalEvent::HostedReplayEnded {
            generation,
            reason,
            failed,
        })
    }
}

fn hosted_replay_chart_request(
    contract: &ContractSuggestion,
    bar_type: BarType,
    start: DateTime<Utc>,
) -> Value {
    // Anchor the history window at the selected Replay start. Without
    // closestTimestamp the provider returns the most recent elements relative
    // to real time, which for high-frequency shapes (1 tick, 1 volume) does
    // not reach back before the Replay cutoff at all. A strict local cutoff is
    // still applied while reading the response.
    let _ = start;
    json!({
        "symbol": contract.id,
        "chartDescription": hosted_replay_chart_description(bar_type),
        "timeRange": {
            "asMuchAsElements": ENGINE_MARKET_BAR_LIMIT,
        }
    })
}

fn hosted_replay_chart_description(bar_type: BarType) -> Value {
    // Use the same chart description as the proven live market-data request.
    // In particular Range is Tick/UnderlyingUnits-style `Tick` with a `Range`
    // element unit; `underlyingType: "Custom"` is rejected by the provider
    // unless a custom underlying is supplied.
    bar_type.chart_description()
}

/// Read the bars carried by a hosted chart packet. A one-tick chart is served
/// as a raw tick stream (`tks` with base timestamp `bt`, base price `bp`, and
/// tick size `ts`) instead of a `bars` array, so each tick becomes a degenerate
/// one-tick bar whose OHLC is its trade price.
fn hosted_chart_bars(chart: &Value) -> Result<Vec<Bar>> {
    let mut bars = Vec::new();
    if let Some(raw_bars) = chart.get("bars").and_then(Value::as_array) {
        for raw in raw_bars {
            bars.push(parse_bar(raw).context("NinjaTrader Replay returned an invalid chart bar")?);
        }
    }
    if chart.get("tks").is_some() {
        let ticks = parse_raw_tick_packet(chart, i64::MIN, i64::MAX, None)
            .context("NinjaTrader Replay returned an unreadable raw-tick chart packet")?;
        bars.extend(ticks.into_iter().map(|tick| Bar {
            ts_ns: tick.ts_ns,
            open: tick.price,
            high: tick.price,
            low: tick.price,
            close: tick.price,
            volume: Some(tick.size),
        }));
    }
    Ok(bars)
}

struct HostedReplayChart {
    request_id: u64,
    cutoff_ns: i64,
    historical_id: Option<i64>,
    realtime_id: Option<i64>,
    end_of_history: bool,
    closed_bars: Vec<Bar>,
    boundary_forming: Option<Bar>,
    history_rows_seen: usize,
    history_rows_after_cutoff: usize,
    boundary_rows_seen: usize,
}

impl HostedReplayChart {
    fn new(request_id: u64, cutoff_ns: i64) -> Self {
        Self {
            request_id,
            cutoff_ns,
            historical_id: None,
            realtime_id: None,
            end_of_history: false,
            closed_bars: Vec::new(),
            boundary_forming: None,
            history_rows_seen: 0,
            history_rows_after_cutoff: 0,
            boundary_rows_seen: 0,
        }
    }

    fn accept_ack(&mut self, item: &Value) -> Result<()> {
        anyhow::ensure!(
            item.get("i").and_then(Value::as_u64) == Some(self.request_id),
            "NinjaTrader Replay chart acknowledgment request ID did not match"
        );
        let data = item
            .get("d")
            .context("NinjaTrader Replay md/getChart acknowledgment omitted its data")?;
        self.historical_id = data.get("historicalId").and_then(Value::as_i64);
        self.realtime_id = data.get("realtimeId").and_then(Value::as_i64);
        anyhow::ensure!(
            self.historical_id.is_some_and(|id| id > 0)
                && self.realtime_id.is_some_and(|id| id > 0),
            "NinjaTrader Replay md/getChart acknowledgment omitted a valid historicalId or realtimeId"
        );
        Ok(())
    }

    fn subscription_ids(&self) -> impl Iterator<Item = i64> {
        let historical = self.historical_id;
        let realtime = self.realtime_id;
        [historical, realtime]
            .into_iter()
            .flatten()
            .enumerate()
            .filter_map(move |(index, id)| {
                if index == 1 && Some(id) == historical {
                    None
                } else {
                    Some(id)
                }
            })
    }

    fn observe_history_item(&mut self, item: &Value) -> Result<()> {
        if item.get("e").and_then(Value::as_str) != Some("chart") {
            return Ok(());
        }
        let Some(historical_id) = self.historical_id else {
            bail!(
                "NinjaTrader Replay chart data arrived before the md/getChart acknowledgment supplied subscription IDs"
            );
        };
        let Some(charts) = item.pointer("/d/charts").and_then(Value::as_array) else {
            return Ok(());
        };
        for chart in charts {
            let chart_id = chart.get("id").and_then(Value::as_i64);
            if chart_id != Some(historical_id) {
                continue;
            }
            if chart.get("eoh").and_then(Value::as_bool) == Some(true) {
                self.end_of_history = true;
                continue;
            }
            if self.end_of_history {
                continue;
            }
            let bars = hosted_chart_bars(chart)?;
            if bars.is_empty() {
                continue;
            }
            let status = chart.get("s").and_then(Value::as_str).context(
                "NinjaTrader Replay historical chart packet omitted its documented source status; refusing ambiguous warmup",
            )?;
            match status {
                "db" => {
                    for bar in bars {
                        self.history_rows_seen = self.history_rows_seen.saturating_add(1);
                        if bar.ts_ns < self.cutoff_ns {
                            anyhow::ensure!(
                                self.closed_bars.len() < ENGINE_MARKET_BAR_LIMIT,
                                "NinjaTrader Replay returned more historical bars than the requested bounded limit"
                            );
                            // Provider chart history is not guaranteed to be
                            // chronological (chunks can arrive newest-first,
                            // and Range bars may share timestamps), so the
                            // warmup is stably sorted by timestamp before it
                            // is installed.
                            self.closed_bars.push(bar);
                        } else {
                            self.history_rows_after_cutoff =
                                self.history_rows_after_cutoff.saturating_add(1);
                        }
                    }
                }
                "s" => {
                    // NinjaTrader documents `s` as the in-progress bar at the
                    // history/playback boundary. It is safe as a forming bar
                    // only when its timestamp does not exceed the requested
                    // replay start; future-dated boundary data is discarded.
                    for bar in bars {
                        self.boundary_rows_seen = self.boundary_rows_seen.saturating_add(1);
                        if bar.ts_ns <= self.cutoff_ns {
                            if let Some(current) = &self.boundary_forming {
                                anyhow::ensure!(
                                    bar.ts_ns >= current.ts_ns,
                                    "NinjaTrader Replay boundary bars backtracked in time"
                                );
                                if bar.ts_ns == current.ts_ns {
                                    self.boundary_forming = Some(bar);
                                } else {
                                    self.boundary_forming = Some(bar);
                                }
                            } else {
                                self.boundary_forming = Some(bar);
                            }
                        }
                    }
                }
                "" => {} // Real-time packet interleaved before explicit EOH.
                source => bail!(
                    "NinjaTrader Replay returned unknown chart source status {source:?} before EOH"
                ),
            }
        }
        Ok(())
    }

    fn validate_warmup(&mut self, bar_type: BarType) -> Result<()> {
        anyhow::ensure!(
            self.end_of_history,
            "NinjaTrader Replay chart history did not send explicit end-of-history"
        );
        // The provider can deliver history chunks out of chronological order.
        // A stable sort keeps source order for equal Range/volume timestamps.
        self.closed_bars.sort_by_key(|bar| bar.ts_ns);
        anyhow::ensure!(
            !self.closed_bars.is_empty(),
            "NinjaTrader Replay returned no closed historical bars before the requested start \
             ({} history rows: {} kept, {} at/after the start; {} boundary rows). \
             Choose a larger bar size or a start inside available market data.",
            self.history_rows_seen,
            self.closed_bars.len(),
            self.history_rows_after_cutoff,
            self.boundary_rows_seen,
        );
        anyhow::ensure!(
            self.closed_bars.len() <= ENGINE_MARKET_BAR_LIMIT,
            "NinjaTrader Replay chart history exceeded the requested bounded limit"
        );
        anyhow::ensure!(
            self.closed_bars
                .iter()
                .all(|bar| bar.ts_ns < self.cutoff_ns),
            "NinjaTrader Replay warmup contains a bar at or after the requested cutoff"
        );
        if bar_type.is_range()
            && let (Some(last), Some(forming)) =
                (self.closed_bars.last(), self.boundary_forming.as_ref())
            && last.ts_ns == forming.ts_ns
        {
            // A boundary bar sharing the last closed timestamp cannot be
            // ordered safely. Drop only the forming bar; the closed warmup
            // history is still valid.
            self.boundary_forming = None;
        }
        Ok(())
    }
}

fn has_hosted_replay_live_chart_update(item: &Value, chart: &HostedReplayChart) -> bool {
    if item.get("e").and_then(Value::as_str) != Some("chart") {
        return false;
    }
    let Some(realtime_id) = chart.realtime_id else {
        return false;
    };
    item.pointer("/d/charts")
        .and_then(Value::as_array)
        .is_some_and(|entries| {
            entries.iter().any(|entry| {
                entry.get("id").and_then(Value::as_i64) == Some(realtime_id)
                    && entry.get("eoh").and_then(Value::as_bool) != Some(true)
                    && entry
                        .get("s")
                        .and_then(Value::as_str)
                        .is_some_and(|source| {
                            source.is_empty() || (chart.end_of_history && source == "s")
                        })
            })
        })
}

fn build_hosted_replay_warmup(
    contract: &ContractSuggestion,
    market_specs: Option<MarketSpecs>,
    candle_mode: CandleMode,
    start: DateTime<Utc>,
    chart: &HostedReplayChart,
) -> Result<MarketUpdate> {
    anyhow::ensure!(
        chart.closed_bars.len() > 0,
        "NinjaTrader Replay warmup has no closed bars"
    );
    let mut series = LiveSeries::new();
    // Distinct Range/volume/tick bars may share a source timestamp; the
    // replay series preserves them in source order.
    for bar in &chart.closed_bars {
        series.push_replay_closed_bar_capped(bar, ENGINE_MARKET_BAR_LIMIT)?;
    }
    series.forming_bar = chart.boundary_forming.clone();
    build_market_update(
        contract,
        market_specs,
        candle_mode,
        series.closed_bars.len(),
        0,
        format!(
            "NinjaTrader md/getChart warmup | source broker chart | history {}/{} | cutoff {} UTC | {}",
            series.closed_bars.len(),
            ENGINE_MARKET_BAR_LIMIT,
            start.to_rfc3339(),
            if series.closed_bars.len() >= crate::strategy::MARKET_HISTORY_NATIVE_MINIMUM_BARS {
                "native minimum ready"
            } else {
                "below native minimum; strategy arm will be blocked"
            }
        ),
        0,
        None,
        None,
        &series,
    )
    .context("build NinjaTrader Replay chart warmup snapshot")
}

async fn cancel_hosted_chart(write: &mut ReplayWrite, subscriptions: impl Iterator<Item = i64>) {
    for (index, subscription_id) in subscriptions.enumerate() {
        let body = json!({ "subscriptionId": subscription_id });
        let request_id = 9_000_u64.saturating_add(index as u64);
        let cancel = write.send(Message::Text(create_message(
            "md/cancelChart",
            request_id,
            None,
            Some(&body),
        )));
        if !matches!(
            time::timeout(HOSTED_REPLAY_REQUEST_TIMEOUT, cancel).await,
            Ok(Ok(()))
        ) {
            break;
        }
    }
}

fn apply_hosted_replay_chart_item(
    item: &Value,
    chart: &HostedReplayChart,
    series: &mut LiveSeries,
    live_bars: &mut usize,
    bar_type: BarType,
) -> Result<Option<(usize, Option<Bar>, Option<Bar>)>> {
    if item.get("e").and_then(Value::as_str) != Some("chart") {
        return Ok(None);
    }
    let before_closed_len = series.closed_bars.len();
    let before_last_closed = series.closed_bars.last().cloned();
    let before_forming = series.forming_bar.clone();
    let Some(charts) = item.pointer("/d/charts").and_then(Value::as_array) else {
        return Ok(None);
    };
    for chart_entry in charts {
        if chart_entry.get("eoh").and_then(Value::as_bool) == Some(true) {
            continue;
        }
        let chart_id = chart_entry.get("id").and_then(Value::as_i64);
        if chart_id != chart.realtime_id {
            continue;
        }
        let source = chart_entry.get("s").and_then(Value::as_str).unwrap_or("");
        if source == "db" {
            continue;
        }
        anyhow::ensure!(
            source.is_empty() || source == "s",
            "NinjaTrader Replay real-time chart packet has unknown source status {source:?}"
        );
        let bars = hosted_chart_bars(chart_entry)?;
        if bars.is_empty() {
            continue;
        }
        let bar_count = bars.len();
        for (index, bar) in bars.into_iter().enumerate() {
            let is_last = index + 1 == bar_count;
            match series.forming_bar.as_ref().map(|forming| forming.ts_ns) {
                None => {
                    if let Some(last) = series.closed_bars.last()
                        && last.ts_ns == bar.ts_ns
                        && *last == bar
                    {
                        // Duplicate of the last closed bar.
                        continue;
                    }
                    series.forming_bar = Some(bar);
                }
                Some(ts_ns) if ts_ns == bar.ts_ns => {
                    // Range/volume/tick bars can share one source timestamp and
                    // cannot be ordered by it. A multi-bar packet is ordered by
                    // the provider, so every distinct entry advances the bar. A
                    // single entry is treated as a correction of forming.
                    if bar_count > 1 && series.forming_bar.as_ref() != Some(&bar) {
                        let closed = series.forming_bar.take().expect("forming bar checked");
                        series.push_replay_closed_bar_capped(&closed, ENGINE_MARKET_BAR_LIMIT)?;
                        *live_bars = live_bars.saturating_add(1);
                    }
                    series.forming_bar = Some(bar);
                }
                Some(ts_ns) if bar.ts_ns > ts_ns => {
                    let closed = series.forming_bar.take().expect("forming bar checked");
                    // Range/volume/tick bars can share one source timestamp;
                    // the replay series preserves them in source order.
                    series.push_replay_closed_bar_capped(&closed, ENGINE_MARKET_BAR_LIMIT)?;
                    *live_bars = live_bars.saturating_add(1);
                    series.forming_bar = Some(bar);
                }
                Some(_) if bar_type.is_range() => {
                    bail!(
                        "NinjaTrader Replay Range chart correction backtracked behind the active bar; refusing ambiguous strategy ordering"
                    );
                }
                Some(_) => {}
            }
        }
    }
    if before_closed_len == series.closed_bars.len()
        && before_last_closed == series.closed_bars.last().cloned()
        && before_forming == series.forming_bar
    {
        Ok(None)
    } else {
        Ok(Some((
            before_closed_len,
            before_last_closed,
            before_forming,
        )))
    }
}

fn build_hosted_replay_live_update(
    item: &Value,
    chart: &HostedReplayChart,
    series: &mut LiveSeries,
    live_bars: &mut usize,
    bar_type: BarType,
    contract: &ContractSuggestion,
    market_specs: MarketSpecs,
    candle_mode: CandleMode,
    start: DateTime<Utc>,
) -> Result<Option<MarketUpdate>> {
    let Some((before_closed_len, before_last_closed, before_forming)) =
        apply_hosted_replay_chart_item(item, chart, series, live_bars, bar_type)?
    else {
        return Ok(None);
    };
    Ok(build_market_update(
        contract,
        Some(market_specs),
        candle_mode,
        series.closed_bars.len(),
        *live_bars,
        format!(
            "NinjaTrader Replay chart stream {} | history {}/{} | cutoff {} UTC",
            contract.name,
            chart.closed_bars.len(),
            ENGINE_MARKET_BAR_LIMIT,
            start.to_rfc3339()
        ),
        before_closed_len,
        before_last_closed,
        before_forming,
        series,
    ))
}

async fn hosted_replay_worker_inner(
    replay_ws_url: &str,
    tokens: &TokenBundle,
    user_id: i64,
    options: &HostedReplayOptions,
    request_rx: &mut UserSocketCommandReceiver,
    stop_rx: &mut tokio::sync::watch::Receiver<bool>,
    startup_tx: &mut Option<oneshot::Sender<Result<HostedReplayStartup, String>>>,
    mut ready_rx: oneshot::Receiver<()>,
    internal_tx: &InternalEventSender,
    generation: u64,
    market_specs: MarketSpecs,
) -> Result<HostedReplayExit> {
    let ws_config = WebSocketConfig {
        write_buffer_size: 0,
        max_write_buffer_size: MAX_WEBSOCKET_WRITE_BUFFER_SIZE,
        max_message_size: Some(MAX_WEBSOCKET_MESSAGE_SIZE),
        max_frame_size: Some(MAX_WEBSOCKET_MESSAGE_SIZE),
        ..Default::default()
    };
    let (ws_stream, _) = connect_low_latency_ws(replay_ws_url, ws_config)
        .await
        .with_context(|| {
            format!("connect authenticated NinjaTrader Replay host {replay_ws_url}")
        })?;
    let (mut write, mut read) = ws_stream.split();

    send_authorize(&mut write, 1, &tokens.access_token).await?;
    wait_response(&mut read, 1, "authorize NinjaTrader Replay WebSocket").await?;

    let mut effective_start = options.start;
    let mut start_timestamp = effective_start.to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
    send_replay_request(
        &mut write,
        "replay/checkreplaysession",
        2,
        None,
        Some(&json!({ "startTimestamp": start_timestamp })),
    )
    .await?;
    let entitlement = wait_response(&mut read, 2, "check NinjaTrader Replay entitlement").await?;
    let check_status = entitlement
        .pointer("/d/checkStatus")
        .and_then(Value::as_str)
        .unwrap_or_default();
    match check_status.to_ascii_lowercase().as_str() {
        "ok" | "eligible" => {}
        // The provider snaps the requested start into the entitled window and
        // returns the adjusted timestamp. Use it for initializeclock so the
        // clock and the quote window agree with what was actually admitted.
        "starttimestampadjusted" => {
            let adjusted = entitlement
                .pointer("/d/startTimestamp")
                .and_then(Value::as_str)
                .context(
                    "NinjaTrader adjusted the Replay start but did not return the adjusted timestamp",
                )?;
            effective_start = chrono::DateTime::parse_from_rfc3339(adjusted)
                .context("parse the adjusted NinjaTrader Replay start timestamp")?
                .with_timezone(&chrono::Utc);
            start_timestamp = adjusted.to_string();
            let _ = internal_tx.send(InternalEvent::UserSocketStatus(format!(
                "NinjaTrader adjusted the Replay start to {adjusted} within the entitled window."
            )));
        }
        _ => bail!(
            "NinjaTrader Market Replay entitlement unavailable for {}",
            options.start
        ),
    }
    let effective_end = options.end.filter(|end| *end > effective_start);
    if options.end.is_some() && effective_end.is_none() {
        let _ = internal_tx.send(InternalEvent::UserSocketStatus(format!(
            "The requested Replay end {} is not after the adjusted start {effective_start}; streaming without an end.",
            options.end.expect("end is some")
        )));
    }

    send_replay_request(
        &mut write,
        "replay/initializeclock",
        3,
        None,
        Some(&json!({
            "startTimestamp": start_timestamp,
            "speed": options.speed.percent(),
            "initialBalance": options.initial_balance,
        })),
    )
    .await?;
    let initialized = wait_response(&mut read, 3, "initialize NinjaTrader Replay clock").await?;
    if !initialized
        .pointer("/d/ok")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        let message = initialized
            .pointer("/d/errorText")
            .and_then(Value::as_str)
            .unwrap_or("provider did not confirm replay initialization");
        bail!("NinjaTrader Replay clock initialization failed: {message}");
    }

    let chart_request_id = 4_u64;
    let start_ns = effective_start
        .timestamp_nanos_opt()
        .context("NinjaTrader Replay start is outside the supported timestamp range")?;
    let chart_request =
        hosted_replay_chart_request(&options.contract, options.bar_type, effective_start);
    send_replay_request(
        &mut write,
        "md/getChart",
        chart_request_id,
        None,
        Some(&chart_request),
    )
    .await?;
    let entity_types = [
        "account",
        "accountRiskStatus",
        "cashBalance",
        "position",
        "order",
        "command",
        "commandReport",
        "orderStrategy",
        "orderStrategyLink",
        "executionReport",
        "fill",
        "fillFee",
    ];
    send_replay_request(
        &mut write,
        "user/syncrequest",
        5,
        None,
        Some(&json!({
            "users": [user_id],
            "entityTypes": entity_types,
            "splitResponses": false,
        })),
    )
    .await?;

    internal_tx
        .send(InternalEvent::UserSocketStatus(format!(
            "Waiting for Replay chart bars for {}; chart history requested before {}; clock paused at 0%. Choose and arm an execution strategy to advance it (configured speed: {}%).",
            options.contract.name,
            effective_start.to_rfc3339(),
            options.speed.percent()
        )))
        .map_err(|error| anyhow::anyhow!("replay status delivery failed: {error:?}"))?;

    let mut chart = HostedReplayChart::new(chart_request_id, start_ns);
    let mut series = LiveSeries::new();
    let mut live_bars = 0usize;
    let mut latest_clock_ns = None;
    let end_ns = effective_end.and_then(|end| end.timestamp_nanos_opt());
    let mut sync_id = Some(5_u64);
    let mut startup_completed = false;
    let mut startup_accounts = None;
    let mut pending_startup_entities = Vec::<Vec<EntityEnvelope>>::new();
    let mut pre_ack_chart_items = Vec::<Value>::new();
    let mut pending_live_chart_items = Vec::<Value>::new();
    let mut message_id = 5_u64;
    let mut pending_requests = HashMap::<u64, oneshot::Sender<Result<Value, String>>>::new();
    let mut heartbeat = time::interval(Duration::from_millis(options.config.heartbeat_ms.max(250)));
    heartbeat.set_missed_tick_behavior(time::MissedTickBehavior::Delay);
    heartbeat.tick().await;
    let request_deadline = time::Instant::now() + HOSTED_REPLAY_STARTUP_TIMEOUT;
    let history_deadline = time::Instant::now() + HOSTED_REPLAY_HISTORY_TIMEOUT;

    let result: Result<HostedReplayExit> = async {
    'worker: loop {
        tokio::select! {
            biased;
            changed = stop_rx.changed() => {
                if changed.is_err() || *stop_rx.borrow() {
                    break 'worker Ok(HostedReplayExit::Stopped);
                }
            }
            outbound = request_rx.recv() => {
                let Some(outbound) = outbound else {
                    break 'worker Ok(HostedReplayExit::Stopped);
                };
                if !startup_completed {
                    let _ = outbound.response_tx.send(Err("NinjaTrader Replay account sync is not ready".to_string()));
                    continue;
                }
                if pending_requests.len() >= MAX_PENDING_USER_REQUESTS {
                    let _ = outbound.response_tx.send(Err(format!(
                        "NinjaTrader Replay WebSocket backpressure: {} requests pending",
                        MAX_PENDING_USER_REQUESTS
                    )));
                    continue;
                }
                message_id = message_id.saturating_add(1);
                let request_id = message_id;
                pending_requests.insert(request_id, outbound.response_tx);
                if let Err(error) = write.send(Message::Text(create_message(
                    &outbound.endpoint,
                    request_id,
                    outbound.query.as_deref(),
                    outbound.body.as_ref(),
                ))).await {
                    if let Some(response_tx) = pending_requests.remove(&request_id) {
                        let _ = response_tx.send(Err(format!("NinjaTrader Replay WebSocket send failed: {error}")));
                    }
                    bail!("send provider request on NinjaTrader Replay WebSocket failed: {error}");
                }
            }
            _ = heartbeat.tick() => {
                write.send(Message::Text("[]".to_string())).await
                    .context("send NinjaTrader Replay WebSocket heartbeat")?;
            }
            _ = time::sleep_until(request_deadline), if !startup_completed => {
                bail!("timed out waiting for NinjaTrader Replay chart history end-of-history and session account sync");
            }
            _ = time::sleep_until(history_deadline), if !chart.end_of_history => {
                bail!("timed out waiting for explicit end-of-history from NinjaTrader Replay md/getChart");
            }
            next = read.next() => {
                let raw = match next {
                    Some(Ok(Message::Text(text))) if text.len() <= MAX_WEBSOCKET_MESSAGE_SIZE => text.to_string(),
                    Some(Ok(Message::Binary(bytes))) if bytes.len() <= MAX_WEBSOCKET_MESSAGE_SIZE => {
                        String::from_utf8(bytes.to_vec()).context("decode NinjaTrader Replay WebSocket frame")?
                    }
                    Some(Ok(Message::Text(_))) | Some(Ok(Message::Binary(_))) => {
                        bail!("NinjaTrader Replay WebSocket message exceeded the configured size limit")
                    }
                    Some(Ok(Message::Close(_))) | None => {
                        break 'worker Ok(HostedReplayExit::Failed(
                            "provider closed the Replay WebSocket unexpectedly".to_string(),
                        ));
                    }
                    Some(Ok(_)) => continue,
                    Some(Err(error)) => bail!("read NinjaTrader Replay WebSocket failed: {error}"),
                };
                let (frame_type, payload) = parse_frame(&raw);
                if matches!(frame_type, 'h' | 'o') {
                    continue;
                }
                if frame_type == 'c' {
                    break 'worker Ok(HostedReplayExit::Failed(
                        "provider sent a Replay WebSocket close frame unexpectedly".to_string(),
                    ));
                }
                if frame_type != 'a' {
                    continue;
                }
                let Some(Value::Array(items)) = payload else {
                    bail!("malformed NinjaTrader Replay WebSocket array frame");
                };
                let mut sync_entities = Vec::<EntityEnvelope>::new();

                for item in items {
                    let response_id = item.get("i").and_then(Value::as_u64);
                    let status = parse_status_code(&item);
                    let mut handled_sync_response = false;
                    if let Some(clock) = parse_hosted_clock(&item) {
                        latest_clock_ns = Some(latest_clock_ns.map_or(clock.0.timestamp_nanos_opt().unwrap_or(0), |current: i64| current.max(clock.0.timestamp_nanos_opt().unwrap_or(0))));
                        let _ = internal_tx.send(InternalEvent::HostedReplayClock {
                            generation,
                            timestamp: clock.0,
                            speed: clock.1,
                        });
                        if end_ns.is_some_and(|end_ns| latest_clock_ns.is_some_and(|current| current >= end_ns)) {
                            break 'worker Ok(HostedReplayExit::Ended(format!(
                                "reached optional end time {}",
                                effective_end.expect("end_ns implies end").to_rfc3339()
                            )));
                        }
                    }

                    if response_id == Some(chart_request_id) {
                        if !status.is_some_and(|code| (200..300).contains(&code)) {
                            let detail = parse_socket_response(&item)
                                .err()
                                .unwrap_or_else(|| "provider omitted a successful status code".to_string());
                            bail!("NinjaTrader Replay md/getChart failed: {detail}");
                        }
                        chart.accept_ack(&item)?;
                        for pending in std::mem::take(&mut pre_ack_chart_items) {
                            chart.observe_history_item(&pending)?;
                            if chart.end_of_history && !startup_completed {
                                if pending_live_chart_items.len() >= 256 {
                                    bail!("NinjaTrader Replay chart updates overflowed the bounded startup queue before account sync completed");
                                }
                                pending_live_chart_items.push(pending);
                            }
                        }
                    }

                    let is_chart_item = item.get("e").and_then(Value::as_str) == Some("chart");
                    let mut current_chart_queued = false;
                    let history_was_complete = chart.end_of_history;
                    if is_chart_item {
                        if chart.historical_id.is_none() {
                            if pre_ack_chart_items.len() >= 256 {
                                bail!("NinjaTrader Replay sent chart data before its acknowledgment and exceeded the bounded startup queue");
                            }
                            pre_ack_chart_items.push(item.clone());
                        } else {
                            chart.observe_history_item(&item)?;
                            if (history_was_complete
                                || chart.end_of_history
                                || has_hosted_replay_live_chart_update(&item, &chart))
                                && !startup_completed
                            {
                                if pending_live_chart_items.len() >= 256 {
                                    bail!("NinjaTrader Replay chart updates overflowed the bounded startup queue before account sync completed");
                                }
                                pending_live_chart_items.push(item.clone());
                                current_chart_queued = true;
                            }
                        }
                    }

                    if matches_pending_sync_response(response_id, sync_id) {
                        handled_sync_response = true;
                        if status.is_some_and(|code| !(200..300).contains(&code)) {
                            let detail = parse_socket_response(&item)
                                .err()
                                .unwrap_or_else(|| "provider omitted a successful status code".to_string());
                            bail!("NinjaTrader Replay user/syncRequest failed: {detail}");
                        }
                        let chunks = extract_admitted_entity_chunks(&item)?;
                        for chunk in chunks {
                            for entity in chunk {
                                sync_entities.push(entity);
                            }
                        }
                        if !startup_completed && status.is_some_and(|code| (200..300).contains(&code)) {
                            // This initial response comes from the dedicated Replay host after
                            // initializeclock. Only bind its unique account, and verify it is
                            // owned by the authenticated user. Do not infer identity from its
                            // name; the API does not document an account-name prefix.
                            startup_accounts = Some(hosted_replay_session_accounts(&sync_entities, user_id)?);
                        }
                        if !sync_entities.is_empty() {
                            pending_startup_entities.push(std::mem::take(&mut sync_entities));
                        }
                        sync_id = None;
                    }

                    if !startup_completed && chart.end_of_history && startup_accounts.is_some() {
                        chart.validate_warmup(options.bar_type)?;
                        let warmup = build_hosted_replay_warmup(
                            &options.contract,
                            Some(market_specs),
                            options.candle_mode,
                            effective_start,
                            &chart,
                        )?;
                        let Some(startup_tx) = startup_tx.take() else {
                            bail!("NinjaTrader Replay startup handshake was already completed");
                        };
                        startup_tx
                            .send(Ok(HostedReplayStartup {
                                accounts: startup_accounts.take().expect("checked above"),
                                warmup,
                            }))
                            .map_err(|_| anyhow::anyhow!("NinjaTrader Replay startup receiver closed"))?;
                        time::timeout(HOSTED_REPLAY_REQUEST_TIMEOUT, &mut ready_rx)
                            .await
                            .context("timed out installing NinjaTrader Replay warmup before reading live chart updates")?
                            .context("NinjaTrader Replay session setup was abandoned before warmup installation")?;
                        for entities in std::mem::take(&mut pending_startup_entities) {
                            send_user_entity_chunks(internal_tx, vec![entities]).await?;
                        }
                        startup_completed = true;
                    }

                    if startup_completed && !pending_live_chart_items.is_empty() {
                        for deferred in std::mem::take(&mut pending_live_chart_items) {
                            if let Some(update) = build_hosted_replay_live_update(
                                &deferred,
                                &chart,
                                &mut series,
                                &mut live_bars,
                                options.bar_type,
                                &options.contract,
                                market_specs,
                                options.candle_mode,
                                effective_start,
                            )? {
                                emit_hosted_replay_market(update, internal_tx).await?;
                            }
                        }
                    }

                    if let Some(request_id) = response_id {
                        if let Some(response_tx) = pending_requests.remove(&request_id) {
                            let _ = response_tx.send(parse_socket_response(&item));
                        }
                    }

                    let chunks = if handled_sync_response {
                        Vec::new()
                    } else {
                        extract_admitted_entity_chunks(&item)?
                    };
                    if !chunks.is_empty() && !startup_completed {
                        pending_startup_entities.extend(chunks);
                    } else if !chunks.is_empty() {
                        send_user_entity_chunks(internal_tx, chunks).await?;
                    }

                    if is_chart_item && startup_completed && !current_chart_queued {
                        if let Some(update) = build_hosted_replay_live_update(
                            &item,
                            &chart,
                            &mut series,
                            &mut live_bars,
                            options.bar_type,
                            &options.contract,
                            market_specs,
                            options.candle_mode,
                            effective_start,
                        )? {
                            emit_hosted_replay_market(update, internal_tx).await?;
                        }
                    }
                }
            }
        }
    }
    }
    .await;
    cancel_hosted_chart(&mut write, chart.subscription_ids()).await;
    result
}

fn hosted_replay_session_accounts(
    entities: &[EntityEnvelope],
    user_id: i64,
) -> Result<Vec<AccountInfo>> {
    let mut accounts = BTreeMap::<i64, AccountInfo>::new();
    for entity in entities
        .iter()
        .filter(|entity| entity.entity_type.eq_ignore_ascii_case("account") && !entity.deleted)
    {
        let Some(id) = json_i64(&entity.entity, "id") else {
            bail!(
                "NinjaTrader Replay session sync returned an account without an id; refusing to bind it"
            );
        };
        if json_i64(&entity.entity, "userId") != Some(user_id) {
            bail!(
                "NinjaTrader Replay session sync returned an account not owned by the authenticated user; refusing to bind it"
            );
        }
        let Some(name) = entity.entity.get("name").and_then(Value::as_str) else {
            bail!(
                "NinjaTrader Replay session sync returned an account without a name; refusing to bind it"
            );
        };
        accounts.insert(
            id,
            AccountInfo {
                id,
                name: name.to_string(),
                raw: entity.entity.clone(),
            },
        );
    }
    if accounts.len() != 1 {
        bail!(
            "NinjaTrader Replay session sync returned {} account candidates; expected exactly one ephemeral Replay account",
            accounts.len()
        );
    }
    Ok(accounts.into_values().collect())
}

async fn send_authorize(write: &mut ReplayWrite, request_id: u64, token: &str) -> Result<()> {
    write
        .send(Message::Text(format!("authorize\n{request_id}\n\n{token}")))
        .await
        .context("authorize NinjaTrader Replay WebSocket")
}

async fn send_replay_request(
    write: &mut ReplayWrite,
    endpoint: &str,
    request_id: u64,
    query: Option<&str>,
    body: Option<&Value>,
) -> Result<()> {
    let frame = create_message(endpoint, request_id, query, body);
    write
        .send(Message::Text(frame))
        .await
        .with_context(|| format!("send {endpoint} on NinjaTrader Replay WebSocket"))
}

async fn wait_response(read: &mut ReplayRead, request_id: u64, operation: &str) -> Result<Value> {
    let deadline = time::Instant::now() + HOSTED_REPLAY_REQUEST_TIMEOUT;
    loop {
        let next = time::timeout_at(deadline, read.next())
            .await
            .with_context(|| format!("timed out during {operation}"))?;
        let Some(next) = next else {
            bail!("NinjaTrader Replay WebSocket closed during {operation}");
        };
        let message =
            next.with_context(|| format!("read NinjaTrader Replay WebSocket during {operation}"))?;
        let Some(items) = replay_items_from_message(message)? else {
            bail!("NinjaTrader Replay WebSocket closed during {operation}");
        };
        for item in items {
            if item.get("i").and_then(Value::as_u64) != Some(request_id) {
                continue;
            }
            let status = parse_status_code(&item);
            if !status.is_some_and(|code| (200..300).contains(&code)) {
                let detail = parse_socket_response(&item).expect_err("non-success response");
                bail!("{operation} failed: {detail}");
            }
            return Ok(item);
        }
    }
}

fn replay_items_from_message(message: Message) -> Result<Option<Vec<Value>>> {
    let raw = match message {
        Message::Text(text) => text.to_string(),
        Message::Binary(bytes) => {
            String::from_utf8(bytes.to_vec()).context("decode Replay WebSocket frame")?
        }
        Message::Close(_) => return Ok(None),
        _ => return Ok(Some(Vec::new())),
    };
    let (frame_type, payload) = parse_frame(&raw);
    match frame_type {
        'a' => Ok(payload.and_then(|payload| payload.as_array().cloned())),
        'h' | 'o' => Ok(Some(Vec::new())),
        'c' => Ok(None),
        _ => bail!("malformed NinjaTrader Replay WebSocket frame"),
    }
}

async fn unsubscribe_quote(write: &mut ReplayWrite, contract_id: i64) {
    let body = quote_unsubscribe_body(contract_id);
    let _ = write
        .send(Message::Text(create_message(
            "md/unsubscribeQuote",
            6,
            None,
            Some(&body),
        )))
        .await;
}

fn quote_unsubscribe_body(contract_id: i64) -> Value {
    json!({ "symbol": contract_id })
}

async fn emit_hosted_replay_market(
    update: MarketUpdate,
    internal_tx: &InternalEventSender,
) -> Result<()> {
    let (response_tx, response_rx) = oneshot::channel();
    internal_tx
        .send(InternalEvent::ReplayMarket {
            update,
            response_tx,
        })
        .map_err(|error| {
            anyhow::anyhow!("NinjaTrader Replay market event delivery failed: {error:?}")
        })?;
    response_rx
        .await
        .context("NinjaTrader Replay market event handler stopped")?
        .map_err(anyhow::Error::msg)
}

#[derive(Default)]
struct HostedQuoteState {
    bid_price: Option<f64>,
    bid_size: Option<f64>,
    ask_price: Option<f64>,
    ask_size: Option<f64>,
}

fn parse_hosted_quote_ticks(
    item: &Value,
    contract_id: i64,
    start: DateTime<Utc>,
    end: Option<DateTime<Utc>>,
    state: &mut HostedQuoteState,
    diagnostics: &mut HostedReplayQuoteDiagnostics,
) -> Result<Option<Vec<ReplayMarketTick>>> {
    if item.get("e").and_then(Value::as_str) != Some("md") {
        return Ok(None);
    }
    diagnostics.md_items = diagnostics.md_items.saturating_add(1);
    let Some(quotes) = item
        .pointer("/d/quotes")
        .and_then(Value::as_array)
        .or_else(|| item.pointer("/d/q").and_then(Value::as_array))
    else {
        diagnostics.md_items_without_quote_array =
            diagnostics.md_items_without_quote_array.saturating_add(1);
        return Ok(Some(Vec::new()));
    };
    let mut ticks = Vec::new();
    for quote in quotes {
        diagnostics.quote_rows = diagnostics.quote_rows.saturating_add(1);
        let Some(id) = quote
            .get("contractId")
            .or_else(|| quote.get("id"))
            .and_then(Value::as_i64)
        else {
            diagnostics.quote_rows_without_contract_id =
                diagnostics.quote_rows_without_contract_id.saturating_add(1);
            continue;
        };
        if id != contract_id {
            diagnostics.quote_rows_other_contract =
                diagnostics.quote_rows_other_contract.saturating_add(1);
            continue;
        }
        diagnostics.matching_contract_rows = diagnostics.matching_contract_rows.saturating_add(1);
        let entries = quote.get("entries");
        let bid = entries.and_then(|entries| entries.get("Bid"));
        let offer = entries.and_then(|entries| entries.get("Offer"));
        state.bid_price = quote
            .get("bid")
            .and_then(Value::as_f64)
            .or_else(|| {
                bid.and_then(|entry| entry.get("price").or_else(|| entry.get("Price")))
                    .and_then(Value::as_f64)
            })
            .filter(|value| value.is_finite() && *value > 0.0)
            .or(state.bid_price);
        state.bid_size = quote
            .get("bs")
            .and_then(Value::as_f64)
            .or_else(|| {
                bid.and_then(|entry| entry.get("size").or_else(|| entry.get("Size")))
                    .and_then(Value::as_f64)
            })
            .filter(|value| value.is_finite() && *value >= 0.0)
            .or(state.bid_size);
        state.ask_price = quote
            .get("ask")
            .and_then(Value::as_f64)
            .or_else(|| {
                offer
                    .and_then(|entry| entry.get("price").or_else(|| entry.get("Price")))
                    .and_then(Value::as_f64)
            })
            .filter(|value| value.is_finite() && *value > 0.0)
            .or(state.ask_price);
        state.ask_size = quote
            .get("as")
            .and_then(Value::as_f64)
            .or_else(|| {
                offer
                    .and_then(|entry| entry.get("size").or_else(|| entry.get("Size")))
                    .and_then(Value::as_f64)
            })
            .filter(|value| value.is_finite() && *value >= 0.0)
            .or(state.ask_size);

        let trade = entries.and_then(|entries| entries.get("Trade"));
        let has_trade_values = if entries.is_some() {
            trade.is_some()
        } else {
            quote.get("last").is_some() || quote.get("ls").is_some()
        };
        if has_trade_values {
            diagnostics.trade_rows = diagnostics.trade_rows.saturating_add(1);
        }
        let price = if entries.is_some() {
            trade
                .and_then(|entry| entry.get("price").or_else(|| entry.get("Price")))
                .and_then(Value::as_f64)
        } else {
            quote.get("last").and_then(Value::as_f64)
        }
        .filter(|value| value.is_finite() && *value > 0.0);
        let size = if entries.is_some() {
            trade
                .and_then(|entry| entry.get("size").or_else(|| entry.get("Size")))
                .and_then(Value::as_f64)
        } else {
            quote.get("ls").and_then(Value::as_f64)
        }
        .filter(|value| value.is_finite() && *value > 0.0);
        let (Some(price), Some(size)) = (price, size) else {
            if has_trade_values {
                diagnostics.trade_rows_without_valid_values = diagnostics
                    .trade_rows_without_valid_values
                    .saturating_add(1);
            }
            continue;
        };
        let timestamp = quote
            .get("timestamp")
            .or_else(|| quote.get("t"))
            .and_then(parse_quote_timestamp);
        let Some(timestamp) = timestamp else {
            diagnostics.trade_rows_without_timestamp =
                diagnostics.trade_rows_without_timestamp.saturating_add(1);
            continue;
        };
        if timestamp < start || end.is_some_and(|end| timestamp >= end) {
            diagnostics.trade_rows_outside_window =
                diagnostics.trade_rows_outside_window.saturating_add(1);
            continue;
        }
        let ts_ns = timestamp
            .timestamp_nanos_opt()
            .context("Replay quote timestamp is out of range")?;
        ticks.push(ReplayMarketTick {
            ts_ns,
            last: price,
            size: Some(size),
            bid_price: state.bid_price,
            bid_size: state.bid_size,
            ask_price: state.ask_price,
            ask_size: state.ask_size,
        });
        diagnostics.valid_trade_ticks = diagnostics.valid_trade_ticks.saturating_add(1);
    }
    Ok(Some(ticks))
}

fn parse_quote_timestamp(raw: &Value) -> Option<DateTime<Utc>> {
    if let Some(text) = raw.as_str() {
        return DateTime::parse_from_rfc3339(text)
            .ok()
            .map(|value| value.with_timezone(&Utc));
    }
    let value = raw.as_i64()?;
    let millis = if value.unsigned_abs() < 100_000_000_000 {
        value.checked_mul(1_000)?
    } else {
        value
    };
    DateTime::<Utc>::from_timestamp_millis(millis)
}

fn parse_hosted_clock(item: &Value) -> Option<(DateTime<Utc>, NinjaTraderReplaySpeed)> {
    if item.get("e").and_then(Value::as_str) != Some("clock") {
        return None;
    }
    let clock = item
        .get("d")?
        .as_str()
        .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
        .or_else(|| {
            item.get("d")
                .and_then(Value::as_object)
                .cloned()
                .map(Value::Object)
        })?;
    let timestamp = clock.get("t")?.as_str()?;
    let timestamp = DateTime::parse_from_rfc3339(timestamp)
        .ok()?
        .with_timezone(&Utc);
    let speed = u16::try_from(clock.get("s")?.as_u64()?).ok()?;
    Some((timestamp, NinjaTraderReplaySpeed::new(speed).ok()?))
}

fn matches_pending_sync_response(response_id: Option<u64>, sync_id: Option<u64>) -> bool {
    // Once the one-shot sync request completes, unsolicited stream events
    // generally have no response id. `None == None` must not classify them as
    // another sync response or they'll be discarded before quote parsing.
    sync_id.is_some() && response_id == sync_id
}

fn validate_replay_market_specs(specs: MarketSpecs) -> Result<MarketSpecs> {
    if !specs
        .tick_size
        .is_some_and(|tick_size| tick_size.is_finite() && tick_size > 0.0)
    {
        bail!("NinjaTrader hosted Replay contract metadata has no valid positive tick size");
    }
    Ok(specs)
}

struct HostedBarAggregator {
    bar_type: BarType,
    range_threshold: f64,
    current_period_ns: Option<i64>,
    current: Option<Bar>,
    current_count: u32,
    current_volume: f64,
}

impl HostedBarAggregator {
    fn new(bar_type: BarType, tick_size: f64) -> Self {
        Self {
            bar_type,
            range_threshold: f64::from(bar_type.value().max(1)) * tick_size,
            current_period_ns: None,
            current: None,
            current_count: 0,
            current_volume: 0.0,
        }
    }

    fn push_tick(
        &mut self,
        ts_ns: i64,
        price: f64,
        size: f64,
    ) -> Option<(Option<Bar>, Option<Bar>)> {
        if !price.is_finite() || price <= 0.0 {
            return None;
        }
        match self.bar_type.kind() {
            BarKind::Minute | BarKind::Second => self.push_time_tick(ts_ns, price, size),
            BarKind::Tick => self.push_count_tick(ts_ns, price),
            BarKind::Volume => self.push_volume_tick(ts_ns, price, size),
            BarKind::Range => self.push_range_tick(ts_ns, price),
        }
    }

    fn push_time_tick(
        &mut self,
        ts_ns: i64,
        price: f64,
        size: f64,
    ) -> Option<(Option<Bar>, Option<Bar>)> {
        let interval = match self.bar_type.kind() {
            BarKind::Minute => i64::from(self.bar_type.value()).saturating_mul(60_000_000_000),
            _ => i64::from(self.bar_type.value()).saturating_mul(1_000_000_000),
        }
        .max(1);
        let period = ts_ns - ts_ns.rem_euclid(interval);
        if self.current_period_ns == Some(period) {
            let bar = self.current.as_mut()?;
            bar.high = bar.high.max(price);
            bar.low = bar.low.min(price);
            bar.close = price;
            bar.volume = Some(bar.volume.unwrap_or_default() + size);
            return Some((None, Some(bar.clone())));
        }
        let closed = self.current.take();
        self.current_period_ns = Some(period);
        let next = new_hosted_bar(period, price, size);
        self.current = Some(next.clone());
        Some((closed, Some(next)))
    }

    fn push_count_tick(&mut self, ts_ns: i64, price: f64) -> Option<(Option<Bar>, Option<Bar>)> {
        let target = self.bar_type.value().max(1);
        if self.current.is_none() || self.current_count >= target {
            let closed = self.current.take();
            self.current = Some(new_hosted_bar(ts_ns, price, 1.0));
            self.current_count = 1;
            return Some((closed, self.current.clone()));
        }
        self.current_count = self.current_count.saturating_add(1);
        let bar = self.current.as_mut()?;
        bar.ts_ns = ts_ns;
        bar.high = bar.high.max(price);
        bar.low = bar.low.min(price);
        bar.close = price;
        bar.volume = Some(bar.volume.unwrap_or_default() + 1.0);
        Some((None, Some(bar.clone())))
    }

    fn push_volume_tick(
        &mut self,
        ts_ns: i64,
        price: f64,
        size: f64,
    ) -> Option<(Option<Bar>, Option<Bar>)> {
        let target = f64::from(self.bar_type.value().max(1));
        if self.current.is_none() {
            self.current = Some(new_hosted_bar(ts_ns, price, 0.0));
        }
        let bar = self.current.as_mut()?;
        bar.ts_ns = ts_ns;
        bar.high = bar.high.max(price);
        bar.low = bar.low.min(price);
        bar.close = price;
        self.current_volume += size;
        bar.volume = Some(self.current_volume);
        if self.current_volume >= target {
            let closed = self.current.take();
            self.current_volume = 0.0;
            return Some((closed, None));
        }
        Some((None, Some(bar.clone())))
    }

    fn push_range_tick(&mut self, ts_ns: i64, price: f64) -> Option<(Option<Bar>, Option<Bar>)> {
        if self.current.is_none() {
            self.current = Some(new_hosted_bar(ts_ns, price, 1.0));
            return Some((None, self.current.clone()));
        }
        let bar = self.current.as_mut()?;
        bar.ts_ns = ts_ns;
        bar.high = bar.high.max(price);
        bar.low = bar.low.min(price);
        bar.close = price;
        const EPSILON: f64 = 1e-9;
        if bar.high - bar.low >= self.range_threshold - EPSILON {
            let closed = self.current.take();
            return Some((closed, None));
        }
        Some((None, Some(bar.clone())))
    }
}

fn new_hosted_bar(ts_ns: i64, price: f64, size: f64) -> Bar {
    Bar {
        ts_ns,
        open: price,
        high: price,
        low: price,
        close: price,
        volume: Some(size),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn replay_start() -> DateTime<Utc> {
        "2026-01-02T10:00:00Z".parse().expect("UTC timestamp")
    }

    fn test_chart_bar(timestamp: &str, open: f64, high: f64, low: f64, close: f64) -> Value {
        json!({
            "timestamp": timestamp,
            "open": open,
            "high": high,
            "low": low,
            "close": close,
            "volume": 1.0,
        })
    }

    fn test_chart_item(id: i64, source: &str, bars: Vec<Value>) -> Value {
        json!({ "e": "chart", "d": { "charts": [{ "id": id, "s": source, "bars": bars }] } })
    }

    fn ack_chart(chart: &mut HostedReplayChart, historical_id: i64, realtime_id: i64) {
        chart
            .accept_ack(&json!({
                "i": chart.request_id,
                "d": { "historicalId": historical_id, "realtimeId": realtime_id }
            }))
            .expect("valid chart acknowledgment");
    }

    #[test]
    fn unsolicited_frames_without_ids_are_not_treated_as_sync_responses() {
        assert!(!matches_pending_sync_response(None, None));
        assert!(!matches_pending_sync_response(Some(7), None));
        assert!(!matches_pending_sync_response(None, Some(7)));
        assert!(matches_pending_sync_response(Some(7), Some(7)));
        assert!(!matches_pending_sync_response(Some(8), Some(7)));
    }

    #[test]
    fn hosted_replay_requires_a_valid_contract_tick_size() {
        let valid = MarketSpecs {
            session_profile: None,
            value_per_point: Some(20.0),
            tick_size: Some(0.25),
        };
        assert!(validate_replay_market_specs(valid).is_ok());

        for tick_size in [
            None,
            Some(0.0),
            Some(-0.25),
            Some(f64::NAN),
            Some(f64::INFINITY),
        ] {
            let invalid = MarketSpecs { tick_size, ..valid };
            assert!(validate_replay_market_specs(invalid).is_err());
        }
    }

    #[test]
    fn quote_unsubscribe_uses_contract_symbol() {
        let body = quote_unsubscribe_body(42);

        assert_eq!(body, json!({ "symbol": 42 }));
        assert!(body.get("subscriptionId").is_none());
    }

    #[test]
    fn replay_host_must_come_from_authenticated_dynamic_hosts() {
        let mut tokens = TokenBundle {
            access_token: "token".to_string(),
            md_access_token: "md".to_string(),
            expiration_time: None,
            user_id: Some(1),
            user_name: None,
            api_hosts: Some(ApiHosts {
                replay: Some("tenant-replay.nt.example".to_string()),
            }),
        };
        assert_eq!(
            ninja_replay_ws_url(&tokens).unwrap(),
            "wss://tenant-replay.nt.example/v1/websocket"
        );
        tokens.api_hosts = Some(ApiHosts { replay: None });
        assert!(ninja_replay_ws_url(&tokens).is_err());
        tokens.api_hosts = Some(ApiHosts {
            replay: Some("https://live.example".to_string()),
        });
        assert!(ninja_replay_ws_url(&tokens).is_err());
    }

    #[test]
    fn hosted_replay_speed_is_provider_percent_not_local_speed_steps() {
        assert_eq!(NinjaTraderReplaySpeed::new(0).unwrap().percent(), 0);
        assert_eq!(NinjaTraderReplaySpeed::new(400).unwrap().percent(), 400);
        assert!(NinjaTraderReplaySpeed::new(401).is_err());
    }

    #[test]
    fn unexpected_provider_close_is_reported_as_hosted_replay_failure() {
        let event = HostedReplayExit::Failed(
            "provider closed the Replay WebSocket unexpectedly".to_string(),
        )
        .into_internal_event(17)
        .expect("provider close should create an end event");

        assert!(matches!(
            event,
            InternalEvent::HostedReplayEnded {
                generation: 17,
                failed: true,
                reason,
            } if reason.contains("closed the Replay WebSocket")
        ));
        assert!(HostedReplayExit::Stopped.into_internal_event(17).is_none());
    }

    #[test]
    fn hosted_chart_request_uses_only_one_time_range_strategy() {
        let contract = ContractSuggestion {
            id: 42,
            name: "NQZ6".to_string(),
            description: "Nasdaq".to_string(),
            raw: json!({}),
        };
        let request = hosted_replay_chart_request(&contract, BarType::range(1), replay_start());
        assert_eq!(
            request["chartDescription"],
            json!({
                "underlyingType": "Tick",
                "elementSize": 1,
                "elementSizeUnit": "Range",
                "withHistogram": false
            })
        );
        let range = request.get("timeRange").expect("timeRange");
        assert_eq!(range["asMuchAsElements"], ENGINE_MARKET_BAR_LIMIT);
        assert!(range.get("closestTimestamp").is_none());
        assert!(range.get("asFarAsTimestamp").is_none());

        assert_eq!(
            hosted_replay_chart_description(BarType::minute(1)),
            BarType::minute(1).chart_description()
        );
    }

    #[test]
    fn hosted_chart_accepts_equal_ids_and_deduplicates_subscription_cleanup() {
        let mut chart = HostedReplayChart::new(4, replay_start().timestamp_nanos_opt().unwrap());
        ack_chart(&mut chart, 17, 17);
        assert_eq!(chart.subscription_ids().collect::<Vec<_>>(), vec![17]);
    }

    #[test]
    fn hosted_chart_routes_by_id_and_applies_strict_pre_start_cutoff() {
        let cutoff = replay_start();
        let cutoff_ns = cutoff.timestamp_nanos_opt().unwrap();
        let prior = (cutoff - chrono::Duration::seconds(1)).to_rfc3339();
        let at_cutoff = cutoff.to_rfc3339();
        let mut chart = HostedReplayChart::new(4, cutoff_ns);
        ack_chart(&mut chart, 17, 18);

        chart
            .observe_history_item(&test_chart_item(
                99,
                "db",
                vec![test_chart_bar(&prior, 1.0, 2.0, 0.0, 1.5)],
            ))
            .expect("unrelated chart id ignored");
        chart
            .observe_history_item(&json!({ "e": "account", "d": {} }))
            .expect("interleaved account item ignored by chart parser");
        chart
            .observe_history_item(&test_chart_item(
                17,
                "db",
                vec![
                    test_chart_bar(&prior, 1.0, 2.0, 0.0, 1.5),
                    test_chart_bar(&at_cutoff, 2.0, 3.0, 1.0, 2.5),
                ],
            ))
            .expect("historical chart data");
        assert_eq!(chart.closed_bars.len(), 1);
        assert_eq!(chart.closed_bars[0].ts_ns, cutoff_ns - 1_000_000_000);

        chart
            .observe_history_item(&json!({
                "e": "chart",
                "d": { "charts": [{ "id": 17, "eoh": true }] }
            }))
            .expect("explicit EOH");
        chart
            .validate_warmup(BarType::minute(1))
            .expect("valid history");
    }

    #[test]
    fn hosted_chart_requires_eoh_and_sorts_equal_or_out_of_order_history() {
        let start_ns = replay_start().timestamp_nanos_opt().unwrap();
        let prior = (replay_start() - chrono::Duration::seconds(1)).to_rfc3339();
        let mut no_eoh = HostedReplayChart::new(4, start_ns);
        ack_chart(&mut no_eoh, 17, 18);
        no_eoh
            .observe_history_item(&test_chart_item(
                17,
                "db",
                vec![test_chart_bar(&prior, 1.0, 2.0, 0.0, 1.5)],
            ))
            .expect("valid history packet");
        assert!(no_eoh.validate_warmup(BarType::minute(1)).is_err());

        let mut same_timestamp = HostedReplayChart::new(4, start_ns);
        ack_chart(&mut same_timestamp, 17, 18);
        same_timestamp
            .observe_history_item(&test_chart_item(
                17,
                "db",
                vec![
                    test_chart_bar(&prior, 1.0, 2.0, 0.0, 1.5),
                    test_chart_bar(&prior, 1.5, 2.5, 1.0, 2.0),
                ],
            ))
            .expect("range/volume history may share a source timestamp");
        assert_eq!(same_timestamp.closed_bars.len(), 2);

        let mut out_of_order = HostedReplayChart::new(4, start_ns);
        ack_chart(&mut out_of_order, 17, 18);
        out_of_order
            .observe_history_item(&test_chart_item(
                17,
                "db",
                vec![
                    test_chart_bar("2026-01-02T09:59:58Z", 1.0, 2.0, 0.0, 1.5),
                    test_chart_bar(&prior, 1.5, 2.5, 1.0, 2.0),
                    test_chart_bar("2026-01-02T09:59:57Z", 2.0, 3.0, 1.5, 2.5),
                ],
            ))
            .expect("provider history chunks may arrive out of order");
        out_of_order.end_of_history = true;
        out_of_order
            .validate_warmup(BarType::minute(1))
            .expect("warmup is stably sorted before installation");
        let timestamps = out_of_order
            .closed_bars
            .iter()
            .map(|bar| bar.ts_ns)
            .collect::<Vec<_>>();
        assert_eq!(timestamps.len(), 3);
        assert!(timestamps.windows(2).all(|pair| pair[0] <= pair[1]));
    }

    #[test]
    fn hosted_chart_reads_one_tick_raw_tick_history() {
        let cutoff = replay_start();
        let cutoff_ns = cutoff.timestamp_nanos_opt().unwrap();
        let base_ms = cutoff_ns / 1_000_000 - 10;
        let mut chart = HostedReplayChart::new(4, cutoff_ns);
        ack_chart(&mut chart, 17, 18);
        chart
            .observe_history_item(&json!({
                "e": "chart",
                "d": { "charts": [{
                    "id": 17,
                    "s": "db",
                    "bt": base_ms,
                    "bp": 4000,
                    "ts": 0.25,
                    "tks": [
                        {"t": 0, "p": 0, "s": 2.0},
                        {"t": 1, "p": 1, "s": 1.0},
                    ]
                }]}
            }))
            .expect("raw tick history");

        assert_eq!(chart.history_rows_seen, 2);
        assert_eq!(chart.closed_bars.len(), 2);
        assert_eq!(chart.closed_bars[0].close, 1000.0);
        assert_eq!(chart.closed_bars[0].open, chart.closed_bars[0].close);
        assert_eq!(chart.closed_bars[0].volume, Some(2.0));
        assert_eq!(chart.closed_bars[1].close, 1000.25);
    }

    #[test]
    fn hosted_chart_boundary_bar_is_capped_at_start_and_range_timestamp_ambiguity_drops_it() {
        let cutoff = replay_start();
        let cutoff_ns = cutoff.timestamp_nanos_opt().unwrap();
        let prior = (cutoff - chrono::Duration::seconds(1)).to_rfc3339();
        let after = (cutoff + chrono::Duration::seconds(1)).to_rfc3339();
        let mut chart = HostedReplayChart::new(4, cutoff_ns);
        ack_chart(&mut chart, 17, 18);
        chart
            .observe_history_item(&test_chart_item(
                17,
                "db",
                vec![test_chart_bar(&prior, 1.0, 2.0, 0.0, 1.5)],
            ))
            .expect("history");
        chart
            .observe_history_item(&test_chart_item(
                17,
                "s",
                vec![
                    test_chart_bar(&cutoff.to_rfc3339(), 1.5, 2.0, 1.0, 1.8),
                    test_chart_bar(&after, 1.8, 3.0, 1.5, 2.5),
                ],
            ))
            .expect("boundary bar");
        chart
            .observe_history_item(&json!({
                "e": "chart",
                "d": { "charts": [{ "id": 17, "eoh": true }] }
            }))
            .expect("EOH");
        chart
            .validate_warmup(BarType::minute(1))
            .expect("minute warmup");
        assert_eq!(chart.boundary_forming.as_ref().unwrap().ts_ns, cutoff_ns);

        let mut ambiguous = HostedReplayChart::new(4, cutoff_ns);
        ack_chart(&mut ambiguous, 17, 18);
        ambiguous.closed_bars.push(Bar {
            ts_ns: cutoff_ns - 1,
            open: 1.0,
            high: 2.0,
            low: 0.0,
            close: 1.5,
            volume: Some(1.0),
        });
        ambiguous.boundary_forming = Some(ambiguous.closed_bars[0].clone());
        ambiguous.end_of_history = true;
        ambiguous
            .validate_warmup(BarType::range(1))
            .expect("closed warmup stays valid when only the boundary bar is ambiguous");
        assert!(
            ambiguous.boundary_forming.is_none(),
            "a boundary bar sharing the last closed timestamp must be dropped"
        );
    }

    #[test]
    fn hosted_live_chart_ignores_history_id_and_advances_realtime_id_in_order() {
        let cutoff = replay_start();
        let cutoff_ns = cutoff.timestamp_nanos_opt().unwrap();
        let prior = (cutoff - chrono::Duration::seconds(1)).to_rfc3339();
        let current = cutoff.to_rfc3339();
        let next = (cutoff + chrono::Duration::seconds(1)).to_rfc3339();
        let mut chart = HostedReplayChart::new(4, cutoff_ns);
        ack_chart(&mut chart, 17, 18);
        chart.end_of_history = true;
        chart
            .closed_bars
            .push(parse_bar(&test_chart_bar(&prior, 1.0, 2.0, 0.0, 1.5)).unwrap());
        let mut series = LiveSeries::new();
        series
            .push_replay_closed_bar_capped(&chart.closed_bars[0], ENGINE_MARKET_BAR_LIMIT)
            .unwrap();
        let mut live_bars = 0;

        let history_id =
            test_chart_item(17, "", vec![test_chart_bar(&current, 1.5, 2.0, 1.0, 1.8)]);
        assert!(
            apply_hosted_replay_chart_item(
                &history_id,
                &chart,
                &mut series,
                &mut live_bars,
                BarType::minute(1)
            )
            .unwrap()
            .is_none()
        );

        let first = test_chart_item(18, "", vec![test_chart_bar(&current, 1.5, 2.0, 1.0, 1.8)]);
        assert!(
            apply_hosted_replay_chart_item(
                &first,
                &chart,
                &mut series,
                &mut live_bars,
                BarType::minute(1)
            )
            .unwrap()
            .is_some()
        );
        let second = test_chart_item(18, "", vec![test_chart_bar(&next, 1.8, 3.0, 1.5, 2.5)]);
        assert!(
            apply_hosted_replay_chart_item(
                &second,
                &chart,
                &mut series,
                &mut live_bars,
                BarType::minute(1)
            )
            .unwrap()
            .is_some()
        );
        assert_eq!(live_bars, 1);
        assert_eq!(series.closed_bars.last().unwrap().ts_ns, cutoff_ns);
        assert_eq!(
            series.forming_bar.as_ref().unwrap().ts_ns,
            cutoff_ns + 1_000_000_000
        );
    }

    #[test]
    fn session_sync_account_binding_requires_one_account() {
        let response = json!({
            "d": { "accounts": [{ "id": 90001, "userId": 7, "name": "Replay session account" }] }
        });
        let entities = extract_entity_envelopes(&response);
        let accounts = hosted_replay_session_accounts(&entities, 7).unwrap();
        assert_eq!(accounts.len(), 1);
        assert_eq!(accounts[0].id, 90001);
        assert_eq!(accounts[0].name, "Replay session account");

        let zero = json!({ "d": { "accounts": [] } });
        assert!(hosted_replay_session_accounts(&extract_entity_envelopes(&zero), 7).is_err());

        let multiple = json!({ "d": { "accounts": [
            { "id": 1, "userId": 7, "name": "Replay one" },
            { "id": 2, "userId": 7, "name": "Replay two" }
        ] } });
        assert!(hosted_replay_session_accounts(&extract_entity_envelopes(&multiple), 7).is_err());

        let wrong_user = json!({ "d": { "accounts": [
            { "id": 1, "userId": 8, "name": "Replay owned by someone else" }
        ] } });
        assert!(hosted_replay_session_accounts(&extract_entity_envelopes(&wrong_user), 7).is_err());
    }

    #[test]
    fn quote_stream_parser_emits_trade_ticks_and_keeps_quote_state() {
        let start = DateTime::parse_from_rfc3339("2026-10-01T14:30:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let item = json!({
            "e": "md",
            "d": { "quotes": [{
                "contractId": 42,
                "timestamp": "2026-10-01T14:30:01.123Z",
                "entries": {
                    "Bid": { "price": 100.0, "size": 5.0 },
                    "Offer": { "price": 100.25, "size": 4.0 },
                    "Trade": { "price": 100.25, "size": 2.0 }
                }
            }] }
        });
        let mut state = HostedQuoteState::default();
        let mut diagnostics = HostedReplayQuoteDiagnostics::default();
        let ticks = parse_hosted_quote_ticks(&item, 42, start, None, &mut state, &mut diagnostics)
            .unwrap()
            .unwrap();
        assert_eq!(ticks.len(), 1);
        assert_eq!(ticks[0].last, 100.25);
        assert_eq!(ticks[0].size, Some(2.0));
        assert_eq!(ticks[0].bid_price, Some(100.0));
        assert_eq!(ticks[0].ask_price, Some(100.25));
        assert_eq!(
            ticks[0].ts_ns,
            start.timestamp_nanos_opt().unwrap() + 1_123_000_000
        );
        assert_eq!(diagnostics.md_items, 1);
        assert_eq!(diagnostics.quote_rows, 1);
        assert_eq!(diagnostics.matching_contract_rows, 1);
        assert_eq!(diagnostics.trade_rows, 1);
        assert_eq!(diagnostics.valid_trade_ticks, 1);
    }

    #[test]
    fn quote_stream_diagnostics_separate_nonmatching_and_out_of_window_rows() {
        let start = DateTime::parse_from_rfc3339("2026-10-01T14:30:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let end = start + chrono::Duration::minutes(1);
        let item = json!({
            "e": "md",
            "d": { "quotes": [
                {
                    "contractId": 77,
                    "timestamp": "2026-10-01T14:30:01Z",
                    "entries": { "Trade": { "price": 100.0, "size": 1.0 } }
                },
                {
                    "contractId": 42,
                    "timestamp": "2026-10-01T14:29:59Z",
                    "entries": { "Trade": { "price": 100.0, "size": 1.0 } }
                },
                {
                    "contractId": 42,
                    "timestamp": "2026-10-01T14:30:01Z",
                    "entries": { "Bid": { "price": 99.75, "size": 1.0 } }
                }
            ] }
        });
        let mut state = HostedQuoteState::default();
        let mut diagnostics = HostedReplayQuoteDiagnostics::default();
        let ticks =
            parse_hosted_quote_ticks(&item, 42, start, Some(end), &mut state, &mut diagnostics)
                .unwrap()
                .unwrap();

        assert!(ticks.is_empty());
        assert_eq!(diagnostics.quote_rows, 3);
        assert_eq!(diagnostics.quote_rows_other_contract, 1);
        assert_eq!(diagnostics.matching_contract_rows, 2);
        assert_eq!(diagnostics.trade_rows, 1);
        assert_eq!(diagnostics.trade_rows_outside_window, 1);
        assert_eq!(diagnostics.valid_trade_ticks, 0);
    }

    #[test]
    fn hosted_clock_parser_reads_provider_clock_and_speed() {
        let item = json!({
            "e": "clock",
            "d": "{\"t\":\"2026-10-01T14:30:00.000Z\",\"s\":100}"
        });
        let (timestamp, speed) = parse_hosted_clock(&item).unwrap();
        assert_eq!(timestamp.to_rfc3339(), "2026-10-01T14:30:00+00:00");
        assert_eq!(speed.percent(), 100);
    }

    #[test]
    fn hosted_time_bars_form_and_close_incrementally() {
        let mut bars = HostedBarAggregator::new(BarType::minute(1), 0.25);
        let (closed, forming) = bars.push_tick(60_000_000_000, 100.0, 1.0).unwrap();
        assert!(closed.is_none());
        assert_eq!(forming.unwrap().open, 100.0);
        let (closed, forming) = bars.push_tick(61_000_000_000, 102.0, 2.0).unwrap();
        assert!(closed.is_none());
        assert_eq!(forming.unwrap().high, 102.0);
        let (closed, forming) = bars.push_tick(120_000_000_000, 103.0, 1.0).unwrap();
        assert_eq!(closed.unwrap().close, 102.0);
        assert_eq!(forming.unwrap().open, 103.0);
    }

    #[test]
    fn hosted_range_threshold_uses_contract_ticks_and_closes_on_exact_boundary() {
        let mut one_range = HostedBarAggregator::new(BarType::range(1), 0.25);
        assert_eq!(one_range.range_threshold, 0.25);

        let (_, forming) = one_range.push_tick(1, 100.0, 1.0).unwrap();
        assert!(forming.is_some());
        let (closed, forming) = one_range.push_tick(2, 100.249_999, 1.0).unwrap();
        assert!(closed.is_none());
        assert!(forming.is_some());

        let (closed, forming) = one_range.push_tick(3, 100.25, 1.0).unwrap();
        assert_eq!(closed.unwrap().close, 100.25);
        assert!(forming.is_none());
    }

    #[test]
    fn hosted_ten_range_threshold_converts_ticks_to_price_distance() {
        let mut ten_range = HostedBarAggregator::new(BarType::range(10), 0.25);
        assert_eq!(ten_range.range_threshold, 2.5);

        let (_, _) = ten_range.push_tick(1, 100.0, 1.0).unwrap();
        let (closed, _) = ten_range.push_tick(2, 102.5, 1.0).unwrap();
        assert_eq!(closed.unwrap().close, 102.5);
    }

    #[test]
    fn hosted_decimal_tick_range_closes_on_exact_boundary() {
        let mut three_range = HostedBarAggregator::new(BarType::range(3), 0.1);
        assert_eq!(three_range.range_threshold, 0.30000000000000004);

        let (_, forming) = three_range.push_tick(1, 100.0, 1.0).unwrap();
        assert!(forming.is_some());

        let (closed, forming) = three_range.push_tick(2, 100.3, 1.0).unwrap();
        assert_eq!(closed.unwrap().close, 100.3);
        assert!(forming.is_none());
    }
}
