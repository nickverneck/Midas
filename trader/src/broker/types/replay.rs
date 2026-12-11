use super::{Bar, BarType, CandleMode};
use anyhow::{Context, Result};
use chrono::{DateTime, Datelike, NaiveTime, Utc};
use chrono_tz::Tz;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
#[cfg(feature = "replay")]
use std::sync::{
    OnceLock,
    atomic::{AtomicU64, Ordering},
};

/// A recurring local-time weekday window used to restrict new replay entries.
/// Market bars remain available outside the window so indicator history and
/// protective exits see the full price path; `force_flat_at_end` optionally
/// closes any remaining position at the first bar outside the window. A window
/// whose start is later than its end crosses midnight.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReplayDailySessionWindow {
    pub timezone: String,
    pub start_local: NaiveTime,
    pub end_local: NaiveTime,
    /// Close any open replay position once a bar falls outside this recurring
    /// entry window. This remains opt-in for compatibility with existing views.
    #[serde(default)]
    pub force_flat_at_end: bool,
}

#[cfg(test)]
mod replay_daily_session_window_tests {
    use super::ReplayDailySessionWindow;
    use chrono::{DateTime, NaiveTime};

    fn timestamp_ns(value: &str) -> i64 {
        DateTime::parse_from_rfc3339(value)
            .expect("RFC3339 timestamp")
            .timestamp_nanos_opt()
            .expect("nanosecond timestamp")
    }

    #[test]
    fn overnight_window_tracks_exchange_weekday_across_dst() {
        let window = ReplayDailySessionWindow {
            timezone: "America/New_York".to_string(),
            start_local: NaiveTime::from_hms_opt(18, 0, 0).expect("start time"),
            end_local: NaiveTime::from_hms_opt(3, 0, 0).expect("end time"),
            force_flat_at_end: false,
        };

        assert!(window.validate().is_ok());
        assert!(
            window
                .contains_timestamp(timestamp_ns("2026-03-08T22:30:00Z"))
                .unwrap()
        );
        assert!(
            window
                .contains_timestamp(timestamp_ns("2026-03-09T06:30:00Z"))
                .unwrap()
        );
        assert!(
            !window
                .contains_timestamp(timestamp_ns("2026-03-06T23:30:00Z"))
                .unwrap()
        );
        assert!(
            !window
                .contains_timestamp(timestamp_ns("2026-03-08T07:30:00Z"))
                .unwrap()
        );
    }
}

impl ReplayDailySessionWindow {
    pub fn validate(&self) -> Result<()> {
        Tz::from_str(self.timezone.trim())
            .with_context(|| format!("daily session timezone is invalid: {}", self.timezone))?;
        if self.start_local == self.end_local {
            anyhow::bail!(
                "daily session start {} must differ from end {}",
                self.start_local,
                self.end_local
            );
        }
        Ok(())
    }

    pub fn label(&self) -> String {
        format!(
            "{} {}-{} weekdays",
            self.timezone, self.start_local, self.end_local
        )
    }

    pub fn contains_timestamp(&self, ts_ns: i64) -> Result<bool> {
        if self.start_local == self.end_local {
            anyhow::bail!(
                "daily session start {} must differ from end {}",
                self.start_local,
                self.end_local
            );
        }
        let timezone = Tz::from_str(self.timezone.trim())
            .with_context(|| format!("daily session timezone is invalid: {}", self.timezone))?;
        if ts_ns <= 0 {
            return Ok(false);
        }
        let local = DateTime::<Utc>::from_timestamp_nanos(ts_ns).with_timezone(&timezone);
        let time = local.time();
        let inside = if self.start_local < self.end_local {
            time >= self.start_local && time < self.end_local
        } else {
            time >= self.start_local || time < self.end_local
        };
        if !inside {
            return Ok(false);
        }

        // Attribute an overnight window to the futures trading date on which
        // it closes: Sunday evening belongs to Monday and Friday evening to
        // Saturday (therefore filtered out). This follows the exchange's
        // weekday calendar while the named timezone handles DST transitions.
        let trading_date = if self.start_local > self.end_local && time >= self.start_local {
            local
                .date_naive()
                .succ_opt()
                .context("advance overnight trading date")?
        } else {
            local.date_naive()
        };
        let trading_weekday = trading_date.weekday();
        Ok(!matches!(
            trading_weekday,
            chrono::Weekday::Sat | chrono::Weekday::Sun
        ))
    }

    pub fn should_force_flat(&self, ts_ns: i64) -> Result<bool> {
        Ok(self.force_flat_at_end && !self.contains_timestamp(ts_ns)?)
    }
}

/// Describes how the retained market-bar history changed in one market
/// update. Strategy evaluators use this hint to keep the normal append path
/// constant-time while still rebuilding after a snapshot or correction.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum MarketHistoryUpdate {
    #[default]
    Snapshot,
    Append,
    Correction,
    Unchanged,
}

#[cfg(feature = "replay")]
static NEXT_REPLAY_DOWNLOAD_OPERATION_ID: OnceLock<AtomicU64> = OnceLock::new();

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReplayEngineMode {
    /// Original async bar loop retained during the deterministic-engine migration.
    #[default]
    Legacy,
    /// Market-time ordering is owned by the deterministic virtual event queue.
    Deterministic,
}

impl ReplayEngineMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Legacy => "Legacy compatibility",
            Self::Deterministic => "Deterministic virtual time",
        }
    }
}

/// Selects how native strategy indicators are evaluated during replay.
///
/// `Legacy` retains the original batch calculation for compatibility and
/// result baselines. `Streaming` carries recursive indicator state between
/// bars, reducing EMA/Heikin-Ashi work from a full-history rebuild per bar to
/// constant-time updates after the initial warmup.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReplayEvaluatorMode {
    #[default]
    Legacy,
    Streaming,
}

impl ReplayEvaluatorMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Legacy => "Legacy batch indicators",
            Self::Streaming => "Streaming indicators",
        }
    }

    pub fn config_label(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::Streaming => "streaming",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "legacy" | "batch" | "legacy_batch" => Ok(Self::Legacy),
            "streaming" | "incremental" => Ok(Self::Streaming),
            other => Err(format!(
                "unknown replay evaluator mode `{other}`; choose legacy or streaming"
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReplayWindowSnapshot {
    pub preset: String,
    pub input_timezone: String,
    #[serde(default)]
    pub entry_session: Option<ReplayDailySessionWindow>,
    pub warmup_start: DateTime<Utc>,
    pub evaluation_start: DateTime<Utc>,
    pub evaluation_end: DateTime<Utc>,
    pub warmup_rows: usize,
    pub evaluation_rows_total: usize,
    pub evaluation_rows_processed: usize,
}

impl ReplayWindowSnapshot {
    pub fn local_range_label(&self) -> String {
        let timezone = self.input_timezone.parse::<Tz>().unwrap_or(chrono_tz::UTC);
        format!(
            "{} to {}",
            self.evaluation_start
                .with_timezone(&timezone)
                .format("%Y-%m-%d %H:%M:%S %Z"),
            self.evaluation_end
                .with_timezone(&timezone)
                .format("%Y-%m-%d %H:%M:%S %Z")
        )
    }

    pub fn evaluation_rows_remaining(&self) -> usize {
        self.evaluation_rows_total
            .saturating_sub(self.evaluation_rows_processed)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ReplayDownloadOperationId(pub u64);

impl ReplayDownloadOperationId {
    #[cfg(feature = "replay")]
    pub fn next() -> Self {
        let counter = NEXT_REPLAY_DOWNLOAD_OPERATION_ID.get_or_init(|| {
            let epoch_nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos() as u64)
                .unwrap_or(1);
            let process_seed = u64::from(std::process::id()).rotate_left(32);
            AtomicU64::new((epoch_nanos ^ process_seed).max(1))
        });
        Self(counter.fetch_add(1, Ordering::Relaxed))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayDownloadCacheTarget {
    pub dataset_dir: PathBuf,
    pub manifest_path: PathBuf,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum ReplaySpeed {
    Realtime,
    X2,
    X5,
    X10,
    X25,
}

/// NinjaTrader's hosted Market Replay speed in provider percent units.
/// This is intentionally distinct from [`ReplaySpeed`], which controls the
/// local clock for Cached Replay. The provider accepts 0–400, where 0 pauses.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(transparent)]
pub struct NinjaTraderReplaySpeed(u16);

impl NinjaTraderReplaySpeed {
    pub const MIN: u16 = 0;
    pub const MAX: u16 = 400;

    pub fn new(percent: u16) -> Result<Self, String> {
        (percent <= Self::MAX)
            .then_some(Self(percent))
            .ok_or_else(|| {
                format!(
                    "NinjaTrader replay speed must be between 0 and {}",
                    Self::MAX
                )
            })
    }

    pub const fn percent(self) -> u16 {
        self.0
    }
}

impl Default for NinjaTraderReplaySpeed {
    fn default() -> Self {
        Self(100)
    }
}

impl ReplaySpeed {
    pub fn label(self) -> &'static str {
        match self {
            Self::Realtime => "Realtime",
            Self::X2 => "2x",
            Self::X5 => "5x",
            Self::X10 => "10x",
            Self::X25 => "25x",
        }
    }

    #[cfg(feature = "replay")]
    pub fn multiplier(self) -> f64 {
        match self {
            Self::Realtime => 1.0,
            Self::X2 => 2.0,
            Self::X5 => 5.0,
            Self::X10 => 10.0,
            Self::X25 => 25.0,
        }
    }

    pub fn faster(self) -> Self {
        match self {
            Self::Realtime => Self::X2,
            Self::X2 => Self::X5,
            Self::X5 => Self::X10,
            Self::X10 => Self::X25,
            Self::X25 => Self::X25,
        }
    }

    pub fn slower(self) -> Self {
        match self {
            Self::Realtime => Self::Realtime,
            Self::X2 => Self::Realtime,
            Self::X5 => Self::X2,
            Self::X10 => Self::X5,
            Self::X25 => Self::X10,
        }
    }
}

impl Default for ReplaySpeed {
    fn default() -> Self {
        Self::Realtime
    }
}

pub const REPLAY_EXECUTION_LEDGER_SCHEMA_VERSION: u32 = 3;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct ReplayMarketTick {
    pub ts_ns: i64,
    pub last: f64,
    pub size: Option<f64>,
    pub bid_price: Option<f64>,
    pub bid_size: Option<f64>,
    pub ask_price: Option<f64>,
    pub ask_size: Option<f64>,
}

/// Structured per-bar strategy diagnostics captured by an opt-in replay run.
///
/// This is intentionally a broker-independent value type so replay result
/// writers and analytics consumers can inspect strategy decisions without
/// parsing the human-oriented debug log. Live sessions never append rows.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ReplaySignalDiagnostic {
    pub bar_timestamp_ns: i64,
    pub bar_open: f64,
    pub bar_high: f64,
    pub bar_low: f64,
    pub bar_close: f64,
    pub bar_index: Option<usize>,
    pub bar_count: usize,
    pub strategy: String,
    pub execution_path: String,
    pub signal_timing: String,
    pub signal_delay_bars: usize,
    pub signal: String,
    pub raw_signal: String,
    pub effective_signal: String,
    pub raw_buy_signal: bool,
    pub raw_sell_signal: bool,
    pub effective_buy_signal: bool,
    pub effective_sell_signal: bool,
    pub current_position_qty: i32,
    pub effective_position_qty: i32,
    pub target_qty: Option<i32>,
    pub decision: String,
    pub gate_reason: String,
    pub order_action: Option<String>,
    pub order_qty: Option<i32>,
    pub indicator_name: String,
    pub previous_fast_indicator: Option<f64>,
    pub previous_slow_indicator: Option<f64>,
    pub fast_indicator: Option<f64>,
    pub slow_indicator: Option<f64>,
    pub auxiliary_name: Option<String>,
    pub auxiliary_value: Option<f64>,
    pub hold_reason: Option<String>,
    pub strategy_detail: String,
    pub fingerprint: Option<u64>,
}

/// One visible price level in a Level 2 replay snapshot.
///
/// The replay engine treats `size` as the quantity available to the simulated
/// taker at this price.  It is deliberately a small value type so DOM files
/// can be normalized before they enter the deterministic broker queue.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct ReplayDomLevel {
    pub price: f64,
    pub size: f64,
}

/// A full (not delta) order-book snapshot at a market timestamp.
///
/// Bids are expected in descending price order and asks in ascending price
/// order.  Replay loading normalizes these arrays, so callers constructing a
/// snapshot directly do not need to sort them first.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ReplayMarketDom {
    #[serde(alias = "timestamp_ns")]
    pub ts_ns: i64,
    #[serde(default)]
    pub bids: Vec<ReplayDomLevel>,
    #[serde(default)]
    pub asks: Vec<ReplayDomLevel>,
}

/// Immutable market frame prepared once for a replay sweep.
///
/// The bar and its execution/DOM updates are shared between sweep children;
/// each child still owns its mutable broker, strategy, and ledger state.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayBarFrame {
    pub bar: Bar,
    pub ticks: Arc<[ReplayMarketTick]>,
    pub dom_updates: Arc<[ReplayMarketDom]>,
}

/// Immutable frame set shared by `batch_cpu` replay-sweep candidates.
///
/// `bar_type` and `candle_mode` are retained as a guard against accidentally
/// attaching frames prepared for a different market shape to a child.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayFrameSet {
    pub bar_type: BarType,
    pub candle_mode: CandleMode,
    pub bars: Arc<[Bar]>,
    pub frames: Arc<[ReplayBarFrame]>,
}

impl ReplayFrameSet {
    pub fn matches(&self, bar_type: BarType, candle_mode: CandleMode) -> bool {
        self.bar_type == bar_type && self.candle_mode == candle_mode
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReplayFillModel {
    #[default]
    LegacyReferencePrice,
    RawBarOpen,
    TickBidAsk,
    /// Consume visible Level 2 book levels at exchange arrival time.
    Dom,
}

impl ReplayFillModel {
    pub fn label(self) -> &'static str {
        match self {
            Self::LegacyReferencePrice => "legacy reference price",
            Self::RawBarOpen => "raw next-bar open",
            Self::TickBidAsk => "tick trade/bid/ask",
            Self::Dom => "Level 2 DOM",
        }
    }

    pub fn config_label(self) -> &'static str {
        match self {
            Self::LegacyReferencePrice => "legacy_reference_price",
            Self::RawBarOpen => "raw_bar_open",
            Self::TickBidAsk => "tick_bid_ask",
            Self::Dom => "dom",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReplayExecutionPrecision {
    #[default]
    BarApproximate,
    TickExact,
    QuoteExact,
    DomAssisted,
}

impl ReplayExecutionPrecision {
    pub fn label(self) -> &'static str {
        match self {
            Self::BarApproximate => "bar approximate",
            Self::TickExact => "tick exact",
            Self::QuoteExact => "quote exact",
            Self::DomAssisted => "DOM assisted",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReplayLatencyModel {
    #[default]
    IgnoredLegacy,
    Fixed,
    ObservedMean,
    ObservedP95,
    ObservedP99,
    SeededObserved,
}

impl ReplayLatencyModel {
    pub fn label(self) -> &'static str {
        match self {
            Self::IgnoredLegacy => "ignored in Legacy",
            Self::Fixed => "fixed",
            Self::ObservedMean => "observed mean",
            Self::ObservedP95 => "observed p95",
            Self::ObservedP99 => "observed p99",
            Self::SeededObserved => "seeded observed sample",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReplayLatencyConfig {
    pub model: ReplayLatencyModel,
    pub fixed_latency_ms: u64,
    pub observed_samples_ms: Vec<u64>,
    pub seed: u64,
}

impl Default for ReplayLatencyConfig {
    fn default() -> Self {
        Self {
            model: ReplayLatencyModel::Fixed,
            fixed_latency_ms: 0,
            observed_samples_ms: Vec::new(),
            seed: 1,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReplayBarProtectionPolicy {
    /// When OHLC reaches both bracket legs, assume the adverse stop happened first.
    #[default]
    Conservative,
    /// When OHLC reaches both bracket legs, assume the profit target happened first.
    Optimistic,
    /// Select the reachable leg nearest the raw bar open; ties choose the stop.
    NearestOpen,
}

impl ReplayBarProtectionPolicy {
    pub fn label(self) -> &'static str {
        match self {
            Self::Conservative => "conservative stop-first",
            Self::Optimistic => "optimistic target-first",
            Self::NearestOpen => "nearest raw open",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReplayFillPriceSource {
    #[default]
    LegacyReferencePrice,
    RawBarOpen,
    RawBarOhlc,
    TickTradeFallback,
    TickBidAsk,
    DomVisibleLevels,
    DomTopOfBook,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ReplayExecutionFill {
    pub sequence: u64,
    pub lifecycle_sequence: Option<u64>,
    pub fill_id: i64,
    pub order_id: i64,
    pub order_strategy_id: Option<i64>,
    pub protection_order_id: Option<i64>,
    pub account_id: i64,
    pub contract_id: i64,
    pub contract_name: String,
    pub side: String,
    pub quantity: f64,
    pub price: f64,
    pub signal_timestamp_ns: Option<i64>,
    pub submission_timestamp_ns: Option<i64>,
    pub exchange_arrival_timestamp_ns: Option<i64>,
    pub acknowledgement_timestamp_ns: Option<i64>,
    pub fill_timestamp_ns: i64,
    pub fill_price_source: ReplayFillPriceSource,
    #[serde(default)]
    pub execution_precision: ReplayExecutionPrecision,
    pub exit_reason: Option<String>,
    pub latency_ms: u64,
    pub tick_size: Option<f64>,
    pub value_per_point: Option<f64>,
    pub gross_realized_pnl_delta: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ReplayExecutionLedgerSnapshot {
    pub schema_version: u32,
    pub fee_neutral: bool,
    pub engine_mode: ReplayEngineMode,
    pub fill_model: ReplayFillModel,
    pub latency_model: ReplayLatencyModel,
    pub fixed_latency_ms: u64,
    pub latency_seed: Option<u64>,
    pub observed_latency_sample_count: usize,
    pub bar_protection_policy: ReplayBarProtectionPolicy,
    pub signal_source: String,
    pub gross_realized_pnl: f64,
    pub fills: Vec<ReplayExecutionFill>,
}

impl Default for ReplayExecutionLedgerSnapshot {
    fn default() -> Self {
        Self {
            schema_version: REPLAY_EXECUTION_LEDGER_SCHEMA_VERSION,
            fee_neutral: true,
            engine_mode: ReplayEngineMode::Legacy,
            fill_model: ReplayFillModel::LegacyReferencePrice,
            latency_model: ReplayLatencyModel::IgnoredLegacy,
            fixed_latency_ms: 0,
            latency_seed: None,
            observed_latency_sample_count: 0,
            bar_protection_policy: ReplayBarProtectionPolicy::NearestOpen,
            signal_source: String::new(),
            gross_realized_pnl: 0.0,
            fills: Vec::new(),
        }
    }
}

impl ReplayExecutionLedgerSnapshot {
    pub fn summary(&self) -> ReplayExecutionLedgerSummary {
        ReplayExecutionLedgerSummary {
            schema_version: self.schema_version,
            engine_mode: self.engine_mode,
            fill_model: self.fill_model,
            latency_model: self.latency_model,
            fixed_latency_ms: self.fixed_latency_ms,
            latency_seed: self.latency_seed,
            observed_latency_sample_count: self.observed_latency_sample_count,
            bar_protection_policy: self.bar_protection_policy,
            signal_source: self.signal_source.clone(),
            fill_count: self.fills.len(),
            gross_realized_pnl: self.gross_realized_pnl,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ReplayExecutionLedgerSummary {
    pub schema_version: u32,
    pub engine_mode: ReplayEngineMode,
    pub fill_model: ReplayFillModel,
    pub latency_model: ReplayLatencyModel,
    pub fixed_latency_ms: u64,
    pub latency_seed: Option<u64>,
    pub observed_latency_sample_count: usize,
    pub bar_protection_policy: ReplayBarProtectionPolicy,
    pub signal_source: String,
    pub fill_count: usize,
    pub gross_realized_pnl: f64,
}

impl Default for ReplayExecutionLedgerSummary {
    fn default() -> Self {
        ReplayExecutionLedgerSnapshot::default().summary()
    }
}
