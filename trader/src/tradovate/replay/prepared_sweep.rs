//! Prepared, replay-only EMA sweep evaluation.
//!
//! This module deliberately does not participate in live execution.  It owns
//! the immutable indicator/protection preparation shared by a `prepared_cpu`
//! sweep and a small deterministic candidate evaluator for cached server bars.
//! Unsupported candidates are routed to the existing service simulator by the
//! sweep runner.

use super::ReplayState;
use super::sweep::ReplaySweepChildSpec;
use crate::broker::{
    Bar, CandleMode, REPLAY_EXECUTION_LEDGER_SCHEMA_VERSION, ReplayBarProtectionPolicy,
    ReplayEngineMode, ReplayExecutionFill, ReplayExecutionLedgerSnapshot, ReplayExecutionPrecision,
    ReplayFillModel, ReplayFillPriceSource, ReplayFrameSet, ReplayLatencyModel,
    ReplaySignalDiagnostic, transform_bars_for_candle_mode,
};
use crate::config::AppConfig;
use crate::strategies::adx::adx_series;
use crate::strategies::ema_cross::{EmaCrossConfig, EmaCrossExecutionState};
use crate::strategies::ema_crossover_gate::{
    EmaCrossoverGateConfig, EmaCrossoverGateEvaluation, filter_position_entry_signals,
};
use crate::strategies::hma_cross::{hma_series_incremental, hma_warmup_bars};
use crate::strategies::markov_orientation_gate::{
    MarkovOrientationDecision, ReplayMarkovOrientationGate,
};
use crate::strategy::{NativeExecutionPath, NativeReversalMode, NativeSignalTiming, StrategyKind};
use anyhow::{Context, Result, bail};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};

const EPSILON: f64 = 1e-9;

#[derive(Debug, Clone)]
pub(crate) struct PreparedEmaSweepInputs {
    pub(crate) frames: Arc<ReplayFrameSet>,
    pub(crate) replay: Arc<ReplayState>,
    /// The service-backed view exposes warmup bars to the replay market
    /// worker, but it starts the strategy's retained market series at the
    /// evaluation boundary.  Keep the raw/frame index so prepared EMA
    /// traces can use the same boundary without copying the frame set.
    pub(crate) signal_start: usize,
    pub(crate) signal_bars: Arc<[Bar]>,
    regime_contexts: Arc<[super::regime_context::MinuteRegimeContext]>,
    traces: Arc<BTreeMap<(usize, usize), Arc<EmaCrossTrace>>>,
    hma_traces: Arc<BTreeMap<(usize, usize), Arc<EmaCrossTrace>>>,
    ema_gate_traces: Arc<BTreeMap<(usize, usize), Arc<EmaCrossTrace>>>,
    adx_series: Arc<BTreeMap<usize, Arc<[f64]>>>,
    pub(crate) protection: Arc<BarProtectionIndex>,
}

#[derive(Debug, Clone)]
struct EmaCrossTrace {
    fast_length: usize,
    slow_length: usize,
    previous_fast: Arc<[f64]>,
    previous_slow: Arc<[f64]>,
    fast: Arc<[f64]>,
    slow: Arc<[f64]>,
    raw_buy: Arc<[bool]>,
    raw_sell: Arc<[bool]>,
}

fn directional_gate_config(
    strategy: &crate::strategy::ExecutionStrategyConfig,
) -> Option<&EmaCrossoverGateConfig> {
    match strategy.native_strategy {
        crate::strategy::NativeStrategyKind::EmaCross => Some(&strategy.native_ema.direction_gate),
        crate::strategy::NativeStrategyKind::HmaCross => {
            Some(&strategy.native_hma_cross.direction_gate)
        }
        crate::strategy::NativeStrategyKind::VolumeAdaptiveEmaCross => {
            Some(&strategy.native_volume_ema_cross.ema_cross.direction_gate)
        }
        crate::strategy::NativeStrategyKind::VolumeAdaptiveHmaCross => {
            Some(&strategy.native_volume_hma_cross.hma_cross.direction_gate)
        }
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProtectionSide {
    Long,
    Short,
}

impl ProtectionSide {
    fn from_qty(qty: i32) -> Option<Self> {
        match qty.signum() {
            1 => Some(Self::Long),
            -1 => Some(Self::Short),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProtectionReason {
    TakeProfit,
    StopLoss,
}

impl ProtectionReason {
    fn label(self) -> &'static str {
        match self {
            Self::TakeProfit => "take_profit",
            Self::StopLoss => "stop_loss",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ProtectionHit {
    index: usize,
    reason: ProtectionReason,
    price: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ProtectionQueryKey {
    entry_index: usize,
    side: ProtectionSideKey,
    take_profit_bits: u64,
    stop_loss_bits: u64,
    policy: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ProtectionSideKey {
    Long,
    Short,
}

impl From<ProtectionSide> for ProtectionSideKey {
    fn from(value: ProtectionSide) -> Self {
        match value {
            ProtectionSide::Long => Self::Long,
            ProtectionSide::Short => Self::Short,
        }
    }
}

fn protection_policy_key(policy: ReplayBarProtectionPolicy) -> u8 {
    match policy {
        ReplayBarProtectionPolicy::Conservative => 0,
        ReplayBarProtectionPolicy::Optimistic => 1,
        ReplayBarProtectionPolicy::NearestOpen => 2,
    }
}

#[derive(Debug, Clone)]
pub(crate) struct BarProtectionIndex {
    opens: Arc<[f64]>,
    highs: Arc<[f64]>,
    lows: Arc<[f64]>,
    max_tree: Arc<[f64]>,
    min_tree: Arc<[f64]>,
    tree_base: usize,
    cache: Arc<Mutex<HashMap<ProtectionQueryKey, Option<ProtectionHit>>>>,
}

impl BarProtectionIndex {
    fn new(bars: &[Bar]) -> Self {
        let opens = bars.iter().map(|bar| bar.open).collect::<Vec<_>>();
        let highs = bars.iter().map(|bar| bar.high).collect::<Vec<_>>();
        let lows = bars.iter().map(|bar| bar.low).collect::<Vec<_>>();
        let tree_base = bars.len().max(1).next_power_of_two();
        let mut max_tree = vec![f64::NEG_INFINITY; tree_base * 2];
        let mut min_tree = vec![f64::INFINITY; tree_base * 2];
        for (index, (&high, &low)) in highs.iter().zip(lows.iter()).enumerate() {
            max_tree[tree_base + index] = if high.is_finite() {
                high
            } else {
                f64::NEG_INFINITY
            };
            min_tree[tree_base + index] = if low.is_finite() { low } else { f64::INFINITY };
        }
        for index in (1..tree_base).rev() {
            max_tree[index] = max_tree[index * 2].max(max_tree[index * 2 + 1]);
            min_tree[index] = min_tree[index * 2].min(min_tree[index * 2 + 1]);
        }
        Self {
            opens: Arc::from(opens.into_boxed_slice()),
            highs: Arc::from(highs.into_boxed_slice()),
            lows: Arc::from(lows.into_boxed_slice()),
            max_tree: Arc::from(max_tree.into_boxed_slice()),
            min_tree: Arc::from(min_tree.into_boxed_slice()),
            tree_base,
            cache: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn first_fixed_hit(
        &self,
        entry_index: usize,
        side: ProtectionSide,
        take_profit_price: Option<f64>,
        stop_loss_price: Option<f64>,
        policy: ReplayBarProtectionPolicy,
    ) -> Option<ProtectionHit> {
        let key = ProtectionQueryKey {
            entry_index,
            side: side.into(),
            take_profit_bits: take_profit_price.map(f64::to_bits).unwrap_or_default(),
            stop_loss_bits: stop_loss_price.map(f64::to_bits).unwrap_or_default(),
            policy: protection_policy_key(policy),
        };
        if let Ok(cache) = self.cache.lock() {
            if let Some(hit) = cache.get(&key) {
                return *hit;
            }
        }

        let target_index = take_profit_price.and_then(|price| match side {
            ProtectionSide::Long => self.first_high_at_or_above(entry_index, price),
            ProtectionSide::Short => self.first_low_at_or_below(entry_index, price),
        });
        let stop_index = stop_loss_price.and_then(|price| match side {
            ProtectionSide::Long => self.first_low_at_or_below(entry_index, price),
            ProtectionSide::Short => self.first_high_at_or_above(entry_index, price),
        });
        let hit = choose_fixed_hit(
            policy,
            target_index.map(|index| (index, ProtectionReason::TakeProfit, take_profit_price)),
            stop_index.map(|index| (index, ProtectionReason::StopLoss, stop_loss_price)),
            &self.opens,
        );
        if let Ok(mut cache) = self.cache.lock() {
            cache.insert(key, hit);
        }
        hit
    }

    fn first_high_at_or_above(&self, from: usize, threshold: f64) -> Option<usize> {
        if !threshold.is_finite() || from >= self.highs.len() {
            return None;
        }
        first_tree_match(&self.max_tree, 1, 0, self.tree_base, from, threshold, true)
            .filter(|index| *index < self.highs.len())
    }

    fn first_low_at_or_below(&self, from: usize, threshold: f64) -> Option<usize> {
        if !threshold.is_finite() || from >= self.lows.len() {
            return None;
        }
        first_tree_match(&self.min_tree, 1, 0, self.tree_base, from, threshold, false)
            .filter(|index| *index < self.lows.len())
    }
}

fn first_tree_match(
    tree: &[f64],
    node: usize,
    left: usize,
    right: usize,
    from: usize,
    threshold: f64,
    is_max: bool,
) -> Option<usize> {
    if right <= from {
        return None;
    }
    let aggregate = tree.get(node).copied().unwrap_or(if is_max {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    });
    let matches = if is_max {
        aggregate >= threshold
    } else {
        aggregate <= threshold
    };
    if !matches {
        return None;
    }
    if right.saturating_sub(left) <= 1 {
        return Some(left);
    }
    let mid = left + (right - left) / 2;
    first_tree_match(tree, node * 2, left, mid, from, threshold, is_max)
        .or_else(|| first_tree_match(tree, node * 2 + 1, mid, right, from, threshold, is_max))
}

fn choose_fixed_hit(
    policy: ReplayBarProtectionPolicy,
    target: Option<(usize, ProtectionReason, Option<f64>)>,
    stop: Option<(usize, ProtectionReason, Option<f64>)>,
    opens: &[f64],
) -> Option<ProtectionHit> {
    let target =
        target.and_then(|(index, reason, price)| price.map(|price| (index, reason, price)));
    let stop = stop.and_then(|(index, reason, price)| price.map(|price| (index, reason, price)));
    match (target, stop) {
        (None, None) => None,
        (Some((index, reason, price)), None) | (None, Some((index, reason, price))) => {
            Some(ProtectionHit {
                index,
                reason,
                price,
            })
        }
        (Some(target), Some(stop)) if target.0 < stop.0 => Some(ProtectionHit {
            index: target.0,
            reason: target.1,
            price: target.2,
        }),
        (Some(target), Some(stop)) if stop.0 < target.0 => Some(ProtectionHit {
            index: stop.0,
            reason: stop.1,
            price: stop.2,
        }),
        (Some(target), Some(stop)) => {
            let index = target.0;
            let reason = match policy {
                ReplayBarProtectionPolicy::Conservative => ProtectionReason::StopLoss,
                ReplayBarProtectionPolicy::Optimistic => ProtectionReason::TakeProfit,
                ReplayBarProtectionPolicy::NearestOpen => {
                    let open = opens.get(index).copied().unwrap_or_default();
                    let target_distance = (open - target.2).abs();
                    let stop_distance = (open - stop.2).abs();
                    if target_distance + EPSILON < stop_distance {
                        ProtectionReason::TakeProfit
                    } else {
                        ProtectionReason::StopLoss
                    }
                }
            };
            let price = if reason == target.1 { target.2 } else { stop.2 };
            Some(ProtectionHit {
                index,
                reason,
                price,
            })
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PreparedSweepRun {
    pub(crate) ledger: ReplayExecutionLedgerSnapshot,
    pub(crate) diagnostics: Vec<ReplaySignalDiagnostic>,
    pub(crate) history_loaded: usize,
    pub(crate) evaluation_rows_total: usize,
    pub(crate) evaluation_rows_processed: usize,
}

pub(crate) fn prepare_ema_sweep_inputs(
    replay: Arc<ReplayState>,
    frames: Arc<ReplayFrameSet>,
    children: &[ReplaySweepChildSpec],
) -> Result<PreparedEmaSweepInputs> {
    if frames.bars.is_empty() {
        bail!("prepared replay sweep requires at least one server bar");
    }
    let mut periods = HashSet::new();
    for child in children {
        if child.resolved_strategy.kind == StrategyKind::Native
            && matches!(
                child.resolved_strategy.native_strategy,
                crate::strategy::NativeStrategyKind::EmaCross
                    | crate::strategy::NativeStrategyKind::VolumeAdaptiveEmaCross
            )
        {
            let (fast_length, slow_length) = if child.resolved_strategy.native_strategy
                == crate::strategy::NativeStrategyKind::VolumeAdaptiveEmaCross
            {
                (
                    child
                        .resolved_strategy
                        .native_volume_ema_cross
                        .ema_cross
                        .fast_length
                        .max(1),
                    child
                        .resolved_strategy
                        .native_volume_ema_cross
                        .ema_cross
                        .slow_length
                        .max(1),
                )
            } else {
                (
                    child.resolved_strategy.native_ema.fast_length.max(1),
                    child.resolved_strategy.native_ema.slow_length.max(1),
                )
            };
            periods.insert(fast_length);
            periods.insert(slow_length);
        }
    }
    for child in children {
        if child.resolved_strategy.kind == StrategyKind::Native
            && let Some(gate) = directional_gate_config(&child.resolved_strategy)
            && gate.enabled
        {
            periods.insert(gate.fast_length.max(1));
            periods.insert(gate.slow_length.max(1));
        }
    }
    let mut hma_periods = HashSet::new();
    for child in children {
        if child.resolved_strategy.kind == StrategyKind::Native
            && matches!(
                child.resolved_strategy.native_strategy,
                crate::strategy::NativeStrategyKind::HmaCross
                    | crate::strategy::NativeStrategyKind::VolumeAdaptiveHmaCross
            )
        {
            let (fast_length, slow_length) = if child.resolved_strategy.native_strategy
                == crate::strategy::NativeStrategyKind::VolumeAdaptiveHmaCross
            {
                (
                    child
                        .resolved_strategy
                        .native_volume_hma_cross
                        .hma_cross
                        .fast_length
                        .max(1),
                    child
                        .resolved_strategy
                        .native_volume_hma_cross
                        .hma_cross
                        .slow_length
                        .max(1),
                )
            } else {
                (
                    child.resolved_strategy.native_hma_cross.fast_length.max(1),
                    child.resolved_strategy.native_hma_cross.slow_length.max(1),
                )
            };
            hma_periods.insert(fast_length);
            hma_periods.insert(slow_length);
        }
    }
    let mut adx_periods = HashSet::new();
    for child in children {
        if child.resolved_strategy.kind != StrategyKind::Native {
            continue;
        }
        match child.resolved_strategy.native_strategy {
            crate::strategy::NativeStrategyKind::VolumeAdaptiveHmaCross
                if child
                    .resolved_strategy
                    .native_volume_hma_cross
                    .adaptive_gate
                    .is_adx_only_fast_path() =>
            {
                adx_periods.insert(
                    child
                        .resolved_strategy
                        .native_volume_hma_cross
                        .adaptive_gate
                        .adx_length
                        .max(1),
                );
            }
            crate::strategy::NativeStrategyKind::VolumeAdaptiveEmaCross
                if child
                    .resolved_strategy
                    .native_volume_ema_cross
                    .adaptive_gate
                    .is_adx_only_fast_path() =>
            {
                adx_periods.insert(
                    child
                        .resolved_strategy
                        .native_volume_ema_cross
                        .adaptive_gate
                        .adx_length
                        .max(1),
                );
            }
            _ => {}
        }
    }
    if periods.is_empty() && hma_periods.is_empty() {
        bail!("prepared replay sweep contains no native EMA or HMA candidates");
    }

    let signal_bars: Arc<[Bar]> = Arc::from(
        transform_bars_for_candle_mode(&frames.bars, frames.candle_mode).into_boxed_slice(),
    );
    let regime_contexts: Arc<[super::regime_context::MinuteRegimeContext]> = if children
        .iter()
        .any(|child| child.replay_regime_gate.enabled)
    {
        if !replay.has_cached_raw_tick_source() {
            bail!("ATR/ADX regime gate requires cached raw ticks from this replay dataset");
        }
        let contexts = super::regime_context::build_minute_regime_contexts(
            &replay.minute_bars_from_replay_source()?,
        );
        let evaluation_start_ns = replay
            .evaluation_start_ns()?
            .context("ATR/ADX regime gate requires a bounded evaluation start")?;
        for child in children
            .iter()
            .filter(|child| child.replay_regime_gate.enabled)
        {
            super::regime_context::validate_regime_warmup(
                &contexts,
                evaluation_start_ns,
                child.replay_regime_gate.gate,
            )?;
        }
        Arc::from(contexts.into_boxed_slice())
    } else {
        Arc::from([])
    };
    let signal_start = replay
        .evaluation_start_ns()
        .ok()
        .flatten()
        .map(|start_ns| frames.bars.partition_point(|bar| bar.ts_ns < start_ns))
        .unwrap_or(0);
    let mut ema_series: BTreeMap<usize, Arc<[f64]>> = BTreeMap::new();
    for period in periods {
        ema_series.insert(
            period,
            Arc::from(build_ema_series(&signal_bars, period, signal_start).into_boxed_slice()),
        );
    }
    let ema_series = Arc::new(ema_series);
    let mut traces = BTreeMap::new();
    let mut pairs = HashSet::new();
    for child in children {
        if child.resolved_strategy.kind == StrategyKind::Native
            && matches!(
                child.resolved_strategy.native_strategy,
                crate::strategy::NativeStrategyKind::EmaCross
                    | crate::strategy::NativeStrategyKind::VolumeAdaptiveEmaCross
            )
        {
            let (fast_length, slow_length) = if child.resolved_strategy.native_strategy
                == crate::strategy::NativeStrategyKind::VolumeAdaptiveEmaCross
            {
                (
                    child
                        .resolved_strategy
                        .native_volume_ema_cross
                        .ema_cross
                        .fast_length
                        .max(1),
                    child
                        .resolved_strategy
                        .native_volume_ema_cross
                        .ema_cross
                        .slow_length
                        .max(1),
                )
            } else {
                let config = &child.resolved_strategy.native_ema;
                (config.fast_length.max(1), config.slow_length.max(1))
            };
            pairs.insert((fast_length, slow_length));
        }
    }
    for (fast_length, slow_length) in pairs {
        let fast = ema_series
            .get(&fast_length)
            .context("prepared EMA fast series missing")?
            .clone();
        let slow = ema_series
            .get(&slow_length)
            .context("prepared EMA slow series missing")?
            .clone();
        traces.insert(
            (fast_length, slow_length),
            Arc::new(build_trace(
                fast_length,
                slow_length,
                fast,
                slow,
                signal_start,
                None,
            )),
        );
    }
    let mut gate_pairs = HashSet::new();
    for child in children {
        if child.resolved_strategy.kind == StrategyKind::Native
            && let Some(gate) = directional_gate_config(&child.resolved_strategy)
            && gate.enabled
        {
            gate_pairs.insert((gate.fast_length.max(1), gate.slow_length.max(1)));
        }
    }
    let mut ema_gate_traces = BTreeMap::new();
    for (fast_length, slow_length) in gate_pairs {
        let fast = ema_series
            .get(&fast_length)
            .context("prepared EMA directional-gate fast series missing")?
            .clone();
        let slow = ema_series
            .get(&slow_length)
            .context("prepared EMA directional-gate slow series missing")?
            .clone();
        ema_gate_traces.insert(
            (fast_length, slow_length),
            Arc::new(build_trace(
                fast_length,
                slow_length,
                fast,
                slow,
                signal_start,
                None,
            )),
        );
    }
    let mut hma_series: BTreeMap<usize, Arc<[f64]>> = BTreeMap::new();
    for period in hma_periods {
        let start = signal_start.min(signal_bars.len());
        let closes = signal_bars[start..]
            .iter()
            .map(|bar| bar.close)
            .collect::<Vec<_>>();
        let local = hma_series_incremental(&closes, period);
        let mut values = vec![f64::NAN; signal_bars.len()];
        values[start..].copy_from_slice(&local);
        hma_series.insert(period, Arc::from(values.into_boxed_slice()));
    }
    let hma_series = Arc::new(hma_series);
    let mut hma_traces = BTreeMap::new();
    let mut hma_pairs = HashSet::new();
    for child in children {
        if child.resolved_strategy.kind == StrategyKind::Native
            && matches!(
                child.resolved_strategy.native_strategy,
                crate::strategy::NativeStrategyKind::HmaCross
                    | crate::strategy::NativeStrategyKind::VolumeAdaptiveHmaCross
            )
        {
            let (fast_length, slow_length) = if child.resolved_strategy.native_strategy
                == crate::strategy::NativeStrategyKind::VolumeAdaptiveHmaCross
            {
                (
                    child
                        .resolved_strategy
                        .native_volume_hma_cross
                        .hma_cross
                        .fast_length
                        .max(1),
                    child
                        .resolved_strategy
                        .native_volume_hma_cross
                        .hma_cross
                        .slow_length
                        .max(1),
                )
            } else {
                (
                    child.resolved_strategy.native_hma_cross.fast_length.max(1),
                    child.resolved_strategy.native_hma_cross.slow_length.max(1),
                )
            };
            hma_pairs.insert((fast_length, slow_length));
        }
    }
    for (fast_length, slow_length) in hma_pairs {
        let fast = hma_series
            .get(&fast_length)
            .context("prepared HMA fast series missing")?
            .clone();
        let slow = hma_series
            .get(&slow_length)
            .context("prepared HMA slow series missing")?
            .clone();
        let warmup = hma_warmup_bars(fast_length.max(1))
            .max(hma_warmup_bars(slow_length.max(1)))
            .saturating_add(1);
        hma_traces.insert(
            (fast_length, slow_length),
            Arc::new(build_trace(
                fast_length,
                slow_length,
                fast,
                slow,
                signal_start,
                Some(warmup),
            )),
        );
    }
    // The service-backed replay strategy sees the capped market history, not
    // the complete source forever. ADX is therefore rebuilt from the current
    // retained window after a cap slide. Only crossover rows need a gate
    // value, so materialize those rolling-window endpoints instead of doing
    // an O(rows * retained_window) calculation for every bar.
    let gate_cross_indices = traces
        .values()
        .chain(hma_traces.values())
        .flat_map(|trace| {
            trace
                .raw_buy
                .iter()
                .zip(trace.raw_sell.iter())
                .enumerate()
                .filter_map(|(index, (&buy, &sell))| (buy || sell).then_some(index))
        })
        .collect::<HashSet<_>>();
    let mut prepared_adx_series = BTreeMap::new();
    for period in adx_periods {
        let mut values = vec![f64::NAN; signal_bars.len()];
        for index in &gate_cross_indices {
            let end = index.saturating_add(1).min(signal_bars.len());
            let start = end.saturating_sub(crate::tradovate::ENGINE_MARKET_BAR_LIMIT);
            values[*index] = adx_series(&signal_bars[start..end], period)
                .adx
                .last()
                .copied()
                .unwrap_or(f64::NAN);
        }
        prepared_adx_series.insert(period, Arc::from(values.into_boxed_slice()));
    }
    Ok(PreparedEmaSweepInputs {
        frames: frames.clone(),
        replay,
        signal_start,
        signal_bars,
        regime_contexts,
        traces: Arc::new(traces),
        hma_traces: Arc::new(hma_traces),
        ema_gate_traces: Arc::new(ema_gate_traces),
        adx_series: Arc::new(prepared_adx_series),
        protection: Arc::new(BarProtectionIndex::new(&frames.bars)),
    })
}

fn build_ema_series(bars: &[Bar], period: usize, signal_start: usize) -> Vec<f64> {
    let config = EmaCrossConfig {
        fast_length: period,
        slow_length: period,
        ..EmaCrossConfig::default()
    };
    let mut runtime = EmaCrossExecutionState::default();
    let mut values = vec![f64::NAN; bars.len()];
    let signal_start = signal_start.min(bars.len());
    for end in (signal_start + 1)..=bars.len() {
        let start = signal_start.max(end.saturating_sub(crate::tradovate::ENGINE_MARKET_BAR_LIMIT));
        // Supplying a monotonic append sequence avoids the defensive
        // retained-window fingerprint scan in the hint-free evaluator.  The
        // streaming state still performs the exact finite-window slide when
        // the engine bar limit is reached, so this remains parity-safe while
        // making preparation O(rows) per EMA period instead of O(rows *
        // retained_window).
        let evaluation = config.evaluate_streaming_with_market_update(
            &mut runtime,
            &bars[start..end],
            None,
            Some(end as u64),
            crate::broker::MarketHistoryUpdate::Append,
        );
        values[end - 1] = evaluation.fast_ema.unwrap_or(f64::NAN);
    }
    values
}

fn build_trace(
    fast_length: usize,
    slow_length: usize,
    fast: Arc<[f64]>,
    slow: Arc<[f64]>,
    signal_start: usize,
    warmup_override: Option<usize>,
) -> EmaCrossTrace {
    let mut previous_fast = vec![f64::NAN; fast.len()];
    let mut previous_slow = vec![f64::NAN; slow.len()];
    let mut raw_buy = vec![false; fast.len()];
    let mut raw_sell = vec![false; fast.len()];
    let warmup = warmup_override.unwrap_or_else(|| fast_length.max(slow_length).max(2) + 1);
    let signal_start = signal_start.min(fast.len().min(slow.len()));
    for index in (signal_start + 1)..fast.len().min(slow.len()) {
        previous_fast[index] = fast[index - 1];
        previous_slow[index] = slow[index - 1];
        if index.saturating_sub(signal_start) + 1 < warmup {
            continue;
        }
        let (pf, ps, cf, cs) = (
            previous_fast[index],
            previous_slow[index],
            fast[index],
            slow[index],
        );
        if pf.is_finite() && ps.is_finite() && cf.is_finite() && cs.is_finite() {
            raw_buy[index] = pf <= ps && cf > cs;
            raw_sell[index] = pf >= ps && cf < cs;
        }
    }
    EmaCrossTrace {
        fast_length,
        slow_length,
        previous_fast: Arc::from(previous_fast.into_boxed_slice()),
        previous_slow: Arc::from(previous_slow.into_boxed_slice()),
        fast,
        slow,
        raw_buy: Arc::from(raw_buy.into_boxed_slice()),
        raw_sell: Arc::from(raw_sell.into_boxed_slice()),
    }
}

impl PreparedEmaSweepInputs {
    pub(crate) fn supports(
        &self,
        replay: &ReplayState,
        config: &AppConfig,
        child: &ReplaySweepChildSpec,
    ) -> Result<(), String> {
        validate_regime_trigger_bar_type(child.bar_type, child.replay_regime_gate.enabled)?;
        if !replay.has_prepared_time_bar_source()
            || (!child.bar_type.is_time_based() && !child.bar_type.is_range())
        {
            return Err(
                "prepared kernel requires cached server bars or cached raw-tick-derived time/range bars; tick/volume bars are excluded"
                    .to_string(),
            );
        }
        if child.engine_mode != ReplayEngineMode::Deterministic {
            return Err("prepared kernel requires deterministic replay".to_string());
        }
        if child.fill_model != ReplayFillModel::RawBarOpen {
            return Err("prepared kernel currently requires raw_bar_open fills".to_string());
        }
        if child.latency.model != ReplayLatencyModel::Fixed {
            return Err("prepared kernel currently requires fixed latency".to_string());
        }
        if child.latency.fixed_latency_ms != 0 {
            return Err(
                "prepared kernel currently requires zero fixed latency; nonzero latency uses the reference simulator"
                    .to_string(),
            );
        }
        if child.resolved_strategy.kind != StrategyKind::Native
            || child.resolved_strategy.native_strategy
                != crate::strategy::NativeStrategyKind::EmaCross
        {
            return Err("prepared kernel currently supports native EMA only".to_string());
        }
        if child.resolved_strategy.native_signal_timing != NativeSignalTiming::ClosedBar {
            return Err("prepared kernel currently requires closed-bar signals".to_string());
        }
        if child.resolved_strategy.native_execution_path != NativeExecutionPath::Guarded {
            return Err("prepared kernel currently requires the guarded native path".to_string());
        }
        if child.resolved_strategy.native_reversal_mode == NativeReversalMode::FlattenConfirmEnter {
            return Err(
                "prepared kernel does not emulate staged flatten-confirm-enter transitions; use the reference simulator"
                    .to_string(),
            );
        }
        if child.resolved_strategy.daily_window.enabled {
            return Err(
                "prepared kernel does not emulate the strategy daily window; use the reference simulator"
                    .to_string(),
            );
        }
        if child.margin.is_some() || config.replay_liquidation_enabled {
            return Err("margin/liquidation candidates use the reference simulator".to_string());
        }
        if replay
            .market_tick_size()
            .is_none_or(|value| !value.is_finite() || value <= 0.0)
        {
            return Err("prepared kernel requires a valid market tick size".to_string());
        }
        // The Markov gate's shadow score is intentionally a causal
        // close-to-close mark between completed crosses.  It is independent
        // of the broker protection on the actual simulated position, so the
        // replay-only gate may be combined with TP/SL/trailing sweeps.  This
        // mixed mode is useful for research, but it must not be described as
        // protection-aware gate training.
        let ema = &child.resolved_strategy.native_ema;
        if ema.use_trailing_stop
            && (ema.trail_trigger_ticks <= 0.0 || ema.trail_offset_ticks <= 0.0)
        {
            return Err("prepared kernel requires valid trailing-stop offsets".to_string());
        }
        if child.candle_mode != CandleMode::Standard && child.candle_mode != CandleMode::HeikinAshi
        {
            return Err("unsupported candle mode".to_string());
        }
        Ok(())
    }
}

fn validate_regime_trigger_bar_type(
    bar_type: crate::broker::BarType,
    regime_gate_enabled: bool,
) -> Result<(), String> {
    if regime_gate_enabled && bar_type.is_time_based() {
        return Err(
            "prepared regime gates currently require range trigger bars; time-bar close decision timestamps are not modeled"
                .to_string(),
        );
    }
    Ok(())
}

fn regime_orientation_overrides_base_inversion(child: &ReplaySweepChildSpec) -> bool {
    use super::regime_context::{RegimeGate, RegimeMode};

    child.replay_regime_gate.enabled
        && child.replay_regime_gate.mode == RegimeMode::Orientation
        && matches!(
            child.replay_regime_gate.gate,
            RegimeGate::Atr100Slope { .. } | RegimeGate::Adx14Slope { .. }
        )
}

/// The prepared kernel's execution/ledger code is indicator-agnostic once a
/// crossover trace has been materialized.  Reuse that kernel for HMA by
/// mapping the HMA protection fields into the existing EMA-shaped config;
/// this adapter is replay-only and never reaches live strategy dispatch.
pub(crate) fn prepared_hma_child_as_ema(child: &ReplaySweepChildSpec) -> ReplaySweepChildSpec {
    let hma = if child.resolved_strategy.native_strategy
        == crate::strategy::NativeStrategyKind::VolumeAdaptiveHmaCross
    {
        &child.resolved_strategy.native_volume_hma_cross.hma_cross
    } else {
        &child.resolved_strategy.native_hma_cross
    };
    let mut prepared = child.clone();
    prepared.resolved_strategy.native_strategy = crate::strategy::NativeStrategyKind::EmaCross;
    prepared.resolved_strategy.native_ema = EmaCrossConfig {
        fast_length: hma.fast_length,
        slow_length: hma.slow_length,
        direction_gate: hma.direction_gate.clone(),
        inverted: if regime_orientation_overrides_base_inversion(child) {
            false
        } else {
            hma.inverted
        },
        take_profit_ticks: hma.take_profit_ticks,
        stop_loss_ticks: hma.stop_loss_ticks,
        use_trailing_stop: hma.use_trailing_stop,
        trail_trigger_ticks: hma.trail_trigger_ticks,
        trail_offset_ticks: hma.trail_offset_ticks,
    };
    prepared
}

/// Map the EMA embedded in the volume-adaptive EMA wrapper into the prepared
/// EMA kernel. The wrapper's volume and adaptive-gate settings are handled by
/// the caller; this adapter is replay-only and never reaches live dispatch.
pub(crate) fn prepared_volume_ema_child_as_ema(
    child: &ReplaySweepChildSpec,
) -> ReplaySweepChildSpec {
    let ema = &child.resolved_strategy.native_volume_ema_cross.ema_cross;
    let mut prepared = child.clone();
    prepared.resolved_strategy.native_strategy = crate::strategy::NativeStrategyKind::EmaCross;
    prepared.resolved_strategy.native_ema = ema.clone();
    prepared
}

#[derive(Debug, Clone, Copy)]
struct KernelPosition {
    qty: i32,
    entry_price: f64,
    protection: Option<KernelProtection>,
}

#[derive(Debug, Clone, Copy)]
struct KernelProtection {
    side: ProtectionSide,
    order_strategy_id: Option<i64>,
    take_profit_price: Option<f64>,
    current_stop_price: Option<f64>,
    trail_trigger_ticks: f64,
    trail_offset_ticks: f64,
    trail_frequency: f64,
    best_price: f64,
    trailing_active: bool,
    fixed_hit: Option<ProtectionHit>,
}

#[derive(Debug, Clone, Copy)]
enum PendingTransitionKind {
    Single,
    AtomicReverse,
    StagedFlatten,
    StagedEntry,
}

#[derive(Debug, Clone, Copy)]
struct PendingTransition {
    kind: PendingTransitionKind,
    target_qty: i32,
    submitted_index: usize,
    signal_index: usize,
    signal_ts_ns: i64,
    arrival_ts_ns: i64,
}

#[derive(Debug, Default)]
struct KernelState {
    position: Option<KernelPosition>,
    pending: Option<PendingTransition>,
    /// Closed-bar guarded execution remembers the last entry side dispatched
    /// while flat. This legacy latch remains active when flat-only directional
    /// gate mode is off; that mode instead relies on the per-bar duplicate
    /// guard and permits each fresh aligned crossover after a protection exit.
    last_dispatched_entry_signal: Option<i8>,
    fills: Vec<ReplayExecutionFill>,
    diagnostics: Vec<ReplaySignalDiagnostic>,
    next_fill_id: i64,
    next_order_id: i64,
    next_strategy_id: i64,
    next_lifecycle_sequence: u64,
}

impl KernelState {
    fn new() -> Self {
        Self {
            next_fill_id: 10_000,
            next_order_id: 1_000,
            next_strategy_id: 40_000,
            next_lifecycle_sequence: 1,
            ..Self::default()
        }
    }

    fn next_fill_id(&mut self) -> i64 {
        self.next_fill_id = self.next_fill_id.saturating_add(1).max(10_000);
        self.next_fill_id
    }

    fn next_order_id(&mut self) -> i64 {
        self.next_order_id = self.next_order_id.saturating_add(1).max(1_000);
        self.next_order_id
    }

    fn next_strategy_id(&mut self) -> i64 {
        self.next_strategy_id = self.next_strategy_id.saturating_add(1).max(40_000);
        self.next_strategy_id
    }

    fn next_lifecycle_sequence(&mut self) -> u64 {
        let next = self.next_lifecycle_sequence;
        self.next_lifecycle_sequence = self.next_lifecycle_sequence.saturating_add(1);
        next
    }
}

pub(crate) fn run_prepared_ema_candidate(
    inputs: &PreparedEmaSweepInputs,
    replay: &ReplayState,
    config: &AppConfig,
    child: &ReplaySweepChildSpec,
) -> Result<PreparedSweepRun> {
    run_prepared_ema_candidate_with_adx_gate(inputs, replay, config, child, None)
}

/// Run a volume-adaptive EMA candidate through the prepared kernel when its
/// only enabled orientation feature is the causal ADX vote. The embedded EMA
/// remains the trigger and the base orientation is XORed with the ADX vote,
/// matching the native wrapper semantics.
pub(crate) fn run_prepared_volume_ema_candidate(
    inputs: &PreparedEmaSweepInputs,
    replay: &ReplayState,
    config: &AppConfig,
    child: &ReplaySweepChildSpec,
) -> Result<PreparedSweepRun> {
    let volume_ema = &child.resolved_strategy.native_volume_ema_cross;
    let adx_gate = if volume_ema.adaptive_gate.enabled {
        let values = inputs
            .adx_series
            .get(&volume_ema.adaptive_gate.adx_length.max(1))
            .context("prepared ADX series missing")?;
        Some(PreparedAdxGate {
            values,
            invert_below: volume_ema.adaptive_gate.invert_below_adx,
            invert_above: volume_ema.adaptive_gate.invert_above_adx,
        })
    } else {
        None
    };
    let prepared_child = prepared_volume_ema_child_as_ema(child);
    run_prepared_ema_candidate_with_adx_gate(inputs, replay, config, &prepared_child, adx_gate)
}

#[derive(Debug, Clone, Copy)]
struct PreparedAdxGate<'a> {
    values: &'a [f64],
    invert_below: f64,
    invert_above: Option<f64>,
}

fn run_prepared_ema_candidate_with_adx_gate(
    inputs: &PreparedEmaSweepInputs,
    replay: &ReplayState,
    config: &AppConfig,
    child: &ReplaySweepChildSpec,
    adx_gate: Option<PreparedAdxGate<'_>>,
) -> Result<PreparedSweepRun> {
    inputs
        .supports(replay, config, child)
        .map_err(|reason| anyhow::anyhow!(reason))?;
    let mut oriented_strategy;
    let strategy = if regime_orientation_overrides_base_inversion(child) {
        oriented_strategy = child.resolved_strategy.clone();
        oriented_strategy.native_ema.inverted = false;
        &oriented_strategy
    } else {
        &child.resolved_strategy
    };
    let ema = &strategy.native_ema;
    let trace = inputs
        .traces
        .get(&(ema.fast_length.max(1), ema.slow_length.max(1)))
        .context("prepared EMA crossover trace missing")?;
    let gate_trace = if ema.direction_gate.enabled {
        if ema.direction_gate.fast_length == 0 || ema.direction_gate.slow_length == 0 {
            bail!("prepared replay requires valid directional EMA gate lengths");
        }
        Some(
            inputs
                .ema_gate_traces
                .get(&(
                    ema.direction_gate.fast_length,
                    ema.direction_gate.slow_length,
                ))
                .context("prepared EMA directional-gate trace missing")?,
        )
    } else {
        None
    };
    let tick_size = replay
        .market_tick_size()
        .filter(|value| value.is_finite() && *value > 0.0)
        .context("prepared EMA replay requires a valid tick size")?;
    if ema.use_trailing_stop && (ema.trail_trigger_ticks <= 0.0 || ema.trail_offset_ticks <= 0.0) {
        bail!("prepared EMA replay requires valid trailing-stop offsets");
    }

    let bars = &inputs.frames.bars;
    let signal_bars = &inputs.signal_bars;
    let history_loaded = if replay.evaluation_start_ns().ok().flatten().is_some() {
        inputs.signal_start
    } else {
        prepared_history_loaded(replay, config, bars)
    };
    let diagnostic_history_offset = replay.replay_window.as_ref().map_or(0, |_| history_loaded);
    let evaluation_rows_total = bars.len().saturating_sub(history_loaded);
    let latency_ns = (child.latency.fixed_latency_ms as i64).saturating_mul(1_000_000);
    let mut state = KernelState::new();
    // This scheduler exists only in the prepared replay kernel.  It is never
    // part of an ExecutionStrategyConfig or live evaluation path.
    let mut markov_gate = child
        .replay_markov_orientation_gate
        .enabled
        .then(|| ReplayMarkovOrientationGate::new(child.replay_markov_orientation_gate.clone()));
    let mut anchored = false;
    let mut processed = 0usize;

    for bar_index in 0..bars.len() {
        let bar = &bars[bar_index];
        execute_pending_transition(
            &mut state,
            bar_index,
            bar,
            strategy,
            child,
            replay,
            tick_size,
            latency_ns,
            &inputs.protection,
        )?;
        if let Some(position) = state.position
            && let Some(protection) = position.protection
        {
            if let Some(hit) = protection_hit_for_bar(
                protection,
                position,
                bar_index,
                bar,
                child.bar_protection_policy,
            ) {
                append_fill(
                    &mut state,
                    replay,
                    child,
                    bar,
                    if position.qty > 0 { "Sell" } else { "Buy" },
                    position.qty.abs(),
                    hit.price,
                    None,
                    Some(hit.reason.label()),
                    protection.order_strategy_id,
                    0,
                    ReplayFillPriceSource::RawBarOhlc,
                );
                state.position = None;
            } else if let Some(position) = state.position.as_mut() {
                update_trailing_stop(position, bar, tick_size);
            }
        }

        if bar_index < history_loaded {
            continue;
        }
        processed = processed.saturating_add(1);
        let Some(signal_index) = bar_index.checked_sub(strategy.native_signal_delay_bars) else {
            continue;
        };
        if signal_index >= trace.raw_buy.len() {
            continue;
        }
        if !anchored {
            anchored = true;
            continue;
        }
        if signal_index < history_loaded {
            continue;
        }

        let current_qty = state
            .position
            .map(|position| position.qty)
            .unwrap_or_default();
        let raw_buy = trace.raw_buy[signal_index];
        let raw_sell = trace.raw_sell[signal_index];
        let regime = child.replay_regime_gate;
        let context = regime
            .enabled
            .then(|| {
                super::regime_context::context_before_decision(&inputs.regime_contexts, bar.ts_ns)
            })
            .flatten();
        let (raw_buy, raw_sell) = if regime.enabled {
            super::regime_context::gate_entry_signal(
                raw_buy,
                raw_sell,
                regime.gate,
                regime.mode,
                context,
            )
        } else {
            (raw_buy, raw_sell)
        };
        let raw_direction = if raw_buy {
            Some(1)
        } else if raw_sell {
            Some(-1)
        } else {
            None
        };
        let markov_decision = raw_direction.and_then(|direction| {
            markov_gate
                .as_mut()
                .map(|gate| gate.observe_cross(&signal_bars[..=signal_index], direction, tick_size))
        });
        let effective_inverted = adx_gate
            .and_then(|gate| gate.values.get(signal_index).copied())
            .filter(|value| value.is_finite())
            .map(|value| {
                let gate_inverted = adx_gate.is_some_and(|gate| {
                    value < gate.invert_below
                        || gate.invert_above.is_some_and(|threshold| value > threshold)
                });
                ema.inverted ^ gate_inverted
            })
            .unwrap_or_else(|| {
                markov_decision
                    .as_ref()
                    .and_then(|decision| decision.effective_inverted)
                    .unwrap_or(ema.inverted)
            });
        let (effective_buy, effective_sell) = if markov_decision
            .as_ref()
            .is_some_and(|decision| decision.effective_inverted.is_none())
        {
            (false, false)
        } else if effective_inverted {
            (raw_sell, raw_buy)
        } else {
            (raw_buy, raw_sell)
        };
        let direction_gate = gate_trace.map(|gate_trace| {
            let gate_bars = signal_index
                .saturating_sub(inputs.signal_start)
                .saturating_add(1);
            let fast = gate_trace
                .fast
                .get(signal_index)
                .copied()
                .unwrap_or(f64::NAN);
            let slow = gate_trace
                .slow
                .get(signal_index)
                .copied()
                .unwrap_or(f64::NAN);
            if gate_bars < ema.direction_gate.warmup_bars()
                || !fast.is_finite()
                || !slow.is_finite()
                || fast == slow
            {
                EmaCrossoverGateEvaluation {
                    fast_ema: Some(fast),
                    slow_ema: Some(slow),
                    ..EmaCrossoverGateEvaluation::default()
                }
            } else {
                EmaCrossoverGateEvaluation {
                    ready: true,
                    fast_ema: Some(fast),
                    slow_ema: Some(slow),
                    bullish: fast > slow,
                    bearish: fast < slow,
                }
            }
        });
        let current_side = if current_qty > 0 {
            Some(crate::strategies::PositionSide::Long)
        } else if current_qty < 0 {
            Some(crate::strategies::PositionSide::Short)
        } else {
            None
        };
        let gate_result = filter_position_entry_signals(
            &ema.direction_gate,
            direction_gate.unwrap_or_default(),
            effective_buy,
            effective_sell,
            current_side,
            trace.fast.get(signal_index).copied(),
            trace.slow.get(signal_index).copied(),
        );
        let effective_buy = gate_result.buy;
        let effective_sell = gate_result.sell;
        let signal = if effective_buy && current_qty <= 0 {
            Some(1)
        } else if effective_sell && current_qty >= 0 {
            Some(-1)
        } else {
            None
        };
        let force_flat_at_window_end = if current_qty != 0 {
            child
                .base_dataset_view
                .entry_session
                .as_ref()
                .map(|entry_session| entry_session.should_force_flat(bar.ts_ns))
                .transpose()?
                .unwrap_or(false)
        } else {
            false
        };
        let target_qty = if force_flat_at_window_end {
            Some(0)
        } else if gate_result.exit_position {
            Some(0)
        } else {
            signal.map(|direction| direction * strategy.order_qty.max(1))
        };
        if target_qty.is_some_and(|target| target != 0)
            && let Some(entry_session) = child.base_dataset_view.entry_session.as_ref()
            && !entry_session.contains_timestamp(bar.ts_ns)?
        {
            append_diagnostic(
                &mut state,
                trace,
                signal_bars,
                signal_index,
                diagnostic_history_offset,
                current_qty,
                strategy,
                target_qty,
                "blocked",
                "outside configured daily entry window",
                markov_decision.as_ref(),
                effective_inverted,
                direction_gate,
                regime,
                context,
            );
            continue;
        }
        if force_flat_at_window_end {
            if state.pending.is_none() {
                schedule_transition(
                    &mut state,
                    PendingTransitionKind::Single,
                    0,
                    bar_index,
                    bar.ts_ns,
                    bar_index,
                    latency_ns,
                );
                append_diagnostic(
                    &mut state,
                    trace,
                    signal_bars,
                    signal_index,
                    diagnostic_history_offset,
                    current_qty,
                    strategy,
                    Some(0),
                    "dispatching",
                    "daily entry window ended; force flat",
                    markov_decision.as_ref(),
                    effective_inverted,
                    direction_gate,
                    regime,
                    context,
                );
            }
            continue;
        }
        let session_window = strategy
            .blockout_enabled
            .then(|| {
                replay.market_session_profile().map(|profile| {
                    profile.evaluate_with_blockout(
                        signal_bars[signal_index].ts_ns,
                        strategy.blockout_minutes_before_close,
                    )
                })
            })
            .flatten();

        if session_window.is_some_and(|window| window.hold_entries) {
            if current_qty != 0 && state.pending.is_none() {
                schedule_transition(
                    &mut state,
                    PendingTransitionKind::Single,
                    0,
                    bar_index,
                    signal_bars[signal_index].ts_ns,
                    bar_index,
                    latency_ns,
                );
                append_diagnostic(
                    &mut state,
                    trace,
                    signal_bars,
                    signal_index,
                    diagnostic_history_offset,
                    current_qty,
                    strategy,
                    Some(0),
                    "dispatching",
                    "session hold flattening",
                    markov_decision.as_ref(),
                    effective_inverted,
                    direction_gate,
                    regime,
                    context,
                );
            } else {
                append_diagnostic(
                    &mut state,
                    trace,
                    signal_bars,
                    signal_index,
                    diagnostic_history_offset,
                    current_qty,
                    strategy,
                    None,
                    "blocked",
                    "session hold blocks entries",
                    markov_decision.as_ref(),
                    effective_inverted,
                    direction_gate,
                    regime,
                    context,
                );
            }
            continue;
        }

        let Some(target_qty) = target_qty else {
            append_diagnostic(
                &mut state,
                trace,
                signal_bars,
                signal_index,
                diagnostic_history_offset,
                current_qty,
                strategy,
                None,
                "no_target",
                "no actionable crossover",
                markov_decision.as_ref(),
                effective_inverted,
                direction_gate,
                regime,
                context,
            );
            continue;
        };
        let flat_only_gate = ema.direction_gate.enabled && ema.direction_gate.flat_only_entries;
        if !flat_only_gate
            && current_qty == 0
            && state.last_dispatched_entry_signal == Some(target_qty.signum() as i8)
        {
            append_diagnostic(
                &mut state,
                trace,
                signal_bars,
                signal_index,
                diagnostic_history_offset,
                current_qty,
                strategy,
                Some(target_qty),
                "flat_entry_already_consumed",
                "entry side was already consumed while flat",
                markov_decision.as_ref(),
                effective_inverted,
                direction_gate,
                regime,
                context,
            );
            continue;
        }
        let pending = state.pending.is_some();
        if target_qty == current_qty || pending {
            append_diagnostic(
                &mut state,
                trace,
                signal_bars,
                signal_index,
                diagnostic_history_offset,
                current_qty,
                strategy,
                Some(target_qty),
                "blocked",
                if pending {
                    "waiting for pending transition"
                } else {
                    "target already current"
                },
                markov_decision.as_ref(),
                effective_inverted,
                direction_gate,
                regime,
                context,
            );
            continue;
        }

        let reversal_mode = normalized_reversal_mode(strategy, ema.uses_native_protection());
        let kind = if current_qty != 0 && target_qty != 0 {
            match reversal_mode {
                NativeReversalMode::FlattenConfirmEnter => PendingTransitionKind::StagedFlatten,
                NativeReversalMode::FlattenEnter
                | NativeReversalMode::CloseAllEnter
                | NativeReversalMode::Direct => PendingTransitionKind::AtomicReverse,
            }
        } else {
            PendingTransitionKind::Single
        };
        schedule_transition(
            &mut state,
            kind,
            target_qty,
            bar_index,
            signal_bars[signal_index].ts_ns,
            bar_index,
            latency_ns,
        );
        if target_qty != 0 {
            state.last_dispatched_entry_signal = Some(target_qty.signum() as i8);
        }
        append_diagnostic(
            &mut state,
            trace,
            signal_bars,
            signal_index,
            diagnostic_history_offset,
            current_qty,
            strategy,
            Some(target_qty),
            "dispatching",
            gate_result
                .hold_reason
                .unwrap_or("crossover passed prepared execution gates"),
            markov_decision.as_ref(),
            effective_inverted,
            direction_gate,
            regime,
            context,
        );
    }

    let gross_realized_pnl = state
        .fills
        .iter()
        .filter_map(|fill| fill.gross_realized_pnl_delta)
        .sum();
    let ledger = ReplayExecutionLedgerSnapshot {
        schema_version: REPLAY_EXECUTION_LEDGER_SCHEMA_VERSION,
        fee_neutral: true,
        engine_mode: child.engine_mode,
        fill_model: child.fill_model,
        latency_model: child.latency.model,
        fixed_latency_ms: child.latency.fixed_latency_ms,
        latency_seed: None,
        observed_latency_sample_count: 0,
        bar_protection_policy: child.bar_protection_policy,
        signal_source: child.bar_type.mode_label(child.candle_mode),
        gross_realized_pnl,
        fills: state.fills,
    };
    Ok(PreparedSweepRun {
        ledger,
        diagnostics: state.diagnostics,
        history_loaded,
        evaluation_rows_total,
        evaluation_rows_processed: processed.min(evaluation_rows_total),
    })
}

/// Run one HMA crossover candidate through the replay-only prepared kernel.
/// HMA signals come from the immutable incremental traces prepared above; the
/// fill, session blockout, and ledger behavior is shared with the established
/// prepared EMA implementation.
pub(crate) fn run_prepared_hma_candidate(
    inputs: &PreparedEmaSweepInputs,
    replay: &ReplayState,
    config: &AppConfig,
    child: &ReplaySweepChildSpec,
) -> Result<PreparedSweepRun> {
    let hma = &child.resolved_strategy.native_hma_cross;
    inputs
        .hma_traces
        .get(&(hma.fast_length.max(1), hma.slow_length.max(1)))
        .context("prepared HMA crossover trace missing")?;
    let prepared_child = prepared_hma_child_as_ema(child);
    let mut prepared_inputs = inputs.clone();
    prepared_inputs.traces = inputs.hma_traces.clone();
    run_prepared_ema_candidate(&prepared_inputs, replay, config, &prepared_child)
}

/// Run the ADX-only orientation gate on a volume-adaptive HMA candidate in
/// the prepared replay kernel. The wrapper's volume and secondary EMA gates
/// are intentionally rejected by the sweep runner for this path; the ADX
/// values are precomputed once and the threshold is applied only at raw HMA
/// crossover bars, matching the native wrapper's causal behavior.
pub(crate) fn run_prepared_volume_hma_adx_candidate(
    inputs: &PreparedEmaSweepInputs,
    replay: &ReplayState,
    config: &AppConfig,
    child: &ReplaySweepChildSpec,
) -> Result<PreparedSweepRun> {
    let volume_hma = &child.resolved_strategy.native_volume_hma_cross;
    let hma = &volume_hma.hma_cross;
    inputs
        .hma_traces
        .get(&(hma.fast_length.max(1), hma.slow_length.max(1)))
        .context("prepared HMA crossover trace missing")?;
    let adx_values = inputs
        .adx_series
        .get(&volume_hma.adaptive_gate.adx_length.max(1))
        .context("prepared ADX series missing")?;
    let prepared_child = prepared_hma_child_as_ema(child);
    let mut prepared_inputs = inputs.clone();
    prepared_inputs.traces = inputs.hma_traces.clone();
    run_prepared_ema_candidate_with_adx_gate(
        &prepared_inputs,
        replay,
        config,
        &prepared_child,
        Some(PreparedAdxGate {
            values: adx_values,
            invert_below: volume_hma.adaptive_gate.invert_below_adx,
            invert_above: volume_hma.adaptive_gate.invert_above_adx,
        }),
    )
}

fn prepared_history_loaded(replay: &ReplayState, config: &AppConfig, bars: &[Bar]) -> usize {
    if let Ok(Some(start_ns)) = replay.evaluation_start_ns() {
        return bars.partition_point(|bar| bar.ts_ns < start_ns);
    }
    if bars.len() > 1 {
        config.history_bars.max(1).min(bars.len() - 1)
    } else {
        bars.len()
    }
}

fn normalized_reversal_mode(
    strategy: &crate::strategy::ExecutionStrategyConfig,
    uses_protection: bool,
) -> NativeReversalMode {
    if uses_protection && strategy.native_reversal_mode == NativeReversalMode::Direct {
        NativeReversalMode::CloseAllEnter
    } else {
        strategy.native_reversal_mode
    }
}

fn schedule_transition(
    state: &mut KernelState,
    kind: PendingTransitionKind,
    target_qty: i32,
    submitted_index: usize,
    signal_ts_ns: i64,
    current_index: usize,
    latency_ns: i64,
) {
    let arrival_ts_ns = signal_ts_ns.saturating_add(latency_ns.max(0));
    state.pending = Some(PendingTransition {
        kind,
        target_qty,
        submitted_index: current_index.max(submitted_index),
        signal_index: submitted_index,
        signal_ts_ns,
        arrival_ts_ns,
    });
}

fn execute_pending_transition(
    state: &mut KernelState,
    bar_index: usize,
    bar: &Bar,
    strategy: &crate::strategy::ExecutionStrategyConfig,
    child: &ReplaySweepChildSpec,
    replay: &ReplayState,
    tick_size: f64,
    latency_ns: i64,
    protection_index: &BarProtectionIndex,
) -> Result<()> {
    let Some(pending) = state.pending else {
        return Ok(());
    };
    if bar_index <= pending.submitted_index || bar.ts_ns < pending.arrival_ts_ns {
        return Ok(());
    }
    match pending.kind {
        PendingTransitionKind::StagedFlatten => {
            if state.position.is_some() {
                let qty = state
                    .position
                    .map(|position| position.qty)
                    .unwrap_or_default();
                append_fill(
                    state,
                    replay,
                    child,
                    bar,
                    if qty > 0 { "Sell" } else { "Buy" },
                    qty.abs(),
                    bar.open,
                    Some(pending.signal_ts_ns),
                    None,
                    None,
                    child.latency.fixed_latency_ms,
                    ReplayFillPriceSource::RawBarOpen,
                );
                state.position = None;
                state.pending = Some(PendingTransition {
                    kind: PendingTransitionKind::StagedEntry,
                    target_qty: pending.target_qty,
                    submitted_index: bar_index,
                    signal_index: pending.signal_index,
                    signal_ts_ns: pending.signal_ts_ns,
                    arrival_ts_ns: bar.ts_ns.saturating_add(latency_ns.max(0)),
                });
            } else {
                state.pending = Some(PendingTransition {
                    kind: PendingTransitionKind::StagedEntry,
                    target_qty: pending.target_qty,
                    submitted_index: bar_index,
                    signal_index: pending.signal_index,
                    signal_ts_ns: pending.signal_ts_ns,
                    arrival_ts_ns: bar.ts_ns.saturating_add(latency_ns.max(0)),
                });
            }
        }
        PendingTransitionKind::StagedEntry => {
            fill_target_position(
                state,
                replay,
                child,
                strategy,
                protection_index,
                bar,
                bar_index,
                pending.target_qty,
                pending.signal_ts_ns,
                tick_size,
            )?;
            state.pending = None;
        }
        PendingTransitionKind::Single => {
            fill_target_position(
                state,
                replay,
                child,
                strategy,
                protection_index,
                bar,
                bar_index,
                pending.target_qty,
                pending.signal_ts_ns,
                tick_size,
            )?;
            state.pending = None;
        }
        PendingTransitionKind::AtomicReverse => {
            let old_qty = state
                .position
                .map(|position| position.qty)
                .unwrap_or_default();
            if old_qty != 0 {
                append_fill(
                    state,
                    replay,
                    child,
                    bar,
                    if old_qty > 0 { "Sell" } else { "Buy" },
                    old_qty.abs(),
                    bar.open,
                    Some(pending.signal_ts_ns),
                    None,
                    None,
                    child.latency.fixed_latency_ms,
                    ReplayFillPriceSource::RawBarOpen,
                );
                state.position = None;
            }
            fill_target_position(
                state,
                replay,
                child,
                strategy,
                protection_index,
                bar,
                bar_index,
                pending.target_qty,
                pending.signal_ts_ns,
                tick_size,
            )?;
            state.pending = None;
        }
    }
    Ok(())
}

fn fill_target_position(
    state: &mut KernelState,
    replay: &ReplayState,
    child: &ReplaySweepChildSpec,
    strategy: &crate::strategy::ExecutionStrategyConfig,
    protection_index: &BarProtectionIndex,
    bar: &Bar,
    bar_index: usize,
    target_qty: i32,
    signal_ts_ns: i64,
    tick_size: f64,
) -> Result<()> {
    let current_qty = state
        .position
        .map(|position| position.qty)
        .unwrap_or_default();
    if target_qty == 0 {
        if current_qty != 0 {
            append_fill(
                state,
                replay,
                child,
                bar,
                if current_qty > 0 { "Sell" } else { "Buy" },
                current_qty.abs(),
                bar.open,
                Some(signal_ts_ns),
                None,
                None,
                child.latency.fixed_latency_ms,
                ReplayFillPriceSource::RawBarOpen,
            );
            state.position = None;
        }
        return Ok(());
    }
    if current_qty != 0 && current_qty.signum() != target_qty.signum() {
        append_fill(
            state,
            replay,
            child,
            bar,
            if current_qty > 0 { "Sell" } else { "Buy" },
            current_qty.abs(),
            bar.open,
            Some(signal_ts_ns),
            None,
            None,
            child.latency.fixed_latency_ms,
            ReplayFillPriceSource::RawBarOpen,
        );
        state.position = None;
    }
    let order_strategy_id = strategy
        .native_ema
        .uses_native_protection()
        .then(|| state.next_strategy_id());
    append_fill(
        state,
        replay,
        child,
        bar,
        if target_qty > 0 { "Buy" } else { "Sell" },
        target_qty.abs(),
        bar.open,
        Some(signal_ts_ns),
        None,
        order_strategy_id,
        child.latency.fixed_latency_ms,
        ReplayFillPriceSource::RawBarOpen,
    );
    let side = ProtectionSide::from_qty(target_qty).context("target position has no side")?;
    let protection = make_protection(
        strategy,
        side,
        bar.open,
        bar_index,
        tick_size,
        child.bar_protection_policy,
        protection_index,
        order_strategy_id,
    );
    state.position = Some(KernelPosition {
        qty: target_qty,
        entry_price: bar.open,
        protection,
    });
    Ok(())
}

fn make_protection(
    strategy: &crate::strategy::ExecutionStrategyConfig,
    side: ProtectionSide,
    entry_price: f64,
    entry_index: usize,
    tick_size: f64,
    policy: ReplayBarProtectionPolicy,
    protection_index: &BarProtectionIndex,
    order_strategy_id: Option<i64>,
) -> Option<KernelProtection> {
    let config = &strategy.native_ema;
    if !config.uses_native_protection() {
        return None;
    }
    let signed = |ticks: f64| match side {
        ProtectionSide::Long => entry_price + ticks * tick_size,
        ProtectionSide::Short => entry_price - ticks * tick_size,
    };
    let take_profit_price =
        (config.take_profit_ticks > 0.0).then(|| signed(config.take_profit_ticks));
    let fixed_stop_ticks = if config.stop_loss_ticks > 0.0 {
        config.stop_loss_ticks
    } else if config.use_trailing_stop {
        config.trail_trigger_ticks + config.trail_offset_ticks
    } else {
        0.0
    };
    let current_stop_price = (fixed_stop_ticks > 0.0).then(|| match side {
        ProtectionSide::Long => entry_price - fixed_stop_ticks * tick_size,
        ProtectionSide::Short => entry_price + fixed_stop_ticks * tick_size,
    });
    let fixed_hit = if config.use_trailing_stop {
        None
    } else {
        let stop = (config.stop_loss_ticks > 0.0).then(|| match side {
            ProtectionSide::Long => entry_price - config.stop_loss_ticks * tick_size,
            ProtectionSide::Short => entry_price + config.stop_loss_ticks * tick_size,
        });
        // Deterministic replay applies deferred entries at the beginning of
        // the next raw bar, before that bar's protection trigger pass.  The
        // same bar can therefore hit a bracket immediately after entry.
        protection_index.first_fixed_hit(entry_index, side, take_profit_price, stop, policy)
    };
    Some(KernelProtection {
        side,
        order_strategy_id,
        take_profit_price,
        current_stop_price,
        trail_trigger_ticks: config.trail_trigger_ticks,
        trail_offset_ticks: config.trail_offset_ticks,
        trail_frequency: tick_size,
        best_price: entry_price,
        trailing_active: false,
        fixed_hit,
    })
}

fn protection_hit_for_bar(
    protection: KernelProtection,
    _position: KernelPosition,
    bar_index: usize,
    bar: &Bar,
    policy: ReplayBarProtectionPolicy,
) -> Option<ProtectionHit> {
    if let Some(fixed_hit) = protection.fixed_hit {
        return (fixed_hit.index == bar_index).then_some(fixed_hit);
    }
    let target = protection
        .take_profit_price
        .and_then(|price| match protection.side {
            ProtectionSide::Long => {
                (bar.high >= price).then_some((price, ProtectionReason::TakeProfit))
            }
            ProtectionSide::Short => {
                (bar.low <= price).then_some((price, ProtectionReason::TakeProfit))
            }
        });
    let stop = protection
        .current_stop_price
        .and_then(|price| match protection.side {
            ProtectionSide::Long => {
                (bar.low <= price).then_some((price, ProtectionReason::StopLoss))
            }
            ProtectionSide::Short => {
                (bar.high >= price).then_some((price, ProtectionReason::StopLoss))
            }
        });
    match (target, stop) {
        (None, None) => None,
        (Some((price, reason)), None) | (None, Some((price, reason))) => Some(ProtectionHit {
            index: bar_index,
            reason,
            price,
        }),
        (Some((target_price, _)), Some((stop_price, _))) => {
            let reason = match policy {
                ReplayBarProtectionPolicy::Conservative => ProtectionReason::StopLoss,
                ReplayBarProtectionPolicy::Optimistic => ProtectionReason::TakeProfit,
                ReplayBarProtectionPolicy::NearestOpen => {
                    if (bar.open - target_price).abs() + EPSILON < (bar.open - stop_price).abs() {
                        ProtectionReason::TakeProfit
                    } else {
                        ProtectionReason::StopLoss
                    }
                }
            };
            Some(ProtectionHit {
                index: bar_index,
                reason,
                price: if reason == ProtectionReason::TakeProfit {
                    target_price
                } else {
                    stop_price
                },
            })
        }
    }
}

fn update_trailing_stop(position: &mut KernelPosition, bar: &Bar, tick_size: f64) {
    let Some(protection) = position.protection.as_mut() else {
        return;
    };
    if protection.trail_trigger_ticks <= 0.0 || protection.trail_offset_ticks <= 0.0 {
        return;
    }
    let favorable = match protection.side {
        ProtectionSide::Long => bar.high,
        ProtectionSide::Short => bar.low,
    };
    if favorable.is_finite() {
        match protection.side {
            ProtectionSide::Long => protection.best_price = protection.best_price.max(favorable),
            ProtectionSide::Short => protection.best_price = protection.best_price.min(favorable),
        }
    }
    let favorable_ticks = match protection.side {
        ProtectionSide::Long => (protection.best_price - position.entry_price) / tick_size,
        ProtectionSide::Short => (position.entry_price - protection.best_price) / tick_size,
    };
    if favorable_ticks + EPSILON < protection.trail_trigger_ticks {
        if match protection.side {
            ProtectionSide::Long => (bar.close - position.entry_price) / tick_size < 0.0,
            ProtectionSide::Short => (position.entry_price - bar.close) / tick_size < 0.0,
        } {
            protection.best_price = position.entry_price;
        }
        return;
    }
    protection.trailing_active = true;
    let raw_candidate = match protection.side {
        ProtectionSide::Long => protection.best_price - protection.trail_offset_ticks * tick_size,
        ProtectionSide::Short => protection.best_price + protection.trail_offset_ticks * tick_size,
    };
    let Some(current) = protection.current_stop_price else {
        protection.current_stop_price = Some(raw_candidate);
        return;
    };
    let frequency = protection.trail_frequency.max(EPSILON);
    let tightened = match protection.side {
        ProtectionSide::Long => {
            current + (((raw_candidate - current) / frequency).floor().max(0.0) * frequency)
        }
        ProtectionSide::Short => {
            current - (((current - raw_candidate) / frequency).floor().max(0.0) * frequency)
        }
    };
    let improves = match protection.side {
        ProtectionSide::Long => tightened > current + EPSILON,
        ProtectionSide::Short => tightened < current - EPSILON,
    };
    if improves {
        protection.current_stop_price = Some(tightened);
    }
}

#[allow(clippy::too_many_arguments)]
fn append_fill(
    state: &mut KernelState,
    replay: &ReplayState,
    _child: &ReplaySweepChildSpec,
    bar: &Bar,
    action: &str,
    quantity: i32,
    price: f64,
    signal_timestamp_ns: Option<i64>,
    exit_reason: Option<&str>,
    order_strategy_id: Option<i64>,
    latency_ms: u64,
    fill_source: ReplayFillPriceSource,
) {
    let signed = if action.eq_ignore_ascii_case("Buy") {
        quantity as f64
    } else {
        -(quantity as f64)
    };
    let prior = state.position;
    let gross = match prior {
        None => Some(0.0),
        Some(position) if (position.qty as f64).signum() == signed.signum() => Some(0.0),
        Some(position) => {
            let close_qty = (position.qty.abs() as f64).min(signed.abs());
            let points = if position.qty > 0 {
                price - position.entry_price
            } else {
                position.entry_price - price
            };
            replay
                .market_value_per_point()
                .map(|value| points * close_qty * value)
        }
    };
    let fill_id = state.next_fill_id();
    let order_id = state.next_order_id();
    let lifecycle_sequence = Some(state.next_lifecycle_sequence());
    state.fills.push(ReplayExecutionFill {
        sequence: state.fills.len() as u64,
        lifecycle_sequence,
        fill_id,
        order_id,
        order_strategy_id,
        protection_order_id: exit_reason.map(|_| order_id),
        account_id: replay.account.id,
        contract_id: replay.contract.id,
        contract_name: replay.contract.name.clone(),
        side: action.to_string(),
        quantity: quantity as f64,
        price,
        signal_timestamp_ns,
        submission_timestamp_ns: signal_timestamp_ns,
        exchange_arrival_timestamp_ns: signal_timestamp_ns
            .map(|ts| ts.saturating_add((latency_ms as i64).saturating_mul(1_000_000))),
        acknowledgement_timestamp_ns: Some(bar.ts_ns),
        fill_timestamp_ns: bar.ts_ns,
        fill_price_source: fill_source,
        execution_precision: ReplayExecutionPrecision::BarApproximate,
        exit_reason: exit_reason.map(ToString::to_string),
        latency_ms,
        tick_size: replay.market_tick_size(),
        value_per_point: replay.market_value_per_point(),
        gross_realized_pnl_delta: gross,
    });
}

fn append_diagnostic(
    state: &mut KernelState,
    trace: &EmaCrossTrace,
    bars: &[Bar],
    signal_index: usize,
    history_loaded: usize,
    current_qty: i32,
    strategy: &crate::strategy::ExecutionStrategyConfig,
    target_qty: Option<i32>,
    decision: &str,
    gate_reason: &str,
    markov: Option<&MarkovOrientationDecision>,
    effective_inverted: bool,
    direction_gate: Option<EmaCrossoverGateEvaluation>,
    regime: super::regime_context::ReplayRegimeSweepConfig,
    regime_context: Option<&super::regime_context::MinuteRegimeContext>,
) {
    let Some(bar) = bars.get(signal_index) else {
        return;
    };
    let raw_buy = trace.raw_buy.get(signal_index).copied().unwrap_or(false);
    let raw_sell = trace.raw_sell.get(signal_index).copied().unwrap_or(false);
    let (regime_buy, regime_sell) = if regime.enabled {
        super::regime_context::gate_entry_signal(
            raw_buy,
            raw_sell,
            regime.gate,
            regime.mode,
            regime_context,
        )
    } else {
        (raw_buy, raw_sell)
    };
    let (effective_buy, effective_sell) =
        if markov.is_some_and(|decision| decision.effective_inverted.is_none()) {
            (false, false)
        } else if effective_inverted {
            (regime_sell, regime_buy)
        } else {
            (regime_buy, regime_sell)
        };
    let current_side = if current_qty > 0 {
        Some(crate::strategies::PositionSide::Long)
    } else if current_qty < 0 {
        Some(crate::strategies::PositionSide::Short)
    } else {
        None
    };
    let gate_result = filter_position_entry_signals(
        &strategy.native_ema.direction_gate,
        direction_gate.unwrap_or_default(),
        effective_buy,
        effective_sell,
        current_side,
        trace.fast.get(signal_index).copied(),
        trace.slow.get(signal_index).copied(),
    );
    let effective_buy = gate_result.buy;
    let effective_sell = gate_result.sell;
    let signal = if decision == "dispatching" && target_qty == Some(0) {
        "Exit Position"
    } else if decision == "dispatching" && target_qty.is_some_and(|target| target > 0) {
        "Enter Long"
    } else if decision == "dispatching" && target_qty.is_some_and(|target| target < 0) {
        "Enter Short"
    } else if decision == "blocked" {
        "Blocked"
    } else {
        "Hold"
    };
    let raw_signal = if raw_buy {
        "buy"
    } else if raw_sell {
        "sell"
    } else {
        "none"
    };
    let regime_blocked = regime.enabled && (raw_buy || raw_sell) && !regime_buy && !regime_sell;
    let regime_flipped = regime.enabled
        && (raw_buy != raw_sell)
        && (regime_buy == raw_sell)
        && (regime_sell == raw_buy);
    let regime_audit = if regime_blocked {
        Some("replay regime blocked crossover")
    } else if regime_flipped {
        Some("replay regime flipped crossover direction")
    } else {
        None
    };
    let gate_reason = regime_audit
        .map(|audit| format!("{audit}; {gate_reason}"))
        .unwrap_or_else(|| gate_reason.to_string());
    let gate_reason = gate_result
        .hold_reason
        .map(|reason| format!("{gate_reason}; {reason}"))
        .unwrap_or(gate_reason);
    let effective_signal = if effective_buy {
        "buy"
    } else if effective_sell {
        "sell"
    } else {
        "none"
    };
    let relative_index = signal_index.saturating_sub(history_loaded);
    state.diagnostics.push(ReplaySignalDiagnostic {
        bar_timestamp_ns: bar.ts_ns,
        bar_open: bar.open,
        bar_high: bar.high,
        bar_low: bar.low,
        bar_close: bar.close,
        bar_index: Some(relative_index + 1),
        bar_count: relative_index + strategy.native_signal_delay_bars + 1,
        strategy: strategy.native_strategy.slug().to_string(),
        execution_path: "guarded".to_string(),
        signal_timing: "closed bar".to_string(),
        signal_delay_bars: strategy.native_signal_delay_bars,
        signal: signal.to_string(),
        raw_signal: raw_signal.to_string(),
        effective_signal: effective_signal.to_string(),
        raw_buy_signal: raw_buy,
        raw_sell_signal: raw_sell,
        effective_buy_signal: effective_buy,
        effective_sell_signal: effective_sell,
        current_position_qty: current_qty,
        effective_position_qty: current_qty,
        target_qty,
        decision: decision.to_string(),
        gate_reason: format_markov_audit(&gate_reason, markov),
        order_action: (decision == "dispatching").then_some(target_qty).flatten().map(|target| {
            if target > current_qty {
                "Buy".to_string()
            } else {
                "Sell".to_string()
            }
        }),
        order_qty: (decision == "dispatching")
            .then_some(target_qty)
            .flatten()
            .map(|target| target.saturating_sub(current_qty).abs()),
        indicator_name: "EMA".to_string(),
        previous_fast_indicator: trace
            .previous_fast
            .get(signal_index)
            .copied()
            .filter(|v| v.is_finite()),
        previous_slow_indicator: trace
            .previous_slow
            .get(signal_index)
            .copied()
            .filter(|v| v.is_finite()),
        fast_indicator: trace
            .fast
            .get(signal_index)
            .copied()
            .filter(|v| v.is_finite()),
        slow_indicator: trace
            .slow
            .get(signal_index)
            .copied()
            .filter(|v| v.is_finite()),
        auxiliary_name: None,
        auxiliary_value: None,
        hold_reason: (signal == "Hold" || signal == "Blocked").then(|| {
            format_markov_audit(&gate_reason, markov)
        }),
        strategy_detail: format!(
            "EMA {} / {} | inverted {}{}",
            trace.fast_length,
            trace.slow_length,
            effective_inverted,
            markov.map(|decision| format!(
                " | markov state={:?} proposal={:?} normal_ticks={:.2} inverted_ticks={:.2} outcomes={} confirm={} dwell={} er={} normal_override={} reset={} reason={}",
                decision.state,
                decision.proposal,
                decision.normal_score_ticks,
                decision.inverted_score_ticks,
                decision.completed_outcomes,
                decision.confirmation_count,
                decision.dwell_events,
                decision.efficiency_ratio.map(|value| format!("{value:.3}")).unwrap_or_else(|| "n/a".to_string()),
                decision.normal_regime_override,
                decision.reset_for_gap,
                decision.audit_reason,
            )).unwrap_or_default(),
        ),
        fingerprint: None,
    });
}

fn format_markov_audit(base: &str, markov: Option<&MarkovOrientationDecision>) -> String {
    let Some(decision) = markov else {
        return base.to_string();
    };
    format!(
        "{base}; markov state={:?} proposal={:?} normal_ticks={:.2} inverted_ticks={:.2} outcomes={} confirm={} dwell={} er={} normal_override={} reset={} reason={}",
        decision.state,
        decision.proposal,
        decision.normal_score_ticks,
        decision.inverted_score_ticks,
        decision.completed_outcomes,
        decision.confirmation_count,
        decision.dwell_events,
        decision
            .efficiency_ratio
            .map(|value| format!("{value:.3}"))
            .unwrap_or_else(|| "n/a".to_string()),
        decision.normal_regime_override,
        decision.reset_for_gap,
        decision.audit_reason,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diagnostic_for_regime_case(
        regime: super::super::regime_context::ReplayRegimeSweepConfig,
        context: Option<&super::super::regime_context::MinuteRegimeContext>,
        effective_inverted: bool,
        current_qty: i32,
        target_qty: Option<i32>,
        decision: &str,
    ) -> ReplaySignalDiagnostic {
        let bar = bar(100, 100.0, 101.0, 99.0, 100.5);
        let trace = EmaCrossTrace {
            fast_length: 10,
            slow_length: 30,
            previous_fast: Arc::from([99.0]),
            previous_slow: Arc::from([100.0]),
            fast: Arc::from([101.0]),
            slow: Arc::from([100.0]),
            raw_buy: Arc::from([true]),
            raw_sell: Arc::from([false]),
        };
        let mut strategy = crate::strategy::ExecutionStrategyConfig::default();
        strategy.native_strategy = crate::strategy::NativeStrategyKind::EmaCross;
        let mut state = KernelState::new();
        append_diagnostic(
            &mut state,
            &trace,
            &[bar],
            0,
            0,
            current_qty,
            &strategy,
            target_qty,
            decision,
            "test execution decision",
            None,
            effective_inverted,
            None,
            regime,
            context,
        );
        state.diagnostics.pop().expect("diagnostic appended")
    }

    fn replay_child_with_strategy(
        resolved_strategy: crate::strategy::ExecutionStrategyConfig,
    ) -> ReplaySweepChildSpec {
        let defaults = super::super::sweep::ReplaySweepSpec::default();
        ReplaySweepChildSpec {
            run_id: "gate-test-000001".to_string(),
            run_index: 0,
            parent_sweep_id: "gate-test".to_string(),
            resolved_strategy,
            parameter_values: Default::default(),
            overrides: Default::default(),
            base_dataset_view: defaults.base_dataset_view,
            bar_type: defaults.bar_type,
            candle_mode: defaults.candle_mode,
            engine_mode: defaults.engine_mode,
            evaluator_mode: defaults.evaluator_mode,
            fill_model: defaults.fill_model,
            latency: defaults.latency,
            bar_protection_policy: defaults.bar_protection_policy,
            primary_fee_schedule: defaults.primary_fee_schedule,
            fee_scenarios: defaults.fee_scenarios,
            initial_capital: defaults.initial_capital,
            margin: defaults.margin,
            replay_markov_orientation_gate: defaults.replay_markov_orientation_gate,
            replay_regime_gate: defaults.replay_regime_gate,
        }
    }

    #[test]
    fn regime_orientation_diagnostic_flips_raw_buy_to_short_when_base_is_normal() {
        use super::super::regime_context::{
            MinuteRegimeContext, RegimeGate, RegimeMode, ReplayRegimeSweepConfig, SlopeDirection,
        };
        let context = MinuteRegimeContext {
            completion_ns: 90,
            atr100: None,
            previous_atr100: None,
            adx14: Some(18.0),
            previous_adx14: Some(19.0),
        };
        let diagnostic = diagnostic_for_regime_case(
            ReplayRegimeSweepConfig {
                enabled: true,
                mode: RegimeMode::Orientation,
                gate: RegimeGate::Adx14Slope {
                    permission: SlopeDirection::Rising,
                    minimum: None,
                },
            },
            Some(&context),
            false,
            0,
            Some(-1),
            "dispatching",
        );

        assert_eq!(diagnostic.raw_signal, "buy");
        assert_eq!(diagnostic.effective_signal, "sell");
        assert!(!diagnostic.effective_buy_signal);
        assert!(diagnostic.effective_sell_signal);
        assert_eq!(diagnostic.signal, "Enter Short");
        assert_eq!(diagnostic.target_qty, Some(-1));
        assert_eq!(diagnostic.order_action.as_deref(), Some("Sell"));
        assert!(diagnostic.gate_reason.contains("regime flipped"));
    }

    #[test]
    fn regime_orientation_diagnostic_composes_with_base_inversion() {
        use super::super::regime_context::{
            MinuteRegimeContext, RegimeGate, RegimeMode, ReplayRegimeSweepConfig, SlopeDirection,
        };
        let context = MinuteRegimeContext {
            completion_ns: 90,
            atr100: None,
            previous_atr100: None,
            adx14: Some(18.0),
            previous_adx14: Some(19.0),
        };
        let diagnostic = diagnostic_for_regime_case(
            ReplayRegimeSweepConfig {
                enabled: true,
                mode: RegimeMode::Orientation,
                gate: RegimeGate::Adx14Slope {
                    permission: SlopeDirection::Rising,
                    minimum: None,
                },
            },
            Some(&context),
            true,
            0,
            Some(1),
            "dispatching",
        );

        assert_eq!(diagnostic.raw_signal, "buy");
        assert_eq!(diagnostic.effective_signal, "buy");
        assert!(diagnostic.effective_buy_signal);
        assert!(!diagnostic.effective_sell_signal);
        assert_eq!(diagnostic.signal, "Enter Long");
        assert_eq!(diagnostic.target_qty, Some(1));
        assert_eq!(diagnostic.order_action.as_deref(), Some("Buy"));
        assert!(diagnostic.gate_reason.contains("regime flipped"));
    }

    #[test]
    fn regime_permission_diagnostic_marks_block_and_has_no_effective_target() {
        use super::super::regime_context::{
            MinuteRegimeContext, RegimeGate, RegimeMode, ReplayRegimeSweepConfig, SlopeDirection,
        };
        let context = MinuteRegimeContext {
            completion_ns: 90,
            atr100: Some(2.0),
            previous_atr100: Some(1.0),
            adx14: None,
            previous_adx14: None,
        };
        let diagnostic = diagnostic_for_regime_case(
            ReplayRegimeSweepConfig {
                enabled: true,
                mode: RegimeMode::Permission,
                gate: RegimeGate::Atr100Slope {
                    permission: SlopeDirection::Falling,
                },
            },
            Some(&context),
            false,
            0,
            None,
            "no_target",
        );

        assert_eq!(diagnostic.raw_signal, "buy");
        assert_eq!(diagnostic.effective_signal, "none");
        assert!(!diagnostic.effective_buy_signal);
        assert!(!diagnostic.effective_sell_signal);
        assert_eq!(diagnostic.signal, "Hold");
        assert_eq!(diagnostic.target_qty, None);
        assert!(diagnostic.gate_reason.contains("regime blocked"));
    }

    #[test]
    fn regime_flip_while_already_short_is_a_hold_not_a_second_entry() {
        use super::super::regime_context::{
            MinuteRegimeContext, RegimeGate, RegimeMode, ReplayRegimeSweepConfig, SlopeDirection,
        };
        let context = MinuteRegimeContext {
            completion_ns: 90,
            atr100: None,
            previous_atr100: None,
            adx14: Some(18.0),
            previous_adx14: Some(19.0),
        };
        let diagnostic = diagnostic_for_regime_case(
            ReplayRegimeSweepConfig {
                enabled: true,
                mode: RegimeMode::Orientation,
                gate: RegimeGate::Adx14Slope {
                    permission: SlopeDirection::Rising,
                    minimum: None,
                },
            },
            Some(&context),
            false,
            -1,
            None,
            "no_target",
        );

        assert_eq!(diagnostic.effective_signal, "sell");
        assert_eq!(diagnostic.signal, "Hold");
        assert_eq!(diagnostic.target_qty, None);
        assert_eq!(diagnostic.order_action, None);
        assert_eq!(diagnostic.order_qty, None);
    }

    #[test]
    fn blocked_window_diagnostic_keeps_proposal_but_reports_no_order() {
        use super::super::regime_context::ReplayRegimeSweepConfig;
        let diagnostic = diagnostic_for_regime_case(
            ReplayRegimeSweepConfig::default(),
            None,
            false,
            0,
            Some(1),
            "blocked",
        );

        assert_eq!(diagnostic.effective_signal, "buy");
        assert_eq!(diagnostic.signal, "Blocked");
        assert_eq!(diagnostic.target_qty, Some(1));
        assert_eq!(diagnostic.order_action, None);
        assert_eq!(diagnostic.order_qty, None);
    }

    fn bar(ts_ns: i64, open: f64, high: f64, low: f64, close: f64) -> Bar {
        Bar {
            ts_ns,
            open,
            high,
            low,
            close,
            volume: Some(1.0),
        }
    }

    #[test]
    fn prepared_ema_series_matches_batch_window_values() {
        let bars = (0..5_000)
            .map(|index| {
                let close = 100.0 + (index as f64 * 0.17).sin() * 3.0 + index as f64 * 0.01;
                bar(index as i64 + 1, close, close + 0.5, close - 0.5, close)
            })
            .collect::<Vec<_>>();
        let actual = build_ema_series(&bars, 17, 0);
        let config = EmaCrossConfig {
            fast_length: 17,
            slow_length: 17,
            ..EmaCrossConfig::default()
        };
        for end in [1, 17, 64, 4_096, 4_097, 4_500, bars.len()] {
            let start = end.saturating_sub(crate::tradovate::ENGINE_MARKET_BAR_LIMIT);
            let expected = config.evaluate(&bars[start..end], None).fast_ema;
            match expected {
                Some(expected) => assert_eq!(
                    actual[end - 1],
                    expected,
                    "EMA mismatch at retained-window endpoint {end}"
                ),
                None => assert!(
                    actual[end - 1].is_nan(),
                    "expected warmup NaN at retained-window endpoint {end}"
                ),
            }
        }
    }

    #[test]
    fn prepared_ema_series_resets_at_dataset_view_evaluation_boundary() {
        let bars = (0..128)
            .map(|index| {
                let close = 100.0 + (index as f64 * 0.31).sin() * 2.0;
                bar(index as i64 + 1, close, close + 0.5, close - 0.5, close)
            })
            .collect::<Vec<_>>();
        let signal_start = 64;
        let actual = build_ema_series(&bars, 17, signal_start);
        let config = EmaCrossConfig {
            fast_length: 17,
            slow_length: 17,
            ..EmaCrossConfig::default()
        };
        assert!(actual[..signal_start].iter().all(|value| value.is_nan()));
        for end in (signal_start + 1)..=bars.len() {
            let expected = config.evaluate(&bars[signal_start..end], None).fast_ema;
            match expected {
                Some(expected) => assert_eq!(
                    actual[end - 1],
                    expected,
                    "EMA mismatch at evaluation-window endpoint {end}"
                ),
                None => assert!(
                    actual[end - 1].is_nan(),
                    "expected warmup NaN at evaluation-window endpoint {end}"
                ),
            }
        }
    }

    #[test]
    fn prepared_kernel_preserves_volume_wrapper_directional_ema_gate() {
        let gate = EmaCrossoverGateConfig {
            enabled: true,
            fast_length: 34,
            slow_length: 89,
            ..EmaCrossoverGateConfig::default()
        };
        let mut strategy = crate::strategy::ExecutionStrategyConfig::default();
        strategy.native_strategy = crate::strategy::NativeStrategyKind::VolumeAdaptiveEmaCross;
        strategy.native_volume_ema_cross.ema_cross.direction_gate = gate.clone();
        let child = replay_child_with_strategy(strategy);

        assert_eq!(
            directional_gate_config(&child.resolved_strategy),
            Some(&gate)
        );
        let prepared = prepared_volume_ema_child_as_ema(&child);
        assert_eq!(prepared.resolved_strategy.native_ema.direction_gate, gate);
    }

    #[test]
    fn prepared_kernel_preserves_volume_wrapper_directional_hma_gate() {
        let gate = EmaCrossoverGateConfig {
            enabled: true,
            fast_length: 34,
            slow_length: 89,
            ..EmaCrossoverGateConfig::default()
        };
        let mut strategy = crate::strategy::ExecutionStrategyConfig::default();
        strategy.native_strategy = crate::strategy::NativeStrategyKind::VolumeAdaptiveHmaCross;
        strategy.native_volume_hma_cross.hma_cross.direction_gate = gate.clone();
        let child = replay_child_with_strategy(strategy);

        assert_eq!(
            directional_gate_config(&child.resolved_strategy),
            Some(&gate)
        );
        let prepared = prepared_hma_child_as_ema(&child);
        assert_eq!(prepared.resolved_strategy.native_ema.direction_gate, gate);
    }

    #[test]
    fn regime_orientation_candidates_start_from_raw_normal_orientation() {
        let mut strategy = crate::strategy::ExecutionStrategyConfig::default();
        strategy.native_strategy = crate::strategy::NativeStrategyKind::HmaCross;
        strategy.native_hma_cross.inverted = true;
        let mut child = replay_child_with_strategy(strategy);
        child.replay_regime_gate = super::super::regime_context::ReplayRegimeSweepConfig {
            enabled: true,
            mode: super::super::regime_context::RegimeMode::Orientation,
            gate: super::super::regime_context::RegimeGate::Atr100Slope {
                permission: super::super::regime_context::SlopeDirection::Rising,
            },
        };
        assert!(
            !prepared_hma_child_as_ema(&child)
                .resolved_strategy
                .native_ema
                .inverted
        );

        child.replay_regime_gate.enabled = false;
        assert!(
            prepared_hma_child_as_ema(&child)
                .resolved_strategy
                .native_ema
                .inverted
        );
    }

    #[test]
    fn protection_index_matches_bar_policy_when_both_legs_hit() {
        let index = BarProtectionIndex::new(&[
            bar(1, 100.0, 103.0, 97.0, 100.0),
            bar(2, 100.0, 101.0, 99.0, 100.0),
        ]);
        let conservative = index.first_fixed_hit(
            0,
            ProtectionSide::Long,
            Some(102.0),
            Some(98.0),
            ReplayBarProtectionPolicy::Conservative,
        );
        assert_eq!(
            conservative.map(|hit| hit.reason),
            Some(ProtectionReason::StopLoss)
        );
        let optimistic = index.first_fixed_hit(
            0,
            ProtectionSide::Long,
            Some(102.0),
            Some(98.0),
            ReplayBarProtectionPolicy::Optimistic,
        );
        assert_eq!(
            optimistic.map(|hit| hit.reason),
            Some(ProtectionReason::TakeProfit)
        );
        let nearest = index.first_fixed_hit(
            0,
            ProtectionSide::Long,
            Some(101.0),
            Some(96.0),
            ReplayBarProtectionPolicy::NearestOpen,
        );
        assert_eq!(
            nearest.map(|hit| hit.reason),
            Some(ProtectionReason::TakeProfit)
        );
    }

    #[test]
    fn protection_index_returns_first_reachable_bar_and_caches_query() {
        let index = BarProtectionIndex::new(&[
            bar(1, 100.0, 100.5, 99.5, 100.0),
            bar(2, 100.0, 101.0, 99.0, 100.0),
            bar(3, 100.0, 102.0, 98.0, 100.0),
        ]);
        let first = index.first_fixed_hit(
            0,
            ProtectionSide::Short,
            Some(99.0),
            Some(101.0),
            ReplayBarProtectionPolicy::Conservative,
        );
        let second = index.first_fixed_hit(
            0,
            ProtectionSide::Short,
            Some(99.0),
            Some(101.0),
            ReplayBarProtectionPolicy::Conservative,
        );
        assert_eq!(first, second);
        assert_eq!(first.map(|hit| hit.index), Some(1));
    }

    #[test]
    fn protection_index_includes_bar_where_entry_becomes_active() {
        let index = BarProtectionIndex::new(&[
            // The preceding bar is unrelated; the query starts at the bar
            // where the deferred entry becomes active.
            bar(1, 100.0, 103.0, 97.0, 100.0),
            bar(2, 100.0, 102.0, 99.0, 100.0),
            bar(3, 100.0, 100.5, 99.5, 100.0),
        ]);
        let hit = index.first_fixed_hit(
            1,
            ProtectionSide::Long,
            Some(101.0),
            Some(98.0),
            ReplayBarProtectionPolicy::Conservative,
        );
        assert_eq!(hit.map(|value| value.index), Some(1));
        assert_eq!(
            hit.map(|value| value.reason),
            Some(ProtectionReason::TakeProfit)
        );
    }
}
