//! Raw-trade signal quality research. This path is isolated from policy training
//! and never reads the reserved Aug 20–25 holdout source.

use super::*;
use anyhow::{Context, Result, bail};
use chrono::Datelike;
use midas_env::supervised::{
    IndicatorKind, SupervisedBars, SupervisedConfig, SupervisedEvent, causal_indicator_values,
    prepare_bar_features, prepare_events,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

const HORIZONS: [usize; 6] = [5, 10, 20, 50, 100, 0]; // zero means next crossover
const TIME_HORIZONS_SECONDS: [usize; 4] = [300, 900, 3600, 14400];
const ATR_BARRIERS: [f64; 5] = [0.5, 1.0, 1.5, 2.0, 3.0];
const SLIPPAGE_TICKS: [f64; 6] = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0];
const BAR_SCHEMES: [(&str, f64); 8] = [
    ("minute", 1.0),
    ("minute", 5.0),
    ("tick", 500.0),
    ("tick", 1000.0),
    ("volume", 500.0),
    ("volume", 1000.0),
    ("range", 4.0),
    ("range", 16.0),
];
const CONTINUOUS_HORIZONS: [usize; 6] = [1, 5, 10, 20, 30, 60];

#[derive(Debug, Clone)]
struct EventQuality {
    event: SupervisedEvent,
    entry_row: usize,
    entry_tick: usize,
    exit_tick: usize,
    session_last_row: usize,
    atr: f64,
    hist_vol: f64,
    excursions: Vec<Option<Excursion>>,
    time_excursions: Vec<Option<Excursion>>,
    barriers: Vec<[BarrierResult; 2]>,
    asymmetric_barriers: Option<[BarrierResult; 2]>,
    asymmetric_tp_atr: Option<f64>,
    asymmetric_sl_atr: Option<f64>,
    normal_gross: f64,
    inverted_gross: f64,
    holding_ms: i64,
    features: Vec<f64>,
}

#[derive(Debug, Clone, Copy, Default)]
struct Excursion {
    mfe_ticks: f64,
    mae_ticks: f64,
    mfe_atr: f64,
    mae_atr: f64,
    mfe_histvol: f64,
    mae_histvol: f64,
    time_to_mfe_ms: i64,
    time_to_mae_ms: i64,
    favorable_first: i8,
}

#[derive(Debug, Clone, Copy, Default)]
struct BarrierResult {
    outcome: i8, // +1 profit first, -1 loss first, 0 timeout/no touch
    hit_ms: i64,
    exit_ticks: f64,
}

#[derive(Debug, Clone, Default)]
struct Trade {
    side: i8,
    entry_price: f64,
    entry_tick: usize,
    exit_price: f64,
    exit_tick: usize,
    gross: f64,
    commission: f64,
    slippage: f64,
    net: f64,
    holding_seconds: f64,
    mfe_ticks: f64,
    mae_ticks: f64,
}

#[derive(Debug, Clone, Serialize)]
struct CostSummary {
    bar_kind: String,
    bar_value: f64,
    slippage_ticks_per_side: f64,
    signals: usize,
    executed_trades: usize,
    contract_round_trips: usize,
    fills: usize,
    gross_pnl: f64,
    commissions: f64,
    slippage_cost: f64,
    net_pnl: f64,
    net_expectancy_per_trade: f64,
    gross_per_trade: f64,
    commissions_per_trade: f64,
    slippage_per_trade: f64,
    average_holding_seconds: f64,
    average_mfe_ticks: f64,
    average_mae_ticks: f64,
    average_signal_mfe_ticks: f64,
    average_signal_mae_ticks: f64,
    break_even_cost_ticks_per_side_before_commission: f64,
    break_even_round_trip_cost_usd: f64,
    break_even_slippage_ticks_per_side_after_commission: f64,
    profit_factor: Option<f64>,
    max_drawdown: f64,
    normal_raw_print_path_max_drawdown: Option<f64>,
    inverted_raw_print_path_max_drawdown: Option<f64>,
    normal_event_expectancy: f64,
    inverted_event_expectancy: f64,
    normal_event_mean_session_block_ci_low: f64,
    normal_event_mean_session_block_ci_high: f64,
    normal_portfolio_mean_session_block_ci_low: f64,
    normal_portfolio_mean_session_block_ci_high: f64,
    normal_trade_expectancy_session_block_ci_low: f64,
    normal_trade_expectancy_session_block_ci_high: f64,
    unconstrained_oracle_pnl: f64,
    portfolio_constrained_oracle_pnl: f64,
    always_normal_fraction_of_oracle_pct: f64,
    always_inverted_fraction_of_oracle_pct: f64,
    normal_portfolio_fraction_of_constrained_oracle_pct: f64,
    unconstrained_oracle_mean_session_block_ci_low: f64,
    unconstrained_oracle_mean_session_block_ci_high: f64,
    profitable_opportunity_pct: f64,
    neither_direction_profitable_pct: f64,
    oracle_top_1pct_pnl_share: f64,
    oracle_top_5pct_pnl_share: f64,
    oracle_top_10pct_pnl_share: f64,
    oracle_top_20pct_pnl_share: f64,
    event_based_normal_net_pnl: f64,
    raw_event_counterfactual_normal_net_pnl: f64,
    raw_portfolio_normal_net_pnl: f64,
    event_vs_raw_event_pnl_difference: f64,
    event_vs_raw_portfolio_pnl_difference: f64,
}

#[derive(Debug, Clone, Serialize)]
struct RunSummary {
    schema: &'static str,
    source: String,
    source_sha256: String,
    source_start_utc: String,
    source_end_utc: String,
    source_ticks: usize,
    instrument: String,
    contract: String,
    tick_size: f64,
    contract_multiplier: f64,
    round_trip_commission_usd: f64,
    crossover: String,
    feature_schema: String,
    feature_count: usize,
    reserved_final_holdout_untouched: bool,
    exploratory_source_previously_used_for_model_selection: bool,
    execution_data_limitations: &'static str,
    notes: Vec<String>,
    costs: Vec<CostSummary>,
}

pub(super) fn run(args: super::SignalQualityArgs) -> Result<()> {
    if args.bootstrap_samples < 100 {
        bail!("--bootstrap-samples must be at least 100");
    }
    if args.max_holding_bars == 0 {
        bail!("--max-holding-bars must be positive");
    }
    if args.take_profit_atr.is_some() != args.stop_loss_atr.is_some() {
        bail!("--take-profit-atr and --stop-loss-atr must be provided together");
    }
    if args
        .take_profit_atr
        .is_some_and(|x| !x.is_finite() || x <= 0.0)
        || args
            .stop_loss_atr
            .is_some_and(|x| !x.is_finite() || x <= 0.0)
    {
        bail!("triple-barrier ATR multiples must be finite and positive");
    }
    if args.output_dir.exists() {
        bail!(
            "refusing to overwrite existing signal-quality output directory {}",
            args.output_dir.display()
        );
    }
    fs::create_dir_all(&args.output_dir)?;
    let (mut config, config_has_multiplier) = if let Some(path) = &args.config {
        super::read_config(path)?
    } else {
        (SupervisedConfig::default(), false)
    };
    if let Some(value) = args.contract_multiplier {
        config.contract_multiplier = value;
    } else if !config_has_multiplier {
        config.contract_multiplier =
            midas_env::supervised::standard_contract_multiplier(&args.instrument, &args.contract)
                .ok_or_else(|| {
                anyhow::anyhow!("unknown instrument/contract; supply --contract-multiplier")
            })?;
    }
    if let Some(value) = args.round_trip_cost {
        config.round_trip_cost = value;
    }
    let tick_size = args
        .tick_size
        .or_else(|| midas_env::supervised::standard_tick_size(&args.instrument, &args.contract))
        .ok_or_else(|| anyhow::anyhow!("unknown tick size; supply --tick-size"))?;
    if !tick_size.is_finite()
        || tick_size <= 0.0
        || !config.contract_multiplier.is_finite()
        || config.contract_multiplier <= 0.0
    {
        bail!("tick size and contract multiplier must be finite and positive");
    }
    config.validate()?;

    // One raw source load creates the full ordered print tape. All alternate
    // bars below are reaggregated in memory from these same prints.
    let loaded = super::load_source(
        &args.input,
        None,
        false,
        &config.session_timezone,
        "minute",
        1.0,
        None,
        Some(tick_size),
    )
    .context("load raw trade source as one-minute bars")?;
    let raw = loaded
        .raw_trades
        .as_ref()
        .context("signal-quality requires raw Databento trades")?;
    if raw.price.len() < 100
        || raw.timestamp_ns.len() != raw.price.len()
        || raw.size.len() != raw.price.len()
    {
        bail!("raw source is empty, has fewer than 100 prints, or has inconsistent trade columns");
    }
    if raw.timestamp_ns.windows(2).any(|w| w[1] < w[0]) || raw.price.iter().any(|v| !v.is_finite())
    {
        bail!("raw trade tape is unordered or contains non-finite prices");
    }

    let source_hash = super::sha256_file(&args.input)?;
    let source_start = utc_string(raw.timestamp_ns[0]);
    let source_end = utc_string(*raw.timestamp_ns.last().unwrap());
    let feature_names = config.feature_names();
    let raw_session_ids = raw_session_ids(&raw.timestamp_ns, &config)?;
    write_source_session_csv(
        &args.output_dir.join("source-sessions.csv"),
        raw,
        &raw_session_ids,
    )?;
    let selected_schemes = if args.schemes.is_empty() {
        BAR_SCHEMES.to_vec()
    } else {
        let mut selected = Vec::new();
        for requested in &args.schemes {
            let (kind, value) = requested.split_once(':').ok_or_else(|| {
                anyhow::anyhow!("invalid --scheme {requested:?}; expected KIND:VALUE")
            })?;
            let value = value
                .parse::<f64>()
                .map_err(|_| anyhow::anyhow!("invalid numeric value in --scheme {requested:?}"))?;
            let scheme = BAR_SCHEMES
                .iter()
                .find(|(candidate_kind, candidate_value)| {
                    *candidate_kind == kind && (*candidate_value - value).abs() < 1e-9
                })
                .copied()
                .ok_or_else(|| {
                    anyhow::anyhow!("unsupported signal-quality scheme {requested:?}")
                })?;
            if selected.contains(&scheme) {
                bail!("duplicate --scheme {requested:?}");
            }
            selected.push(scheme);
        }
        selected
    };
    let mut all_costs = Vec::new();
    let mut all_bar_rows = Vec::new();
    let mut primary_notes = vec![format!(
        "bar schemes in this run: {}",
        selected_schemes
            .iter()
            .map(|(kind, value)| format!("{kind}:{value}"))
            .collect::<Vec<_>>()
            .join(",")
    )];
    for (kind, value) in selected_schemes {
        let mut scheme_config = config.clone();
        scheme_config.bar_kind = kind.to_string();
        scheme_config.bar_value = value;
        scheme_config.validate()?;
        let (bars, bar_ends) = if kind == "minute" && value == 1.0 {
            (
                loaded.bars.clone(),
                loaded
                    .raw_trade_bar_end_indices
                    .clone()
                    .context("one-minute raw bar boundaries missing")?,
            )
        } else {
            aggregate_raw(raw, &raw_session_ids, kind, value, tick_size)?
        };
        if bars.close.len() < config.trigger_slow + 10 || bars.close.len() != bar_ends.len() {
            continue;
        }
        let events = prepare_events(&bars, &scheme_config)?;
        let events = super::retain_complete_sessions(events, &bars, &scheme_config)?;
        if events.len() < 20 {
            primary_notes.push(format!(
                "{kind}:{value} skipped: only {} complete-session signals",
                events.len()
            ));
            continue;
        }
        let atr = causal_indicator_values(&bars, IndicatorKind::Atr, scheme_config.atr_period)?;
        let atr_fast = causal_indicator_values(&bars, IndicatorKind::Atr, 5)?;
        let atr_slow = causal_indicator_values(&bars, IndicatorKind::Atr, 30)?;
        let fast = causal_indicator_values(
            &bars,
            scheme_config.trigger_kind,
            scheme_config.trigger_fast,
        )?;
        let slow = causal_indicator_values(
            &bars,
            scheme_config.trigger_kind,
            scheme_config.trigger_slow,
        )?;
        let hist_vol = historical_volatility(&bars.close, 100);
        if kind == "minute" && value == 1.0 {
            write_continuous_state_csv(
                &args.output_dir.join("market-state-minute-1.csv"),
                &bars,
                &scheme_config,
                &atr,
                &hist_vol,
                tick_size,
            )?;
        }
        let qualities = analyze_events(
            &events,
            &bars,
            raw,
            &bar_ends,
            &atr,
            &hist_vol,
            &feature_names,
            tick_size,
            scheme_config.contract_multiplier,
            args.take_profit_atr,
            args.stop_loss_atr,
            args.max_holding_bars,
        )?;
        let scheme_id = format!("{}-{}", kind, value as usize);
        write_event_csv(
            &args.output_dir.join(format!("events-{scheme_id}.csv")),
            &qualities,
            &feature_names,
            raw,
            kind,
            value,
            tick_size,
            scheme_config.contract_multiplier,
            scheme_config.round_trip_cost,
        )?;
        write_barrier_csv(
            &args.output_dir.join(format!("barriers-{scheme_id}.csv")),
            &qualities,
            kind,
            value,
            tick_size,
            scheme_config.contract_multiplier,
            scheme_config.round_trip_cost,
        )?;
        write_regime_csv(
            &args.output_dir.join(format!("regimes-{scheme_id}.csv")),
            &qualities,
            kind,
            value,
            tick_size,
            scheme_config.contract_multiplier,
            scheme_config.round_trip_cost,
            &scheme_config.session_timezone,
        )?;
        let (cost_rows, bar_row) = analyze_scheme_costs(
            &qualities,
            &events,
            raw,
            &bar_ends,
            &bars,
            &fast,
            &slow,
            &scheme_id,
            kind,
            value,
            tick_size,
            scheme_config.contract_multiplier,
            scheme_config.round_trip_cost,
            args.bootstrap_samples,
            args.seed,
        )?;
        all_costs.extend(cost_rows);
        all_bar_rows.push(bar_row);
        if kind == "minute" && value == 1.0 {
            write_timing_csv(
                &args.output_dir.join("entry-timing-minute-1.csv"),
                &qualities,
                &events,
                raw,
                &bar_ends,
                &bars,
                &fast,
                &slow,
                &atr,
                &atr_fast,
                &atr_slow,
                tick_size,
                scheme_config.contract_multiplier,
                scheme_config.round_trip_cost,
            )?;
        }
        eprintln!(
            "signal-quality {scheme_id}: {} complete-session signals across {} bars",
            qualities.len(),
            bars.close.len()
        );
    }
    write_cost_csv(&args.output_dir.join("execution-costs.csv"), &all_costs)?;
    write_bar_comparison_csv(&args.output_dir.join("bar-construction.csv"), &all_bar_rows)?;
    let summary = RunSummary {
        schema: "signal-quality-research-v1",
        source: args.input.display().to_string(),
        source_sha256: source_hash,
        source_start_utc: source_start,
        source_end_utc: source_end,
        source_ticks: raw.price.len(),
        instrument: args.instrument,
        contract: args.contract,
        tick_size,
        contract_multiplier: config.contract_multiplier,
        round_trip_commission_usd: config.round_trip_cost,
        crossover: format!(
            "{:?}{}x{:?}{}",
            config.trigger_kind, config.trigger_fast, config.trigger_kind, config.trigger_slow
        ),
        feature_schema: config.feature_schema(),
        feature_count: feature_names.len(),
        reserved_final_holdout_untouched: true,
        exploratory_source_previously_used_for_model_selection: true,
        execution_data_limitations: "Print-only trades; no bid/ask, queue position, partial fills, or broker routing. Slippage is an average cost assumption, not an exchange price. Tick order resolves only the observed print path.",
        notes: {
            let mut notes = vec![
                "The selected source ends before the reserved Aug 20–25 final holdout; no holdout file was opened.".to_string(),
                "This historical source overlaps earlier project research and is exploratory, not fresh confirmation.".to_string(),
                "The per-event oracle ignores portfolio state; the portfolio-constrained oracle uses a hindsight dynamic program with one position and session flattening.".to_string(),
                "Fractional slippage values are expected average per-side costs and do not create off-tick fill prices.".to_string(),
            ];
            notes.extend(primary_notes);
            notes
        },
        costs: all_costs,
    };
    write_json_new(&args.output_dir.join("summary.json"), &summary)?;
    Ok(())
}

fn aggregate_raw(
    raw: &super::RawTradeData,
    session_ids: &[i32],
    kind: &str,
    value: f64,
    tick: f64,
) -> Result<(SupervisedBars, Vec<usize>)> {
    let rows: Vec<(i64, f64, f64, f64, f64, f64)>;
    let ends: Vec<usize>;
    match kind {
        "range" => {
            let mut out = Vec::new();
            let mut boundaries = Vec::new();
            let mut start = 0;
            while start < raw.price.len() {
                let key = session_ids[start];
                let mut stop = start + 1;
                while stop < raw.price.len() && session_ids[stop] == key {
                    stop += 1;
                }
                let (part, part_ends) = super::aggregate_range_trades(
                    &raw.timestamp_ns[start..stop],
                    &raw.price[start..stop],
                    &raw.size[start..stop],
                    tick,
                    value,
                )?;
                out.extend(part);
                boundaries.extend(part_ends.into_iter().map(|x| x + start));
                start = stop;
            }
            rows = out;
            ends = boundaries;
        }
        "tick" => {
            if !value.is_finite() || value < 1.0 || value.fract().abs() > 1e-9 {
                bail!("tick bar value must be a positive integer");
            }
            let n = value as usize;
            let mut out = Vec::with_capacity(raw.price.len() / n + 1);
            let mut boundaries = Vec::with_capacity(out.capacity());
            let mut seg = 0;
            while seg < raw.price.len() {
                let key = session_ids[seg];
                let mut seg_end = seg + 1;
                while seg_end < raw.price.len() && session_ids[seg_end] == key {
                    seg_end += 1;
                }
                for start in (seg..seg_end).step_by(n) {
                    let end = (start + n).min(seg_end);
                    let slice = &raw.price[start..end];
                    out.push((
                        raw.timestamp_ns[start],
                        slice[0],
                        slice.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                        slice.iter().copied().fold(f64::INFINITY, f64::min),
                        *slice.last().unwrap(),
                        raw.size[start..end].iter().sum(),
                    ));
                    boundaries.push(end);
                }
                seg = seg_end;
            }
            rows = out;
            ends = boundaries;
        }
        "volume" => {
            if !value.is_finite() || value <= 0.0 {
                bail!("volume bar value must be positive");
            }
            let mut out = Vec::new();
            let mut boundaries = Vec::new();
            let mut current_key = i32::MIN;
            let mut current: Option<(i64, f64, f64, f64, f64, f64)> = None;
            let mut current_volume = 0.0;
            for (i, ((timestamp, price), size)) in raw
                .timestamp_ns
                .iter()
                .zip(&raw.price)
                .zip(&raw.size)
                .enumerate()
            {
                let key = session_ids[i];
                if key != current_key {
                    if let Some(bar) = current.take() {
                        out.push(bar);
                        boundaries.push(i);
                    }
                    current_volume = 0.0;
                    current_key = key;
                }
                let mut remaining = size.max(0.0);
                while remaining > 0.0 {
                    if current.is_none() {
                        current = Some((*timestamp, *price, *price, *price, *price, 0.0));
                        current_volume = 0.0;
                    }
                    let consumed = remaining.min((value - current_volume).max(f64::EPSILON));
                    if let Some(bar) = current.as_mut() {
                        bar.0 = *timestamp;
                        bar.2 = bar.2.max(*price);
                        bar.3 = bar.3.min(*price);
                        bar.4 = *price;
                        bar.5 += consumed;
                    }
                    current_volume += consumed;
                    remaining -= consumed;
                    if current_volume >= value - 1e-9 {
                        out.push(current.take().unwrap());
                        boundaries.push(i + 1);
                        current_volume = 0.0;
                    }
                }
            }
            if let Some(bar) = current {
                out.push(bar);
                boundaries.push(raw.price.len());
            }
            rows = out;
            ends = boundaries;
        }
        "minute" => {
            if !value.is_finite() || value <= 0.0 {
                bail!("minute bar value must be positive");
            }
            let interval = (value * 60_000_000_000.0).round() as i64;
            let mut out: Vec<(i64, f64, f64, f64, f64, f64)> = Vec::new();
            let mut boundaries: Vec<usize> = Vec::new();
            let mut last_session_id = i32::MIN;
            for (i, ((timestamp, price), size)) in raw
                .timestamp_ns
                .iter()
                .zip(&raw.price)
                .zip(&raw.size)
                .enumerate()
            {
                let bucket = timestamp.div_euclid(interval) * interval;
                if let Some(last) = out.last_mut() {
                    if last.0 == bucket && last_session_id == session_ids[i] {
                        last.2 = last.2.max(*price);
                        last.3 = last.3.min(*price);
                        last.4 = *price;
                        last.5 += *size;
                        *boundaries.last_mut().unwrap() = i + 1;
                        continue;
                    }
                }
                out.push((bucket, *price, *price, *price, *price, *size));
                boundaries.push(i + 1);
                last_session_id = session_ids[i];
            }
            rows = out;
            ends = boundaries;
        }
        other => bail!("unsupported bar kind {other}"),
    }
    if rows.len() < 2 {
        bail!("bar aggregation produced fewer than two rows");
    }
    let mut rows = rows;
    super::make_timestamps_strictly_increasing(&mut rows);
    Ok((
        SupervisedBars {
            timestamp_ns: rows.iter().map(|x| x.0).collect(),
            open: rows.iter().map(|x| x.1).collect(),
            high: rows.iter().map(|x| x.2).collect(),
            low: rows.iter().map(|x| x.3).collect(),
            close: rows.iter().map(|x| x.4).collect(),
            volume: rows.iter().map(|x| x.5).collect(),
        },
        ends,
    ))
}

fn raw_session_ids(timestamps: &[i64], config: &SupervisedConfig) -> Result<Vec<i32>> {
    let tz = config
        .session_timezone
        .parse::<chrono_tz::Tz>()
        .context("parse session timezone")?;
    let start = chrono::NaiveTime::from_hms_opt(config.session_start_hour, 0, 0)
        .context("invalid session start hour")?;
    let end = chrono::NaiveTime::from_hms_opt(config.session_end_hour, 0, 0)
        .context("invalid session end hour")?;
    let mut keys = Vec::with_capacity(timestamps.len());
    for ns in timestamps {
        let dt = chrono::DateTime::<Utc>::from_timestamp(
            ns.div_euclid(1_000_000_000),
            ns.rem_euclid(1_000_000_000) as u32,
        )
        .context("raw timestamp outside chrono range")?
        .with_timezone(&tz);
        let date = dt.date_naive();
        let time = dt.time();
        let session_date = if start == end {
            Some(date)
        } else if start < end {
            if time >= start && time < end {
                Some(date)
            } else {
                None
            }
        } else if time >= start {
            Some(date + chrono::Duration::days(1))
        } else if time < end {
            Some(date)
        } else {
            None
        };
        keys.push(session_date.map(|day| day.num_days_from_ce()).unwrap_or(0));
    }
    Ok(keys)
}

fn write_source_session_csv(
    path: &Path,
    raw: &super::RawTradeData,
    session_ids: &[i32],
) -> Result<()> {
    let mut sessions = BTreeMap::<i32, (usize, usize, usize)>::new();
    let mut outside_session = 0usize;
    for (i, session_id) in session_ids.iter().copied().enumerate() {
        if session_id == 0 {
            outside_session += 1;
            continue;
        }
        let record = sessions.entry(session_id).or_insert((0, i, i));
        record.0 += 1;
        record.2 = i;
    }
    let mut file = BufWriter::new(File::create(path)?);
    writeln!(
        file,
        "session_id,first_print_utc,last_print_utc,raw_prints,elapsed_minutes,prints_outside_session"
    )?;
    for (session_id, (count, first, last)) in sessions {
        let elapsed = (raw.timestamp_ns[last] - raw.timestamp_ns[first]) as f64 / 60_000_000_000.0;
        writeln!(
            file,
            "{},{},{},{},{:.3},{}",
            session_id,
            utc_string(raw.timestamp_ns[first]),
            utc_string(raw.timestamp_ns[last]),
            count,
            elapsed,
            outside_session
        )?;
    }
    Ok(())
}

fn write_continuous_state_csv(
    path: &Path,
    bars: &SupervisedBars,
    config: &SupervisedConfig,
    atr: &[f64],
    hist_vol: &[f64],
    tick: f64,
) -> Result<()> {
    let feature_names = config.feature_names();
    let rows = prepare_bar_features(bars, config)?;
    let mut file = BufWriter::new(File::create(path)?);
    let mut header = vec![
        "row_idx".to_string(),
        "timestamp_utc".to_string(),
        "timestamp_ns".to_string(),
        "session_id".to_string(),
        "ready".to_string(),
        "cross_direction".to_string(),
        "open".to_string(),
        "high".to_string(),
        "low".to_string(),
        "close".to_string(),
        "volume".to_string(),
        "atr_price".to_string(),
        "historical_volatility_price".to_string(),
    ];
    header.extend(feature_names.iter().map(|name| format!("feature_{name}")));
    for horizon in CONTINUOUS_HORIZONS {
        header.extend([
            format!("fwd_{horizon}_bars_elapsed_seconds"),
            format!("fwd_{horizon}_bars_return_ticks"),
            format!("fwd_{horizon}_bars_return_atr"),
            format!("fwd_{horizon}_bars_mfe_ticks"),
            format!("fwd_{horizon}_bars_mae_ticks"),
            format!("fwd_{horizon}_bars_mfe_atr"),
            format!("fwd_{horizon}_bars_mae_atr"),
        ]);
    }
    writeln!(file, "{}", header.join(","))?;

    for (i, row) in rows.iter().enumerate() {
        let mut cells = vec![
            i.to_string(),
            utc_string(bars.timestamp_ns[i]),
            bars.timestamp_ns[i].to_string(),
            row.session_id.clone().unwrap_or_default(),
            row.ready.to_string(),
            row.cross_direction.unwrap_or(0).to_string(),
            csv_number(bars.open[i]),
            csv_number(bars.high[i]),
            csv_number(bars.low[i]),
            csv_number(bars.close[i]),
            csv_number(bars.volume[i]),
            csv_number(atr[i]),
            csv_number(hist_vol[i]),
        ];
        cells.extend(feature_names.iter().map(|name| {
            row.features
                .get(name)
                .copied()
                .map(csv_number)
                .unwrap_or_default()
        }));
        for horizon in CONTINUOUS_HORIZONS {
            let target = i.saturating_add(horizon);
            if row.session_id.is_none()
                || target >= bars.close.len()
                || rows[target].session_id != row.session_id
                || (i + 1..=target).any(|j| rows[j].session_id != row.session_id)
            {
                cells.extend((0..7).map(|_| String::new()));
                continue;
            }
            let start = i + 1;
            let max_high = bars.high[start..=target]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let min_low = bars.low[start..=target]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let delta = bars.close[target] - bars.close[i];
            let mfe = (max_high - bars.close[i]).max(0.0);
            let mae = (bars.close[i] - min_low).max(0.0);
            let atr_now = atr[i];
            let values = [
                (bars.timestamp_ns[target] - bars.timestamp_ns[i]) as f64 / 1_000_000_000.0,
                delta / tick,
                if atr_now > 0.0 {
                    delta / atr_now
                } else {
                    f64::NAN
                },
                mfe / tick,
                mae / tick,
                if atr_now > 0.0 {
                    mfe / atr_now
                } else {
                    f64::NAN
                },
                if atr_now > 0.0 {
                    mae / atr_now
                } else {
                    f64::NAN
                },
            ];
            cells.extend(values.into_iter().map(csv_number));
        }
        writeln!(file, "{}", cells.join(","))?;
    }
    Ok(())
}

fn analyze_events(
    events: &[SupervisedEvent],
    bars: &SupervisedBars,
    raw: &super::RawTradeData,
    ends: &[usize],
    atr: &[f64],
    hist: &[f64],
    feature_names: &[String],
    tick: f64,
    multiplier: f64,
    asym_tp: Option<f64>,
    asym_sl: Option<f64>,
    max_holding_bars: usize,
) -> Result<Vec<EventQuality>> {
    let mut session_last = BTreeMap::<String, usize>::new();
    for event in events {
        if event.terminal_event {
            session_last.insert(event.session_id.clone(), event.interval_end_row_idx);
        }
    }
    let mut out = Vec::with_capacity(events.len());
    for (i, event) in events.iter().enumerate() {
        let entry_row = event.row_idx + 1;
        if entry_row >= bars.close.len() {
            continue;
        }
        let entry_tick = bar_start(ends, entry_row)?;
        let session_last_row = *session_last
            .get(&event.session_id)
            .context("event session has no terminal row")?;
        let terminal = event.terminal_event;
        let exit_tick = if terminal {
            ends.get(session_last_row)
                .copied()
                .unwrap_or(raw.price.len())
                .saturating_sub(1)
        } else if let Some(next) = events
            .get(i + 1)
            .filter(|next| next.session_id == event.session_id)
        {
            bar_start(ends, next.row_idx + 1)?
        } else {
            continue;
        };
        if entry_tick >= raw.price.len()
            || entry_tick >= ends[entry_row]
            || exit_tick >= raw.price.len()
            || entry_tick > exit_tick
        {
            continue;
        }
        let entry_price = raw.price[entry_tick];
        let event_atr = atr.get(event.row_idx).copied().unwrap_or(f64::NAN);
        if !event_atr.is_finite() || event_atr <= 0.0 {
            continue;
        }
        let hv = hist.get(event.row_idx).copied().unwrap_or(f64::NAN);
        let mut excursions = Vec::with_capacity(HORIZONS.len());
        for horizon in HORIZONS {
            let end_exclusive = if horizon == 0 {
                exit_tick.saturating_add(1)
            } else {
                let last_row = entry_row.saturating_add(horizon - 1);
                if last_row > session_last_row {
                    excursions.push(None);
                    continue;
                }
                ends.get(last_row).copied().unwrap_or(raw.price.len())
            }
            .min(raw.price.len());
            excursions.push(calc_excursion(
                raw,
                entry_tick,
                end_exclusive,
                entry_price,
                event.raw_direction,
                tick,
                event_atr,
                hv,
            ));
        }
        let session_end_exclusive = ends
            .get(session_last_row)
            .copied()
            .unwrap_or(raw.price.len())
            .min(raw.price.len());
        let mut time_excursions = Vec::with_capacity(TIME_HORIZONS_SECONDS.len());
        for seconds in TIME_HORIZONS_SECONDS {
            let deadline =
                raw.timestamp_ns[entry_tick].saturating_add(seconds as i64 * 1_000_000_000);
            let end = raw
                .timestamp_ns
                .partition_point(|timestamp| *timestamp <= deadline)
                .min(session_end_exclusive);
            time_excursions.push(calc_excursion(
                raw,
                entry_tick,
                end,
                entry_price,
                event.raw_direction,
                tick,
                event_atr,
                hv,
            ));
        }
        let barrier_end = ends
            .get(
                entry_row
                    .saturating_add(max_holding_bars.saturating_sub(1))
                    .min(session_last_row),
            )
            .copied()
            .unwrap_or(raw.price.len())
            .min(raw.price.len());
        let barriers = ATR_BARRIERS
            .map(|multiple| {
                [
                    calc_barrier(
                        raw,
                        entry_tick,
                        barrier_end,
                        entry_price,
                        event.raw_direction,
                        event_atr * multiple,
                        tick,
                        raw.timestamp_ns[entry_tick],
                    ),
                    calc_barrier(
                        raw,
                        entry_tick,
                        barrier_end,
                        entry_price,
                        -event.raw_direction,
                        event_atr * multiple,
                        tick,
                        raw.timestamp_ns[entry_tick],
                    ),
                ]
            })
            .to_vec();
        let asymmetric_barriers = match (asym_tp, asym_sl) {
            (Some(tp), Some(sl)) => Some([
                calc_asymmetric_barrier(
                    raw,
                    entry_tick,
                    barrier_end,
                    entry_price,
                    event.raw_direction,
                    event_atr * tp,
                    event_atr * sl,
                    tick,
                    raw.timestamp_ns[entry_tick],
                ),
                calc_asymmetric_barrier(
                    raw,
                    entry_tick,
                    barrier_end,
                    entry_price,
                    -event.raw_direction,
                    event_atr * tp,
                    event_atr * sl,
                    tick,
                    raw.timestamp_ns[entry_tick],
                ),
            ]),
            _ => None,
        };
        let exit_price = raw.price[exit_tick];
        let delta = exit_price - entry_price;
        let normal_gross = event.raw_direction as f64 * delta * multiplier;
        let inverted_gross = -normal_gross;
        let holding_ms = (raw.timestamp_ns[exit_tick] - raw.timestamp_ns[entry_tick]) / 1_000_000;
        let features = feature_names
            .iter()
            .map(|name| event.features.get(name).copied().unwrap_or(0.0))
            .collect::<Vec<_>>();
        out.push(EventQuality {
            event: event.clone(),
            entry_row,
            entry_tick,
            exit_tick,
            session_last_row,
            atr: event_atr,
            hist_vol: hv,
            excursions,
            time_excursions,
            barriers,
            asymmetric_barriers,
            asymmetric_tp_atr: asym_tp,
            asymmetric_sl_atr: asym_sl,
            normal_gross,
            inverted_gross,
            holding_ms,
            features,
        });
    }
    Ok(out)
}

fn calc_excursion(
    raw: &super::RawTradeData,
    start: usize,
    end: usize,
    entry: f64,
    normal_side: i8,
    tick: f64,
    atr: f64,
    hv: f64,
) -> Option<Excursion> {
    if start >= end || end > raw.price.len() {
        return None;
    }
    let mut high_i = start;
    let mut low_i = start;
    for i in start + 1..end {
        if raw.price[i] > raw.price[high_i] {
            high_i = i;
        }
        if raw.price[i] < raw.price[low_i] {
            low_i = i;
        }
    }
    let long_mfe = (raw.price[high_i] - entry).max(0.0);
    let long_mae = (entry - raw.price[low_i]).max(0.0);
    let (mfe, mae, mfe_i, mae_i) = if normal_side > 0 {
        (long_mfe, long_mae, high_i, low_i)
    } else {
        (long_mae, long_mfe, low_i, high_i)
    };
    let t_mfe = (raw.timestamp_ns[mfe_i] - raw.timestamp_ns[start]) / 1_000_000;
    let t_mae = (raw.timestamp_ns[mae_i] - raw.timestamp_ns[start]) / 1_000_000;
    Some(Excursion {
        mfe_ticks: mfe / tick,
        mae_ticks: mae / tick,
        mfe_atr: mfe / atr,
        mae_atr: mae / atr,
        mfe_histvol: if hv > 0.0 { mfe / hv } else { f64::NAN },
        mae_histvol: if hv > 0.0 { mae / hv } else { f64::NAN },
        time_to_mfe_ms: t_mfe,
        time_to_mae_ms: t_mae,
        favorable_first: if mfe_i < mae_i {
            1
        } else if mae_i < mfe_i {
            -1
        } else {
            0
        },
    })
}

fn calc_barrier(
    raw: &super::RawTradeData,
    start: usize,
    end: usize,
    entry: f64,
    side: i8,
    distance: f64,
    tick: f64,
    start_ns: i64,
) -> BarrierResult {
    if start >= end || distance <= 0.0 {
        return BarrierResult::default();
    }
    let upper = entry + side as f64 * distance;
    let lower = entry - side as f64 * distance;
    for i in start..end {
        let p = raw.price[i];
        if (side > 0 && p >= upper) || (side < 0 && p <= upper) {
            return BarrierResult {
                outcome: 1,
                hit_ms: (raw.timestamp_ns[i] - start_ns) / 1_000_000,
                exit_ticks: distance / tick,
            };
        }
        if (side > 0 && p <= lower) || (side < 0 && p >= lower) {
            return BarrierResult {
                outcome: -1,
                hit_ms: (raw.timestamp_ns[i] - start_ns) / 1_000_000,
                exit_ticks: -distance / tick,
            };
        }
    }
    let exit = raw.price[end - 1];
    BarrierResult {
        outcome: 0,
        hit_ms: (raw.timestamp_ns[end - 1] - start_ns) / 1_000_000,
        exit_ticks: side as f64 * (exit - entry) / tick,
    }
}

fn calc_asymmetric_barrier(
    raw: &super::RawTradeData,
    start: usize,
    end: usize,
    entry: f64,
    side: i8,
    tp: f64,
    sl: f64,
    tick: f64,
    start_ns: i64,
) -> BarrierResult {
    if start >= end || tp <= 0.0 || sl <= 0.0 {
        return BarrierResult::default();
    }
    let profit = entry + side as f64 * tp;
    let loss = entry - side as f64 * sl;
    for i in start..end {
        let p = raw.price[i];
        if (side > 0 && p >= profit) || (side < 0 && p <= profit) {
            return BarrierResult {
                outcome: 1,
                hit_ms: (raw.timestamp_ns[i] - start_ns) / 1_000_000,
                exit_ticks: tp / tick,
            };
        }
        if (side > 0 && p <= loss) || (side < 0 && p >= loss) {
            return BarrierResult {
                outcome: -1,
                hit_ms: (raw.timestamp_ns[i] - start_ns) / 1_000_000,
                exit_ticks: -sl / tick,
            };
        }
    }
    BarrierResult {
        outcome: 0,
        hit_ms: (raw.timestamp_ns[end - 1] - start_ns) / 1_000_000,
        exit_ticks: side as f64 * (raw.price[end - 1] - entry) / tick,
    }
}

fn bar_start(ends: &[usize], row: usize) -> Result<usize> {
    if row >= ends.len() {
        bail!("bar {row} is out of range for raw boundary table");
    }
    Ok(if row == 0 { 0 } else { ends[row - 1] })
}

fn historical_volatility(close: &[f64], window: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; close.len()];
    for i in window..close.len() {
        let start = i - window + 1;
        let changes = (start..=i)
            .map(|j| close[j] - close[j - 1])
            .collect::<Vec<_>>();
        let mean = changes.iter().sum::<f64>() / changes.len() as f64;
        out[i] = (changes.iter().map(|x| (x - mean).powi(2)).sum::<f64>()
            / (changes.len() - 1).max(1) as f64)
            .sqrt();
    }
    out
}

fn utc_string(ns: i64) -> String {
    chrono::DateTime::<Utc>::from_timestamp(
        ns.div_euclid(1_000_000_000),
        ns.rem_euclid(1_000_000_000) as u32,
    )
    .map(|dt| dt.to_rfc3339())
    .unwrap_or_else(|| ns.to_string())
}

#[derive(Debug, Clone, Default)]
struct PortfolioSummary {
    executed_signals: usize,
    fills: usize,
    trades: Vec<Trade>,
    session_net: BTreeMap<String, f64>,
    session_trades: BTreeMap<String, usize>,
}

fn analyze_scheme_costs(
    qs: &[EventQuality],
    events: &[SupervisedEvent],
    raw: &super::RawTradeData,
    ends: &[usize],
    bars: &SupervisedBars,
    fast: &[f64],
    slow: &[f64],
    scheme_id: &str,
    kind: &str,
    value: f64,
    tick: f64,
    multiplier: f64,
    commission_rt: f64,
    bootstrap_samples: usize,
    seed: u64,
) -> Result<(Vec<CostSummary>, BarSummary)> {
    let mut summaries = Vec::new();
    let mut bar_summary = BarSummary {
        scheme: scheme_id.to_string(),
        bar_kind: kind.to_string(),
        bar_value: value,
        bars: bars.close.len(),
        signals: qs.len(),
        sessions: qs
            .iter()
            .map(|q| q.event.session_id.clone())
            .collect::<BTreeSet<_>>()
            .len(),
        normal_gross: 0.0,
        normal_net: 0.0,
        normal_expectancy: 0.0,
        inverted_expectancy: 0.0,
        profitable_normal_pct: 0.0,
        mean_holding_seconds: 0.0,
    };
    if qs.is_empty() {
        return Ok((summaries, bar_summary));
    }
    let normal_raw = simulate_portfolio(qs, raw, multiplier, 0.0, 0.0, tick, |q, _current| {
        q.event.raw_direction
    })?;
    for slippage in SLIPPAGE_TICKS {
        let slip_side_usd = slippage * tick * multiplier;
        let normal_events = qs
            .iter()
            .map(|q| q.normal_gross - commission_rt - 2.0 * slip_side_usd)
            .collect::<Vec<_>>();
        let inverted_events = qs
            .iter()
            .map(|q| q.inverted_gross - commission_rt - 2.0 * slip_side_usd)
            .collect::<Vec<_>>();
        let best = normal_events
            .iter()
            .zip(&inverted_events)
            .map(|(n, i)| n.max(*i).max(0.0))
            .collect::<Vec<_>>();
        let neither = normal_events
            .iter()
            .zip(&inverted_events)
            .filter(|(n, i)| **n <= 0.0 && **i <= 0.0)
            .count();
        let profitable = best.iter().filter(|v| **v > 0.0).count();
        let oracle_total = best.iter().sum::<f64>();
        let pnl_share = |top: f64| top_contribution_share(&best, top);
        let normal_stats = summarize_trades(&normal_raw.trades, commission_rt, slip_side_usd);
        let constrained_pnl =
            portfolio_oracle_pnl(qs, raw, multiplier, commission_rt, slip_side_usd)?;
        let normal_event_pnl = qs
            .iter()
            .map(|q| {
                q.event.raw_direction as f64
                    * (q.event.interval_end_price - q.event.decision_price)
                    * multiplier
                    - commission_rt
                    - 2.0 * slip_side_usd
            })
            .sum::<f64>();
        let normal_raw_event_pnl = normal_events.iter().sum::<f64>();
        let (oracle_ci_low, oracle_ci_high) =
            bootstrap_session_block_ci(qs, &best, bootstrap_samples, seed ^ (slippage.to_bits()));
        let mut session_means = BTreeMap::<String, Vec<f64>>::new();
        for (q, pnl) in qs.iter().zip(&normal_events) {
            session_means
                .entry(q.event.session_id.clone())
                .or_default()
                .push(*pnl);
        }
        let event_mean_ci = bootstrap_mean_two_session_blocks(
            &session_means
                .values()
                .map(|v| v.iter().sum::<f64>() / v.len() as f64)
                .collect::<Vec<_>>(),
            bootstrap_samples,
            seed.wrapping_add(17) ^ slippage.to_bits(),
        );
        let session_net = normal_raw
            .session_net
            .iter()
            .map(|(session, gross)| {
                let count = normal_raw.session_trades.get(session).copied().unwrap_or(0);
                (
                    session.clone(),
                    gross - count as f64 * (commission_rt + 2.0 * slip_side_usd),
                    count,
                )
            })
            .collect::<Vec<_>>();
        let (portfolio_ci_low, portfolio_ci_high) = bootstrap_mean_two_session_blocks(
            &session_net
                .iter()
                .map(|(_, net, _)| *net)
                .collect::<Vec<_>>(),
            bootstrap_samples,
            seed.wrapping_add(31) ^ slippage.to_bits(),
        );
        let (trade_ci_low, trade_ci_high) = bootstrap_mean_two_session_blocks(
            &session_net
                .iter()
                .filter(|(_, _, count)| *count > 0)
                .map(|(_, net, count)| *net / *count as f64)
                .collect::<Vec<_>>(),
            bootstrap_samples,
            seed.wrapping_add(47) ^ slippage.to_bits(),
        );
        let ntrades = normal_stats.0;
        let gross_sum = normal_stats.1;
        let commission_sum = normal_stats.2;
        let slip_sum = normal_stats.3;
        let net_sum = normal_stats.4;
        let avg_mfe = if ntrades == 0 { 0.0 } else { normal_stats.8 };
        let avg_mae = if ntrades == 0 { 0.0 } else { normal_stats.9 };
        let cross_mfe = mean(
            &qs.iter()
                .filter_map(|q| q.excursions.last().and_then(|x| *x).map(|x| x.mfe_ticks))
                .collect::<Vec<_>>(),
        );
        let cross_mae = mean(
            &qs.iter()
                .filter_map(|q| q.excursions.last().and_then(|x| *x).map(|x| x.mae_ticks))
                .collect::<Vec<_>>(),
        );
        let event_normal_capture = if oracle_total.abs() > f64::EPSILON {
            100.0 * normal_raw_event_pnl / oracle_total
        } else {
            0.0
        };
        let event_inverted_capture = if oracle_total.abs() > f64::EPSILON {
            100.0 * inverted_events.iter().sum::<f64>() / oracle_total
        } else {
            0.0
        };
        let portfolio_oracle_capture = if constrained_pnl.abs() > f64::EPSILON {
            100.0 * net_sum / constrained_pnl
        } else {
            0.0
        };
        let (normal_raw_print_path_max_drawdown, inverted_raw_print_path_max_drawdown) =
            if scheme_id == "minute-1" && slippage == 0.5 {
                let one_way_cost = commission_rt / 2.0 + slip_side_usd;
                (
                    Some(raw_print_path_max_drawdown(
                        qs,
                        raw,
                        multiplier,
                        one_way_cost,
                        |q| q.event.raw_direction,
                    )),
                    Some(raw_print_path_max_drawdown(
                        qs,
                        raw,
                        multiplier,
                        one_way_cost,
                        |q| -q.event.raw_direction,
                    )),
                )
            } else {
                (None, None)
            };
        summaries.push(CostSummary {
            bar_kind: kind.to_string(),
            bar_value: value,
            slippage_ticks_per_side: slippage,
            signals: qs.len(),
            executed_trades: ntrades,
            contract_round_trips: ntrades,
            fills: normal_raw.fills,
            gross_pnl: gross_sum,
            commissions: commission_sum,
            slippage_cost: slip_sum,
            net_pnl: net_sum,
            net_expectancy_per_trade: if ntrades == 0 {
                0.0
            } else {
                net_sum / ntrades as f64
            },
            gross_per_trade: if ntrades == 0 {
                0.0
            } else {
                gross_sum / ntrades as f64
            },
            commissions_per_trade: if ntrades == 0 {
                0.0
            } else {
                commission_sum / ntrades as f64
            },
            slippage_per_trade: if ntrades == 0 {
                0.0
            } else {
                slip_sum / ntrades as f64
            },
            average_holding_seconds: normal_stats.5,
            average_mfe_ticks: avg_mfe,
            average_mae_ticks: avg_mae,
            average_signal_mfe_ticks: cross_mfe,
            average_signal_mae_ticks: cross_mae,
            break_even_cost_ticks_per_side_before_commission: if ntrades == 0 {
                0.0
            } else {
                gross_sum / ntrades as f64 / (2.0 * tick * multiplier)
            },
            break_even_round_trip_cost_usd: if ntrades == 0 {
                0.0
            } else {
                gross_sum / ntrades as f64
            },
            break_even_slippage_ticks_per_side_after_commission: ((if ntrades == 0 {
                0.0
            } else {
                gross_sum / ntrades as f64 / (2.0 * tick * multiplier)
            }) - commission_rt
                / (2.0 * tick * multiplier)),
            profit_factor: if normal_stats.7 > 0.0 {
                Some(normal_stats.6 / normal_stats.7)
            } else if normal_stats.6 > 0.0 {
                None
            } else {
                Some(0.0)
            },
            max_drawdown: normal_stats.10,
            normal_raw_print_path_max_drawdown,
            inverted_raw_print_path_max_drawdown,
            normal_event_expectancy: mean(&normal_events),
            inverted_event_expectancy: mean(&inverted_events),
            normal_event_mean_session_block_ci_low: event_mean_ci.0,
            normal_event_mean_session_block_ci_high: event_mean_ci.1,
            normal_portfolio_mean_session_block_ci_low: portfolio_ci_low,
            normal_portfolio_mean_session_block_ci_high: portfolio_ci_high,
            normal_trade_expectancy_session_block_ci_low: trade_ci_low,
            normal_trade_expectancy_session_block_ci_high: trade_ci_high,
            unconstrained_oracle_pnl: oracle_total,
            portfolio_constrained_oracle_pnl: constrained_pnl,
            always_normal_fraction_of_oracle_pct: event_normal_capture,
            always_inverted_fraction_of_oracle_pct: event_inverted_capture,
            normal_portfolio_fraction_of_constrained_oracle_pct: portfolio_oracle_capture,
            unconstrained_oracle_mean_session_block_ci_low: oracle_ci_low,
            unconstrained_oracle_mean_session_block_ci_high: oracle_ci_high,
            profitable_opportunity_pct: 100.0 * profitable as f64 / qs.len() as f64,
            neither_direction_profitable_pct: 100.0 * neither as f64 / qs.len() as f64,
            oracle_top_1pct_pnl_share: pnl_share(0.01),
            oracle_top_5pct_pnl_share: pnl_share(0.05),
            oracle_top_10pct_pnl_share: pnl_share(0.10),
            oracle_top_20pct_pnl_share: pnl_share(0.20),
            event_based_normal_net_pnl: normal_event_pnl,
            raw_event_counterfactual_normal_net_pnl: normal_raw_event_pnl,
            raw_portfolio_normal_net_pnl: net_sum,
            event_vs_raw_event_pnl_difference: normal_raw_event_pnl - normal_event_pnl,
            event_vs_raw_portfolio_pnl_difference: net_sum - normal_event_pnl,
        });
        if slippage == 0.5 {
            bar_summary.normal_gross = gross_sum;
            bar_summary.normal_net = net_sum;
            bar_summary.normal_expectancy = mean(&normal_events);
            bar_summary.inverted_expectancy = mean(&inverted_events);
            bar_summary.profitable_normal_pct =
                100.0 * normal_events.iter().filter(|v| **v > 0.0).count() as f64 / qs.len() as f64;
            bar_summary.mean_holding_seconds = normal_stats.5;
        }
    }
    let _ = (events, ends, fast, slow);
    Ok((summaries, bar_summary))
}

// Tuple: n, gross, commission, slippage, net, hold seconds, wins, gross loss,
// MFE ticks, MAE ticks, maximum drawdown.
fn summarize_trades(
    trades: &[Trade],
    commission_rt: f64,
    slip_side: f64,
) -> (usize, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    let mut gross = 0.0;
    let mut comm = 0.0;
    let mut slip = 0.0;
    let mut net = 0.0;
    let mut hold = 0.0;
    let mut wins = 0.0;
    let mut loss = 0.0;
    let mut mfe = 0.0;
    let mut mae = 0.0;
    let mut peak: f64 = 0.0;
    let mut equity = 0.0;
    let mut dd: f64 = 0.0;
    for t in trades {
        let t_commission = commission_rt;
        let t_slippage = 2.0 * slip_side;
        let t_net = t.gross - t_commission - t_slippage;
        gross += t.gross;
        comm += t_commission;
        slip += t_slippage;
        net += t_net;
        if t_net >= 0.0 {
            wins += t_net;
        } else {
            loss += -t_net;
        }
        hold += t.holding_seconds;
        mfe += t.mfe_ticks;
        mae += t.mae_ticks;
        equity += t_net;
        peak = peak.max(equity);
        dd = dd.max(peak - equity);
    }
    let n = trades.len();
    // Raw trade excursion ticks are populated in the replay routine.
    if n == 0 {
        (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    } else {
        (
            n,
            gross,
            comm,
            slip,
            net,
            hold / n as f64,
            wins,
            loss,
            mfe / n as f64,
            mae / n as f64,
            dd,
        )
    }
}

fn simulate_portfolio<F>(
    qs: &[EventQuality],
    raw: &super::RawTradeData,
    multiplier: f64,
    commission_rt: f64,
    slip_side: f64,
    tick_size: f64,
    mut action: F,
) -> Result<PortfolioSummary>
where
    F: FnMut(&EventQuality, i8) -> i8,
{
    let mut grouped = BTreeMap::<String, Vec<&EventQuality>>::new();
    for q in qs {
        grouped
            .entry(q.event.session_id.clone())
            .or_default()
            .push(q);
    }
    let mut total = PortfolioSummary::default();
    for (session, events) in grouped {
        let mut current = 0_i8;
        let mut open: Option<Trade> = None;
        for q in &events {
            let target = action(q, current).clamp(-1, 1);
            let price = raw.price[q.entry_tick];
            if target == current {
                continue;
            }
            total.executed_signals += 1;
            let fills = (target - current).unsigned_abs() as usize;
            total.fills += fills;
            if current != 0 {
                if let Some(mut trade) = open.take() {
                    trade = finish_trade(
                        trade,
                        price,
                        q.entry_tick,
                        raw,
                        multiplier,
                        commission_rt / 2.0,
                        slip_side,
                        tick_size,
                    );
                    *total.session_net.entry(session.clone()).or_default() += trade.net;
                    total.trades.push(trade);
                    *total.session_trades.entry(session.clone()).or_default() += 1;
                }
            }
            if target != 0 {
                open = Some(Trade {
                    side: target,
                    entry_price: price,
                    entry_tick: q.entry_tick,
                    exit_price: price,
                    exit_tick: q.entry_tick,
                    commission: commission_rt / 2.0,
                    slippage: slip_side,
                    ..Default::default()
                });
            }
            current = target;
        }
        if current != 0 {
            if let Some(mut trade) = open.take() {
                let last_tick = events
                    .last()
                    .map(|q| q.exit_tick)
                    .unwrap_or(trade.entry_tick)
                    .min(raw.price.len() - 1);
                let price = raw.price[last_tick];
                trade = finish_trade(
                    trade,
                    price,
                    last_tick,
                    raw,
                    multiplier,
                    commission_rt / 2.0,
                    slip_side,
                    tick_size,
                );
                *total.session_net.entry(session.clone()).or_default() += trade.net;
                total.trades.push(trade);
                *total.session_trades.entry(session.clone()).or_default() += 1;
                total.fills += 1;
            }
        }
    }
    Ok(total)
}

fn finish_trade(
    mut trade: Trade,
    exit_price: f64,
    exit_tick: usize,
    raw: &super::RawTradeData,
    multiplier: f64,
    commission_exit: f64,
    slip_exit: f64,
    tick_size: f64,
) -> Trade {
    trade.exit_price = exit_price;
    trade.exit_tick = exit_tick;
    trade.gross = trade.side as f64 * (exit_price - trade.entry_price) * multiplier;
    trade.commission += commission_exit;
    trade.slippage += slip_exit;
    trade.net = trade.gross - trade.commission - trade.slippage;
    trade.holding_seconds = ((raw.timestamp_ns[exit_tick] - raw.timestamp_ns[trade.entry_tick])
        .max(0) as f64)
        / 1_000_000_000.0;
    if let Some(exc) = calc_excursion(
        raw,
        trade.entry_tick,
        exit_tick.saturating_add(1),
        trade.entry_price,
        trade.side,
        tick_size,
        1.0,
        1.0,
    ) {
        trade.mfe_ticks = exc.mfe_ticks;
        trade.mae_ticks = exc.mae_ticks;
    }
    trade
}

fn portfolio_oracle_pnl(
    qs: &[EventQuality],
    raw: &super::RawTradeData,
    multiplier: f64,
    commission_rt: f64,
    slip_side: f64,
) -> Result<f64> {
    let mut grouped = BTreeMap::<String, Vec<&EventQuality>>::new();
    for q in qs {
        grouped
            .entry(q.event.session_id.clone())
            .or_default()
            .push(q);
    }
    let mut total = 0.0;
    for (_session, events) in grouped {
        let n = events.len();
        let states = [-1_i8, 0, 1];
        let mut values = vec![[0.0_f64; 3]; n + 1];
        for j in (0..n).rev() {
            let q = events[j];
            let entry = raw.price[q.entry_tick];
            let exit = raw.price[q.exit_tick];
            for (sidx, current) in states.iter().enumerate() {
                // A hindsight portfolio oracle may hold, reverse, or flatten
                // at every event while remaining limited to one contract.
                let candidate_targets = [
                    0_i8,
                    *current,
                    q.event.raw_direction,
                    -q.event.raw_direction,
                ];
                let mut best = f64::NEG_INFINITY;
                for target in candidate_targets {
                    let fills = (target - *current).unsigned_abs() as f64;
                    let transition = fills * (commission_rt / 2.0 + slip_side);
                    let immediate = target as f64 * (exit - entry) * multiplier - transition;
                    let future = if j + 1 < n {
                        values[j + 1][position_index(target)]
                    } else if target != 0 {
                        -(commission_rt / 2.0 + slip_side)
                    } else {
                        0.0
                    };
                    if immediate + future > best {
                        best = immediate + future;
                    }
                }
                values[j][sidx] = best;
            }
        }
        total += values[0][position_index(0)];
    }
    Ok(total)
}

fn raw_print_path_max_drawdown<F>(
    qs: &[EventQuality],
    raw: &super::RawTradeData,
    multiplier: f64,
    one_way_cost_usd: f64,
    mut action: F,
) -> f64
where
    F: FnMut(&EventQuality) -> i8,
{
    let mut grouped = BTreeMap::<String, Vec<&EventQuality>>::new();
    for q in qs {
        grouped
            .entry(q.event.session_id.clone())
            .or_default()
            .push(q);
    }
    let mut cash = 0.0;
    let mut peak = 0.0_f64;
    let mut max_drawdown = 0.0_f64;
    for events in grouped.values() {
        let mut position = 0_i8;
        let mut entry_price = 0.0;
        for q in events {
            let target = action(q).clamp(-1, 1);
            let entry_tick = q.entry_tick;
            let entry = raw.price[entry_tick];
            if target != position {
                if position != 0 {
                    cash += position as f64 * (entry - entry_price) * multiplier - one_way_cost_usd;
                    peak = peak.max(cash);
                    max_drawdown = max_drawdown.max(peak - cash);
                }
                position = 0;
                if target != 0 {
                    cash -= one_way_cost_usd;
                    entry_price = entry;
                    position = target;
                    max_drawdown = max_drawdown.max(peak - cash);
                }
            }
            if position != 0 {
                let last_tick = q.exit_tick.min(raw.price.len().saturating_sub(1));
                for price in &raw.price[entry_tick..=last_tick] {
                    let equity = cash + position as f64 * (*price - entry_price) * multiplier;
                    peak = peak.max(equity);
                    max_drawdown = max_drawdown.max(peak - equity);
                }
            }
            if q.event.terminal_event && position != 0 {
                let exit = raw.price[q.exit_tick.min(raw.price.len() - 1)];
                cash += position as f64 * (exit - entry_price) * multiplier - one_way_cost_usd;
                position = 0;
                peak = peak.max(cash);
                max_drawdown = max_drawdown.max(peak - cash);
            }
        }
    }
    max_drawdown
}

fn position_index(position: i8) -> usize {
    match position {
        -1 => 0,
        0 => 1,
        _ => 2,
    }
}

fn top_contribution_share(values: &[f64], share: f64) -> f64 {
    let total = values.iter().sum::<f64>();
    if total.abs() < f64::EPSILON || values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let n = ((sorted.len() as f64 * share).ceil() as usize)
        .max(1)
        .min(sorted.len());
    sorted[..n].iter().sum::<f64>() / total
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

fn bootstrap_session_block_ci(
    qs: &[EventQuality],
    pnl: &[f64],
    reps: usize,
    seed: u64,
) -> (f64, f64) {
    let mut sessions = BTreeMap::<String, Vec<f64>>::new();
    for (q, v) in qs.iter().zip(pnl) {
        sessions
            .entry(q.event.session_id.clone())
            .or_default()
            .push(*v);
    }
    let values = sessions
        .values()
        .map(|x| x.iter().sum::<f64>() / x.len().max(1) as f64)
        .collect::<Vec<_>>();
    bootstrap_mean_two_session_blocks(&values, reps, seed)
}

fn bootstrap_mean_two_session_blocks(values: &[f64], reps: usize, seed: u64) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let mut state = seed | 1;
    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        let mut total = 0.0;
        let mut n = 0;
        while n < values.len() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let start = (state as usize) % values.len();
            for offset in 0..2 {
                if n >= values.len() {
                    break;
                }
                total += values[(start + offset) % values.len()];
                n += 1;
            }
        }
        samples.push(total / values.len() as f64);
    }
    samples.sort_by(f64::total_cmp);
    (
        samples[(reps as f64 * 0.025) as usize],
        samples[((reps as f64 * 0.975) as usize).min(reps - 1)],
    )
}

#[derive(Debug, Clone, Serialize)]
struct BarSummary {
    scheme: String,
    bar_kind: String,
    bar_value: f64,
    bars: usize,
    signals: usize,
    sessions: usize,
    normal_gross: f64,
    normal_net: f64,
    normal_expectancy: f64,
    inverted_expectancy: f64,
    profitable_normal_pct: f64,
    mean_holding_seconds: f64,
}

fn write_event_csv(
    path: &Path,
    qs: &[EventQuality],
    feature_names: &[String],
    raw: &super::RawTradeData,
    kind: &str,
    bar_value: f64,
    tick: f64,
    multiplier: f64,
    commission: f64,
) -> Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    let mut header = [
        "bar_kind",
        "bar_value",
        "event_id",
        "session_id",
        "session_event_index",
        "timestamp_ns",
        "row_idx",
        "entry_row_idx",
        "signal_direction",
        "entry_price_raw",
        "exit_price_raw",
        "holding_ms",
        "atr_price",
        "historical_volatility_price",
        "normal_gross_usd",
        "inverted_gross_usd",
        "normal_net_1tick_usd",
        "inverted_net_1tick_usd",
        "label_action",
        "label_name",
        "oracle_position_before",
        "action_value_normal_usd",
        "action_value_skip_usd",
        "action_value_invert_usd",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect::<Vec<_>>();
    for horizon in HORIZONS {
        let name = if horizon == 0 {
            "next_cross".to_string()
        } else {
            format!("{horizon}bars")
        };
        for (side, metric) in [
            ("normal", "mfe_ticks"),
            ("normal", "mae_ticks"),
            ("normal", "mfe_atr"),
            ("normal", "mae_atr"),
            ("normal", "mfe_histvol"),
            ("normal", "mae_histvol"),
            ("normal", "time_to_mfe_ms"),
            ("normal", "time_to_mae_ms"),
            ("normal", "favorable_first"),
            ("inverted", "mfe_ticks"),
            ("inverted", "mae_ticks"),
            ("inverted", "mfe_atr"),
            ("inverted", "mae_atr"),
            ("inverted", "mfe_histvol"),
            ("inverted", "mae_histvol"),
            ("inverted", "time_to_mfe_ms"),
            ("inverted", "time_to_mae_ms"),
            ("inverted", "favorable_first"),
        ] {
            header.push(format!("{name}_{side}_{metric}"));
        }
    }
    for seconds in TIME_HORIZONS_SECONDS {
        for (side, metric) in [
            ("normal", "mfe_ticks"),
            ("normal", "mae_ticks"),
            ("normal", "mfe_atr"),
            ("normal", "mae_atr"),
            ("normal", "mfe_histvol"),
            ("normal", "mae_histvol"),
            ("normal", "time_to_mfe_ms"),
            ("normal", "time_to_mae_ms"),
            ("normal", "favorable_first"),
            ("inverted", "mfe_ticks"),
            ("inverted", "mae_ticks"),
            ("inverted", "mfe_atr"),
            ("inverted", "mae_atr"),
            ("inverted", "mfe_histvol"),
            ("inverted", "mae_histvol"),
            ("inverted", "time_to_mfe_ms"),
            ("inverted", "time_to_mae_ms"),
            ("inverted", "favorable_first"),
        ] {
            header.push(format!("{}s_{side}_{metric}", seconds));
        }
    }
    header.extend(feature_names.iter().cloned());
    writeln!(file, "{}", header.join(","))?;
    for q in qs {
        let entry = raw.price[q.entry_tick];
        let exit = raw.price[q.exit_tick];
        let mut row = vec![
            kind.to_string(),
            bar_value.to_string(),
            q.event.event_id.to_string(),
            csv_string(&q.event.session_id),
            q.event.session_event_index.to_string(),
            q.event.timestamp_ns.to_string(),
            q.event.row_idx.to_string(),
            q.entry_row.to_string(),
            q.event.raw_direction.to_string(),
            csv_number(entry),
            csv_number(exit),
            q.holding_ms.to_string(),
            csv_number(q.atr),
            csv_number(q.hist_vol),
            csv_number(q.normal_gross),
            csv_number(q.inverted_gross),
            csv_number(q.normal_gross - commission - 2.0 * tick * multiplier),
            csv_number(q.inverted_gross - commission - 2.0 * tick * multiplier),
            q.event.label_action.to_string(),
            csv_string(&q.event.label_name),
            q.event.oracle_position_before.to_string(),
            csv_number(q.event.action_value_normal),
            csv_number(q.event.action_value_skip),
            csv_number(q.event.action_value_invert),
        ];
        for exc in &q.excursions {
            if let Some(e) = exc {
                row.extend([
                    csv_number(e.mfe_ticks),
                    csv_number(e.mae_ticks),
                    csv_number(e.mfe_atr),
                    csv_number(e.mae_atr),
                    csv_number(e.mfe_histvol),
                    csv_number(e.mae_histvol),
                    e.time_to_mfe_ms.to_string(),
                    e.time_to_mae_ms.to_string(),
                    e.favorable_first.to_string(),
                    csv_number(e.mae_ticks),
                    csv_number(e.mfe_ticks),
                    csv_number(e.mae_atr),
                    csv_number(e.mfe_atr),
                    csv_number(e.mae_histvol),
                    csv_number(e.mfe_histvol),
                    e.time_to_mae_ms.to_string(),
                    e.time_to_mfe_ms.to_string(),
                    (-e.favorable_first).to_string(),
                ]);
            } else {
                row.extend(std::iter::repeat_n(String::new(), 18));
            }
        }
        for exc in &q.time_excursions {
            if let Some(e) = exc {
                row.extend([
                    csv_number(e.mfe_ticks),
                    csv_number(e.mae_ticks),
                    csv_number(e.mfe_atr),
                    csv_number(e.mae_atr),
                    csv_number(e.mfe_histvol),
                    csv_number(e.mae_histvol),
                    e.time_to_mfe_ms.to_string(),
                    e.time_to_mae_ms.to_string(),
                    e.favorable_first.to_string(),
                    csv_number(e.mae_ticks),
                    csv_number(e.mfe_ticks),
                    csv_number(e.mae_atr),
                    csv_number(e.mfe_atr),
                    csv_number(e.mae_histvol),
                    csv_number(e.mfe_histvol),
                    e.time_to_mae_ms.to_string(),
                    e.time_to_mfe_ms.to_string(),
                    (-e.favorable_first).to_string(),
                ]);
            } else {
                row.extend(std::iter::repeat_n(String::new(), 18));
            }
        }
        row.extend(q.features.iter().map(|v| csv_number(*v)));
        writeln!(file, "{}", row.join(","))?;
    }
    Ok(())
}

fn write_barrier_csv(
    path: &Path,
    qs: &[EventQuality],
    kind: &str,
    value: f64,
    tick: f64,
    multiplier: f64,
    commission: f64,
) -> Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    writeln!(
        file,
        "bar_kind,bar_value,event_id,session_id,timestamp_ns,raw_direction,barrier_type,tp_atr,sl_atr,normal_outcome,normal_hit_ms,normal_exit_ticks,normal_net_usd,inverted_outcome,inverted_hit_ms,inverted_exit_ticks,inverted_net_usd"
    )?;
    for q in qs {
        for (i, multiple) in ATR_BARRIERS.iter().enumerate() {
            let n = q.barriers[i][0];
            let inv = q.barriers[i][1];
            let nnet =
                n.exit_ticks * tick * multiplier - commission - 2.0 * 0.5 * tick * multiplier;
            let inet =
                inv.exit_ticks * tick * multiplier - commission - 2.0 * 0.5 * tick * multiplier;
            writeln!(
                file,
                "{},{},{},{},{},{},symmetric,{},{},{},{},{},{:.8},{},{},{},{:.8}",
                kind,
                value,
                q.event.event_id,
                csv_string(&q.event.session_id),
                q.event.timestamp_ns,
                q.event.raw_direction,
                multiple,
                multiple,
                n.outcome,
                n.hit_ms,
                n.exit_ticks,
                nnet,
                inv.outcome,
                inv.hit_ms,
                inv.exit_ticks,
                inet
            )?;
        }
        if let (Some(tp), Some(sl)) = (
            q.asymmetric_barriers.map(|v| v[0]),
            q.asymmetric_barriers.map(|v| v[1]),
        ) {
            let nnet =
                tp.exit_ticks * tick * multiplier - commission - 2.0 * 0.5 * tick * multiplier;
            let inet =
                sl.exit_ticks * tick * multiplier - commission - 2.0 * 0.5 * tick * multiplier;
            writeln!(
                file,
                "{},{},{},{},{},{},asymmetric,{},{},{},{},{},{:.8},{},{},{},{:.8}",
                kind,
                value,
                q.event.event_id,
                csv_string(&q.event.session_id),
                q.event.timestamp_ns,
                q.event.raw_direction,
                q.asymmetric_tp_atr.unwrap_or_default(),
                q.asymmetric_sl_atr.unwrap_or_default(),
                tp.outcome,
                tp.hit_ms,
                tp.exit_ticks,
                nnet,
                sl.outcome,
                sl.hit_ms,
                sl.exit_ticks,
                inet
            )?;
        }
    }
    Ok(())
}

fn write_regime_csv(
    path: &Path,
    qs: &[EventQuality],
    kind: &str,
    value: f64,
    tick: f64,
    multiplier: f64,
    commission: f64,
    timezone_name: &str,
) -> Result<()> {
    let mut sessions = qs
        .iter()
        .map(|q| q.event.session_id.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    sessions.sort();
    let period_by_session = sessions
        .iter()
        .enumerate()
        .map(|(i, session)| {
            let period = (i * 3 / sessions.len().max(1)).min(2);
            let label = ["early", "middle", "late"][period];
            (session.clone(), label)
        })
        .collect::<BTreeMap<_, _>>();
    let mut groups = BTreeMap::<(String, String, String), Vec<&EventQuality>>::new();
    for q in qs {
        let f = &q.event.features;
        let ratio = f.get("atr_ratio_14_50").copied().or_else(|| {
            f.iter()
                .find(|(k, _)| k.starts_with("atr_ratio_"))
                .map(|(_, v)| *v)
        });
        let adx = f
            .iter()
            .find(|(k, _)| k.starts_with("adx_14"))
            .map(|(_, v)| *v);
        let er = f
            .iter()
            .find(|(k, _)| k.starts_with("er_14") || k.starts_with("efficiency_ratio_14"))
            .map(|(_, v)| *v);
        let rvol = f
            .iter()
            .find(|(k, _)| k.starts_with("rvol_20"))
            .map(|(_, v)| *v);
        let spread = f.get("trigger_spread_atr").copied();
        let slope = f.get("trigger_fast_slope_atr").copied();
        let atr_slope = f.get("atr_ratio_14_50_slope").copied();
        let atr_cross = f.get("atr_ratio_14_50_cross_direction").copied();
        let atr_expansion_duration = f.get("atr_ratio_14_50_expansion_bars").copied();
        let atr_compression_duration = f.get("atr_ratio_14_50_compression_bars").copied();
        let slow_ma_distance = f.get("price_distance_trigger_slow_atr").copied();
        let values = [
            (
                "atr_regime",
                ratio
                    .map(|x| if x >= 1.0 { "expansion" } else { "compression" })
                    .unwrap_or("missing")
                    .to_string(),
            ),
            (
                "atr_ratio_quantile",
                ratio
                    .map(|x| {
                        if x < 0.75 {
                            "below_0.75"
                        } else if x < 1.0 {
                            "0.75_to_1.0"
                        } else if x < 1.25 {
                            "1.0_to_1.25"
                        } else {
                            "above_1.25"
                        }
                    })
                    .unwrap_or("missing")
                    .to_string(),
            ),
            (
                "adx_14",
                adx.map(|x| {
                    if x < 20.0 {
                        "below_20"
                    } else if x < 25.0 {
                        "20_to_25"
                    } else {
                        "25_plus"
                    }
                })
                .unwrap_or("missing")
                .to_string(),
            ),
            (
                "efficiency_ratio_14",
                er.map(|x| {
                    if x < 0.2 {
                        "below_0.2"
                    } else if x < 0.4 {
                        "0.2_to_0.4"
                    } else {
                        "0.4_plus"
                    }
                })
                .unwrap_or("missing")
                .to_string(),
            ),
            (
                "relative_volume_20",
                rvol.map(|x| {
                    if x < 0.8 {
                        "below_0.8"
                    } else if x < 1.2 {
                        "0.8_to_1.2"
                    } else {
                        "1.2_plus"
                    }
                })
                .unwrap_or("missing")
                .to_string(),
            ),
            (
                "ema_spread_atr",
                spread
                    .map(|x| {
                        if x.abs() < 0.25 {
                            "below_0.25"
                        } else if x.abs() < 0.5 {
                            "0.25_to_0.5"
                        } else {
                            "0.5_plus"
                        }
                    })
                    .unwrap_or("missing".into())
                    .to_string(),
            ),
            (
                "ema_slope_relative",
                slope
                    .map(|x| if x >= 0.0 { "nonnegative" } else { "negative" })
                    .unwrap_or("missing")
                    .to_string(),
            ),
            (
                "atr_ratio_slope",
                atr_slope
                    .map(|x| if x >= 0.0 { "nonnegative" } else { "negative" })
                    .unwrap_or("missing")
                    .to_string(),
            ),
            (
                "atr_crossover_transition",
                atr_cross
                    .map(|x| {
                        if x > 0.0 {
                            "expansion_cross"
                        } else if x < 0.0 {
                            "compression_cross"
                        } else {
                            "no_cross"
                        }
                    })
                    .unwrap_or("missing")
                    .to_string(),
            ),
            (
                "atr_expansion_duration",
                atr_expansion_duration
                    .map(|x| {
                        if x < 5.0 {
                            "under_5_bars"
                        } else if x < 20.0 {
                            "5_to_19_bars"
                        } else {
                            "20_plus_bars"
                        }
                    })
                    .unwrap_or("missing")
                    .to_string(),
            ),
            (
                "atr_compression_duration",
                atr_compression_duration
                    .map(|x| {
                        if x < 5.0 {
                            "under_5_bars"
                        } else if x < 20.0 {
                            "5_to_19_bars"
                        } else {
                            "20_plus_bars"
                        }
                    })
                    .unwrap_or("missing")
                    .to_string(),
            ),
            (
                "distance_from_trigger_slow_ema_atr",
                slow_ma_distance
                    .map(|x| {
                        if x.abs() < 0.5 {
                            "under_0.5_atr"
                        } else if x.abs() < 1.5 {
                            "0.5_to_1.5_atr"
                        } else {
                            "1.5_plus_atr"
                        }
                    })
                    .unwrap_or("missing")
                    .to_string(),
            ),
            (
                "crossover_direction",
                if q.event.raw_direction > 0 {
                    "bullish".to_string()
                } else {
                    "bearish".to_string()
                },
            ),
            ("tod_et", hour_bin(q.event.timestamp_ns, timezone_name)),
        ];
        for (name, category) in values {
            let period = period_by_session
                .get(&q.event.session_id)
                .copied()
                .unwrap_or("missing");
            for partition in ["all", period] {
                groups
                    .entry((name.to_string(), category.clone(), partition.to_string()))
                    .or_default()
                    .push(q);
            }
        }
    }
    let slip = 0.5 * tick * multiplier;
    let mut file = BufWriter::new(File::create(path)?);
    writeln!(
        file,
        "bar_kind,bar_value,chronological_period,factor,category,sample_count,normal_net_expectancy_usd,inverted_net_expectancy_usd,normal_profitable_pct,inverted_profitable_pct,normal_1atr_profit_first_pct,inverted_1atr_profit_first_pct,mean_normal_mfe_ticks,mean_normal_mae_ticks"
    )?;
    for ((factor, category, period), rows) in groups {
        let nn = rows
            .iter()
            .map(|q| q.normal_gross - commission - 2.0 * slip)
            .collect::<Vec<_>>();
        let ii = rows
            .iter()
            .map(|q| q.inverted_gross - commission - 2.0 * slip)
            .collect::<Vec<_>>();
        let bidx = 1;
        let normal_hits = rows
            .iter()
            .filter(|q| q.barriers[bidx][0].outcome == 1)
            .count();
        let inverse_hits = rows
            .iter()
            .filter(|q| q.barriers[bidx][1].outcome == 1)
            .count();
        let mfe = rows
            .iter()
            .filter_map(|q| q.excursions.last().and_then(|x| *x).map(|x| x.mfe_ticks))
            .collect::<Vec<_>>();
        let mae = rows
            .iter()
            .filter_map(|q| q.excursions.last().and_then(|x| *x).map(|x| x.mae_ticks))
            .collect::<Vec<_>>();
        writeln!(
            file,
            "{},{},{},{},{},{},{:.8},{:.8},{:.4},{:.4},{:.4},{:.4},{:.6},{:.6}",
            kind,
            value,
            period,
            factor,
            category,
            rows.len(),
            mean(&nn),
            mean(&ii),
            100.0 * nn.iter().filter(|x| **x > 0.0).count() as f64 / rows.len() as f64,
            100.0 * ii.iter().filter(|x| **x > 0.0).count() as f64 / rows.len() as f64,
            100.0 * normal_hits as f64 / rows.len() as f64,
            100.0 * inverse_hits as f64 / rows.len() as f64,
            mean(&mfe),
            mean(&mae)
        )?;
    }
    Ok(())
}

fn hour_bin(timestamp_ns: i64, timezone_name: &str) -> String {
    let utc = match chrono::DateTime::<Utc>::from_timestamp(
        timestamp_ns.div_euclid(1_000_000_000),
        timestamp_ns.rem_euclid(1_000_000_000) as u32,
    ) {
        Some(x) => x,
        None => return "missing".into(),
    };
    let tz = timezone_name
        .parse::<chrono_tz::Tz>()
        .unwrap_or(chrono_tz::UTC);
    let h = utc.with_timezone(&tz).hour();
    if h < 9 {
        "overnight".into()
    } else if h < 10 {
        "09_hour".into()
    } else if h < 12 {
        "10_11".into()
    } else if h < 14 {
        "12_13".into()
    } else if h < 16 {
        "14_15".into()
    } else {
        "16_plus".into()
    }
}

fn write_timing_csv(
    path: &Path,
    qs: &[EventQuality],
    _events: &[SupervisedEvent],
    raw: &super::RawTradeData,
    ends: &[usize],
    bars: &SupervisedBars,
    fast: &[f64],
    slow: &[f64],
    atr: &[f64],
    atr_fast: &[f64],
    atr_slow: &[f64],
    tick: f64,
    multiplier: f64,
    commission: f64,
) -> Result<()> {
    let mut rows = BTreeMap::<String, Vec<f64>>::new();
    for q in qs {
        let mut candidates = Vec::<(String, Option<usize>)>::new();
        candidates.push(("immediate".into(), Some(q.entry_row)));
        for delay in 1..=3 {
            candidates.push((format!("delay_{delay}_bars"), Some(q.entry_row + delay)));
        }
        // Confirmation predicates use a fully closed bar. Their fill is at
        // the next bar's first print, so none of these entries can precede
        // the information that triggered them.
        let confirm = q.entry_row + 1;
        let confirmed_entry = confirm + 1;
        let close_at = |row: usize| bars.close.get(row).copied().unwrap_or(f64::NAN);
        let direction = q.event.raw_direction as f64;
        candidates.push((
            "price_confirmation_1bar".into(),
            if confirm < bars.close.len()
                && confirmed_entry < bars.close.len()
                && direction * (close_at(confirm) - bars.close[q.event.row_idx]) > 0.0
            {
                Some(confirmed_entry)
            } else {
                None
            },
        ));
        candidates.push((
            "ema_separation_0.1atr".into(),
            if confirm < fast.len()
                && confirmed_entry < fast.len()
                && confirm < slow.len()
                && confirm < atr.len()
                && confirm < q.session_last_row
                && (fast[confirm] - slow[confirm]).abs() >= 0.1 * atr[confirm]
            {
                Some(confirmed_entry)
            } else {
                None
            },
        ));
        candidates.push((
            "atr_expansion_confirmation".into(),
            if confirm < atr_fast.len()
                && confirmed_entry < atr_fast.len()
                && atr_fast[confirm] > atr_slow[confirm]
            {
                Some(confirmed_entry)
            } else {
                None
            },
        ));
        let pullback_end = (q.entry_row + 20)
            .min(q.session_last_row)
            .min(q.event.interval_end_row_idx);
        let mut pullback = None;
        if q.entry_row <= pullback_end {
            for row in q.entry_row..=pullback_end {
                if row >= fast.len() || row >= slow.len() {
                    break;
                }
                let retest = if q.event.raw_direction > 0 {
                    bars.low[row] <= fast[row] && bars.close[row] >= slow[row]
                } else {
                    bars.high[row] >= fast[row] && bars.close[row] <= slow[row]
                };
                if retest {
                    // The touch is known only when this bar closes; fill on
                    // the following bar's first print.
                    pullback = Some(row + 1);
                    break;
                }
            }
        }
        candidates.push(("pullback_to_fast_ema".into(), pullback));
        for (name, row) in candidates {
            let Some(row) = row.filter(|r| *r <= q.session_last_row) else {
                rows.entry(name).or_default();
                continue;
            };
            let start = match bar_start(ends, row) {
                Ok(x) => x,
                Err(_) => continue,
            };
            if start >= raw.price.len() || start > q.exit_tick {
                continue;
            }
            let gross = q.event.raw_direction as f64
                * (raw.price[q.exit_tick] - raw.price[start])
                * multiplier;
            rows.entry(name)
                .or_default()
                .push(gross - commission - 2.0 * 0.5 * tick * multiplier);
        }
    }
    let mut file = BufWriter::new(File::create(path)?);
    writeln!(
        file,
        "entry_rule,signals,coverage_pct,net_expectancy_usd,net_pnl_usd,profitable_pct,round_trip_cost_usd,slippage_ticks_per_side"
    )?;
    for (name, pnls) in rows {
        let signals = pnls.len();
        let total = pnls.iter().sum::<f64>();
        writeln!(
            file,
            "{name},{signals},{:.6},{:.8},{:.8},{:.6},{:.4},0.5",
            100.0 * signals as f64 / qs.len() as f64,
            if signals == 0 {
                0.0
            } else {
                total / signals as f64
            },
            total,
            if signals == 0 {
                0.0
            } else {
                100.0 * pnls.iter().filter(|x| **x > 0.0).count() as f64 / signals as f64
            },
            commission
        )?;
    }
    Ok(())
}

fn write_cost_csv(path: &Path, rows: &[CostSummary]) -> Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    let headers = [
        "bar_kind",
        "bar_value",
        "slippage_ticks_per_side",
        "signals",
        "executed_trades",
        "contract_round_trips",
        "fills",
        "gross_pnl",
        "commissions",
        "slippage_cost",
        "net_pnl",
        "net_expectancy_per_trade",
        "gross_per_trade",
        "commissions_per_trade",
        "slippage_per_trade",
        "average_holding_seconds",
        "average_mfe_ticks",
        "average_mae_ticks",
        "average_signal_mfe_ticks",
        "average_signal_mae_ticks",
        "break_even_cost_ticks_per_side_before_commission",
        "break_even_round_trip_cost_usd",
        "break_even_slippage_ticks_per_side_after_commission",
        "profit_factor",
        "max_drawdown",
        "normal_raw_print_path_max_drawdown",
        "inverted_raw_print_path_max_drawdown",
        "normal_event_expectancy",
        "inverted_event_expectancy",
        "normal_event_mean_session_block_ci_low",
        "normal_event_mean_session_block_ci_high",
        "normal_portfolio_mean_session_block_ci_low",
        "normal_portfolio_mean_session_block_ci_high",
        "normal_trade_expectancy_session_block_ci_low",
        "normal_trade_expectancy_session_block_ci_high",
        "unconstrained_oracle_pnl",
        "portfolio_constrained_oracle_pnl",
        "always_normal_fraction_of_oracle_pct",
        "always_inverted_fraction_of_oracle_pct",
        "normal_portfolio_fraction_of_constrained_oracle_pct",
        "unconstrained_oracle_mean_session_block_ci_low",
        "unconstrained_oracle_mean_session_block_ci_high",
        "profitable_opportunity_pct",
        "neither_direction_profitable_pct",
        "oracle_top_1pct_pnl_share",
        "oracle_top_5pct_pnl_share",
        "oracle_top_10pct_pnl_share",
        "oracle_top_20pct_pnl_share",
        "event_based_normal_net_pnl",
        "raw_event_counterfactual_normal_net_pnl",
        "raw_portfolio_normal_net_pnl",
        "event_vs_raw_event_pnl_difference",
        "event_vs_raw_portfolio_pnl_difference",
    ];
    writeln!(file, "{}", headers.join(","))?;
    for row in rows {
        let value = serde_json::to_value(row)?;
        let object = value.as_object().unwrap();
        let cells = headers
            .iter()
            .map(|name| object.get(*name).map(json_cell).unwrap_or_default())
            .collect::<Vec<_>>();
        writeln!(file, "{}", cells.join(","))?;
    }
    Ok(())
}

fn write_bar_comparison_csv(path: &Path, rows: &[BarSummary]) -> Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    writeln!(
        file,
        "scheme,bar_kind,bar_value,bars,signals,sessions,signals_per_1000_bars,normal_gross,normal_net,normal_expectancy,inverted_expectancy,profitable_normal_pct,mean_holding_seconds"
    )?;
    for r in rows {
        writeln!(
            file,
            "{},{},{},{},{},{},{:.8},{:.8},{:.8},{:.8},{:.8},{:.6},{:.6}",
            r.scheme,
            r.bar_kind,
            r.bar_value,
            r.bars,
            r.signals,
            r.sessions,
            1000.0 * r.signals as f64 / r.bars as f64,
            r.normal_gross,
            r.normal_net,
            r.normal_expectancy,
            r.inverted_expectancy,
            r.profitable_normal_pct,
            r.mean_holding_seconds
        )?;
    }
    Ok(())
}

fn write_json_new(path: &Path, value: &impl Serialize) -> Result<()> {
    let file = File::create(path)?;
    serde_json::to_writer_pretty(BufWriter::new(file), value)?;
    Ok(())
}

fn csv_string(value: &str) -> String {
    format!("\"{}\"", value.replace('"', "\"\""))
}
fn csv_number(value: f64) -> String {
    if value.is_finite() {
        format!("{value:.10}")
    } else {
        String::new()
    }
}
fn json_cell(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Null => String::new(),
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}
