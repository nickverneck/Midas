use anyhow::{Context, Result};
use midas_env::bars::{BarInput, BarSelection, PreparedBars, prepare_bars};
use polars::prelude::{AnyValue, DataFrame, SerReader, Series, TimeUnit};

#[allow(dead_code)]
pub const OBSERVATION_SCHEMA_LEGACY: &str = "rl-legacy-v1";
pub const OBSERVATION_SCHEMA_NORMALIZED: &str = "rl-normalized-v2";
pub const OBSERVATION_SCHEMA_PROTECTED: &str = "rl-normalized-v2+active-exit-state-v1";
pub const OBSERVATION_SCHEMA_PROTECTED_SLOW_EMA: &str =
    "rl-normalized-v2+active-exit-state-v1+slow-ema-560-612-v1";
// EMA612 itself is available at index 611; its 5-bar slope needs index 616,
// so the first complete five-feature row requires 617 bars of history.
pub const SLOW_EMA_CONTEXT_WARMUP_BARS: usize = 617;
pub const SLOW_EMA_CONTEXT_FEATURE_NAMES: [&str; 5] = [
    "close_minus_ema560_atr14",
    "close_minus_ema612_atr14",
    "ema560_minus_ema612_atr14",
    "ema560_slope5_atr14",
    "ema612_slope5_atr14",
];

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObservationSchema {
    LegacyV1,
    NormalizedV2,
}

#[allow(dead_code)]
impl ObservationSchema {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LegacyV1 => OBSERVATION_SCHEMA_LEGACY,
            Self::NormalizedV2 => OBSERVATION_SCHEMA_NORMALIZED,
        }
    }

    pub fn from_str(value: &str) -> Option<Self> {
        match value {
            OBSERVATION_SCHEMA_LEGACY => Some(Self::LegacyV1),
            OBSERVATION_SCHEMA_NORMALIZED => Some(Self::NormalizedV2),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub struct DataSet {
    #[allow(dead_code)]
    pub open: Vec<f64>,
    pub close: Vec<f64>,
    pub _high: Vec<f64>,
    pub _low: Vec<f64>,
    /// ATR used to scale optional discrete per-entry RL exit profiles.
    pub atr_14: Vec<f64>,
    signal_open: Vec<f64>,
    signal_close: Vec<f64>,
    pub volume: Option<Vec<f64>>,
    pub datetime_ns: Option<Vec<i64>>,
    pub session_open: Option<Vec<bool>>,
    pub minutes_to_close: Option<Vec<f64>>,
    pub margin_ok: Vec<bool>,
    pub feature_cols: Vec<Vec<f64>>,
    pub obs_dim: usize,
    #[allow(dead_code)]
    pub symbol: String,
    pub observation_schema: ObservationSchema,
    session_from_parquet: bool,
}

impl DataSet {
    pub fn with_session(mut self, globex: bool) -> Self {
        if self.session_from_parquet {
            return self;
        }
        if let Some(dt) = &self.datetime_ns {
            self.session_open = Some(build_session_mask(dt, globex));
            self.minutes_to_close = Some(build_minutes_to_close(dt, globex));
        }
        self
    }
}

#[allow(dead_code)]
pub fn load_dataset(path: &std::path::Path, globex: bool) -> Result<DataSet> {
    load_dataset_with_schema(path, globex, ObservationSchema::NormalizedV2)
}

#[allow(dead_code)]
pub fn load_dataset_with_schema(
    path: &std::path::Path,
    globex: bool,
    observation_schema: ObservationSchema,
) -> Result<DataSet> {
    load_dataset_with_schema_and_bars(path, globex, observation_schema, BarSelection::default())
}

pub fn read_symbol(path: &std::path::Path) -> Result<String> {
    let file = std::fs::File::open(path)?;
    let df = polars::prelude::ParquetReader::new(file).finish()?;
    extract_symbol(&df)
}

pub fn load_dataset_with_schema_and_bars(
    path: &std::path::Path,
    globex: bool,
    observation_schema: ObservationSchema,
    bar_selection: BarSelection,
) -> Result<DataSet> {
    load_dataset_from_parquet(
        path,
        globex,
        observation_schema,
        bar_selection,
        false,
        false,
    )
}

#[cfg(feature = "backend-candle")]
pub fn load_protected_dataset(
    path: &std::path::Path,
    globex: bool,
    bar_selection: BarSelection,
    slow_ema_context: bool,
) -> Result<DataSet> {
    load_dataset_from_parquet(
        path,
        globex,
        ObservationSchema::NormalizedV2,
        bar_selection,
        true,
        slow_ema_context,
    )
    .with_context(|| format!("load protected RL dataset {}", path.display()))
}

fn load_dataset_from_parquet(
    path: &std::path::Path,
    globex: bool,
    observation_schema: ObservationSchema,
    bar_selection: BarSelection,
    require_ohlc: bool,
    slow_ema_context: bool,
) -> Result<DataSet> {
    let file = std::fs::File::open(path)?;
    let df = polars::prelude::ParquetReader::new(file).finish()?;
    let read_price = |name: &str| -> Result<Vec<f64>> {
        let column = df
            .column(name)
            .with_context(|| format!("missing {name} source column"))?;
        let values = series_to_f64(column.as_materialized_series())?;
        if require_ohlc {
            if let Some(row) = values.iter().position(|price| !price.is_finite()) {
                anyhow::bail!(
                    "protected RL requires finite OHLC prices; {name} is invalid at row {row}"
                );
            }
        }
        Ok(values)
    };
    let close = read_price("close")?;
    let open = if require_ohlc || df.column("open").is_ok() {
        read_price("open")?
    } else {
        close.clone()
    };
    let high = read_price("high")?;
    let low = read_price("low")?;
    let volume: Option<Vec<f64>> = df
        .column("volume")
        .ok()
        .map(|c| series_to_f64(c.as_materialized_series()))
        .transpose()?;
    let datetime_ns: Option<Vec<i64>> = ["ts_ns", "timestamp_ns", "date", "timestamp"]
        .iter()
        .find_map(|name| df.column(name).ok())
        .map(|column| series_to_i64(column.as_materialized_series()))
        .transpose()?;
    let session_open_from_df: Option<Vec<bool>> = df
        .column("session_open")
        .ok()
        .map(|c| series_to_bool(c.as_materialized_series()))
        .transpose()?;
    let minutes_to_close_from_df: Option<Vec<f64>> = df
        .column("minutes_to_close")
        .ok()
        .map(|c| series_to_f64(c.as_materialized_series()))
        .transpose()?;
    let margin_ok_from_df: Option<Vec<bool>> = df
        .column("margin_ok")
        .ok()
        .map(|c| series_to_bool(c.as_materialized_series()))
        .transpose()?;
    let session_from_parquet = session_open_from_df.is_some() && minutes_to_close_from_df.is_some();
    let symbol = extract_symbol(&df)?;
    let (raw_session_open, raw_minutes_to_close) = if session_from_parquet {
        (session_open_from_df, minutes_to_close_from_df)
    } else {
        (
            datetime_ns
                .as_ref()
                .map(|dt| build_session_mask(dt, globex)),
            datetime_ns
                .as_ref()
                .map(|dt| build_minutes_to_close(dt, globex)),
        )
    };

    let prepared = prepare_bars(
        BarInput {
            open: &open,
            high: &high,
            low: &low,
            close: &close,
            volume: volume.as_deref(),
            datetime_ns: datetime_ns.as_deref(),
            session_open: raw_session_open.as_deref(),
            minutes_to_close: raw_minutes_to_close.as_deref(),
            margin_ok: margin_ok_from_df.as_deref(),
        },
        bar_selection,
    )?;

    let PreparedBars {
        execution_open,
        execution_high,
        execution_low,
        execution_close,
        signal_open,
        signal_high,
        signal_low,
        signal_close,
        volume,
        datetime_ns,
        session_open: prepared_session_open,
        minutes_to_close: prepared_minutes_to_close,
        margin_ok: prepared_margin_ok,
    } = prepared;

    let mut feature_cols = if bar_selection == BarSelection::default() {
        if let Some(precomputed) = precomputed_feature_cols(&df)? {
            precomputed
        } else {
            let feats = midas_env::features::compute_features_ohlcv(
                &signal_close,
                Some(&signal_high),
                Some(&signal_low),
                volume.as_deref(),
            );
            match observation_schema {
                ObservationSchema::LegacyV1 => ordered_feature_cols_legacy(
                    feats,
                    &signal_open,
                    &signal_close,
                    &signal_high,
                    &signal_low,
                )?,
                ObservationSchema::NormalizedV2 => ordered_feature_cols_normalized(
                    feats,
                    &signal_open,
                    &signal_close,
                    &signal_high,
                    &signal_low,
                    volume.as_deref(),
                )?,
            }
        }
    } else {
        let feats = midas_env::features::compute_features_ohlcv(
            &signal_close,
            Some(&signal_high),
            Some(&signal_low),
            volume.as_deref(),
        );
        match observation_schema {
            ObservationSchema::LegacyV1 => ordered_feature_cols_legacy(
                feats,
                &signal_open,
                &signal_close,
                &signal_high,
                &signal_low,
            )?,
            ObservationSchema::NormalizedV2 => ordered_feature_cols_normalized(
                feats,
                &signal_open,
                &signal_close,
                &signal_high,
                &signal_low,
                volume.as_deref(),
            )?,
        }
    };

    let session_open = prepared_session_open.or_else(|| {
        datetime_ns
            .as_ref()
            .map(|dt| build_session_mask(dt, globex))
    });
    let minutes_to_close = prepared_minutes_to_close.or_else(|| {
        datetime_ns
            .as_ref()
            .map(|dt| build_minutes_to_close(dt, globex))
    });
    let margin_ok = prepared_margin_ok.unwrap_or_else(|| vec![true; execution_close.len()]);

    let atr_14 = if require_ohlc {
        atr_14_series(&execution_high, &execution_low, &execution_close)
    } else {
        Vec::new()
    };
    if slow_ema_context {
        anyhow::ensure!(
            require_ohlc,
            "slow EMA context is only available in protected RL mode with OHLC bars"
        );
        feature_cols.extend(slow_ema_context_feature_cols(&signal_close, &atr_14));
    }

    let obs_dim = observation_len(
        &signal_open,
        &signal_close,
        volume.as_deref(),
        &feature_cols,
    );
    Ok(DataSet {
        open: execution_open,
        close: execution_close,
        _high: execution_high,
        _low: execution_low,
        atr_14,
        signal_open,
        signal_close,
        volume,
        datetime_ns,
        session_open,
        minutes_to_close,
        margin_ok,
        feature_cols,
        obs_dim,
        symbol,
        observation_schema,
        session_from_parquet,
    })
}

fn slow_ema_context_feature_cols(close: &[f64], atr_14: &[f64]) -> Vec<Vec<f64>> {
    let ema_560 = midas_env::features::ema(close, 560);
    let ema_612 = midas_env::features::ema(close, 612);
    let len = close
        .len()
        .min(atr_14.len())
        .min(ema_560.len())
        .min(ema_612.len());
    let mut columns = vec![vec![f64::NAN; len]; SLOW_EMA_CONTEXT_FEATURE_NAMES.len()];
    for idx in 0..len {
        let atr = atr_14[idx];
        columns[0][idx] = safe_div(close[idx] - ema_560[idx], atr);
        columns[1][idx] = safe_div(close[idx] - ema_612[idx], atr);
        columns[2][idx] = safe_div(ema_560[idx] - ema_612[idx], atr);
        if idx >= 5 {
            columns[3][idx] = safe_div(ema_560[idx] - ema_560[idx - 5], atr);
            columns[4][idx] = safe_div(ema_612[idx] - ema_612[idx - 5], atr);
        }
    }
    columns
}

fn atr_14_series(high: &[f64], low: &[f64], close: &[f64]) -> Vec<f64> {
    let len = high.len().min(low.len()).min(close.len());
    let mut out = vec![f64::NAN; len];
    let mut true_ranges = Vec::with_capacity(len);
    for idx in 0..len {
        let range = if idx == 0 {
            high[idx] - low[idx]
        } else {
            let prior_close = close[idx - 1];
            (high[idx] - low[idx])
                .max((high[idx] - prior_close).abs())
                .max((low[idx] - prior_close).abs())
        };
        true_ranges.push(range.max(0.0));
        if idx == 13 {
            out[idx] = true_ranges[..=idx].iter().sum::<f64>() / 14.0;
        } else if idx > 13 {
            let prior = out[idx - 1];
            out[idx] = (prior * 13.0 + true_ranges[idx]) / 14.0;
        }
    }
    out
}

fn extract_symbol(df: &DataFrame) -> Result<String> {
    let symbol = match df.column("symbol").or_else(|_| df.column("instrument")) {
        Ok(column) => match column.get(0)? {
            AnyValue::String(s) => s.to_string(),
            _ => "UNKNOWN".to_string(),
        },
        Err(_) => "UNKNOWN".to_string(),
    };
    Ok(symbol)
}

/// Read the ordered causal feature registry emitted by the dense training
/// parquet. Legacy OHLCV files return `None` and keep the native RL feature
/// bank. The default price-action/OHLC path is the only path that can reuse
/// precomputed features without changing their meaning.
fn precomputed_feature_cols(df: &DataFrame) -> Result<Option<Vec<Vec<f64>>>> {
    let Some(schema_column) = df.column("schema_version").ok() else {
        return Ok(None);
    };
    let schema = schema_column
        .as_materialized_series()
        .str()?
        .get(0)
        .unwrap_or_default();
    if schema != "training-bar-v1" {
        return Ok(None);
    }
    let feature_schema = df
        .column("feature_schema")
        .context("training bar dataset is missing feature_schema")?
        .as_materialized_series()
        .str()?
        .get(0)
        .ok_or_else(|| anyhow::anyhow!("training bar feature_schema is empty"))?;
    let names = feature_schema
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .collect::<Vec<_>>();
    if names.is_empty() {
        anyhow::bail!("training bar feature_schema contains no features");
    }
    let forbidden = [
        "label_action",
        "label_name",
        "oracle_value",
        "oracle_position_before",
        "oracle_position_after",
        "action_value_normal",
        "action_value_skip",
        "action_value_invert",
    ];
    if names.iter().any(|name| forbidden.contains(name)) {
        anyhow::bail!("training bar feature_schema contains a label/future column");
    }
    names
        .iter()
        .map(|name| {
            let column = df
                .column(name)
                .with_context(|| format!("training bar feature `{name}` is missing"))?;
            series_to_f64(column.as_materialized_series())
        })
        .collect::<Result<Vec<_>>>()
        .map(Some)
}

#[allow(dead_code)]
pub fn dump_dataset_stats(label: &str, data: &DataSet) {
    let close = &data.close;
    if close.is_empty() {
        println!("info: {label}: empty dataset");
        return;
    }
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut zero_delta = 0usize;
    let mut total = 0usize;
    for i in 0..close.len() {
        let v = close[i];
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
        if i > 0 {
            total += 1;
            if (close[i] - close[i - 1]).abs() < 1e-12 {
                zero_delta += 1;
            }
        }
    }
    println!(
        "info: {label}: close[min={:.6}, max={:.6}], zero_delta={}/{},",
        min_v, max_v, zero_delta, total
    );
}

pub fn build_observation(
    data: &DataSet,
    idx: usize,
    position: i32,
    equity: f64,
    unrealized_pnl: f64,
    realized_pnl: f64,
    initial_balance: f64,
) -> Vec<f32> {
    let mut obs = Vec::with_capacity(data.obs_dim);
    let denom = if initial_balance.abs() < 1e-8 {
        1.0
    } else {
        initial_balance
    };

    match data.observation_schema {
        ObservationSchema::LegacyV1 => build_observation_legacy(
            data,
            idx,
            position,
            equity,
            unrealized_pnl,
            realized_pnl,
            denom,
            &mut obs,
        ),
        ObservationSchema::NormalizedV2 => build_observation_normalized(
            data,
            idx,
            position,
            equity,
            unrealized_pnl,
            realized_pnl,
            denom,
            &mut obs,
        ),
    }

    obs.into_iter()
        .map(|v| if v.is_finite() { v as f32 } else { 0.0 })
        .collect()
}

fn build_observation_legacy(
    data: &DataSet,
    idx: usize,
    position: i32,
    equity: f64,
    unrealized_pnl: f64,
    realized_pnl: f64,
    denom: f64,
    obs: &mut Vec<f64>,
) {
    use chrono::Timelike;

    if idx < data.signal_open.len() {
        obs.push(data.signal_open[idx]);
    } else {
        obs.push(f64::NAN);
    }

    if idx > 0 {
        obs.push(data.signal_close[idx - 1]);
        if let Some(vol) = data.volume.as_ref() {
            obs.push(vol[idx - 1]);
        }
    } else {
        obs.push(f64::NAN);
        if data.volume.is_some() {
            obs.push(f64::NAN);
        }
    }

    obs.push(equity);
    obs.push(unrealized_pnl / denom);
    obs.push(realized_pnl / denom);

    for col in data.feature_cols.iter() {
        obs.push(*col.get(idx.saturating_sub(1)).unwrap_or(&f64::NAN));
    }

    if let Some(dt) = data
        .datetime_ns
        .as_ref()
        .and_then(|d| d.get(idx.saturating_sub(1)))
    {
        let dt = chrono::DateTime::<chrono::Utc>::from_timestamp_nanos(*dt);
        let hour = dt.hour() as f64 + dt.minute() as f64 / 60.0;
        let angle = 2.0 * std::f64::consts::PI * (hour / 24.0);
        obs.push(angle.sin());
        obs.push(angle.cos());
    } else {
        obs.push(f64::NAN);
        obs.push(f64::NAN);
    }

    obs.push(position as f64);

    let session_val = data
        .session_open
        .as_ref()
        .and_then(|m| m.get(idx.saturating_sub(1)))
        .map(|b| if *b { 1.0 } else { 0.0 })
        .unwrap_or(f64::NAN);
    let margin_val = data
        .margin_ok
        .get(idx.saturating_sub(1))
        .map(|b| if *b { 1.0 } else { 0.0 })
        .unwrap_or(f64::NAN);
    obs.push(session_val);
    obs.push(margin_val);
}

fn build_observation_normalized(
    data: &DataSet,
    idx: usize,
    position: i32,
    equity: f64,
    unrealized_pnl: f64,
    realized_pnl: f64,
    denom: f64,
    obs: &mut Vec<f64>,
) {
    use chrono::Timelike;
    use chrono_tz::America::New_York;

    let prev_idx = idx.saturating_sub(1);
    let prev_prev_idx = idx.saturating_sub(2);
    let prev_close = data.signal_close.get(prev_idx).copied().unwrap_or(f64::NAN);
    let prev_prev_close = data
        .signal_close
        .get(prev_prev_idx)
        .copied()
        .unwrap_or(f64::NAN);
    let open_t = data.signal_open.get(idx).copied().unwrap_or(f64::NAN);

    obs.push(relative_change(open_t, prev_close));
    obs.push(relative_change(prev_close, prev_prev_close));
    if idx > 0 {
        if let Some(vol) = data.volume.as_ref() {
            let current = vol.get(prev_idx).copied().unwrap_or(f64::NAN);
            let previous = vol.get(prev_prev_idx).copied().unwrap_or(f64::NAN);
            obs.push(log_volume_delta(current, previous));
        }
    } else if data.volume.is_some() {
        obs.push(f64::NAN);
    }

    obs.push((equity / denom) - 1.0);
    obs.push(unrealized_pnl / denom);
    obs.push(realized_pnl / denom);

    for col in data.feature_cols.iter() {
        obs.push(*col.get(prev_idx).unwrap_or(&f64::NAN));
    }

    if let Some(dt) = data.datetime_ns.as_ref().and_then(|d| d.get(prev_idx)) {
        let dt = chrono::DateTime::<chrono::Utc>::from_timestamp_nanos(*dt);
        let dt_et = dt.with_timezone(&New_York);
        let hour = dt_et.hour() as f64 + dt_et.minute() as f64 / 60.0;
        let angle = 2.0 * std::f64::consts::PI * (hour / 24.0);
        obs.push(angle.sin());
        obs.push(angle.cos());
    } else {
        obs.push(f64::NAN);
        obs.push(f64::NAN);
    }

    obs.push(position as f64);

    let session_val = data
        .session_open
        .as_ref()
        .and_then(|m| m.get(prev_idx))
        .map(|b| if *b { 1.0 } else { 0.0 })
        .unwrap_or(f64::NAN);
    let margin_val = data
        .margin_ok
        .get(prev_idx)
        .map(|b| if *b { 1.0 } else { 0.0 })
        .unwrap_or(f64::NAN);
    obs.push(session_val);
    obs.push(margin_val);
}

fn ordered_feature_cols_legacy(
    mut feats: std::collections::HashMap<String, Vec<f64>>,
    open: &[f64],
    close: &[f64],
    high: &[f64],
    low: &[f64],
) -> Result<Vec<Vec<f64>>> {
    let atr_14 = feats
        .get("atr_14")
        .expect("missing atr_14 for delta features");
    let ema_11 = feats
        .get("ema_11")
        .expect("missing ema_11 for delta features");
    let ema_53 = feats
        .get("ema_53")
        .expect("missing ema_53 for delta features");
    let hma_11 = feats
        .get("hma_11")
        .expect("missing hma_11 for delta features");
    let kama_19 = feats
        .get("kama_19")
        .expect("missing kama_19 for delta features");
    let vwap_dist_20 = feats
        .get(&format!("vwap_dist_{}", midas_env::features::VWAP_PERIOD))
        .expect("missing vwap distance for delta features");
    let rvol_20 = feats
        .get(&format!("rvol_{}", midas_env::features::RVOL_PERIOD))
        .expect("missing rvol for delta features");

    let ret_1 = log_return(close, 1);
    let ret_3 = log_return(close, 3);
    let gap_open = gap_open_series(open, close, atr_14);
    let body_1 = candle_body_series(open, close, atr_14);
    let upper_wick_1 = upper_wick_series(open, close, high, atr_14);
    let lower_wick_1 = lower_wick_series(open, close, low, atr_14);
    let ema_11_slope = normalized_delta(ema_11, atr_14);
    let hma_11_slope = normalized_delta(hma_11, atr_14);
    let kama_19_slope = normalized_delta(kama_19, atr_14);
    let fast_slow_spread = normalized_spread(ema_11, ema_53, atr_14);
    let fast_slow_spread_delta = first_difference(&fast_slow_spread);
    let vwap_dist_delta = first_difference(vwap_dist_20);
    let rvol_delta = first_difference(rvol_20);

    let mut cols = Vec::new();
    for &p in midas_env::features::periods() {
        cols.push(feats.remove(&format!("sma_{p}")).unwrap());
        cols.push(feats.remove(&format!("ema_{p}")).unwrap());
        cols.push(feats.remove(&format!("hma_{p}")).unwrap());
        cols.push(feats.remove(&format!("kama_{p}")).unwrap());
        cols.push(feats.remove(&format!("alma_{p}")).unwrap());
    }
    for &p in midas_env::features::ATR_PERIODS.iter() {
        cols.push(feats.remove(&format!("atr_{p}")).unwrap());
    }
    cols.push(
        feats
            .remove(&format!("rvol_{}", midas_env::features::RVOL_PERIOD))
            .unwrap(),
    );
    cols.push(
        feats
            .remove(&format!("cmf_{}", midas_env::features::CMF_PERIOD))
            .unwrap(),
    );
    cols.push(
        feats
            .remove(&format!("vwap_dist_{}", midas_env::features::VWAP_PERIOD))
            .unwrap(),
    );
    cols.push(feats.remove("obv").unwrap());
    cols.push(ret_1);
    cols.push(ret_3);
    cols.push(gap_open);
    cols.push(body_1);
    cols.push(upper_wick_1);
    cols.push(lower_wick_1);
    cols.push(ema_11_slope);
    cols.push(hma_11_slope);
    cols.push(kama_19_slope);
    cols.push(fast_slow_spread);
    cols.push(fast_slow_spread_delta);
    cols.push(vwap_dist_delta);
    cols.push(rvol_delta);
    Ok(cols)
}

fn ordered_feature_cols_normalized(
    mut feats: std::collections::HashMap<String, Vec<f64>>,
    open: &[f64],
    close: &[f64],
    high: &[f64],
    low: &[f64],
    volume: Option<&[f64]>,
) -> Result<Vec<Vec<f64>>> {
    let atr_14 = feats
        .get("atr_14")
        .expect("missing atr_14 for delta features")
        .clone();
    let ema_11 = feats
        .get("ema_11")
        .expect("missing ema_11 for delta features")
        .clone();
    let ema_53 = feats
        .get("ema_53")
        .expect("missing ema_53 for delta features")
        .clone();
    let hma_11 = feats
        .get("hma_11")
        .expect("missing hma_11 for delta features")
        .clone();
    let kama_19 = feats
        .get("kama_19")
        .expect("missing kama_19 for delta features")
        .clone();
    let vwap_dist_20 = feats
        .get(&format!("vwap_dist_{}", midas_env::features::VWAP_PERIOD))
        .expect("missing vwap distance for delta features")
        .clone();
    let rvol_20 = feats
        .get(&format!("rvol_{}", midas_env::features::RVOL_PERIOD))
        .expect("missing rvol for delta features")
        .clone();
    let obv = feats.remove("obv").expect("missing obv feature");
    let obv_impulse = normalized_obv_impulse(&obv, volume);

    let ret_1 = log_return(close, 1);
    let ret_3 = log_return(close, 3);
    let gap_open = gap_open_series(open, close, &atr_14);
    let body_1 = candle_body_series(open, close, &atr_14);
    let upper_wick_1 = upper_wick_series(open, close, high, &atr_14);
    let lower_wick_1 = lower_wick_series(open, close, low, &atr_14);
    let ema_11_slope = normalized_delta(&ema_11, &atr_14);
    let hma_11_slope = normalized_delta(&hma_11, &atr_14);
    let kama_19_slope = normalized_delta(&kama_19, &atr_14);
    let fast_slow_spread = normalized_spread(&ema_11, &ema_53, &atr_14);
    let fast_slow_spread_delta = first_difference(&fast_slow_spread);
    let vwap_dist_delta = first_difference(&vwap_dist_20);
    let rvol_delta = first_difference(&rvol_20);

    let mut cols = Vec::new();
    for &p in midas_env::features::periods() {
        cols.push(normalize_level_feature(
            &feats.remove(&format!("sma_{p}")).unwrap(),
            close,
            &atr_14,
        ));
        cols.push(normalize_level_feature(
            &feats.remove(&format!("ema_{p}")).unwrap(),
            close,
            &atr_14,
        ));
        cols.push(normalize_level_feature(
            &feats.remove(&format!("hma_{p}")).unwrap(),
            close,
            &atr_14,
        ));
        cols.push(normalize_level_feature(
            &feats.remove(&format!("kama_{p}")).unwrap(),
            close,
            &atr_14,
        ));
        cols.push(normalize_level_feature(
            &feats.remove(&format!("alma_{p}")).unwrap(),
            close,
            &atr_14,
        ));
    }
    for &p in midas_env::features::ATR_PERIODS.iter() {
        cols.push(normalize_range_feature(
            &feats.remove(&format!("atr_{p}")).unwrap(),
            close,
        ));
    }
    cols.push(
        feats
            .remove(&format!("rvol_{}", midas_env::features::RVOL_PERIOD))
            .unwrap(),
    );
    cols.push(
        feats
            .remove(&format!("cmf_{}", midas_env::features::CMF_PERIOD))
            .unwrap(),
    );
    cols.push(
        feats
            .remove(&format!("vwap_dist_{}", midas_env::features::VWAP_PERIOD))
            .unwrap(),
    );
    cols.push(obv_impulse);
    cols.push(ret_1);
    cols.push(ret_3);
    cols.push(gap_open);
    cols.push(body_1);
    cols.push(upper_wick_1);
    cols.push(lower_wick_1);
    cols.push(ema_11_slope);
    cols.push(hma_11_slope);
    cols.push(kama_19_slope);
    cols.push(fast_slow_spread);
    cols.push(fast_slow_spread_delta);
    cols.push(vwap_dist_delta);
    cols.push(rvol_delta);
    Ok(cols)
}

fn observation_len(
    open: &[f64],
    close: &[f64],
    volume: Option<&[f64]>,
    feature_cols: &[Vec<f64>],
) -> usize {
    let mut len = 0;
    len += 3;
    len += 1;
    if volume.is_some() {
        len += 1;
    }
    len += 1;
    len += feature_cols.len();
    len += 2;
    len += 1;
    len += 2;
    if len == 0 || open.is_empty() || close.is_empty() {
        0
    } else {
        len
    }
}

fn safe_div(num: f64, denom: f64) -> f64 {
    if !num.is_finite() || !denom.is_finite() || denom.abs() < 1e-8 {
        f64::NAN
    } else {
        num / denom
    }
}

fn log_return(values: &[f64], lag: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; values.len()];
    for i in lag..values.len() {
        let current = values[i];
        let prior = values[i - lag];
        if current.is_sign_positive() && prior.is_sign_positive() {
            out[i] = (current / prior).ln();
        }
    }
    out
}

fn gap_open_series(open: &[f64], close: &[f64], atr: &[f64]) -> Vec<f64> {
    let len = open.len().min(close.len()).min(atr.len());
    let mut out = vec![f64::NAN; len];
    for i in 0..len.saturating_sub(1) {
        out[i] = safe_div(open[i + 1] - close[i], atr[i]);
    }
    out
}

fn candle_body_series(open: &[f64], close: &[f64], atr: &[f64]) -> Vec<f64> {
    let len = open.len().min(close.len()).min(atr.len());
    let mut out = vec![f64::NAN; len];
    for i in 0..len {
        out[i] = safe_div(close[i] - open[i], atr[i]);
    }
    out
}

fn upper_wick_series(open: &[f64], close: &[f64], high: &[f64], atr: &[f64]) -> Vec<f64> {
    let len = open.len().min(close.len()).min(high.len()).min(atr.len());
    let mut out = vec![f64::NAN; len];
    for i in 0..len {
        let candle_top = open[i].max(close[i]);
        out[i] = safe_div(high[i] - candle_top, atr[i]);
    }
    out
}

fn lower_wick_series(open: &[f64], close: &[f64], low: &[f64], atr: &[f64]) -> Vec<f64> {
    let len = open.len().min(close.len()).min(low.len()).min(atr.len());
    let mut out = vec![f64::NAN; len];
    for i in 0..len {
        let candle_bottom = open[i].min(close[i]);
        out[i] = safe_div(candle_bottom - low[i], atr[i]);
    }
    out
}

fn normalized_delta(values: &[f64], norm: &[f64]) -> Vec<f64> {
    let len = values.len().min(norm.len());
    let mut out = vec![f64::NAN; len];
    for i in 1..len {
        out[i] = safe_div(values[i] - values[i - 1], norm[i]);
    }
    out
}

fn normalized_spread(fast: &[f64], slow: &[f64], norm: &[f64]) -> Vec<f64> {
    let len = fast.len().min(slow.len()).min(norm.len());
    let mut out = vec![f64::NAN; len];
    for i in 0..len {
        out[i] = safe_div(fast[i] - slow[i], norm[i]);
    }
    out
}

fn first_difference(values: &[f64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; values.len()];
    for i in 1..values.len() {
        let current = values[i];
        let prior = values[i - 1];
        if current.is_finite() && prior.is_finite() {
            out[i] = current - prior;
        }
    }
    out
}

fn relative_change(current: f64, previous: f64) -> f64 {
    if current.is_finite() && previous.is_finite() && previous.abs() > 1e-8 {
        (current - previous) / previous
    } else {
        f64::NAN
    }
}

fn log_volume_delta(current: f64, previous: f64) -> f64 {
    if current.is_sign_positive() && previous.is_sign_positive() {
        (current / previous).ln()
    } else {
        f64::NAN
    }
}

fn normalize_level_feature(values: &[f64], close: &[f64], atr: &[f64]) -> Vec<f64> {
    let len = values.len().min(close.len()).min(atr.len());
    let mut out = vec![f64::NAN; len];
    for i in 0..len {
        let value = values[i];
        let anchor = close[i];
        let scale = atr[i];
        if value.is_finite() && anchor.is_finite() && scale.is_finite() && scale.abs() > 1e-8 {
            out[i] = (value - anchor) / scale;
        } else if value.is_finite() && anchor.is_finite() && anchor.abs() > 1e-8 {
            out[i] = (value - anchor) / anchor;
        }
    }
    out
}

fn normalize_range_feature(values: &[f64], close: &[f64]) -> Vec<f64> {
    let len = values.len().min(close.len());
    let mut out = vec![f64::NAN; len];
    for i in 0..len {
        let value = values[i];
        let anchor = close[i];
        if value.is_finite() && anchor.is_finite() && anchor.abs() > 1e-8 {
            out[i] = value / anchor;
        }
    }
    out
}

fn normalized_obv_impulse(obv: &[f64], volume: Option<&[f64]>) -> Vec<f64> {
    let Some(volume) = volume else {
        return vec![f64::NAN; obv.len()];
    };
    let len = obv.len().min(volume.len());
    let diff = first_difference(obv);
    let vol_sma = midas_env::features::sma(volume, midas_env::features::RVOL_PERIOD);
    let mut out = vec![f64::NAN; len];
    for i in 0..len {
        let flow = diff[i];
        let scale = vol_sma[i];
        if flow.is_finite() && scale.is_finite() && scale.abs() > 1e-8 {
            out[i] = flow / scale;
        }
    }
    out
}

fn series_to_f64(series: &Series) -> Result<Vec<f64>> {
    let out = series
        .iter()
        .map(|v| match v {
            AnyValue::Float64(v) => v,
            AnyValue::Float32(v) => v as f64,
            AnyValue::Int64(v) => v as f64,
            AnyValue::Int32(v) => v as f64,
            AnyValue::UInt32(v) => v as f64,
            AnyValue::UInt64(v) => v as f64,
            _ => f64::NAN,
        })
        .collect();
    Ok(out)
}

fn series_to_i64(series: &Series) -> Result<Vec<i64>> {
    series
        .iter()
        .enumerate()
        .map(|(index, value)| match value {
            AnyValue::Datetime(value, unit, _) => Ok(datetime_to_ns(value, unit)),
            AnyValue::DatetimeOwned(value, unit, _) => Ok(datetime_to_ns(value, unit)),
            AnyValue::Int64(value) => Ok(value),
            AnyValue::Int32(value) => Ok(value as i64),
            AnyValue::UInt64(value) => i64::try_from(value)
                .with_context(|| format!("timestamp at row {index} does not fit in i64")),
            AnyValue::UInt32(value) => Ok(value as i64),
            other => anyhow::bail!(
                "unsupported timestamp value at row {index}: {other:?}; expected ts_ns/date/timestamp to be integer or datetime"
            ),
        })
        .collect()
}

fn datetime_to_ns(value: i64, unit: TimeUnit) -> i64 {
    match unit {
        TimeUnit::Nanoseconds => value,
        TimeUnit::Microseconds => value.saturating_mul(1_000),
        TimeUnit::Milliseconds => value.saturating_mul(1_000_000),
    }
}

fn series_to_bool(series: &Series) -> Result<Vec<bool>> {
    let out = series
        .iter()
        .map(|v| match v {
            AnyValue::Boolean(v) => v,
            AnyValue::UInt8(v) => v != 0,
            AnyValue::UInt16(v) => v != 0,
            AnyValue::UInt32(v) => v != 0,
            AnyValue::UInt64(v) => v != 0,
            AnyValue::Int8(v) => v != 0,
            AnyValue::Int16(v) => v != 0,
            AnyValue::Int32(v) => v != 0,
            AnyValue::Int64(v) => v != 0,
            AnyValue::Float32(v) => v != 0.0,
            AnyValue::Float64(v) => v != 0.0,
            _ => false,
        })
        .collect();
    Ok(out)
}

fn build_session_mask(datetimes_ns: &[i64], globex: bool) -> Vec<bool> {
    use chrono::Timelike;
    use chrono_tz::America::New_York;

    datetimes_ns
        .iter()
        .map(|ns| {
            let dt_utc = chrono::DateTime::<chrono::Utc>::from_timestamp_nanos(*ns);
            let dt_et = dt_utc.with_timezone(&New_York);
            let hour = dt_et.hour() as f64 + dt_et.minute() as f64 / 60.0;
            if globex {
                hour < 17.0 || hour >= 18.0
            } else {
                (hour >= 9.5) && (hour <= 16.0)
            }
        })
        .collect()
}

fn build_minutes_to_close(datetimes_ns: &[i64], globex: bool) -> Vec<f64> {
    use chrono::Timelike;
    use chrono_tz::America::New_York;

    datetimes_ns
        .iter()
        .map(|ns| {
            let dt_utc = chrono::DateTime::<chrono::Utc>::from_timestamp_nanos(*ns);
            let dt_et = dt_utc.with_timezone(&New_York);
            let hour = dt_et.hour() as f64 + dt_et.minute() as f64 / 60.0;
            let minutes = if globex {
                if hour < 17.0 {
                    (17.0 - hour) * 60.0
                } else if hour >= 18.0 {
                    ((24.0 - hour) + 17.0) * 60.0
                } else {
                    0.0
                }
            } else if hour <= 16.0 {
                (16.0 - hour) * 60.0
            } else {
                0.0
            };
            if minutes.is_finite() {
                minutes.max(0.0)
            } else {
                0.0
            }
        })
        .collect()
}
