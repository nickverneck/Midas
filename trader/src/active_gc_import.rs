//! Import the locally constructed active GC tape into an isolated replay cache.
//!
//! This preserves the existing causally selected active series and lets the
//! normal Rust raw-tick aggregation and replay code consume it. The tape is a
//! back-adjusted continuous series, not an exchange-listed contract.

use crate::broker::BrokerKind;
use crate::cli::ImportActiveGcTapeArgs;
use crate::config::TradingEnvironment;
use crate::replay_cache::{
    ReplayCacheContract, ReplayCacheInstrument, ReplayCacheLibrary, ReplayCacheRawTickRow,
    ReplayCacheRawTicksWrite, ReplayCacheTickSpecs, write_raw_ticks_parquet_cache,
};
use anyhow::{Context, Result, ensure};
use chrono::{DateTime, Utc};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufRead, BufReader};

const TICK_SIZE: f64 = 0.10;
const VALUE_PER_POINT: f64 = 100.0;

pub(crate) fn import_active_gc_tape(args: ImportActiveGcTapeArgs) -> Result<()> {
    ensure!(
        args.input.is_file(),
        "missing active GC tape: {}",
        args.input.display()
    );
    ensure!(
        !args.cache_dir.exists(),
        "replay-cache root already exists; use a new path to preserve existing cache data: {}",
        args.cache_dir.display()
    );
    let holdout_start = DateTime::parse_from_rfc3339(&args.holdout_start)
        .with_context(|| format!("parse holdout start {:?}", args.holdout_start))?
        .with_timezone(&Utc);

    let source_path = args.input.canonicalize()?;
    let file =
        File::open(&source_path).with_context(|| format!("open {}", source_path.display()))?;
    let mut reader = BufReader::with_capacity(2 * 1024 * 1024, file);
    let mut line = String::new();
    let mut hasher = Sha256::new();
    let mut ticks = Vec::new();
    let mut first_timestamp = None;
    let mut previous_ns = None;
    let mut previous_contract = String::new();
    let mut active_contracts = std::collections::BTreeSet::new();
    let mut index = 0_i64;

    let header_bytes = reader.read_line(&mut line)?;
    ensure!(header_bytes > 0, "active GC tape is empty");
    hasher.update(line.as_bytes());
    ensure!(
        line.trim_end_matches(['\r', '\n']) == "ts_ns,price,size,active_contract",
        "unexpected active GC tape header"
    );
    line.clear();

    loop {
        let bytes_read = reader.read_line(&mut line)?;
        if bytes_read == 0 {
            break;
        }
        hasher.update(line.as_bytes());
        let row = line.trim_end_matches(['\r', '\n']);
        let mut fields = row.split(',');
        let ts_ns = fields
            .next()
            .context("active GC row missing ts_ns")?
            .parse::<i64>()?;
        let price = fields
            .next()
            .context("active GC row missing price")?
            .parse::<f64>()?;
        let size = fields
            .next()
            .context("active GC row missing size")?
            .parse::<f64>()?;
        let active_contract = fields.next().context("active GC row missing contract")?;
        ensure!(
            fields.next().is_none(),
            "active GC row has unexpected columns"
        );
        ensure!(
            active_contract.starts_with("GC"),
            "non-GC source contract {active_contract:?}"
        );
        ensure!(
            price.is_finite() && price > 0.0,
            "invalid GC price at row {}",
            index + 2
        );
        ensure!(
            size.is_finite() && size >= 0.0,
            "invalid GC size at row {}",
            index + 2
        );
        ensure!(
            ((price / TICK_SIZE) - (price / TICK_SIZE).round()).abs() <= 1e-4,
            "GC price is not aligned to the 0.10 tick at row {}",
            index + 2
        );
        ensure!(
            previous_ns.is_none_or(|previous| previous <= ts_ns),
            "active GC tape is not chronological"
        );
        ensure!(
            ts_ns
                < holdout_start
                    .timestamp_nanos_opt()
                    .context("holdout start outside nanosecond range")?,
            "active GC tape reaches the reserved final holdout at row {}",
            index + 2
        );
        let timestamp = DateTime::<Utc>::from_timestamp_nanos(ts_ns);
        if first_timestamp.is_none() {
            first_timestamp = Some(timestamp);
        }
        if previous_contract != active_contract {
            active_contracts.insert(active_contract.to_string());
            previous_contract.clear();
            previous_contract.push_str(active_contract);
        }
        let trade_date = timestamp.format("%Y%m%d").to_string().parse::<i32>().ok();
        ticks.push(ReplayCacheRawTickRow {
            timestamp,
            ts_ns,
            tick_id: Some(index + 1),
            price,
            size,
            bid_price: None,
            bid_size: None,
            ask_price: None,
            ask_size: None,
            chart_id: None,
            trade_date,
            packet_source: None,
            packet_base_ts_ms: None,
            packet_base_price_ticks: None,
        });
        previous_ns = Some(ts_ns);
        index += 1;
        line.clear();
    }
    ensure!(!ticks.is_empty(), "active GC tape has no usable trades");
    let request_start = first_timestamp.context("active GC first timestamp missing")?;
    let request_end = ticks
        .last()
        .expect("non-empty tape")
        .timestamp
        .checked_add_signed(chrono::Duration::nanoseconds(1))
        .context("last GC timestamp cannot be extended")?;
    let source_sha256 = format!("{:x}", hasher.finalize());
    let count = ticks.len();

    let outcome = write_raw_ticks_parquet_cache(ReplayCacheRawTicksWrite {
        cache_root: args.cache_dir.clone(),
        target: None,
        provider: BrokerKind::Tradovate,
        env: TradingEnvironment::Sim,
        instrument: ReplayCacheInstrument {
            symbol: "GC".to_string(),
            name: Some("GC causally rolled active-contract tape".to_string()),
            exchange: Some("COMEX".to_string()),
        },
        contract: ReplayCacheContract {
            symbol: "GC-ACTIVE".to_string(),
            id: None,
            expiration: None,
        },
        request_start,
        request_end,
        download_request: json!({
            "provider": "local_active_contract_roll",
            "source": source_path.display().to_string(),
            "source_sha256": source_sha256,
            "source_rows": count,
            "active_contracts": active_contracts,
            "holdout_start": holdout_start,
            "source_roll_policy": "five prior completed sessions by volume; tick-rounded preceding-session synchronized basis",
        }),
        tick_specs: ReplayCacheTickSpecs {
            tick_size: TICK_SIZE,
            value_per_point: VALUE_PER_POINT,
        },
        contract_metadata: None,
        session_template: Some("Globex".to_string()),
        ticks,
        warnings: vec![
            "Local active-contract tape uses causal roll selection and preceding-session back-adjustment; a roll-adjusted continuous series is a research proxy, not an executable listed contract.".to_string(),
            "Source contains trade prints only; bid/ask quotes, aggressor side, and queue position are unavailable.".to_string(),
            "The reserved final holdout is excluded by the importer and was not opened.".to_string(),
        ],
        display_name: Some("GC causally rolled active tape (pre-holdout)".to_string()),
        tags: Some(vec!["active-contract".to_string(), "local-roll".to_string(), "research".to_string()]),
        notes: Some(format!(
            "Imported from {} with SHA-256 {}. Active listed contracts: {}. Tick size $0.10; point value $100; GC tick value $10.",
            source_path.display(), source_sha256, active_contracts.iter().cloned().collect::<Vec<_>>().join(", ")
        )),
    })?;

    let manifest = ReplayCacheLibrary::scan(&args.cache_dir)
        .resolve_unique_raw_ticks_parquet(None)?
        .context("imported cache did not resolve to a raw-tick dataset")?;
    ensure!(
        manifest.manifest.contract.symbol == "GC-ACTIVE",
        "unexpected imported cache contract"
    );
    println!("Imported active GC replay tape");
    println!("  rows: {count}");
    println!("  source SHA-256: {source_sha256}");
    println!("  cache: {}", outcome.dataset_dir.display());
    println!("  manifest: {}", outcome.manifest_path.display());
    println!("  parquet: {}", outcome.data_path.display());
    println!(
        "  contracts: {}",
        active_contracts.into_iter().collect::<Vec<_>>().join(", ")
    );
    Ok(())
}
