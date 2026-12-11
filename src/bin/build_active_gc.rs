//! Build a causally rolled GC continuous raw-trade tape from exact-contract
//! Databento caches. Contract selection uses only prior completed sessions.

use anyhow::{Context, Result, bail};
use chrono::{DateTime, NaiveDate, NaiveTime, Utc};
use chrono_tz::America::New_York;
use clap::Parser;
use polars::prelude::{ParquetReader, SerReader};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

const TICK_SIZE: f64 = 0.10;

#[derive(Debug, Parser)]
#[command(about = "Create a causally rolled active-contract GC trade tape")]
struct Args {
    /// Contract=path pairs, repeated once per exact-contract tick parquet.
    #[arg(long = "input", required = true)]
    inputs: Vec<String>,
    /// Explicit active contract at the start of the source history. This is
    /// fixed metadata, not selected from the seed session's volume.
    #[arg(long)]
    seed_contract: String,
    /// New raw tick CSV path. Existing output is never overwritten.
    #[arg(long)]
    output: PathBuf,
    /// New directory for selection and liquidity provenance.
    #[arg(long)]
    audit_dir: PathBuf,
}

#[derive(Debug, Clone, Default)]
struct SessionStats {
    prints: u64,
    volume: f64,
    first_ns: i64,
    first_price: f64,
    last_ns: i64,
    last_price: f64,
}

#[derive(Debug, Clone)]
struct InputFile {
    contract: String,
    path: PathBuf,
}

#[derive(Debug, Serialize)]
struct Provenance {
    schema: &'static str,
    market: &'static str,
    tick_size: f64,
    contract_multiplier: f64,
    source_inputs: Vec<SourceProvenance>,
    sessions: usize,
    active_contracts: Vec<String>,
    rolls: usize,
    output: String,
    output_sha256: String,
    selection_rule: &'static str,
    roll_adjustment: &'static str,
    reserved_final_holdout_opened: bool,
    limitations: Vec<&'static str>,
}

#[derive(Debug, Serialize)]
struct SourceProvenance {
    contract: String,
    path: String,
    sha256: String,
    prints: u64,
    first_session: Option<String>,
    last_session: Option<String>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.output.exists() || args.audit_dir.exists() {
        bail!("output and audit directory must both be new paths");
    }
    let inputs = args
        .inputs
        .iter()
        .map(|value| parse_input(value))
        .collect::<Result<Vec<_>>>()?;
    if inputs.len() < 2 {
        bail!("at least two GC contract inputs are required for an active series");
    }
    let mut seen = BTreeSet::new();
    for input in &inputs {
        if !seen.insert(input.contract.clone()) {
            bail!("duplicate contract {}", input.contract);
        }
        if !input.path.is_file() {
            bail!("missing input {}", input.path.display());
        }
    }
    fs::create_dir_all(&args.audit_dir)?;

    let mut summaries = BTreeMap::<String, BTreeMap<NaiveDate, SessionStats>>::new();
    let mut source_meta = Vec::new();
    for input in &inputs {
        eprintln!("summarizing {}", input.contract);
        let (per_session, count) = summarize_contract(input)?;
        let dates = per_session.keys().copied().collect::<Vec<_>>();
        source_meta.push(SourceProvenance {
            contract: input.contract.clone(),
            path: input.path.display().to_string(),
            sha256: sha256_file(&input.path)?,
            prints: count,
            first_session: dates.first().map(ToString::to_string),
            last_session: dates.last().map(ToString::to_string),
        });
        summaries.insert(input.contract.clone(), per_session);
    }

    let sessions = summaries
        .values()
        .flat_map(|rows| rows.keys().copied())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    if sessions.len() < 30 {
        bail!("only {} shared-source sessions found", sessions.len());
    }
    let seed_contract = args.seed_contract.to_ascii_uppercase();
    if !summaries.contains_key(&seed_contract) {
        bail!("seed contract {seed_contract} was not supplied as an input");
    }
    let active_by_session = choose_active_contracts(&sessions, &summaries, &seed_contract);
    let (offset_by_session, selection_rows, roll_count) =
        compute_roll_offsets(&sessions, &active_by_session, &summaries, &inputs)?;
    write_liquidity_csv(
        &args.audit_dir.join("contract-session-liquidity.csv"),
        &inputs,
        &sessions,
        &summaries,
    )?;
    write_selection_csv(
        &args.audit_dir.join("active-contract-selection.csv"),
        &selection_rows,
    )?;

    let temp_dir = args.audit_dir.join("contract-parts");
    fs::create_dir(&temp_dir)?;
    let mut parts = Vec::new();
    for input in &inputs {
        let part = temp_dir.join(format!("{}.csv", input.contract));
        let mut writer = BufWriter::new(File::create(&part)?);
        write_contract_part(input, &active_by_session, &offset_by_session, &mut writer)?;
        writer.flush()?;
        parts.push(part);
    }
    merge_parts(&parts, &args.output)?;
    fs::remove_dir_all(&temp_dir)?;

    let active_contracts = active_by_session.values().cloned().collect::<BTreeSet<_>>();
    let provenance = Provenance {
        schema: "gc-active-contract-tape-v1",
        market: "GC",
        tick_size: TICK_SIZE,
        contract_multiplier: 100.0,
        source_inputs: source_meta,
        sessions: sessions.len(),
        active_contracts: active_contracts.into_iter().collect(),
        rolls: roll_count,
        output: args.output.display().to_string(),
        output_sha256: sha256_file(&args.output)?,
        selection_rule: "Use the explicitly configured seed contract on the first observed session. Thereafter choose the exact contract with greatest total trade size over the prior five observed sessions; ties retain the previous contract.",
        roll_adjustment: "At a contract switch, add a tick-rounded basis measured from the latest synchronized old/new contract trade pair in the preceding completed session (maximum 5-second timestamp gap), so the adjustment is available before the roll session. If no pair exists, align the contracts using their last observed prices in the preceding session and mark the fallback.",
        reserved_final_holdout_opened: false,
        limitations: vec![
            "The trade schema has no bid/ask, queue, or aggressor-side data.",
            "The seed contract is explicit metadata and must be selected from known contract-calendar/market context before evaluating the source interval.",
            "The five-session volume rule is an explicit roll policy, not an exchange-published active-contract flag.",
            "Roll basis uses only synchronized prices from the preceding session; when that is unavailable the fallback is marked and should be excluded from clean roll analysis.",
        ],
    };
    std::fs::write(
        args.audit_dir.join("provenance.json"),
        serde_json::to_vec_pretty(&provenance)?,
    )?;
    println!(
        "wrote {} sessions, {} rolls, {} exact-contract sources to {}",
        sessions.len(),
        roll_count,
        inputs.len(),
        args.output.display()
    );
    Ok(())
}

fn parse_input(value: &str) -> Result<InputFile> {
    let (contract, path) = value
        .split_once('=')
        .with_context(|| format!("input {value:?} must be CONTRACT=PATH"))?;
    if contract.is_empty() || path.is_empty() {
        bail!("input {value:?} must be CONTRACT=PATH");
    }
    Ok(InputFile {
        contract: contract.to_ascii_uppercase(),
        path: PathBuf::from(path),
    })
}

fn summarize_contract(input: &InputFile) -> Result<(BTreeMap<NaiveDate, SessionStats>, u64)> {
    let file = File::open(&input.path).with_context(|| format!("open {}", input.path.display()))?;
    let df = ParquetReader::new(file)
        .with_columns(Some(vec![
            "ts_ns".to_string(),
            "price".to_string(),
            "size".to_string(),
        ]))
        .finish()
        .with_context(|| format!("read trade columns for {}", input.contract))?;
    let timestamps = df.column("ts_ns")?.i64()?;
    let prices = df.column("price")?.f64()?;
    let sizes = df.column("size")?.f64()?;
    if timestamps.len() != prices.len() || prices.len() != sizes.len() {
        bail!("trade columns differ in length for {}", input.contract);
    }
    let mut output = BTreeMap::<NaiveDate, SessionStats>::new();
    let mut count = 0u64;
    let mut previous_ts = None;
    for (ts, price, size) in timestamps
        .iter()
        .zip(prices.iter())
        .zip(sizes.iter())
        .map(|((a, b), c)| (a, b, c))
    {
        let (Some(ts), Some(price), Some(size)) = (ts, price, size) else {
            continue;
        };
        if !price.is_finite() || !size.is_finite() || size < 0.0 {
            continue;
        }
        if previous_ts.is_some_and(|prior| ts < prior) {
            bail!("{} timestamps are not chronological", input.contract);
        }
        previous_ts = Some(ts);
        let Some(session) = session_date(ts)? else {
            continue;
        };
        let record = output.entry(session).or_default();
        if record.prints == 0 {
            record.first_ns = ts;
            record.first_price = price;
        }
        record.prints += 1;
        record.volume += size;
        record.last_ns = ts;
        record.last_price = price;
        count += 1;
    }
    Ok((output, count))
}

fn session_date(timestamp_ns: i64) -> Result<Option<NaiveDate>> {
    let utc = DateTime::<Utc>::from_timestamp(
        timestamp_ns.div_euclid(1_000_000_000),
        timestamp_ns.rem_euclid(1_000_000_000) as u32,
    )
    .context("timestamp outside chrono range")?;
    let local = utc.with_timezone(&New_York);
    let time = local.time();
    let start = NaiveTime::from_hms_opt(18, 0, 0).unwrap();
    let end = NaiveTime::from_hms_opt(17, 0, 0).unwrap();
    if time >= start {
        Ok(local.date_naive().succ_opt())
    } else if time < end {
        Ok(Some(local.date_naive()))
    } else {
        Ok(None)
    }
}

fn choose_active_contracts(
    sessions: &[NaiveDate],
    summaries: &BTreeMap<String, BTreeMap<NaiveDate, SessionStats>>,
    seed_contract: &str,
) -> BTreeMap<NaiveDate, String> {
    let mut active = BTreeMap::new();
    let mut previous: Option<String> = Some(seed_contract.to_string());
    for (idx, date) in sessions.iter().copied().enumerate() {
        if idx == 0 {
            active.insert(date, seed_contract.to_string());
            continue;
        }
        let history_start = idx.saturating_sub(5);
        let sample_dates = sessions[history_start..idx].to_vec();
        let mut totals = summaries
            .keys()
            .map(|contract| {
                let volume = sample_dates
                    .iter()
                    .filter_map(|sample| summaries[contract].get(sample))
                    .map(|record| record.volume)
                    .sum::<f64>();
                (contract.clone(), volume)
            })
            .collect::<Vec<_>>();
        totals.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| {
                    let a_is_previous = previous.as_ref().is_some_and(|value| value == &a.0);
                    let b_is_previous = previous.as_ref().is_some_and(|value| value == &b.0);
                    b_is_previous.cmp(&a_is_previous)
                })
                .then_with(|| a.0.cmp(&b.0))
        });
        let selected = totals.first().map(|row| row.0.clone()).unwrap_or_default();
        active.insert(date, selected.clone());
        previous = Some(selected);
    }
    active
}

#[derive(Debug)]
struct SelectionRow {
    session: NaiveDate,
    contract: String,
    basis_session: Option<NaiveDate>,
    basis_rule: &'static str,
    trailing_volume: f64,
    offset: f64,
    roll: bool,
    roll_basis_points: Option<f64>,
    roll_timestamp_gap_seconds: Option<f64>,
    roll_fallback: bool,
}

fn compute_roll_offsets(
    sessions: &[NaiveDate],
    active: &BTreeMap<NaiveDate, String>,
    summaries: &BTreeMap<String, BTreeMap<NaiveDate, SessionStats>>,
    inputs: &[InputFile],
) -> Result<(BTreeMap<NaiveDate, f64>, Vec<SelectionRow>, usize)> {
    let mut offsets = BTreeMap::new();
    let mut rows = Vec::new();
    let mut prior_contract: Option<String> = None;
    let mut prior_offset = 0.0;
    let mut rolls = 0usize;
    for (idx, date) in sessions.iter().copied().enumerate() {
        let contract = active
            .get(&date)
            .context("session has no selected contract")?
            .clone();
        let is_roll = prior_contract
            .as_ref()
            .is_some_and(|prior| prior != &contract);
        let mut roll_basis_points = None;
        let mut roll_timestamp_gap_seconds = None;
        let mut roll_fallback = false;
        let mut offset = prior_offset;
        if is_roll {
            rolls += 1;
            let old = prior_contract.as_ref().unwrap();
            let basis_date = sessions[idx - 1];
            let old_input = inputs
                .iter()
                .find(|input| input.contract == *old)
                .context("prior active contract input missing")?;
            let new_input = inputs
                .iter()
                .find(|input| input.contract == contract)
                .context("new active contract input missing")?;
            let (basis, gap_seconds, fallback) = if let Some(pair) =
                latest_synchronized_prices(old_input, new_input, basis_date)?
            {
                (
                    ((pair.old_price - pair.new_price) / TICK_SIZE).round() * TICK_SIZE,
                    pair.gap_ns as f64 / 1e9,
                    false,
                )
            } else {
                let old_stats = summaries
                    .get(old)
                    .and_then(|rows| rows.get(&basis_date))
                    .context("old contract lacks prior-session close for roll fallback")?;
                let new_stats = summaries
                    .get(&contract)
                    .and_then(|rows| rows.get(&basis_date))
                    .context("new contract lacks prior-session close for roll fallback")?;
                (
                    ((old_stats.last_price - new_stats.last_price) / TICK_SIZE).round() * TICK_SIZE,
                    (old_stats.last_ns.abs_diff(new_stats.last_ns) as f64) / 1e9,
                    true,
                )
            };
            offset = prior_offset + basis;
            roll_basis_points = Some((basis / TICK_SIZE).round());
            roll_timestamp_gap_seconds = Some(gap_seconds);
            roll_fallback = fallback;
        }
        offset = (offset / TICK_SIZE).round() * TICK_SIZE;
        offsets.insert(date, offset);
        let _selected_stats = summaries
            .get(&contract)
            .and_then(|rows| rows.get(&date))
            .context("selected contract has no ticks on session")?;
        let basis_session = if idx == 0 {
            None
        } else {
            Some(sessions[idx - 1])
        };
        let trailing_volume = if idx == 0 {
            0.0
        } else {
            sessions[idx.saturating_sub(5)..idx]
                .iter()
                .filter_map(|sample| summaries.get(&contract).and_then(|rows| rows.get(sample)))
                .map(|record| record.volume)
                .sum()
        };
        rows.push(SelectionRow {
            session: date,
            contract: contract.clone(),
            basis_session,
            basis_rule: if idx == 0 {
                "explicit_seed_contract"
            } else {
                "prior_five_sessions_volume"
            },
            trailing_volume,
            offset,
            roll: is_roll,
            roll_basis_points,
            roll_timestamp_gap_seconds,
            roll_fallback,
        });
        prior_contract = Some(contract);
        prior_offset = offset;
    }
    Ok((offsets, rows, rolls))
}

struct SynchronizedPrices {
    old_price: f64,
    new_price: f64,
    gap_ns: i64,
}

/// Find the latest pair of trades from the two contracts in the prior
/// completed session, requiring timestamps within five seconds.
fn latest_synchronized_prices(
    old_input: &InputFile,
    new_input: &InputFile,
    date: NaiveDate,
) -> Result<Option<SynchronizedPrices>> {
    let old = trades_for_session(old_input, date)?;
    let new = trades_for_session(new_input, date)?;
    let (mut i, mut j) = (0usize, 0usize);
    let mut best: Option<(i64, f64, f64, i64)> = None;
    while i < old.len() && j < new.len() {
        let (old_ts, old_price) = old[i];
        let (new_ts, new_price) = new[j];
        let gap = old_ts.abs_diff(new_ts).min(i64::MAX as u64) as i64;
        if gap <= 5_000_000_000 {
            let latest = old_ts.min(new_ts);
            if best
                .as_ref()
                .is_none_or(|(best_ts, _, _, _)| latest > *best_ts)
            {
                best = Some((latest, old_price, new_price, gap));
            }
        }
        if old_ts <= new_ts {
            i += 1;
        } else {
            j += 1;
        }
    }
    Ok(
        best.map(|(_, old_price, new_price, gap_ns)| SynchronizedPrices {
            old_price,
            new_price,
            gap_ns,
        }),
    )
}

fn trades_for_session(input: &InputFile, date: NaiveDate) -> Result<Vec<(i64, f64)>> {
    let file = File::open(&input.path).with_context(|| format!("open {}", input.path.display()))?;
    let df = ParquetReader::new(file)
        .with_columns(Some(vec!["ts_ns".to_string(), "price".to_string()]))
        .finish()
        .with_context(|| format!("read roll-session trades for {}", input.contract))?;
    let timestamps = df.column("ts_ns")?.i64()?;
    let prices = df.column("price")?.f64()?;
    let mut trades = Vec::new();
    for (ts, price) in timestamps.iter().zip(prices.iter()) {
        let (Some(ts), Some(price)) = (ts, price) else {
            continue;
        };
        if session_date(ts)? == Some(date) && price.is_finite() {
            trades.push((ts, price));
        }
    }
    Ok(trades)
}

fn write_liquidity_csv(
    path: &Path,
    inputs: &[InputFile],
    sessions: &[NaiveDate],
    summaries: &BTreeMap<String, BTreeMap<NaiveDate, SessionStats>>,
) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(
        writer,
        "session,contract,prints,volume,first_timestamp_ns,first_price,last_timestamp_ns,last_price"
    )?;
    for session in sessions {
        for input in inputs {
            let Some(stats) = summaries
                .get(&input.contract)
                .and_then(|rows| rows.get(session))
            else {
                continue;
            };
            writeln!(
                writer,
                "{},{},{},{:.6},{},{:.4},{},{:.4}",
                session,
                input.contract,
                stats.prints,
                stats.volume,
                stats.first_ns,
                stats.first_price,
                stats.last_ns,
                stats.last_price
            )?;
        }
    }
    Ok(())
}

fn write_selection_csv(path: &Path, rows: &[SelectionRow]) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(
        writer,
        "session,active_contract,basis_session,selection_rule,trailing_five_session_volume,price_offset,rolled,roll_basis_ticks,roll_basis_pair_time_gap_seconds,roll_adjustment_fallback"
    )?;
    for row in rows {
        writeln!(
            writer,
            "{},{},{},{},{:.6},{:.4},{},{},{},{}",
            row.session,
            row.contract,
            row.basis_session.map(|d| d.to_string()).unwrap_or_default(),
            row.basis_rule,
            row.trailing_volume,
            row.offset,
            row.roll,
            row.roll_basis_points
                .map(|x| x.to_string())
                .unwrap_or_default(),
            row.roll_timestamp_gap_seconds
                .map(|x| format!("{x:.6}"))
                .unwrap_or_default(),
            row.roll_fallback
        )?;
    }
    Ok(())
}

fn write_contract_part(
    input: &InputFile,
    active: &BTreeMap<NaiveDate, String>,
    offsets: &BTreeMap<NaiveDate, f64>,
    writer: &mut impl Write,
) -> Result<()> {
    let file = File::open(&input.path)?;
    let df = ParquetReader::new(file)
        .with_columns(Some(vec![
            "ts_ns".to_string(),
            "price".to_string(),
            "size".to_string(),
        ]))
        .finish()
        .with_context(|| format!("read selected rows for {}", input.contract))?;
    let timestamps = df.column("ts_ns")?.i64()?;
    let prices = df.column("price")?.f64()?;
    let sizes = df.column("size")?.f64()?;
    writeln!(writer, "ts_ns,price,size,active_contract")?;
    for ((timestamp, price), size) in timestamps.iter().zip(prices.iter()).zip(sizes.iter()) {
        let (Some(timestamp), Some(price), Some(size)) = (timestamp, price, size) else {
            continue;
        };
        let Some(session) = session_date(timestamp)? else {
            continue;
        };
        if active.get(&session).map(String::as_str) != Some(input.contract.as_str()) {
            continue;
        }
        let offset = *offsets
            .get(&session)
            .context("missing session roll offset")?;
        let adjusted = price + offset;
        if ((adjusted / TICK_SIZE) - (adjusted / TICK_SIZE).round()).abs() > 1e-6 {
            bail!(
                "price {} for {} is off the GC tick after roll adjustment",
                adjusted,
                input.contract
            );
        }
        writeln!(
            writer,
            "{timestamp},{adjusted:.4},{size:.6},{}",
            input.contract
        )?;
    }
    Ok(())
}

fn merge_parts(parts: &[PathBuf], output: &Path) -> Result<()> {
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut readers = parts
        .iter()
        .map(|path| -> Result<_> {
            let mut reader = BufReader::new(File::open(path)?);
            let mut header = String::new();
            reader.read_line(&mut header)?;
            Ok(reader)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut heap = BinaryHeap::<Reverse<(i64, usize, String)>>::new();
    for (index, reader) in readers.iter_mut().enumerate() {
        if let Some(line) = next_line(reader)? {
            let timestamp = line
                .split(',')
                .next()
                .context("missing part timestamp")?
                .parse::<i64>()?;
            heap.push(Reverse((timestamp, index, line)));
        }
    }
    let mut out = BufWriter::new(File::create(output)?);
    writeln!(out, "ts_ns,price,size,active_contract")?;
    let mut previous = None;
    while let Some(Reverse((timestamp, source, line))) = heap.pop() {
        if previous.is_some_and(|last| timestamp < last) {
            bail!("active-contract output is not chronological");
        }
        previous = Some(timestamp);
        write!(out, "{line}")?;
        if let Some(next) = next_line(&mut readers[source])? {
            let next_ts = next
                .split(',')
                .next()
                .context("missing part timestamp")?
                .parse::<i64>()?;
            heap.push(Reverse((next_ts, source, next)));
        }
    }
    out.flush()?;
    Ok(())
}

fn next_line(reader: &mut impl BufRead) -> Result<Option<String>> {
    let mut line = String::new();
    if reader.read_line(&mut line)? == 0 {
        Ok(None)
    } else {
        Ok(Some(line))
    }
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 1 << 20];
    loop {
        use std::io::Read;
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}
