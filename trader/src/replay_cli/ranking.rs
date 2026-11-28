#[cfg(all(feature = "replay", feature = "tradovate"))]
use super::formatting::display_estimate_f64;
use crate::cli::RankReplaySweepArgs;
use anyhow::Result;
#[cfg(not(all(feature = "replay", feature = "tradovate")))]
use anyhow::bail;

pub(crate) fn rank_replay_sweep(args: RankReplaySweepArgs) -> Result<()> {
    #[cfg(not(feature = "replay"))]
    {
        let _ = args;
        bail!("replay sweep ranking requires `--features replay`");
    }

    #[cfg(all(feature = "replay", not(feature = "tradovate")))]
    {
        let _ = args;
        bail!("replay sweep ranking requires the Tradovate replay module in this build");
    }

    #[cfg(all(feature = "replay", feature = "tradovate"))]
    {
        let metric = crate::tradovate::ReplaySweepRankingMetric::parse(&args.metric)?;
        let options = crate::tradovate::ReplaySweepRankingOptions {
            metric,
            fee_scenario: args.fee_scenario,
            limit: args.limit,
            min_closed_trades: args.min_closed_trades,
            max_drawdown_pct: args.max_drawdown_pct,
        };
        let document = crate::tradovate::rank_replay_sweep(
            &args.summary,
            args.plan.as_deref(),
            options,
            args.output.as_deref(),
            args.csv.as_deref(),
        )?;
        println!(
            "Replay sweep {} ranked {} candidates with {} ({} rows).",
            document.sweep_id,
            document.total_completed_candidates,
            document.metric.label(),
            document.rows.len()
        );
        for row in &document.rows {
            println!(
                "#{:>3} {:<24} metric={} net_pnl={} drawdown_pct={} neighborhood={} robustness={}",
                row.rank,
                row.run_id,
                display_estimate_f64(row.metric_value),
                display_estimate_f64(row.net_pnl),
                display_estimate_f64(row.max_drawdown_pct),
                row.neighborhood_count,
                display_estimate_f64(row.robustness_score),
            );
        }
        for warning in &document.warnings {
            println!("Warning: {warning}");
        }
        if let Some(output) = args.output {
            println!("Ranking JSON: {}", output.display());
        }
        if let Some(csv) = args.csv {
            println!("Ranking CSV: {}", csv.display());
        }
        Ok(())
    }
}
