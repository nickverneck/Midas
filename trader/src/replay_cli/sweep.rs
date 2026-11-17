#[cfg(all(feature = "replay", feature = "tradovate"))]
use super::formatting::{
    display_estimate_bytes, display_estimate_duration, display_estimate_value,
};
use crate::cli::{ProfileReplaySweepArgs, RunReplaySweepArgs, ValidateReplaySweepArgs};
use crate::config::AppConfig;
use anyhow::Result;
#[cfg(not(all(feature = "replay", feature = "tradovate")))]
use anyhow::bail;
#[cfg(all(feature = "replay", feature = "tradovate"))]
use serde::Deserialize;
#[cfg(all(feature = "replay", feature = "tradovate"))]
use std::time::{Duration, Instant};

#[cfg(all(feature = "replay", feature = "tradovate"))]
#[derive(Debug, Deserialize, PartialEq, Eq)]
struct ReplaySweepProgress {
    status: String,
    run_count: usize,
    completed_count: usize,
    failed_count: usize,
    skipped_count: usize,
    active_count: usize,
    pending_count: usize,
    #[serde(default)]
    last_completed_run_id: Option<String>,
}

#[cfg(all(feature = "replay", feature = "tradovate"))]
impl ReplaySweepProgress {
    fn done_count(&self) -> usize {
        self.completed_count + self.failed_count
    }

    fn display_key(&self) -> (String, usize, usize, usize, usize, usize, usize) {
        (
            self.status.clone(),
            self.run_count,
            self.completed_count,
            self.failed_count,
            self.skipped_count,
            self.active_count,
            self.pending_count,
        )
    }
}

#[cfg(all(feature = "replay", feature = "tradovate"))]
fn read_replay_sweep_progress(path: &std::path::Path) -> Option<ReplaySweepProgress> {
    let bytes = std::fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

#[cfg(all(feature = "replay", feature = "tradovate"))]
fn print_replay_sweep_progress(progress: &ReplaySweepProgress, elapsed: Duration) {
    let last = progress
        .last_completed_run_id
        .as_deref()
        .map(|run_id| format!(" | last {run_id}"))
        .unwrap_or_default();
    println!(
        "Replay sweep progress: {}/{} done | completed {} | failed {} | skipped {} | active {} | pending {} | elapsed {}{:}",
        progress.done_count(),
        progress.run_count,
        progress.completed_count,
        progress.failed_count,
        progress.skipped_count,
        progress.active_count,
        progress.pending_count,
        display_estimate_duration(Some(elapsed.as_secs())),
        last,
    );
}

pub(crate) fn validate_replay_sweep(args: ValidateReplaySweepArgs) -> Result<()> {
    #[cfg(not(feature = "replay"))]
    {
        let _ = args;
        bail!("replay sweep validation requires `--features replay`");
    }

    #[cfg(all(feature = "replay", not(feature = "tradovate")))]
    {
        let _ = args;
        bail!("replay sweep validation requires the Tradovate replay module in this build");
    }

    #[cfg(all(feature = "replay", feature = "tradovate"))]
    {
        let spec = crate::tradovate::ReplaySweepSpec::load(&args.spec)?;
        let report = spec.guardrail_report(None)?;
        let plan = spec.plan()?;
        println!("Replay sweep specification is valid.");
        println!("Sweep: {} ({})", spec.sweep_id, spec.name);
        println!("Dataset view: {}", spec.base_dataset_view.id);
        println!("Runs: {}", plan.children.len());
        println!("Parallelism: {}", spec.parallelism);
        println!("Execution mode: {}", spec.execution_mode.label());
        println!(
            "Estimate: input rows {}, memory {}, output {}, runtime {}.",
            display_estimate_value(report.estimate.estimated_input_rows),
            display_estimate_bytes(report.estimate.estimated_memory_bytes),
            display_estimate_bytes(report.estimate.estimated_output_bytes),
            display_estimate_duration(report.estimate.estimated_runtime_seconds),
        );
        for warning in &report.warnings {
            println!("Warning: {warning}");
        }
        for violation in &report.violations {
            println!("Guardrail: {violation}");
        }
        println!(
            "Output formats: {}",
            spec.output_formats
                .iter()
                .map(|format| format.label())
                .collect::<Vec<_>>()
                .join(", ")
        );
        if let Some(output) = args.output {
            plan.save(&output)?;
            println!("Expanded plan: {}", output.display());
        }
        Ok(())
    }
}

pub(crate) async fn run_replay_sweep(config: &AppConfig, args: RunReplaySweepArgs) -> Result<()> {
    #[cfg(not(feature = "replay"))]
    {
        let _ = (config, args);
        bail!("replay sweep execution requires `--features replay`");
    }

    #[cfg(all(feature = "replay", not(feature = "tradovate")))]
    {
        let _ = (config, args);
        bail!("replay sweep execution requires the Tradovate replay module in this build");
    }

    #[cfg(all(feature = "replay", feature = "tradovate"))]
    {
        let spec = crate::tradovate::ReplaySweepSpec::load(&args.spec)?;
        let execution_mode = args
            .execution_mode
            .as_deref()
            .map(crate::tradovate::ReplaySweepExecutionMode::parse)
            .transpose()?;
        let evaluator_mode = args
            .evaluator_mode
            .as_deref()
            .map(crate::broker::ReplayEvaluatorMode::parse)
            .transpose()
            .map_err(|error| anyhow::anyhow!(error))?;
        let report = spec.guardrail_report(Some(&config.replay_cache_dir))?;
        println!(
            "Replay sweep launch estimate: {} combinations, {} parallel jobs, input rows {}, memory {}, output {}, runtime {}.",
            report.estimate.combinations,
            report.estimate.parallel_jobs,
            display_estimate_value(report.estimate.estimated_input_rows),
            display_estimate_bytes(report.estimate.estimated_memory_bytes),
            display_estimate_bytes(report.estimate.estimated_output_bytes),
            display_estimate_duration(report.estimate.estimated_runtime_seconds),
        );
        println!(
            "Execution mode: {}",
            execution_mode.unwrap_or(spec.execution_mode).label()
        );
        println!(
            "Evaluator mode: {}",
            evaluator_mode.unwrap_or(spec.evaluator_mode).config_label()
        );
        for warning in &report.warnings {
            println!("Warning: {warning}");
        }
        for violation in &report.violations {
            println!("Guardrail: {violation}");
        }
        if report.requires_confirmation && !args.allow_large && !args.override_guardrails {
            println!(
                "Large sweep confirmation required: pass --allow-large after reviewing the estimate."
            );
        }
        let status_path = spec.output_dir.join("sweep-status.json");
        let progress_total = report.estimate.combinations;
        println!(
            "Replay sweep progress: 0/{progress_total} done | preparing replay frames; status: {}",
            status_path.display()
        );
        let started = Instant::now();
        let sweep_future = crate::tradovate::run_replay_sweep_with_mode(
            config,
            &args.spec,
            args.no_resume,
            args.allow_large,
            args.override_guardrails,
            execution_mode,
            evaluator_mode,
        );
        tokio::pin!(sweep_future);
        let mut last_progress_key = None;
        let summary = loop {
            tokio::select! {
                result = &mut sweep_future => break result?,
                _ = tokio::time::sleep(Duration::from_secs(1)) => {
                    if let Some(progress) = read_replay_sweep_progress(&status_path) {
                        let key = progress.display_key();
                        if last_progress_key.as_ref() != Some(&key) {
                            print_replay_sweep_progress(&progress, started.elapsed());
                            last_progress_key = Some(key);
                        }
                    }
                }
            }
        };
        println!(
            "Replay sweep {} complete: {} completed, {} failed, {} skipped.",
            summary.sweep_id, summary.completed_count, summary.failed_count, summary.skipped_count
        );
        for warning in &summary.warnings {
            println!("Warning: {warning}");
        }
        Ok(())
    }
}

pub(crate) async fn profile_replay_sweep(
    config: &AppConfig,
    args: ProfileReplaySweepArgs,
) -> Result<()> {
    #[cfg(not(feature = "replay"))]
    {
        let _ = (config, args);
        bail!("replay sweep performance profiling requires `--features replay`");
    }

    #[cfg(all(feature = "replay", not(feature = "tradovate")))]
    {
        let _ = (config, args);
        bail!(
            "replay sweep performance profiling requires the Tradovate replay module in this build"
        );
    }

    #[cfg(all(feature = "replay", feature = "tradovate"))]
    {
        let report = crate::tradovate::run_replay_sweep_performance(
            config,
            &args.spec,
            crate::tradovate::ReplaySweepPerformanceOptions {
                sample_runs: args.sample_runs,
                output_dir: args.output_dir,
                no_resume: !args.resume,
                allow_large: args.allow_large,
                override_guardrails: args.override_guardrails,
            },
        )
        .await?;
        crate::tradovate::write_replay_sweep_performance_report(
            &report,
            args.output.as_deref(),
            args.csv.as_deref(),
        )?;
        println!(
            "Replay sweep performance probe {}: {} completed, {} failed, {} skipped in {} ms.",
            report.sweep_id,
            report.observed.completed_count,
            report.observed.failed_count,
            report.observed.skipped_count,
            report.observed.wall_clock_ms
        );
        println!("Probe output directory: {}", report.output_dir.display());
        if let Some(output) = args.output {
            println!("Performance JSON: {}", output.display());
        }
        if let Some(csv) = args.csv {
            println!("Performance CSV: {}", csv.display());
        }
        for warning in &report.warnings {
            println!("Warning: {warning}");
        }
        Ok(())
    }
}
