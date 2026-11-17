use super::api::{ApiState, Job, now, under};
use super::persistence::persist_locked;
use serde_json::{Value, json};
use std::{
    path::{Path as FsPath, PathBuf},
    process::Stdio,
    sync::Arc,
    sync::atomic::{AtomicBool, Ordering},
};
use tokio::{fs, io::AsyncReadExt, process::Command, sync::Mutex};

const MAX_OUTPUT: usize = 96 * 1024;
static JOB_GATE: AtomicBool = AtomicBool::new(false);

pub(in crate::web) struct ActiveGate;
impl Drop for ActiveGate {
    fn drop(&mut self) {
        JOB_GATE.store(false, Ordering::SeqCst);
    }
}
pub(in crate::web) fn reserve_job_gate() -> Option<ActiveGate> {
    JOB_GATE
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .ok()
        .map(|_| ActiveGate)
}

pub(super) async fn run_job(state: ApiState, job: Arc<Mutex<Job>>, _gate: ActiveGate) {
    let (op, spec_path, output_dir) = {
        let mut j = job.lock().await;
        j.status = "running".into();
        j.updated_at = now();
        (
            j.operation.clone(),
            j.spec_path.clone(),
            j.output_dir.clone(),
        )
    };
    let _ = persist_locked(&state.jobs_root, &job).await;
    let mut output = String::new();
    let mut status = "complete";
    let mut result = Value::Null;
    let mut error = None;
    let operation = op.clone();
    let rank_args = if operation == "rank" {
        let j = job.lock().await;
        let summary = j.output_dir.join("sweep-summary.json");
        let canonical_root = fs::canonicalize(&state.jobs_root).await.ok();
        let canonical_output = fs::canonicalize(&j.output_dir).await.ok();
        let canonical = fs::canonicalize(&summary).await.ok();
        match (canonical_root, canonical_output, canonical) {
            (Some(root), Some(output), Some(path))
                if under(&root, &output) && under(&output, &path) =>
            {
                let ranking_path = output.join(&j.id).join("sweep-ranking.json");
                let mut args = vec![
                    "rank-replay-sweep".into(),
                    "--summary".into(),
                    path.display().to_string(),
                    "--metric".into(),
                    j.metric.clone().unwrap_or_default(),
                    "--limit".into(),
                    "100".into(),
                    "--output".into(),
                    ranking_path.display().to_string(),
                ];
                let plan = output.join("sweep-plan.json");
                if let Ok(canonical_plan) = fs::canonicalize(&plan).await {
                    if under(&output, &canonical_plan) {
                        args.extend(["--plan".into(), canonical_plan.display().to_string()]);
                    }
                }
                Some(args)
            }
            _ => None,
        }
    } else {
        None
    };
    if operation == "rank" {
        match rank_args {
            Some(args) => match run_cli(&state, &job, args, &mut output).await {
                Ok(0) => {
                    let j = job.lock().await;
                    let artifact = j.output_dir.join(&j.id).join("sweep-ranking.json");
                    let summary = j.output_dir.join("sweep-summary.json");
                    match fs::canonicalize(&artifact).await {
                        Ok(canonical)
                            if under(&j.output_dir, &canonical)
                                && fs::metadata(&canonical)
                                    .await
                                    .map(|m| m.is_file())
                                    .unwrap_or(false) =>
                        {
                            let plan = j.output_dir.join("sweep-plan.json");
                            let source_plan = if fs::canonicalize(&plan)
                                .await
                                .map(|p| under(&j.output_dir, &p))
                                .unwrap_or(false)
                            {
                                Some(plan)
                            } else {
                                None
                            };
                            result = json!({"ranked":true,"metric":j.metric,"output":output.trim(),"artifactPath":canonical,"sourceSummary":summary,"sourcePlan":source_plan,"sourceJobId":j.source_job_id});
                        }
                        _ => {
                            status = "failed";
                            error=Some("Native ranking exited successfully without a verified ranking artifact.".into());
                        }
                    }
                }
                Ok(code) => {
                    status = "failed";
                    error = Some(if output.is_empty() {
                        format!("Native ranking exited {code}.")
                    } else {
                        output.clone()
                    });
                }
                Err(e) => {
                    status = if e == "cancelled" {
                        "cancelled"
                    } else {
                        "failed"
                    };
                    error = Some(e);
                }
            },
            None => {
                status = "failed";
                error =
                    Some("Completed replay output has no verified sweep summary to rank.".into());
            }
        }
    } else {
        let validation = run_cli(
            &state,
            &job,
            vec![
                "validate-replay-sweep".into(),
                "--spec".into(),
                spec_path.display().to_string(),
            ],
            &mut output,
        )
        .await;
        match validation {
            Ok(0) if op == "validate" || op == "lua-validate" => {
                result = json!({"validated":true,"output":output.trim()})
            }
            Ok(0) if op == "run" || op == "lua-run" => {
                let replay = run_cli(
                    &state,
                    &job,
                    vec![
                        "run-replay-sweep".into(),
                        "--spec".into(),
                        spec_path.display().to_string(),
                    ],
                    &mut output,
                )
                .await;
                match replay {
                    Ok(0) if op == "lua-run" => match validate_lua_summary(&output_dir).await {
                        Ok(()) => result = json!({"completed":true,"output":output.trim()}),
                        Err(e) => {
                            status = "failed";
                            error = Some(e);
                        }
                    },
                    Ok(0) => result = json!({"completed":true,"output":output.trim()}),
                    Ok(code) => {
                        status = "failed";
                        error = Some(if output.is_empty() {
                            format!("Native replay exited {code}.")
                        } else {
                            output.clone()
                        });
                    }
                    Err(e) => {
                        status = if e == "cancelled" {
                            "cancelled"
                        } else {
                            "failed"
                        };
                        error = Some(e);
                    }
                }
            }
            Ok(code) => {
                status = "failed";
                error = Some(if output.is_empty() {
                    format!("Native validation exited {code}.")
                } else {
                    output.clone()
                });
            }
            Err(e) => {
                status = if e == "cancelled" {
                    "cancelled"
                } else {
                    "failed"
                };
                error = Some(e);
            }
        }
    }
    if let Ok(bytes) = fs::read(output_dir.join("sweep-status.json")).await {
        if let Ok(value) = serde_json::from_slice(&bytes) {
            let mut j = job.lock().await;
            j.progress = Some(value);
        }
    }
    {
        let mut j = job.lock().await;
        j.status = status.into();
        j.result = if status == "complete" {
            Some(result)
        } else {
            None
        };
        j.error = error.map(|e| e.chars().take(2000).collect());
        j.updated_at = now();
    }
    let _ = persist_locked(&state.jobs_root, &job).await;
}

async fn read_capped(reader: Option<tokio::process::ChildStdout>, limit: usize) -> Vec<u8> {
    let Some(mut reader) = reader else {
        return Vec::new();
    };
    let mut kept = Vec::with_capacity(limit);
    let mut buffer = [0u8; 8192];
    loop {
        match reader.read(&mut buffer).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let take = (limit - kept.len()).min(n);
                kept.extend_from_slice(&buffer[..take]);
            }
        }
    }
    kept
}
async fn read_capped_err(reader: Option<tokio::process::ChildStderr>, limit: usize) -> Vec<u8> {
    let Some(mut reader) = reader else {
        return Vec::new();
    };
    let mut kept = Vec::with_capacity(limit);
    let mut buffer = [0u8; 8192];
    loop {
        match reader.read(&mut buffer).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let take = (limit - kept.len()).min(n);
                kept.extend_from_slice(&buffer[..take]);
            }
        }
    }
    kept
}
pub(super) async fn validate_lua_summary(output_dir: &FsPath) -> Result<(), String> {
    let summary_path = output_dir.join("sweep-summary.json");
    let canonical = fs::canonicalize(&summary_path).await.map_err(|_| {
        "Lua replay exited successfully but did not produce a valid sweep summary.".to_string()
    })?;
    if !under(output_dir, &canonical) {
        return Err("Lua replay summary escaped the job output directory.".into());
    }
    if fs::metadata(&canonical)
        .await
        .map(|m| m.len() > 16 * 1024 * 1024)
        .unwrap_or(true)
    {
        return Err("Lua replay summary is too large or unavailable.".into());
    }
    let bytes = fs::read(&canonical)
        .await
        .map_err(|_| "Unable to read Lua replay summary.".to_string())?;
    let summary: Value = serde_json::from_slice(&bytes).map_err(|_| {
        "Lua replay exited successfully but did not produce a valid sweep summary.".to_string()
    })?;
    let runs = summary
        .get("runs")
        .and_then(Value::as_array)
        .ok_or("Lua replay exited successfully but did not produce a valid sweep summary.")?;
    if runs.len() != 1 {
        return Err(format!(
            "Lua prototype expected one replay run, but the summary contains {}.",
            runs.len()
        ));
    }
    let run = &runs[0];
    if run.get("status").and_then(Value::as_str) != Some("completed") {
        let id = run
            .get("run_id")
            .and_then(Value::as_str)
            .unwrap_or("(unknown)");
        let status = run
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        let detail = run
            .get("error")
            .and_then(Value::as_str)
            .filter(|e| !e.trim().is_empty())
            .map(|e| format!(": {}", e.trim()))
            .unwrap_or_default();
        return Err(
            format!("Lua replay run {id} finished with status {status}{detail}")
                .chars()
                .take(2000)
                .collect(),
        );
    }
    if summary.get("run_count").and_then(Value::as_u64) != Some(1)
        || summary.get("completed_count").and_then(Value::as_u64) != Some(1)
        || summary.get("failed_count").and_then(Value::as_u64) != Some(0)
        || summary.get("skipped_count").and_then(Value::as_u64) != Some(0)
    {
        return Err("Lua replay summary has inconsistent run counts; expected one completed, unfailed, unskipped run.".into());
    }
    let result = run
        .get("result_path")
        .and_then(Value::as_str)
        .filter(|v| !v.trim().is_empty())
        .ok_or("Lua replay completed without a result_path artifact.")?;
    let path = if PathBuf::from(result).is_absolute() {
        PathBuf::from(result)
    } else {
        output_dir.join(result)
    };
    let resolved = fs::canonicalize(path)
        .await
        .map_err(|_| "Lua replay result_path does not resolve to an output file.".to_string())?;
    if !under(output_dir, &resolved)
        || !fs::metadata(&resolved)
            .await
            .map(|m| m.is_file())
            .unwrap_or(false)
    {
        return Err("Lua replay result_path escaped the output directory.".into());
    }
    Ok(())
}

async fn run_cli(
    state: &ApiState,
    job: &Arc<Mutex<Job>>,
    args: Vec<String>,
    output: &mut String,
) -> Result<i32, String> {
    if job.lock().await.cancelled.load(Ordering::SeqCst) {
        return Err("cancelled".into());
    }
    let binary = std::env::var_os("MIDAS_TRADER_BIN")
        .map(|v| super::super::standalone::absolute(PathBuf::from(v)))
        .unwrap_or_else(|| {
            std::env::current_exe().unwrap_or_else(|_| state.trader_dir.join("target/debug/trader"))
        });
    let mut command = Command::new(binary);
    if let Some(config) = std::env::var_os("MIDAS_CONFIG")
        .or_else(|| std::env::var_os("TRADER_CONFIG"))
        .or_else(|| std::env::var_os("MIDAS_TUI_CONFIG"))
    {
        let config = PathBuf::from(config);
        let config = super::super::standalone::absolute(config);
        command.arg("--config").arg(config);
    }
    command
        .args(args)
        .current_dir(&state.trader_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.as_std_mut().process_group(0);
    }
    let mut child = command
        .spawn()
        .map_err(|e| format!("Unable to start native strategy command: {e}"))?;
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let stdout_task = tokio::spawn(async move { read_capped(stdout, MAX_OUTPUT / 2).await });
    let stderr_task = tokio::spawn(async move { read_capped_err(stderr, MAX_OUTPUT / 2).await });
    let cancel = job.lock().await.cancel_notify.clone();
    let notified = cancel.notified();
    tokio::pin!(notified);
    if job.lock().await.cancelled.load(Ordering::SeqCst) {
        let _ = child.kill().await;
        return Err("cancelled".into());
    }
    let code = tokio::select! { result=child.wait()=> result.map_err(|e|e.to_string())?.code().unwrap_or(1), _=notified=> {
        #[cfg(any(target_os="linux",target_os="macos"))] if let Some(pid)=child.id() { unsafe { libc::kill(-(pid as i32), libc::SIGTERM); } }
        let _=child.kill().await; let _=child.wait().await; return Err("cancelled".into());
    } };
    let mut bytes = stdout_task.await.unwrap_or_default();
    bytes.extend(stderr_task.await.unwrap_or_default());
    if bytes.len() > MAX_OUTPUT {
        bytes = bytes.split_off(bytes.len() - MAX_OUTPUT);
    }
    *output = String::from_utf8_lossy(&bytes).to_string();
    if job.lock().await.cancelled.load(Ordering::SeqCst) {
        return Err("cancelled".into());
    }
    Ok(code)
}
