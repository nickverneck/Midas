//! Local training API for the Rust-hosted research workspace.
//!
//! Training requests are validated against a small task-specific allowlist and
//! run through the repository's existing Cargo binaries. Dataset and artifact
//! paths are rooted in a short list of managed project directories.

use super::strategy::{ActiveGate, reserve_job_gate};
use arrow_array::{
    Array, Int64Array, LargeStringArray, StringArray, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray,
};
use arrow_schema::DataType;
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Path, Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use chrono::{DateTime, SecondsFormat, Utc};
use parquet::arrow::{ProjectionMask, arrow_reader::ParquetRecordBatchReaderBuilder};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Component, Path as FsPath, PathBuf},
    process::Stdio,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::{
    io::{AsyncRead, AsyncReadExt},
    process::Command,
    sync::{Mutex, Notify},
    task::JoinHandle,
    time::{Duration, timeout},
};

const JOB_LOG_LIMIT: usize = 48 * 1024;
const MAX_DATASETS: usize = 2_000;
const MAX_RUNS: usize = 500;
const MAX_ARTIFACT_BYTES: u64 = 32 * 1024 * 1024;
const MAX_TRAINING_TRACE_BYTES: u64 = 32 * 1024 * 1024;
const MAX_TOPOLOGY_POINTS: usize = 2_400;
const COMPLETION_SCHEMA: &str = "supervised-training-completion-v1";
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "kebab-case")]
enum Task {
    Ga,
    Rl,
    SupervisedPrepare,
    SupervisedTrain,
}

impl Task {
    fn as_str(self) -> &'static str {
        match self {
            Self::Ga => "ga",
            Self::Rl => "rl",
            Self::SupervisedPrepare => "supervised-prepare",
            Self::SupervisedTrain => "supervised-train",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct JobLogs {
    stdout: String,
    stderr: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TrainingJob {
    id: String,
    task: Task,
    status: String,
    created_at: String,
    updated_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    dataset_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    train_dataset_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    validation_dataset_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    test_dataset_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    run_dir: Option<String>,
    #[serde(default = "empty_object")]
    configuration: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    progress: Option<Value>,
    logs: JobLogs,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip)]
    cancelled: Arc<AtomicBool>,
    #[serde(skip)]
    cancel_notify: Arc<Notify>,
    #[serde(skip_serializing)]
    process_group_id: Option<u32>,
    #[serde(skip_serializing)]
    process_id: Option<u32>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct StoredJob {
    id: String,
    task: Task,
    status: String,
    created_at: String,
    updated_at: String,
    dataset_path: Option<String>,
    train_dataset_path: Option<String>,
    validation_dataset_path: Option<String>,
    test_dataset_path: Option<String>,
    run_dir: Option<String>,
    #[serde(default = "empty_object")]
    configuration: Value,
    progress: Option<Value>,
    logs: JobLogs,
    result: Option<Value>,
    error: Option<String>,
    #[serde(default)]
    process_group_id: Option<u32>,
    #[serde(default)]
    process_id: Option<u32>,
}

impl From<&TrainingJob> for StoredJob {
    fn from(job: &TrainingJob) -> Self {
        Self {
            id: job.id.clone(),
            task: job.task,
            status: job.status.clone(),
            created_at: job.created_at.clone(),
            updated_at: job.updated_at.clone(),
            dataset_path: job.dataset_path.clone(),
            train_dataset_path: job.train_dataset_path.clone(),
            validation_dataset_path: job.validation_dataset_path.clone(),
            test_dataset_path: job.test_dataset_path.clone(),
            run_dir: job.run_dir.clone(),
            configuration: job.configuration.clone(),
            progress: job.progress.clone(),
            logs: job.logs.clone(),
            result: job.result.clone(),
            error: job.error.clone(),
            process_group_id: job.process_group_id,
            process_id: job.process_id,
        }
    }
}

impl From<StoredJob> for TrainingJob {
    fn from(job: StoredJob) -> Self {
        Self {
            id: job.id,
            task: job.task,
            status: job.status,
            created_at: job.created_at,
            updated_at: job.updated_at,
            dataset_path: job.dataset_path,
            train_dataset_path: job.train_dataset_path,
            validation_dataset_path: job.validation_dataset_path,
            test_dataset_path: job.test_dataset_path,
            run_dir: job.run_dir,
            configuration: job.configuration,
            progress: job.progress,
            logs: job.logs,
            result: job.result,
            error: job.error,
            cancelled: Arc::new(AtomicBool::new(false)),
            cancel_notify: Arc::new(Notify::new()),
            process_group_id: job.process_group_id,
            process_id: job.process_id,
        }
    }
}

#[derive(Clone)]
struct TrainingState {
    root: PathBuf,
    jobs_root: PathBuf,
    jobs: Arc<Mutex<HashMap<String, Arc<Mutex<TrainingJob>>>>>,
    initialized: Arc<Mutex<bool>>,
    workers: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

static TRAINING_STATE: OnceLock<TrainingState> = OnceLock::new();

#[derive(Debug)]
struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.0,
            [(axum::http::header::CACHE_CONTROL, "no-store")],
            Json(json!({"error": self.1})),
        )
            .into_response()
    }
}

type ApiResult<T> = Result<T, ApiError>;

fn bad(message: impl Into<String>) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, message.into())
}
fn missing() -> ApiError {
    ApiError(StatusCode::NOT_FOUND, "Training job not found.".into())
}
fn conflict(message: impl Into<String>) -> ApiError {
    ApiError(StatusCode::CONFLICT, message.into())
}
fn internal() -> ApiError {
    ApiError(
        StatusCode::INTERNAL_SERVER_ERROR,
        "Unexpected local training API error.".into(),
    )
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SubmitBody {
    task: Task,
    #[serde(default)]
    dataset_path: Option<String>,
    #[serde(default)]
    train_dataset_path: Option<String>,
    #[serde(default)]
    validation_dataset_path: Option<String>,
    #[serde(default)]
    test_dataset_path: Option<String>,
    #[serde(default = "empty_object")]
    params: Value,
}

fn empty_object() -> Value {
    json!({})
}

pub(super) fn router() -> Router {
    let state = TRAINING_STATE.get_or_init(TrainingState::new).clone();
    Router::new()
        .route("/api/training", get(catalog))
        .route("/api/training/dataset-preview", get(dataset_preview))
        .route("/api/training/results", get(training_results))
        .route("/api/training/jobs", post(submit))
        .route(
            "/api/training/jobs/{id}",
            get(job_status).delete(cancel_job),
        )
        .layer(DefaultBodyLimit::max(64 * 1024))
        .with_state(state)
}

pub(super) async fn initialize() -> Result<(), String> {
    let state = TRAINING_STATE.get_or_init(TrainingState::new).clone();
    ensure_initialized(&state).await.map_err(|error| error.1)
}

impl TrainingState {
    fn new() -> Self {
        let root = project_root();
        let jobs_root = root.join(".run/training-webui/jobs");
        Self {
            root,
            jobs_root,
            jobs: Arc::new(Mutex::new(HashMap::new())),
            initialized: Arc::new(Mutex::new(false)),
            workers: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

pub(super) async fn shutdown_all() {
    let Some(state) = TRAINING_STATE.get() else {
        return;
    };
    let jobs = state
        .jobs
        .lock()
        .await
        .values()
        .cloned()
        .collect::<Vec<_>>();
    for job in jobs {
        let guard = job.lock().await;
        if guard.status == "queued" || guard.status == "running" {
            guard.cancelled.store(true, Ordering::SeqCst);
            guard.cancel_notify.notify_one();
        }
    }
    let workers = std::mem::take(&mut *state.workers.lock().await);
    for worker in workers {
        let _ = worker.await;
    }
}

fn project_root() -> PathBuf {
    let mut candidates = Vec::new();
    if let Some(path) = std::env::var_os("MIDAS_TRAINING_ROOT") {
        candidates.push(PathBuf::from(path));
    }
    if let Some(path) = std::env::var_os("MIDAS_PROJECT_ROOT") {
        candidates.push(PathBuf::from(path));
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    candidates.push(cwd.clone());
    if let Some(parent) = cwd.parent() {
        candidates.push(parent.to_path_buf());
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut current = exe.parent();
        for _ in 0..6 {
            let Some(path) = current else { break };
            candidates.push(path.to_path_buf());
            current = path.parent();
        }
    }
    for candidate in candidates {
        let candidate = if candidate.is_absolute() {
            candidate
        } else {
            cwd.join(candidate)
        };
        if candidate.join("Cargo.toml").is_file()
            && candidate.join("src/bin/train_ga/main.rs").is_file()
            && candidate.join("src/bin/train_rl.rs").is_file()
            && candidate.join("src/bin/supervised.rs").is_file()
        {
            return fs::canonicalize(&candidate).unwrap_or(candidate);
        }
    }
    fs::canonicalize(&cwd).unwrap_or(cwd)
}

/// Opt-in policy for symlinked managed paths.
///
/// Disabled by default. When enabled with `MIDAS_ALLOW_SYMLINKED_RUN_DIR=1`,
/// managed path checks still require every symlink target to resolve inside the
/// project root or one of the explicitly trusted roots listed in
/// `MIDAS_TRUSTED_DATA_ROOTS` (colon-separated absolute paths). This keeps the
/// path-escape protection while allowing a deliberate relocation of `.run`.
struct SymlinkPolicy {
    allow: bool,
    trusted_roots: Vec<PathBuf>,
}

impl SymlinkPolicy {
    fn from_env() -> Self {
        let allow = std::env::var_os("MIDAS_ALLOW_SYMLINKED_RUN_DIR")
            .map(|value| {
                matches!(
                    value.to_string_lossy().trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
            .unwrap_or(false);
        let trusted_roots = std::env::var_os("MIDAS_TRUSTED_DATA_ROOTS")
            .map(|value| {
                value
                    .to_string_lossy()
                    .split(':')
                    .filter(|item| !item.trim().is_empty())
                    .map(|item| {
                        let path = PathBuf::from(item.trim());
                        fs::canonicalize(&path).unwrap_or(path)
                    })
                    .collect()
            })
            .unwrap_or_default();
        Self {
            allow,
            trusted_roots,
        }
    }

    fn is_trusted(&self, root: &FsPath, path: &FsPath) -> bool {
        path.starts_with(root)
            || (self.allow
                && self
                    .trusted_roots
                    .iter()
                    .any(|trusted| path.starts_with(trusted)))
    }
}

fn symlink_policy() -> &'static SymlinkPolicy {
    static POLICY: OnceLock<SymlinkPolicy> = OnceLock::new();
    POLICY.get_or_init(|| {
        let policy = SymlinkPolicy::from_env();
        if policy.allow {
            eprintln!(
                "warning: MIDAS_ALLOW_SYMLINKED_RUN_DIR is enabled; managed symlinks are allowed only into {:?}",
                policy.trusted_roots
            );
        }
        policy
    })
}

async fn ensure_initialized(state: &TrainingState) -> ApiResult<()> {
    let mut initialized = state.initialized.lock().await;
    if *initialized {
        return Ok(());
    }
    ensure_managed_dir(&state.root, ".run/training-webui/jobs", true).map_err(|error| {
        ApiError(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Unable to prepare private training recovery storage: {error}"),
        )
    })?;
    ensure_managed_dir(&state.root, ".run/training-webui/runs", true).map_err(|error| {
        ApiError(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Unable to prepare private training run storage: {error}"),
        )
    })?;
    let mut loaded = HashMap::new();
    let entries = fs::read_dir(&state.jobs_root).map_err(|error| {
        ApiError(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Unable to read saved training jobs for recovery: {error}"),
        )
    })?;
    let mut recovery_errors = Vec::new();
    for entry in entries.flatten() {
        if !entry.file_type().map(|kind| kind.is_dir()).unwrap_or(false) {
            continue;
        }
        let id = entry.file_name().to_string_lossy().to_string();
        if !valid_id(&id) {
            continue;
        }
        let snapshot = entry.path().join("job.json");
        let Ok(bytes) = fs::read(&snapshot) else {
            continue;
        };
        let Ok(record) = serde_json::from_slice::<StoredJob>(&bytes) else {
            continue;
        };
        if record.id != id {
            continue;
        }
        let mut job = TrainingJob::from(record);
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        let had_persisted_process_group = job.process_group_id.is_some();
        let mut recovery_changed = false;
        if let Some(process_group_id) = job.process_group_id {
            if terminate_persisted_group(process_group_id, &job.id).await {
                job.process_group_id = None;
                job.process_id = None;
                recovery_changed = true;
            } else {
                job.error = Some(
                    "The prior training process group could not be safely confirmed as stopped; recovery will retry on the next server start.".into(),
                );
                recovery_changed = true;
                #[cfg(any(target_os = "linux", target_os = "macos"))]
                recovery_errors.push(format!(
                    "job {} process group {} could not be safely stopped",
                    job.id, process_group_id
                ));
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let unsupported_process_recovery = job.process_id.is_some();
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        let unsupported_process_recovery = false;
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if job.status == "running" && !had_persisted_process_group {
            job.error = Some(
                "The interrupted job has no persisted process group, so startup cannot verify that its process tree stopped safely.".into(),
            );
            recovery_errors.push(format!(
                "job {} has no persisted process group for safe recovery",
                job.id
            ));
            recovery_changed = true;
        }
        if unsupported_process_recovery {
            recovery_changed = true;
            job.error = Some(
                "Restart process-tree recovery is unsupported on this platform. The recorded process ID was not signaled because its ownership could not be verified safely; it may still be running.".into(),
            );
            job.progress = Some(json!({
                "message": "Restart recovery is unsupported; no process ID was signaled.",
                "recovery": "unsupported"
            }));
        }
        let interrupted_or_unresolved = job.status == "running"
            || job.status == "queued"
            || unsupported_process_recovery
            || job.process_group_id.is_some();
        if interrupted_or_unresolved {
            job.status = "failed".into();
            recovery_changed = true;
            if job.error.is_none() {
                job.error =
                    Some("The web server restarted before this training job completed.".into());
            }
        }
        if recovery_changed {
            job.updated_at = now();
            if let Err(error) = persist_job(&state.jobs_root, &job) {
                recovery_errors.push(format!(
                    "job {} recovery state could not be saved: {error}",
                    job.id
                ));
            }
        }
        loaded.insert(id, Arc::new(Mutex::new(job)));
    }
    if !recovery_errors.is_empty() {
        return Err(ApiError(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!(
                "Training recovery could not safely complete: {}.",
                recovery_errors.join("; ")
            ),
        ));
    }
    *state.jobs.lock().await = loaded;
    *initialized = true;
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn open_regular_file(path: &FsPath) -> std::io::Result<File> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

    let before = fs::symlink_metadata(path)?;
    if before.file_type().is_symlink() || !before.is_file() {
        return Err(std::io::Error::other("artifact is not a safe regular file"));
    }
    let mut options = OpenOptions::new();
    options.read(true).custom_flags(libc::O_NOFOLLOW);
    let file = options.open(path)?;
    let opened = file.metadata()?;
    if !opened.is_file() || before.dev() != opened.dev() || before.ino() != opened.ino() {
        return Err(std::io::Error::other("artifact changed while being opened"));
    }
    Ok(file)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn open_regular_file(path: &FsPath) -> std::io::Result<File> {
    let before = fs::symlink_metadata(path)?;
    if before.file_type().is_symlink() || !before.is_file() {
        return Err(std::io::Error::other("artifact is not a safe regular file"));
    }
    let file = OpenOptions::new().read(true).open(path)?;
    if !file.metadata()?.is_file() {
        return Err(std::io::Error::other("artifact is not a safe regular file"));
    }
    Ok(file)
}

fn read_regular_file(path: &FsPath, max_bytes: u64) -> std::io::Result<Vec<u8>> {
    let file = open_regular_file(path)?;
    if file.metadata()?.len() > max_bytes {
        return Err(std::io::Error::other("artifact exceeds size limit"));
    }
    let mut bytes = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max_bytes {
        return Err(std::io::Error::other("artifact exceeds size limit"));
    }
    Ok(bytes)
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
async fn terminate_persisted_group(process_group_id: u32, job_id: &str) -> bool {
    if !process_group_exists(process_group_id) {
        return true;
    }
    if !training_group_has_marker(process_group_id, job_id) {
        return false;
    }
    unsafe {
        libc::kill(-(process_group_id as i32), libc::SIGTERM);
    }
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    while tokio::time::Instant::now() < deadline {
        if !process_group_exists(process_group_id) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    if training_group_has_marker(process_group_id, job_id) {
        unsafe {
            libc::kill(-(process_group_id as i32), libc::SIGKILL);
        }
    }
    let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
    while tokio::time::Instant::now() < deadline {
        if !process_group_exists(process_group_id) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    !process_group_exists(process_group_id)
}

#[cfg(target_os = "linux")]
fn training_group_has_marker(process_group_id: u32, job_id: &str) -> bool {
    let Ok(entries) = fs::read_dir("/proc") else {
        return false;
    };
    let marker = format!("MIDAS_TRAINING_JOB_ID={job_id}");
    entries.flatten().any(|entry| {
        let Some(_pid) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse::<u32>().ok())
        else {
            return false;
        };
        let stat = fs::read_to_string(entry.path().join("stat")).unwrap_or_default();
        let Some(close) = stat.rfind(')') else {
            return false;
        };
        let fields = stat[close + 1..].split_whitespace().collect::<Vec<_>>();
        if fields.get(2).and_then(|field| field.parse::<u32>().ok()) != Some(process_group_id) {
            return false;
        }
        let Ok(environ) = fs::read(entry.path().join("environ")) else {
            return false;
        };
        environ
            .split(|byte| *byte == 0)
            .any(|variable| variable == marker.as_bytes())
    })
}

#[cfg(target_os = "macos")]
fn training_group_has_marker(process_group_id: u32, job_id: &str) -> bool {
    let Ok(output) = std::process::Command::new("ps")
        .args(["-eww", "-axo", "pid=,pgid=,command="])
        .output()
    else {
        return false;
    };
    let marker = format!("MIDAS_TRAINING_JOB_ID={job_id}");
    String::from_utf8_lossy(&output.stdout).lines().any(|line| {
        let mut fields = line
            .trim()
            .splitn(3, char::is_whitespace)
            .filter(|field| !field.is_empty());
        let _pid = fields.next();
        let group = fields.next().and_then(|field| field.parse::<u32>().ok());
        let command = fields.next().unwrap_or_default();
        // `ps eww` includes the full environment on macOS. If it does not
        // expose the marker, cleanup is conservative and leaves the PGID for
        // a later recovery attempt rather than signaling an unverified group.
        group == Some(process_group_id) && command.contains(&marker)
    })
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn process_group_exists(process_group_id: u32) -> bool {
    unsafe { libc::kill(-(process_group_id as i32), 0) == 0 }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
async fn terminate_persisted_group(_process_group_id: u32, _job_id: &str) -> bool {
    false
}

fn valid_id(id: &str) -> bool {
    id.len() == 36
        && id.bytes().enumerate().all(|(index, byte)| match index {
            8 | 13 | 18 | 23 => byte == b'-',
            _ => byte.is_ascii_hexdigit(),
        })
}

fn new_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let counter = NEXT_ID.fetch_add(1, Ordering::Relaxed) as u128;
    let value = (nanos ^ ((std::process::id() as u128) << 48) ^ counter).to_be_bytes();
    let hex = value
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

fn now() -> String {
    chrono::Utc::now().to_rfc3339()
}

fn ensure_managed_dir(root: &FsPath, relative: &str, private: bool) -> std::io::Result<PathBuf> {
    ensure_managed_dir_with(root, relative, private, symlink_policy())
}

fn ensure_managed_dir_with(
    root: &FsPath,
    relative: &str,
    private: bool,
    policy: &SymlinkPolicy,
) -> std::io::Result<PathBuf> {
    let relative = FsPath::new(relative);
    if relative.is_absolute()
        || relative
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err(std::io::Error::other(
            "managed directory path is not relative",
        ));
    }
    let root = fs::canonicalize(root)?;
    let mut current = root.clone();
    for component in relative.components() {
        let Component::Normal(name) = component else {
            continue;
        };
        current.push(name);
        match fs::symlink_metadata(&current) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    if !policy.allow {
                        return Err(std::io::Error::other(
                            "managed path contains a non-directory component",
                        ));
                    }
                    let target = fs::canonicalize(&current)?;
                    if !policy.is_trusted(&root, &target) {
                        return Err(std::io::Error::other(
                            "managed symlink escapes the project root and trusted data roots",
                        ));
                    }
                    current = target;
                } else if !metadata.is_dir() {
                    return Err(std::io::Error::other(
                        "managed path contains a non-directory component",
                    ));
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir(&current)?;
                #[cfg(unix)]
                if private {
                    use std::os::unix::fs::PermissionsExt;
                    fs::set_permissions(&current, fs::Permissions::from_mode(0o700))?;
                }
            }
            Err(error) => return Err(error),
        }
    }
    let canonical = fs::canonicalize(&current)?;
    if !policy.is_trusted(&root, &canonical) {
        return Err(std::io::Error::other(
            "managed directory escaped project root",
        ));
    }
    if policy.allow {
        // Keep callers on project-relative `.run/...` paths; the OS follows the
        // symlink on access while the canonical target was validated above.
        Ok(root.join(relative))
    } else {
        Ok(canonical)
    }
}

fn write_private_file(path: &FsPath, bytes: &[u8]) -> std::io::Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| std::io::Error::other("snapshot has no parent directory"))?;
    let temp = parent.join(format!(
        ".training-{}-{}.tmp",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    ));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temp)?;
    if let Err(error) = file.write_all(bytes).and_then(|_| file.sync_all()) {
        let _ = fs::remove_file(&temp);
        return Err(error);
    }
    drop(file);
    if let Err(error) = fs::rename(&temp, path) {
        let _ = fs::remove_file(&temp);
        return Err(error);
    }
    Ok(())
}

fn persist_job(root: &FsPath, job: &TrainingJob) -> std::io::Result<()> {
    let directory = root.join(&job.id);
    let stored = StoredJob::from(job);
    let bytes = serde_json::to_vec(&stored).map_err(std::io::Error::other)?;
    write_private_file(&directory.join("job.json"), &bytes)
}

fn append_bounded(target: &mut String, bytes: &[u8]) {
    target.push_str(&String::from_utf8_lossy(bytes));
    if target.len() > JOB_LOG_LIMIT {
        let mut drop_bytes = target.len() - JOB_LOG_LIMIT;
        while !target.is_char_boundary(drop_bytes) {
            drop_bytes += 1;
        }
        target.drain(..drop_bytes);
    }
}

fn root_relative(root: &FsPath, path: &FsPath) -> Option<String> {
    path.strip_prefix(root)
        .ok()
        .map(|relative| relative.to_string_lossy().replace('\\', "/"))
}

fn no_symlink_components(root: &FsPath, candidate: &FsPath) -> std::io::Result<PathBuf> {
    no_symlink_components_with(root, candidate, symlink_policy())
}

fn no_symlink_components_with(
    root: &FsPath,
    candidate: &FsPath,
    policy: &SymlinkPolicy,
) -> std::io::Result<PathBuf> {
    let root = fs::canonicalize(root)?;
    let candidate = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        root.join(candidate)
    };
    let relative = candidate
        .strip_prefix(&root)
        .map_err(|_| std::io::Error::other("path is outside the project root"))?;
    if relative
        .components()
        .any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err(std::io::Error::other(
            "path contains an unsupported component",
        ));
    }
    let mut current = root.clone();
    for component in relative.components() {
        let Component::Normal(name) = component else {
            continue;
        };
        current.push(name);
        let metadata = fs::symlink_metadata(&current)?;
        if metadata.file_type().is_symlink() {
            if !policy.allow {
                return Err(std::io::Error::other("symlink paths are not allowed"));
            }
            let target = fs::canonicalize(&current)?;
            if !policy.is_trusted(&root, &target) {
                return Err(std::io::Error::other(
                    "symlink target is outside the project root and trusted data roots",
                ));
            }
            current = target;
        }
    }
    let canonical = fs::canonicalize(&current)?;
    if !policy.is_trusted(&root, &canonical) {
        return Err(std::io::Error::other(
            "path resolves outside the project root",
        ));
    }
    if policy.allow {
        Ok(candidate)
    } else {
        Ok(canonical)
    }
}

fn safe_catalog_directory(root: &FsPath, relative: &str) -> Option<PathBuf> {
    let path = no_symlink_components(root, &root.join(relative)).ok()?;
    fs::metadata(&path).ok()?.is_dir().then_some(path)
}

fn validated_relative_input(
    root: &FsPath,
    value: Option<&str>,
    allowed_roots: &[&str],
    extensions: &[&str],
    allow_known_data_directory: bool,
) -> ApiResult<(PathBuf, String)> {
    let value = value
        .ok_or_else(|| bad("A dataset path is required."))?
        .trim();
    if value.is_empty() || value.len() > 2_048 || value.contains('\0') || value.contains('\\') {
        return Err(bad("Dataset path is invalid."));
    }
    let relative = FsPath::new(value);
    if relative.is_absolute()
        || relative
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err(bad(
            "Dataset path must be a project-relative path from the catalog.",
        ));
    }
    let allowed = allowed_roots
        .iter()
        .map(|item| FsPath::new(item))
        .any(|base| relative.starts_with(base));
    if !allowed {
        return Err(bad(
            "Dataset path is outside the available training directories.",
        ));
    }
    let full_path = no_symlink_components(root, relative)
        .map_err(|_| bad("Dataset is missing or contains an unsafe path component."))?;
    let metadata = fs::metadata(&full_path).map_err(|_| bad("Dataset is missing."))?;
    if metadata.is_dir() {
        if !allow_known_data_directory || !["data/train", "data/val", "data/test"].contains(&value)
        {
            return Err(bad("A dataset file must be selected."));
        }
        let has_parquet = fs::read_dir(&full_path)
            .map_err(|_| bad("Dataset directory cannot be read."))?
            .flatten()
            .any(|entry| {
                entry
                    .file_type()
                    .map(|kind| kind.is_file())
                    .unwrap_or(false)
                    && entry
                        .path()
                        .extension()
                        .and_then(|extension| extension.to_str())
                        .is_some_and(|extension| extension.eq_ignore_ascii_case("parquet"))
            });
        if !has_parquet {
            return Err(bad("Dataset directory contains no Parquet files."));
        }
    } else {
        if !metadata.is_file() {
            return Err(bad("Dataset must be a regular file."));
        }
        let extension = full_path
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or_default();
        if !extensions
            .iter()
            .any(|allowed| extension.eq_ignore_ascii_case(allowed))
        {
            return Err(bad("Dataset file type is not supported for this task."));
        }
    }
    let normalized = root_relative(root, &full_path).ok_or_else(internal)?;
    Ok((full_path, normalized))
}

#[derive(Deserialize)]
struct CompletionManifest {
    schema_version: String,
    status: String,
    policy_file: String,
    metrics_file: String,
    policy_sha256: String,
    metrics_sha256: String,
    dataset_fingerprint_sha256: String,
    total_epochs: u64,
}

struct VerifiedSupervisedRun {
    policy: PathBuf,
    metrics: PathBuf,
    manifest: PathBuf,
    metrics_json: Value,
}

fn verify_supervised_run(run_dir: &FsPath) -> Result<VerifiedSupervisedRun, String> {
    let dir_meta = fs::symlink_metadata(run_dir)
        .map_err(|_| "Supervised run directory is missing.".to_string())?;
    if dir_meta.file_type().is_symlink() || !dir_meta.is_dir() {
        return Err("Supervised run directory is not a safe directory.".into());
    }
    let manifest_path = run_dir.join("run.complete.json");
    let manifest_bytes = read_regular_file(&manifest_path, 64 * 1024)
        .map_err(|_| "Supervised run completion manifest is missing or unsafe.".to_string())?;
    let manifest: CompletionManifest = serde_json::from_slice(&manifest_bytes)
        .map_err(|_| "Supervised run completion manifest is invalid.".to_string())?;
    if manifest.schema_version != COMPLETION_SCHEMA
        || manifest.status != "complete"
        || manifest.policy_file != "policy.json"
        || manifest.metrics_file != "metrics.json"
        || manifest.total_epochs == 0
        || !valid_hash(&manifest.policy_sha256)
        || !valid_hash(&manifest.metrics_sha256)
        || !valid_hash(&manifest.dataset_fingerprint_sha256)
    {
        return Err(
            "Supervised run completion manifest has unsupported or incomplete metadata.".into(),
        );
    }
    let policy = run_dir.join("policy.json");
    let metrics = run_dir.join("metrics.json");
    let policy_bytes = read_regular_file(&policy, MAX_ARTIFACT_BYTES)
        .map_err(|_| "Supervised policy artifact is missing or unsafe.".to_string())?;
    if sha256_hex(&policy_bytes) != manifest.policy_sha256 {
        return Err("Supervised policy artifact does not match its completion manifest.".into());
    }
    let metrics_bytes = read_regular_file(&metrics, MAX_ARTIFACT_BYTES)
        .map_err(|_| "Supervised metrics artifact is missing or unsafe.".to_string())?;
    if sha256_hex(&metrics_bytes) != manifest.metrics_sha256 {
        return Err("Supervised metrics artifact does not match its completion manifest.".into());
    }
    let metrics_json = serde_json::from_slice(&metrics_bytes)
        .map_err(|_| "Supervised metrics artifact is invalid JSON.".to_string())?;
    Ok(VerifiedSupervisedRun {
        policy,
        metrics,
        manifest: manifest_path,
        metrics_json,
    })
}

fn valid_hash(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DatasetChoice {
    id: String,
    path: String,
    name: String,
    kind: String,
    size_bytes: u64,
    available_for: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    roles: Vec<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ExistingRun {
    id: String,
    task: String,
    status: String,
    path: String,
    updated_at: String,
    artifacts: Vec<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TrainingResultsQuery {
    task: String,
    path: String,
}

async fn catalog(State(state): State<TrainingState>) -> ApiResult<Json<Value>> {
    ensure_initialized(&state).await?;
    let capabilities = training_capabilities(&state.root).await;
    let datasets = dataset_catalog(&state.root);
    let runs = existing_runs(&state.root);
    let shared_jobs = state
        .jobs
        .lock()
        .await
        .values()
        .cloned()
        .collect::<Vec<_>>();
    let mut jobs = Vec::with_capacity(shared_jobs.len());
    for job in shared_jobs {
        let mut guard = job.lock().await;
        refresh_progress(&mut guard);
        jobs.push((
            guard.created_at.clone(),
            serde_json::to_value(&*guard).unwrap_or(Value::Null),
        ));
    }
    jobs.sort_by(|left, right| right.0.cmp(&left.0));
    let jobs = jobs.into_iter().map(|(_, job)| job).collect::<Vec<_>>();
    Ok(Json(json!({
        "capabilities": capabilities,
        "datasets": datasets,
        "runs": runs,
        "jobs": jobs,
    })))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DatasetPreviewQuery {
    path: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DatasetPreview {
    path: String,
    row_count: u64,
    first_timestamp: Option<String>,
    last_timestamp: Option<String>,
    first_timestamp_ns: Option<String>,
    last_timestamp_ns: Option<String>,
    timestamps_ordered: Option<bool>,
    timestamp_column: Option<String>,
    gaps_over_five_minutes: Option<u64>,
    largest_gap_seconds: Option<u64>,
    missing_timestamp_count: Option<u64>,
}

async fn dataset_preview(
    State(state): State<TrainingState>,
    Query(query): Query<DatasetPreviewQuery>,
) -> ApiResult<Json<DatasetPreview>> {
    let (file, relative) = validated_relative_input(
        &state.root,
        Some(&query.path),
        &[
            ".run/training",
            "trader/.run/training",
            "data/train",
            "data/val",
            "data/test",
        ],
        &["parquet"],
        false,
    )?;
    if file.is_dir() {
        return Err(bad("Choose one Parquet file to preview its row range."));
    }
    let preview = tokio::task::spawn_blocking(move || preview_parquet_dataset(&file))
        .await
        .map_err(|_| internal())?
        .map_err(|error| bad(format!("Unable to preview this Parquet file: {error}")))?;
    Ok(Json(DatasetPreview {
        path: relative,
        row_count: preview.row_count,
        first_timestamp: preview.first_timestamp,
        last_timestamp: preview.last_timestamp,
        first_timestamp_ns: preview.first_timestamp_ns,
        last_timestamp_ns: preview.last_timestamp_ns,
        timestamps_ordered: preview.timestamps_ordered,
        timestamp_column: preview.timestamp_column,
        gaps_over_five_minutes: preview.gaps_over_five_minutes,
        largest_gap_seconds: preview.largest_gap_seconds,
        missing_timestamp_count: preview.missing_timestamp_count,
    }))
}

fn preview_parquet_dataset(path: &FsPath) -> anyhow::Result<DatasetPreview> {
    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let row_count = builder.metadata().file_metadata().num_rows().max(0) as u64;
    let schema = builder.schema();
    let timestamp_index = ["ts_ns", "timestamp_ns", "timestamp"]
        .iter()
        .find_map(|name| {
            schema
                .fields()
                .iter()
                .position(|field| field.name().eq_ignore_ascii_case(name))
        });
    let Some(timestamp_index) = timestamp_index else {
        return Ok(DatasetPreview {
            path: String::new(),
            row_count,
            first_timestamp: None,
            last_timestamp: None,
            first_timestamp_ns: None,
            last_timestamp_ns: None,
            timestamps_ordered: None,
            timestamp_column: None,
            gaps_over_five_minutes: None,
            largest_gap_seconds: None,
            missing_timestamp_count: None,
        });
    };
    let timestamp_column = schema.field(timestamp_index).name().to_string();
    if matches!(schema.field(timestamp_index).data_type(), DataType::Int64)
        && !["ts_ns", "timestamp_ns"]
            .iter()
            .any(|known_ns_name| timestamp_column.eq_ignore_ascii_case(known_ns_name))
    {
        return Ok(DatasetPreview {
            path: String::new(),
            row_count,
            first_timestamp: None,
            last_timestamp: None,
            first_timestamp_ns: None,
            last_timestamp_ns: None,
            timestamps_ordered: None,
            timestamp_column: Some(timestamp_column),
            gaps_over_five_minutes: None,
            largest_gap_seconds: None,
            missing_timestamp_count: None,
        });
    }
    let projection = ProjectionMask::roots(builder.parquet_schema(), [timestamp_index]);
    let reader = builder
        .with_projection(projection)
        .with_batch_size(16_384)
        .build()?;

    let mut first_ns = None;
    let mut last_ns = None;
    let mut previous_ns = None;
    let mut ordered = true;
    let mut gaps_over_five_minutes = 0u64;
    let mut largest_gap_ns = 0i128;
    let mut missing_timestamp_count = 0u64;
    for batch in reader {
        let batch = batch?;
        let column = batch.column(0);
        for row in 0..batch.num_rows() {
            let timestamp_ns = timestamp_ns(column.as_ref(), row, &timestamp_column)?;
            let Some(timestamp_ns) = timestamp_ns else {
                missing_timestamp_count = missing_timestamp_count.saturating_add(1);
                continue;
            };
            first_ns.get_or_insert(timestamp_ns);
            if previous_ns.is_some_and(|previous| timestamp_ns <= previous) {
                ordered = false;
            }
            if let Some(previous) = previous_ns {
                let gap_ns = i128::from(timestamp_ns) - i128::from(previous);
                if gap_ns > 0 {
                    largest_gap_ns = largest_gap_ns.max(gap_ns);
                }
                if gap_ns > 300_000_000_000 {
                    gaps_over_five_minutes = gaps_over_five_minutes.saturating_add(1);
                }
            }
            previous_ns = Some(timestamp_ns);
            last_ns = Some(timestamp_ns);
        }
    }

    Ok(DatasetPreview {
        path: String::new(),
        row_count,
        first_timestamp: first_ns.map(format_timestamp_ns),
        last_timestamp: last_ns.map(format_timestamp_ns),
        first_timestamp_ns: first_ns.map(|timestamp| timestamp.to_string()),
        last_timestamp_ns: last_ns.map(|timestamp| timestamp.to_string()),
        timestamps_ordered: first_ns.map(|_| ordered),
        timestamp_column: Some(timestamp_column),
        gaps_over_five_minutes: first_ns.map(|_| gaps_over_five_minutes),
        largest_gap_seconds: first_ns
            .map(|_| (largest_gap_ns / 1_000_000_000).min(i128::from(u64::MAX)) as u64),
        missing_timestamp_count: Some(missing_timestamp_count),
    })
}

fn timestamp_ns(array: &dyn Array, row: usize, column: &str) -> anyhow::Result<Option<i64>> {
    if array.is_null(row) {
        return Ok(None);
    }
    let value =
        match array.data_type() {
            DataType::Int64
                if ["ts_ns", "timestamp_ns"]
                    .iter()
                    .any(|name| column.eq_ignore_ascii_case(name)) =>
            {
                array
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .map(|values| values.value(row))
            }
            DataType::Timestamp(arrow_schema::TimeUnit::Nanosecond, _) => array
                .as_any()
                .downcast_ref::<TimestampNanosecondArray>()
                .map(|values| values.value(row)),
            DataType::Timestamp(arrow_schema::TimeUnit::Microsecond, _) => array
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .and_then(|values| values.value(row).checked_mul(1_000)),
            DataType::Timestamp(arrow_schema::TimeUnit::Millisecond, _) => array
                .as_any()
                .downcast_ref::<TimestampMillisecondArray>()
                .and_then(|values| values.value(row).checked_mul(1_000_000)),
            DataType::Timestamp(arrow_schema::TimeUnit::Second, _) => array
                .as_any()
                .downcast_ref::<TimestampSecondArray>()
                .and_then(|values| values.value(row).checked_mul(1_000_000_000)),
            DataType::Utf8 => {
                let text = array
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .map(|values| values.value(row));
                return text.map(parse_timestamp_ns).transpose().map_err(|error| {
                    anyhow::anyhow!("invalid {column} value at row {row}: {error}")
                });
            }
            DataType::LargeUtf8 => {
                let text = array
                    .as_any()
                    .downcast_ref::<LargeStringArray>()
                    .map(|values| values.value(row));
                return text.map(parse_timestamp_ns).transpose().map_err(|error| {
                    anyhow::anyhow!("invalid {column} value at row {row}: {error}")
                });
            }
            _ => None,
        }
        .ok_or_else(|| anyhow::anyhow!("unsupported timestamp type in column {column}"))?;
    Ok(Some(value))
}

fn parse_timestamp_ns(value: &str) -> anyhow::Result<i64> {
    let parsed = DateTime::parse_from_rfc3339(value)?;
    parsed
        .timestamp_nanos_opt()
        .ok_or_else(|| anyhow::anyhow!("timestamp is outside the nanosecond range"))
}

fn format_timestamp_ns(value: i64) -> String {
    DateTime::<Utc>::from_timestamp_nanos(value).to_rfc3339_opts(SecondsFormat::AutoSi, true)
}

async fn training_capabilities(root: &FsPath) -> Value {
    let cargo = cargo_binary();
    let cargo_available = matches!(
        timeout(
            Duration::from_secs(2),
            Command::new(&cargo).arg("--version").output()
        )
        .await,
        Ok(Ok(output)) if output.status.success()
    );
    let manifest = fs::read_to_string(root.join("Cargo.toml")).unwrap_or_default();
    let candle_implemented = manifest.contains("backend-candle =");
    let binaries_present = root.join("src/bin/train_ga/main.rs").is_file()
        && root.join("src/bin/train_rl.rs").is_file()
        && root.join("src/bin/supervised.rs").is_file();
    let common = cargo_available && binaries_present;
    let candle_available = common && candle_implemented;
    json!({
        "cargoAvailable": cargo_available,
        "backends": {
            "candle": {
                "ga": candle_available,
                "rl": candle_available,
                "supervised": candle_available,
                "devices": {"cpu": true},
                "note": "Candle CPU is the available model-training runtime. GPU backends are not exposed by this API."
            },
            "cpu-linear": {
                "ga": false,
                "rl": false,
                "supervised": common,
                "devices": {"cpu": true},
                "note": "CPU linear is available for supervised training only."
            }
        },
        "tasks": {
            "ga": {
                "available": candle_available,
                "backends": if candle_implemented { vec!["candle"] } else { Vec::<&str>::new() },
                "devices": ["cpu"],
                "note": "Candle CPU is implemented; GPU backends are not exposed by this API."
            },
            "rl": {
                "available": candle_available,
                "backends": if candle_implemented { vec!["candle"] } else { Vec::<&str>::new() },
                "devices": ["cpu"],
                "note": "Candle CPU PPO and GRPO are implemented; GPU backends are not exposed by this API."
            },
            "supervisedPrepare": {
                "available": common,
                "backends": [],
                "devices": [],
                "note": "Feature preparation runs on CPU and does not train a model."
            },
            "supervisedTrain": {
                "available": common,
                "backends": if candle_implemented { vec!["cpu-linear", "candle"] } else { vec!["cpu-linear"] },
                "devices": ["cpu"],
                "note": "CPU linear and Candle CPU supervised training are supported."
            }
        }
    })
}

fn dataset_catalog(root: &FsPath) -> Vec<DatasetChoice> {
    let mut output = Vec::new();
    let training_roots = [
        ".run/training",
        "trader/.run/training",
        "data/train",
        "data/val",
        "data/test",
    ];
    for relative_root in training_roots {
        let Some(directory) = safe_catalog_directory(root, relative_root) else {
            continue;
        };
        if output.len() >= MAX_DATASETS {
            continue;
        }
        if ["data/train", "data/val", "data/test"].contains(&relative_root)
            && directory_contains_ohlc_parquet(&directory)
        {
            let roles = match relative_root {
                "data/train" => vec!["train".into()],
                "data/val" => vec!["validation".into()],
                _ => vec!["test".into()],
            };
            output.push(DatasetChoice {
                id: relative_root.into(),
                path: relative_root.into(),
                name: FsPath::new(relative_root)
                    .file_name()
                    .and_then(|value| value.to_str())
                    .unwrap_or(relative_root)
                    .into(),
                kind: "parquet-directory".into(),
                size_bytes: directory_size_shallow(&directory),
                available_for: vec!["ga".into(), "rl".into(), "supervised-prepare".into()],
                roles,
            });
        }
        let entries = match fs::read_dir(&directory) {
            Ok(value) => value,
            Err(_) => continue,
        };
        for entry in entries.flatten() {
            if output.len() >= MAX_DATASETS {
                break;
            }
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.is_file() {
                continue;
            }
            let extension = path
                .extension()
                .and_then(|value| value.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            if !["parquet", "csv", "txt"].contains(&extension.as_str()) {
                continue;
            }
            let Some(relative) = root_relative(root, &path) else {
                continue;
            };
            let name = path
                .file_name()
                .and_then(|value| value.to_str())
                .unwrap_or_default()
                .to_string();
            let is_event_file = is_supervised_event_input(FsPath::new(&name));
            let available_for = if is_event_file {
                Vec::new()
            } else {
                let mut tasks = vec!["supervised-prepare".to_string()];
                if extension == "parquet" {
                    tasks.push("ga".into());
                    tasks.push("rl".into());
                }
                tasks
            };
            output.push(DatasetChoice {
                id: relative.clone(),
                path: relative,
                name,
                kind: if extension == "parquet" {
                    if is_event_file {
                        "supervised-events".into()
                    } else {
                        "parquet".into()
                    }
                } else {
                    extension
                },
                size_bytes: meta.len(),
                available_for,
                roles: Vec::new(),
            });
        }
    }
    for relative_root in [
        ".run/supervised/datasets",
        "trader/.run/supervised/datasets",
    ] {
        let Some(directory) = safe_catalog_directory(root, relative_root) else {
            continue;
        };
        if output.len() >= MAX_DATASETS {
            continue;
        }
        let entries = match fs::read_dir(&directory) {
            Ok(value) => value,
            Err(_) => continue,
        };
        for entry in entries.flatten() {
            if output.len() >= MAX_DATASETS {
                break;
            }
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink()
                || !meta.is_file()
                || !path
                    .extension()
                    .and_then(|value| value.to_str())
                    .is_some_and(|value| value.eq_ignore_ascii_case("parquet"))
            {
                continue;
            }
            let Some(relative) = root_relative(root, &path) else {
                continue;
            };
            output.push(DatasetChoice {
                id: relative.clone(),
                path: relative,
                name: path
                    .file_name()
                    .and_then(|value| value.to_str())
                    .unwrap_or_default()
                    .into(),
                kind: "supervised-events".into(),
                size_bytes: meta.len(),
                available_for: vec!["supervised-train".into()],
                roles: Vec::new(),
            });
        }
    }
    output.sort_by(|left, right| left.path.cmp(&right.path));
    output
}

fn directory_contains_ohlc_parquet(directory: &FsPath) -> bool {
    fs::read_dir(directory)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .any(|entry| {
            entry
                .file_type()
                .map(|kind| kind.is_file())
                .unwrap_or(false)
                && entry
                    .path()
                    .extension()
                    .and_then(|value| value.to_str())
                    .is_some_and(|value| value.eq_ignore_ascii_case("parquet"))
                && !is_supervised_event_input(&entry.path())
        })
}

fn is_supervised_event_input(path: &FsPath) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.to_ascii_lowercase().contains("event"))
}

fn validate_ohlc_training_input(path: &FsPath) -> ApiResult<()> {
    if is_supervised_event_input(path) {
        return Err(bad(
            "Supervised event Parquet files contain labels rather than OHLC bars and cannot be used as training inputs.",
        ));
    }
    Ok(())
}

fn directory_size_shallow(directory: &FsPath) -> u64 {
    fs::read_dir(directory)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| entry.metadata().ok())
        .filter(|metadata| metadata.is_file())
        .map(|metadata| metadata.len())
        .sum()
}

fn existing_runs(root: &FsPath) -> Vec<ExistingRun> {
    let mut output = Vec::new();
    let candidates: [(&str, &[&str]); 3] = [
        (
            "ga",
            &[
                ".run/training-webui/runs",
                "runs_ga",
                "trader/runs_ga",
                ".run/training",
                "trader/.run/training",
            ],
        ),
        (
            "rl",
            &[
                ".run/training-webui/runs",
                "runs_rl",
                "trader/runs_rl",
                ".run/training",
                "trader/.run/training",
            ],
        ),
        (
            "supervised-train",
            &[".run/supervised/runs", "trader/.run/supervised/runs"],
        ),
    ];
    let mut seen = BTreeSet::new();
    for (task, roots) in candidates {
        for relative_root in roots {
            let Some(directory) = safe_catalog_directory(root, relative_root) else {
                continue;
            };
            let Ok(entries) = fs::read_dir(&directory) else {
                continue;
            };
            for entry in entries.flatten() {
                if output.len() >= MAX_RUNS {
                    break;
                }
                let path = entry.path();
                let Ok(meta) = fs::symlink_metadata(&path) else {
                    continue;
                };
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    continue;
                }
                let Some(relative) = root_relative(root, &path) else {
                    continue;
                };
                if !seen.insert((task, relative.clone())) {
                    continue;
                }
                let artifact_names: &[&str] = match task {
                    "ga" => &[
                        "ga_log.csv",
                        "training_stack.json",
                        "best_overall_policy.portable.json",
                        "best_overall_policy.json",
                    ],
                    "rl" => &[
                        "rl_log.csv",
                        "test_summary.json",
                        "training_stack.json",
                        "protection_profiles.json",
                        "ppo_final.safetensors",
                        "ppo_final.pt",
                        "grpo_final.safetensors",
                        "grpo_final.pt",
                    ],
                    _ => &["run.complete.json", "policy.json", "metrics.json"],
                };
                let artifacts = artifact_names
                    .iter()
                    .filter_map(|name| {
                        let candidate = path.join(name);
                        let metadata = fs::symlink_metadata(&candidate).ok()?;
                        if metadata.file_type().is_symlink() || !metadata.is_file() {
                            return None;
                        }
                        Some(format!("{relative}/{name}"))
                    })
                    .collect::<Vec<_>>();
                let has_task_artifact = match task {
                    "ga" => artifacts.iter().any(|value| {
                        value.ends_with("/ga_log.csv")
                            || value.ends_with("/best_overall_policy.portable.json")
                            || value.ends_with("/best_overall_policy.json")
                    }),
                    "rl" => artifacts.iter().any(|value| {
                        value.ends_with("/rl_log.csv")
                            || value.ends_with("/ppo_final.safetensors")
                            || value.ends_with("/ppo_final.pt")
                            || value.ends_with("/grpo_final.safetensors")
                            || value.ends_with("/grpo_final.pt")
                    }),
                    _ => !artifacts.is_empty(),
                };
                if artifacts.is_empty() || !has_task_artifact {
                    continue;
                }
                let status = if task == "supervised-train" {
                    if verify_supervised_run(&path).is_ok() {
                        "complete"
                    } else {
                        "incomplete"
                    }
                } else if artifacts.iter().any(|value| {
                    value.ends_with("best_overall_policy.portable.json")
                        || value.ends_with("best_overall_policy.json")
                        || value.ends_with("ppo_final.safetensors")
                        || value.ends_with("ppo_final.pt")
                        || value.ends_with("grpo_final.safetensors")
                        || value.ends_with("grpo_final.pt")
                }) {
                    "complete"
                } else {
                    "incomplete"
                };
                output.push(ExistingRun {
                    id: relative.clone(),
                    task: task.into(),
                    status: status.into(),
                    path: relative,
                    updated_at: meta
                        .modified()
                        .ok()
                        .and_then(|modified| modified.duration_since(UNIX_EPOCH).ok())
                        .and_then(|duration| {
                            chrono::DateTime::<chrono::Utc>::from_timestamp(
                                duration.as_secs() as i64,
                                0,
                            )
                        })
                        .map(|timestamp| timestamp.to_rfc3339())
                        .unwrap_or_default(),
                    artifacts,
                });
            }
        }
    }
    output.sort_by(|left, right| right.path.cmp(&left.path));
    output.truncate(MAX_RUNS);
    output
}

async fn training_results(
    State(state): State<TrainingState>,
    Query(query): Query<TrainingResultsQuery>,
) -> ApiResult<Json<Value>> {
    ensure_initialized(&state).await?;
    let task = match query.task.as_str() {
        "ga" => Task::Ga,
        "rl" => Task::Rl,
        "supervised-train" => Task::SupervisedTrain,
        _ => {
            return Err(bad(
                "Results are available for GA, RL, and supervised training runs.",
            ));
        }
    };
    let Some(run) = existing_runs(&state.root)
        .into_iter()
        .find(|run| run.task == task.as_str() && run.path == query.path)
    else {
        return Err(missing());
    };
    if run.status != "complete" {
        return Err(conflict(
            "Training results are available after a run completes.",
        ));
    }
    let run_dir =
        no_symlink_components(&state.root, FsPath::new(&run.path)).map_err(|_| missing())?;
    if !fs::metadata(&run_dir).is_ok_and(|metadata| metadata.is_dir()) {
        return Err(missing());
    }

    let shared_jobs = state
        .jobs
        .lock()
        .await
        .values()
        .cloned()
        .collect::<Vec<_>>();
    let mut related_job = None;
    for job in shared_jobs {
        let guard = job.lock().await;
        if guard.task == task && guard.run_dir.as_deref() == Some(run.path.as_str()) {
            related_job = Some(json!({
                "id": guard.id,
                "status": guard.status,
                "createdAt": guard.created_at,
                "updatedAt": guard.updated_at,
                "datasetPath": guard.dataset_path,
                "trainDatasetPath": guard.train_dataset_path,
                "validationDatasetPath": guard.validation_dataset_path,
                "testDatasetPath": guard.test_dataset_path,
                "configuration": guard.configuration,
                "result": guard.result,
            }));
            break;
        }
    }

    let stack = if matches!(task, Task::Ga | Task::Rl) {
        read_optional_json(&run_dir.join("training_stack.json"), 256 * 1024)
    } else {
        None
    };
    let task_data = match task {
        Task::Ga => ga_result_data(&run_dir)?,
        Task::Rl => rl_result_data(&run_dir)?,
        Task::SupervisedTrain => supervised_result_data(&run_dir)?,
        Task::SupervisedPrepare => unreachable!(),
    };
    let related_result = related_job
        .as_ref()
        .and_then(|job| job.get("result"))
        .cloned()
        .unwrap_or(Value::Null);
    let config = related_job
        .as_ref()
        .and_then(|job| job.get("configuration"))
        .cloned()
        .unwrap_or_else(empty_object);
    let dataset = related_job.as_ref().map(|job| {
        json!({
            "datasetPath": job.get("datasetPath").cloned().unwrap_or(Value::Null),
            "trainDatasetPath": job.get("trainDatasetPath").cloned().unwrap_or(Value::Null),
            "validationDatasetPath": job.get("validationDatasetPath").cloned().unwrap_or(Value::Null),
            "testDatasetPath": job.get("testDatasetPath").cloned().unwrap_or(Value::Null),
        })
    });
    Ok(Json(json!({
        "task": task.as_str(),
        "run": run,
        "job": related_job,
        "configuration": config,
        "dataset": dataset,
        "trainingStack": stack,
        "holdout": related_result.get("holdout").cloned().unwrap_or(Value::Null),
        "chronologyVerified": related_result.get("chronologyVerified").cloned().unwrap_or(Value::Null),
        "validationWarning": related_result.get("validationWarning").cloned().unwrap_or(Value::Null),
        "result": task_data,
    })))
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct GaTracePoint {
    generation: u64,
    candidate: u64,
    fitness: Option<f64>,
    eval_fitness: Option<f64>,
    net_pnl: Option<f64>,
    gross_pnl: Option<f64>,
    fees: Option<f64>,
    drawdown: Option<f64>,
    sortino: Option<f64>,
}

fn ga_result_data(run_dir: &FsPath) -> ApiResult<Value> {
    let Some(rows) = read_training_csv(&run_dir.join("ga_log.csv"))? else {
        return Ok(json!({
            "summary": {"candidateCount":0,"generationCount":0,"sampledCandidateCount":0},
            "generations": [],
            "topology": null
        }));
    };
    let mut points = Vec::with_capacity(rows.len());
    for row in &rows {
        let generation = csv_u64(row, "gen")
            .ok_or_else(|| bad("GA history has an invalid generation index."))?;
        let candidate =
            csv_u64(row, "idx").ok_or_else(|| bad("GA history has an invalid candidate index."))?;
        points.push(GaTracePoint {
            generation,
            candidate,
            fitness: csv_number(row, "fitness"),
            eval_fitness: csv_number_alias(row, &["eval_fitness", "eval_fitness_pnl"]),
            net_pnl: csv_number_alias(
                row,
                &[
                    "eval_net_realized_pnl_after_costs_and_penalties",
                    "eval_net_objective_pnl",
                    "eval_pnl_total",
                ],
            ),
            gross_pnl: csv_number_alias(row, &["eval_gross_realized_pnl", "eval_pnl_realized"]),
            fees: csv_number(row, "eval_execution_costs"),
            drawdown: csv_number_alias(row, &["eval_drawdown", "eval_mdd"]),
            sortino: csv_number(row, "eval_sortino"),
        });
    }

    let mut by_generation = std::collections::BTreeMap::<u64, Vec<GaTracePoint>>::new();
    for point in &points {
        by_generation
            .entry(point.generation)
            .or_default()
            .push(point.clone());
    }
    let generations = by_generation
        .iter()
        .map(|(generation, members)| {
            let best = members.iter().max_by(|left, right| {
                trace_score(left.eval_fitness.or(left.fitness))
                    .total_cmp(&trace_score(right.eval_fitness.or(right.fitness)))
            });
            json!({
                "generation": generation,
                "candidateCount": members.len(),
                "bestFitness": best.and_then(|point| point.fitness),
                "meanFitness": mean_optional(members.iter().map(|point| point.fitness)),
                "bestEvalFitness": best.and_then(|point| point.eval_fitness.or(point.fitness)),
                "meanEvalFitness": mean_optional(members.iter().map(|point| point.eval_fitness.or(point.fitness))),
                "fitnessCandidateEvalNetPnl": best.and_then(|point| point.net_pnl),
                "meanEvalNetPnl": mean_optional(members.iter().map(|point| point.net_pnl)),
                "fitnessCandidateDrawdown": best.and_then(|point| point.drawdown),
                "meanEvalSortino": mean_optional(members.iter().map(|point| point.sortino)),
            })
        })
        .collect::<Vec<_>>();

    let best_index = points
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| {
            trace_score(left.eval_fitness.or(left.fitness))
                .total_cmp(&trace_score(right.eval_fitness.or(right.fitness)))
        })
        .map(|(index, _)| index);
    let max_eval_net_pnl = points
        .iter()
        .filter_map(|point| point.net_pnl)
        .reduce(f64::max);
    let stride = points.len().div_ceil(MAX_TOPOLOGY_POINTS).max(1);
    let mut selected = points
        .iter()
        .enumerate()
        .filter(|(index, _)| index % stride == 0)
        .map(|(_, point)| point.clone())
        .collect::<Vec<_>>();
    if let Some(best_index) = best_index {
        if !selected.iter().any(|point| {
            point.generation == points[best_index].generation
                && point.candidate == points[best_index].candidate
        }) {
            selected.push(points[best_index].clone());
        }
    }
    let generation_values = points
        .iter()
        .map(|point| point.generation)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let candidate_values = points
        .iter()
        .map(|point| point.candidate)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let topology_runs = selected
        .iter()
        .enumerate()
        .map(|(index, point)| {
            json!({
                "runIndex": index,
                "runId": format!("generation-{}-candidate-{}", point.generation, point.candidate),
                "status": "complete",
                "skipped": false,
                "parameters": {"generation": point.generation, "candidate": point.candidate},
                "metrics": {
                    "grossPnl": point.gross_pnl,
                    "netPnl": point.net_pnl,
                    "fees": point.fees,
                    "maxDrawdown": point.drawdown,
                    "tradeCount": null,
                    "fillCount": null,
                    "fitness": point.fitness,
                    "evalFitness": point.eval_fitness,
                },
                "error": null,
            })
        })
        .collect::<Vec<_>>();
    let best = best_index.map(|index| &points[index]);
    let topology = json!({
        "sweepId": format!("evolution-{}", run_dir.file_name().and_then(|name| name.to_str()).unwrap_or("run")),
        "status": "complete",
        "axes": [
            {"path":"generation","values":generation_values},
            {"path":"candidate","values":candidate_values},
        ],
        "runs": topology_runs,
        "counts": {"planned":selected.len(),"completed":selected.len(),"failed":0,"skipped":0,"pending":0},
        "showSurface": false,
    });
    Ok(json!({
        "summary": {
            "candidateCount": points.len(),
            "generationCount": by_generation.len(),
            "sampledCandidateCount": selected.len(),
            "bestGeneration": best.map(|point| point.generation),
            "bestCandidate": best.map(|point| point.candidate),
            "bestEvalFitness": best.and_then(|point| point.eval_fitness.or(point.fitness)),
            "maxEvalNetPnl": max_eval_net_pnl,
            "fitnessCandidateEvalNetPnl": best.and_then(|point| point.net_pnl),
            "fitnessCandidateDrawdown": best.and_then(|point| point.drawdown),
        },
        "generations": generations,
        "topology": topology,
    }))
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct RlTracePoint {
    epoch: u64,
    algorithm: Option<String>,
    train_pnl: Option<f64>,
    eval_pnl: Option<f64>,
    probe_pnl: Option<f64>,
    eval_sortino: Option<f64>,
    eval_drawdown: Option<f64>,
    fitness: Option<f64>,
    policy_loss: Option<f64>,
    value_loss: Option<f64>,
    entropy: Option<f64>,
    total_loss: Option<f64>,
}

fn rl_result_data(run_dir: &FsPath) -> ApiResult<Value> {
    let Some(rows) = read_training_csv(&run_dir.join("rl_log.csv"))? else {
        return Ok(json!({"summary":{"epochCount":0},"history":[]}));
    };
    let mut history = Vec::with_capacity(rows.len());
    for row in &rows {
        history.push(RlTracePoint {
            epoch: csv_u64(row, "epoch")
                .ok_or_else(|| bad("RL history has an invalid epoch index."))?,
            algorithm: row
                .get("algorithm")
                .cloned()
                .filter(|value| !value.is_empty()),
            train_pnl: csv_number(row, "train_pnl"),
            eval_pnl: csv_number(row, "eval_pnl"),
            probe_pnl: csv_number(row, "probe_pnl"),
            eval_sortino: csv_number(row, "eval_sortino"),
            eval_drawdown: csv_number(row, "eval_drawdown"),
            fitness: csv_number(row, "fitness"),
            policy_loss: csv_number(row, "policy_loss"),
            value_loss: csv_number(row, "value_loss"),
            entropy: csv_number(row, "entropy"),
            total_loss: csv_number(row, "total_loss"),
        });
    }
    let best_fitness = history.iter().max_by(|left, right| {
        trace_score(left.fitness.or(left.eval_pnl))
            .total_cmp(&trace_score(right.fitness.or(right.eval_pnl)))
    });
    let best_eval_pnl = history
        .iter()
        .filter_map(|point| point.eval_pnl.map(|value| (point, value)))
        .max_by(|left, right| left.1.total_cmp(&right.1));
    let last = history.last();
    let protection_profiles =
        read_optional_json(&run_dir.join("protection_profiles.json"), 64 * 1024);
    let test_summary = read_optional_json(&run_dir.join("test_summary.json"), 64 * 1024);
    Ok(json!({
        "summary": {
            "algorithm": history.iter().find_map(|point| point.algorithm.clone()),
            "epochCount": history.len(),
            "bestFitnessEpoch": best_fitness.map(|point| point.epoch),
            "bestLoggedFitness": best_fitness.and_then(|point| point.fitness),
            "bestEvalPnl": best_eval_pnl.map(|(_, value)| value),
            "bestEvalPnlEpoch": best_eval_pnl.map(|(point, _)| point.epoch),
            "finalEvalPnl": last.and_then(|point| point.eval_pnl),
            "finalEvalDrawdown": last.and_then(|point| point.eval_drawdown),
            "finalPolicyLoss": last.and_then(|point| point.policy_loss),
            "finalTotalLoss": last.and_then(|point| point.total_loss),
            "finalEntropy": last.and_then(|point| point.entropy),
        },
        "history": history,
        "protectionProfiles": protection_profiles,
        "testSummary": test_summary,
    }))
}

fn supervised_result_data(run_dir: &FsPath) -> ApiResult<Value> {
    let verified = verify_supervised_run(run_dir).map_err(bad)?;
    let metrics = verified.metrics_json;
    Ok(json!({
        "summary": {
            "backend": metrics.get("backend").cloned().unwrap_or(Value::Null),
            "epochs": metrics.get("epochs").cloned().unwrap_or(Value::Null),
            "featureCount": metrics.get("feature_count").cloned().unwrap_or(Value::Null),
            "train": metrics.get("train").cloned().unwrap_or(Value::Null),
            "validation": metrics.get("validation").cloned().unwrap_or(Value::Null),
            "holdout": metrics.get("holdout").cloned().unwrap_or(Value::Null),
            "leakageCheck": metrics.get("leakage_check").cloned().unwrap_or(Value::Null),
        },
        "metrics": metrics,
    }))
}

fn read_optional_json(path: &FsPath, max_bytes: u64) -> Option<Value> {
    read_regular_file(path, max_bytes)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
}

fn read_training_csv(path: &FsPath) -> ApiResult<Option<Vec<HashMap<String, String>>>> {
    match fs::symlink_metadata(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(internal()),
        Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => {
            return Err(bad("Training history artifact is not a regular file."));
        }
        Ok(_) => {}
    }
    let bytes = read_regular_file(path, MAX_TRAINING_TRACE_BYTES)
        .map_err(|_| bad("Training history is unavailable or exceeds the results size limit."))?;
    let text =
        std::str::from_utf8(&bytes).map_err(|_| bad("Training history is not valid UTF-8."))?;
    let mut lines = text.lines();
    let header = lines.next().unwrap_or_default().trim_end_matches('\r');
    if header.is_empty() || header.contains('"') {
        return Err(bad("Training history has an unsupported CSV header."));
    }
    let headers = header.split(',').map(str::to_string).collect::<Vec<_>>();
    if headers.is_empty() || headers.iter().collect::<BTreeSet<_>>().len() != headers.len() {
        return Err(bad("Training history has duplicate or missing columns."));
    }
    let mut rows = Vec::new();
    for line in lines {
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        if line.contains('"') {
            return Err(bad(
                "Training history contains an unsupported quoted CSV row.",
            ));
        }
        let values = line.split(',').collect::<Vec<_>>();
        if values.len() != headers.len() || rows.len() >= 60_000 {
            return Err(bad(
                "Training history has an invalid row or exceeds the results limit.",
            ));
        }
        rows.push(
            headers
                .iter()
                .cloned()
                .zip(values.into_iter().map(str::to_string))
                .collect(),
        );
    }
    Ok(Some(rows))
}

fn csv_u64(row: &HashMap<String, String>, key: &str) -> Option<u64> {
    row.get(key)?.parse().ok()
}

fn csv_number(row: &HashMap<String, String>, key: &str) -> Option<f64> {
    let value = row.get(key)?.parse::<f64>().ok()?;
    value.is_finite().then_some(value)
}

fn csv_number_alias(row: &HashMap<String, String>, keys: &[&str]) -> Option<f64> {
    keys.iter().find_map(|key| csv_number(row, key))
}

fn trace_score(value: Option<f64>) -> f64 {
    value
        .filter(|value| value.is_finite())
        .unwrap_or(f64::NEG_INFINITY)
}

fn mean_optional(values: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    let values = values
        .flatten()
        .filter(|value| value.is_finite())
        .collect::<Vec<_>>();
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

fn refresh_progress(job: &mut TrainingJob) {
    if !matches!(job.status.as_str(), "queued" | "running") {
        return;
    }
    let message = job
        .logs
        .stdout
        .lines()
        .chain(job.logs.stderr.lines())
        .rev()
        .find(|line| !line.trim().is_empty())
        .map(|line| line.chars().take(300).collect::<String>());
    job.progress = message.map(|message| json!({"message": message}));
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct GaParams {
    #[serde(default)]
    single_file: bool,
    #[serde(default)]
    windowed: bool,
    #[serde(default)]
    full_file: bool,
    #[serde(default)]
    window: Option<usize>,
    #[serde(default)]
    step: Option<usize>,
    #[serde(default)]
    generations: Option<usize>,
    #[serde(default)]
    pop_size: Option<usize>,
    #[serde(default)]
    workers: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    backend: Option<String>,
    #[serde(default)]
    device: Option<String>,
    #[serde(default)]
    epochs: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RlParams {
    #[serde(default)]
    single_file: bool,
    #[serde(default)]
    windowed: bool,
    #[serde(default)]
    full_file: bool,
    #[serde(default)]
    window: Option<usize>,
    #[serde(default)]
    step: Option<usize>,
    #[serde(default)]
    algorithm: Option<String>,
    #[serde(default)]
    epochs: Option<usize>,
    #[serde(default)]
    train_windows: Option<usize>,
    #[serde(default)]
    eval_windows: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    backend: Option<String>,
    #[serde(default)]
    device: Option<String>,
    #[serde(default)]
    learn_exit_profiles: bool,
    #[serde(default)]
    slow_ema_context: bool,
    #[serde(default)]
    protection_contract_multiplier: Option<f64>,
    #[serde(default)]
    protection_margin_per_contract: Option<f64>,
    #[serde(default)]
    initial_balance: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SupervisedPrepareParams {
    #[serde(default)]
    instrument: Option<String>,
    #[serde(default)]
    contract: Option<String>,
    #[serde(default)]
    trigger_kind: Option<String>,
    #[serde(default)]
    trigger_fast: Option<usize>,
    #[serde(default)]
    trigger_slow: Option<usize>,
    #[serde(default)]
    context_kind: Option<String>,
    #[serde(default)]
    context_fast: Option<usize>,
    #[serde(default)]
    context_slow: Option<usize>,
    #[serde(default)]
    atr_period: Option<usize>,
    #[serde(default)]
    slope_lookback: Option<usize>,
    #[serde(default)]
    bar_kind: Option<String>,
    #[serde(default)]
    bar_value: Option<f64>,
    #[serde(default)]
    bar_shape_confirmed: bool,
    #[serde(default)]
    round_trip_cost: Option<f64>,
    #[serde(default)]
    label_mode: Option<String>,
    #[serde(default)]
    timestamp_unit: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SupervisedTrainParams {
    #[serde(default)]
    backend: Option<String>,
    #[serde(default)]
    device: Option<String>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    resume_policy: Option<String>,
    #[serde(default)]
    epochs: Option<usize>,
    #[serde(default)]
    learning_rate: Option<f64>,
    #[serde(default)]
    l2: Option<f64>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    train_fraction: Option<f64>,
    #[serde(default)]
    validation_fraction: Option<f64>,
    #[serde(default)]
    checkpoint_every: Option<usize>,
}

struct PreparedLaunch {
    task: Task,
    bin: &'static str,
    features: Option<&'static str>,
    args: Vec<String>,
    dataset_path: Option<String>,
    train_dataset_path: Option<String>,
    validation_dataset_path: Option<String>,
    test_dataset_path: Option<String>,
    run_dir: String,
    expected_dataset_path: Option<String>,
    resume_source_path: Option<String>,
    single_file_mode: bool,
    chronology_expected: bool,
}

fn parse_params<T: DeserializeOwned>(value: Value) -> ApiResult<T> {
    serde_json::from_value(value)
        .map_err(|_| bad("Training params contain unsupported or invalid fields."))
}

fn validate_backend_device(
    backend: Option<&str>,
    device: Option<&str>,
    expected_backend: &str,
) -> ApiResult<()> {
    if backend.is_some_and(|value| value != expected_backend) {
        return Err(bad(format!(
            "This endpoint supports the {expected_backend} backend only."
        )));
    }
    if device.is_some_and(|value| value != "cpu") {
        return Err(bad("This endpoint supports CPU devices only."));
    }
    Ok(())
}

fn check_int(value: usize, name: &str, minimum: usize, maximum: usize) -> ApiResult<()> {
    if !(minimum..=maximum).contains(&value) {
        return Err(bad(format!(
            "{name} must be between {minimum} and {maximum}."
        )));
    }
    Ok(())
}

fn check_finite(value: f64, name: &str, minimum: f64, maximum: f64) -> ApiResult<()> {
    if !value.is_finite() || value < minimum || value > maximum {
        return Err(bad(format!(
            "{name} must be between {minimum} and {maximum}."
        )));
    }
    Ok(())
}

fn resolve_training_split(
    state: &TrainingState,
    value: Option<&str>,
) -> ApiResult<(PathBuf, String)> {
    let resolved = validated_relative_input(
        &state.root,
        value,
        &[
            ".run/training",
            "trader/.run/training",
            "data/train",
            "data/val",
            "data/test",
        ],
        &["parquet"],
        true,
    )?;
    validate_ohlc_training_input(&resolved.0)?;
    Ok(resolved)
}

fn cli_dataset_for(path: &PathBuf) -> ApiResult<PathBuf> {
    if path.is_dir() {
        let mut paths = fs::read_dir(path)
            .map_err(|_| bad("Dataset directory cannot be read."))?
            .flatten()
            .filter_map(|entry| {
                let path = entry.path();
                let metadata = fs::symlink_metadata(&path).ok()?;
                if metadata.file_type().is_symlink()
                    || !metadata.is_file()
                    || is_supervised_event_input(&path)
                {
                    return None;
                }
                path.extension()
                    .and_then(|extension| extension.to_str())
                    .filter(|extension| extension.eq_ignore_ascii_case("parquet"))?;
                Some(path)
            })
            .collect::<Vec<_>>();
        paths.sort();
        return paths
            .into_iter()
            .next()
            .ok_or_else(|| bad("Dataset directory contains no Parquet file."));
    }
    Ok(path.clone())
}

fn prepare_launch(state: &TrainingState, body: SubmitBody, id: &str) -> ApiResult<PreparedLaunch> {
    match body.task {
        Task::Ga => {
            let params: GaParams = parse_params(body.params)?;
            validate_backend_device(
                params.backend.as_deref(),
                params.device.as_deref(),
                "candle",
            )?;
            if params.epochs.is_some() {
                return Err(bad(
                    "GA training uses generations; `epochs` is not supported.",
                ));
            }
            let generations = params.generations.unwrap_or(5);
            let pop_size = params.pop_size.unwrap_or(6);
            let workers = params.workers.unwrap_or(2);
            check_int(generations, "generations", 1, 500)?;
            check_int(pop_size, "popSize", 2, 256)?;
            check_int(workers, "workers", 1, 32)?;
            if generations.saturating_mul(pop_size) > 50_000 {
                return Err(bad(
                    "generations × popSize exceeds the 50,000-candidate limit.",
                ));
            }
            let output_rel = format!(".run/training-webui/runs/ga-{id}");
            let output = create_run_dir(&state.root, &output_rel)?;
            let mut args = vec![
                "--backend".into(),
                "candle".into(),
                "--device".into(),
                "cpu".into(),
                "--outdir".into(),
                output.display().to_string(),
                "--generations".into(),
                generations.to_string(),
                "--pop-size".into(),
                pop_size.to_string(),
                "--workers".into(),
                workers.to_string(),
            ];
            let mut dataset_path = None;
            let mut train_dataset_path = None;
            let mut validation_dataset_path = None;
            let mut test_dataset_path = None;
            let mut chronology_expected = false;
            if params.single_file {
                if body.train_dataset_path.is_some()
                    || body.validation_dataset_path.is_some()
                    || body.test_dataset_path.is_some()
                    || params.windowed
                {
                    return Err(bad(
                        "Single-file mode accepts only datasetPath and full-file evaluation.",
                    ));
                }
                let (file, relative) = resolve_training_split(state, body.dataset_path.as_deref())?;
                if file.is_dir() {
                    return Err(bad(
                        "Single-file mode requires one Parquet file, not a directory.",
                    ));
                }
                args.extend([
                    "--parquet".into(),
                    file.display().to_string(),
                    "--full-file".into(),
                    "--allow-overlapping-splits".into(),
                ]);
                dataset_path = Some(relative);
            } else {
                if body.dataset_path.is_some() {
                    return Err(bad(
                        "Set params.singleFile=true to use datasetPath as all three splits.",
                    ));
                }
                let (train, train_rel) =
                    resolve_training_split(state, body.train_dataset_path.as_deref())?;
                let (validation, validation_rel) =
                    resolve_training_split(state, body.validation_dataset_path.as_deref())?;
                let (test, test_rel) =
                    resolve_training_split(state, body.test_dataset_path.as_deref())?;
                let actuals = [
                    cli_dataset_for(&train)?,
                    cli_dataset_for(&validation)?,
                    cli_dataset_for(&test)?,
                ];
                if actuals[0] == actuals[1] || actuals[1] == actuals[2] || actuals[0] == actuals[2]
                {
                    return Err(bad(
                        "Train, validation, and test must resolve to three distinct Parquet files.",
                    ));
                }
                args.extend([
                    "--train-parquet".into(),
                    train.display().to_string(),
                    "--val-parquet".into(),
                    validation.display().to_string(),
                    "--test-parquet".into(),
                    test.display().to_string(),
                ]);
                if params.full_file {
                    args.push("--full-file".into());
                }
                if params.windowed {
                    let window = params.window.unwrap_or(512);
                    let step = params.step.unwrap_or(256);
                    check_int(window, "window", 2, 1_000_000)?;
                    check_int(step, "step", 1, 1_000_000)?;
                    args.extend([
                        "--windowed".into(),
                        "--window".into(),
                        window.to_string(),
                        "--step".into(),
                        step.to_string(),
                    ]);
                }
                train_dataset_path = Some(train_rel);
                validation_dataset_path = Some(validation_rel);
                test_dataset_path = Some(test_rel);
                chronology_expected = true;
            }
            if let Some(seed) = params.seed {
                args.extend(["--seed".into(), seed.to_string()]);
            }
            Ok(PreparedLaunch {
                task: body.task,
                bin: "train_ga",
                features: Some("backend-candle"),
                args,
                dataset_path,
                train_dataset_path,
                validation_dataset_path,
                test_dataset_path,
                run_dir: output_rel,
                expected_dataset_path: None,
                resume_source_path: None,
                single_file_mode: params.single_file,
                chronology_expected,
            })
        }
        Task::Rl => {
            let params: RlParams = parse_params(body.params)?;
            validate_backend_device(
                params.backend.as_deref(),
                params.device.as_deref(),
                "candle",
            )?;
            let epochs = params.epochs.unwrap_or(10);
            let train_windows = params.train_windows.unwrap_or(3);
            let eval_windows = params.eval_windows.unwrap_or(2);
            check_int(epochs, "epochs", 1, 10_000)?;
            check_int(train_windows, "trainWindows", 1, 10_000)?;
            check_int(eval_windows, "evalWindows", 0, 10_000)?;
            let algorithm = params.algorithm.as_deref().unwrap_or("ppo");
            if !["ppo", "grpo"].contains(&algorithm) {
                return Err(bad("algorithm must be ppo or grpo."));
            }
            if params.learn_exit_profiles
                && (!params
                    .protection_contract_multiplier
                    .is_some_and(|value| value.is_finite() && value > 0.0)
                    || !params
                        .protection_margin_per_contract
                        .is_some_and(|value| value.is_finite() && value > 0.0)
                    || !params
                        .initial_balance
                        .is_some_and(|value| value.is_finite() && value > 0.0))
            {
                return Err(bad(
                    "learnExitProfiles requires positive protectionContractMultiplier, protectionMarginPerContract, and initialBalance values.",
                ));
            }
            if params.slow_ema_context && !params.learn_exit_profiles {
                return Err(bad("slowEmaContext requires learnExitProfiles."));
            }
            let output_rel = format!(".run/training-webui/runs/rl-{id}");
            let output = create_run_dir(&state.root, &output_rel)?;
            let mut args = vec![
                "--backend".into(),
                "candle".into(),
                "--device".into(),
                "cpu".into(),
                "--outdir".into(),
                output.display().to_string(),
                "--epochs".into(),
                epochs.to_string(),
                "--train-windows".into(),
                train_windows.to_string(),
                "--eval-windows".into(),
                eval_windows.to_string(),
                "--algorithm".into(),
                algorithm.into(),
            ];
            if params.learn_exit_profiles {
                args.extend([
                    "--learn-exit-profiles".into(),
                    "--max-position".into(),
                    "1".into(),
                    "--protection-contract-multiplier".into(),
                    params.protection_contract_multiplier.unwrap().to_string(),
                    "--protection-margin-per-contract".into(),
                    params.protection_margin_per_contract.unwrap().to_string(),
                    "--initial-balance".into(),
                    params.initial_balance.unwrap().to_string(),
                ]);
                if params.slow_ema_context {
                    args.push("--slow-ema-context".into());
                }
            }
            let mut dataset_path = None;
            let mut train_dataset_path = None;
            let mut validation_dataset_path = None;
            let mut test_dataset_path = None;
            let mut chronology_expected = false;
            if params.single_file {
                if body.train_dataset_path.is_some()
                    || body.validation_dataset_path.is_some()
                    || body.test_dataset_path.is_some()
                    || params.windowed
                {
                    return Err(bad(
                        "Single-file mode accepts only datasetPath and full-file evaluation.",
                    ));
                }
                let (file, relative) = resolve_training_split(state, body.dataset_path.as_deref())?;
                if file.is_dir() {
                    return Err(bad(
                        "Single-file mode requires one Parquet file, not a directory.",
                    ));
                }
                args.extend([
                    "--parquet".into(),
                    file.display().to_string(),
                    "--full-file".into(),
                ]);
                dataset_path = Some(relative);
            } else {
                if body.dataset_path.is_some() {
                    return Err(bad(
                        "Set params.singleFile=true to use datasetPath as all three splits.",
                    ));
                }
                let (train, train_rel) =
                    resolve_training_split(state, body.train_dataset_path.as_deref())?;
                let (validation, validation_rel) =
                    resolve_training_split(state, body.validation_dataset_path.as_deref())?;
                let (test, test_rel) =
                    resolve_training_split(state, body.test_dataset_path.as_deref())?;
                let actuals = [
                    cli_dataset_for(&train)?,
                    cli_dataset_for(&validation)?,
                    cli_dataset_for(&test)?,
                ];
                if actuals[0] == actuals[1] || actuals[1] == actuals[2] || actuals[0] == actuals[2]
                {
                    return Err(bad(
                        "Train, validation, and test must resolve to three distinct Parquet files.",
                    ));
                }
                args.extend([
                    "--train-parquet".into(),
                    train.display().to_string(),
                    "--val-parquet".into(),
                    validation.display().to_string(),
                    "--test-parquet".into(),
                    test.display().to_string(),
                ]);
                if params.full_file {
                    args.push("--full-file".into());
                }
                if params.windowed {
                    let window = params.window.unwrap_or(512);
                    let step = params.step.unwrap_or(256);
                    check_int(window, "window", 2, 1_000_000)?;
                    check_int(step, "step", 1, 1_000_000)?;
                    args.extend([
                        "--windowed".into(),
                        "--window".into(),
                        window.to_string(),
                        "--step".into(),
                        step.to_string(),
                    ]);
                }
                train_dataset_path = Some(train_rel);
                validation_dataset_path = Some(validation_rel);
                test_dataset_path = Some(test_rel);
                chronology_expected = true;
            }
            if let Some(seed) = params.seed {
                args.extend(["--seed".into(), seed.to_string()]);
            }
            Ok(PreparedLaunch {
                task: body.task,
                bin: "train_rl",
                features: Some("backend-candle"),
                args,
                dataset_path,
                train_dataset_path,
                validation_dataset_path,
                test_dataset_path,
                run_dir: output_rel,
                expected_dataset_path: None,
                resume_source_path: None,
                single_file_mode: params.single_file,
                chronology_expected,
            })
        }
        Task::SupervisedPrepare => {
            if body.train_dataset_path.is_some()
                || body.validation_dataset_path.is_some()
                || body.test_dataset_path.is_some()
            {
                return Err(bad("Supervised preparation accepts one datasetPath."));
            }
            let params: SupervisedPrepareParams = parse_params(body.params)?;
            if !params.bar_shape_confirmed {
                return Err(bad(
                    "Confirm that the selected file already contains the configured bars; supervised preparation does not resample bars.",
                ));
            }
            let (input, input_rel) = validated_relative_input(
                &state.root,
                body.dataset_path.as_deref(),
                &[
                    ".run/training",
                    "trader/.run/training",
                    "data/train",
                    "data/val",
                    "data/test",
                ],
                &["parquet", "csv", "txt"],
                false,
            )?;
            validate_ohlc_training_input(&input)?;
            let trigger_kind = normalize_choice(
                params.trigger_kind.as_deref().unwrap_or("ema"),
                &["ema", "sma", "hma", "kama", "alma"],
                "triggerKind",
            )?;
            let context_kind = normalize_choice(
                params.context_kind.as_deref().unwrap_or("ema"),
                &["ema", "sma", "hma", "kama", "alma"],
                "contextKind",
            )?;
            let trigger_fast = params.trigger_fast.unwrap_or(10);
            let trigger_slow = params.trigger_slow.unwrap_or(30);
            let context_fast = params.context_fast.unwrap_or(210);
            let context_slow = params.context_slow.unwrap_or(240);
            let atr_period = params.atr_period.unwrap_or(14);
            let slope_lookback = params.slope_lookback.unwrap_or(5);
            for (value, name) in [
                (trigger_fast, "triggerFast"),
                (trigger_slow, "triggerSlow"),
                (context_fast, "contextFast"),
                (context_slow, "contextSlow"),
                (atr_period, "atrPeriod"),
                (slope_lookback, "slopeLookback"),
            ] {
                check_int(value, name, 1, 1_000_000)?;
            }
            if trigger_fast >= trigger_slow || context_fast >= context_slow {
                return Err(bad(
                    "Fast EMA lengths must be smaller than their slow lengths.",
                ));
            }
            let bar_kind = normalize_choice(
                params.bar_kind.as_deref().unwrap_or("minute"),
                &["minute", "second", "tick", "volume", "range"],
                "barKind",
            )?;
            let label_mode = normalize_choice(
                params.label_mode.as_deref().unwrap_or("normal-skip-invert"),
                &["normal-skip-invert", "normal-invert"],
                "labelMode",
            )?;
            let timestamp_unit = params
                .timestamp_unit
                .as_deref()
                .map(|unit| normalize_choice(unit, &["ns", "us", "ms", "s"], "timestampUnit"))
                .transpose()?;
            let instrument = safe_label(
                params.instrument.as_deref().unwrap_or("UNKNOWN"),
                "instrument",
            )?;
            let contract = safe_label(params.contract.as_deref().unwrap_or("UNKNOWN"), "contract")?;
            if let Some(bar_value) = params.bar_value {
                check_finite(bar_value, "barValue", 0.000001, 1_000_000_000.0)?;
            }
            if let Some(cost) = params.round_trip_cost {
                check_finite(cost, "roundTripCost", 0.0, 1_000_000.0)?;
            }
            let data_dir = ensure_managed_dir(&state.root, ".run/supervised/datasets", false)
                .map_err(|_| internal())?;
            let output_name = format!("webui-{id}.parquet");
            let output = data_dir.join(&output_name);
            let output_rel = root_relative(&state.root, &output).ok_or_else(internal)?;
            let run_rel = format!(".run/training-webui/runs/supervised-prepare-{id}");
            let _run_dir = create_run_dir(&state.root, &run_rel)?;
            let mut args = vec![
                "prepare".into(),
                "--input".into(),
                input.display().to_string(),
                "--output".into(),
                output.display().to_string(),
                "--instrument".into(),
                instrument,
                "--contract".into(),
                contract,
                "--trigger-kind".into(),
                trigger_kind,
                "--trigger-fast".into(),
                trigger_fast.to_string(),
                "--trigger-slow".into(),
                trigger_slow.to_string(),
                "--context-kind".into(),
                context_kind,
                "--context-fast".into(),
                context_fast.to_string(),
                "--context-slow".into(),
                context_slow.to_string(),
                "--atr-period".into(),
                atr_period.to_string(),
                "--slope-lookback".into(),
                slope_lookback.to_string(),
                "--bar-kind".into(),
                bar_kind,
                "--label-mode".into(),
                label_mode,
            ];
            if let Some(value) = params.bar_value {
                args.extend(["--bar-value".into(), value.to_string()]);
            }
            if let Some(value) = params.round_trip_cost {
                args.extend(["--round-trip-cost".into(), value.to_string()]);
            }
            if let Some(timestamp_unit) = timestamp_unit {
                args.extend(["--timestamp-unit".into(), timestamp_unit]);
            }
            Ok(PreparedLaunch {
                task: body.task,
                bin: "supervised",
                features: None,
                args,
                dataset_path: Some(input_rel),
                train_dataset_path: None,
                validation_dataset_path: None,
                test_dataset_path: None,
                run_dir: run_rel,
                expected_dataset_path: Some(output_rel),
                resume_source_path: None,
                single_file_mode: false,
                chronology_expected: false,
            })
        }
        Task::SupervisedTrain => {
            if body.train_dataset_path.is_some()
                || body.validation_dataset_path.is_some()
                || body.test_dataset_path.is_some()
            {
                return Err(bad("Supervised training accepts one prepared datasetPath."));
            }
            let params: SupervisedTrainParams = parse_params(body.params)?;
            let dataset_roots = [
                ".run/supervised/datasets",
                "trader/.run/supervised/datasets",
            ];
            let (dataset, dataset_rel) = validated_relative_input(
                &state.root,
                body.dataset_path.as_deref(),
                &dataset_roots,
                &["parquet"],
                false,
            )?;
            let backend = params.backend.as_deref().unwrap_or("cpu-linear");
            if !["cpu-linear", "candle"].contains(&backend) {
                return Err(bad("Supervised backend must be cpu-linear or candle."));
            }
            if params
                .device
                .as_deref()
                .is_some_and(|device| device != "cpu")
            {
                return Err(bad("Supervised training supports CPU devices only."));
            }
            let mode = params.mode.as_deref().unwrap_or("new");
            if !["new", "continue"].contains(&mode) {
                return Err(bad("Supervised mode must be new or continue."));
            }
            if (mode == "continue") != params.resume_policy.is_some() {
                return Err(bad("resumePolicy is required only when mode is continue."));
            }
            let resume_policy = if let Some(value) = params.resume_policy.as_deref() {
                let supervised_roots = [".run/supervised/runs", "trader/.run/supervised/runs"];
                let (path, normalized) = validated_relative_input(
                    &state.root,
                    Some(value),
                    &supervised_roots,
                    &["json"],
                    false,
                )?;
                if path.file_name().and_then(|name| name.to_str()) != Some("policy.json") {
                    return Err(bad("resumePolicy must select a policy.json artifact."));
                }
                let run_dir = path.parent().ok_or_else(internal)?;
                verify_supervised_run(run_dir).map_err(bad)?;
                Some((path, normalized))
            } else {
                None
            };
            let epochs = params.epochs.unwrap_or(50);
            let learning_rate = params.learning_rate.unwrap_or(0.001);
            let l2 = params.l2.unwrap_or(0.0001);
            let train_fraction = params.train_fraction.unwrap_or(0.6);
            let validation_fraction = params.validation_fraction.unwrap_or(0.2);
            let checkpoint_every = params.checkpoint_every.unwrap_or(0);
            check_int(epochs, "epochs", 1, 100_000)?;
            check_int(checkpoint_every, "checkpointEvery", 0, 1_000_000)?;
            check_finite(learning_rate, "learningRate", f64::MIN_POSITIVE, 1.0)?;
            check_finite(l2, "l2", 0.0, 1.0)?;
            check_finite(train_fraction, "trainFraction", 0.05, 0.9)?;
            check_finite(validation_fraction, "validationFraction", 0.05, 0.9)?;
            if train_fraction + validation_fraction >= 0.95 {
                return Err(bad(
                    "trainFraction + validationFraction must leave at least 5% holdout.",
                ));
            }
            let run_rel = format!(".run/supervised/runs/webui-{id}");
            let output = create_run_dir(&state.root, &run_rel)?;
            let mut args = vec![
                "train".into(),
                "--input".into(),
                dataset.display().to_string(),
                "--outdir".into(),
                output.display().to_string(),
                "--epochs".into(),
                epochs.to_string(),
                "--learning-rate".into(),
                learning_rate.to_string(),
                "--l2".into(),
                l2.to_string(),
                "--seed".into(),
                params.seed.unwrap_or(42).to_string(),
                "--device".into(),
                "cpu".into(),
                "--backend".into(),
                backend.into(),
                "--train-fraction".into(),
                train_fraction.to_string(),
                "--validation-fraction".into(),
                validation_fraction.to_string(),
                "--checkpoint-every".into(),
                checkpoint_every.to_string(),
            ];
            if let Some((path, _)) = &resume_policy {
                args.extend(["--resume-policy".into(), path.display().to_string()]);
            }
            Ok(PreparedLaunch {
                task: body.task,
                bin: "supervised",
                features: if backend == "candle" {
                    Some("backend-candle")
                } else {
                    None
                },
                args,
                dataset_path: Some(dataset_rel),
                train_dataset_path: None,
                validation_dataset_path: None,
                test_dataset_path: None,
                run_dir: run_rel,
                expected_dataset_path: None,
                resume_source_path: resume_policy.map(|(_, relative)| relative),
                single_file_mode: false,
                chronology_expected: false,
            })
        }
    }
}

fn normalize_choice(value: &str, choices: &[&str], label: &str) -> ApiResult<String> {
    let value = value.trim().to_ascii_lowercase();
    if !choices.contains(&value.as_str()) {
        return Err(bad(format!(
            "{label} must be one of {}.",
            choices.join(", ")
        )));
    }
    Ok(value)
}

fn safe_label(value: &str, label: &str) -> ApiResult<String> {
    let value = value.trim();
    if value.is_empty()
        || value.len() > 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b" ._-@".contains(&byte))
    {
        return Err(bad(format!(
            "{label} must contain 1 to 64 letters, digits, spaces, dots, dashes, or underscores."
        )));
    }
    Ok(value.to_string())
}

fn create_run_dir(root: &FsPath, relative: &str) -> ApiResult<PathBuf> {
    let parent_relative = FsPath::new(relative)
        .parent()
        .and_then(FsPath::to_str)
        .ok_or_else(internal)?;
    let parent = ensure_managed_dir(root, parent_relative, true).map_err(|_| internal())?;
    let name = FsPath::new(relative).file_name().ok_or_else(internal)?;
    let output = parent.join(name);
    fs::create_dir(&output).map_err(|_| conflict("Training run directory already exists."))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&output, fs::Permissions::from_mode(0o700)).map_err(|_| internal())?;
    }
    let canonical = fs::canonicalize(&output).map_err(|_| internal())?;
    let canonical_root = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    if !symlink_policy().is_trusted(&canonical_root, &canonical) {
        return Err(internal());
    }
    Ok(canonical)
}

async fn submit(
    State(state): State<TrainingState>,
    Json(body): Json<SubmitBody>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    ensure_initialized(&state).await?;
    let gate = reserve_job_gate().ok_or_else(|| {
        conflict("A strategy or training job is already active. Wait for it to finish or cancel it first.")
    })?;
    let id = new_id();
    let configuration = body.params.clone();
    let launch = prepare_launch(&state, body, &id)?;
    let jobs_root = ensure_managed_dir(&state.root, ".run/training-webui/jobs", true)
        .map_err(|_| internal())?;
    let job_dir = jobs_root.join(&id);
    fs::create_dir(&job_dir).map_err(|_| internal())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&job_dir, fs::Permissions::from_mode(0o700)).map_err(|_| internal())?;
    }
    let timestamp = now();
    let job = TrainingJob {
        id: id.clone(),
        task: launch.task,
        status: "queued".into(),
        created_at: timestamp.clone(),
        updated_at: timestamp,
        dataset_path: launch.dataset_path.clone(),
        train_dataset_path: launch.train_dataset_path.clone(),
        validation_dataset_path: launch.validation_dataset_path.clone(),
        test_dataset_path: launch.test_dataset_path.clone(),
        run_dir: Some(launch.run_dir.clone()),
        configuration,
        progress: Some(json!({"message":"Waiting for the local training process to start."})),
        logs: JobLogs {
            stdout: String::new(),
            stderr: String::new(),
        },
        result: None,
        error: None,
        cancelled: Arc::new(AtomicBool::new(false)),
        cancel_notify: Arc::new(Notify::new()),
        process_group_id: None,
        process_id: None,
    };
    persist_job(&jobs_root, &job).map_err(|_| internal())?;
    let shared = Arc::new(Mutex::new(job));
    state.jobs.lock().await.insert(id, shared.clone());
    let worker = tokio::spawn(run_job(state.clone(), shared.clone(), launch, gate));
    {
        let mut workers = state.workers.lock().await;
        workers.retain(|worker| !worker.is_finished());
        workers.push(worker);
    }
    let response = serde_json::to_value(&*shared.lock().await).map_err(|_| internal())?;
    Ok((StatusCode::ACCEPTED, Json(response)))
}

async fn job_status(
    State(state): State<TrainingState>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    ensure_initialized(&state).await?;
    if !valid_id(&id) {
        return Err(missing());
    }
    let job = state
        .jobs
        .lock()
        .await
        .get(&id)
        .cloned()
        .ok_or_else(missing)?;
    let mut guard = job.lock().await;
    refresh_progress(&mut guard);
    let _ = persist_job(&state.jobs_root, &guard);
    Ok(Json(serde_json::to_value(&*guard).map_err(|_| internal())?))
}

async fn cancel_job(
    State(state): State<TrainingState>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    ensure_initialized(&state).await?;
    if !valid_id(&id) {
        return Err(missing());
    }
    let job = state
        .jobs
        .lock()
        .await
        .get(&id)
        .cloned()
        .ok_or_else(missing)?;
    {
        let mut guard = job.lock().await;
        if guard.status == "queued" || guard.status == "running" {
            guard.cancelled.store(true, Ordering::SeqCst);
            guard.cancel_notify.notify_one();
            if guard.status == "queued" {
                guard.status = "cancelled".into();
                guard.error = Some("Training was cancelled before launch.".into());
                guard.updated_at = now();
            }
            refresh_progress(&mut guard);
            let _ = persist_job(&state.jobs_root, &guard);
        }
    }
    Ok(Json(
        serde_json::to_value(&*job.lock().await).map_err(|_| internal())?,
    ))
}

async fn run_job(
    state: TrainingState,
    job: Arc<Mutex<TrainingJob>>,
    launch: PreparedLaunch,
    _gate: ActiveGate,
) {
    {
        let mut guard = job.lock().await;
        if guard.cancelled.load(Ordering::SeqCst) {
            guard.status = "cancelled".into();
            guard.error = Some("Training was cancelled before launch.".into());
            guard.updated_at = now();
            let _ = persist_job(&state.jobs_root, &guard);
            return;
        }
        guard.status = "running".into();
        guard.progress = Some(json!({"message":"Starting the Rust training CLI."}));
        guard.updated_at = now();
        let _ = persist_job(&state.jobs_root, &guard);
    }
    let exit = run_cli(&state, &job, &launch).await;
    let (status, result, error) = match exit {
        Err(message) if message == "cancelled" => (
            "cancelled",
            None,
            Some("Training was cancelled.".to_string()),
        ),
        Err(message) if message == "cancelled-unverified" => (
            "cancelled",
            None,
            Some(
                "Training was cancelled, but cleanup of its descendant processes could not be verified.".to_string(),
            ),
        ),
        Err(message) => ("failed", None, Some(message)),
        Ok(code) if code != 0 => {
            let guard = job.lock().await;
            let detail = if guard.logs.stderr.trim().is_empty() {
                format!("Training CLI exited with status {code}.")
            } else {
                guard
                    .logs
                    .stderr
                    .chars()
                    .rev()
                    .take(1_800)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect::<String>()
            };
            ("failed", None, Some(detail))
        }
        Ok(_) => match collect_result(&state, &job, &launch).await {
            Ok(result) => ("complete", Some(result), None),
            Err(message) => ("failed", None, Some(message)),
        },
    };
    let mut guard = job.lock().await;
    guard.status = status.into();
    guard.result = result;
    guard.error = error.map(|message| message.chars().take(2_000).collect());
    guard.updated_at = now();
    guard.progress = Some(
        json!({"message": if status == "complete" { "Training completed." } else if status == "cancelled" { "Training cancelled." } else { "Training failed." }}),
    );
    let _ = persist_job(&state.jobs_root, &guard);
}

fn cargo_binary() -> String {
    std::env::var("CARGO_BIN")
        .or_else(|_| std::env::var("CARGO"))
        .unwrap_or_else(|_| "cargo".into())
}

async fn run_cli(
    state: &TrainingState,
    job: &Arc<Mutex<TrainingJob>>,
    launch: &PreparedLaunch,
) -> Result<i32, String> {
    if job.lock().await.cancelled.load(Ordering::SeqCst) {
        return Err("cancelled".into());
    }
    let job_id = job.lock().await.id.clone();
    let mut command = Command::new(cargo_binary());
    command
        .arg("run")
        .arg("--quiet")
        .arg("--manifest-path")
        .arg(state.root.join("Cargo.toml"));
    if state.root.join("Cargo.lock").is_file() {
        command.arg("--locked");
    }
    if let Some(features) = launch.features {
        command.arg("--features").arg(features);
    }
    command
        .arg("--bin")
        .arg(launch.bin)
        .arg("--")
        .args(&launch.args)
        .current_dir(&state.root)
        .env("CARGO_TERM_COLOR", "never")
        .env("RUST_LOG", "off")
        .env("MIDAS_TRAINING_JOB_ID", &job_id)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        use std::os::unix::process::CommandExt;
        command.as_std_mut().process_group(0);
    }
    let mut child = command
        .spawn()
        .map_err(|error| format!("Unable to start the Rust training CLI: {error}"))?;
    let process_id = child.id();
    if process_id.is_none() {
        let _ = child.kill().await;
        let _ = child.wait().await;
        return Err("Training process ID was unavailable after spawn.".into());
    }
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    let process_group_id = child.id();
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let process_group_id = None;
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    if process_group_id.is_none() {
        let _ = child.kill().await;
        let _ = child.wait().await;
        return Err("Training process group ID was unavailable after spawn.".into());
    }
    let persist_error = {
        let mut guard = job.lock().await;
        guard.process_group_id = process_group_id;
        guard.process_id = process_id;
        guard.updated_at = now();
        persist_job(&state.jobs_root, &guard)
            .err()
            .map(|error| error.to_string())
    };
    if let Some(error) = persist_error {
        // The Child handle still identifies the process we just started, and
        // process_group(0) made its PID the new PGID. This launch-failure path
        // may therefore clean that fresh group even if /proc has not exposed
        // the job marker yet; later cancel/recovery paths require the marker.
        let cleanup_verified = terminate_child(&mut child, process_group_id, &job_id, true).await;
        if cleanup_verified {
            let mut guard = job.lock().await;
            guard.process_group_id = None;
            guard.process_id = None;
            guard.updated_at = now();
        }
        return Err(if cleanup_verified {
            format!("Unable to persist the training process state: {error}")
        } else {
            format!(
                "Unable to persist the training process state: {error}; process-tree cleanup could not be verified."
            )
        });
    }
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Training process stdout is unavailable.".to_string())?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "Training process stderr is unavailable.".to_string())?;
    let stdout_task = tokio::spawn(read_child_log(
        stdout,
        job.clone(),
        false,
        state.jobs_root.clone(),
    ));
    let stderr_task = tokio::spawn(read_child_log(
        stderr,
        job.clone(),
        true,
        state.jobs_root.clone(),
    ));
    let notified = job.lock().await.cancel_notify.clone();
    let cancelled = job.lock().await.cancelled.clone();
    let notified = notified.notified();
    tokio::pin!(notified);
    let mut group_stopped = true;
    let wait_result = tokio::select! {
        result = child.wait() => result.map(|status| status.code().unwrap_or(1)).map_err(|error| error.to_string()),
        _ = &mut notified => {
            if cancelled.load(Ordering::SeqCst) {
                group_stopped = terminate_child(&mut child, process_group_id, &job_id, false).await;
                Err(if group_stopped { "cancelled" } else { "cancelled-unverified" }.to_string())
            } else {
                child.wait().await.map(|status| status.code().unwrap_or(1)).map_err(|error| error.to_string())
            }
        }
    };
    await_log_task(stdout_task).await;
    await_log_task(stderr_task).await;
    {
        let mut guard = job.lock().await;
        if group_stopped {
            guard.process_group_id = None;
            guard.process_id = None;
        }
        guard.updated_at = now();
        let _ = persist_job(&state.jobs_root, &guard);
    }
    wait_result
}

async fn await_log_task(mut task: JoinHandle<()>) {
    if timeout(Duration::from_secs(2), &mut task).await.is_err() {
        task.abort();
        let _ = task.await;
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
async fn terminate_child(
    child: &mut tokio::process::Child,
    process_group_id: Option<u32>,
    job_id: &str,
    allow_unmarked_group: bool,
) -> bool {
    let Some(process_group_id) = process_group_id else {
        let _ = child.kill().await;
        let _ = child.wait().await;
        return false;
    };
    if !allow_unmarked_group && !training_group_has_marker(process_group_id, job_id) {
        let _ = child.kill().await;
        let _ = child.wait().await;
        return !process_group_exists(process_group_id);
    }
    unsafe {
        libc::kill(-(process_group_id as i32), libc::SIGTERM);
    }
    let graceful_deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    while tokio::time::Instant::now() < graceful_deadline {
        let _ = timeout(Duration::from_millis(50), child.wait()).await;
        if !process_group_exists(process_group_id) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    if allow_unmarked_group || training_group_has_marker(process_group_id, job_id) {
        unsafe {
            libc::kill(-(process_group_id as i32), libc::SIGKILL);
        }
    }
    let _ = child.wait().await;
    let kill_deadline = tokio::time::Instant::now() + Duration::from_secs(1);
    while tokio::time::Instant::now() < kill_deadline {
        if !process_group_exists(process_group_id) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    !process_group_exists(process_group_id)
}

#[cfg(target_os = "windows")]
async fn terminate_child(
    child: &mut tokio::process::Child,
    _process_group_id: Option<u32>,
    _job_id: &str,
    _allow_unmarked_group: bool,
) -> bool {
    // Windows has no persisted PGID here. Prefer taskkill's explicit tree mode;
    // if it is unavailable, kill only the owned child and report uncertainty.
    if let Some(pid) = child.id() {
        let pid = pid.to_string();
        if tokio::process::Command::new("taskkill")
            .args(["/PID", &pid, "/T", "/F"])
            .status()
            .await
            .is_ok_and(|status| status.success())
        {
            let _ = child.wait().await;
            return true;
        }
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
    false
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
async fn terminate_child(
    child: &mut tokio::process::Child,
    _process_group_id: Option<u32>,
    _job_id: &str,
    _allow_unmarked_group: bool,
) -> bool {
    // This target has no process-group support wired into this module. Kill the
    // directly owned child and tell the caller descendant cleanup is unverified.
    let _ = child.kill().await;
    let _ = child.wait().await;
    false
}

#[cfg(all(not(unix), not(target_os = "windows")))]
async fn terminate_child(
    child: &mut tokio::process::Child,
    _process_group_id: Option<u32>,
    _job_id: &str,
    _allow_unmarked_group: bool,
) -> bool {
    // Best effort fallback for other targets: terminate only the owned child.
    let _ = child.kill().await;
    let _ = child.wait().await;
    false
}

async fn read_child_log<R>(
    mut reader: R,
    job: Arc<Mutex<TrainingJob>>,
    stderr: bool,
    jobs_root: PathBuf,
) where
    R: AsyncRead + Unpin,
{
    let mut buffer = [0_u8; 8 * 1024];
    loop {
        let count = match reader.read(&mut buffer).await {
            Ok(0) | Err(_) => break,
            Ok(count) => count,
        };
        let mut guard = job.lock().await;
        if stderr {
            append_bounded(&mut guard.logs.stderr, &buffer[..count]);
        } else {
            append_bounded(&mut guard.logs.stdout, &buffer[..count]);
        }
        refresh_progress(&mut guard);
        guard.updated_at = now();
        let _ = persist_job(&jobs_root, &guard);
    }
}

async fn collect_result(
    state: &TrainingState,
    job: &Arc<Mutex<TrainingJob>>,
    launch: &PreparedLaunch,
) -> Result<Value, String> {
    let run_dir = state.root.join(&launch.run_dir);
    let metadata = fs::symlink_metadata(&run_dir)
        .map_err(|_| "Training completed without its managed run directory.".to_string())?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err("Training run output is not a safe directory.".into());
    }
    let run_relative = launch.run_dir.clone();
    match launch.task {
        Task::SupervisedPrepare => {
            let relative = launch
                .expected_dataset_path
                .as_deref()
                .ok_or_else(|| "Prepared dataset output path is missing.".to_string())?;
            let path = no_symlink_components(&state.root, &state.root.join(relative))
                .map_err(|_| "Training did not produce a safe prepared dataset.".to_string())?;
            let metadata = open_regular_file(&path)
                .and_then(|file| file.metadata())
                .map_err(|_| "Training did not produce a prepared dataset.".to_string())?;
            if !metadata.is_file() || metadata.len() == 0 {
                return Err("Prepared dataset output is empty or not a regular file.".into());
            }
            let summary = parse_last_json_line(&job.lock().await.logs.stdout);
            Ok(json!({
                "task":"supervised-prepare",
                "datasetPath": relative,
                "runDir": run_relative,
                "datasetBytes": metadata.len(),
                "summary": summary,
            }))
        }
        Task::SupervisedTrain => {
            let verified = verify_supervised_run(&run_dir)?;
            let policy_path = root_relative(&state.root, &verified.policy)
                .ok_or_else(|| "Verified policy escaped the project.".to_string())?;
            let metrics_path = root_relative(&state.root, &verified.metrics)
                .ok_or_else(|| "Verified metrics escaped the project.".to_string())?;
            let manifest_path = root_relative(&state.root, &verified.manifest)
                .ok_or_else(|| "Verified manifest escaped the project.".to_string())?;
            Ok(json!({
                "task":"supervised-train",
                "runDir":run_relative,
                "policyPath":policy_path,
                "metricsPath":metrics_path,
                "completionPath":manifest_path,
                "metrics":verified.metrics_json,
                "resumeSource":launch.resume_source_path,
            }))
        }
        Task::Ga | Task::Rl => {
            let expected = if launch.task == Task::Ga {
                vec![
                    "best_overall_policy.portable.json",
                    "best_overall_policy.json",
                ]
            } else {
                vec![
                    "ppo_final.safetensors",
                    "ppo_final.pt",
                    "grpo_final.safetensors",
                    "grpo_final.pt",
                ]
            };
            let artifacts = expected
                .iter()
                .filter_map(|name| {
                    let path = run_dir.join(name);
                    let file = open_regular_file(&path).ok()?;
                    let meta = file.metadata().ok()?;
                    if !meta.is_file() || meta.len() > MAX_ARTIFACT_BYTES {
                        return None;
                    }
                    root_relative(&state.root, &path)
                })
                .collect::<Vec<_>>();
            if artifacts.is_empty() {
                return Err("Training exited successfully without a final policy artifact.".into());
            }
            let stack_path = run_dir.join("training_stack.json");
            let stack = read_regular_file(&stack_path, 256 * 1024)
                .ok()
                .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok());
            let stdout = job.lock().await.logs.stdout.clone();
            let chronology_verified = stdout.contains("chronological split confirmed");
            Ok(json!({
                "task": launch.task.as_str(),
                "runDir": run_relative,
                "artifacts": artifacts,
                "trainingStack": stack,
                "splitMode": if launch.single_file_mode { "single-file-smoke" } else { "separate-files" },
                "holdout": chronology_verified,
                "chronologyVerified": chronology_verified,
                "validationWarning": if launch.single_file_mode {
                    Some("Single-file smoke run: the same data was used for train, validation, and test; results are not out-of-sample.".to_string())
                } else if launch.chronology_expected && !chronology_verified {
                    Some("Separate files were used, but chronological timestamp separation was not confirmed by the trainer.".to_string())
                } else {
                    None
                },
            }))
        }
    }
}

fn parse_last_json_line(output: &str) -> Option<Value> {
    output
        .lines()
        .rev()
        .find_map(|line| serde_json::from_str::<Value>(line.trim()).ok())
}

#[cfg(all(test, unix))]
mod symlink_policy_tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn scratch(tag: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|value| value.as_nanos())
            .unwrap_or_default();
        let dir = std::env::temp_dir().join(format!(
            "midas-symlink-{tag}-{}-{nonce}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_link(target: &FsPath, link: &FsPath) {
        std::os::unix::fs::symlink(target, link).unwrap();
    }

    #[test]
    fn default_policy_rejects_symlinked_managed_dir() {
        let base = scratch("default");
        let root = base.join("root");
        let external = base.join("external");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&external).unwrap();
        let root = fs::canonicalize(&root).unwrap();
        make_link(&external, &root.join(".run"));

        let policy = SymlinkPolicy {
            allow: false,
            trusted_roots: vec![external],
        };
        assert!(ensure_managed_dir_with(&root, ".run/jobs", false, &policy).is_err());
        assert!(no_symlink_components_with(&root, &root.join(".run/jobs"), &policy).is_err());
    }

    #[test]
    fn enabled_policy_allows_symlink_into_trusted_root() {
        let base = scratch("trusted");
        let root = base.join("root");
        let external = base.join("external");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&external).unwrap();
        let root = fs::canonicalize(&root).unwrap();
        let external = fs::canonicalize(&external).unwrap();
        make_link(&external, &root.join(".run"));

        let policy = SymlinkPolicy {
            allow: true,
            trusted_roots: vec![external.clone()],
        };
        let resolved = ensure_managed_dir_with(&root, ".run/jobs", false, &policy).unwrap();
        assert_eq!(resolved, root.join(".run/jobs"));
        assert!(external.join("jobs").is_dir());

        let file = root.join(".run/jobs/run.json");
        fs::write(&file, b"{}").unwrap();
        let checked = no_symlink_components_with(&root, &file, &policy).unwrap();
        assert_eq!(checked, file);
        assert!(external.join("jobs/run.json").is_file());
    }

    #[test]
    fn enabled_policy_still_rejects_symlink_outside_trusted_roots() {
        let base = scratch("outside");
        let root = base.join("root");
        let trusted = base.join("trusted");
        let outside = base.join("outside");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&trusted).unwrap();
        fs::create_dir_all(&outside).unwrap();
        let root = fs::canonicalize(&root).unwrap();
        let trusted = fs::canonicalize(&trusted).unwrap();
        make_link(&outside, &root.join(".run"));

        let policy = SymlinkPolicy {
            allow: true,
            trusted_roots: vec![trusted],
        };
        assert!(ensure_managed_dir_with(&root, ".run/jobs", false, &policy).is_err());
        assert!(no_symlink_components_with(&root, &root.join(".run/jobs"), &policy).is_err());
    }
}
