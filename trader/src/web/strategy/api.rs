//! Local strategy API backed by the trader's existing replay CLI.
//!
//! The web UI remains the reference implementation for result, heatmap and
//! candidate artifact shaping. This module implements native spec discovery,
//! validation and replay job lifecycle without accepting caller supplied paths
//! or CLI arguments.
use super::jobs::{reserve_job_gate, run_job};
use super::persistence::ensure_initialized;
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    path::{Component, Path as FsPath, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::{
    fs,
    sync::{Mutex, Notify},
};

const MAX_BODY: usize = 32 * 1024;
const MAX_SPEC: u64 = 2_000_000;
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
pub(in crate::web) struct ApiState {
    pub(in crate::web) trader_dir: PathBuf,
    pub(in crate::web) specs_root: PathBuf,
    pub(in crate::web) jobs_root: PathBuf,
    pub(in crate::web) jobs: Arc<Mutex<HashMap<String, Arc<Mutex<Job>>>>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(in crate::web) struct Job {
    pub(in crate::web) id: String,
    pub(in crate::web) operation: String,
    #[serde(rename = "sweepId")]
    pub(in crate::web) sweep_id: String,
    pub(in crate::web) status: String,
    #[serde(rename = "createdAt")]
    pub(in crate::web) created_at: String,
    #[serde(rename = "updatedAt")]
    pub(in crate::web) updated_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in crate::web) progress: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in crate::web) result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in crate::web) error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in crate::web) metric: Option<String>,
    #[serde(skip)]
    pub(in crate::web) spec_path: PathBuf,
    #[serde(skip)]
    pub(in crate::web) output_dir: PathBuf,
    #[serde(skip)]
    pub(in crate::web) cancelled: Arc<AtomicBool>,
    #[serde(skip)]
    pub(in crate::web) cancel_notify: Arc<Notify>,
    #[serde(skip)]
    pub(in crate::web) source_job_id: Option<String>,
}

#[derive(Debug)]
pub(in crate::web) struct ApiError(StatusCode, String);
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"error": self.1}))).into_response()
    }
}
pub(in crate::web) type ApiResult<T> = Result<T, ApiError>;
pub(in crate::web) fn bad(message: impl Into<String>) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, message.into())
}
pub(in crate::web) fn missing(message: impl Into<String>) -> ApiError {
    ApiError(StatusCode::NOT_FOUND, message.into())
}
pub(in crate::web) fn conflict(message: impl Into<String>) -> ApiError {
    ApiError(StatusCode::CONFLICT, message.into())
}
pub(super) fn internal() -> ApiError {
    ApiError(
        StatusCode::INTERNAL_SERVER_ERROR,
        "Unexpected local strategy API error.".into(),
    )
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SweepInfo {
    id: String,
    name: String,
    #[serde(rename = "sweepId")]
    sweep_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    dataset_view_id: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SubmitBody {
    operation: String,
    #[serde(rename = "sweepId")]
    sweep_id: String,
    #[serde(rename = "luaSource")]
    lua_source: Option<String>,
    #[serde(rename = "sourceJobId")]
    source_job_id: Option<String>,
    pub(super) metric: Option<String>,
}

/// Return a router mounted at the same paths as the SvelteKit strategy API.
pub(in crate::web) fn api_state() -> ApiState {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let trader_dir = if let Some(path) = std::env::var_os("MIDAS_TRADER_DIR") {
        PathBuf::from(path)
    } else if cwd.join("trader/Cargo.toml").is_file() {
        cwd.join("trader")
    } else if cwd.join("Cargo.toml").is_file() {
        cwd.clone()
    } else if cwd.join("../trader/Cargo.toml").is_file() {
        cwd.join("../trader")
    } else {
        cwd
    };
    let specs_root = trader_dir.join(".run");
    let jobs_root = specs_root.join("webui-strategy-jobs");
    ApiState {
        trader_dir,
        specs_root,
        jobs_root,
        jobs: Arc::new(Mutex::new(HashMap::new())),
    }
}
pub(in crate::web) fn router() -> Router {
    let state = api_state();
    Router::new()
        .route("/api/strategy", get(catalog).post(submit))
        .route("/api/strategy/lua", post(submit_lua))
        .route(
            "/api/strategy/jobs/{id}",
            get(job_status).delete(cancel_job),
        )
        .merge(super::super::strategy_artifacts::router(state.clone()))
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .with_state(state)
}

pub(super) fn valid_id(id: &str) -> bool {
    id.len() == 36
        && id.bytes().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => b == b'-',
            _ => b.is_ascii_hexdigit(),
        })
}
pub(super) fn now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    // RFC3339 UTC without a date dependency; chrono is already a trader dependency.
    chrono::DateTime::<chrono::Utc>::from_timestamp(secs as i64, 0)
        .unwrap_or_default()
        .to_rfc3339()
}
pub(super) fn new_id() -> String {
    let n = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!(
        "{:08x}-{:04x}-4{:03x}-a{:03x}-{:012x}",
        t as u32,
        (t >> 32) as u16,
        (t >> 48) as u16 & 0xfff,
        n as u16 & 0xfff,
        (t as u64 ^ n) & 0xffffffffffff
    )
}
fn encode_id(path: &str) -> String {
    base64::Engine::encode(
        &base64::engine::general_purpose::URL_SAFE_NO_PAD,
        path.as_bytes(),
    )
}
fn decode_id(id: &str) -> ApiResult<String> {
    if id.len() > 2048 {
        return Err(bad("sweepId is required."));
    }
    let bytes = base64::Engine::decode(&base64::engine::general_purpose::URL_SAFE_NO_PAD, id)
        .map_err(|_| bad("Unknown sweepId."))?;
    if base64::Engine::encode(&base64::engine::general_purpose::URL_SAFE_NO_PAD, &bytes) != id {
        return Err(bad("Unknown sweepId."));
    }
    let value = String::from_utf8(bytes).map_err(|_| bad("Unknown sweepId."))?;
    let path = FsPath::new(&value);
    if value.contains('\0')
        || path.is_absolute()
        || path
            .components()
            .any(|c| !matches!(c, Component::Normal(_)))
    {
        return Err(bad("Unknown sweepId."));
    }
    Ok(value)
}
pub(super) fn under(root: &FsPath, path: &FsPath) -> bool {
    path.strip_prefix(root).is_ok()
}
async fn spec_by_id(state: &ApiState, id: &str) -> ApiResult<(PathBuf, Value)> {
    let relative = decode_id(id)?;
    let path = state.specs_root.join(relative);
    if !under(&state.specs_root, &path)
        || path.extension().and_then(|e| e.to_str()) != Some("json")
        || !path
            .strip_prefix(&state.specs_root)
            .unwrap_or(&path)
            .components()
            .any(|c| c.as_os_str() == "specs")
    {
        return Err(bad("Unknown sweepId."));
    }
    let canonical_root = fs::canonicalize(&state.specs_root)
        .await
        .map_err(|_| internal())?;
    let canonical = fs::canonicalize(&path)
        .await
        .map_err(|_| missing("Sweep spec no longer exists."))?;
    if !under(&canonical_root, &canonical) {
        return Err(bad("Unknown sweepId."));
    }
    let meta = fs::metadata(&canonical).await.map_err(|_| internal())?;
    if !meta.is_file() || meta.len() > MAX_SPEC {
        return Err(bad("Sweep spec is too large or invalid."));
    }
    let value: Value = serde_json::from_slice(&fs::read(&canonical).await.map_err(|_| internal())?)
        .map_err(|_| bad("Sweep spec is not valid JSON."))?;
    if value.get("sweep_id").and_then(Value::as_str).is_none()
        || value.get("name").and_then(Value::as_str).is_none()
        || value.get("base_dataset_view").is_none()
    {
        return Err(bad("Sweep spec is not a supported native replay spec."));
    }
    Ok((canonical, value))
}

async fn catalog(State(state): State<ApiState>) -> ApiResult<Json<Value>> {
    ensure_initialized(&state).await?;
    let mut sweeps = Vec::new();
    let mut stack = vec![state.specs_root.clone()];
    while let Some(dir) = stack.pop() {
        let Ok(mut entries) = fs::read_dir(&dir).await else {
            continue;
        };
        while let Ok(Some(entry)) = entries.next_entry().await {
            let Ok(kind) = entry.file_type().await else {
                continue;
            };
            if kind.is_symlink() {
                continue;
            }
            let path = entry.path();
            if kind.is_dir() {
                if [
                    "runs",
                    "cache",
                    "outputs",
                    "results",
                    "node_modules",
                    "target",
                ]
                .contains(&entry.file_name().to_string_lossy().as_ref())
                    || entry.file_name().to_string_lossy().ends_with("-output")
                {
                    continue;
                }
                stack.push(path);
                continue;
            }
            if !kind.is_file()
                || path.extension().and_then(|s| s.to_str()) != Some("json")
                || path.file_name().and_then(|s| s.to_str()) == Some("sweep.json")
            {
                continue;
            }
            let Ok(rel) = path.strip_prefix(&state.specs_root) else {
                continue;
            };
            if !rel.components().any(|c| c.as_os_str() == "specs") {
                continue;
            }
            let Ok(meta) = fs::metadata(&path).await else {
                continue;
            };
            if meta.len() > MAX_SPEC {
                continue;
            }
            let Ok(value) = fs::read(&path).await else {
                continue;
            };
            let Ok(doc) = serde_json::from_slice::<Value>(&value) else {
                continue;
            };
            let (Some(sweep_id), Some(name)) = (
                doc.get("sweep_id").and_then(Value::as_str),
                doc.get("name").and_then(Value::as_str),
            ) else {
                continue;
            };
            let Some(dataset) = doc.pointer("/base_dataset_view/id").and_then(Value::as_str) else {
                continue;
            };
            sweeps.push(SweepInfo {
                id: encode_id(&rel.to_string_lossy()),
                name: name.into(),
                sweep_id: sweep_id.into(),
                dataset_view_id: Some(dataset.into()),
            });
        }
    }
    sweeps.sort_by(|a, b| a.sweep_id.cmp(&b.sweep_id));
    // Serialize job snapshots outside the shared map's lock.
    let jobs = state.jobs.lock().await;
    let mut snapshots = Vec::with_capacity(jobs.len());
    for job in jobs.values() {
        snapshots.push(serde_json::to_value(&*job.lock().await).unwrap_or(Value::Null));
    }
    drop(jobs);
    Ok(Json(json!({"sweeps": sweeps, "jobs": snapshots})))
}

fn json_rejection(error: axum::extract::rejection::JsonRejection) -> ApiError {
    if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
        ApiError(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Strategy request body is too large.".into(),
        )
    } else {
        bad("Request body must be JSON.")
    }
}

async fn submit(
    State(state): State<ApiState>,
    body: Result<Json<SubmitBody>, axum::extract::rejection::JsonRejection>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    submit_inner(state, body.map_err(json_rejection)?.0, false).await
}
async fn submit_lua(
    State(state): State<ApiState>,
    body: Result<Json<SubmitBody>, axum::extract::rejection::JsonRejection>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    submit_inner(state, body.map_err(json_rejection)?.0, true).await
}
async fn submit_inner(
    state: ApiState,
    body: SubmitBody,
    lua_only: bool,
) -> ApiResult<(StatusCode, Json<Value>)> {
    ensure_initialized(&state).await?;
    if !["validate", "run", "rank", "lua-validate", "lua-run"].contains(&body.operation.as_str())
        || (lua_only != body.operation.starts_with("lua-"))
    {
        return Err(bad(if lua_only {
            "Lua prototype operation must be lua-validate or lua-run."
        } else {
            "Unsupported strategy operation."
        }));
    }
    if !lua_only && body.lua_source.is_some() {
        return Err(bad(
            "luaSource is only accepted for Lua prototype operations.",
        ));
    }
    if lua_only && (body.source_job_id.is_some() || body.metric.is_some()) {
        return Err(bad("Unsupported Lua prototype request field."));
    }
    if let Some(source) = &body.lua_source {
        if source.trim().is_empty() {
            return Err(bad("luaSource must contain Lua source text."));
        }
        if source.len() > 12 * 1024 {
            return Err(ApiError(
                StatusCode::PAYLOAD_TOO_LARGE,
                "Lua source is limited to 12 KiB.".into(),
            ));
        }
    } else if body.operation.starts_with("lua-") {
        return Err(bad("luaSource must contain Lua source text."));
    }
    let (_source_path, mut spec) = spec_by_id(&state, &body.sweep_id).await?;
    if body.operation == "rank" {
        let source_id = body
            .source_job_id
            .as_deref()
            .filter(|id| valid_id(id))
            .ok_or_else(|| bad("rank requires a completed sourceJobId."))?;
        let source = state
            .jobs
            .lock()
            .await
            .get(source_id)
            .cloned()
            .ok_or_else(|| conflict("Ranking requires a completed replay job from this web UI."))?;
        let source = source.lock().await;
        if source.operation != "run" || source.status != "complete" {
            return Err(conflict(
                "Ranking requires a completed replay job from this web UI.",
            ));
        }
        if spec.get("sweep_id").and_then(Value::as_str) != Some(source.sweep_id.as_str()) {
            return Err(bad("sourceJobId does not belong to this sweep."));
        }
        if ![
            "robustness",
            "net-pnl",
            "gross-pnl",
            "fees",
            "max-drawdown",
            "required-account-size",
            "return-required",
            "profit-factor",
            "win-rate",
            "trade-count",
            "average-trade",
            "average-giveback",
            "largest-giveback",
            "mfe-capture",
        ]
        .contains(&body.metric.as_deref().unwrap_or(""))
        {
            return Err(bad("Unsupported ranking metric."));
        }
    }
    let _gate = reserve_job_gate().ok_or_else(|| conflict("A strategy job is already active."))?;
    let existing: Vec<_> = state.jobs.lock().await.values().cloned().collect();
    for existing in existing {
        if matches!(existing.lock().await.status.as_str(), "queued" | "running") {
            return Err(conflict("A strategy job is already active."));
        }
    }
    let id = new_id();
    let dir = state.jobs_root.join(&id);
    let mut job_dir = fs::DirBuilder::new();
    #[cfg(unix)]
    job_dir.mode(0o700);
    job_dir.create(&dir).await.map_err(|_| internal())?;
    let output_dir = if body.operation == "rank" {
        let source_id = body.source_job_id.as_deref().expect("validated above");
        let source = state
            .jobs
            .lock()
            .await
            .get(source_id)
            .cloned()
            .ok_or_else(|| conflict("Ranking source job disappeared."))?;
        source.lock().await.output_dir.clone()
    } else {
        dir.join("output")
    };
    fs::create_dir_all(&output_dir)
        .await
        .map_err(|_| internal())?;
    if body.operation == "rank" {
        fs::create_dir(output_dir.join(&id))
            .await
            .map_err(|_| internal())?;
    }
    if let Some(source) = body.lua_source {
        if let Err(message) = configure_lua_spec(&mut spec, &output_dir, &source) {
            return Err(bad(message));
        }
    } else if body.operation != "rank" {
        spec["output_dir"] = json!(output_dir);
    }
    let spec_path = dir.join("sweep.json");
    super::persistence::write_private_new(
        &spec_path,
        &serde_json::to_vec_pretty(&spec).map_err(|_| internal())?,
    )
    .await
    .map_err(|_| internal())?;
    let now = now();
    let job = Job {
        id: id.clone(),
        operation: body.operation.clone(),
        sweep_id: spec
            .get("sweep_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .into(),
        status: "queued".into(),
        created_at: now.clone(),
        updated_at: now,
        progress: None,
        result: None,
        error: None,
        metric: body.metric.clone(),
        spec_path,
        output_dir,
        cancelled: Arc::new(AtomicBool::new(false)),
        cancel_notify: Arc::new(Notify::new()),
        source_job_id: body.source_job_id.clone(),
    };
    let job = job;
    super::persistence::persist(&state.jobs_root, &job)
        .await
        .map_err(|_| internal())?;
    let shared = Arc::new(Mutex::new(job));
    state.jobs.lock().await.insert(id, shared.clone());
    tokio::spawn(run_job(state.clone(), shared.clone(), _gate));
    let response = {
        let j = shared.lock().await;
        serde_json::to_value(&*j).map_err(|_| internal())?
    };
    Ok((StatusCode::ACCEPTED, Json(response)))
}

fn configure_lua_spec(
    spec: &mut Value,
    output_dir: &FsPath,
    source: &str,
) -> Result<(), &'static str> {
    if !spec
        .get("base_strategy")
        .and_then(Value::as_object)
        .is_some()
    {
        return Err("Selected sweep has no supported base strategy.");
    }
    let name = spec
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("Replay sweep")
        .chars()
        .take(100)
        .collect::<String>();
    spec["name"] = json!(format!("{name} — Lua prototype"));
    spec["output_dir"] = json!(output_dir);
    spec["execution_mode"] = json!("isolated_services");
    spec["parameters"] = json!([]);
    spec["constraints"] = json!([]);
    spec["max_runs"] = json!(1);
    spec["parallelism"] = json!(1);
    let formats = spec
        .get("output_formats")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut formats: Vec<Value> = formats;
    if !formats.iter().any(|f| f.as_str() == Some("json_summary")) {
        formats.push(json!("json_summary"));
    }
    spec["output_formats"] = Value::Array(formats);
    let base = spec
        .get_mut("base_strategy")
        .and_then(Value::as_object_mut)
        .ok_or("Selected sweep has no supported base strategy.")?;
    base.insert("kind".into(), json!("Lua"));
    base.insert("native_signal_timing".into(), json!("ClosedBar"));
    let mut lua = base
        .get("lua")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    lua.insert("schema_version".into(), json!(1));
    lua.insert("source".into(), json!(source));
    lua.insert("memory_limit_bytes".into(), json!(8 * 1024 * 1024));
    lua.insert("instruction_limit".into(), json!(100_000));
    base.insert("lua".into(), Value::Object(lua));
    Ok(())
}

async fn job_status(
    State(state): State<ApiState>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    ensure_initialized(&state).await?;
    let job = state
        .jobs
        .lock()
        .await
        .get(&id)
        .cloned()
        .ok_or_else(|| missing("Strategy job not found."))?;
    let mut j = job.lock().await;
    if j.status == "running" {
        if let Ok(b) = fs::read(j.output_dir.join("sweep-status.json")).await {
            j.progress = serde_json::from_slice(&b).ok();
        }
    }
    Ok(Json(serde_json::to_value(&*j).map_err(|_| internal())?))
}
async fn cancel_job(
    State(state): State<ApiState>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    ensure_initialized(&state).await?;
    let job = state
        .jobs
        .lock()
        .await
        .get(&id)
        .cloned()
        .ok_or_else(|| missing("Strategy job not found."))?;
    {
        let mut j = job.lock().await;
        if j.status == "queued" || j.status == "running" {
            j.cancelled.store(true, Ordering::SeqCst);
            j.cancel_notify.notify_one();
            if j.status == "queued" {
                j.status = "cancelled".into();
                j.updated_at = now();
            }
        }
    }
    super::persistence::persist_locked(&state.jobs_root, &job)
        .await
        .map_err(|_| internal())?;
    Ok(Json(
        serde_json::to_value(&*job.lock().await).map_err(|_| internal())?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lua_sweep_preserves_formats_and_base_lua_options() {
        let mut spec = json!({"name":"Base","output_formats":["csv"],"base_strategy":{"kind":"EMA","lua":{"custom":"retained"}}});
        configure_lua_spec(&mut spec, FsPath::new("/tmp/out"), "return 1").unwrap();
        assert_eq!(spec["output_formats"], json!(["csv", "json_summary"]));
        assert_eq!(spec["base_strategy"]["lua"]["custom"], json!("retained"));
        assert_eq!(spec["base_strategy"]["lua"]["source"], json!("return 1"));
        assert_eq!(spec["execution_mode"], json!("isolated_services"));
    }
    #[tokio::test]
    async fn lua_summary_requires_exact_single_run_counts() {
        let dir = std::env::temp_dir().join(format!("midas-lua-summary-{}", new_id()));
        fs::create_dir_all(&dir).await.unwrap();
        fs::write(dir.join("result.json"), b"{}").await.unwrap();
        let valid = json!({"runs":[{"status":"completed","result_path":"result.json"}],"run_count":1,"completed_count":1,"failed_count":0,"skipped_count":0});
        fs::write(
            dir.join("sweep-summary.json"),
            serde_json::to_vec(&valid).unwrap(),
        )
        .await
        .unwrap();
        assert!(super::super::jobs::validate_lua_summary(&dir).await.is_ok());
        let invalid = json!({"runs":[{"status":"completed","result_path":"result.json"}],"run_count":1,"completed_count":1,"failed_count":1,"skipped_count":0});
        fs::write(
            dir.join("sweep-summary.json"),
            serde_json::to_vec(&invalid).unwrap(),
        )
        .await
        .unwrap();
        assert!(
            super::super::jobs::validate_lua_summary(&dir)
                .await
                .unwrap_err()
                .contains("inconsistent run counts")
        );
        fs::remove_dir_all(dir).await.unwrap();
    }
    #[tokio::test]
    async fn recovers_legacy_validation_job_without_output_directory() {
        let root = std::env::temp_dir().join(format!("midas-web-recovery-{}", new_id()));
        let jobs_root = root.join("webui-strategy-jobs");
        let id = "12345678-1234-4234-a234-123456789abc";
        let dir = jobs_root.join(id);
        fs::create_dir_all(&dir).await.unwrap();
        let spec_path = dir.join("sweep.json");
        fs::write(&spec_path, b"{}").await.unwrap();
        let record = json!({"id":id,"operation":"validate","sweepId":"sweep","status":"complete","createdAt":"2026-01-01T00:00:00Z","updatedAt":"2026-01-01T00:00:00Z","specPath":spec_path,"outputDir":dir.join("output")});
        fs::write(dir.join("job.json"), serde_json::to_vec(&record).unwrap())
            .await
            .unwrap();
        let state = ApiState {
            trader_dir: root.clone(),
            specs_root: root.clone(),
            jobs_root,
            jobs: Arc::new(Mutex::new(HashMap::new())),
        };
        ensure_initialized(&state).await.unwrap();
        assert!(state.jobs.lock().await.contains_key(id));
        fs::remove_dir_all(root).await.unwrap();
    }
    #[test]
    fn sweep_ids_reject_noncanonical_or_traversal_paths() {
        let valid = encode_id("specs/base.json");
        assert_eq!(decode_id(&valid).unwrap(), "specs/base.json");
        assert!(decode_id(&encode_id("specs/../secret.json")).is_err());
        assert!(decode_id(&format!("{valid}=")).is_err());
    }
}
