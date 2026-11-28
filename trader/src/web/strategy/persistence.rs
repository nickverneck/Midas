use super::api::{ApiResult, ApiState, Job, internal, new_id, now, under, valid_id};
use serde::{Deserialize, Serialize};
use std::{
    path::{Path as FsPath, PathBuf},
    sync::{Arc, atomic::AtomicBool},
};
use tokio::{
    fs,
    sync::{Mutex, Notify},
};

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PersistedJob {
    #[serde(flatten)]
    job: Job,
    spec_path: PathBuf,
    output_dir: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_job_id: Option<String>,
}

pub(in crate::web) async fn ensure_initialized(state: &ApiState) -> ApiResult<()> {
    fs::create_dir_all(&state.jobs_root)
        .await
        .map_err(|_| internal())?;
    let mut jobs = state.jobs.lock().await;
    if !jobs.is_empty() {
        return Ok(());
    }
    let mut entries = fs::read_dir(&state.jobs_root)
        .await
        .map_err(|_| internal())?;
    while let Some(entry) = entries.next_entry().await.map_err(|_| internal())? {
        if !entry.file_type().await.map(|f| f.is_dir()).unwrap_or(false) {
            continue;
        }
        let id = entry.file_name().to_string_lossy().into_owned();
        if !valid_id(&id) {
            continue;
        }
        let path = entry.path();
        let Ok(data) = fs::read(path.join("job.json")).await else {
            continue;
        };
        let Ok(saved) = serde_json::from_slice::<PersistedJob>(&data) else {
            continue;
        };
        let mut job = saved.job;
        if job.id != id {
            continue;
        }
        let Ok(canonical_root) = fs::canonicalize(&state.jobs_root).await else {
            continue;
        };
        let Ok(canonical_spec) = fs::canonicalize(&saved.spec_path).await else {
            continue;
        };
        let canonical_output = match fs::canonicalize(&saved.output_dir).await {
            Ok(output)
                if fs::metadata(&output)
                    .await
                    .map(|m| m.is_dir())
                    .unwrap_or(false) =>
            {
                output
            }
            Err(_) if saved.output_dir == path.join("output") => {
                let Ok(parent) = fs::canonicalize(&path).await else {
                    continue;
                };
                parent.join("output")
            }
            _ => continue,
        };
        if !under(&canonical_root, &canonical_spec)
            || !under(&canonical_root, &canonical_output)
            || !fs::metadata(&canonical_spec)
                .await
                .map(|m| m.is_file())
                .unwrap_or(false)
        {
            continue;
        }
        job.spec_path = canonical_spec;
        job.output_dir = canonical_output;
        job.source_job_id = saved.source_job_id;
        job.cancelled = Arc::new(AtomicBool::new(false));
        job.cancel_notify = Arc::new(Notify::new());
        if job.status == "running" || job.status == "queued" {
            job.status = "failed".into();
            job.error = Some("The web server restarted before this job completed.".into());
            job.updated_at = now();
            let _ = persist(&state.jobs_root, &job).await;
        }
        jobs.insert(id, Arc::new(Mutex::new(job)));
    }
    Ok(())
}

pub(super) async fn write_private_new(path: &FsPath, bytes: &[u8]) -> std::io::Result<()> {
    use tokio::io::AsyncWriteExt;
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    options.mode(0o600);
    let mut file = options.open(path).await?;
    file.write_all(bytes).await?;
    file.flush().await
}
pub(super) async fn persist(root: &FsPath, job: &Job) -> std::io::Result<()> {
    let dir = root.join(&job.id);
    let record = PersistedJob {
        job: job.clone(),
        spec_path: job.spec_path.clone(),
        output_dir: job.output_dir.clone(),
        source_job_id: job.source_job_id.clone(),
    };
    let temp = dir.join(format!(".job-{}.tmp", new_id()));
    let bytes = serde_json::to_vec_pretty(&record).map_err(std::io::Error::other)?;
    write_private_new(&temp, &bytes).await?;
    if let Err(error) = fs::rename(&temp, dir.join("job.json")).await {
        let _ = fs::remove_file(temp).await;
        return Err(error);
    }
    Ok(())
}
pub(super) async fn persist_locked(root: &FsPath, job: &Arc<Mutex<Job>>) -> std::io::Result<()> {
    let j = job.lock().await;
    persist(root, &j).await
}
