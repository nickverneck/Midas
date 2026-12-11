use super::*;
use anyhow::{Context, Result, bail};
use polars::prelude::{DataFrame, DataType, ParquetReader};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[cfg(feature = "backend-candle")]
use candle_core::{DType, Device, Tensor};
#[cfg(feature = "backend-candle")]
use candle_nn::{Module, VarBuilder, VarMap, linear, loss};

#[cfg(feature = "backend-burn")]
use burn::backend::Autodiff;
#[cfg(feature = "backend-burn")]
use burn::module::Param;
#[cfg(feature = "backend-burn")]
use burn::nn::loss::CrossEntropyLossConfig;
#[cfg(feature = "backend-burn")]
use burn::nn::{Linear, LinearConfig};
#[cfg(feature = "backend-burn")]
use burn::optim::GradientsParams;
#[cfg(feature = "backend-burn")]
use burn::tensor::backend::AutodiffBackend;
#[cfg(feature = "backend-burn")]
use burn::tensor::{Int, Tensor as BurnTensor, TensorData};
#[cfg(feature = "backend-burn-cuda")]
use burn_cuda::{Cuda, CudaDevice};
#[cfg(feature = "backend-burn-mlx")]
use burn_mlx::{Mlx, MlxDevice};
#[cfg(feature = "backend-burn")]
use burn_ndarray::{NdArray, NdArrayDevice};

const POLICY_SCHEMA: &str = "supervised-policy-v2";
const LEGACY_POLICY_SCHEMA: &str = "supervised-policy-v1";
const SPLIT_PROVENANCE_SCHEMA: &str = "session-split-v1";
const RUN_COMPLETION_SCHEMA: &str = "supervised-training-completion-v1";
const RUN_COMPLETION_FILE: &str = "run.complete.json";
const ADAMW_BETA1: f64 = 0.9;
const ADAMW_BETA2: f64 = 0.999;
const ADAMW_EPSILON: f64 = 1e-8;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum TrainingObjective {
    #[default]
    CrossEntropy,
    PnlWeightedCrossEntropy,
    RegretWeightedCrossEntropy,
    ExpectedUtility,
    HuberRegression,
    MultiTaskHuber,
    QuantileRegression,
}

impl TrainingObjective {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "cross-entropy" => Ok(Self::CrossEntropy),
            "pnl-weighted-ce" => Ok(Self::PnlWeightedCrossEntropy),
            "regret-weighted-ce" => Ok(Self::RegretWeightedCrossEntropy),
            "expected-utility" => Ok(Self::ExpectedUtility),
            "huber-regression" => Ok(Self::HuberRegression),
            "multi-task-huber" => Ok(Self::MultiTaskHuber),
            "quantile-regression" => Ok(Self::QuantileRegression),
            other => bail!("unsupported training objective `{other}`"),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::CrossEntropy => "cross-entropy",
            Self::PnlWeightedCrossEntropy => "pnl-weighted-ce",
            Self::RegretWeightedCrossEntropy => "regret-weighted-ce",
            Self::ExpectedUtility => "expected-utility",
            Self::HuberRegression => "huber-regression",
            Self::MultiTaskHuber => "multi-task-huber",
            Self::QuantileRegression => "quantile-regression",
        }
    }

    fn trains_value_head(self) -> bool {
        matches!(
            self,
            Self::HuberRegression | Self::MultiTaskHuber | Self::QuantileRegression
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct EconomicHeadArtifact {
    outputs: usize,
    input_count: usize,
    includes_portfolio_position: bool,
    weights: Vec<f64>,
    quantiles: Vec<f64>,
}

static ARTIFACT_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
struct TrainingRow {
    market_id: String,
    session_id: String,
    timestamp_ns: i64,
    row_idx: usize,
    entry_row_idx: usize,
    raw_direction: i8,
    label_action: i8,
    oracle_position_before: i8,
    oracle_action_values: [f64; 3],
    decision_price: f64,
    interval_end_price: f64,
    interval_end_row_idx: usize,
    terminal_event: bool,
    contract_multiplier: f64,
    round_trip_cost: f64,
    economic_context: EconomicBarContext,
    features: Vec<f64>,
}

#[derive(Debug, Clone, Copy, Default)]
struct EconomicBarContext {
    atr_price: f64,
    atr_ratio_14_50: f64,
    atr_ratio_slope_3: f64,
    atr_ratio_acceleration: f64,
    atr_ratio_cross_direction: i8,
    atr_expansion_bars: usize,
    atr_compression_bars: usize,
    atr_percentile_100: f64,
    atr_percentile_500: f64,
    adx_14: f64,
    efficiency_ratio_14: f64,
}

#[derive(Debug, Clone)]
struct TrainingDataset {
    feature_names: Vec<String>,
    config: SupervisedConfig,
    rows: Vec<TrainingRow>,
    source_bars: SupervisedBars,
    raw_trades: Option<super::RawTradeData>,
    raw_trade_bar_end_indices: Option<Vec<usize>>,
    tick_size: Option<f64>,
    source_count: usize,
    source_hash: String,
    dataset_fingerprint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct MirrorAugmentationSummary {
    mode: String,
    requested_mirror_fraction: f64,
    reference_price: Option<f64>,
    original_training_rows: usize,
    mirrored_training_rows: usize,
    training_samples_per_epoch: usize,
    equal_compute_budget: bool,
    #[serde(default = "default_training_data_fraction")]
    training_data_fraction: f64,
    #[serde(default)]
    training_session_count: usize,
    symmetry_weight: f64,
    symmetry_loss: String,
    symmetry_pairs_used: usize,
    symmetry_pairs_skipped_for_label_disagreement: usize,
    mirror_label_agreements: usize,
    mirror_label_disagreements: usize,
    #[serde(default)]
    selected_mirror_label_agreements: usize,
    #[serde(default)]
    selected_mirror_label_disagreements: usize,
    mirror_label_agreement_rate: Option<f64>,
    /// Additional paired examples evaluated for consistency once per epoch.
    /// This work is not included in `equal_compute_budget`.
    #[serde(default)]
    symmetry_forward_pairs_per_epoch: usize,
    validation_and_holdout_mirrored: bool,
}

#[derive(Debug, Clone)]
struct MirrorDiagnosticPair {
    original_features: Vec<f64>,
    mirrored_features: Vec<f64>,
    original_label_action: i8,
    mirrored_label_action: i8,
}

struct TrainingPlan {
    dataset: TrainingDataset,
    scaler_indices: Vec<usize>,
    sampling: EpochSampling,
    symmetry_pairs: Vec<(Vec<f64>, Vec<f64>)>,
    diagnostic_pairs: Vec<MirrorDiagnosticPair>,
    symmetry_diagnostics_enabled: bool,
    summary: MirrorAugmentationSummary,
}

enum EpochSampling {
    Fixed(Vec<usize>),
    OnlineMirror { original_count: usize, seed: u64 },
}

impl EpochSampling {
    fn indices_for_epoch(&self, epoch: usize) -> Cow<'_, [usize]> {
        match self {
            Self::Fixed(indices) => Cow::Borrowed(indices),
            Self::OnlineMirror {
                original_count,
                seed,
            } => {
                let mut state = *seed ^ (epoch as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                Cow::Owned(
                    (0..*original_count)
                        .map(|index| {
                            if splitmix64_next(&mut state) & 1 == 0 {
                                index
                            } else {
                                original_count + index
                            }
                        })
                        .collect(),
                )
            }
        }
    }
}

/// The parquet writer emits a few source-bar and derived-index audit columns
/// in addition to `SupervisedEvent`.  Keep those columns in the integrity
/// payload too: hashing only the model feature map would allow an event row or
/// its source-bar snapshot to be edited while the claimed dataset fingerprint
/// remained unchanged.
#[derive(Debug, Clone, PartialEq)]
struct StoredEventPayload {
    event: SupervisedEvent,
    entry_row_idx: usize,
    event_open: f64,
    event_high: f64,
    event_low: f64,
    event_close: f64,
    event_volume: f64,
}

/// This is the exact provenance object emitted by the first-party dataset
/// preparer. `deny_unknown_fields` is intentional: training accepts only the
/// trusted event-dataset registry, rather than treating arbitrary JSON from an
/// externally supplied parquet as harmless metadata.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct EventDatasetProvenance {
    #[serde(default)]
    source_path: Option<String>,
    timestamp_source: String,
    timestamp_unit: String,
    timestamp_timezone: String,
    index_timestamp_fallback: bool,
    raw_price_scale: Option<f64>,
    #[serde(default)]
    tick_size: Option<f64>,
    bar_kind: String,
    bar_value: f64,
    source_row_count: usize,
    source_hash_sha256: String,
    dataset_fingerprint_sha256: String,
}

/// `policy.json` and `metrics.json` are deliberately not the completion
/// signal. They are published separately because the existing run layout has
/// two files. Consumers must require this last-published marker and verify its
/// hashes before treating a run as complete; a crash or failed second publish
/// therefore cannot look like a valid pair.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct RunCompletionManifest {
    schema_version: String,
    status: String,
    policy_file: String,
    metrics_file: String,
    policy_sha256: String,
    metrics_sha256: String,
    dataset_fingerprint_sha256: String,
    total_epochs: usize,
}

/// An immutable, in-memory view of the three files that make a resumable run.
///
/// The files are first hard-linked into a private snapshot directory and read
/// from those snapshot names.  That makes the read independent of later
/// replacement of the caller-supplied paths; validation and deserialization
/// never go back to a mutable artifact path.
#[derive(Debug)]
struct ResumeSnapshot {
    policy_bytes: Vec<u8>,
}

struct PrivateResumeSnapshot {
    directory: PathBuf,
}

#[derive(Debug)]
struct ResolvedSource {
    path: PathBuf,
    metadata: std::fs::Metadata,
}

impl PrivateResumeSnapshot {
    fn create(parent: &Path) -> Result<Self> {
        for _ in 0..16 {
            let directory = parent.join(format!(
                ".midas-supervised-resume-{}-{}",
                std::process::id(),
                ARTIFACT_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::create_dir(&directory) {
                Ok(()) => {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        std::fs::set_permissions(
                            &directory,
                            std::fs::Permissions::from_mode(0o700),
                        )
                        .with_context(|| {
                            format!(
                                "restrict supervised resume snapshot {}",
                                directory.display()
                            )
                        })?;
                    }
                    return Ok(Self { directory });
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => {
                    return Err(error).with_context(|| {
                        format!(
                            "create private supervised resume snapshot {}",
                            directory.display()
                        )
                    });
                }
            }
        }
        bail!("could not allocate a private supervised resume snapshot directory")
    }

    fn read_artifact(&self, source: &Path, label: &str, slot: &str) -> Result<Vec<u8>> {
        let snapshot = self.directory.join(slot);

        // On Unix, link(2) does not dereference a source symlink.  If the
        // caller swaps a regular file for a symlink between the initial
        // inspection and this operation, the snapshot therefore contains the
        // symlink and require_regular_artifact rejects it.  Once linked, the
        // snapshot name is in a private directory and cannot be replaced by a
        // concurrent process during the read.
        #[cfg(unix)]
        std::fs::hard_link(source, &snapshot).with_context(|| {
            format!(
                "snapshot {label} {} without following a source symlink",
                source.display()
            )
        })?;

        #[cfg(not(unix))]
        std::fs::copy(source, &snapshot)
            .with_context(|| format!("snapshot {label} {}", source.display()))?;

        require_regular_artifact(&snapshot, label)?;
        let mut file = File::open(&snapshot)
            .with_context(|| format!("open snapshotted {label} {}", snapshot.display()))?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .with_context(|| format!("read snapshotted {label} {}", snapshot.display()))?;
        Ok(bytes)
    }

    /// Copy a validated source through a no-follow file descriptor into this
    /// private directory.  The descriptor is opened only after the caller's
    /// root and symlink checks, and its identity is compared with the file
    /// that passed those checks.  This rejects a replacement of the source (or
    /// one of its parent directories) instead of silently parsing the new
    /// file.  Once copied, all source reads use the private snapshot path.
    fn snapshot_source(
        &self,
        source: &Path,
        validated_metadata: &std::fs::Metadata,
        label: &str,
        slot: &str,
    ) -> Result<PathBuf> {
        if validated_metadata.file_type().is_symlink() {
            bail!(
                "validated {label} {} became a symlink; refusing to follow it",
                source.display()
            );
        }
        if !validated_metadata.is_file() {
            bail!(
                "validated {label} {} is not a regular file",
                source.display()
            );
        }

        let mut source_file = open_no_follow(source, label)?;
        let opened_metadata = source_file
            .metadata()
            .with_context(|| format!("inspect opened {label} {}", source.display()))?;
        if !opened_metadata.is_file() {
            bail!("opened {label} {} is not a regular file", source.display());
        }
        if !same_file_identity(validated_metadata, &opened_metadata) {
            bail!(
                "validated {label} {} was replaced before its immutable snapshot could be created",
                source.display()
            );
        }

        let snapshot = self.directory.join(slot);
        let mut destination_options = OpenOptions::new();
        destination_options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            destination_options.mode(0o600);
        }
        let mut destination = destination_options
            .open(&snapshot)
            .with_context(|| format!("create private {label} snapshot {}", snapshot.display()))?;
        std::io::copy(&mut source_file, &mut destination)
            .with_context(|| format!("copy {label} into snapshot {}", snapshot.display()))?;
        destination
            .sync_all()
            .with_context(|| format!("sync private {label} snapshot {}", snapshot.display()))?;
        drop(destination);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&snapshot, std::fs::Permissions::from_mode(0o400))
                .with_context(|| format!("make private {label} snapshot read-only"))?;
        }
        require_regular_artifact(&snapshot, label)?;
        Ok(snapshot)
    }
}

#[cfg(unix)]
fn open_no_follow(path: &Path, label: &str) -> Result<File> {
    use std::os::unix::fs::OpenOptionsExt;

    // O_NOFOLLOW is 00400000 on Linux and 0100 on the BSD/Darwin family.
    // Keep this local rather than adding a new crate dependency to the CLI.
    #[cfg(target_os = "linux")]
    const O_NOFOLLOW_FLAG: i32 = 0o400000;
    #[cfg(not(target_os = "linux"))]
    const O_NOFOLLOW_FLAG: i32 = 0o100;

    OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(path)
        .with_context(|| format!("open {label} {} without following symlinks", path.display()))
}

#[cfg(not(unix))]
fn open_no_follow(path: &Path, label: &str) -> Result<File> {
    File::open(path)
        .with_context(|| format!("open {label} {} without following symlinks", path.display()))
}

#[cfg(unix)]
fn same_file_identity(first: &std::fs::Metadata, second: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    first.dev() == second.dev() && first.ino() == second.ino()
}

#[cfg(not(unix))]
fn same_file_identity(first: &std::fs::Metadata, second: &std::fs::Metadata) -> bool {
    first.len() == second.len() && first.modified().ok() == second.modified().ok()
}

impl Drop for PrivateResumeSnapshot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

/// The split is part of a policy's training provenance. Fractions alone are
/// not sufficient: rounding/clamping and a changed session ordering could
/// silently move events between train, validation, and holdout. Persisting
/// the exact session partitions makes resume reject that kind of drift.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct SplitProvenance {
    schema_version: String,
    mode: String,
    train_fraction: f64,
    validation_fraction: f64,
    train_session_ids: Vec<String>,
    validation_session_ids: Vec<String>,
    holdout_session_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PolicyArtifact {
    schema_version: String,
    dataset_schema: String,
    label_schema: String,
    trainer: String,
    backend: String,
    device: String,
    feature_names: Vec<String>,
    means: Vec<f64>,
    scales: Vec<f64>,
    weights: Vec<f64>,
    class_names: Vec<String>,
    classes: usize,
    feature_count: usize,
    source_hash_sha256: String,
    dataset_fingerprint_sha256: String,
    config_json: String,
    seed: u64,
    #[serde(default)]
    training_epochs: usize,
    #[serde(default)]
    augmentation: Option<MirrorAugmentationSummary>,
    #[serde(default)]
    transfer_initialization: Option<TransferInitializationProvenance>,
    #[serde(default)]
    optimizer_state: Option<OptimizerStateArtifact>,
    /// Optional only so policies emitted by supervised-policy-v1 remain
    /// readable for evaluation. A resume always requires this field.
    #[serde(default)]
    split_provenance: Option<SplitProvenance>,
    /// New economic objectives are opt-in. Missing fields identify historical
    /// artifacts and therefore continue to mean the original cross-entropy policy.
    #[serde(default = "default_training_objective")]
    training_objective: String,
    #[serde(default)]
    economic_head: Option<EconomicHeadArtifact>,
    #[serde(default)]
    expected_profit_threshold_atr: f64,
    #[serde(default)]
    huber_delta_atr: f64,
    #[serde(default)]
    target_clip_atr: f64,
}

fn default_training_objective() -> String {
    "cross-entropy".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct TransferInitializationProvenance {
    source_policy_sha256: String,
    source_dataset_fingerprint_sha256: String,
    training_data_fraction: f64,
    training_session_count: usize,
}

fn default_training_data_fraction() -> f64 {
    1.0
}

/// Backend-neutral AdamW continuation state. The moments use the policy's
/// canonical class-major layout: [class][feature], followed by one bias value
/// per class. Keeping this outside Burn/Candle tensor records means a policy
/// can be resumed on either backend without relying on backend-specific
/// parameter IDs.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct OptimizerStateArtifact {
    optimizer: String,
    step: usize,
    learning_rate: f64,
    weight_decay: f64,
    beta1: f64,
    beta2: f64,
    epsilon: f64,
    weight_first_moment: Vec<f64>,
    weight_second_moment: Vec<f64>,
    bias_first_moment: Vec<f64>,
    bias_second_moment: Vec<f64>,
}

impl OptimizerStateArtifact {
    fn empty(feature_count: usize, classes: usize, learning_rate: f64, weight_decay: f64) -> Self {
        let weights = classes * feature_count;
        Self {
            optimizer: "adamw-v1".to_string(),
            step: 0,
            learning_rate,
            weight_decay,
            beta1: ADAMW_BETA1,
            beta2: ADAMW_BETA2,
            epsilon: ADAMW_EPSILON,
            weight_first_moment: vec![0.0; weights],
            weight_second_moment: vec![0.0; weights],
            bias_first_moment: vec![0.0; classes],
            bias_second_moment: vec![0.0; classes],
        }
    }

    fn validate(&self, feature_count: usize, classes: usize) -> Result<()> {
        if self.optimizer != "adamw-v1"
            || self.weight_first_moment.len() != classes * feature_count
            || self.weight_second_moment.len() != classes * feature_count
            || self.bias_first_moment.len() != classes
            || self.bias_second_moment.len() != classes
            || self.step == 0
        {
            bail!("optimizer state shape or schema does not match the supervised policy");
        }
        if [
            self.learning_rate,
            self.weight_decay,
            self.beta1,
            self.beta2,
            self.epsilon,
        ]
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
            || self.learning_rate == 0.0
            || self.beta1 >= 1.0
            || self.beta2 >= 1.0
            || self.epsilon == 0.0
        {
            bail!("optimizer state contains invalid hyperparameters");
        }
        if self
            .weight_first_moment
            .iter()
            .chain(self.weight_second_moment.iter())
            .chain(self.bias_first_moment.iter())
            .chain(self.bias_second_moment.iter())
            .any(|value| !value.is_finite())
        {
            bail!("optimizer state contains non-finite moment values");
        }
        Ok(())
    }
}

fn artifact_temp_path(destination: &Path) -> Result<PathBuf> {
    let parent = destination.parent().unwrap_or_else(|| Path::new("."));
    let file_name = destination
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| anyhow::anyhow!("artifact path has no valid file name"))?;
    let counter = ARTIFACT_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    Ok(parent.join(format!(".{file_name}.tmp-{}-{counter}", std::process::id())))
}

#[cfg(unix)]
fn sync_directory(path: &Path) -> Result<()> {
    File::open(path)
        .with_context(|| format!("open artifact directory {} for sync", path.display()))?
        .sync_all()
        .with_context(|| format!("sync artifact directory {}", path.display()))
}

#[cfg(not(unix))]
fn sync_directory(_path: &Path) -> Result<()> {
    // Directory fsync is not available through the portable std API on every
    // platform. The file itself is still flushed and synced below.
    Ok(())
}

/// Publish a JSON artifact without truncating an existing destination.
///
/// The temporary file is created beside the destination, written and synced,
/// then linked into place. `hard_link` is a no-replace operation on the
/// supported Unix targets, so an existing policy/checkpoint/metrics file
/// causes an error rather than being overwritten. The temp name is removed on
/// both success and failure paths.
fn publish_json_no_replace<T: Serialize>(destination: &Path, value: &T) -> Result<()> {
    let parent = destination.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)
        .with_context(|| format!("create artifact directory {}", parent.display()))?;
    let temporary = artifact_temp_path(destination)?;
    let mut temporary_created = false;
    let result = (|| -> Result<()> {
        let bytes = serde_json::to_vec_pretty(value)?;
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .with_context(|| format!("create temporary artifact {}", temporary.display()))?;
        temporary_created = true;
        file.write_all(&bytes)
            .with_context(|| format!("write temporary artifact {}", temporary.display()))?;
        file.write_all(b"\n")
            .with_context(|| format!("terminate temporary artifact {}", temporary.display()))?;
        file.sync_all()
            .with_context(|| format!("sync temporary artifact {}", temporary.display()))?;
        drop(file);

        // Unlike rename, hard_link does not replace an existing destination.
        // Both names are in the same directory, making publication a single
        // directory-entry operation after the file contents are durable.
        std::fs::hard_link(&temporary, destination).with_context(|| {
            format!(
                "publish artifact {} without replacing an existing file",
                destination.display()
            )
        })?;
        sync_directory(parent)?;
        std::fs::remove_file(&temporary)
            .with_context(|| format!("remove temporary artifact {}", temporary.display()))?;
        sync_directory(parent)?;
        Ok(())
    })();

    if result.is_err() && temporary_created {
        // If linking succeeded but a later durability/cleanup step failed,
        // removing the temp name still leaves the published destination
        // intact. Ignore cleanup errors so the original failure is preserved.
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

fn publish_completed_run(
    policy_path: &Path,
    policy: &PolicyArtifact,
    metrics_path: &Path,
    metrics: &TrainingMetrics,
    completion_path: &Path,
    dataset_fingerprint: &str,
    total_epochs: usize,
) -> Result<()> {
    // These two files retain the existing layout and no-replace semantics.
    // The manifest is intentionally published last, after both files can be
    // read back and their top-level schemas have been checked.
    publish_json_no_replace(policy_path, policy)?;
    publish_json_no_replace(metrics_path, metrics)?;

    let policy_bytes = std::fs::read(policy_path)
        .with_context(|| format!("read published policy {}", policy_path.display()))?;
    let metrics_bytes = std::fs::read(metrics_path)
        .with_context(|| format!("read published metrics {}", metrics_path.display()))?;
    let policy_value: serde_json::Value =
        serde_json::from_slice(&policy_bytes).context("decode published supervised policy")?;
    let metrics_value: serde_json::Value =
        serde_json::from_slice(&metrics_bytes).context("decode published supervised metrics")?;
    if policy_value
        .get("schema_version")
        .and_then(|value| value.as_str())
        != Some(POLICY_SCHEMA)
    {
        bail!("published policy schema does not match {POLICY_SCHEMA}");
    }
    if metrics_value
        .get("policy_schema")
        .and_then(|value| value.as_str())
        != Some(POLICY_SCHEMA)
    {
        bail!("published metrics do not reference {POLICY_SCHEMA}");
    }

    let manifest = RunCompletionManifest {
        schema_version: RUN_COMPLETION_SCHEMA.to_string(),
        status: "complete".to_string(),
        policy_file: policy_path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| anyhow::anyhow!("policy path has no valid file name"))?
            .to_string(),
        metrics_file: metrics_path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| anyhow::anyhow!("metrics path has no valid file name"))?
            .to_string(),
        policy_sha256: super::sha256_file(policy_path)?,
        metrics_sha256: super::sha256_file(metrics_path)?,
        dataset_fingerprint_sha256: dataset_fingerprint.to_string(),
        total_epochs,
    };
    // If the process stops before this call, no completion marker exists and
    // consumers must treat the directory as incomplete.
    publish_json_no_replace(completion_path, &manifest)
}

fn ensure_artifact_absent(path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => bail!(
            "refusing to overwrite existing supervised artifact {}",
            path.display()
        ),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => {
            Err(error).with_context(|| format!("inspect supervised artifact {}", path.display()))
        }
    }
}

fn require_regular_artifact(path: &Path, label: &str) -> Result<()> {
    let metadata = std::fs::symlink_metadata(path)
        .with_context(|| format!("inspect {label} {}", path.display()))?;
    if metadata.file_type().is_symlink() {
        bail!(
            "{label} {} is a symlink; refusing to follow it",
            path.display()
        );
    }
    if !metadata.is_file() {
        bail!("{label} {} is not a regular file", path.display());
    }
    Ok(())
}

fn manifest_file_name(value: &str, label: &str) -> Result<PathBuf> {
    let path = Path::new(value);
    let mut components = path.components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(_)), None) => Ok(path.to_path_buf()),
        _ => bail!("supervised completion manifest {label} `{value}` must be a single file name"),
    }
}

fn sha256_bytes(bytes: &[u8]) -> String {
    let mut digest = Sha256::new();
    digest.update(bytes);
    format!("{:x}", digest.finalize())
}

/// A policy is resumable only when it came from a fully published run.  The
/// manifest is the last publication step, so checking it here prevents a
/// direct CLI caller from resuming a policy left behind by a crashed or
/// partially copied run.  Keep this check in Rust as well as the HTTP API:
/// the CLI is a supported training entry point in its own right.
fn validate_resume_completion_manifest(policy_path: &Path) -> Result<ResumeSnapshot> {
    require_regular_artifact(policy_path, "resume policy")?;
    let requested_run_dir = policy_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let run_dir = std::fs::canonicalize(requested_run_dir).with_context(|| {
        format!(
            "canonicalize resume policy run directory {}",
            requested_run_dir.display()
        )
    })?;
    if !run_dir.is_dir() {
        bail!(
            "resume policy run directory {} is not a directory",
            run_dir.display()
        );
    }
    let policy_name = policy_path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| anyhow::anyhow!("resume policy has no valid file name"))?;
    // Resolve the final artifact name under the canonical directory before
    // snapshotting. A replacement of a symlinked parent path cannot redirect
    // the remainder of this validation to a different run.
    let stable_policy_path = run_dir.join(policy_name);
    require_regular_artifact(&stable_policy_path, "resume policy")?;
    let completion_path = run_dir.join(RUN_COMPLETION_FILE);
    require_regular_artifact(&completion_path, "supervised completion manifest")?;
    let snapshot = PrivateResumeSnapshot::create(&run_dir)?;
    let manifest_bytes = snapshot.read_artifact(
        &completion_path,
        "supervised completion manifest",
        "manifest.json",
    )?;
    let manifest: RunCompletionManifest =
        serde_json::from_slice(&manifest_bytes).context("decode supervised completion manifest")?;
    if manifest.schema_version != RUN_COMPLETION_SCHEMA || manifest.status != "complete" {
        bail!(
            "resume policy completion manifest is not a complete {RUN_COMPLETION_SCHEMA} artifact"
        );
    }

    let manifest_policy = manifest_file_name(&manifest.policy_file, "policy_file")?;
    if manifest_policy != Path::new(policy_name) {
        bail!(
            "completion manifest points to `{}`, not the requested resume policy `{policy_name}`",
            manifest.policy_file
        );
    }
    let metrics_name = manifest_file_name(&manifest.metrics_file, "metrics_file")?;
    let metrics_path = run_dir.join(metrics_name);
    require_regular_artifact(&metrics_path, "resume metrics")?;

    let policy_bytes =
        snapshot.read_artifact(&stable_policy_path, "resume policy", "policy.json")?;
    let metrics_bytes = snapshot.read_artifact(&metrics_path, "resume metrics", "metrics.json")?;
    let policy_hash = sha256_bytes(&policy_bytes);
    if policy_hash != manifest.policy_sha256 {
        bail!(
            "resume policy hash does not match the completion manifest; refusing an incomplete or modified run"
        );
    }
    let metrics_hash = sha256_bytes(&metrics_bytes);
    if metrics_hash != manifest.metrics_sha256 {
        bail!(
            "resume metrics hash does not match the completion manifest; refusing an incomplete or modified run"
        );
    }

    let policy_value: serde_json::Value =
        serde_json::from_slice(&policy_bytes).context("decode manifest-addressed resume policy")?;
    if policy_value
        .get("schema_version")
        .and_then(|value| value.as_str())
        != Some(POLICY_SCHEMA)
    {
        bail!("completion manifest addresses a policy with an unexpected schema");
    }
    if policy_value
        .get("dataset_fingerprint_sha256")
        .and_then(|value| value.as_str())
        != Some(manifest.dataset_fingerprint_sha256.as_str())
    {
        bail!("resume policy dataset fingerprint does not match the completion manifest");
    }
    let metrics_value: serde_json::Value = serde_json::from_slice(&metrics_bytes)
        .context("decode manifest-addressed resume metrics")?;
    if metrics_value
        .get("policy_schema")
        .and_then(|value| value.as_str())
        != Some(POLICY_SCHEMA)
    {
        bail!("completion manifest addresses metrics with an unexpected policy schema");
    }
    if metrics_value
        .get("dataset_fingerprint_sha256")
        .and_then(|value| value.as_str())
        != Some(manifest.dataset_fingerprint_sha256.as_str())
    {
        bail!("resume metrics dataset fingerprint does not match the completion manifest");
    }
    Ok(ResumeSnapshot { policy_bytes })
}

#[derive(Debug, Clone, Serialize)]
struct SplitMetrics {
    split: String,
    rows: usize,
    sessions: usize,
    accuracy: f64,
    selected_action_accuracy: f64,
    probability_metrics_describe_primary_decisions: bool,
    cross_entropy: f64,
    macro_f1: f64,
    brier_score: f64,
    expected_calibration_error_10_bins: f64,
    predicted_pnl: f64,
    oracle_pnl: f64,
    always_normal_pnl: f64,
    always_skip_pnl: f64,
    always_invert_pnl: f64,
    oracle_regret: f64,
    confidence_threshold: f64,
    accepted_events: usize,
    abstained_events: usize,
    fallback_events: usize,
    normal_actions: usize,
    skip_actions: usize,
    invert_actions: usize,
    coverage: f64,
    mean_confidence: f64,
    inference_microseconds_total: f64,
    inference_microseconds_per_row: f64,
    economic_diagnostics: EconomicDiagnostics,
}

#[derive(Debug, Clone, Serialize)]
struct EconomicActionSummary {
    action: String,
    samples: usize,
    standalone_net_pnl: f64,
    mean_net_pnl: f64,
    median_net_pnl: f64,
    mean_positive_net_pnl: Option<f64>,
    mean_negative_net_pnl: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
struct ErrorOutcomeSummary {
    samples: usize,
    mean_absolute_counterfactual_pnl: Option<f64>,
    mean_predicted_action_pnl: Option<f64>,
    mean_oracle_dynamic_program_regret: Option<f64>,
    sum_absolute_counterfactual_pnl: f64,
}

#[derive(Debug, Clone, Serialize)]
struct SessionOutcomeSummary {
    market_id: String,
    session_id: String,
    events: usize,
    portfolio_net_pnl: f64,
}

#[derive(Debug, Clone, Serialize)]
struct RegimeOutcomeSummary {
    regime: String,
    category: String,
    samples: usize,
    normal_mean_net_pnl: f64,
    invert_mean_net_pnl: f64,
    skip_mean_net_pnl: f64,
    normal_positive_rate: f64,
    invert_positive_rate: f64,
    normal_label_count: usize,
    skip_label_count: usize,
    invert_label_count: usize,
}

#[derive(Debug, Clone, Serialize)]
struct EconomicDiagnostics {
    action_outcomes: Vec<EconomicActionSummary>,
    label_action_counts: BTreeMap<String, usize>,
    predicted_action_counts: BTreeMap<String, usize>,
    skip_count_delta: isize,
    correct_predictions: ErrorOutcomeSummary,
    incorrect_predictions: ErrorOutcomeSummary,
    top_decile_absolute_pnl_share: f64,
    top_decile_positive_pnl_share: f64,
    worst_oracle_dynamic_program_regret: f64,
    worst_oracle_dynamic_program_regret_session: Option<String>,
    session_portfolio_pnl: Vec<SessionOutcomeSummary>,
    session_block_bootstrap_95_ci: Option<BlockBootstrapSummary>,
    simple_rule_gates: Vec<RuleGateSummary>,
    round_trip_cost_stress: Vec<CostStressSummary>,
    slippage_tick_stress: Vec<SlippageStressSummary>,
    conditional_action_outcomes: Vec<RegimeOutcomeSummary>,
}

#[derive(Debug, Clone, Serialize)]
struct RuleGateSummary {
    rule: String,
    net_pnl: f64,
}

#[derive(Debug, Clone, Serialize)]
struct CostStressSummary {
    round_trip_cost_multiplier: f64,
    mean_round_trip_cost_usd: f64,
    policy_net_pnl: f64,
    always_normal_net_pnl: f64,
    always_inverted_net_pnl: f64,
    always_skip_net_pnl: f64,
}

#[derive(Debug, Clone, Serialize)]
struct SlippageStressSummary {
    slippage_ticks_per_side: f64,
    mean_added_round_trip_cost_usd: f64,
    policy_net_pnl: f64,
    always_normal_net_pnl: f64,
    always_inverted_net_pnl: f64,
    always_skip_net_pnl: f64,
}

#[derive(Debug, Clone, Serialize)]
struct BlockBootstrapSummary {
    session_count: usize,
    block_size_sessions: usize,
    replicates: usize,
    lower_95_percent: f64,
    upper_95_percent: f64,
    seed: u64,
}

#[derive(Debug, Clone, Serialize)]
struct SymmetryRegimeDiagnostic {
    pairs: usize,
    classification_consistency: Option<f64>,
    mean_js_divergence: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
struct SymmetryDiagnostics {
    pairs: usize,
    label_agreement_rate: f64,
    classification_disagreement_rate: f64,
    mean_probability_l1_difference: f64,
    mean_js_divergence: f64,
    mean_confidence_difference: f64,
    normal_label: SymmetryRegimeDiagnostic,
    inverted_label: SymmetryRegimeDiagnostic,
    skip_label: SymmetryRegimeDiagnostic,
    atr_expansion: SymmetryRegimeDiagnostic,
    atr_compression: SymmetryRegimeDiagnostic,
    trending_adx_25: SymmetryRegimeDiagnostic,
    ranging_adx_below_25: SymmetryRegimeDiagnostic,
}

#[derive(Debug, Clone, Serialize)]
struct TrainingMetrics {
    schema_version: &'static str,
    policy_schema: &'static str,
    trainer: &'static str,
    backend: String,
    device: String,
    epochs: usize,
    requested_epochs: usize,
    learning_rate: f64,
    l2: f64,
    seed: u64,
    training_seconds: f64,
    training_objective: String,
    economic_head: Option<EconomicHeadSummary>,
    policy_size_bytes: usize,
    augmentation: MirrorAugmentationSummary,
    transfer_initialization: Option<TransferInitializationProvenance>,
    feature_count: usize,
    feature_names: Vec<String>,
    pnl_currency: &'static str,
    contract_multiplier: f64,
    round_trip_cost: f64,
    source_hash_sha256: String,
    dataset_fingerprint_sha256: String,
    leakage_check: &'static str,
    holdout_evaluated: bool,
    split_mode: String,
    split_provenance: SplitProvenance,
    epochs_this_run: usize,
    start_epoch: usize,
    total_epochs: usize,
    checkpoint_every: usize,
    optimizer_state_saved: bool,
    checkpoints: Vec<CheckpointMetrics>,
    train_symmetry_diagnostics: Option<SymmetryDiagnostics>,
    validation_symmetry_diagnostics: Option<SymmetryDiagnostics>,
    train: SplitMetrics,
    validation: SplitMetrics,
    holdout: Option<SplitMetrics>,
    market_execution: Vec<MarketExecutionMetrics>,
    market_metrics: Vec<MarketSplitMetrics>,
}

#[derive(Debug, Clone, Serialize)]
struct EconomicHeadSummary {
    loss: String,
    output_count: usize,
    input_count: usize,
    target_normalization: String,
    target_clip_atr: f64,
    huber_delta_atr: f64,
    expected_profit_threshold_atr: f64,
    quantiles: Vec<f64>,
    training_examples: usize,
    portfolio_position_states: Vec<i8>,
}

#[derive(Debug, Clone, Serialize)]
struct MarketExecutionMetrics {
    market_id: String,
    contract_multiplier: f64,
    round_trip_cost: f64,
}

#[derive(Debug, Clone, Serialize)]
struct MarketSplitMetrics {
    market_id: String,
    train: SplitMetrics,
    validation: SplitMetrics,
    holdout: Option<SplitMetrics>,
}

#[derive(Debug, Clone, Serialize)]
struct CheckpointMetrics {
    epoch: usize,
    backend: String,
    device: String,
    policy_path: String,
    train: SplitMetrics,
    validation: SplitMetrics,
}

#[derive(Debug, Clone, Serialize)]
struct EvaluationMetrics {
    schema_version: &'static str,
    policy_schema: &'static str,
    input: String,
    policy: String,
    evaluated_split: String,
    feature_count: usize,
    pnl_currency: &'static str,
    contract_multiplier: f64,
    round_trip_cost: f64,
    leakage_check: &'static str,
    confidence_fallback: String,
    all: SplitMetrics,
    protective_execution: Option<TickProtectionMetrics>,
}

#[derive(Debug, Clone, Serialize)]
struct TickProtectionMetrics {
    execution_data: &'static str,
    fill_assumptions: &'static str,
    stop_loss_atr: Option<f64>,
    take_profit_atr: Option<f64>,
    trailing_stop_atr: Option<f64>,
    slippage_ticks_per_side: f64,
    gross_pnl: f64,
    event_boundary_gross_pnl: f64,
    max_entry_price_difference: f64,
    max_session_close_price_difference: f64,
    commission_cost: f64,
    slippage_cost: f64,
    net_pnl: f64,
    closed_trades: usize,
    winning_trades: usize,
    losing_trades: usize,
    win_rate: f64,
    profit_factor: Option<f64>,
    expectancy_per_trade: f64,
    average_winning_trade: Option<f64>,
    average_losing_trade: Option<f64>,
    pnl_to_drawdown_ratio: Option<f64>,
    closed_trade_max_drawdown: f64,
    mark_to_market_max_drawdown: f64,
    stop_exits: usize,
    take_profit_exits: usize,
    trailing_stop_exits: usize,
    signal_exits: usize,
    session_close_exits: usize,
    normal_actions: usize,
    skip_actions: usize,
    invert_actions: usize,
    ticks_processed: usize,
    sessions: Vec<TickSessionPnl>,
    directional_performance: Vec<TickDirectionalSummary>,
    session_block_bootstrap_95_ci: Option<BlockBootstrapSummary>,
}

#[derive(Debug, Clone, Serialize)]
struct TickSessionPnl {
    session_id: String,
    gross_pnl: f64,
    commission_cost: f64,
    slippage_cost: f64,
    net_pnl: f64,
    closed_trades: usize,
}

#[derive(Debug, Clone, Serialize)]
struct TickDirectionalSummary {
    direction: &'static str,
    closed_trades: usize,
    gross_pnl: f64,
    commission_cost: f64,
    slippage_cost: f64,
    net_pnl: f64,
    winning_trades: usize,
    losing_trades: usize,
    expectancy_per_trade: f64,
}

#[derive(Debug, Clone, Copy)]
struct TickProtectionConfig {
    stop_loss_atr: Option<f64>,
    take_profit_atr: Option<f64>,
    trailing_stop_atr: Option<f64>,
    slippage_ticks_per_side: f64,
}

fn build_policy(
    dataset: &TrainingDataset,
    split_provenance: &SplitProvenance,
    means: &[f64],
    scales: &[f64],
    weights: Vec<f64>,
    backend: &str,
    device: &str,
    seed: u64,
    training_epochs: usize,
    augmentation: Option<&MirrorAugmentationSummary>,
    transfer_initialization: Option<&TransferInitializationProvenance>,
    optimizer_state: Option<OptimizerStateArtifact>,
) -> Result<PolicyArtifact> {
    Ok(PolicyArtifact {
        schema_version: POLICY_SCHEMA.to_string(),
        dataset_schema: SUPERVISED_DATASET_SCHEMA.to_string(),
        label_schema: SUPERVISED_LABEL_SCHEMA.to_string(),
        trainer: "multiclass-logistic-regression".to_string(),
        backend: backend.to_string(),
        device: device.to_string(),
        feature_names: dataset.feature_names.clone(),
        means: means.to_vec(),
        scales: scales.to_vec(),
        weights,
        class_names: dataset
            .config
            .label_mode
            .class_names()
            .iter()
            .map(|name| (*name).to_string())
            .collect(),
        classes: dataset.config.label_mode.class_count(),
        feature_count: dataset.feature_names.len(),
        source_hash_sha256: dataset.source_hash.clone(),
        dataset_fingerprint_sha256: dataset.dataset_fingerprint.clone(),
        config_json: serde_json::to_string(&dataset.config)?,
        seed,
        training_epochs,
        augmentation: augmentation.cloned(),
        transfer_initialization: transfer_initialization.cloned(),
        optimizer_state,
        split_provenance: Some(split_provenance.clone()),
        training_objective: default_training_objective(),
        economic_head: None,
        expected_profit_threshold_atr: 0.0,
        huber_delta_atr: 1.0,
        target_clip_atr: 5.0,
    })
}

pub fn run_train(args: TrainArgs) -> Result<()> {
    let objective = TrainingObjective::parse(&args.objective)?;
    let stack = midas_env::ml::resolve_training_stack(
        midas_env::ml::TrainerKind::Supervised,
        &args.backend,
        &args.device,
    )?;
    midas_env::ml::print_training_stack(&stack);
    midas_env::ml::ensure_backend_is_implemented(&stack)?;
    if args.epochs == 0 {
        bail!("epochs must be greater than zero");
    }
    for (name, value) in [
        ("economic_loss_weight", args.economic_loss_weight),
        ("huber_delta_atr", args.huber_delta_atr),
        ("target_clip_atr", args.target_clip_atr),
        (
            "expected_profit_threshold_atr",
            args.expected_profit_threshold_atr,
        ),
    ] {
        if !value.is_finite() || value < 0.0 {
            bail!("{name} must be finite and non-negative");
        }
    }
    if args.huber_delta_atr == 0.0 || args.target_clip_atr == 0.0 {
        bail!("huber_delta_atr and target_clip_atr must be greater than zero");
    }
    if args.expected_profit_threshold_atr > 0.0 && !objective.trains_value_head() {
        bail!(
            "--expected-profit-threshold-atr applies only to Huber, multi-task-Huber, and quantile-regression objectives"
        );
    }
    if objective == TrainingObjective::MultiTaskHuber && args.economic_loss_weight == 0.0 {
        bail!("multi-task-huber requires --economic-loss-weight greater than zero");
    }
    if objective != TrainingObjective::CrossEntropy {
        if args.backend != "cpu-linear" {
            bail!("experimental economic objectives currently require --backend cpu-linear");
        }
        if args.resume_policy.is_some() || args.initialize_policy.is_some() {
            bail!(
                "experimental economic objectives currently require a fresh run; resume and transfer are not supported"
            );
        }
        if args.checkpoint_every > 0 {
            bail!(
                "intermediate checkpoints are not supported for economic objectives because their economic head optimizer state is not resumable yet"
            );
        }
        if args.symmetry_weight > 0.0 {
            bail!("symmetry consistency loss is disabled for economic objective experiments");
        }
    }
    if !args.mirror_fraction.is_finite() || !(0.0..=1.0).contains(&args.mirror_fraction) {
        bail!("mirror_fraction must be finite and within 0..=1");
    }
    if !args.symmetry_weight.is_finite() || args.symmetry_weight < 0.0 {
        bail!("symmetry_weight must be finite and non-negative");
    }
    if !args.train_sample_fraction.is_finite()
        || args.train_sample_fraction <= 0.0
        || args.train_sample_fraction > 1.0
    {
        bail!("train_sample_fraction must be finite and within (0, 1]");
    }
    if args.resume_policy.is_some() && args.initialize_policy.is_some() {
        bail!("--resume-policy and --initialize-policy cannot be used together");
    }
    let symmetry_loss_kind = parse_symmetry_loss(&args.symmetry_loss)?;
    if args.equal_compute && args.epochs % 2 != 0 {
        bail!(
            "--equal-compute requires an even --epochs value to match example presentations exactly"
        );
    }
    // Snapshot and validate the source run before reading the training parquet
    // or using any policy bytes. This keeps the direct CLI contract identical
    // to the API: a policy without a complete, hash-matching run marker is
    // never a resumable input.
    let resume_snapshot = args
        .resume_policy
        .as_deref()
        .map(validate_resume_completion_manifest)
        .transpose()?;
    std::fs::create_dir_all(&args.outdir)?;
    let mut datasets = vec![load_training_dataset(
        &args.input,
        args.source_root.as_deref(),
        args.allow_external_source,
    )?];
    for path in &args.additional_inputs {
        datasets.push(load_training_dataset(
            path,
            args.source_root.as_deref(),
            args.allow_external_source,
        )?);
    }
    let dataset = combine_training_datasets(datasets)?;
    let (
        partition_train_indices,
        validation_indices,
        holdout_indices,
        split_mode,
        split_provenance,
    ) = session_splits(&dataset.rows, args.train_fraction, args.validation_fraction)?;
    let train_indices = sample_training_sessions(
        &dataset.rows,
        &partition_train_indices,
        args.train_sample_fraction,
    )?;
    let policy_path = args.outdir.join("policy.json");
    let metrics_path = args.outdir.join("metrics.json");
    let completion_path = args.outdir.join(RUN_COMPLETION_FILE);
    ensure_artifact_absent(&policy_path)?;
    ensure_artifact_absent(&metrics_path)?;
    ensure_artifact_absent(&completion_path)?;
    let resumed = if let Some(snapshot) = &resume_snapshot {
        let policy: PolicyArtifact =
            serde_json::from_slice(&snapshot.policy_bytes).context("decode resume policy")?;
        validate_policy(&policy, &dataset, true)?;
        validate_resume_compatibility(&policy, &args.backend, &split_provenance)?;
        Some(policy)
    } else {
        None
    };
    let transfer_source = if let Some(path) = &args.initialize_policy {
        let bytes = std::fs::read(path)
            .with_context(|| format!("read initialization policy {}", path.display()))?;
        let policy: PolicyArtifact =
            serde_json::from_slice(&bytes).context("decode initialization policy")?;
        validate_policy(&policy, &dataset, false)?;
        Some((policy, format!("{:x}", Sha256::digest(&bytes))))
    } else {
        None
    };
    // A resumed run already has its initialization provenance. Keep that
    // seed in the artifact even if the caller supplies a different CLI seed;
    // loaded weights and optimizer state, rather than a new initializer, now
    // define the continuation.
    let training_seed = resumed
        .as_ref()
        .map(|policy| policy.seed)
        .unwrap_or(args.seed);
    let start_epoch = resumed
        .as_ref()
        .map(|policy| policy.training_epochs)
        .unwrap_or(0);
    let requested_epochs = args.epochs.max(1);
    let run_epochs = if args.mirror_mode == "complete" && args.equal_compute {
        (requested_epochs / 2).max(1)
    } else {
        requested_epochs
    };
    let mut plan = training_plan(
        &dataset,
        &train_indices,
        &args.mirror_mode,
        args.mirror_fraction,
        training_seed,
        args.equal_compute,
        args.symmetry_weight,
        &args.symmetry_loss,
        args.diagnose_symmetry,
    )?;
    plan.summary.training_data_fraction = args.train_sample_fraction;
    plan.summary.training_session_count = dataset_sessions_for_indices(&dataset, &train_indices);
    if let Some(policy) = &resumed {
        let recorded = policy.augmentation.as_ref().ok_or_else(|| {
            anyhow::anyhow!("resume policy is missing augmentation and symmetry provenance")
        })?;
        if recorded != &plan.summary {
            bail!(
                "resume augmentation/symmetry settings or derived training pairs differ from the saved run; start a new run"
            );
        }
    }
    let fit_dataset = &plan.dataset;
    let augmentation = plan.summary.clone();
    let (means, scales) = resumed
        .as_ref()
        .map(|policy| (policy.means.clone(), policy.scales.clone()))
        .unwrap_or_else(|| {
            fit_scaler(
                &fit_dataset.rows,
                &plan.scaler_indices,
                fit_dataset.feature_names.len(),
            )
        });
    let transfer_initialization = resumed
        .as_ref()
        .and_then(|policy| policy.transfer_initialization.clone())
        .or_else(|| {
            transfer_source
                .as_ref()
                .map(|(source, source_hash)| TransferInitializationProvenance {
                    source_policy_sha256: source_hash.clone(),
                    source_dataset_fingerprint_sha256: source.dataset_fingerprint_sha256.clone(),
                    training_data_fraction: args.train_sample_fraction,
                    training_session_count: dataset_sessions_for_indices(&dataset, &train_indices),
                })
        });
    let initial_weights = if let Some(policy) = &resumed {
        Some(policy.weights.clone())
    } else if let Some((source, _)) = &transfer_source {
        Some(transfer_weights_to_scaler(source, &means, &scales)?)
    } else {
        None
    };
    let feature_count = dataset.feature_names.len();
    let classes = dataset.config.label_mode.class_count();
    let end_epoch = start_epoch.saturating_add(run_epochs);
    let resumed_optimizer_state = resumed
        .as_ref()
        .and_then(|policy| policy.optimizer_state.clone());
    if let Some(state) = &resumed_optimizer_state {
        state.validate(feature_count, classes)?;
        if (state.learning_rate - args.learning_rate).abs() > 1e-15
            || (state.weight_decay - args.l2).abs() > 1e-15
        {
            bail!(
                "resume optimizer state was created with learning_rate={} and l2={}, but this run requested learning_rate={} and l2={}; use the same optimizer configuration for exact continuation",
                state.learning_rate,
                state.weight_decay,
                args.learning_rate,
                args.l2
            );
        }
    }

    let mut checkpoints = Vec::new();
    let checkpoint_every = args.checkpoint_every;
    let backend_label = stack.backend.as_str().to_string();
    let mut checkpoint_callback = |epoch: usize,
                                   weights: &[f64],
                                   optimizer_state: Option<&OptimizerStateArtifact>,
                                   device: &'static str| {
        let checkpoint_path = format!("checkpoints/epoch-{epoch:08}/policy.json");
        let checkpoint_policy = build_policy(
            &dataset,
            &split_provenance,
            &means,
            &scales,
            weights.to_vec(),
            &backend_label,
            device,
            training_seed,
            epoch,
            Some(&augmentation),
            transfer_initialization.as_ref(),
            optimizer_state.cloned(),
        )?;
        let checkpoint_file = args.outdir.join(&checkpoint_path);
        if let Some(parent) = checkpoint_file.parent() {
            std::fs::create_dir_all(parent)?;
        }
        publish_json_no_replace(&checkpoint_file, &checkpoint_policy)?;
        checkpoints.push(CheckpointMetrics {
            epoch,
            backend: backend_label.clone(),
            device: device.to_string(),
            policy_path: checkpoint_path,
            train: metrics_for("train", &dataset, &train_indices, &checkpoint_policy),
            validation: metrics_for(
                "validation",
                &dataset,
                &validation_indices,
                &checkpoint_policy,
            ),
        });
        Ok::<(), anyhow::Error>(())
    };

    let training_started = Instant::now();
    let (weights, actual_device, optimizer_state) = match stack.backend {
        midas_env::ml::MlBackend::CpuLinear => (
            train_linear_model(
                &fit_dataset,
                &plan.sampling,
                &plan.symmetry_pairs,
                args.symmetry_weight,
                symmetry_loss_kind,
                &means,
                &scales,
                run_epochs,
                args.learning_rate,
                args.l2,
                objective,
                args.target_clip_atr,
                initial_weights.as_deref(),
                training_seed,
                start_epoch,
                end_epoch,
                checkpoint_every,
                &mut checkpoint_callback,
            )?,
            "cpu",
            None,
        ),
        midas_env::ml::MlBackend::Candle => {
            #[cfg(feature = "backend-candle")]
            {
                let (weights, device, state) = train_candle_model(
                    &fit_dataset,
                    &plan.sampling,
                    &plan.symmetry_pairs,
                    args.symmetry_weight,
                    symmetry_loss_kind,
                    &means,
                    &scales,
                    run_epochs,
                    args.learning_rate,
                    args.l2,
                    initial_weights.as_deref(),
                    resumed_optimizer_state.as_ref(),
                    &args.device,
                    training_seed,
                    start_epoch,
                    end_epoch,
                    checkpoint_every,
                    &mut checkpoint_callback,
                )?;
                (weights, device, Some(state))
            }
            #[cfg(not(feature = "backend-candle"))]
            {
                bail!("Candle supervised training requires the `backend-candle` Cargo feature")
            }
        }
        midas_env::ml::MlBackend::Burn => {
            #[cfg(feature = "backend-burn")]
            {
                let (weights, device, state) = train_burn_model(
                    &fit_dataset,
                    &plan.sampling,
                    &plan.symmetry_pairs,
                    args.symmetry_weight,
                    symmetry_loss_kind,
                    &means,
                    &scales,
                    run_epochs,
                    args.learning_rate,
                    args.l2,
                    initial_weights.as_deref(),
                    resumed_optimizer_state.as_ref(),
                    &args.device,
                    training_seed,
                    start_epoch,
                    end_epoch,
                    checkpoint_every,
                    &mut checkpoint_callback,
                )?;
                (weights, device, Some(state))
            }
            #[cfg(not(feature = "backend-burn"))]
            {
                bail!("Burn supervised training requires the `backend-burn` Cargo feature")
            }
        }
        backend => bail!("backend `{backend}` is not available for supervised training"),
    };
    let economic_head = if objective.trains_value_head() {
        Some(train_economic_head(
            fit_dataset,
            &plan.sampling,
            &means,
            &scales,
            run_epochs,
            args.learning_rate,
            args.l2,
            args.economic_loss_weight,
            objective,
            args.huber_delta_atr,
            args.target_clip_atr,
            training_seed,
        )?)
    } else {
        None
    };
    let training_seconds = training_started.elapsed().as_secs_f64();
    let mut policy = build_policy(
        &dataset,
        &split_provenance,
        &means,
        &scales,
        weights,
        &backend_label,
        actual_device,
        training_seed,
        end_epoch,
        Some(&augmentation),
        transfer_initialization.as_ref(),
        optimizer_state.clone(),
    )?;
    policy.training_objective = objective.as_str().to_string();
    policy.economic_head = economic_head.clone();
    policy.expected_profit_threshold_atr = args.expected_profit_threshold_atr;
    policy.huber_delta_atr = args.huber_delta_atr;
    policy.target_clip_atr = args.target_clip_atr;
    let policy_size_bytes = serde_json::to_vec_pretty(&policy)?.len().saturating_add(1);
    let (train_symmetry_diagnostics, validation_symmetry_diagnostics) =
        if plan.symmetry_diagnostics_enabled {
            let validation_pairs = mirrored_diagnostic_pairs(&dataset, &validation_indices)?;
            (
                symmetry_diagnostics(
                    &plan.diagnostic_pairs,
                    &policy.feature_names,
                    &policy.means,
                    &policy.scales,
                    &policy.weights,
                    policy.classes,
                ),
                symmetry_diagnostics(
                    &validation_pairs,
                    &policy.feature_names,
                    &policy.means,
                    &policy.scales,
                    &policy.weights,
                    policy.classes,
                ),
            )
        } else {
            (None, None)
        };
    let metrics = TrainingMetrics {
        schema_version: "supervised-training-v1",
        policy_schema: POLICY_SCHEMA,
        trainer: "multiclass-logistic-regression",
        backend: policy.backend.clone(),
        device: policy.device.clone(),
        epochs: run_epochs,
        requested_epochs: args.epochs,
        learning_rate: args.learning_rate,
        l2: args.l2,
        seed: training_seed,
        training_seconds,
        training_objective: objective.as_str().to_string(),
        economic_head: economic_head.as_ref().map(|head| EconomicHeadSummary {
            loss: objective.as_str().to_string(),
            output_count: head.outputs,
            input_count: head.input_count,
            target_normalization: "net_pnl_usd / (causal_atr_price * contract_multiplier)"
                .to_string(),
            target_clip_atr: args.target_clip_atr,
            huber_delta_atr: args.huber_delta_atr,
            expected_profit_threshold_atr: args.expected_profit_threshold_atr,
            quantiles: head.quantiles.clone(),
            training_examples: plan
                .sampling
                .indices_for_epoch(run_epochs.saturating_sub(1))
                .len(),
            portfolio_position_states: vec![-1, 0, 1],
        }),
        policy_size_bytes,
        augmentation,
        transfer_initialization,
        feature_count: policy.feature_count,
        feature_names: policy.feature_names.clone(),
        pnl_currency: "USD",
        contract_multiplier: dataset.config.contract_multiplier,
        round_trip_cost: dataset.config.round_trip_cost,
        source_hash_sha256: dataset.source_hash.clone(),
        dataset_fingerprint_sha256: dataset.dataset_fingerprint.clone(),
        leakage_check: "passed",
        holdout_evaluated: !args.defer_holdout_evaluation,
        split_mode,
        split_provenance: split_provenance.clone(),
        epochs_this_run: run_epochs,
        start_epoch,
        total_epochs: end_epoch,
        checkpoint_every,
        optimizer_state_saved: optimizer_state.is_some(),
        checkpoints,
        train_symmetry_diagnostics,
        validation_symmetry_diagnostics,
        train: metrics_for("train", &dataset, &train_indices, &policy),
        validation: metrics_for("validation", &dataset, &validation_indices, &policy),
        holdout: (!args.defer_holdout_evaluation)
            .then(|| metrics_for("holdout", &dataset, &holdout_indices, &policy)),
        market_execution: market_execution_metrics(&dataset),
        market_metrics: market_split_metrics(
            &dataset,
            &train_indices,
            &validation_indices,
            &holdout_indices,
            &policy,
            !args.defer_holdout_evaluation,
        ),
    };
    publish_completed_run(
        &policy_path,
        &policy,
        &metrics_path,
        &metrics,
        &completion_path,
        &dataset.dataset_fingerprint,
        end_epoch,
    )?;
    println!("{}", serde_json::to_string_pretty(&metrics)?);
    Ok(())
}

fn evaluation_indices(
    dataset: &TrainingDataset,
    policy: &PolicyArtifact,
    split: &str,
) -> Result<(Vec<usize>, String)> {
    if split == "all" {
        return Ok(((0..dataset.rows.len()).collect(), "all".to_string()));
    }
    let provenance = policy
        .split_provenance
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("policy has no recorded session split; use --split all"))?;
    let session_ids = match split {
        "train" => &provenance.train_session_ids,
        "validation" => &provenance.validation_session_ids,
        "holdout" => &provenance.holdout_session_ids,
        other => bail!("unknown evaluation split `{other}`"),
    };
    let sessions = session_ids.iter().collect::<BTreeSet<_>>();
    let indices = dataset
        .rows
        .iter()
        .enumerate()
        .filter_map(|(index, row)| sessions.contains(&row.session_id).then_some(index))
        .collect::<Vec<_>>();
    if indices.is_empty() {
        bail!("evaluation split `{split}` has no rows in the input dataset");
    }
    Ok((indices, split.to_string()))
}

pub fn run_evaluate(args: EvaluateArgs) -> Result<()> {
    if !args.confidence_threshold.is_finite() || !(0.0..=1.0).contains(&args.confidence_threshold) {
        bail!("confidence_threshold must be finite and within 0..=1");
    }
    let protection_config = tick_protection_config(&args)?;
    let dataset = load_training_dataset(
        &args.input,
        args.source_root.as_deref(),
        args.allow_external_source,
    )?;
    let policy: PolicyArtifact = serde_json::from_slice(
        &std::fs::read(&args.policy)
            .with_context(|| format!("read policy {}", args.policy.display()))?,
    )
    .context("decode supervised policy")?;
    // Evaluation deliberately allows a new source/holdout artifact.  The
    // policy must still match the dataset schema, feature order, and causal
    // config, but provenance hashes are expected to differ across windows.
    validate_policy(&policy, &dataset, false)?;
    if policy.economic_head.is_some() && args.confidence_threshold > 0.0 {
        bail!(
            "confidence thresholds are not calibrated for an economic value head; use --expected-profit-threshold-atr in its training configuration"
        );
    }
    let (indices, evaluated_split) = evaluation_indices(&dataset, &policy, &args.split)?;
    let confidence_fallback = match args.confidence_fallback.as_str() {
        "hold" => None,
        "normal" => Some(1_i8),
        "invert" => Some(-1_i8),
        other => bail!("unknown confidence fallback `{other}`"),
    };
    let all = metrics_for_with_confidence_threshold(
        &evaluated_split,
        &dataset,
        &indices,
        &policy,
        args.confidence_threshold,
        confidence_fallback,
    );
    let protective_execution = protection_config
        .map(|config| {
            simulate_tick_protected(
                &dataset,
                &indices,
                &policy,
                config,
                args.confidence_threshold,
                confidence_fallback,
            )
        })
        .transpose()?;
    let metrics = EvaluationMetrics {
        schema_version: "supervised-evaluation-v1",
        policy_schema: POLICY_SCHEMA,
        input: args.input.display().to_string(),
        policy: args.policy.display().to_string(),
        evaluated_split,
        feature_count: dataset.feature_names.len(),
        pnl_currency: "USD",
        contract_multiplier: dataset.config.contract_multiplier,
        round_trip_cost: dataset.config.round_trip_cost,
        leakage_check: "passed",
        confidence_fallback: args.confidence_fallback,
        all,
        protective_execution,
    };
    if let Some(out) = args.metrics.or(args.out) {
        publish_json_no_replace(&out, &metrics)?;
    }
    println!("{}", serde_json::to_string_pretty(&metrics)?);
    Ok(())
}

fn canonical_trusted_source_root(
    requested_root: Option<&Path>,
    allow_external_source: bool,
) -> Result<PathBuf> {
    let cwd = std::env::current_dir().context("resolve supervised source working directory")?;
    let cwd = std::fs::canonicalize(&cwd).with_context(|| {
        format!(
            "canonicalize supervised source working directory {}",
            cwd.display()
        )
    })?;
    let root = requested_root.unwrap_or(cwd.as_path());
    let root = std::fs::canonicalize(root)
        .with_context(|| format!("canonicalize supervised source root {}", root.display()))?;
    if !root.is_dir() {
        bail!(
            "supervised source root {} is not a directory",
            root.display()
        );
    }
    if !root.starts_with(&cwd) && !allow_external_source {
        bail!(
            "supervised source root {} is outside the current working directory; pass --allow-external-source explicitly when an external trusted source root is required",
            root.display()
        );
    }
    Ok(root)
}

fn reject_parent_components(path: &Path) -> Result<()> {
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        bail!(
            "supervised source path `{}` contains `..`; use a contained path or pass a trusted --source-root and re-prepare the dataset",
            path.display()
        );
    }
    Ok(())
}

fn reject_symlink_components(path: &Path) -> Result<()> {
    let mut current = if path.is_absolute() {
        PathBuf::from(std::path::MAIN_SEPARATOR.to_string())
    } else {
        PathBuf::new()
    };
    for component in path.components() {
        match component {
            Component::RootDir => continue,
            Component::Prefix(prefix) => current.push(prefix.as_os_str()),
            Component::CurDir => continue,
            Component::ParentDir => {
                bail!("supervised source path `{}` contains `..`", path.display())
            }
            Component::Normal(part) => current.push(part),
        }
        if let Ok(metadata) = std::fs::symlink_metadata(&current) {
            if metadata.file_type().is_symlink() {
                bail!(
                    "supervised source path `{}` contains symlink component `{}`; refusing to follow source symlinks",
                    path.display(),
                    current.display()
                );
            }
        }
    }
    Ok(())
}

fn validate_contained_source(
    candidate: &Path,
    trusted_root: &Path,
) -> Result<Option<ResolvedSource>> {
    let metadata = match std::fs::symlink_metadata(candidate) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(error)
                .with_context(|| format!("inspect supervised source {}", candidate.display()));
        }
    };
    if metadata.file_type().is_symlink() {
        bail!(
            "supervised source {} is a symlink; refusing to follow source symlinks",
            candidate.display()
        );
    }
    if !metadata.is_file() {
        bail!(
            "supervised source {} is not a regular file",
            candidate.display()
        );
    }
    reject_parent_components(candidate)?;
    reject_symlink_components(candidate)?;
    let canonical = std::fs::canonicalize(candidate)
        .with_context(|| format!("canonicalize supervised source {}", candidate.display()))?;
    if !canonical.starts_with(trusted_root) {
        bail!(
            "supervised source {} resolves outside trusted source root {}; refusing provenance path",
            candidate.display(),
            trusted_root.display()
        );
    }
    let canonical_metadata = std::fs::symlink_metadata(&canonical).with_context(|| {
        format!(
            "inspect canonical supervised source {} after root validation",
            canonical.display()
        )
    })?;
    if canonical_metadata.file_type().is_symlink() || !canonical_metadata.is_file() {
        bail!(
            "canonical supervised source {} changed during root validation; refusing to follow it",
            canonical.display()
        );
    }
    Ok(Some(ResolvedSource {
        path: canonical,
        metadata: canonical_metadata,
    }))
}

fn resolve_source_path(
    dataset_path: &Path,
    recorded_path: &str,
    requested_root: Option<&Path>,
    allow_external_source: bool,
) -> Result<ResolvedSource> {
    let trusted_root = canonical_trusted_source_root(requested_root, allow_external_source)?;
    let recorded = PathBuf::from(recorded_path);
    reject_parent_components(&recorded)?;

    // The preparer records the CLI spelling.  Prefer the explicit trusted
    // root, then the dataset directory for portable relative artifacts, and
    // finally the process cwd for the documented workspace layout. Every
    // candidate is canonicalized and contained before it can be read.
    let mut candidates = Vec::with_capacity(3);
    if recorded.is_absolute() {
        candidates.push(recorded);
    } else {
        candidates.push(trusted_root.join(&recorded));
        if let Some(parent) = dataset_path.parent() {
            candidates.push(parent.join(&recorded));
        }
        candidates.push(recorded);
    }
    for candidate in candidates {
        if let Some(source) = validate_contained_source(&candidate, &trusted_root)? {
            return Ok(source);
        }
    }
    bail!(
        "supervised dataset source path `{recorded_path}` is unavailable under trusted source root {}; place the original Databento/NinjaTrader source under that root, or explicitly pass --source-root DIR --allow-external-source",
        trusted_root.display()
    )
}

fn timestamp_unit_hint(unit: &str) -> Option<&str> {
    match unit {
        "ns" | "us" | "ms" | "s" => Some(unit),
        // Datetime, text, date, and index sources carry their own parsing
        // semantics.  Passing their descriptive unit back to the numeric
        // parser would make an otherwise valid first-party source fail.
        _ => None,
    }
}

fn economic_bar_contexts(
    bars: &SupervisedBars,
    config: &SupervisedConfig,
) -> Result<Vec<EconomicBarContext>> {
    let timezone: Tz = config
        .session_timezone
        .parse()
        .with_context(|| format!("invalid session timezone {}", config.session_timezone))?;
    let session_keys = bars
        .timestamp_ns
        .iter()
        .map(|timestamp_ns| {
            let seconds = timestamp_ns.div_euclid(1_000_000_000);
            let nanos = timestamp_ns.rem_euclid(1_000_000_000) as u32;
            let utc = DateTime::<Utc>::from_timestamp(seconds, nanos)
                .context("source bar timestamp is outside chrono range")?;
            let local = utc.with_timezone(&timezone);
            let date = if local.hour() >= config.session_start_hour {
                local
                    .date_naive()
                    .succ_opt()
                    .context("session date exceeds chrono range")?
            } else {
                local.date_naive()
            };
            Ok::<_, anyhow::Error>(date)
        })
        .collect::<Result<Vec<_>>>()?;
    let atr_target = super::causal_indicator_values(bars, IndicatorKind::Atr, config.atr_period)?;
    let atr_fast = super::causal_indicator_values(bars, IndicatorKind::Atr, 14)?;
    let atr_slow = super::causal_indicator_values(bars, IndicatorKind::Atr, 50)?;
    let adx = super::causal_indicator_values(bars, IndicatorKind::Adx, 14)?;
    let efficiency = super::causal_indicator_values(bars, IndicatorKind::Er, 14)?;
    let ratio = atr_fast
        .iter()
        .zip(&atr_slow)
        .map(|(fast, slow)| {
            if fast.is_finite() && slow.is_finite() && *slow > f64::EPSILON {
                fast / slow
            } else {
                f64::NAN
            }
        })
        .collect::<Vec<_>>();
    let mut output = Vec::with_capacity(bars.close.len());
    let mut expansion_bars = 0usize;
    let mut compression_bars = 0usize;
    for index in 0..bars.close.len() {
        let same_session_as_previous = index > 0 && session_keys[index] == session_keys[index - 1];
        let ratio_value = ratio[index];
        let slope = if index >= 3 && ratio_value.is_finite() && ratio[index - 3].is_finite() {
            (ratio_value - ratio[index - 3]) / 3.0
        } else {
            f64::NAN
        };
        let prior_slope = if index >= 4 && slope.is_finite() && ratio[index - 4].is_finite() {
            (ratio[index - 1] - ratio[index - 4]) / 3.0
        } else {
            f64::NAN
        };
        let acceleration = slope - prior_slope;
        let cross_direction = if same_session_as_previous
            && ratio_value.is_finite()
            && ratio[index - 1].is_finite()
        {
            if ratio[index - 1] <= 1.0 && ratio_value > 1.0 {
                1
            } else if ratio[index - 1] >= 1.0 && ratio_value < 1.0 {
                -1
            } else {
                0
            }
        } else {
            0
        };
        if !same_session_as_previous {
            expansion_bars = 0;
            compression_bars = 0;
        }
        if ratio_value.is_finite() {
            if ratio_value >= 1.0 {
                expansion_bars += 1;
                compression_bars = 0;
            } else {
                compression_bars += 1;
                expansion_bars = 0;
            }
        } else {
            expansion_bars = 0;
            compression_bars = 0;
        }
        let percentile = |window: usize| {
            if !atr_fast[index].is_finite() {
                return f64::NAN;
            }
            let start = index.saturating_add(1).saturating_sub(window);
            let values = atr_fast[start..=index]
                .iter()
                .copied()
                .filter(|value| value.is_finite())
                .collect::<Vec<_>>();
            if values.is_empty() {
                return f64::NAN;
            }
            values
                .iter()
                .filter(|value| **value <= atr_fast[index])
                .count() as f64
                / values.len() as f64
        };
        output.push(EconomicBarContext {
            atr_price: atr_target[index],
            atr_ratio_14_50: ratio_value,
            atr_ratio_slope_3: slope,
            atr_ratio_acceleration: acceleration,
            atr_ratio_cross_direction: cross_direction,
            atr_expansion_bars: expansion_bars,
            atr_compression_bars: compression_bars,
            atr_percentile_100: percentile(100),
            atr_percentile_500: percentile(500),
            adx_14: adx[index],
            efficiency_ratio_14: efficiency[index],
        });
    }
    Ok(output)
}

fn generated_event_payloads(
    events: &[SupervisedEvent],
    source: &LoadedSource,
) -> Result<Vec<StoredEventPayload>> {
    events
        .iter()
        .map(|event| {
            let row = event.row_idx;
            let bars = &source.bars;
            if row >= bars.close.len() {
                bail!(
                    "generated event {} refers to source row {} outside {} bars",
                    event.event_id,
                    row,
                    bars.close.len()
                );
            }
            Ok(StoredEventPayload {
                event: event.clone(),
                entry_row_idx: row.saturating_add(1),
                event_open: bars.open[row],
                event_high: bars.high[row],
                event_low: bars.low[row],
                event_close: bars.close[row],
                event_volume: bars.volume[row],
            })
        })
        .collect()
}

fn stored_event_payloads(
    df: &DataFrame,
    feature_names: &[String],
) -> Result<Vec<StoredEventPayload>> {
    let event_ids = usize_column(df, "event_id")?;
    let session_ids = required_string_column(df, "session_id")?;
    let session_event_indices = usize_column(df, "session_event_index")?;
    let row_indices = usize_column(df, "row_idx")?;
    let timestamps = timestamp_ns_column(df, "timestamp_ns")?;
    let entry_row_indices = usize_column(df, "entry_row_idx")?;
    let raw_directions = integer_column(df, "raw_direction")?;
    let decision_prices = float_column(df, "decision_price")?;
    let interval_end_prices = float_column(df, "interval_end_price")?;
    let interval_end_rows = usize_column(df, "interval_end_row_idx")?;
    let terminal_events = bool_column(df, "terminal_event")?;
    let event_opens = float_column(df, "event_open")?;
    let event_highs = float_column(df, "event_high")?;
    let event_lows = float_column(df, "event_low")?;
    let event_closes = float_column(df, "event_close")?;
    let event_volumes = float_column(df, "event_volume")?;
    let action_value_normals = float_column(df, "action_value_normal")?;
    let action_value_skips = float_column(df, "action_value_skip")?;
    let action_value_inverts = float_column(df, "action_value_invert")?;
    let label_actions = integer_column(df, "label_action")?;
    let label_names = required_string_column(df, "label_name")?;
    let oracle_positions_before = integer_column(df, "oracle_position_before")?;
    let oracle_positions_after = integer_column(df, "oracle_position_after")?;
    let oracle_values = float_column(df, "oracle_value")?;
    let feature_columns = feature_names
        .iter()
        .map(|name| float_column(df, name))
        .collect::<Result<Vec<_>>>()?;

    let row_count = event_ids.len();
    for (name, values) in [
        ("session_id", session_ids.len()),
        ("session_event_index", session_event_indices.len()),
        ("row_idx", row_indices.len()),
        ("timestamp_ns", timestamps.len()),
        ("entry_row_idx", entry_row_indices.len()),
        ("raw_direction", raw_directions.len()),
        ("decision_price", decision_prices.len()),
        ("interval_end_price", interval_end_prices.len()),
        ("interval_end_row_idx", interval_end_rows.len()),
        ("terminal_event", terminal_events.len()),
        ("event_open", event_opens.len()),
        ("event_high", event_highs.len()),
        ("event_low", event_lows.len()),
        ("event_close", event_closes.len()),
        ("event_volume", event_volumes.len()),
        ("action_value_normal", action_value_normals.len()),
        ("action_value_skip", action_value_skips.len()),
        ("action_value_invert", action_value_inverts.len()),
        ("label_action", label_actions.len()),
        ("label_name", label_names.len()),
        ("oracle_position_before", oracle_positions_before.len()),
        ("oracle_position_after", oracle_positions_after.len()),
        ("oracle_value", oracle_values.len()),
    ] {
        if values != row_count {
            bail!("dataset event column {name} length {values} does not match {row_count}");
        }
    }
    if feature_columns
        .iter()
        .any(|values| values.len() != row_count)
    {
        bail!("dataset feature column length does not match event rows");
    }

    let mut rows = Vec::with_capacity(row_count);
    for index in 0..row_count {
        let features = feature_names
            .iter()
            .zip(feature_columns.iter())
            .map(|(name, values)| (name.clone(), values[index]))
            .collect::<BTreeMap<_, _>>();
        rows.push(StoredEventPayload {
            event: SupervisedEvent {
                event_id: event_ids[index],
                session_id: session_ids[index].clone(),
                session_event_index: session_event_indices[index],
                row_idx: row_indices[index],
                timestamp_ns: timestamps[index],
                raw_direction: raw_directions[index],
                decision_price: decision_prices[index],
                interval_end_price: interval_end_prices[index],
                interval_end_row_idx: interval_end_rows[index],
                terminal_event: terminal_events[index],
                features,
                action_value_normal: action_value_normals[index],
                action_value_skip: action_value_skips[index],
                action_value_invert: action_value_inverts[index],
                label_action: label_actions[index],
                label_name: label_names[index].clone(),
                oracle_position_before: oracle_positions_before[index],
                oracle_position_after: oracle_positions_after[index],
                oracle_value: oracle_values[index],
            },
            entry_row_idx: entry_row_indices[index],
            event_open: event_opens[index],
            event_high: event_highs[index],
            event_low: event_lows[index],
            event_close: event_closes[index],
            event_volume: event_volumes[index],
        });
    }
    Ok(rows)
}

fn compare_event_payloads(
    stored: &[StoredEventPayload],
    regenerated: &[StoredEventPayload],
) -> Result<()> {
    if stored.len() != regenerated.len() {
        bail!(
            "supervised dataset event count {} does not match regenerated first-party event count {}; refusing modified event rows",
            stored.len(),
            regenerated.len()
        );
    }
    for (index, (stored, regenerated)) in stored.iter().zip(regenerated.iter()).enumerate() {
        if stored != regenerated {
            bail!(
                "supervised dataset event payload mismatch at row {} (event_id {}); a feature, value, label, index, or source-bar audit field was modified",
                index,
                stored.event.event_id
            );
        }
    }
    Ok(())
}

fn verify_source_hash(source_path: &Path, expected_hash: &str) -> Result<()> {
    let actual_hash = super::sha256_file(source_path)
        .with_context(|| format!("hash supervised dataset source {}", source_path.display()))?;
    if actual_hash != expected_hash {
        bail!(
            "supervised dataset source hash mismatch for {}; the original source was modified or the provenance is forged",
            source_path.display()
        );
    }
    Ok(())
}

fn source_snapshot_slot(source_path: &Path) -> String {
    source_path
        .extension()
        .and_then(|extension| extension.to_str())
        .filter(|extension| !extension.is_empty())
        .map(|extension| format!("source.snapshot.{extension}"))
        .unwrap_or_else(|| "source.snapshot".to_string())
}

fn validate_recomputed_dataset_integrity(
    dataset_path: &Path,
    df: &DataFrame,
    config: &SupervisedConfig,
    feature_names: &[String],
    provenance: &EventDatasetProvenance,
    source_hash: &str,
    dataset_fingerprint: &str,
    recorded_source_path: &str,
    source_root: Option<&Path>,
    allow_external_source: bool,
) -> Result<super::LoadedSource> {
    let resolved_source = resolve_source_path(
        dataset_path,
        recorded_source_path,
        source_root,
        allow_external_source,
    )?;
    let source_path = &resolved_source.path;

    // The path has passed the trusted-root and symlink-component checks.  Do
    // not reopen it for any integrity-sensitive operation, though: a writer
    // can replace a regular file or a parent directory immediately after
    // those checks.  The no-follow identity check in snapshot_source either
    // captures the validated inode or fails closed; all subsequent hashing,
    // parsing, and fingerprinting uses the private snapshot.
    let source_snapshot = PrivateResumeSnapshot::create(&std::env::temp_dir())?;
    let source_snapshot_path = source_snapshot.snapshot_source(
        source_path,
        &resolved_source.metadata,
        "supervised dataset source",
        &source_snapshot_slot(source_path),
    )?;
    verify_source_hash(&source_snapshot_path, source_hash)?;
    if provenance.source_hash_sha256 != source_hash {
        bail!("supervised provenance source hash does not match the dataset source hash");
    }
    if let Some(provenance_source_path) = provenance.source_path.as_deref()
        && provenance_source_path != recorded_source_path
    {
        bail!("supervised provenance source path disagrees with the source_path column");
    }

    let timestamp_unit = timestamp_unit_hint(&provenance.timestamp_unit);
    let regenerated_source = super::load_source(
        &source_snapshot_path,
        timestamp_unit,
        provenance.index_timestamp_fallback,
        &config.session_timezone,
        &config.bar_kind,
        config.bar_value,
        provenance.raw_price_scale,
        provenance.tick_size,
    )
    .with_context(|| {
        format!(
            "re-read first-party supervised source {} for causal integrity validation",
            source_path.display()
        )
    })?;

    if regenerated_source.timestamp_source != provenance.timestamp_source
        || regenerated_source.timestamp_unit != provenance.timestamp_unit
        || regenerated_source.timestamp_timezone != provenance.timestamp_timezone
        || regenerated_source.index_timestamp_fallback != provenance.index_timestamp_fallback
        || regenerated_source.source_row_count != provenance.source_row_count
        || regenerated_source.raw_price_scale != provenance.raw_price_scale
    {
        bail!(
            "supervised source loader metadata differs from the stored provenance; re-prepare the dataset instead of trusting forged metadata"
        );
    }

    let regenerated_events = super::retain_complete_sessions(
        super::prepare_events(&regenerated_source.bars, config)
            .context("regenerate causal supervised events from the original source")?,
        &regenerated_source.bars,
        config,
    )?;
    if regenerated_events.is_empty() {
        bail!(
            "regenerated supervised source produced no complete-session events; refusing the dataset"
        );
    }
    let regenerated_fingerprint = super::dataset_fingerprint(
        &source_snapshot_path,
        &regenerated_source,
        config,
        &regenerated_events,
    )?;
    if regenerated_fingerprint != dataset_fingerprint
        || provenance.dataset_fingerprint_sha256 != regenerated_fingerprint
    {
        bail!(
            "supervised dataset fingerprint does not match events regenerated from the original source; refusing modified feature/value rows"
        );
    }

    let stored_payloads = stored_event_payloads(df, feature_names)?;
    let regenerated_payloads = generated_event_payloads(&regenerated_events, &regenerated_source)?;
    compare_event_payloads(&stored_payloads, &regenerated_payloads)?;
    Ok(regenerated_source)
}

fn load_training_dataset(
    path: &Path,
    source_root: Option<&Path>,
    allow_external_source: bool,
) -> Result<TrainingDataset> {
    let df = ParquetReader::new(File::open(path)?).finish()?;
    let schema = required_string_column(&df, "schema_version")?;
    if schema
        .iter()
        .any(|value| value != SUPERVISED_DATASET_SCHEMA)
    {
        bail!("input is not a {SUPERVISED_DATASET_SCHEMA} parquet");
    }
    let label_schema = required_string_column(&df, "label_schema")?;
    if label_schema
        .iter()
        .any(|value| value != SUPERVISED_LABEL_SCHEMA)
    {
        bail!("input uses an unsupported label schema");
    }
    let feature_schema = required_consistent_string_column(&df, "feature_schema")?;
    let feature_names = feature_schema
        .split(',')
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToString::to_string)
        .collect::<Vec<_>>();
    if feature_names.is_empty() {
        bail!("supervised dataset has no configured features");
    }
    reject_label_or_future_features(&feature_names)?;
    for name in &feature_names {
        if df.column(name).is_err() {
            bail!("dataset feature schema refers to missing column `{name}`");
        }
    }
    let config_json = required_consistent_string_column(&df, "config_json")?;
    let config_value: serde_json::Value =
        serde_json::from_str(&config_json).context("decode supervised config_json")?;
    let config: SupervisedConfig =
        serde_json::from_value(config_value.clone()).context("decode supervised config_json")?;
    config.validate()?;
    // The generated config is the feature registry. Re-serializing and
    // comparing the JSON value rejects omitted/defaulted or unknown fields
    // that serde would otherwise silently accept from an external parquet.
    if config_value != serde_json::to_value(&config)? {
        bail!(
            "config_json is not the exact first-party supervised feature/config registry; unknown or inconsistent metadata is not trusted"
        );
    }
    if config.feature_schema() != feature_schema {
        bail!("dataset feature_schema does not match its resolved config_json");
    }
    if config.feature_names() != feature_names {
        bail!("dataset feature_schema does not match the ordered feature registry");
    }
    // PnL metrics must carry their unit metadata in the parquet itself. This
    // deliberately rejects pre-unit-fix artifacts instead of allowing a raw
    // price-unit result to enter a training report that calls it USD.
    if df.column("pnl_currency").is_err()
        || df.column("contract_multiplier").is_err()
        || df.column("round_trip_cost").is_err()
    {
        bail!(
            "supervised dataset lacks PnL unit metadata; it was prepared by an older raw-unit pipeline and must be re-prepared"
        );
    }
    let pnl_currency = required_consistent_string_column(&df, "pnl_currency")?;
    if pnl_currency != "USD" {
        bail!("unsupported supervised PnL currency `{pnl_currency}`; expected USD");
    }
    let stored_contract_multiplier = required_consistent_f64_column(&df, "contract_multiplier")?;
    if (stored_contract_multiplier - config.contract_multiplier).abs() > 1e-9 {
        bail!(
            "dataset contract_multiplier {} disagrees with config_json {}; re-prepare the dataset",
            stored_contract_multiplier,
            config.contract_multiplier
        );
    }
    let stored_round_trip_cost = required_consistent_f64_column(&df, "round_trip_cost")?;
    if (stored_round_trip_cost - config.round_trip_cost).abs() > 1e-9 {
        bail!(
            "dataset round_trip_cost {} disagrees with config_json {}; re-prepare the dataset",
            stored_round_trip_cost,
            config.round_trip_cost
        );
    }
    let leakage_check = required_consistent_string_column(&df, "leakage_check")?;
    if leakage_check != "passed" {
        bail!(
            "dataset leakage_check must be `passed`; externally supplied or unverified event data is not trusted"
        );
    }
    let provenance_json = required_consistent_string_column(&df, "provenance_json")?;
    let provenance: EventDatasetProvenance = serde_json::from_str(&provenance_json)
        .context("decode first-party supervised provenance_json")?;
    let recorded_source_path = required_consistent_string_column(&df, "source_path")?;
    let source_hash_values = required_string_column(&df, "source_hash_sha256")?;
    let source_hash = source_hash_values.first().cloned().unwrap_or_default();
    if source_hash.is_empty() {
        bail!("dataset is missing source_hash_sha256");
    }
    if source_hash_values.iter().any(|value| value != &source_hash) {
        bail!("dataset contains mixed source hashes");
    }
    let dataset_fingerprint_values = required_string_column(&df, "dataset_fingerprint_sha256")?;
    let dataset_fingerprint = dataset_fingerprint_values
        .first()
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("dataset is missing dataset_fingerprint_sha256"))?;
    if dataset_fingerprint.is_empty()
        || dataset_fingerprint_values
            .iter()
            .any(|value| value != &dataset_fingerprint)
    {
        bail!("dataset contains an invalid or mixed dataset fingerprint");
    }
    let timestamp_source = required_consistent_string_column(&df, "timestamp_source")?;
    let timestamp_unit = required_consistent_string_column(&df, "timestamp_unit")?;
    let timestamp_timezone = required_consistent_string_column(&df, "timestamp_timezone")?;
    let index_timestamp_fallback =
        required_consistent_bool_column(&df, "index_timestamp_fallback")?;
    let raw_price_scale = required_consistent_f64_column(&df, "raw_price_scale")?;
    let bar_kind = required_consistent_string_column(&df, "bar_kind")?;
    let bar_value = required_consistent_f64_column(&df, "bar_value")?;
    let source_row_count = required_consistent_i64_column(&df, "source_row_count")?;
    validate_event_dataset_provenance(
        &provenance,
        &config,
        &source_hash,
        &dataset_fingerprint,
        &timestamp_source,
        &timestamp_unit,
        &timestamp_timezone,
        index_timestamp_fallback,
        raw_price_scale,
        &bar_kind,
        bar_value,
        source_row_count,
    )?;
    let regenerated_source = validate_recomputed_dataset_integrity(
        path,
        &df,
        &config,
        &feature_names,
        &provenance,
        &source_hash,
        &dataset_fingerprint,
        &recorded_source_path,
        source_root,
        allow_external_source,
    )?;
    let economic_contexts = economic_bar_contexts(&regenerated_source.bars, &config)?;
    let session_ids = required_string_column(&df, "session_id")?;
    let instrument = required_consistent_string_column(&df, "instrument")?;
    let contract = required_consistent_string_column(&df, "contract")?;
    let market_id = format!("{instrument}:{contract}");
    let raw_direction = integer_column(&df, "raw_direction")?;
    let label_action = integer_column(&df, "label_action")?;
    let row_indices = usize_column(&df, "row_idx")?;
    let entry_row_indices = usize_column(&df, "entry_row_idx")?;
    let oracle_positions_before = integer_column(&df, "oracle_position_before")?;
    let action_value_normal = float_column(&df, "action_value_normal")?;
    let action_value_skip = float_column(&df, "action_value_skip")?;
    let action_value_invert = float_column(&df, "action_value_invert")?;
    let decision_price = float_column(&df, "decision_price")?;
    let interval_end_price = float_column(&df, "interval_end_price")?;
    let interval_end_row_idx = usize_column(&df, "interval_end_row_idx")?;
    let terminal_event = bool_column(&df, "terminal_event")?;
    let timestamp_ns = timestamp_ns_column(&df, "timestamp_ns")?;
    let feature_columns = feature_names
        .iter()
        .map(|name| float_column(&df, name))
        .collect::<Result<Vec<_>>>()?;
    let row_count = session_ids.len();
    for (name, values) in [
        ("raw_direction", raw_direction.len()),
        ("label_action", label_action.len()),
        ("row_idx", row_indices.len()),
        ("entry_row_idx", entry_row_indices.len()),
        ("oracle_position_before", oracle_positions_before.len()),
        ("action_value_normal", action_value_normal.len()),
        ("action_value_skip", action_value_skip.len()),
        ("action_value_invert", action_value_invert.len()),
        ("decision_price", decision_price.len()),
        ("interval_end_price", interval_end_price.len()),
        ("interval_end_row_idx", interval_end_row_idx.len()),
        ("terminal_event", terminal_event.len()),
        ("timestamp_ns", timestamp_ns.len()),
    ] {
        if values != row_count {
            bail!("dataset column {name} length {values} does not match {row_count}");
        }
    }
    validate_event_timestamps(&timestamp_ns)?;
    let mut rows = Vec::with_capacity(row_count);
    for index in 0..row_count {
        let features = feature_columns
            .iter()
            .map(|values| values[index])
            .collect::<Vec<_>>();
        if features.iter().any(|value| !value.is_finite()) {
            bail!("non-finite training feature at row {index}");
        }
        if config.label_mode.class_index(label_action[index]).is_none() {
            if config.label_mode.includes_skip() {
                bail!("label_action at row {index} must be -1, 0, or 1");
            }
            bail!("label_action at row {index} must be -1 or 1 for normal-invert mode");
        }
        if ![-1, 1].contains(&raw_direction[index]) {
            bail!("raw_direction at row {index} must be -1 or 1");
        }
        if ![-1, 0, 1].contains(&oracle_positions_before[index]) {
            bail!("oracle_position_before at row {index} must be -1, 0, or 1");
        }
        let source_row = row_indices[index];
        let economic_context = economic_contexts.get(source_row).copied().ok_or_else(|| {
            anyhow::anyhow!("event row {source_row} is outside the verified source bars")
        })?;
        if !economic_context.atr_price.is_finite() || economic_context.atr_price <= 0.0 {
            bail!("event row {source_row} has no causal ATR scale for economic targets");
        }
        rows.push(TrainingRow {
            market_id: market_id.clone(),
            session_id: session_ids[index].clone(),
            timestamp_ns: timestamp_ns[index],
            row_idx: row_indices[index],
            entry_row_idx: entry_row_indices[index],
            raw_direction: raw_direction[index],
            label_action: label_action[index],
            oracle_position_before: oracle_positions_before[index],
            oracle_action_values: [
                action_value_normal[index],
                action_value_skip[index],
                action_value_invert[index],
            ],
            decision_price: decision_price[index],
            interval_end_price: interval_end_price[index],
            interval_end_row_idx: interval_end_row_idx[index],
            terminal_event: terminal_event[index],
            contract_multiplier: config.contract_multiplier,
            round_trip_cost: config.round_trip_cost,
            economic_context,
            features,
        });
    }
    if rows.is_empty() {
        bail!("supervised dataset has zero events");
    }
    Ok(TrainingDataset {
        feature_names,
        config,
        rows,
        source_bars: regenerated_source.bars,
        raw_trades: regenerated_source.raw_trades,
        raw_trade_bar_end_indices: regenerated_source.raw_trade_bar_end_indices,
        tick_size: regenerated_source.tick_size,
        source_count: 1,
        source_hash,
        dataset_fingerprint,
    })
}

fn combine_training_datasets(mut datasets: Vec<TrainingDataset>) -> Result<TrainingDataset> {
    if datasets.is_empty() {
        bail!("at least one prepared training dataset is required");
    }
    if datasets.len() == 1 {
        return Ok(datasets.pop().expect("one dataset exists"));
    }
    datasets.sort_by(|left, right| {
        let left_start = left
            .source_bars
            .timestamp_ns
            .first()
            .copied()
            .unwrap_or(i64::MAX);
        let right_start = right
            .source_bars
            .timestamp_ns
            .first()
            .copied()
            .unwrap_or(i64::MAX);
        left_start
            .cmp(&right_start)
            .then_with(|| left.rows[0].market_id.cmp(&right.rows[0].market_id))
            .then_with(|| left.source_hash.cmp(&right.source_hash))
    });
    let mut combined = datasets.remove(0);
    if !combined.config.require_dimensionless_features {
        bail!(
            "combined-market training requires require_dimensionless_features=true so raw instrument price levels cannot dominate the shared model"
        );
    }
    let mut digest = Sha256::new();
    digest.update(combined.source_hash.as_bytes());
    digest.update([0]);
    digest.update(combined.dataset_fingerprint.as_bytes());
    let mut source_count = combined.source_count;
    for dataset in datasets {
        if dataset.feature_names != combined.feature_names
            || !policy_configs_compatible_for_evaluation(&combined.config, &dataset.config)
        {
            bail!(
                "combined-market datasets must share ordered features, label rules, bar/session settings, and dimensionless normalization; only contract multiplier and round-trip cost may differ"
            );
        }
        digest.update([0]);
        digest.update(dataset.source_hash.as_bytes());
        digest.update([0]);
        digest.update(dataset.dataset_fingerprint.as_bytes());
        source_count = source_count.saturating_add(dataset.source_count);
        combined.rows.extend(dataset.rows);
    }
    combined.rows.sort_by(|left, right| {
        left.timestamp_ns
            .cmp(&right.timestamp_ns)
            .then_with(|| left.market_id.cmp(&right.market_id))
            .then_with(|| left.session_id.cmp(&right.session_id))
    });
    if combined.rows.windows(2).any(|pair| {
        pair[0].market_id == pair[1].market_id
            && pair[0].session_id == pair[1].session_id
            && pair[0].timestamp_ns == pair[1].timestamp_ns
    }) {
        bail!("combined-market inputs contain overlapping event rows for the same market/session");
    }
    combined.source_hash = format!("{:x}", digest.clone().finalize());
    digest.update(combined.source_hash.as_bytes());
    combined.dataset_fingerprint = format!("{:x}", digest.finalize());
    combined.source_count = source_count;
    Ok(combined)
}

fn dataset_sessions_for_indices(dataset: &TrainingDataset, indices: &[usize]) -> usize {
    indices
        .iter()
        .filter_map(|index| dataset.rows.get(*index).map(|row| row.session_id.as_str()))
        .collect::<BTreeSet<_>>()
        .len()
}

fn mirrored_bars_through_row(
    dataset: &TrainingDataset,
    endpoint_row: usize,
    reference_price: f64,
) -> Result<SupervisedBars> {
    if endpoint_row >= dataset.source_bars.close.len() {
        bail!("mirror endpoint exceeds the verified source bars");
    }
    if let Some(raw_trades) = &dataset.raw_trades {
        let bar_ends = dataset.raw_trade_bar_end_indices.as_ref().ok_or_else(|| {
            anyhow::anyhow!("verified raw-trade source has no per-bar trade boundaries")
        })?;
        if bar_ends.len() != dataset.source_bars.close.len() {
            bail!("raw-trade bar boundary metadata does not match reconstructed bars");
        }
        let retained_trade_count =
            super::raw_trade_prefix_len_for_bar(bar_ends, endpoint_row, raw_trades.price.len())?;
        if retained_trade_count < 2 {
            bail!("mirror segment has fewer than two raw trades before its boundary");
        }
        let segment = super::RawTradeData {
            timestamp_ns: raw_trades.timestamp_ns[..retained_trade_count].to_vec(),
            price: raw_trades.price[..retained_trade_count].to_vec(),
            size: raw_trades.size[..retained_trade_count].to_vec(),
        };
        super::mirror_and_reaggregate_raw_trades(
            &segment,
            reference_price,
            dataset.tick_size,
            &dataset.config.session_timezone,
            &dataset.config.bar_kind,
            dataset.config.bar_value,
        )
    } else {
        let bars = &dataset.source_bars;
        let segment = SupervisedBars {
            open: bars.open[..=endpoint_row].to_vec(),
            high: bars.high[..=endpoint_row].to_vec(),
            low: bars.low[..=endpoint_row].to_vec(),
            close: bars.close[..=endpoint_row].to_vec(),
            volume: bars.volume[..=endpoint_row].to_vec(),
            timestamp_ns: bars.timestamp_ns[..=endpoint_row].to_vec(),
        };
        vertically_mirror_bars(&segment, reference_price, dataset.tick_size)
    }
}

fn mirrored_diagnostic_pairs(
    dataset: &TrainingDataset,
    indices: &[usize],
) -> Result<Vec<MirrorDiagnosticPair>> {
    if dataset.source_count > 1 {
        bail!("symmetry diagnostics require one verified market source");
    }
    let reference_price = dataset
        .raw_trades
        .as_ref()
        .and_then(|trades| trades.price.first())
        .or_else(|| dataset.source_bars.open.first())
        .copied()
        .ok_or_else(|| anyhow::anyhow!("verified source has no reference price"))?;
    let endpoint_row = indices
        .iter()
        .filter_map(|index| dataset.rows.get(*index).map(|row| row.interval_end_row_idx))
        .max()
        .ok_or_else(|| anyhow::anyhow!("symmetry diagnostics have no event rows"))?;
    let mirrored_bars = mirrored_bars_through_row(dataset, endpoint_row, reference_price)?;
    let mirrored_events = super::retain_complete_sessions(
        super::prepare_events(&mirrored_bars, &dataset.config)?,
        &mirrored_bars,
        &dataset.config,
    )?;
    let mirrored_by_key = mirrored_events
        .into_iter()
        .map(|event| ((event.session_id.clone(), event.timestamp_ns), event))
        .collect::<BTreeMap<_, _>>();
    indices
        .iter()
        .map(|index| {
            let original = dataset
                .rows
                .get(*index)
                .ok_or_else(|| anyhow::anyhow!("diagnostic index {index} is out of bounds"))?;
            let mirrored = mirrored_by_key
                .get(&(original.session_id.clone(), original.timestamp_ns))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "mirrored source has no diagnostic event for {} at {}",
                        original.session_id,
                        original.timestamp_ns
                    )
                })?;
            Ok(MirrorDiagnosticPair {
                original_features: original.features.clone(),
                mirrored_features: mirrored.feature_values(&dataset.feature_names)?,
                original_label_action: original.label_action,
                mirrored_label_action: mirrored.label_action,
            })
        })
        .collect()
}

fn training_plan(
    dataset: &TrainingDataset,
    train_indices: &[usize],
    mode: &str,
    mirror_fraction: f64,
    seed: u64,
    equal_compute: bool,
    symmetry_weight: f64,
    symmetry_loss: &str,
    diagnose_symmetry: bool,
) -> Result<TrainingPlan> {
    if !mirror_fraction.is_finite() || !(0.0..=1.0).contains(&mirror_fraction) {
        bail!("mirror_fraction must be finite and within 0..=1");
    }
    if !["subset", "complete", "online"].contains(&mode) {
        bail!("mirror_mode must be subset, complete, or online");
    }
    if mode != "subset" && mirror_fraction != 0.0 {
        bail!("mirror_fraction is only used with --mirror-mode subset");
    }
    if equal_compute && mode != "complete" {
        bail!("--equal-compute is only valid with --mirror-mode complete");
    }
    if !symmetry_weight.is_finite() || symmetry_weight < 0.0 {
        bail!("symmetry_weight must be finite and non-negative");
    }
    parse_symmetry_loss(symmetry_loss)?;
    let original_count = train_indices.len();
    if original_count == 0 {
        bail!("training split is empty");
    }
    let symmetry_diagnostics_enabled = diagnose_symmetry
        || mirror_fraction > 0.0
        || symmetry_weight > 0.0
        || mode == "complete"
        || mode == "online";
    if mode == "subset"
        && mirror_fraction == 0.0
        && symmetry_weight == 0.0
        && !symmetry_diagnostics_enabled
    {
        return Ok(TrainingPlan {
            dataset: dataset.clone(),
            scaler_indices: train_indices.to_vec(),
            sampling: EpochSampling::Fixed(train_indices.to_vec()),
            symmetry_pairs: Vec::new(),
            diagnostic_pairs: Vec::new(),
            symmetry_diagnostics_enabled: false,
            summary: MirrorAugmentationSummary {
                mode: mode.to_string(),
                requested_mirror_fraction: 0.0,
                reference_price: None,
                original_training_rows: original_count,
                mirrored_training_rows: 0,
                training_samples_per_epoch: original_count,
                equal_compute_budget: false,
                training_data_fraction: 1.0,
                training_session_count: dataset_sessions_for_indices(dataset, train_indices),
                symmetry_weight,
                symmetry_loss: symmetry_loss.to_string(),
                symmetry_pairs_used: 0,
                symmetry_pairs_skipped_for_label_disagreement: 0,
                mirror_label_agreements: 0,
                mirror_label_disagreements: 0,
                selected_mirror_label_agreements: 0,
                selected_mirror_label_disagreements: 0,
                mirror_label_agreement_rate: None,
                symmetry_forward_pairs_per_epoch: 0,
                validation_and_holdout_mirrored: false,
            },
        });
    }
    if dataset.source_count > 1 {
        bail!(
            "mirroring and symmetry regularization require a single verified market source segment; prepare separate single-market runs for these experiments"
        );
    }

    let reference_price = dataset
        .raw_trades
        .as_ref()
        .and_then(|trades| trades.price.first())
        .or_else(|| dataset.source_bars.open.first())
        .copied()
        .ok_or_else(|| anyhow::anyhow!("validated source has no first-bar reference price"))?;
    let training_sessions = train_indices
        .iter()
        .map(|index| dataset.rows[*index].session_id.as_str())
        .collect::<BTreeSet<_>>();
    let training_end_row = train_indices
        .iter()
        .filter_map(|index| {
            let row = &dataset.rows[*index];
            (row.terminal_event && training_sessions.contains(row.session_id.as_str()))
                .then_some(row.interval_end_row_idx)
        })
        .max()
        .ok_or_else(|| anyhow::anyhow!("training sessions have no terminal label horizon"))?;
    if training_end_row >= dataset.source_bars.close.len() {
        bail!("training terminal horizon exceeds the verified source bars");
    }
    // Crop at the final training session's label endpoint. Feature warmup and
    // earlier training history remain available, while no validation/holdout
    // bar is passed through the synthetic feature/label pipeline.
    let mirrored_bars = mirrored_bars_through_row(dataset, training_end_row, reference_price)?;
    // Recompute every feature and label from mirrored OHLCV. In particular,
    // labels are never copied from the original: real execution asymmetries
    // are allowed to produce legitimate disagreements.
    let mirrored_events = super::retain_complete_sessions(
        super::prepare_events(&mirrored_bars, &dataset.config)?,
        &mirrored_bars,
        &dataset.config,
    )?;
    let mirrored_economic_contexts = economic_bar_contexts(&mirrored_bars, &dataset.config)?;
    let mirrored_by_key = mirrored_events
        .into_iter()
        .map(|event| ((event.session_id.clone(), event.timestamp_ns), event))
        .collect::<BTreeMap<_, _>>();
    let mut original_training_rows = Vec::with_capacity(original_count);
    let mut mirrored_training_rows = Vec::with_capacity(original_count);
    for index in train_indices {
        let original = dataset
            .rows
            .get(*index)
            .ok_or_else(|| anyhow::anyhow!("training index {index} is outside the dataset"))?;
        let mirrored_event = mirrored_by_key
            .get(&(original.session_id.clone(), original.timestamp_ns))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "mirrored source has no event matching training session {} at {}",
                    original.session_id,
                    original.timestamp_ns
                )
            })?;
        original_training_rows.push(original.clone());
        mirrored_training_rows.push(TrainingRow {
            market_id: original.market_id.clone(),
            session_id: mirrored_event.session_id.clone(),
            timestamp_ns: mirrored_event.timestamp_ns,
            row_idx: mirrored_event.row_idx,
            entry_row_idx: mirrored_event.row_idx + 1,
            raw_direction: mirrored_event.raw_direction,
            label_action: mirrored_event.label_action,
            oracle_position_before: mirrored_event.oracle_position_before,
            oracle_action_values: [
                mirrored_event.action_value_normal,
                mirrored_event.action_value_skip,
                mirrored_event.action_value_invert,
            ],
            decision_price: mirrored_event.decision_price,
            interval_end_price: mirrored_event.interval_end_price,
            interval_end_row_idx: mirrored_event.interval_end_row_idx,
            terminal_event: mirrored_event.terminal_event,
            contract_multiplier: original.contract_multiplier,
            round_trip_cost: original.round_trip_cost,
            economic_context: *mirrored_economic_contexts
                .get(mirrored_event.row_idx)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "mirrored event row {} is outside mirrored bars",
                        mirrored_event.row_idx
                    )
                })?,
            features: mirrored_event.feature_values(&dataset.feature_names)?,
        });
    }
    let symmetry_pairs = if symmetry_weight > 0.0 {
        original_training_rows
            .iter()
            .zip(&mirrored_training_rows)
            .filter(|(original, mirrored)| original.label_action == mirrored.label_action)
            .map(|(original, mirrored)| (original.features.clone(), mirrored.features.clone()))
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let symmetry_pair_disagreements = if symmetry_weight > 0.0 {
        original_count - symmetry_pairs.len()
    } else {
        0
    };
    let diagnostic_pairs = if symmetry_diagnostics_enabled {
        original_training_rows
            .iter()
            .zip(&mirrored_training_rows)
            .map(|(original, mirrored)| MirrorDiagnosticPair {
                original_features: original.features.clone(),
                mirrored_features: mirrored.features.clone(),
                original_label_action: original.label_action,
                mirrored_label_action: mirrored.label_action,
            })
            .collect()
    } else {
        Vec::new()
    };

    let candidate_agreements = original_training_rows
        .iter()
        .zip(&mirrored_training_rows)
        .filter(|(original, mirrored)| original.label_action == mirrored.label_action)
        .count();
    let (rows, scaler_indices, sampling, mirror_count, selected_agreements, requested_fraction) =
        match mode {
            "subset" => {
                // A–D replace a deterministic subset of original rows by
                // paired synthetic rows, keeping sample count and updates
                // constant.
                let mirror_count = ((original_count as f64 * mirror_fraction).round() as usize)
                    .min(original_count);
                let mut order = (0..original_count).collect::<Vec<_>>();
                let mut random_state = seed ^ 0x4d49_5252_4f52_0001;
                for index in (1..order.len()).rev() {
                    let swap_index = (splitmix64_next(&mut random_state) as usize) % (index + 1);
                    order.swap(index, swap_index);
                }
                let selected = order
                    .into_iter()
                    .take(mirror_count)
                    .collect::<BTreeSet<_>>();
                let mut rows = Vec::with_capacity(original_count);
                let mut agreements = 0;
                for index in 0..original_count {
                    if selected.contains(&index) {
                        if original_training_rows[index].label_action
                            == mirrored_training_rows[index].label_action
                        {
                            agreements += 1;
                        }
                        rows.push(mirrored_training_rows[index].clone());
                    } else {
                        rows.push(original_training_rows[index].clone());
                    }
                }
                (
                    rows,
                    (0..original_count).collect(),
                    EpochSampling::Fixed((0..original_count).collect()),
                    mirror_count,
                    agreements,
                    mirror_fraction,
                )
            }
            "complete" => {
                let mut rows = original_training_rows;
                rows.extend(mirrored_training_rows);
                let all = (0..rows.len()).collect::<Vec<_>>();
                (
                    rows,
                    all.clone(),
                    EpochSampling::Fixed(all),
                    original_count,
                    candidate_agreements,
                    0.5,
                )
            }
            "online" => {
                let mut rows = original_training_rows;
                rows.extend(mirrored_training_rows);
                (
                    rows,
                    (0..(original_count * 2)).collect(),
                    EpochSampling::OnlineMirror {
                        original_count,
                        seed: seed ^ 0x4f4e_4c49_4e45_0001,
                    },
                    original_count,
                    candidate_agreements,
                    0.5,
                )
            }
            _ => unreachable!("mirror mode was validated above"),
        };
    let mut fit_dataset = dataset.clone();
    fit_dataset.rows = rows;
    let selected_disagreements = mirror_count.saturating_sub(selected_agreements);
    let disagreements = original_count.saturating_sub(candidate_agreements);
    let training_samples_per_epoch = match &sampling {
        EpochSampling::Fixed(indices) => indices.len(),
        EpochSampling::OnlineMirror { original_count, .. } => *original_count,
    };
    let symmetry_forward_pairs_per_epoch = if symmetry_weight > 0.0 {
        symmetry_pairs.len()
    } else {
        0
    };
    Ok(TrainingPlan {
        dataset: fit_dataset,
        scaler_indices,
        sampling,
        symmetry_pairs,
        diagnostic_pairs,
        symmetry_diagnostics_enabled,
        summary: MirrorAugmentationSummary {
            mode: mode.to_string(),
            requested_mirror_fraction: requested_fraction,
            reference_price: Some(reference_price),
            original_training_rows: if mode == "complete" || mode == "online" {
                original_count
            } else {
                original_count - mirror_count
            },
            mirrored_training_rows: mirror_count,
            training_samples_per_epoch,
            equal_compute_budget: equal_compute,
            training_data_fraction: 1.0,
            training_session_count: dataset_sessions_for_indices(dataset, train_indices),
            symmetry_weight,
            symmetry_loss: symmetry_loss.to_string(),
            symmetry_pairs_used: if symmetry_weight > 0.0 {
                original_count - symmetry_pair_disagreements
            } else {
                0
            },
            symmetry_pairs_skipped_for_label_disagreement: symmetry_pair_disagreements,
            mirror_label_agreements: candidate_agreements,
            mirror_label_disagreements: disagreements,
            selected_mirror_label_agreements: selected_agreements,
            selected_mirror_label_disagreements: selected_disagreements,
            mirror_label_agreement_rate: Some(candidate_agreements as f64 / original_count as f64),
            symmetry_forward_pairs_per_epoch,
            validation_and_holdout_mirrored: false,
        },
    })
}

fn validate_policy(
    policy: &PolicyArtifact,
    dataset: &TrainingDataset,
    require_same_provenance: bool,
) -> Result<()> {
    let legacy_schema = policy.schema_version == LEGACY_POLICY_SCHEMA;
    if policy.schema_version != POLICY_SCHEMA && !legacy_schema {
        bail!("unsupported policy schema {}", policy.schema_version);
    }
    if policy.dataset_schema != SUPERVISED_DATASET_SCHEMA {
        bail!("policy dataset schema does not match the supervised dataset");
    }
    if policy.label_schema != SUPERVISED_LABEL_SCHEMA {
        bail!("policy label schema does not match the supervised dataset");
    }
    let backend_supported = ["cpu-linear", "candle", "burn"].contains(&policy.backend.as_str());
    let device_supported = match policy.backend.as_str() {
        "burn" => ["cpu", "cuda", "mps"].contains(&policy.device.as_str()),
        _ => ["cpu", "cuda"].contains(&policy.device.as_str()),
    };
    if !backend_supported || !device_supported {
        bail!("policy backend/device is not supported by this trainer");
    }
    if policy.feature_names != dataset.feature_names {
        bail!("policy feature order does not match dataset feature_schema");
    }
    if policy.feature_count != dataset.feature_names.len() {
        bail!("policy feature_count does not match dataset feature_schema");
    }
    let expected_class_names = dataset
        .config
        .label_mode
        .class_names()
        .iter()
        .map(|name| (*name).to_string())
        .collect::<Vec<_>>();
    let expected_classes = expected_class_names.len();
    if policy.classes != expected_classes
        || policy.class_names != expected_class_names
        || policy.means.len() != policy.feature_count
        || policy.scales.len() != policy.feature_count
        || policy.weights.len() != expected_classes * (policy.feature_count + 1)
    {
        bail!("policy class, scaler, or weight shape does not match dataset");
    }
    if policy
        .means
        .iter()
        .chain(policy.scales.iter())
        .chain(policy.weights.iter())
        .any(|value| !value.is_finite())
        || policy.scales.iter().any(|value| *value <= 0.0)
    {
        bail!("policy contains non-finite values or invalid scales");
    }
    if !policy.expected_profit_threshold_atr.is_finite()
        || !policy.huber_delta_atr.is_finite()
        || policy.huber_delta_atr <= 0.0
        || !policy.target_clip_atr.is_finite()
        || policy.target_clip_atr <= 0.0
    {
        bail!("policy contains invalid economic objective settings");
    }
    if let Some(head) = &policy.economic_head {
        let quantiles_valid =
            head.quantiles.is_empty() || head.quantiles.iter().copied().eq([0.1, 0.5, 0.9]);
        let expected_outputs = 9 * if head.quantiles.is_empty() { 1 } else { 3 };
        if head.outputs != expected_outputs
            || head.input_count != policy.feature_count
            || !head.includes_portfolio_position
            || head.weights.len() != head.outputs * (head.input_count + 1)
            || !quantiles_valid
            || head.weights.iter().any(|value| !value.is_finite())
        {
            bail!("policy economic head shape or values are invalid");
        }
    }
    if !legacy_schema && policy.split_provenance.is_none() {
        bail!("supervised-policy-v2 is missing split provenance");
    }
    if let Some(split_provenance) = &policy.split_provenance {
        validate_split_provenance(split_provenance)?;
    }
    if let Some(optimizer_state) = &policy.optimizer_state {
        if policy.backend == "cpu-linear" {
            bail!("cpu-linear policies cannot carry AdamW optimizer state");
        }
        optimizer_state.validate(policy.feature_count, policy.classes)?;
        if policy.training_epochs != optimizer_state.step {
            bail!(
                "policy training_epochs ({}) does not match optimizer step ({})",
                policy.training_epochs,
                optimizer_state.step
            );
        }
    }
    if require_same_provenance {
        if policy.source_hash_sha256 != dataset.source_hash {
            bail!("policy source hash does not match dataset");
        }
        if policy.dataset_fingerprint_sha256 != dataset.dataset_fingerprint {
            bail!("policy dataset fingerprint does not match dataset");
        }
    }
    let policy_config: SupervisedConfig =
        serde_json::from_str(&policy.config_json).context("decode policy config_json")?;
    policy_config.validate()?;
    if !policy_configs_compatible_for_evaluation(&policy_config, &dataset.config) {
        bail!(
            "policy feature/label config does not match dataset config (only contract multiplier and round-trip cost may differ for cross-market evaluation)"
        );
    }
    Ok(())
}

fn policy_configs_compatible_for_evaluation(
    policy_config: &SupervisedConfig,
    dataset_config: &SupervisedConfig,
) -> bool {
    let mut normalized_policy = policy_config.clone();
    normalized_policy.contract_multiplier = dataset_config.contract_multiplier;
    normalized_policy.round_trip_cost = dataset_config.round_trip_cost;
    normalized_policy == *dataset_config
}

fn validate_resume_compatibility(
    policy: &PolicyArtifact,
    requested_backend: &str,
    expected_split: &SplitProvenance,
) -> Result<()> {
    let requested_backend = midas_env::ml::MlBackend::parse(requested_backend)?.as_str();
    if policy.backend != requested_backend {
        bail!(
            "resume policy backend `{}` does not match requested backend `{requested_backend}`; backend changes are not supported for continuation",
            policy.backend
        );
    }
    if policy.schema_version != POLICY_SCHEMA {
        bail!(
            "legacy supervised policy schema {} is evaluation-only and cannot be resumed",
            policy.schema_version
        );
    }
    if policy.training_epochs == 0 {
        bail!("resume policy has no completed training epoch provenance; refusing to continue it");
    }
    let recorded_split = policy.split_provenance.as_ref().ok_or_else(|| {
        anyhow::anyhow!(
            "resume policy has no split provenance; legacy policies can be evaluated but cannot be resumed"
        )
    })?;
    validate_split_provenance(recorded_split)?;
    if recorded_split != expected_split {
        bail!(
            "resume split provenance does not match requested train/validation fractions or exact session boundaries"
        );
    }

    match requested_backend {
        "cpu-linear" => {
            if policy.optimizer_state.is_some() {
                bail!("cpu-linear resume policy unexpectedly carries AdamW optimizer state");
            }
        }
        "burn" | "candle" => {
            let optimizer_state = policy.optimizer_state.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "{requested_backend} resume policy is missing AdamW optimizer state; refusing to reset optimizer provenance"
                )
            })?;
            optimizer_state.validate(policy.feature_count, policy.classes)?;
            if optimizer_state.step != policy.training_epochs {
                bail!(
                    "resume policy training_epochs ({}) does not match AdamW optimizer step ({})",
                    policy.training_epochs,
                    optimizer_state.step
                );
            }
        }
        other => bail!("backend `{other}` is not available for supervised training"),
    }
    // The recorded device is validated by `validate_policy`, while the
    // selected device is resolved by the concrete backend below. A same-
    // backend continuation may deliberately move tensors to that selected
    // device; all state crossing that boundary is host-serialized above.
    Ok(())
}

fn validate_split_provenance(provenance: &SplitProvenance) -> Result<()> {
    if provenance.schema_version != SPLIT_PROVENANCE_SCHEMA {
        bail!(
            "unsupported supervised split provenance schema {}",
            provenance.schema_version
        );
    }
    if provenance.mode != "session" {
        bail!(
            "unsupported supervised split mode {}; only session splits are resumable",
            provenance.mode
        );
    }
    if !(0.0..1.0).contains(&provenance.train_fraction)
        || !(0.0..1.0).contains(&provenance.validation_fraction)
        || provenance.train_fraction + provenance.validation_fraction >= 1.0
    {
        bail!("split provenance contains invalid train/validation fractions");
    }
    if provenance.train_session_ids.is_empty()
        || provenance.validation_session_ids.is_empty()
        || provenance.holdout_session_ids.is_empty()
    {
        bail!("split provenance must contain train, validation, and holdout sessions");
    }
    let mut sessions = BTreeSet::new();
    for session_id in provenance
        .train_session_ids
        .iter()
        .chain(provenance.validation_session_ids.iter())
        .chain(provenance.holdout_session_ids.iter())
    {
        if session_id.is_empty() || !sessions.insert(session_id) {
            bail!("split provenance contains an empty or overlapping session id");
        }
    }
    Ok(())
}

fn reject_label_or_future_features(names: &[String]) -> Result<()> {
    const FORBIDDEN_EXACT: [&str; 13] = [
        "label_action",
        "label_name",
        "oracle_value",
        "oracle_position_before",
        "oracle_position_after",
        "action_value_normal",
        "action_value_skip",
        "action_value_invert",
        "decision_price",
        "interval_end_price",
        "interval_end_row_idx",
        "terminal_event",
        "future_price",
    ];
    for name in names {
        if FORBIDDEN_EXACT.contains(&name.as_str())
            || name.contains("future")
            || name.contains("oracle")
            || name.contains("action_value")
        {
            bail!("feature `{name}` is a label/future-derived column and cannot be trained");
        }
    }
    Ok(())
}

fn validate_event_dataset_provenance(
    provenance: &EventDatasetProvenance,
    config: &SupervisedConfig,
    source_hash: &str,
    dataset_fingerprint: &str,
    timestamp_source: &str,
    timestamp_unit: &str,
    timestamp_timezone: &str,
    index_timestamp_fallback: bool,
    raw_price_scale: f64,
    bar_kind: &str,
    bar_value: f64,
    source_row_count: i64,
) -> Result<()> {
    if provenance.timestamp_source.trim().is_empty()
        || provenance.timestamp_unit.trim().is_empty()
        || provenance.timestamp_timezone.trim().is_empty()
    {
        bail!("supervised provenance contains an empty timestamp metadata field");
    }
    if provenance.timestamp_source != timestamp_source
        || provenance.timestamp_unit != timestamp_unit
        || provenance.timestamp_timezone != timestamp_timezone
        || provenance.index_timestamp_fallback != index_timestamp_fallback
    {
        bail!("supervised provenance_json disagrees with timestamp metadata columns");
    }
    if provenance.timestamp_timezone != config.session_timezone {
        bail!("supervised provenance timezone does not match config_json");
    }
    if provenance.bar_kind != bar_kind
        || provenance.bar_kind != config.bar_kind
        || (provenance.bar_value - bar_value).abs() > f64::EPSILON
        || (provenance.bar_value - config.bar_value).abs() > f64::EPSILON
    {
        bail!("supervised provenance bar metadata does not match the feature/config registry");
    }
    if provenance.source_row_count == 0
        || source_row_count <= 0
        || provenance.source_row_count != source_row_count as usize
    {
        bail!("supervised provenance source row count is inconsistent");
    }
    if provenance.source_hash_sha256 != source_hash
        || provenance.dataset_fingerprint_sha256 != dataset_fingerprint
    {
        bail!("supervised provenance hashes do not match the dataset metadata columns");
    }
    if !raw_price_scale.is_finite() || raw_price_scale <= 0.0 {
        bail!("raw_price_scale must be finite and positive");
    }
    let expected_raw_price_scale = provenance.raw_price_scale.unwrap_or(1.0);
    if !expected_raw_price_scale.is_finite()
        || expected_raw_price_scale <= 0.0
        || (expected_raw_price_scale - raw_price_scale).abs() > f64::EPSILON
    {
        bail!("supervised provenance raw price scale is inconsistent");
    }
    Ok(())
}

fn required_consistent_string_column(df: &DataFrame, name: &str) -> Result<String> {
    let values = required_string_column(df, name)?;
    let first = values
        .first()
        .ok_or_else(|| anyhow::anyhow!("supervised dataset is empty while reading {name}"))?;
    if first.trim().is_empty() || values.iter().any(|value| value != first) {
        bail!("dataset metadata column {name} is empty or inconsistent across event rows");
    }
    Ok(first.clone())
}

fn required_consistent_i64_column(df: &DataFrame, name: &str) -> Result<i64> {
    let values = integer_i64_column(df, name)?;
    let first = values
        .first()
        .ok_or_else(|| anyhow::anyhow!("supervised dataset is empty while reading {name}"))?;
    if values.iter().any(|value| value != first) {
        bail!("dataset metadata column {name} is inconsistent across event rows");
    }
    Ok(*first)
}

fn required_consistent_f64_column(df: &DataFrame, name: &str) -> Result<f64> {
    let values = float_column(df, name)?;
    let first = values
        .first()
        .ok_or_else(|| anyhow::anyhow!("supervised dataset is empty while reading {name}"))?;
    if values
        .iter()
        .any(|value| value.to_bits() != first.to_bits())
    {
        bail!("dataset metadata column {name} is inconsistent across event rows");
    }
    Ok(*first)
}

fn required_consistent_bool_column(df: &DataFrame, name: &str) -> Result<bool> {
    let values = bool_column(df, name)?;
    let first = values
        .first()
        .ok_or_else(|| anyhow::anyhow!("supervised dataset is empty while reading {name}"))?;
    if values.iter().any(|value| value != first) {
        bail!("dataset metadata column {name} is inconsistent across event rows");
    }
    Ok(*first)
}

fn required_string_column(df: &DataFrame, name: &str) -> Result<Vec<String>> {
    let column = df
        .column(name)
        .with_context(|| format!("dataset is missing column {name}"))?;
    column
        .as_materialized_series()
        .str()?
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            value
                .map(ToString::to_string)
                .ok_or_else(|| anyhow::anyhow!("column {name} has null at row {index}"))
        })
        .collect()
}

fn float_column(df: &DataFrame, name: &str) -> Result<Vec<f64>> {
    let column = df
        .column(name)
        .with_context(|| format!("dataset is missing column {name}"))?;
    let cast = column.as_materialized_series().cast(&DataType::Float64)?;
    cast.f64()?
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            let value =
                value.ok_or_else(|| anyhow::anyhow!("column {name} has null at {index}"))?;
            if !value.is_finite() {
                bail!("column {name} has non-finite value at {index}");
            }
            Ok(value)
        })
        .collect()
}

fn integer_column(df: &DataFrame, name: &str) -> Result<Vec<i8>> {
    float_column(df, name)?
        .into_iter()
        .map(|value| {
            if value.fract() != 0.0 || value < i8::MIN as f64 || value > i8::MAX as f64 {
                bail!("column {name} has a non-integer value")
            }
            Ok(value as i8)
        })
        .collect()
}

fn integer_i64_column(df: &DataFrame, name: &str) -> Result<Vec<i64>> {
    let column = df
        .column(name)
        .with_context(|| format!("dataset is missing column {name}"))?;
    let cast = column.as_materialized_series().cast(&DataType::Int64)?;
    cast.i64()?
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            value.ok_or_else(|| anyhow::anyhow!("column {name} has null at {index}"))
        })
        .collect()
}

fn usize_column(df: &DataFrame, name: &str) -> Result<Vec<usize>> {
    integer_i64_column(df, name)?
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            usize::try_from(value).with_context(|| {
                format!("column {name} has a negative or out-of-range index at row {index}")
            })
        })
        .collect()
}

fn timestamp_ns_column(df: &DataFrame, name: &str) -> Result<Vec<i64>> {
    let column = df
        .column(name)
        .with_context(|| format!("dataset is missing generated event column {name}"))?;
    let series = column.as_materialized_series();
    if !matches!(
        series.dtype(),
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
    ) {
        bail!("generated event column timestamp_ns must use an integer parquet type");
    }
    integer_i64_column(df, name)
}

fn validate_event_timestamps(timestamps: &[i64]) -> Result<()> {
    if timestamps.windows(2).any(|window| window[1] <= window[0]) {
        bail!(
            "timestamp_ns must be strictly increasing; refusing unsorted event rows before chronological session splitting"
        );
    }
    Ok(())
}

fn bool_column(df: &DataFrame, name: &str) -> Result<Vec<bool>> {
    let column = df
        .column(name)
        .with_context(|| format!("dataset is missing column {name}"))?;
    column
        .as_materialized_series()
        .bool()?
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            value.ok_or_else(|| anyhow::anyhow!("column {name} has null at {index}"))
        })
        .collect()
}

fn session_splits(
    rows: &[TrainingRow],
    train_fraction: f64,
    validation_fraction: f64,
) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>, String, SplitProvenance)> {
    if !(0.0..1.0).contains(&train_fraction)
        || !(0.0..1.0).contains(&validation_fraction)
        || train_fraction + validation_fraction >= 1.0
    {
        bail!("train/validation fractions must be positive and leave a holdout");
    }
    if rows.len() < 3 {
        bail!("supervised training requires at least three event rows");
    }
    if rows.windows(2).any(|window| {
        window[1].timestamp_ns < window[0].timestamp_ns
            || (window[1].timestamp_ns == window[0].timestamp_ns
                && (window[1].market_id.as_str(), window[1].session_id.as_str())
                    <= (window[0].market_id.as_str(), window[0].session_id.as_str()))
    }) {
        bail!(
            "events must be chronologically ordered; equal timestamps are only allowed across distinct, sorted markets"
        );
    }
    let mut sessions = Vec::<String>::new();
    let mut seen = BTreeSet::new();
    for row in rows {
        if seen.insert(row.session_id.clone()) {
            sessions.push(row.session_id.clone());
        }
    }
    if sessions.len() < 3 {
        bail!(
            "supervised training requires at least three complete sessions; refusing overlapping event fallback"
        );
    }
    {
        let mut train_sessions = (sessions.len() as f64 * train_fraction).floor() as usize;
        let mut validation_sessions =
            (sessions.len() as f64 * validation_fraction).floor() as usize;
        train_sessions = train_sessions.clamp(1, sessions.len().saturating_sub(2));
        validation_sessions =
            validation_sessions.clamp(1, sessions.len().saturating_sub(train_sessions + 1));
        let train_set = sessions[..train_sessions].iter().collect::<BTreeSet<_>>();
        let validation_set = sessions[train_sessions..train_sessions + validation_sessions]
            .iter()
            .collect::<BTreeSet<_>>();
        let train_session_ids = sessions[..train_sessions].to_vec();
        let validation_session_ids =
            sessions[train_sessions..train_sessions + validation_sessions].to_vec();
        let holdout_session_ids = sessions[train_sessions + validation_sessions..].to_vec();
        let mut train = Vec::new();
        let mut validation = Vec::new();
        let mut holdout = Vec::new();
        for (index, row) in rows.iter().enumerate() {
            if train_set.contains(&row.session_id) {
                train.push(index);
            } else if validation_set.contains(&row.session_id) {
                validation.push(index);
            } else {
                holdout.push(index);
            }
        }
        return Ok((
            train,
            validation,
            holdout,
            "session".to_string(),
            SplitProvenance {
                schema_version: SPLIT_PROVENANCE_SCHEMA.to_string(),
                mode: "session".to_string(),
                train_fraction,
                validation_fraction,
                train_session_ids,
                validation_session_ids,
                holdout_session_ids,
            },
        ));
    }
}

fn sample_training_sessions(
    rows: &[TrainingRow],
    train_indices: &[usize],
    fraction: f64,
) -> Result<Vec<usize>> {
    if !fraction.is_finite() || fraction <= 0.0 || fraction > 1.0 {
        bail!("train_sample_fraction must be finite and within (0, 1]");
    }
    if fraction == 1.0 {
        return Ok(train_indices.to_vec());
    }
    let mut sessions = Vec::<String>::new();
    let mut seen = BTreeSet::new();
    for index in train_indices {
        let row = rows
            .get(*index)
            .ok_or_else(|| anyhow::anyhow!("training index {index} is outside the dataset"))?;
        if seen.insert(row.session_id.clone()) {
            sessions.push(row.session_id.clone());
        }
    }
    if sessions.is_empty() {
        bail!("training partition has no sessions");
    }
    let selected_count =
        ((sessions.len() as f64 * fraction).ceil() as usize).clamp(1, sessions.len());
    let selected_sessions = sessions[..selected_count].iter().collect::<BTreeSet<_>>();
    Ok(train_indices
        .iter()
        .copied()
        .filter(|index| selected_sessions.contains(&rows[*index].session_id))
        .collect())
}

fn fit_scaler(
    rows: &[TrainingRow],
    indices: &[usize],
    feature_count: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut means = vec![0.0; feature_count];
    for index in indices {
        for (feature, value) in rows[*index].features.iter().enumerate() {
            means[feature] += value;
        }
    }
    let denominator = indices.len().max(1) as f64;
    for mean in &mut means {
        *mean /= denominator;
    }
    let mut scales = vec![0.0; feature_count];
    for index in indices {
        for (feature, value) in rows[*index].features.iter().enumerate() {
            let delta = value - means[feature];
            scales[feature] += delta * delta;
        }
    }
    for scale in &mut scales {
        *scale = (*scale / denominator).sqrt().max(1e-9);
    }
    (means, scales)
}

fn class_index(label: i8, mode: midas_env::supervised::LabelMode) -> usize {
    mode.class_index(label)
        .unwrap_or_else(|| unreachable!("validated label {label} is not valid for {mode}"))
}

fn scaled_features(row: &TrainingRow, means: &[f64], scales: &[f64]) -> Vec<f64> {
    scaled_feature_values(&row.features, means, scales)
}

fn scaled_feature_values(features: &[f64], means: &[f64], scales: &[f64]) -> Vec<f64> {
    features
        .iter()
        .enumerate()
        .map(|(index, value)| (value - means[index]) / scales[index])
        .collect()
}

/// Express a pretrained linear softmax model in the target dataset's scaler
/// coordinates without changing its function at initialization time.
fn transfer_weights_to_scaler(
    source: &PolicyArtifact,
    target_means: &[f64],
    target_scales: &[f64],
) -> Result<Vec<f64>> {
    let feature_count = source.feature_count;
    if target_means.len() != feature_count
        || target_scales.len() != feature_count
        || source.means.len() != feature_count
        || source.scales.len() != feature_count
        || source.weights.len() != source.classes * (feature_count + 1)
        || source
            .scales
            .iter()
            .chain(target_scales)
            .any(|scale| !scale.is_finite() || *scale <= 0.0)
    {
        bail!("pretrained policy scaler or weight shape is invalid for transfer");
    }
    let stride = feature_count + 1;
    let mut output = vec![0.0; source.weights.len()];
    for class in 0..source.classes {
        let offset = class * stride;
        let mut bias = source.weights[offset + feature_count];
        for feature in 0..feature_count {
            let source_weight = source.weights[offset + feature];
            let raw_unit_weight = source_weight / source.scales[feature];
            output[offset + feature] = raw_unit_weight * target_scales[feature];
            bias += raw_unit_weight * (target_means[feature] - source.means[feature]);
        }
        output[offset + feature_count] = bias;
    }
    if output.iter().any(|value| !value.is_finite()) {
        bail!("transferred model weights became non-finite after scaler conversion");
    }
    Ok(output)
}

fn logits(weights: &[f64], input: &[f64], classes: usize) -> Vec<f64> {
    let stride = input.len() + 1;
    (0..classes)
        .map(|class| {
            let offset = class * stride;
            weights[offset..offset + input.len()]
                .iter()
                .zip(input.iter())
                .map(|(weight, value)| weight * value)
                .sum::<f64>()
                + weights[offset + input.len()]
        })
        .collect()
}

fn softmax(values: &[f64]) -> Vec<f64> {
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut probabilities = values
        .iter()
        .map(|value| (value - max).exp())
        .collect::<Vec<_>>();
    let sum = probabilities.iter().sum::<f64>().max(1e-12);
    for value in &mut probabilities {
        *value /= sum;
    }
    probabilities
}

#[derive(Default)]
struct ConsistencyAccumulator {
    pairs: usize,
    agreements: usize,
    js_sum: f64,
}

impl ConsistencyAccumulator {
    fn push(&mut self, agreed: bool, js: f64) {
        self.pairs += 1;
        self.agreements += usize::from(agreed);
        self.js_sum += js;
    }

    fn finish(self) -> SymmetryRegimeDiagnostic {
        SymmetryRegimeDiagnostic {
            pairs: self.pairs,
            classification_consistency: (self.pairs > 0)
                .then_some(self.agreements as f64 / self.pairs as f64),
            mean_js_divergence: (self.pairs > 0).then_some(self.js_sum / self.pairs as f64),
        }
    }
}

fn js_divergence(left: &[f64], right: &[f64]) -> f64 {
    let epsilon = 1e-12;
    let mut divergence = 0.0;
    for (p, q) in left.iter().zip(right) {
        let middle = (p + q) * 0.5;
        let p = p.max(epsilon);
        let q = q.max(epsilon);
        let middle = middle.max(epsilon);
        divergence += 0.5 * p * (p / middle).ln() + 0.5 * q * (q / middle).ln();
    }
    divergence.max(0.0)
}

fn argmax(values: &[f64]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| {
            left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(index, _)| index)
        .unwrap_or(0)
}

fn label_consistency_key(action: i8) -> Option<&'static str> {
    match action {
        1 => Some("normal"),
        -1 => Some("inverted"),
        0 => Some("skip"),
        _ => None,
    }
}

fn symmetry_diagnostics(
    pairs: &[MirrorDiagnosticPair],
    feature_names: &[String],
    means: &[f64],
    scales: &[f64],
    weights: &[f64],
    classes: usize,
) -> Option<SymmetryDiagnostics> {
    if pairs.is_empty() {
        return None;
    }
    let atr_ratio_index = feature_names
        .iter()
        .position(|name| name == "atr_ratio_10_30");
    let adx_index = feature_names.iter().position(|name| name == "adx_14");
    let mut label_agreements = 0;
    let mut total_agreements = 0;
    let mut prediction_agreements = 0;
    let mut probability_l1_sum = 0.0;
    let mut js_sum = 0.0;
    let mut confidence_difference_sum = 0.0;
    let mut by_label = BTreeMap::<&str, ConsistencyAccumulator>::new();
    let mut atr_expansion = ConsistencyAccumulator::default();
    let mut atr_compression = ConsistencyAccumulator::default();
    let mut trending = ConsistencyAccumulator::default();
    let mut ranging = ConsistencyAccumulator::default();

    for pair in pairs {
        let original_input = scaled_feature_values(&pair.original_features, means, scales);
        let mirrored_input = scaled_feature_values(&pair.mirrored_features, means, scales);
        let original_probabilities = softmax(&logits(weights, &original_input, classes));
        let mirrored_probabilities = softmax(&logits(weights, &mirrored_input, classes));
        let original_prediction = argmax(&original_probabilities);
        let mirrored_prediction = argmax(&mirrored_probabilities);
        let agrees = original_prediction == mirrored_prediction;
        let js = js_divergence(&original_probabilities, &mirrored_probabilities);
        let probability_l1 = original_probabilities
            .iter()
            .zip(&mirrored_probabilities)
            .map(|(left, right)| (left - right).abs())
            .sum::<f64>()
            / classes.max(1) as f64;
        let original_confidence = original_probabilities
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let mirrored_confidence = mirrored_probabilities
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if pair.original_label_action == pair.mirrored_label_action {
            label_agreements += 1;
        }
        total_agreements += 1;
        prediction_agreements += usize::from(agrees);
        probability_l1_sum += probability_l1;
        js_sum += js;
        confidence_difference_sum += (original_confidence - mirrored_confidence).abs();

        if pair.original_label_action == pair.mirrored_label_action
            && let Some(label) = label_consistency_key(pair.original_label_action)
        {
            by_label.entry(label).or_default().push(agrees, js);
        }
        if let Some(index) = atr_ratio_index
            && pair.original_features[index] > 1.0
        {
            atr_expansion.push(agrees, js);
        } else if let Some(index) = atr_ratio_index
            && pair.original_features[index] < 1.0
        {
            atr_compression.push(agrees, js);
        }
        if let Some(index) = adx_index
            && pair.original_features[index] >= 25.0
        {
            trending.push(agrees, js);
        } else if adx_index.is_some() {
            ranging.push(agrees, js);
        }
    }
    let mut label_diag = |name| by_label.remove(name).unwrap_or_default().finish();
    Some(SymmetryDiagnostics {
        pairs: total_agreements,
        label_agreement_rate: label_agreements as f64 / total_agreements as f64,
        classification_disagreement_rate: 1.0
            - prediction_agreements as f64 / total_agreements as f64,
        mean_probability_l1_difference: probability_l1_sum / total_agreements as f64,
        mean_js_divergence: js_sum / total_agreements as f64,
        mean_confidence_difference: confidence_difference_sum / total_agreements as f64,
        normal_label: label_diag("normal"),
        inverted_label: label_diag("inverted"),
        skip_label: label_diag("skip"),
        atr_expansion: atr_expansion.finish(),
        atr_compression: atr_compression.finish(),
        trending_adx_25: trending.finish(),
        ranging_adx_below_25: ranging.finish(),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SymmetryLossKind {
    Mse,
    JensenShannon,
    SymmetricKl,
}

fn parse_symmetry_loss(name: &str) -> Result<SymmetryLossKind> {
    match name {
        "mse" => Ok(SymmetryLossKind::Mse),
        "js" => Ok(SymmetryLossKind::JensenShannon),
        "symmetric-kl" => Ok(SymmetryLossKind::SymmetricKl),
        other => bail!("symmetry_loss must be js, mse, or symmetric-kl; got `{other}`"),
    }
}

fn normalized_probabilities(values: &[f64]) -> Vec<f64> {
    const EPSILON: f64 = 1e-12;
    let mut probabilities = values
        .iter()
        .map(|value| value.max(EPSILON))
        .collect::<Vec<_>>();
    let total = probabilities.iter().sum::<f64>().max(EPSILON);
    for value in &mut probabilities {
        *value /= total;
    }
    probabilities
}

fn probability_consistency_loss(left: &[f64], right: &[f64], kind: SymmetryLossKind) -> f64 {
    const EPSILON: f64 = 1e-12;
    let p = normalized_probabilities(left);
    let q = normalized_probabilities(right);
    match kind {
        SymmetryLossKind::Mse => {
            p.iter().zip(&q).map(|(p, q)| (p - q).powi(2)).sum::<f64>() / p.len().max(1) as f64
        }
        SymmetryLossKind::JensenShannon => {
            let mut divergence = 0.0;
            for (p, q) in p.iter().zip(&q) {
                let midpoint = 0.5 * (p + q);
                divergence += 0.5 * p * (p.max(EPSILON) / midpoint.max(EPSILON)).ln()
                    + 0.5 * q * (q.max(EPSILON) / midpoint.max(EPSILON)).ln();
            }
            divergence.max(0.0)
        }
        SymmetryLossKind::SymmetricKl => {
            let mut divergence = 0.0;
            for (p, q) in p.iter().zip(&q) {
                divergence += 0.5 * p * (p.max(EPSILON) / q.max(EPSILON)).ln()
                    + 0.5 * q * (q.max(EPSILON) / p.max(EPSILON)).ln();
            }
            divergence.max(0.0)
        }
    }
}

fn softmax_logit_gradient(probabilities: &[f64], probability_gradient: &[f64]) -> Vec<f64> {
    let projection = probabilities
        .iter()
        .zip(probability_gradient)
        .map(|(probability, gradient)| probability * gradient)
        .sum::<f64>();
    probabilities
        .iter()
        .zip(probability_gradient)
        .map(|(probability, gradient)| probability * (gradient - projection))
        .collect()
}

fn probability_consistency_gradients(
    left: &[f64],
    right: &[f64],
    kind: SymmetryLossKind,
) -> (f64, Vec<f64>, Vec<f64>) {
    const EPSILON: f64 = 1e-12;
    let p = normalized_probabilities(left);
    let q = normalized_probabilities(right);
    let mut grad_p = vec![0.0; p.len()];
    let mut grad_q = vec![0.0; q.len()];
    match kind {
        SymmetryLossKind::Mse => {
            let scale = 2.0 / p.len().max(1) as f64;
            for index in 0..p.len() {
                grad_p[index] = scale * (p[index] - q[index]);
                grad_q[index] = scale * (q[index] - p[index]);
            }
        }
        SymmetryLossKind::JensenShannon => {
            for index in 0..p.len() {
                let midpoint = (0.5 * (p[index] + q[index])).max(EPSILON);
                grad_p[index] = 0.5 * (p[index].max(EPSILON) / midpoint).ln();
                grad_q[index] = 0.5 * (q[index].max(EPSILON) / midpoint).ln();
            }
        }
        SymmetryLossKind::SymmetricKl => {
            for index in 0..p.len() {
                grad_p[index] = 0.5
                    * ((p[index].max(EPSILON) / q[index].max(EPSILON)).ln() + 1.0
                        - q[index] / p[index].max(EPSILON));
                grad_q[index] = 0.5
                    * ((q[index].max(EPSILON) / p[index].max(EPSILON)).ln() + 1.0
                        - p[index] / q[index].max(EPSILON));
            }
        }
    }
    (
        probability_consistency_loss(&p, &q, kind),
        softmax_logit_gradient(&p, &grad_p),
        softmax_logit_gradient(&q, &grad_q),
    )
}

fn paired_symmetry_gradients(
    weights: &[f64],
    pairs: &[(Vec<f64>, Vec<f64>)],
    means: &[f64],
    scales: &[f64],
    classes: usize,
    kind: SymmetryLossKind,
    weight: f64,
) -> (Vec<f64>, f64) {
    let feature_count = means.len();
    let stride = feature_count + 1;
    let mut gradients = vec![0.0; classes * stride];
    if weight == 0.0 || pairs.is_empty() {
        return (gradients, 0.0);
    }
    let mut loss_sum = 0.0;
    for (left, right) in pairs {
        let left = left
            .iter()
            .enumerate()
            .map(|(index, value)| (value - means[index]) / scales[index])
            .collect::<Vec<_>>();
        let right = right
            .iter()
            .enumerate()
            .map(|(index, value)| (value - means[index]) / scales[index])
            .collect::<Vec<_>>();
        let p = softmax(&logits(weights, &left, classes));
        let q = softmax(&logits(weights, &right, classes));
        let (loss, grad_p, grad_q) = probability_consistency_gradients(&p, &q, kind);
        loss_sum += loss;
        for class in 0..classes {
            let offset = class * stride;
            for feature in 0..feature_count {
                gradients[offset + feature] +=
                    grad_p[class] * left[feature] + grad_q[class] * right[feature];
            }
            gradients[offset + feature_count] += grad_p[class] + grad_q[class];
        }
    }
    let denominator = pairs.len() as f64;
    for gradient in &mut gradients {
        *gradient *= weight / denominator;
    }
    (gradients, weight * loss_sum / denominator)
}

type CheckpointCallback<'a> =
    dyn FnMut(usize, &[f64], Option<&OptimizerStateArtifact>, &'static str) -> Result<()> + 'a;

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}

/// Generate the same small initial classifier for every backend. Candle's
/// CPU backend intentionally has no seedable RNG, so relying on backend
/// initialization would make `--seed` ineffective there. Explicit host-side
/// initialization keeps Burn, Candle, and the reference path comparable.
fn deterministic_initial_weights(feature_count: usize, classes: usize, seed: u64) -> Vec<f64> {
    let stride = feature_count + 1;
    let mut state = seed;
    let mut weights = vec![0.0; classes * stride];
    for class in 0..classes {
        let offset = class * stride;
        for feature in 0..feature_count {
            let unit = splitmix64_next(&mut state) as f64 / u64::MAX as f64;
            weights[offset + feature] = (unit * 2.0 - 1.0) * 0.01;
        }
    }
    weights
}

fn checkpoint_due(checkpoint_every: usize, absolute_epoch: usize, final_epoch: usize) -> bool {
    checkpoint_every > 0
        && (absolute_epoch % checkpoint_every == 0 || absolute_epoch == final_epoch)
}

fn train_linear_model(
    dataset: &TrainingDataset,
    sampling: &EpochSampling,
    symmetry_pairs: &[(Vec<f64>, Vec<f64>)],
    symmetry_weight: f64,
    symmetry_loss: SymmetryLossKind,
    means: &[f64],
    scales: &[f64],
    epochs: usize,
    learning_rate: f64,
    l2: f64,
    objective: TrainingObjective,
    target_clip_atr: f64,
    initial_weights: Option<&[f64]>,
    seed: u64,
    start_epoch: usize,
    final_epoch: usize,
    checkpoint_every: usize,
    checkpoint_callback: &mut CheckpointCallback<'_>,
) -> Result<Vec<f64>> {
    if sampling.indices_for_epoch(0).is_empty() {
        bail!("training split is empty");
    }
    if !learning_rate.is_finite() || learning_rate <= 0.0 || !l2.is_finite() || l2 < 0.0 {
        bail!("learning_rate must be positive and l2 must be non-negative");
    }
    let classes = dataset.config.label_mode.class_count();
    let stride = dataset.feature_names.len() + 1;
    let mut weights = initial_weights
        .map(|weights| weights.to_vec())
        .unwrap_or_else(|| {
            deterministic_initial_weights(dataset.feature_names.len(), classes, seed)
        });
    if weights.len() != classes * stride {
        bail!("resume policy weight shape does not match feature count");
    }
    for local_epoch in 0..epochs.max(1) {
        let train_indices = sampling.indices_for_epoch(start_epoch + local_epoch);
        let mut gradients = vec![0.0; weights.len()];
        let mut sample_weight_sum = 0.0;
        for index in train_indices.iter() {
            let row = &dataset.rows[*index];
            let input = scaled_features(row, means, scales);
            let probabilities = softmax(&logits(&weights, &input, classes));
            let target = class_index(row.label_action, dataset.config.label_mode);
            let action_values = atr_normalized_action_values(row, target_clip_atr);
            let label_utility = action_values[action_index(row.label_action)];
            let sample_weight = match objective {
                TrainingObjective::PnlWeightedCrossEntropy => 1.0 + label_utility.abs(),
                TrainingObjective::RegretWeightedCrossEntropy => {
                    1.0 + (action_values
                        .iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max)
                        - label_utility)
                        .max(0.0)
                }
                _ => 1.0,
            };
            sample_weight_sum += sample_weight;
            let expected_utility = probabilities
                .iter()
                .enumerate()
                .map(|(class, probability)| {
                    probability
                        * action_values
                            [action_index(action_for_class(class, dataset.config.label_mode))]
                })
                .sum::<f64>();
            for class in 0..classes {
                let error = match objective {
                    TrainingObjective::HuberRegression | TrainingObjective::QuantileRegression => {
                        0.0
                    }
                    TrainingObjective::ExpectedUtility => {
                        probabilities[class]
                            * (expected_utility
                                - action_values[action_index(action_for_class(
                                    class,
                                    dataset.config.label_mode,
                                ))])
                    }
                    TrainingObjective::PnlWeightedCrossEntropy
                    | TrainingObjective::RegretWeightedCrossEntropy => {
                        sample_weight
                            * (probabilities[class] - if class == target { 1.0 } else { 0.0 })
                    }
                    _ => probabilities[class] - if class == target { 1.0 } else { 0.0 },
                };
                let offset = class * stride;
                for (feature, value) in input.iter().enumerate() {
                    gradients[offset + feature] += error * value;
                }
                gradients[offset + dataset.feature_names.len()] += error;
            }
        }
        let denominator = if matches!(
            objective,
            TrainingObjective::PnlWeightedCrossEntropy
                | TrainingObjective::RegretWeightedCrossEntropy
        ) {
            sample_weight_sum.max(f64::EPSILON)
        } else {
            train_indices.len() as f64
        };
        let (symmetry_gradients, _) = paired_symmetry_gradients(
            &weights,
            symmetry_pairs,
            means,
            scales,
            classes,
            symmetry_loss,
            symmetry_weight,
        );
        for index in 0..weights.len() {
            weights[index] -= learning_rate
                * (gradients[index] / denominator
                    + symmetry_gradients[index]
                    + l2 * weights[index]);
        }
        let absolute_epoch = start_epoch + local_epoch + 1;
        if checkpoint_due(checkpoint_every, absolute_epoch, final_epoch) {
            checkpoint_callback(absolute_epoch, &weights, None, "cpu")?;
        }
    }
    Ok(weights)
}

fn atr_normalized_action_values(row: &TrainingRow, target_clip_atr: f64) -> [f64; 3] {
    let scale = (row.economic_context.atr_price * row.contract_multiplier).max(f64::EPSILON);
    counterfactual_action_pnls(row, row.oracle_position_before)
        .map(|pnl| (pnl / scale).clamp(-target_clip_atr, target_clip_atr))
}

fn economic_head_target(row: &TrainingRow, position: i8, target_clip_atr: f64) -> [f64; 3] {
    let scale = (row.economic_context.atr_price * row.contract_multiplier).max(f64::EPSILON);
    counterfactual_action_pnls(row, position)
        .map(|pnl| (pnl / scale).clamp(-target_clip_atr, target_clip_atr))
}

fn train_economic_head(
    dataset: &TrainingDataset,
    sampling: &EpochSampling,
    means: &[f64],
    scales: &[f64],
    epochs: usize,
    learning_rate: f64,
    l2: f64,
    economic_loss_weight: f64,
    objective: TrainingObjective,
    huber_delta_atr: f64,
    target_clip_atr: f64,
    seed: u64,
) -> Result<EconomicHeadArtifact> {
    if !objective.trains_value_head() {
        bail!("economic value head requested for a non-value training objective");
    }
    let feature_count = dataset.feature_names.len();
    let stride = feature_count + 1;
    let quantiles = if objective == TrainingObjective::QuantileRegression {
        vec![0.1, 0.5, 0.9]
    } else {
        Vec::new()
    };
    // Each state/action pair has an independent linear output. Quantile heads
    // add three outputs per state/action, so the portfolio state at inference
    // cannot leak into feature scaling or be inferred from the oracle path.
    let outputs = 3
        * 3
        * if quantiles.is_empty() {
            1
        } else {
            quantiles.len()
        };
    let mut weights =
        deterministic_initial_weights(feature_count, outputs, seed ^ 0xa5a5_7f4a_31d2_9c61);
    if sampling.indices_for_epoch(0).is_empty() {
        bail!("economic head training split is empty");
    }
    if !learning_rate.is_finite() || learning_rate <= 0.0 || !l2.is_finite() || l2 < 0.0 {
        bail!("economic head requires a positive learning rate and non-negative l2");
    }
    let positions = [-1_i8, 0, 1];
    for epoch in 0..epochs.max(1) {
        let indices = sampling.indices_for_epoch(epoch);
        let mut gradients = vec![0.0; weights.len()];
        for index in indices.iter() {
            let row = &dataset.rows[*index];
            let input = scaled_features(row, means, scales);
            for (position_index, position) in positions.iter().copied().enumerate() {
                let targets = economic_head_target(row, position, target_clip_atr);
                for action in 0..3 {
                    let quantile_count = if quantiles.is_empty() {
                        1
                    } else {
                        quantiles.len()
                    };
                    for quantile_index in 0..quantile_count {
                        let output =
                            (position_index * 3 + action) * quantile_count + quantile_index;
                        let offset = output * stride;
                        let prediction = weights[offset + feature_count]
                            + input
                                .iter()
                                .enumerate()
                                .map(|(feature, value)| weights[offset + feature] * value)
                                .sum::<f64>();
                        let error = if quantiles.is_empty() {
                            let residual = prediction - targets[action];
                            if residual.abs() <= huber_delta_atr {
                                residual
                            } else {
                                huber_delta_atr * residual.signum()
                            }
                        } else {
                            let residual = targets[action] - prediction;
                            if residual >= 0.0 {
                                -quantiles[quantile_index]
                            } else {
                                1.0 - quantiles[quantile_index]
                            }
                        };
                        let loss_weight = if objective == TrainingObjective::MultiTaskHuber {
                            economic_loss_weight
                        } else {
                            1.0
                        };
                        for (feature, value) in input.iter().enumerate() {
                            gradients[offset + feature] += error * loss_weight * value;
                        }
                        gradients[offset + feature_count] += error * loss_weight;
                    }
                }
            }
        }
        let denominator = indices.len().max(1) as f64;
        for (weight, gradient) in weights.iter_mut().zip(gradients) {
            *weight -= learning_rate * (gradient / denominator + l2 * *weight);
        }
    }
    Ok(EconomicHeadArtifact {
        outputs,
        input_count: feature_count,
        includes_portfolio_position: true,
        weights,
        quantiles,
    })
}

#[cfg(feature = "backend-candle")]
fn train_candle_model(
    dataset: &TrainingDataset,
    sampling: &EpochSampling,
    symmetry_pairs: &[(Vec<f64>, Vec<f64>)],
    symmetry_weight: f64,
    symmetry_loss: SymmetryLossKind,
    means: &[f64],
    scales: &[f64],
    epochs: usize,
    learning_rate: f64,
    l2: f64,
    initial_weights: Option<&[f64]>,
    initial_optimizer_state: Option<&OptimizerStateArtifact>,
    requested_device: &str,
    seed: u64,
    start_epoch: usize,
    final_epoch: usize,
    checkpoint_every: usize,
    checkpoint_callback: &mut CheckpointCallback<'_>,
) -> Result<(Vec<f64>, &'static str, OptimizerStateArtifact)> {
    let feature_count = dataset.feature_names.len();
    let classes = dataset.config.label_mode.class_count();
    if sampling.indices_for_epoch(0).is_empty() {
        bail!("training split is empty");
    }
    if !learning_rate.is_finite() || learning_rate <= 0.0 || !l2.is_finite() || l2 < 0.0 {
        bail!("learning_rate must be positive and l2 must be non-negative");
    }

    let mut optimizer_state = initial_optimizer_state.cloned().unwrap_or_else(|| {
        OptimizerStateArtifact::empty(
            feature_count,
            dataset.config.label_mode.class_count(),
            learning_rate,
            l2,
        )
    });
    optimizer_state
        .validate(feature_count, dataset.config.label_mode.class_count())
        .or_else(|error| {
            if initial_optimizer_state.is_some() {
                Err(error)
            } else {
                Ok(())
            }
        })?;

    // Candle's CPU backend intentionally cannot seed its RNG. Seed before
    // construction where supported, then overwrite the initializer with the
    // same explicit host-generated weights used by every backend.
    let (device, device_label) = candle_training_device(requested_device)?;
    let _ = device.set_seed(seed);
    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let classifier = linear(feature_count, classes, vb.pp("classifier"))?;

    let policy_weights = initial_weights
        .map(|weights| weights.to_vec())
        .unwrap_or_else(|| deterministic_initial_weights(feature_count, classes, seed));
    let stride = feature_count + 1;
    if policy_weights.len() != classes * stride {
        bail!("resume policy weight shape does not match feature count");
    }
    let mut weights = Vec::with_capacity(classes * feature_count);
    let mut biases = Vec::with_capacity(classes);
    for class in 0..classes {
        let offset = class * stride;
        weights.extend(
            policy_weights[offset..offset + feature_count]
                .iter()
                .map(|value| *value as f32),
        );
        biases.push(policy_weights[offset + feature_count] as f32);
    }
    varmap.set_one(
        "classifier.weight",
        Tensor::from_vec(weights, (classes, feature_count), &device)?,
    )?;
    varmap.set_one(
        "classifier.bias",
        Tensor::from_vec(biases, classes, &device)?,
    )?;

    let (weight_var, bias_var) = {
        let data = varmap.data().lock().unwrap();
        (
            data.get("classifier.weight")
                .cloned()
                .context("Candle classifier weight variable is missing")?,
            data.get("classifier.bias")
                .cloned()
                .context("Candle classifier bias variable is missing")?,
        )
    };
    let mut weight_first_moment = Tensor::from_vec(
        optimizer_state
            .weight_first_moment
            .iter()
            .map(|value| *value as f32)
            .collect::<Vec<_>>(),
        (classes, feature_count),
        &device,
    )?;
    let mut weight_second_moment = Tensor::from_vec(
        optimizer_state
            .weight_second_moment
            .iter()
            .map(|value| *value as f32)
            .collect::<Vec<_>>(),
        (classes, feature_count),
        &device,
    )?;
    let mut bias_first_moment = Tensor::from_vec(
        optimizer_state
            .bias_first_moment
            .iter()
            .map(|value| *value as f32)
            .collect::<Vec<_>>(),
        classes,
        &device,
    )?;
    let mut bias_second_moment = Tensor::from_vec(
        optimizer_state
            .bias_second_moment
            .iter()
            .map(|value| *value as f32)
            .collect::<Vec<_>>(),
        classes,
        &device,
    )?;

    for local_epoch in 0..epochs.max(1) {
        let train_indices = sampling.indices_for_epoch(start_epoch + local_epoch);
        let mut features = Vec::with_capacity(train_indices.len() * feature_count);
        let mut targets = Vec::with_capacity(train_indices.len());
        for index in train_indices.iter() {
            let row = &dataset.rows[*index];
            features.extend(
                scaled_features(row, means, scales)
                    .into_iter()
                    .map(|value| value as f32),
            );
            targets.push(class_index(row.label_action, dataset.config.label_mode) as u32);
        }
        let inputs = Tensor::from_vec(features, (train_indices.len(), feature_count), &device)?;
        let targets = Tensor::from_vec(targets, train_indices.len(), &device)?;
        let logits = classifier.forward(&inputs)?;
        let objective = loss::cross_entropy(&logits, &targets)?;
        let gradients = objective.backward()?;
        let mut weight_gradient = gradients
            .get(weight_var.as_tensor())
            .cloned()
            .context("Candle classifier weight gradient is missing")?;
        let mut bias_gradient = gradients
            .get(bias_var.as_tensor())
            .cloned()
            .context("Candle classifier bias gradient is missing")?;
        if symmetry_weight > 0.0 && !symmetry_pairs.is_empty() {
            let (extra, _) = paired_symmetry_gradients(
                &candle_policy_weights(&classifier, feature_count, classes)?,
                symmetry_pairs,
                means,
                scales,
                classes,
                symmetry_loss,
                symmetry_weight,
            );
            let extra_weights = (0..classes)
                .flat_map(|class| {
                    let offset = class * (feature_count + 1);
                    extra[offset..offset + feature_count]
                        .iter()
                        .map(|value| *value as f32)
                })
                .collect::<Vec<_>>();
            let extra_biases = (0..classes)
                .map(|class| extra[class * (feature_count + 1) + feature_count] as f32)
                .collect::<Vec<_>>();
            let extra_weight_tensor =
                Tensor::from_vec(extra_weights, (classes, feature_count), &device)?;
            let extra_bias_tensor = Tensor::from_vec(extra_biases, classes, &device)?;
            weight_gradient = (&weight_gradient + &extra_weight_tensor)?;
            bias_gradient = (&bias_gradient + &extra_bias_tensor)?;
        }

        optimizer_state.step += 1;
        let step = optimizer_state.step as i32;
        let factor_1 = 1.0 - optimizer_state.beta1;
        let factor_2 = 1.0 - optimizer_state.beta2;
        weight_first_moment = ((&weight_first_moment * optimizer_state.beta1)?
            + (weight_gradient.clone() * factor_1)?)?;
        weight_second_moment = ((&weight_second_moment * optimizer_state.beta2)?
            + (weight_gradient.sqr()? * factor_2)?)?;
        bias_first_moment =
            ((&bias_first_moment * optimizer_state.beta1)? + (bias_gradient.clone() * factor_1)?)?;
        bias_second_moment =
            ((&bias_second_moment * optimizer_state.beta2)? + (bias_gradient.sqr()? * factor_2)?)?;

        let scale_1 = 1.0 / (1.0 - optimizer_state.beta1.powi(step));
        let scale_2 = 1.0 / (1.0 - optimizer_state.beta2.powi(step));
        let weight_update = ((&weight_first_moment * scale_1)?
            / ((&weight_second_moment * scale_2)?.sqrt()? + optimizer_state.epsilon)?)?;
        let bias_update = ((&bias_first_moment * scale_1)?
            / ((&bias_second_moment * scale_2)?.sqrt()? + optimizer_state.epsilon)?)?;
        let next_weight = ((weight_var.as_tensor()
            * (1.0 - optimizer_state.learning_rate * optimizer_state.weight_decay))?
            - (&weight_update * optimizer_state.learning_rate)?)?;
        let next_bias = ((bias_var.as_tensor()
            * (1.0 - optimizer_state.learning_rate * optimizer_state.weight_decay))?
            - (&bias_update * optimizer_state.learning_rate)?)?;
        weight_var.set(&next_weight)?;
        bias_var.set(&next_bias)?;

        let absolute_epoch = start_epoch + local_epoch + 1;
        if checkpoint_due(checkpoint_every, absolute_epoch, final_epoch) {
            let packed = candle_policy_weights(&classifier, feature_count, classes)?;
            let mut checkpoint_optimizer_state = optimizer_state.clone();
            checkpoint_optimizer_state.weight_first_moment = weight_first_moment
                .to_vec2::<f32>()?
                .into_iter()
                .flatten()
                .map(|value| value as f64)
                .collect();
            checkpoint_optimizer_state.weight_second_moment = weight_second_moment
                .to_vec2::<f32>()?
                .into_iter()
                .flatten()
                .map(|value| value as f64)
                .collect();
            checkpoint_optimizer_state.bias_first_moment = bias_first_moment
                .to_vec1::<f32>()?
                .into_iter()
                .map(|value| value as f64)
                .collect();
            checkpoint_optimizer_state.bias_second_moment = bias_second_moment
                .to_vec1::<f32>()?
                .into_iter()
                .map(|value| value as f64)
                .collect();
            checkpoint_callback(
                absolute_epoch,
                &packed,
                Some(&checkpoint_optimizer_state),
                device_label,
            )?;
        }
    }

    let packed = candle_policy_weights(&classifier, feature_count, classes)?;
    optimizer_state.weight_first_moment = weight_first_moment
        .to_vec2::<f32>()?
        .into_iter()
        .flatten()
        .map(|value| value as f64)
        .collect();
    optimizer_state.weight_second_moment = weight_second_moment
        .to_vec2::<f32>()?
        .into_iter()
        .flatten()
        .map(|value| value as f64)
        .collect();
    optimizer_state.bias_first_moment = bias_first_moment
        .to_vec1::<f32>()?
        .into_iter()
        .map(|value| value as f64)
        .collect();
    optimizer_state.bias_second_moment = bias_second_moment
        .to_vec1::<f32>()?
        .into_iter()
        .map(|value| value as f64)
        .collect();
    Ok((packed, device_label, optimizer_state))
}

#[cfg(feature = "backend-candle")]
fn candle_policy_weights(
    classifier: &candle_nn::Linear,
    feature_count: usize,
    classes: usize,
) -> Result<Vec<f64>> {
    let weight = classifier
        .weight()
        .to_vec2::<f32>()
        .context("read Candle classifier weights")?;
    let bias = classifier
        .bias()
        .context("Candle classifier is missing a bias")?
        .to_vec1::<f32>()
        .context("read Candle classifier bias")?;
    if weight.len() != classes || weight.iter().any(|row| row.len() != feature_count) {
        bail!("Candle classifier weight shape does not match feature count");
    }
    let mut packed = Vec::with_capacity(classes * (feature_count + 1));
    for class in 0..classes {
        packed.extend(weight[class].iter().map(|value| *value as f64));
        packed.push(bias[class] as f64);
    }
    Ok(packed)
}

#[cfg(feature = "backend-candle")]
fn candle_training_device(requested: &str) -> Result<(Device, &'static str)> {
    match requested.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => {
            #[cfg(feature = "backend-candle-cuda")]
            if midas_env::ml::candle_cuda::auto_is_allowed() {
                match Device::new_cuda(0) {
                    Ok(device) => return Ok((device, "cuda")),
                    Err(error) => {
                        eprintln!(
                            "warning: Candle supervised auto CUDA initialization failed; falling back to CPU: {error:#}"
                        );
                    }
                }
            }
            Ok((Device::Cpu, "cpu"))
        }
        "cpu" => Ok((Device::Cpu, "cpu")),
        "cuda" | "cuda:0" => {
            ensure_candle_cuda_policy()?;
            #[cfg(feature = "backend-candle-cuda")]
            {
                return Ok((
                    Device::new_cuda(0).context("initialize Candle CUDA device")?,
                    "cuda",
                ));
            }
            #[cfg(not(feature = "backend-candle-cuda"))]
            {
                bail!(
                    "Candle CUDA requires the `backend-candle-cuda` Cargo feature; rebuild with that feature"
                )
            }
        }
        "mps" | "metal" => bail!(
            "Candle Metal is not wired into supervised training; use Candle CPU/CUDA or Burn MLX"
        ),
        other => bail!("unsupported Candle device `{other}`"),
    }
}

#[cfg(feature = "backend-candle")]
fn ensure_candle_cuda_policy() -> Result<()> {
    if let Some(reason) = midas_env::ml::candle_cuda::explicit_block_reason() {
        bail!("{reason}");
    }
    Ok(())
}

#[cfg(feature = "backend-burn")]
// The supervised classifier is a tiny, dense CPU workload.  Burn's CubeCL
// CPU backend is optimized for larger fused kernels and can spend minutes
// compiling/dispatching a 1xN linear update.  NdArray is the same Burn
// autodiff API with a deterministic host implementation, and is also what
// the GA/RL CPU paths use for their small-matrix workloads.
type BurnCpuAutodiff = Autodiff<NdArray<f32, i32>>;

#[cfg(feature = "backend-burn-cuda")]
type BurnCudaAutodiff = Autodiff<Cuda<f32, i32>>;

#[cfg(feature = "backend-burn-mlx")]
type BurnMlxAutodiff = Autodiff<Mlx<f32>>;

#[cfg(feature = "backend-burn")]
fn train_burn_model(
    dataset: &TrainingDataset,
    sampling: &EpochSampling,
    symmetry_pairs: &[(Vec<f64>, Vec<f64>)],
    symmetry_weight: f64,
    symmetry_loss: SymmetryLossKind,
    means: &[f64],
    scales: &[f64],
    epochs: usize,
    learning_rate: f64,
    l2: f64,
    initial_weights: Option<&[f64]>,
    initial_optimizer_state: Option<&OptimizerStateArtifact>,
    requested_device: &str,
    seed: u64,
    start_epoch: usize,
    final_epoch: usize,
    checkpoint_every: usize,
    checkpoint_callback: &mut CheckpointCallback<'_>,
) -> Result<(Vec<f64>, &'static str, OptimizerStateArtifact)> {
    let runtime = midas_env::ml::ComputeRuntime::parse(requested_device)?;
    match runtime {
        midas_env::ml::ComputeRuntime::Cpu => train_burn_model_on::<BurnCpuAutodiff>(
            dataset,
            sampling,
            symmetry_pairs,
            symmetry_weight,
            symmetry_loss,
            means,
            scales,
            epochs,
            learning_rate,
            l2,
            initial_weights,
            initial_optimizer_state,
            &NdArrayDevice::Cpu,
            "cpu",
            seed,
            start_epoch,
            final_epoch,
            checkpoint_every,
            checkpoint_callback,
        ),
        midas_env::ml::ComputeRuntime::Auto => {
            #[cfg(all(target_os = "macos", feature = "backend-burn-mlx"))]
            {
                return train_burn_model_on::<BurnMlxAutodiff>(
                    dataset,
                    sampling,
                    symmetry_pairs,
                    symmetry_weight,
                    symmetry_loss,
                    means,
                    scales,
                    epochs,
                    learning_rate,
                    l2,
                    initial_weights,
                    initial_optimizer_state,
                    &MlxDevice::default(),
                    "mps",
                    seed,
                    start_epoch,
                    final_epoch,
                    checkpoint_every,
                    checkpoint_callback,
                );
            }
            #[cfg(all(
                not(all(target_os = "macos", feature = "backend-burn-mlx")),
                feature = "backend-burn-cuda"
            ))]
            {
                let device = CudaDevice::default();
                if burn_cuda_device_is_usable(&device) {
                    return train_burn_model_on::<BurnCudaAutodiff>(
                        dataset,
                        sampling,
                        symmetry_pairs,
                        symmetry_weight,
                        symmetry_loss,
                        means,
                        scales,
                        epochs,
                        learning_rate,
                        l2,
                        initial_weights,
                        initial_optimizer_state,
                        &device,
                        "cuda",
                        seed,
                        start_epoch,
                        final_epoch,
                        checkpoint_every,
                        checkpoint_callback,
                    );
                }
                eprintln!(
                    "warning: Burn auto runtime could not verify a usable CUDA accelerator; falling back to CPU"
                );
            }
            {
                train_burn_model_on::<BurnCpuAutodiff>(
                    dataset,
                    sampling,
                    symmetry_pairs,
                    symmetry_weight,
                    symmetry_loss,
                    means,
                    scales,
                    epochs,
                    learning_rate,
                    l2,
                    initial_weights,
                    initial_optimizer_state,
                    &NdArrayDevice::Cpu,
                    "cpu",
                    seed,
                    start_epoch,
                    final_epoch,
                    checkpoint_every,
                    checkpoint_callback,
                )
            }
        }
        midas_env::ml::ComputeRuntime::Cuda => {
            #[cfg(feature = "backend-burn-cuda")]
            {
                let device = CudaDevice::default();
                if !burn_cuda_device_is_usable(&device) {
                    bail!(
                        "Burn CUDA was explicitly requested, but no usable CUDA accelerator was detected on this host"
                    );
                }
                return train_burn_model_on::<BurnCudaAutodiff>(
                    dataset,
                    sampling,
                    symmetry_pairs,
                    symmetry_weight,
                    symmetry_loss,
                    means,
                    scales,
                    epochs,
                    learning_rate,
                    l2,
                    initial_weights,
                    initial_optimizer_state,
                    &device,
                    "cuda",
                    seed,
                    start_epoch,
                    final_epoch,
                    checkpoint_every,
                    checkpoint_callback,
                );
            }
            #[cfg(not(feature = "backend-burn-cuda"))]
            {
                bail!(
                    "Burn CUDA requires the `backend-burn-cuda` Cargo feature; rebuild with that feature"
                )
            }
        }
        midas_env::ml::ComputeRuntime::Mps => {
            #[cfg(all(target_os = "macos", feature = "backend-burn-mlx"))]
            {
                return train_burn_model_on::<BurnMlxAutodiff>(
                    dataset,
                    sampling,
                    symmetry_pairs,
                    symmetry_weight,
                    symmetry_loss,
                    means,
                    scales,
                    epochs,
                    learning_rate,
                    l2,
                    initial_weights,
                    initial_optimizer_state,
                    &MlxDevice::default(),
                    "mps",
                    seed,
                    start_epoch,
                    final_epoch,
                    checkpoint_every,
                    checkpoint_callback,
                );
            }
            #[cfg(not(all(target_os = "macos", feature = "backend-burn-mlx")))]
            {
                bail!("Burn Metal requires a macOS build with the `backend-burn-mlx` Cargo feature")
            }
        }
    }
}

#[cfg(feature = "backend-burn-cuda")]
fn burn_cuda_device_is_usable(device: &CudaDevice) -> bool {
    // `CudaDevice` is a lightweight descriptor in Burn/CubeCL; constructing it
    // does not prove that the driver and a physical device are usable. Force a
    // tiny allocation/readback and treat either a runtime error or panic as an
    // unavailable accelerator. The auto path can then safely choose NdArray.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        BurnTensor::<BurnCudaAutodiff, 1>::zeros([1], device)
            .to_data()
            .to_vec::<f32>()
            .is_ok()
    }))
    .unwrap_or(false)
}

#[cfg(feature = "backend-burn")]
fn train_burn_model_on<B: AutodiffBackend>(
    dataset: &TrainingDataset,
    sampling: &EpochSampling,
    symmetry_pairs: &[(Vec<f64>, Vec<f64>)],
    symmetry_weight: f64,
    symmetry_loss: SymmetryLossKind,
    means: &[f64],
    scales: &[f64],
    epochs: usize,
    learning_rate: f64,
    l2: f64,
    initial_weights: Option<&[f64]>,
    initial_optimizer_state: Option<&OptimizerStateArtifact>,
    device: &B::Device,
    device_label: &'static str,
    seed: u64,
    start_epoch: usize,
    final_epoch: usize,
    checkpoint_every: usize,
    checkpoint_callback: &mut CheckpointCallback<'_>,
) -> Result<(Vec<f64>, &'static str, OptimizerStateArtifact)> {
    let feature_count = dataset.feature_names.len();
    let classes = dataset.config.label_mode.class_count();
    if sampling.indices_for_epoch(0).is_empty() {
        bail!("training split is empty");
    }
    if !learning_rate.is_finite() || learning_rate <= 0.0 || !l2.is_finite() || l2 < 0.0 {
        bail!("learning_rate must be positive and l2 must be non-negative");
    }

    let mut optimizer_state = initial_optimizer_state.cloned().unwrap_or_else(|| {
        OptimizerStateArtifact::empty(feature_count, classes, learning_rate, l2)
    });
    optimizer_state
        .validate(feature_count, classes)
        .or_else(|error| {
            if initial_optimizer_state.is_some() {
                Err(error)
            } else {
                Ok(())
            }
        })?;

    // Burn's Linear stores weights as [input, output], while the portable
    // supervised policy stores one [class, input, bias] row at a time. Keep
    // that conversion explicit so CPU, Candle, and Burn artifacts are
    // interchangeable and resume does not silently transpose a classifier.
    // Seed before construction, then use explicit host-generated weights so
    // Candle CPU (whose RNG cannot be seeded) follows the same initialization.
    B::seed(device, seed);
    let mut classifier: Linear<B> = LinearConfig::new(feature_count, classes).init(device);
    let policy_weights = initial_weights
        .map(|weights| weights.to_vec())
        .unwrap_or_else(|| deterministic_initial_weights(feature_count, classes, seed));
    let stride = feature_count + 1;
    if policy_weights.len() != classes * stride {
        bail!("resume policy weight shape does not match feature count");
    }
    let mut burn_weights = vec![0.0_f32; feature_count * classes];
    let mut biases = vec![0.0_f32; classes];
    for class in 0..classes {
        let offset = class * stride;
        biases[class] = policy_weights[offset + feature_count] as f32;
        for feature in 0..feature_count {
            burn_weights[feature * classes + class] = policy_weights[offset + feature] as f32;
        }
    }
    classifier.weight = Param::from_data(
        TensorData::new(burn_weights, [feature_count, classes]),
        device,
    );
    classifier.bias = Some(Param::from_data(TensorData::new(biases, [classes]), device));

    let canonical_to_burn = |values: &[f64]| {
        let mut native = vec![0.0_f32; feature_count * classes];
        for class in 0..classes {
            for feature in 0..feature_count {
                native[feature * classes + class] = values[class * feature_count + feature] as f32;
            }
        }
        native
    };
    let burn_to_canonical = |values: Vec<f32>| {
        let mut canonical = vec![0.0_f64; feature_count * classes];
        for class in 0..classes {
            for feature in 0..feature_count {
                canonical[class * feature_count + feature] =
                    values[feature * classes + class] as f64;
            }
        }
        canonical
    };
    let mut weight_first_moment = BurnTensor::<B, 2>::from_data(
        TensorData::new(
            canonical_to_burn(&optimizer_state.weight_first_moment),
            [feature_count, classes],
        ),
        device,
    );
    let mut weight_second_moment = BurnTensor::<B, 2>::from_data(
        TensorData::new(
            canonical_to_burn(&optimizer_state.weight_second_moment),
            [feature_count, classes],
        ),
        device,
    );
    let mut bias_first_moment = BurnTensor::<B, 1>::from_data(
        TensorData::new(
            optimizer_state
                .bias_first_moment
                .iter()
                .map(|value| *value as f32)
                .collect::<Vec<_>>(),
            [classes],
        ),
        device,
    );
    let mut bias_second_moment = BurnTensor::<B, 1>::from_data(
        TensorData::new(
            optimizer_state
                .bias_second_moment
                .iter()
                .map(|value| *value as f32)
                .collect::<Vec<_>>(),
            [classes],
        ),
        device,
    );

    let criterion = CrossEntropyLossConfig::new().init(device);
    for local_epoch in 0..epochs.max(1) {
        let train_indices = sampling.indices_for_epoch(start_epoch + local_epoch);
        let mut features = Vec::with_capacity(train_indices.len() * feature_count);
        let mut targets = Vec::with_capacity(train_indices.len());
        for index in train_indices.iter() {
            let row = &dataset.rows[*index];
            features.extend(
                scaled_features(row, means, scales)
                    .into_iter()
                    .map(|value| value as f32),
            );
            targets.push(class_index(row.label_action, dataset.config.label_mode) as i32);
        }
        let inputs = BurnTensor::<B, 2>::from_data(
            TensorData::new(features, [train_indices.len(), feature_count]),
            device,
        );
        let targets = BurnTensor::<B, 1, Int>::from_data(
            TensorData::new(targets, [train_indices.len()]),
            device,
        );
        let logits = classifier.forward(inputs.clone());
        let objective = criterion.forward(logits, targets.clone());
        let mut gradients = GradientsParams::from_grads(objective.backward(), &classifier);
        let mut weight_gradient = gradients
            .remove::<B::InnerBackend, 2>(classifier.weight.id)
            .map(BurnTensor::<B, 2>::from_inner)
            .context("Burn classifier weight gradient is missing")?;
        let bias_id = classifier
            .bias
            .as_ref()
            .context("Burn classifier is missing a bias")?
            .id;
        let mut bias_gradient = gradients
            .remove::<B::InnerBackend, 1>(bias_id)
            .map(BurnTensor::<B, 1>::from_inner)
            .context("Burn classifier bias gradient is missing")?;
        if symmetry_weight > 0.0 && !symmetry_pairs.is_empty() {
            let current_weights = burn_to_canonical(
                classifier
                    .weight
                    .val()
                    .to_data()
                    .to_vec::<f32>()
                    .context("read Burn classifier weights for symmetry regularization")?,
            );
            let current_biases = classifier
                .bias
                .as_ref()
                .context("Burn classifier is missing a bias")?
                .val()
                .to_data()
                .to_vec::<f32>()
                .context("read Burn classifier biases for symmetry regularization")?;
            let mut packed_weights = vec![0.0; classes * (feature_count + 1)];
            for class in 0..classes {
                let offset = class * (feature_count + 1);
                packed_weights[offset..offset + feature_count].copy_from_slice(
                    &current_weights[class * feature_count..(class + 1) * feature_count],
                );
                packed_weights[offset + feature_count] = current_biases[class] as f64;
            }
            let (extra, _) = paired_symmetry_gradients(
                &packed_weights,
                symmetry_pairs,
                means,
                scales,
                classes,
                symmetry_loss,
                symmetry_weight,
            );
            let canonical_extra = (0..classes)
                .flat_map(|class| {
                    let offset = class * (feature_count + 1);
                    extra[offset..offset + feature_count].iter().copied()
                })
                .collect::<Vec<_>>();
            let burn_extra = canonical_to_burn(&canonical_extra);
            let bias_extra = (0..classes)
                .map(|class| extra[class * (feature_count + 1) + feature_count] as f32)
                .collect::<Vec<_>>();
            weight_gradient = weight_gradient.add(BurnTensor::<B, 2>::from_data(
                TensorData::new(burn_extra, [feature_count, classes]),
                device,
            ));
            bias_gradient = bias_gradient.add(BurnTensor::<B, 1>::from_data(
                TensorData::new(bias_extra, [classes]),
                device,
            ));
        }

        optimizer_state.step += 1;
        let step = optimizer_state.step as i32;
        let beta1 = optimizer_state.beta1 as f32;
        let beta2 = optimizer_state.beta2 as f32;
        let factor_1 = 1.0 - beta1;
        let factor_2 = 1.0 - beta2;
        weight_first_moment = weight_first_moment
            .mul_scalar(beta1)
            .add(weight_gradient.clone().mul_scalar(factor_1));
        weight_second_moment = weight_second_moment
            .mul_scalar(beta2)
            .add(weight_gradient.square().mul_scalar(factor_2));
        bias_first_moment = bias_first_moment
            .mul_scalar(beta1)
            .add(bias_gradient.clone().mul_scalar(factor_1));
        bias_second_moment = bias_second_moment
            .mul_scalar(beta2)
            .add(bias_gradient.square().mul_scalar(factor_2));

        let scale_1 = 1.0 / (1.0 - beta1.powi(step));
        let scale_2 = 1.0 / (1.0 - beta2.powi(step));
        let epsilon = optimizer_state.epsilon as f32;
        let weight_update = weight_first_moment.clone().mul_scalar(scale_1).div(
            weight_second_moment
                .clone()
                .mul_scalar(scale_2)
                .sqrt()
                .add_scalar(epsilon),
        );
        let bias_update = bias_first_moment.clone().mul_scalar(scale_1).div(
            bias_second_moment
                .clone()
                .mul_scalar(scale_2)
                .sqrt()
                .add_scalar(epsilon),
        );
        let decay = 1.0 - (optimizer_state.learning_rate * optimizer_state.weight_decay) as f32;
        let next_weight = classifier
            .weight
            .val()
            .mul_scalar(decay)
            .sub(weight_update.mul_scalar(optimizer_state.learning_rate as f32));
        let next_bias = classifier
            .bias
            .as_ref()
            .context("Burn classifier is missing a bias")?
            .val()
            .mul_scalar(decay)
            .sub(bias_update.mul_scalar(optimizer_state.learning_rate as f32));
        classifier.weight = classifier
            .weight
            .clone()
            .map(|_| next_weight.detach().require_grad());
        let bias = classifier
            .bias
            .take()
            .context("Burn classifier is missing a bias")?;
        classifier.bias = Some(bias.map(|_| next_bias.detach().require_grad()));

        let absolute_epoch = start_epoch + local_epoch + 1;
        if checkpoint_due(checkpoint_every, absolute_epoch, final_epoch) {
            let packed = burn_policy_weights(&classifier, feature_count, classes)?;
            let mut checkpoint_optimizer_state = optimizer_state.clone();
            checkpoint_optimizer_state.weight_first_moment = burn_to_canonical(
                weight_first_moment
                    .to_data()
                    .to_vec::<f32>()
                    .context("read Burn checkpoint weight first moment")?,
            );
            checkpoint_optimizer_state.weight_second_moment = burn_to_canonical(
                weight_second_moment
                    .to_data()
                    .to_vec::<f32>()
                    .context("read Burn checkpoint weight second moment")?,
            );
            checkpoint_optimizer_state.bias_first_moment = bias_first_moment
                .to_data()
                .to_vec::<f32>()
                .context("read Burn checkpoint bias first moment")?
                .into_iter()
                .map(|value| value as f64)
                .collect();
            checkpoint_optimizer_state.bias_second_moment = bias_second_moment
                .to_data()
                .to_vec::<f32>()
                .context("read Burn checkpoint bias second moment")?
                .into_iter()
                .map(|value| value as f64)
                .collect();
            checkpoint_callback(
                absolute_epoch,
                &packed,
                Some(&checkpoint_optimizer_state),
                device_label,
            )?;
        }
    }

    let packed = burn_policy_weights(&classifier, feature_count, classes)?;
    optimizer_state.weight_first_moment = burn_to_canonical(
        weight_first_moment
            .to_data()
            .to_vec::<f32>()
            .context("read Burn weight first moment")?,
    );
    optimizer_state.weight_second_moment = burn_to_canonical(
        weight_second_moment
            .to_data()
            .to_vec::<f32>()
            .context("read Burn weight second moment")?,
    );
    optimizer_state.bias_first_moment = bias_first_moment
        .to_data()
        .to_vec::<f32>()
        .context("read Burn bias first moment")?
        .into_iter()
        .map(|value| value as f64)
        .collect();
    optimizer_state.bias_second_moment = bias_second_moment
        .to_data()
        .to_vec::<f32>()
        .context("read Burn bias second moment")?
        .into_iter()
        .map(|value| value as f64)
        .collect();
    Ok((packed, device_label, optimizer_state))
}

#[cfg(feature = "backend-burn")]
fn burn_policy_weights<B: AutodiffBackend>(
    classifier: &Linear<B>,
    feature_count: usize,
    classes: usize,
) -> Result<Vec<f64>> {
    let weight = classifier
        .weight
        .val()
        .to_data()
        .to_vec::<f32>()
        .context("read Burn classifier weights")?;
    let bias = classifier
        .bias
        .as_ref()
        .context("Burn classifier is missing a bias")?
        .val()
        .to_data()
        .to_vec::<f32>()
        .context("read Burn classifier bias")?;
    if weight.len() != feature_count * classes || bias.len() != classes {
        bail!("Burn classifier weight shape does not match feature count");
    }
    let mut packed = Vec::with_capacity(classes * (feature_count + 1));
    for class in 0..classes {
        for feature in 0..feature_count {
            packed.push(weight[feature * classes + class] as f64);
        }
        packed.push(bias[class] as f64);
    }
    Ok(packed)
}

#[derive(Debug, Clone, Copy)]
struct Prediction {
    class: usize,
    action: i8,
    confidence: f64,
}

fn economic_head_values(
    policy: &PolicyArtifact,
    row: &TrainingRow,
    current_position: i8,
) -> Option<[f64; 3]> {
    let head = policy.economic_head.as_ref()?;
    let quantile_count = if head.quantiles.is_empty() {
        1
    } else {
        head.quantiles.len()
    };
    let expected_outputs = 3 * 3 * quantile_count;
    if head.outputs != expected_outputs
        || head.input_count != policy.feature_count
        || head.weights.len() != head.outputs * (head.input_count + 1)
        || (!head.quantiles.is_empty() && head.quantiles.iter().copied().ne([0.1, 0.5, 0.9]))
    {
        return None;
    }
    let state = match current_position {
        -1 => 0,
        0 => 1,
        1 => 2,
        _ => return None,
    };
    let features = scaled_features(row, &policy.means, &policy.scales);
    let stride = head.input_count + 1;
    let quantile_index = if head.quantiles.is_empty() {
        0
    } else {
        head.quantiles.iter().position(|value| *value == 0.5)?
    };
    Some(std::array::from_fn(|action| {
        let output = (state * 3 + action) * quantile_count + quantile_index;
        let offset = output * stride;
        head.weights[offset + head.input_count]
            + features
                .iter()
                .enumerate()
                .map(|(feature, value)| head.weights[offset + feature] * value)
                .sum::<f64>()
    }))
}

fn policy_class_for_action(policy: &PolicyArtifact, action: i8) -> usize {
    let target = match action {
        1 => "normal",
        0 => "skip",
        -1 => "invert",
        _ => return 0,
    };
    policy
        .class_names
        .iter()
        .position(|name| name.eq_ignore_ascii_case(target))
        .unwrap_or_else(|| {
            if action == -1 {
                policy.classes.saturating_sub(1)
            } else {
                0
            }
        })
}

fn policy_action_for_class(policy: &PolicyArtifact, class: usize) -> i8 {
    match policy.class_names.get(class).map(String::as_str) {
        Some("normal") => 1,
        Some("skip") => 0,
        Some("invert") => -1,
        _ => 0,
    }
}

fn prediction(policy: &PolicyArtifact, row: &TrainingRow, current_position: i8) -> Prediction {
    let input = scaled_features(row, &policy.means, &policy.scales);
    let values = logits(&policy.weights, &input, policy.classes);
    let probabilities = softmax(&values);
    let (class, confidence) = probabilities
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| {
            left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(index, probability)| (index, *probability))
        .unwrap_or((policy.classes.saturating_sub(1), 0.0));
    let classifier_action = policy_action_for_class(policy, class);
    if let Some(values) = economic_head_values(policy, row, current_position) {
        let (best_trade_action, best_trade_value) = if values[0] >= values[2] {
            (1, values[0])
        } else {
            (-1, values[2])
        };
        let action = if best_trade_value <= policy.expected_profit_threshold_atr {
            0
        } else if values[1] > best_trade_value {
            0
        } else {
            best_trade_action
        };
        Prediction {
            class: policy_class_for_action(policy, action),
            action,
            confidence,
        }
    } else {
        Prediction {
            class,
            action: classifier_action,
            confidence,
        }
    }
}

fn transition_cost_for(from: i8, to: i8, round_trip_cost: f64) -> f64 {
    -((from - to).unsigned_abs() as f64 * round_trip_cost / 2.0)
}

fn round_trip_slippage_cost_usd(
    ticks_per_side: f64,
    tick_size: f64,
    contract_multiplier: f64,
) -> f64 {
    2.0 * ticks_per_side * tick_size * contract_multiplier
}

#[derive(Debug, Clone, Copy)]
struct SimulationResult {
    pnl: f64,
    accepted_events: usize,
    abstained_events: usize,
    fallback_events: usize,
    normal_actions: usize,
    skip_actions: usize,
    invert_actions: usize,
    confidence_sum: f64,
}

fn simulate(
    rows: &[TrainingRow],
    indices: &[usize],
    config: &SupervisedConfig,
    policy: Option<&PolicyArtifact>,
    fixed_action: Option<i8>,
) -> SimulationResult {
    simulate_with_confidence_threshold(rows, indices, config, policy, fixed_action, 0.0, None)
}

fn simulate_with_confidence_threshold(
    rows: &[TrainingRow],
    indices: &[usize],
    _config: &SupervisedConfig,
    policy: Option<&PolicyArtifact>,
    fixed_action: Option<i8>,
    confidence_threshold: f64,
    confidence_fallback: Option<i8>,
) -> SimulationResult {
    let mut pnl = 0.0;
    let mut positions = BTreeMap::<(String, String), i8>::new();
    let mut accepted_events = 0usize;
    let mut abstained_events = 0usize;
    let mut fallback_events = 0usize;
    let mut normal_actions = 0usize;
    let mut skip_actions = 0usize;
    let mut invert_actions = 0usize;
    let mut confidence_sum = 0.0;
    for index in indices {
        let row = &rows[*index];
        let key = (row.market_id.clone(), row.session_id.clone());
        let position = positions.get(&key).copied().unwrap_or(0);
        let next = if let Some(action) = fixed_action {
            accepted_events += 1;
            match action {
                1 => normal_actions += 1,
                0 => skip_actions += 1,
                -1 => invert_actions += 1,
                _ => {}
            }
            target_position_for_action(position, row.raw_direction, action)
        } else {
            let policy = policy.expect("policy required");
            let predicted = prediction(policy, row, position);
            confidence_sum += predicted.confidence;
            if policy.economic_head.is_none()
                && confidence_threshold > 0.0
                && predicted.confidence < confidence_threshold
            {
                abstained_events += 1;
                if let Some(action) = confidence_fallback {
                    fallback_events += 1;
                    match action {
                        1 => normal_actions += 1,
                        -1 => invert_actions += 1,
                        _ => {}
                    }
                    target_position_for_action(position, row.raw_direction, action)
                } else {
                    position
                }
            } else {
                accepted_events += 1;
                match predicted.action {
                    1 => normal_actions += 1,
                    0 => skip_actions += 1,
                    -1 => invert_actions += 1,
                    _ => {}
                }
                target_position_for_action(position, row.raw_direction, predicted.action)
            }
        };
        pnl +=
            next as f64 * (row.interval_end_price - row.decision_price) * row.contract_multiplier;
        pnl += transition_cost_for(position, next, row.round_trip_cost);
        let mut next_position = next;
        if row.terminal_event {
            pnl += transition_cost_for(next_position, 0, row.round_trip_cost);
            next_position = 0;
        }
        positions.insert(key, next_position);
    }
    SimulationResult {
        pnl,
        accepted_events,
        abstained_events,
        fallback_events,
        normal_actions,
        skip_actions,
        invert_actions,
        confidence_sum,
    }
}

fn simulate_rule_gate<F>(rows: &[TrainingRow], indices: &[usize], select_action: F) -> f64
where
    F: Fn(&TrainingRow) -> i8,
{
    let mut pnl = 0.0;
    let mut positions = BTreeMap::<(String, String), i8>::new();
    for index in indices {
        let row = &rows[*index];
        let key = (row.market_id.clone(), row.session_id.clone());
        let position = positions.get(&key).copied().unwrap_or(0);
        let next = target_position_for_action(position, row.raw_direction, select_action(row));
        pnl +=
            next as f64 * (row.interval_end_price - row.decision_price) * row.contract_multiplier;
        pnl += transition_cost_for(position, next, row.round_trip_cost);
        let mut next_position = next;
        if row.terminal_event {
            pnl += transition_cost_for(next_position, 0, row.round_trip_cost);
            next_position = 0;
        }
        positions.insert(key, next_position);
    }
    pnl
}

fn target_position_for_action(current: i8, raw_direction: i8, action: i8) -> i8 {
    match action {
        1 => raw_direction,
        -1 => -raw_direction,
        _ => current,
    }
    .clamp(-1, 1)
}

fn action_index(action: i8) -> usize {
    match action {
        1 => 0,
        0 => 1,
        -1 => 2,
        _ => unreachable!("supervised action must be normal, skip, or invert"),
    }
}

fn action_for_class(class: usize, mode: LabelMode) -> i8 {
    match mode {
        LabelMode::NormalSkipInvert => match class {
            0 => 1,
            1 => 0,
            2 => -1,
            _ => unreachable!("class index is validated against label mode"),
        },
        LabelMode::NormalInvert => match class {
            0 => 1,
            1 => -1,
            _ => unreachable!("class index is validated against label mode"),
        },
    }
}

/// Net one-interval counterfactuals for normal, skip, and inverted actions.
/// A skip keeps the current position in the portfolio simulator, so its
/// interval PnL is zero only when the portfolio is flat. Entry, reversal,
/// terminal-close costs follow the same transition-cost model as simulation.
fn counterfactual_action_pnls(row: &TrainingRow, current_position: i8) -> [f64; 3] {
    let delta = row.interval_end_price - row.decision_price;
    [1_i8, 0, -1_i8].map(|action| {
        let next = target_position_for_action(current_position, row.raw_direction, action);
        let mut pnl = next as f64 * delta * row.contract_multiplier
            + transition_cost_for(current_position, next, row.round_trip_cost);
        if row.terminal_event {
            pnl += transition_cost_for(next, 0, row.round_trip_cost);
        }
        pnl
    })
}

#[derive(Default)]
struct OutcomeAccumulator {
    values: Vec<f64>,
    positives: Vec<f64>,
    negatives: Vec<f64>,
    sum: f64,
}

impl OutcomeAccumulator {
    fn push(&mut self, value: f64) {
        self.values.push(value);
        self.sum += value;
        if value > 0.0 {
            self.positives.push(value);
        } else if value < 0.0 {
            self.negatives.push(value);
        }
    }

    fn summary(&self, action: &str) -> EconomicActionSummary {
        let mut ordered = self.values.clone();
        ordered.sort_by(f64::total_cmp);
        let median = if ordered.is_empty() {
            0.0
        } else if ordered.len() % 2 == 0 {
            (ordered[ordered.len() / 2 - 1] + ordered[ordered.len() / 2]) / 2.0
        } else {
            ordered[ordered.len() / 2]
        };
        EconomicActionSummary {
            action: action.to_string(),
            samples: self.values.len(),
            standalone_net_pnl: self.sum,
            mean_net_pnl: if self.values.is_empty() {
                0.0
            } else {
                self.sum / self.values.len() as f64
            },
            median_net_pnl: median,
            mean_positive_net_pnl: (!self.positives.is_empty())
                .then(|| self.positives.iter().sum::<f64>() / self.positives.len() as f64),
            mean_negative_net_pnl: (!self.negatives.is_empty())
                .then(|| self.negatives.iter().sum::<f64>() / self.negatives.len() as f64),
        }
    }
}

#[derive(Default)]
struct ErrorOutcomeAccumulator {
    count: usize,
    absolute_outcome_sum: f64,
    predicted_outcome_sum: f64,
    dynamic_regret_sum: f64,
    absolute_outcomes: Vec<f64>,
}

impl ErrorOutcomeAccumulator {
    fn push(&mut self, row: &TrainingRow, predicted_action: i8) {
        let outcomes = counterfactual_action_pnls(row, row.oracle_position_before);
        let predicted_pnl = outcomes[action_index(predicted_action)];
        let q = row.oracle_action_values;
        let dynamic_regret =
            q.iter().copied().fold(f64::NEG_INFINITY, f64::max) - q[action_index(predicted_action)];
        self.count += 1;
        self.absolute_outcome_sum += predicted_pnl.abs();
        self.predicted_outcome_sum += predicted_pnl;
        self.dynamic_regret_sum += dynamic_regret.max(0.0);
        self.absolute_outcomes.push(predicted_pnl.abs());
    }

    fn finish(self) -> ErrorOutcomeSummary {
        let count = self.count;
        ErrorOutcomeSummary {
            samples: count,
            mean_absolute_counterfactual_pnl: (count > 0)
                .then_some(self.absolute_outcome_sum / count as f64),
            mean_predicted_action_pnl: (count > 0)
                .then_some(self.predicted_outcome_sum / count as f64),
            mean_oracle_dynamic_program_regret: (count > 0)
                .then_some(self.dynamic_regret_sum / count as f64),
            sum_absolute_counterfactual_pnl: self.absolute_outcome_sum,
        }
    }
}

fn action_label_counts_add(counts: &mut BTreeMap<String, usize>, action: i8) {
    let name = match action {
        1 => "normal",
        0 => "skip",
        -1 => "invert",
        _ => unreachable!("supervised action must be normal, skip, or invert"),
    };
    *counts.entry(name.to_string()).or_default() += 1;
}

fn regime_categories(context: EconomicBarContext) -> Vec<(String, String)> {
    let mut categories = Vec::with_capacity(14);
    if context.atr_ratio_14_50.is_finite() {
        categories.push((
            "atr_regime".to_string(),
            if context.atr_ratio_14_50 >= 1.0 {
                "expansion".to_string()
            } else {
                "compression".to_string()
            },
        ));
        categories.push((
            "atr_crossover".to_string(),
            match context.atr_ratio_cross_direction {
                1 => "crossed_into_expansion",
                -1 => "crossed_into_compression",
                _ => "no_cross_on_bar",
            }
            .to_string(),
        ));
        categories.push((
            "atr_ratio_slope".to_string(),
            if context.atr_ratio_slope_3 > 1e-9 {
                "rising".to_string()
            } else if context.atr_ratio_slope_3 < -1e-9 {
                "falling".to_string()
            } else {
                "flat_or_warmup".to_string()
            },
        ));
        categories.push((
            "atr_ratio_acceleration".to_string(),
            if context.atr_ratio_acceleration > 1e-9 {
                "increasing".to_string()
            } else if context.atr_ratio_acceleration < -1e-9 {
                "decreasing".to_string()
            } else {
                "flat_or_warmup".to_string()
            },
        ));
        let duration = context.atr_expansion_bars.max(context.atr_compression_bars);
        categories.push((
            "atr_regime_duration".to_string(),
            if duration < 10 {
                "under_10_bars".to_string()
            } else if duration < 50 {
                "10_to_49_bars".to_string()
            } else {
                "50_plus_bars".to_string()
            },
        ));
    }
    for (name, percentile) in [
        ("atr_percentile_100", context.atr_percentile_100),
        ("atr_percentile_500", context.atr_percentile_500),
    ] {
        if percentile.is_finite() {
            categories.push((
                name.to_string(),
                if percentile <= 0.2 {
                    "bottom_20pct".to_string()
                } else if percentile >= 0.8 {
                    "top_20pct".to_string()
                } else {
                    "middle_60pct".to_string()
                },
            ));
        }
    }
    if context.adx_14.is_finite() {
        categories.push((
            "adx_14".to_string(),
            if context.adx_14 >= 25.0 {
                "trending_25_plus".to_string()
            } else if context.adx_14 < 20.0 {
                "ranging_below_20".to_string()
            } else {
                "mid_20_to_25".to_string()
            },
        ));
    }
    if context.efficiency_ratio_14.is_finite() {
        categories.push((
            "efficiency_ratio_14".to_string(),
            if context.efficiency_ratio_14 < 0.2 {
                "low_below_0_2".to_string()
            } else if context.efficiency_ratio_14 >= 0.4 {
                "high_0_4_plus".to_string()
            } else {
                "mid_0_2_to_0_4".to_string()
            },
        ));
    }
    categories
}

fn session_block_bootstrap_95_ci(values: &[f64]) -> Option<BlockBootstrapSummary> {
    const REPLICATES: usize = 2_000;
    const SEED: u64 = 0x6d69_6461_735f_6262;
    if values.len() < 2 || values.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let block_size = 2.min(values.len());
    let mut state = SEED;
    let mut totals = Vec::with_capacity(REPLICATES);
    for _ in 0..REPLICATES {
        let mut total = 0.0;
        let mut sampled = 0usize;
        while sampled < values.len() {
            let start = (splitmix64_next(&mut state) as usize) % values.len();
            for offset in 0..block_size {
                if sampled == values.len() {
                    break;
                }
                total += values[(start + offset) % values.len()];
                sampled += 1;
            }
        }
        totals.push(total);
    }
    totals.sort_by(f64::total_cmp);
    Some(BlockBootstrapSummary {
        session_count: values.len(),
        block_size_sessions: block_size,
        replicates: REPLICATES,
        lower_95_percent: totals
            [((REPLICATES as f64 * 0.025).floor() as usize).min(REPLICATES - 1)],
        upper_95_percent: totals
            [((REPLICATES as f64 * 0.975).floor() as usize).min(REPLICATES - 1)],
        seed: SEED,
    })
}

#[derive(Default)]
struct RegimeOutcomeAccumulator {
    normal: OutcomeAccumulator,
    skip: OutcomeAccumulator,
    invert: OutcomeAccumulator,
    normal_labels: usize,
    skip_labels: usize,
    invert_labels: usize,
}

impl RegimeOutcomeAccumulator {
    fn push(&mut self, row: &TrainingRow) {
        let outcomes = counterfactual_action_pnls(row, 0);
        self.normal.push(outcomes[0]);
        self.skip.push(outcomes[1]);
        self.invert.push(outcomes[2]);
        match row.label_action {
            1 => self.normal_labels += 1,
            0 => self.skip_labels += 1,
            -1 => self.invert_labels += 1,
            _ => {}
        }
    }

    fn finish(self, regime: String, category: String) -> RegimeOutcomeSummary {
        let positive_rate = |accumulator: &OutcomeAccumulator| {
            if accumulator.values.is_empty() {
                0.0
            } else {
                accumulator.positives.len() as f64 / accumulator.values.len() as f64
            }
        };
        RegimeOutcomeSummary {
            regime,
            category,
            samples: self.normal.values.len(),
            normal_mean_net_pnl: self.normal.summary("normal").mean_net_pnl,
            invert_mean_net_pnl: self.invert.summary("invert").mean_net_pnl,
            skip_mean_net_pnl: self.skip.summary("skip").mean_net_pnl,
            normal_positive_rate: positive_rate(&self.normal),
            invert_positive_rate: positive_rate(&self.invert),
            normal_label_count: self.normal_labels,
            skip_label_count: self.skip_labels,
            invert_label_count: self.invert_labels,
        }
    }
}

fn economic_diagnostics(
    dataset: &TrainingDataset,
    indices: &[usize],
    policy: &PolicyArtifact,
) -> EconomicDiagnostics {
    let mut action_pnls = [
        OutcomeAccumulator::default(),
        OutcomeAccumulator::default(),
        OutcomeAccumulator::default(),
    ];
    let mut label_counts = BTreeMap::new();
    let mut predicted_counts = BTreeMap::new();
    let mut correct = ErrorOutcomeAccumulator::default();
    let mut incorrect = ErrorOutcomeAccumulator::default();
    let mut predicted_flat_pnls = Vec::with_capacity(indices.len());
    let mut regime_groups = BTreeMap::<(String, String), RegimeOutcomeAccumulator>::new();
    let mut maximum_dynamic_regret = 0.0_f64;
    let mut maximum_regret_session = None;
    for index in indices {
        let row = &dataset.rows[*index];
        let flat_outcomes = counterfactual_action_pnls(row, 0);
        for (action_index, outcome) in flat_outcomes.into_iter().enumerate() {
            action_pnls[action_index].push(outcome);
        }
        action_label_counts_add(&mut label_counts, row.label_action);
        let predicted = prediction(policy, row, row.oracle_position_before);
        let predicted_action = predicted.action;
        action_label_counts_add(&mut predicted_counts, predicted_action);
        let state_outcomes = counterfactual_action_pnls(row, row.oracle_position_before);
        predicted_flat_pnls.push(state_outcomes[action_index(predicted_action)]);
        let error_accumulator =
            if predicted.class == class_index(row.label_action, dataset.config.label_mode) {
                &mut correct
            } else {
                &mut incorrect
            };
        error_accumulator.push(row, predicted_action);
        let q_best = row
            .oracle_action_values
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let q_regret = (q_best - row.oracle_action_values[action_index(predicted_action)]).max(0.0);
        if q_regret > maximum_dynamic_regret {
            maximum_dynamic_regret = q_regret;
            maximum_regret_session = Some(row.session_id.clone());
        }
        for (regime, category) in regime_categories(row.economic_context) {
            regime_groups
                .entry((regime, category))
                .or_default()
                .push(row);
        }
    }

    let total_absolute: f64 = predicted_flat_pnls.iter().map(|value| value.abs()).sum();
    let mut by_absolute = predicted_flat_pnls
        .iter()
        .map(|value| value.abs())
        .collect::<Vec<_>>();
    by_absolute.sort_by(f64::total_cmp);
    let top_count = ((by_absolute.len() as f64 * 0.1).ceil() as usize)
        .max(1)
        .min(by_absolute.len());
    let top_decile_absolute_pnl_share = if total_absolute > f64::EPSILON {
        by_absolute.iter().rev().take(top_count).sum::<f64>() / total_absolute
    } else {
        0.0
    };
    let total_positive = predicted_flat_pnls
        .iter()
        .map(|value| value.max(0.0))
        .sum::<f64>();
    let mut positive = predicted_flat_pnls
        .iter()
        .copied()
        .filter(|value| *value > 0.0)
        .collect::<Vec<_>>();
    positive.sort_by(f64::total_cmp);
    let top_decile_positive_pnl_share = if total_positive > f64::EPSILON {
        positive.iter().rev().take(top_count).sum::<f64>() / total_positive
    } else {
        0.0
    };

    let mut by_session = BTreeMap::<(String, String), Vec<usize>>::new();
    for index in indices {
        let row = &dataset.rows[*index];
        by_session
            .entry((row.market_id.clone(), row.session_id.clone()))
            .or_default()
            .push(*index);
    }
    let mut session_portfolio_pnl = by_session
        .into_iter()
        .map(
            |((market_id, session_id), session_indices)| SessionOutcomeSummary {
                market_id,
                session_id,
                events: session_indices.len(),
                portfolio_net_pnl: simulate(
                    &dataset.rows,
                    &session_indices,
                    &dataset.config,
                    Some(policy),
                    None,
                )
                .pnl,
            },
        )
        .collect::<Vec<_>>();
    session_portfolio_pnl.sort_by(|left, right| {
        right
            .portfolio_net_pnl
            .total_cmp(&left.portfolio_net_pnl)
            .then_with(|| left.session_id.cmp(&right.session_id))
    });
    let mut session_totals = BTreeMap::<String, f64>::new();
    for outcome in &session_portfolio_pnl {
        *session_totals
            .entry(outcome.session_id.clone())
            .or_default() += outcome.portfolio_net_pnl;
    }
    let session_block_bootstrap_95_ci =
        session_block_bootstrap_95_ci(&session_totals.values().copied().collect::<Vec<_>>());
    let simple_rule_gates = vec![
        RuleGateSummary {
            rule: "normal_when_atr14_50_ratio_at_least_1_else_invert".to_string(),
            net_pnl: simulate_rule_gate(dataset.rows.as_slice(), indices, |row| {
                if row.economic_context.atr_ratio_14_50 >= 1.0 {
                    1
                } else {
                    -1
                }
            }),
        },
        RuleGateSummary {
            rule: "invert_when_atr14_50_ratio_at_least_1_else_normal".to_string(),
            net_pnl: simulate_rule_gate(dataset.rows.as_slice(), indices, |row| {
                if row.economic_context.atr_ratio_14_50 >= 1.0 {
                    -1
                } else {
                    1
                }
            }),
        },
        RuleGateSummary {
            rule: "normal_when_adx14_at_least_25_else_invert".to_string(),
            net_pnl: simulate_rule_gate(dataset.rows.as_slice(), indices, |row| {
                if row.economic_context.adx_14 >= 25.0 {
                    1
                } else {
                    -1
                }
            }),
        },
        RuleGateSummary {
            rule: "normal_when_er14_at_least_0_3_else_invert".to_string(),
            net_pnl: simulate_rule_gate(dataset.rows.as_slice(), indices, |row| {
                if row.economic_context.efficiency_ratio_14 >= 0.3 {
                    1
                } else {
                    -1
                }
            }),
        },
    ];
    let round_trip_cost_stress = [1.0, 1.5, 2.0]
        .into_iter()
        .map(|multiplier| {
            let mut adjusted_rows = dataset.rows.clone();
            let mut cost_sum = 0.0;
            for index in indices {
                adjusted_rows[*index].round_trip_cost *= multiplier;
                cost_sum += adjusted_rows[*index].round_trip_cost;
            }
            CostStressSummary {
                round_trip_cost_multiplier: multiplier,
                mean_round_trip_cost_usd: if indices.is_empty() {
                    0.0
                } else {
                    cost_sum / indices.len() as f64
                },
                policy_net_pnl: simulate(
                    &adjusted_rows,
                    indices,
                    &dataset.config,
                    Some(policy),
                    None,
                )
                .pnl,
                always_normal_net_pnl: simulate(
                    &adjusted_rows,
                    indices,
                    &dataset.config,
                    None,
                    Some(1),
                )
                .pnl,
                always_inverted_net_pnl: simulate(
                    &adjusted_rows,
                    indices,
                    &dataset.config,
                    None,
                    Some(-1),
                )
                .pnl,
                always_skip_net_pnl: simulate(
                    &adjusted_rows,
                    indices,
                    &dataset.config,
                    None,
                    Some(0),
                )
                .pnl,
            }
        })
        .collect();
    let slippage_tick_stress = [0.0, 0.5, 1.0, 2.0]
        .into_iter()
        .map(|ticks_per_side| {
            let mut adjusted_rows = dataset.rows.clone();
            let mut added_cost_sum = 0.0;
            for index in indices {
                let row = &dataset.rows[*index];
                let mut market = row.market_id.splitn(2, ':');
                let instrument = market.next().unwrap_or("UNKNOWN");
                let contract = market.next().unwrap_or("UNKNOWN");
                let tick_size = standard_tick_size(instrument, contract)
                    .or(dataset.tick_size)
                    .unwrap_or(0.0);
                // One tick of adverse slippage on each side adds two tick
                // values to the round-trip cost used by the portfolio sim.
                let added_round_trip_cost = round_trip_slippage_cost_usd(
                    ticks_per_side,
                    tick_size,
                    row.contract_multiplier,
                );
                adjusted_rows[*index].round_trip_cost += added_round_trip_cost;
                added_cost_sum += added_round_trip_cost;
            }
            SlippageStressSummary {
                slippage_ticks_per_side: ticks_per_side,
                mean_added_round_trip_cost_usd: if indices.is_empty() {
                    0.0
                } else {
                    added_cost_sum / indices.len() as f64
                },
                policy_net_pnl: simulate(
                    &adjusted_rows,
                    indices,
                    &dataset.config,
                    Some(policy),
                    None,
                )
                .pnl,
                always_normal_net_pnl: simulate(
                    &adjusted_rows,
                    indices,
                    &dataset.config,
                    None,
                    Some(1),
                )
                .pnl,
                always_inverted_net_pnl: simulate(
                    &adjusted_rows,
                    indices,
                    &dataset.config,
                    None,
                    Some(-1),
                )
                .pnl,
                always_skip_net_pnl: simulate(
                    &adjusted_rows,
                    indices,
                    &dataset.config,
                    None,
                    Some(0),
                )
                .pnl,
            }
        })
        .collect();
    let conditional_action_outcomes = regime_groups
        .into_iter()
        .map(|((regime, category), accumulator)| accumulator.finish(regime, category))
        .collect();
    let skip_count_delta = *predicted_counts.get("skip").unwrap_or(&0) as isize
        - *label_counts.get("skip").unwrap_or(&0) as isize;
    EconomicDiagnostics {
        action_outcomes: vec![
            action_pnls[0].summary("normal"),
            action_pnls[1].summary("skip"),
            action_pnls[2].summary("invert"),
        ],
        label_action_counts: label_counts,
        predicted_action_counts: predicted_counts,
        skip_count_delta,
        correct_predictions: correct.finish(),
        incorrect_predictions: incorrect.finish(),
        top_decile_absolute_pnl_share,
        top_decile_positive_pnl_share,
        worst_oracle_dynamic_program_regret: maximum_dynamic_regret,
        worst_oracle_dynamic_program_regret_session: maximum_regret_session,
        session_portfolio_pnl,
        session_block_bootstrap_95_ci,
        simple_rule_gates,
        round_trip_cost_stress,
        slippage_tick_stress,
        conditional_action_outcomes,
    }
}

fn metrics_for(
    name: &str,
    dataset: &TrainingDataset,
    indices: &[usize],
    policy: &PolicyArtifact,
) -> SplitMetrics {
    metrics_for_with_confidence_threshold(name, dataset, indices, policy, 0.0, None)
}

fn metrics_for_with_confidence_threshold(
    name: &str,
    dataset: &TrainingDataset,
    indices: &[usize],
    policy: &PolicyArtifact,
    confidence_threshold: f64,
    confidence_fallback: Option<i8>,
) -> SplitMetrics {
    let classes = policy.classes;
    let mut confusion = vec![vec![0usize; classes]; classes];
    let mut cross_entropy = 0.0;
    let mut brier_sum = 0.0;
    let mut calibration_count = [0usize; 10];
    let mut calibration_confidence = [0.0_f64; 10];
    let mut calibration_correct = [0usize; 10];
    let mut selected_action_correct = 0usize;
    let inference_started = Instant::now();
    for index in indices {
        let row = &dataset.rows[*index];
        let input = scaled_features(row, &policy.means, &policy.scales);
        let probabilities = softmax(&logits(&policy.weights, &input, classes));
        let target = class_index(row.label_action, dataset.config.label_mode);
        let predicted = probabilities
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| {
                left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(class, _)| class)
            .unwrap_or_else(|| classes.saturating_sub(1));
        confusion[target][predicted] += 1;
        cross_entropy -= probabilities[target].max(1e-12).ln();
        for (class, probability) in probabilities.iter().enumerate() {
            let target_value = if class == target { 1.0 } else { 0.0 };
            brier_sum += (probability - target_value).powi(2);
        }
        let confidence = probabilities
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let bin = ((confidence * 10.0) as usize).min(9);
        calibration_count[bin] += 1;
        calibration_confidence[bin] += confidence;
        calibration_correct[bin] += usize::from(predicted == target);
        let selected = prediction(policy, row, row.oracle_position_before);
        selected_action_correct += usize::from(selected.action == row.label_action);
    }
    let inference_microseconds_total = inference_started.elapsed().as_secs_f64() * 1_000_000.0;
    let rows = indices.len();
    let accuracy = if rows == 0 {
        0.0
    } else {
        (0..classes)
            .map(|class| confusion[class][class])
            .sum::<usize>() as f64
            / rows as f64
    };
    let macro_f1 = (0..classes)
        .map(|class| {
            let tp = confusion[class][class] as f64;
            let fp = (0..classes)
                .map(|other| confusion[other][class])
                .sum::<usize>() as f64
                - tp;
            let fn_ = (0..classes)
                .map(|other| confusion[class][other])
                .sum::<usize>() as f64
                - tp;
            if tp == 0.0 || 2.0 * tp + fp + fn_ == 0.0 {
                0.0
            } else {
                2.0 * tp / (2.0 * tp + fp + fn_)
            }
        })
        .sum::<f64>()
        / classes as f64;
    let brier_score = if rows == 0 {
        0.0
    } else {
        brier_sum / rows as f64
    };
    let expected_calibration_error_10_bins = if rows == 0 {
        0.0
    } else {
        calibration_count
            .iter()
            .enumerate()
            .filter(|(_, count)| **count > 0)
            .map(|(bin, count)| {
                let accuracy = calibration_correct[bin] as f64 / *count as f64;
                let confidence = calibration_confidence[bin] / *count as f64;
                (*count as f64 / rows as f64) * (accuracy - confidence).abs()
            })
            .sum()
    };
    let predicted = simulate_with_confidence_threshold(
        &dataset.rows,
        indices,
        &dataset.config,
        Some(policy),
        None,
        confidence_threshold,
        confidence_fallback,
    );
    let oracle = simulate_labels(&dataset.rows, indices, &dataset.config);
    let normal = simulate(&dataset.rows, indices, &dataset.config, None, Some(1));
    let skip = simulate(&dataset.rows, indices, &dataset.config, None, Some(0));
    let invert = simulate(&dataset.rows, indices, &dataset.config, None, Some(-1));
    let economic_diagnostics = economic_diagnostics(dataset, indices, policy);
    SplitMetrics {
        split: name.to_string(),
        rows,
        sessions: indices
            .iter()
            .map(|index| dataset.rows[*index].session_id.as_str())
            .collect::<BTreeSet<_>>()
            .len(),
        accuracy,
        selected_action_accuracy: if rows == 0 {
            0.0
        } else {
            selected_action_correct as f64 / rows as f64
        },
        probability_metrics_describe_primary_decisions: policy.training_objective
            == TrainingObjective::CrossEntropy.as_str()
            && policy.economic_head.is_none(),
        cross_entropy: if rows == 0 {
            0.0
        } else {
            cross_entropy / rows as f64
        },
        macro_f1,
        brier_score,
        expected_calibration_error_10_bins,
        predicted_pnl: predicted.pnl,
        oracle_pnl: oracle.pnl,
        always_normal_pnl: normal.pnl,
        always_skip_pnl: skip.pnl,
        always_invert_pnl: invert.pnl,
        oracle_regret: oracle.pnl - predicted.pnl,
        confidence_threshold,
        accepted_events: predicted.accepted_events,
        abstained_events: predicted.abstained_events,
        fallback_events: predicted.fallback_events,
        normal_actions: predicted.normal_actions,
        skip_actions: predicted.skip_actions,
        invert_actions: predicted.invert_actions,
        coverage: if rows == 0 {
            0.0
        } else {
            predicted.accepted_events as f64 / rows as f64
        },
        mean_confidence: if rows == 0 {
            0.0
        } else {
            predicted.confidence_sum / rows as f64
        },
        inference_microseconds_total,
        inference_microseconds_per_row: if rows == 0 {
            0.0
        } else {
            inference_microseconds_total / rows as f64
        },
        economic_diagnostics,
    }
}

fn market_execution_metrics(dataset: &TrainingDataset) -> Vec<MarketExecutionMetrics> {
    let markets = dataset
        .rows
        .iter()
        .map(|row| row.market_id.as_str())
        .collect::<BTreeSet<_>>();
    markets
        .into_iter()
        .filter_map(|market_id| {
            dataset
                .rows
                .iter()
                .find(|row| row.market_id == market_id)
                .map(|row| MarketExecutionMetrics {
                    market_id: market_id.to_string(),
                    contract_multiplier: row.contract_multiplier,
                    round_trip_cost: row.round_trip_cost,
                })
        })
        .collect()
}

fn market_split_metrics(
    dataset: &TrainingDataset,
    train_indices: &[usize],
    validation_indices: &[usize],
    holdout_indices: &[usize],
    policy: &PolicyArtifact,
    evaluate_holdout: bool,
) -> Vec<MarketSplitMetrics> {
    market_execution_metrics(dataset)
        .into_iter()
        .map(|market| {
            let market_id = market.market_id;
            let for_market = |indices: &[usize]| {
                indices
                    .iter()
                    .copied()
                    .filter(|index| dataset.rows[*index].market_id == market_id)
                    .collect::<Vec<_>>()
            };
            MarketSplitMetrics {
                market_id: market_id.clone(),
                train: metrics_for("train", dataset, &for_market(train_indices), policy),
                validation: metrics_for(
                    "validation",
                    dataset,
                    &for_market(validation_indices),
                    policy,
                ),
                holdout: evaluate_holdout
                    .then(|| metrics_for("holdout", dataset, &for_market(holdout_indices), policy)),
            }
        })
        .collect()
}

fn tick_protection_config(args: &EvaluateArgs) -> Result<Option<TickProtectionConfig>> {
    for (name, value) in [
        ("stop_loss_atr", args.stop_loss_atr),
        ("take_profit_atr", args.take_profit_atr),
        ("trailing_stop_atr", args.trailing_stop_atr),
    ] {
        if value.is_some_and(|value| !value.is_finite() || value <= 0.0) {
            bail!("--{name} must be finite and greater than zero");
        }
    }
    if !args.protective_slippage_ticks_per_side.is_finite()
        || args.protective_slippage_ticks_per_side < 0.0
    {
        bail!("--protective-slippage-ticks-per-side must be finite and non-negative");
    }
    if args.stop_loss_atr.is_none()
        && args.take_profit_atr.is_none()
        && args.trailing_stop_atr.is_none()
        && !args.tick_replay
    {
        return Ok(None);
    }
    Ok(Some(TickProtectionConfig {
        stop_loss_atr: args.stop_loss_atr,
        take_profit_atr: args.take_profit_atr,
        trailing_stop_atr: args.trailing_stop_atr,
        slippage_ticks_per_side: args.protective_slippage_ticks_per_side,
    }))
}

#[derive(Debug, Clone, Copy)]
struct TickReplayPosition {
    side: i8,
    entry_market_price: f64,
    atr_price: f64,
    favorable_price: f64,
    contract_multiplier: f64,
    round_trip_cost: f64,
    slippage_per_side_usd: f64,
}

#[derive(Debug, Clone, Copy)]
enum TickExitReason {
    Stop,
    TakeProfit,
    TrailingStop,
    Signal,
    SessionClose,
}

#[derive(Debug, Clone, Default)]
struct TickSessionAccumulator {
    gross: f64,
    commission: f64,
    slippage: f64,
    net: f64,
    trades: usize,
}

#[derive(Debug, Clone, Default)]
struct TickDirectionalAccumulator {
    gross: f64,
    commission: f64,
    slippage: f64,
    net: f64,
    trades: Vec<f64>,
}

#[derive(Debug, Default)]
struct TickReplayAccumulator {
    gross: f64,
    commission: f64,
    slippage: f64,
    net: f64,
    trades: Vec<f64>,
    session_pnl: BTreeMap<String, TickSessionAccumulator>,
    directional_pnl: BTreeMap<i8, TickDirectionalAccumulator>,
    stop_exits: usize,
    take_profit_exits: usize,
    trailing_stop_exits: usize,
    signal_exits: usize,
    session_close_exits: usize,
    normal_actions: usize,
    skip_actions: usize,
    invert_actions: usize,
    ticks_processed: usize,
    closed_trade_max_drawdown: f64,
    equity_peak: f64,
    mark_to_market_max_drawdown: f64,
    mark_to_market_peak: f64,
}

impl TickReplayAccumulator {
    fn mark(&mut self, position: Option<&TickReplayPosition>, market_price: f64) {
        let unrealized = position
            .map(|open| {
                (market_price - open.entry_market_price)
                    * open.side as f64
                    * open.contract_multiplier
                    - open.round_trip_cost
                    - 2.0 * open.slippage_per_side_usd
            })
            .unwrap_or(0.0);
        let equity = self.net + unrealized;
        self.mark_to_market_peak = self.mark_to_market_peak.max(equity);
        self.mark_to_market_max_drawdown = self
            .mark_to_market_max_drawdown
            .max(self.mark_to_market_peak - equity);
    }

    fn close(
        &mut self,
        position: TickReplayPosition,
        market_exit_price: f64,
        session_id: &str,
        reason: TickExitReason,
    ) {
        let gross = (market_exit_price - position.entry_market_price)
            * position.side as f64
            * position.contract_multiplier;
        let commission = position.round_trip_cost;
        let exit_slippage = if matches!(reason, TickExitReason::TakeProfit) {
            0.0
        } else {
            position.slippage_per_side_usd
        };
        let slippage = position.slippage_per_side_usd + exit_slippage;
        let net = gross - commission - slippage;
        self.gross += gross;
        self.commission += commission;
        self.slippage += slippage;
        self.net += net;
        self.trades.push(net);
        let session = self.session_pnl.entry(session_id.to_string()).or_default();
        session.gross += gross;
        session.commission += commission;
        session.slippage += slippage;
        session.net += net;
        session.trades += 1;
        let directional = self.directional_pnl.entry(position.side).or_default();
        directional.gross += gross;
        directional.commission += commission;
        directional.slippage += slippage;
        directional.net += net;
        directional.trades.push(net);
        self.equity_peak = self.equity_peak.max(self.net);
        self.closed_trade_max_drawdown = self
            .closed_trade_max_drawdown
            .max(self.equity_peak - self.net);
        match reason {
            TickExitReason::Stop => self.stop_exits += 1,
            TickExitReason::TakeProfit => self.take_profit_exits += 1,
            TickExitReason::TrailingStop => self.trailing_stop_exits += 1,
            TickExitReason::Signal => self.signal_exits += 1,
            TickExitReason::SessionClose => self.session_close_exits += 1,
        }
    }
}

fn tick_bracket_exit(
    position: &mut TickReplayPosition,
    price: f64,
    config: TickProtectionConfig,
) -> Option<(TickExitReason, f64)> {
    if position.side > 0 {
        position.favorable_price = position.favorable_price.max(price);
        let fixed_stop = config
            .stop_loss_atr
            .map(|distance| position.entry_market_price - distance * position.atr_price);
        let trailing_stop = config
            .trailing_stop_atr
            .map(|distance| position.favorable_price - distance * position.atr_price);
        let stop = match (fixed_stop, trailing_stop) {
            (Some(fixed), Some(trailing)) if trailing >= fixed => {
                Some((trailing, TickExitReason::TrailingStop))
            }
            (Some(fixed), _) => Some((fixed, TickExitReason::Stop)),
            (None, Some(trailing)) => Some((trailing, TickExitReason::TrailingStop)),
            (None, None) => None,
        };
        if let Some((level, reason)) = stop {
            if price <= level {
                return Some((reason, price));
            }
        }
        if let Some(distance) = config.take_profit_atr {
            let target = position.entry_market_price + distance * position.atr_price;
            if price >= target {
                // A trade print through the target is evidence of a touch, not
                // evidence of queue priority or an executable bid.
                return Some((TickExitReason::TakeProfit, target));
            }
        }
    } else {
        position.favorable_price = position.favorable_price.min(price);
        let fixed_stop = config
            .stop_loss_atr
            .map(|distance| position.entry_market_price + distance * position.atr_price);
        let trailing_stop = config
            .trailing_stop_atr
            .map(|distance| position.favorable_price + distance * position.atr_price);
        let stop = match (fixed_stop, trailing_stop) {
            (Some(fixed), Some(trailing)) if trailing <= fixed => {
                Some((trailing, TickExitReason::TrailingStop))
            }
            (Some(fixed), _) => Some((fixed, TickExitReason::Stop)),
            (None, Some(trailing)) => Some((trailing, TickExitReason::TrailingStop)),
            (None, None) => None,
        };
        if let Some((level, reason)) = stop {
            if price >= level {
                return Some((reason, price));
            }
        }
        if let Some(distance) = config.take_profit_atr {
            let target = position.entry_market_price - distance * position.atr_price;
            if price <= target {
                return Some((TickExitReason::TakeProfit, target));
            }
        }
    }
    None
}

fn raw_trade_range_for_bar(
    bar_ends: &[usize],
    bar_index: usize,
    raw_trade_count: usize,
) -> Result<(usize, usize)> {
    let end = *bar_ends
        .get(bar_index)
        .ok_or_else(|| anyhow::anyhow!("bar {bar_index} has no raw-trade boundary"))?;
    let start = if bar_index == 0 {
        0
    } else {
        *bar_ends
            .get(bar_index - 1)
            .ok_or_else(|| anyhow::anyhow!("bar {bar_index} has no preceding raw-trade boundary"))?
    };
    if start >= end || end > raw_trade_count {
        bail!("bar {bar_index} has invalid raw-trade range {start}..{end}");
    }
    Ok((start, end))
}

fn simulate_tick_protected(
    dataset: &TrainingDataset,
    indices: &[usize],
    policy: &PolicyArtifact,
    config: TickProtectionConfig,
    confidence_threshold: f64,
    confidence_fallback: Option<i8>,
) -> Result<TickProtectionMetrics> {
    if dataset.source_count != 1 {
        bail!("tick-protected evaluation requires a single verified source dataset");
    }
    let trades = dataset.raw_trades.as_ref().ok_or_else(|| {
        anyhow::anyhow!("tick-protected evaluation requires input prepared from raw trades")
    })?;
    let bar_ends = dataset.raw_trade_bar_end_indices.as_ref().ok_or_else(|| {
        anyhow::anyhow!("tick-protected evaluation requires raw-trade boundaries per bar")
    })?;
    let tick_size = dataset
        .tick_size
        .filter(|value| value.is_finite() && *value > 0.0)
        .ok_or_else(|| {
            anyhow::anyhow!("tick-protected evaluation requires a positive tick size")
        })?;
    if bar_ends.len() != dataset.source_bars.close.len()
        || trades.price.len() != trades.timestamp_ns.len()
        || trades.price.len() != trades.size.len()
        || trades.price.iter().any(|price| !price.is_finite())
        || trades
            .timestamp_ns
            .windows(2)
            .any(|window| window[1] < window[0])
        || bar_ends.windows(2).any(|window| window[1] < window[0])
    {
        bail!("verified raw-trade tick data are unordered or bar boundaries are inconsistent");
    }
    let mut sessions = BTreeMap::<String, Vec<usize>>::new();
    for index in indices {
        let row = dataset
            .rows
            .get(*index)
            .ok_or_else(|| anyhow::anyhow!("evaluation row index {index} is invalid"))?;
        sessions
            .entry(row.session_id.clone())
            .or_default()
            .push(*index);
    }
    if sessions.is_empty() {
        bail!("tick-protected evaluation has no selected rows");
    }

    let mut totals = TickReplayAccumulator::default();
    let mut max_entry_price_difference = 0.0_f64;
    let mut max_session_close_price_difference = 0.0_f64;
    for (session_id, mut event_indices) in sessions {
        totals.session_pnl.entry(session_id.clone()).or_default();
        event_indices.sort_by_key(|index| {
            let row = &dataset.rows[*index];
            (row.entry_row_idx, row.timestamp_ns)
        });
        let terminal = event_indices
            .iter()
            .filter_map(|index| {
                let row = &dataset.rows[*index];
                row.terminal_event.then_some(row.interval_end_row_idx)
            })
            .last()
            .ok_or_else(|| {
                anyhow::anyhow!("session {session_id} has no terminal event in selected split")
            })?;
        let terminal_end_price = event_indices
            .iter()
            .map(|index| &dataset.rows[*index])
            .find(|row| row.terminal_event)
            .map(|row| row.interval_end_price)
            .ok_or_else(|| anyhow::anyhow!("session {session_id} has no terminal row"))?;
        let (_, terminal_tick_end) =
            raw_trade_range_for_bar(bar_ends, terminal, trades.price.len())?;
        let mut position: Option<TickReplayPosition> = None;
        let mut cursor: Option<usize> = None;
        let mut last_price = None;

        for index in event_indices {
            let row = &dataset.rows[index];
            if row.entry_row_idx != row.row_idx.saturating_add(1) {
                bail!(
                    "event source row {} does not map to the immediately following entry bar {}",
                    row.row_idx,
                    row.entry_row_idx
                );
            }
            let (event_tick_start, event_tick_end) =
                raw_trade_range_for_bar(bar_ends, row.entry_row_idx, trades.price.len())?;
            if cursor.is_none() {
                cursor = Some(event_tick_start);
            }
            let stop_before = event_tick_start.saturating_add(1);
            while cursor.unwrap() < stop_before {
                let tick_index = cursor.unwrap();
                if tick_index >= event_tick_end {
                    bail!("event bar {} contains no raw trades", row.entry_row_idx);
                }
                let price = trades.price[tick_index];
                last_price = Some(price);
                totals.ticks_processed += 1;
                if let Some(mut open) = position.take() {
                    if let Some((reason, fill_price)) = tick_bracket_exit(&mut open, price, config)
                    {
                        totals.close(open, fill_price, &session_id, reason);
                    } else {
                        position = Some(open);
                    }
                }
                totals.mark(position.as_ref(), price);
                cursor = Some(tick_index + 1);
            }
            // `cursor` is advanced while replaying the market path, so it can
            // no longer identify the current event's first trade. The event
            // decision is anchored to the first print in this entry bar.
            let decision_tick = event_tick_start;
            let decision_price = trades.price[decision_tick];
            max_entry_price_difference =
                max_entry_price_difference.max((decision_price - row.decision_price).abs());
            let current_side = position.map(|open| open.side).unwrap_or(0);
            let predicted = prediction(policy, row, current_side);
            let action = if policy.economic_head.is_none()
                && confidence_threshold > 0.0
                && predicted.confidence < confidence_threshold
            {
                confidence_fallback.unwrap_or(0)
            } else {
                predicted.action
            };
            match action {
                1 => totals.normal_actions += 1,
                0 => totals.skip_actions += 1,
                -1 => totals.invert_actions += 1,
                _ => bail!("policy produced invalid action {action}"),
            }
            let target_side = target_position_for_action(current_side, row.raw_direction, action);
            if target_side != current_side {
                if let Some(open) = position.take() {
                    totals.close(open, decision_price, &session_id, TickExitReason::Signal);
                }
                if target_side != 0 {
                    let slip = config.slippage_ticks_per_side * tick_size * row.contract_multiplier;
                    position = Some(TickReplayPosition {
                        side: target_side,
                        entry_market_price: decision_price,
                        atr_price: row.economic_context.atr_price,
                        favorable_price: decision_price,
                        contract_multiplier: row.contract_multiplier,
                        round_trip_cost: row.round_trip_cost,
                        slippage_per_side_usd: slip,
                    });
                }
            }
            totals.mark(position.as_ref(), decision_price);
        }

        let mut next_tick = cursor.unwrap_or(terminal_tick_end);
        while next_tick < terminal_tick_end {
            let price = trades.price[next_tick];
            last_price = Some(price);
            totals.ticks_processed += 1;
            if let Some(mut open) = position.take() {
                if let Some((reason, fill_price)) = tick_bracket_exit(&mut open, price, config) {
                    totals.close(open, fill_price, &session_id, reason);
                } else {
                    position = Some(open);
                }
            }
            totals.mark(position.as_ref(), price);
            next_tick += 1;
        }
        if let Some(close_price) = last_price {
            max_session_close_price_difference =
                max_session_close_price_difference.max((close_price - terminal_end_price).abs());
        }
        if let Some(open) = position.take() {
            let close_price = last_price.ok_or_else(|| {
                anyhow::anyhow!("session {session_id} has no raw trade to close its position")
            })?;
            totals.close(open, close_price, &session_id, TickExitReason::SessionClose);
            totals.mark(None, close_price);
        }
    }

    let winning_trades = totals.trades.iter().filter(|pnl| **pnl > 0.0).count();
    let losing_trades = totals.trades.iter().filter(|pnl| **pnl < 0.0).count();
    let positive_sum = totals.trades.iter().filter(|pnl| **pnl > 0.0).sum::<f64>();
    let negative_sum = totals.trades.iter().filter(|pnl| **pnl < 0.0).sum::<f64>();
    let session_metrics = totals
        .session_pnl
        .into_iter()
        .map(|(session_id, pnl)| TickSessionPnl {
            session_id,
            gross_pnl: pnl.gross,
            commission_cost: pnl.commission,
            slippage_cost: pnl.slippage,
            net_pnl: pnl.net,
            closed_trades: pnl.trades,
        })
        .collect::<Vec<_>>();
    let session_values = session_metrics
        .iter()
        .map(|session| session.net_pnl)
        .collect::<Vec<_>>();
    let directional_metrics = totals
        .directional_pnl
        .into_iter()
        .map(|(side, pnl)| {
            let closed = pnl.trades.len();
            TickDirectionalSummary {
                direction: if side > 0 { "long" } else { "short" },
                closed_trades: closed,
                gross_pnl: pnl.gross,
                commission_cost: pnl.commission,
                slippage_cost: pnl.slippage,
                net_pnl: pnl.net,
                winning_trades: pnl.trades.iter().filter(|value| **value > 0.0).count(),
                losing_trades: pnl.trades.iter().filter(|value| **value < 0.0).count(),
                expectancy_per_trade: if closed == 0 {
                    0.0
                } else {
                    pnl.net / closed as f64
                },
            }
        })
        .collect::<Vec<_>>();
    let closed_trades = totals.trades.len();
    Ok(TickProtectionMetrics {
        execution_data: "chronologically ordered raw trade prints",
        fill_assumptions: "market entries and stop, signal, or session-close exits use the observed print plus adverse configured slippage; a take-profit fills at its limit with no exit slippage after a trade prints through it; per-contract round-trip costs are charged on each completed position; no bid/ask, queue, or partial-fill data is available",
        stop_loss_atr: config.stop_loss_atr,
        take_profit_atr: config.take_profit_atr,
        trailing_stop_atr: config.trailing_stop_atr,
        slippage_ticks_per_side: config.slippage_ticks_per_side,
        gross_pnl: totals.gross,
        event_boundary_gross_pnl: simulate_event_boundary_gross(
            &dataset.rows,
            indices,
            policy,
            confidence_threshold,
            confidence_fallback,
        ),
        max_entry_price_difference,
        max_session_close_price_difference,
        commission_cost: totals.commission,
        slippage_cost: totals.slippage,
        net_pnl: totals.net,
        closed_trades,
        winning_trades,
        losing_trades,
        win_rate: if closed_trades == 0 {
            0.0
        } else {
            winning_trades as f64 / closed_trades as f64
        },
        profit_factor: if negative_sum < 0.0 {
            Some(positive_sum / negative_sum.abs())
        } else {
            None
        },
        expectancy_per_trade: if closed_trades == 0 {
            0.0
        } else {
            totals.net / closed_trades as f64
        },
        average_winning_trade: if winning_trades == 0 {
            None
        } else {
            Some(positive_sum / winning_trades as f64)
        },
        average_losing_trade: if losing_trades == 0 {
            None
        } else {
            Some(negative_sum / losing_trades as f64)
        },
        pnl_to_drawdown_ratio: (totals.mark_to_market_max_drawdown > 0.0)
            .then_some(totals.net / totals.mark_to_market_max_drawdown),
        closed_trade_max_drawdown: totals.closed_trade_max_drawdown,
        mark_to_market_max_drawdown: totals.mark_to_market_max_drawdown,
        stop_exits: totals.stop_exits,
        take_profit_exits: totals.take_profit_exits,
        trailing_stop_exits: totals.trailing_stop_exits,
        signal_exits: totals.signal_exits,
        session_close_exits: totals.session_close_exits,
        normal_actions: totals.normal_actions,
        skip_actions: totals.skip_actions,
        invert_actions: totals.invert_actions,
        ticks_processed: totals.ticks_processed,
        sessions: session_metrics,
        directional_performance: directional_metrics,
        session_block_bootstrap_95_ci: session_block_bootstrap_95_ci(&session_values),
    })
}

fn simulate_event_boundary_gross(
    rows: &[TrainingRow],
    indices: &[usize],
    policy: &PolicyArtifact,
    confidence_threshold: f64,
    confidence_fallback: Option<i8>,
) -> f64 {
    let mut positions = BTreeMap::<(String, String), i8>::new();
    let mut gross = 0.0;
    for index in indices {
        let row = &rows[*index];
        let key = (row.market_id.clone(), row.session_id.clone());
        let current = positions.get(&key).copied().unwrap_or(0);
        let predicted = prediction(policy, row, current);
        let action = if policy.economic_head.is_none()
            && confidence_threshold > 0.0
            && predicted.confidence < confidence_threshold
        {
            confidence_fallback.unwrap_or(0)
        } else {
            predicted.action
        };
        let next = target_position_for_action(current, row.raw_direction, action);
        gross +=
            next as f64 * (row.interval_end_price - row.decision_price) * row.contract_multiplier;
        positions.insert(key, if row.terminal_event { 0 } else { next });
    }
    gross
}

fn simulate_labels(
    rows: &[TrainingRow],
    indices: &[usize],
    config: &SupervisedConfig,
) -> SimulationResult {
    let mut pnl = 0.0;
    let mut positions = BTreeMap::<(String, String), i8>::new();
    for index in indices {
        let row = &rows[*index];
        let key = (row.market_id.clone(), row.session_id.clone());
        let position = positions.get(&key).copied().unwrap_or(0);
        let next = config
            .label_mode
            .action_for_class(
                class_index(row.label_action, config.label_mode),
                row.raw_direction,
                position,
            )
            .unwrap_or(position);
        pnl +=
            next as f64 * (row.interval_end_price - row.decision_price) * row.contract_multiplier;
        pnl += transition_cost_for(position, next, row.round_trip_cost);
        let mut next_position = next;
        if row.terminal_event {
            pnl += transition_cost_for(next_position, 0, row.round_trip_cost);
            next_position = 0;
        }
        positions.insert(key, next_position);
    }
    SimulationResult {
        pnl,
        accepted_events: indices.len(),
        abstained_events: 0,
        fallback_events: 0,
        normal_actions: 0,
        skip_actions: 0,
        invert_actions: 0,
        confidence_sum: 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resume_fixture(backend: &str) -> PolicyArtifact {
        let optimizer_state = if backend == "cpu-linear" {
            None
        } else {
            let mut state = OptimizerStateArtifact::empty(1, 3, 0.001, 0.0001);
            state.step = 3;
            Some(state)
        };
        PolicyArtifact {
            schema_version: POLICY_SCHEMA.to_string(),
            dataset_schema: SUPERVISED_DATASET_SCHEMA.to_string(),
            label_schema: SUPERVISED_LABEL_SCHEMA.to_string(),
            trainer: "multiclass-logistic-regression".to_string(),
            backend: backend.to_string(),
            device: "cpu".to_string(),
            feature_names: vec!["feature".to_string()],
            means: vec![0.0],
            scales: vec![1.0],
            weights: vec![0.0; 6],
            class_names: vec![
                "normal".to_string(),
                "skip".to_string(),
                "invert".to_string(),
            ],
            classes: 3,
            feature_count: 1,
            source_hash_sha256: String::new(),
            dataset_fingerprint_sha256: String::new(),
            config_json: String::new(),
            seed: 42,
            training_epochs: if backend == "cpu-linear" { 3 } else { 3 },
            augmentation: None,
            transfer_initialization: None,
            optimizer_state,
            split_provenance: Some(fixture_split()),
            training_objective: default_training_objective(),
            economic_head: None,
            expected_profit_threshold_atr: 0.0,
            huber_delta_atr: 1.0,
            target_clip_atr: 5.0,
        }
    }

    fn row(session_id: &str) -> TrainingRow {
        TrainingRow {
            market_id: "TEST:TEST".to_string(),
            session_id: session_id.to_string(),
            timestamp_ns: match session_id {
                "one" => 1,
                "two" => 2,
                "three" => 3,
                _ => 1,
            },
            row_idx: 0,
            entry_row_idx: 1,
            raw_direction: 1,
            label_action: 1,
            oracle_position_before: 0,
            oracle_action_values: [1.0, 0.0, -1.0],
            decision_price: 1.0,
            interval_end_price: 1.0,
            interval_end_row_idx: 0,
            terminal_event: true,
            contract_multiplier: 1.0,
            round_trip_cost: 0.0,
            economic_context: EconomicBarContext {
                atr_price: 1.0,
                ..EconomicBarContext::default()
            },
            features: vec![0.0],
        }
    }

    fn raw_tick_fixture_dataset() -> (TrainingDataset, PolicyArtifact) {
        let mut event = row("one");
        event.row_idx = 0;
        event.entry_row_idx = 1;
        event.interval_end_row_idx = 2;
        event.terminal_event = true;
        event.decision_price = 100.0;
        event.contract_multiplier = 50.0;
        event.round_trip_cost = 4.0;
        event.economic_context.atr_price = 1.0;
        let dataset = TrainingDataset {
            feature_names: vec!["feature".to_string()],
            config: SupervisedConfig::default(),
            rows: vec![event],
            source_bars: SupervisedBars {
                open: vec![100.0, 100.0, 101.0],
                high: vec![100.0, 102.0, 101.0],
                low: vec![100.0, 100.0, 99.0],
                close: vec![100.0, 101.0, 99.0],
                volume: vec![1.0; 3],
                timestamp_ns: vec![1, 2, 3],
            },
            raw_trades: Some(super::super::RawTradeData {
                timestamp_ns: (1..=6).collect(),
                price: vec![100.0, 100.0, 100.0, 102.0, 101.0, 99.0],
                size: vec![1.0; 6],
            }),
            raw_trade_bar_end_indices: Some(vec![2, 4, 6]),
            tick_size: Some(0.25),
            source_count: 1,
            source_hash: "source".to_string(),
            dataset_fingerprint: "fingerprint".to_string(),
        };
        let mut policy = resume_fixture("cpu-linear");
        policy.weights = vec![0.0, 10.0, 0.0, 0.0, 0.0, 0.0];
        (dataset, policy)
    }

    #[test]
    fn tick_protected_replay_applies_stop_costs_and_raw_trade_order() {
        let (dataset, policy) = raw_tick_fixture_dataset();
        let metrics = simulate_tick_protected(
            &dataset,
            &[0],
            &policy,
            TickProtectionConfig {
                stop_loss_atr: Some(1.0),
                take_profit_atr: None,
                trailing_stop_atr: None,
                slippage_ticks_per_side: 1.0,
            },
            0.0,
            None,
        )
        .unwrap();
        assert_eq!(metrics.closed_trades, 1);
        assert_eq!(metrics.stop_exits, 1);
        assert_eq!(metrics.session_close_exits, 0);
        assert_eq!(metrics.ticks_processed, 4);
        assert_eq!(metrics.gross_pnl, -50.0);
        assert_eq!(metrics.commission_cost, 4.0);
        assert_eq!(metrics.slippage_cost, 25.0);
        assert_eq!(metrics.net_pnl, -79.0);
    }

    #[test]
    fn unprotected_tick_replay_matches_event_boundaries_across_multiple_signals() {
        let mut first = row("one");
        first.row_idx = 0;
        first.entry_row_idx = 1;
        first.timestamp_ns = 1;
        first.raw_direction = 1;
        first.decision_price = 100.0;
        first.interval_end_price = 104.0;
        first.interval_end_row_idx = 3;
        first.terminal_event = false;
        first.contract_multiplier = 50.0;
        first.round_trip_cost = 4.0;
        first.economic_context.atr_price = 1.0;
        let mut second = row("one");
        second.row_idx = 2;
        second.entry_row_idx = 3;
        second.timestamp_ns = 2;
        second.raw_direction = -1;
        second.decision_price = 104.0;
        second.interval_end_price = 100.0;
        second.interval_end_row_idx = 4;
        second.terminal_event = true;
        second.contract_multiplier = 50.0;
        second.round_trip_cost = 4.0;
        second.economic_context.atr_price = 1.0;
        let dataset = TrainingDataset {
            feature_names: vec!["feature".to_string()],
            config: SupervisedConfig::default(),
            rows: vec![first, second],
            source_bars: SupervisedBars {
                open: vec![100.0, 100.0, 102.0, 104.0, 101.0],
                high: vec![100.0, 101.0, 103.0, 105.0, 101.0],
                low: vec![100.0, 100.0, 102.0, 104.0, 100.0],
                close: vec![100.0, 101.0, 103.0, 105.0, 100.0],
                volume: vec![1.0; 5],
                timestamp_ns: vec![1, 2, 3, 4, 5],
            },
            raw_trades: Some(super::super::RawTradeData {
                timestamp_ns: (1..=10).collect(),
                price: vec![
                    100.0, 100.0, 100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 101.0, 100.0,
                ],
                size: vec![1.0; 10],
            }),
            raw_trade_bar_end_indices: Some(vec![2, 4, 6, 8, 10]),
            tick_size: Some(0.25),
            source_count: 1,
            source_hash: "source".to_string(),
            dataset_fingerprint: "fingerprint".to_string(),
        };
        let mut policy = resume_fixture("cpu-linear");
        policy.weights = vec![0.0, 10.0, 0.0, 0.0, 0.0, 0.0];
        let metrics = simulate_tick_protected(
            &dataset,
            &[0, 1],
            &policy,
            TickProtectionConfig {
                stop_loss_atr: None,
                take_profit_atr: None,
                trailing_stop_atr: None,
                slippage_ticks_per_side: 1.0,
            },
            0.0,
            None,
        )
        .unwrap();
        assert_eq!(metrics.event_boundary_gross_pnl, 400.0);
        assert_eq!(metrics.gross_pnl, 400.0);
        assert_eq!(metrics.net_pnl, 342.0);
        assert_eq!(metrics.max_entry_price_difference, 0.0);
        assert_eq!(metrics.max_session_close_price_difference, 0.0);
        assert_eq!(metrics.directional_performance.len(), 2);
        assert_eq!(
            metrics
                .directional_performance
                .iter()
                .find(|item| item.direction == "long")
                .unwrap()
                .net_pnl,
            171.0
        );
        assert_eq!(
            metrics
                .directional_performance
                .iter()
                .find(|item| item.direction == "short")
                .unwrap()
                .net_pnl,
            171.0
        );
    }

    #[test]
    fn tick_brackets_resolve_targets_and_trailing_stops_on_observed_prints() {
        let mut long = TickReplayPosition {
            side: 1,
            entry_market_price: 100.0,
            atr_price: 1.0,
            favorable_price: 100.0,
            contract_multiplier: 50.0,
            round_trip_cost: 4.0,
            slippage_per_side_usd: 12.5,
        };
        let target = tick_bracket_exit(
            &mut long,
            102.25,
            TickProtectionConfig {
                stop_loss_atr: None,
                take_profit_atr: Some(2.0),
                trailing_stop_atr: None,
                slippage_ticks_per_side: 1.0,
            },
        )
        .unwrap();
        assert!(matches!(target.0, TickExitReason::TakeProfit));
        assert_eq!(target.1, 102.0);

        let mut trail_position = TickReplayPosition {
            side: 1,
            entry_market_price: 100.0,
            atr_price: 1.0,
            favorable_price: 100.0,
            contract_multiplier: 50.0,
            round_trip_cost: 4.0,
            slippage_per_side_usd: 12.5,
        };
        let trailing = TickProtectionConfig {
            stop_loss_atr: None,
            take_profit_atr: None,
            trailing_stop_atr: Some(1.0),
            slippage_ticks_per_side: 1.0,
        };
        assert!(tick_bracket_exit(&mut trail_position, 101.0, trailing).is_none());
        let exit = tick_bracket_exit(&mut trail_position, 100.0, trailing).unwrap();
        assert!(matches!(exit.0, TickExitReason::TrailingStop));
        assert_eq!(exit.1, 100.0);
    }

    #[test]
    fn take_profit_limit_fill_does_not_add_market_exit_slippage() {
        let mut totals = TickReplayAccumulator::default();
        totals.close(
            TickReplayPosition {
                side: 1,
                entry_market_price: 100.0,
                atr_price: 1.0,
                favorable_price: 100.0,
                contract_multiplier: 50.0,
                round_trip_cost: 4.0,
                slippage_per_side_usd: 12.5,
            },
            102.0,
            "session",
            TickExitReason::TakeProfit,
        );
        assert_eq!(totals.gross, 100.0);
        assert_eq!(totals.commission, 4.0);
        assert_eq!(totals.slippage, 12.5);
        assert_eq!(totals.net, 83.5);
    }

    #[test]
    fn tick_replay_can_be_enabled_without_brackets_and_invalid_brackets_are_rejected() {
        let args = EvaluateArgs {
            input: PathBuf::from("input.parquet"),
            policy: PathBuf::from("policy.json"),
            out: None,
            metrics: None,
            confidence_threshold: 0.0,
            confidence_fallback: "hold".to_string(),
            split: "all".to_string(),
            tick_replay: true,
            stop_loss_atr: None,
            take_profit_atr: None,
            trailing_stop_atr: None,
            protective_slippage_ticks_per_side: 1.0,
            source_root: None,
            allow_external_source: false,
        };
        assert!(tick_protection_config(&args).unwrap().is_some());
        let mut disabled = args.clone();
        disabled.tick_replay = false;
        assert!(tick_protection_config(&disabled).unwrap().is_none());
        let mut invalid = args;
        invalid.stop_loss_atr = Some(0.0);
        assert!(tick_protection_config(&invalid).is_err());
    }

    #[test]
    fn counterfactual_actions_include_costs_position_and_atr_clipping() {
        let mut sample = row("one");
        sample.interval_end_price = 1.5;
        sample.round_trip_cost = 2.0;
        assert_eq!(counterfactual_action_pnls(&sample, 0), [-1.5, 0.0, -2.5]);
        assert_eq!(counterfactual_action_pnls(&sample, 1)[1], -0.5);

        sample.interval_end_price = 20.0;
        sample.round_trip_cost = 0.0;
        assert_eq!(atr_normalized_action_values(&sample, 3.0), [3.0, 0.0, -3.0]);
    }

    #[test]
    fn rule_gates_share_the_portfolio_simulator_and_slippage_uses_tick_value() {
        let mut sample = row("one");
        sample.interval_end_price = 1.5;
        sample.round_trip_cost = 2.0;
        let rows = vec![sample];
        let indices = vec![0];
        let rule_pnl = simulate_rule_gate(&rows, &indices, |_| 1);
        let fixed_pnl = simulate(&rows, &indices, &SupervisedConfig::default(), None, Some(1)).pnl;
        assert_eq!(rule_pnl, fixed_pnl);
        assert_eq!(round_trip_slippage_cost_usd(1.0, 0.25, 50.0), 25.0);
        assert_eq!(round_trip_slippage_cost_usd(0.5, 0.1, 100.0), 10.0);
    }

    #[test]
    fn huber_value_head_selects_actions_and_applies_profit_threshold() {
        let mut sample = row("one");
        sample.interval_end_price = 1.5;
        sample.terminal_event = false;
        let dataset = TrainingDataset {
            feature_names: vec!["feature".to_string()],
            config: SupervisedConfig::default(),
            rows: vec![sample.clone()],
            source_bars: SupervisedBars {
                open: Vec::new(),
                high: Vec::new(),
                low: Vec::new(),
                close: Vec::new(),
                volume: Vec::new(),
                timestamp_ns: Vec::new(),
            },
            raw_trades: None,
            raw_trade_bar_end_indices: None,
            tick_size: None,
            source_count: 0,
            source_hash: String::new(),
            dataset_fingerprint: String::new(),
        };
        let head = train_economic_head(
            &dataset,
            &EpochSampling::Fixed(vec![0]),
            &[0.0],
            &[1.0],
            10,
            0.1,
            0.0,
            1.0,
            TrainingObjective::HuberRegression,
            1.0,
            5.0,
            7,
        )
        .unwrap();
        assert_eq!(head.outputs, 9);
        let mut policy = resume_fixture("cpu-linear");
        policy.economic_head = Some(head);
        policy.training_objective = "huber-regression".to_string();
        policy.expected_profit_threshold_atr = 0.1;
        assert_eq!(prediction(&policy, &sample, 0).action, 1);
        policy.expected_profit_threshold_atr = 0.6;
        assert_eq!(prediction(&policy, &sample, 0).action, 0);
    }

    #[test]
    fn session_block_bootstrap_is_deterministic_and_requires_multiple_sessions() {
        assert!(session_block_bootstrap_95_ci(&[10.0]).is_none());
        let first = session_block_bootstrap_95_ci(&[1.0, -2.0, 4.0, 3.0]).unwrap();
        let second = session_block_bootstrap_95_ci(&[1.0, -2.0, 4.0, 3.0]).unwrap();
        assert_eq!(first.lower_95_percent, second.lower_95_percent);
        assert_eq!(first.upper_95_percent, second.upper_95_percent);
        assert_eq!(first.block_size_sessions, 2);
    }

    fn consistency_loss_from_logits(left: &[f64], right: &[f64], kind: SymmetryLossKind) -> f64 {
        probability_consistency_loss(&softmax(left), &softmax(right), kind)
    }

    #[test]
    fn consistency_loss_gradients_match_finite_differences() {
        let original_logits = [1.2, -0.4, 0.1];
        let mirrored_logits = [-0.2, 0.8, 0.15];
        let p = softmax(&original_logits);
        let q = softmax(&mirrored_logits);
        let epsilon = 1e-6;
        for kind in [
            SymmetryLossKind::Mse,
            SymmetryLossKind::JensenShannon,
            SymmetryLossKind::SymmetricKl,
        ] {
            let (loss, grad_p, grad_q) = probability_consistency_gradients(&p, &q, kind);
            assert!(loss.is_finite() && loss >= 0.0);
            if kind == SymmetryLossKind::JensenShannon {
                assert!(loss <= std::f64::consts::LN_2 + 1e-12);
                assert!((loss - probability_consistency_loss(&q, &p, kind)).abs() < 1e-12);
            }
            for index in 0..original_logits.len() {
                let mut left_plus = original_logits;
                let mut left_minus = original_logits;
                left_plus[index] += epsilon;
                left_minus[index] -= epsilon;
                let numeric_left =
                    (consistency_loss_from_logits(&left_plus, &mirrored_logits, kind)
                        - consistency_loss_from_logits(&left_minus, &mirrored_logits, kind))
                        / (2.0 * epsilon);
                assert!(
                    (numeric_left - grad_p[index]).abs() < 2e-6,
                    "{kind:?} left grad {index}: numeric {numeric_left}, analytic {}",
                    grad_p[index]
                );

                let mut right_plus = mirrored_logits;
                let mut right_minus = mirrored_logits;
                right_plus[index] += epsilon;
                right_minus[index] -= epsilon;
                let numeric_right =
                    (consistency_loss_from_logits(&original_logits, &right_plus, kind)
                        - consistency_loss_from_logits(&original_logits, &right_minus, kind))
                        / (2.0 * epsilon);
                assert!(
                    (numeric_right - grad_q[index]).abs() < 2e-6,
                    "{kind:?} right grad {index}: numeric {numeric_right}, analytic {}",
                    grad_q[index]
                );
            }
        }
    }

    #[test]
    fn zero_symmetry_weight_contributes_no_objective_or_gradient() {
        let pairs = vec![(vec![0.2, -0.1], vec![-0.3, 0.4])];
        let (gradient, loss) = paired_symmetry_gradients(
            &[0.3, -0.2, 0.1, -0.4, 0.5, 0.2, 0.1, 0.7, -0.3],
            &pairs,
            &[0.0, 0.0],
            &[1.0, 1.0],
            3,
            SymmetryLossKind::JensenShannon,
            0.0,
        );
        assert_eq!(loss, 0.0);
        assert!(gradient.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn symmetry_diagnostics_report_label_and_market_regime_consistency() {
        let pairs = vec![
            MirrorDiagnosticPair {
                original_features: vec![2.0, 1.2, 30.0],
                mirrored_features: vec![-2.0, 1.2, 30.0],
                original_label_action: 1,
                mirrored_label_action: 1,
            },
            MirrorDiagnosticPair {
                original_features: vec![-2.0, 0.8, 10.0],
                mirrored_features: vec![2.0, 0.8, 10.0],
                original_label_action: -1,
                mirrored_label_action: -1,
            },
            MirrorDiagnosticPair {
                original_features: vec![0.0, 1.1, 20.0],
                mirrored_features: vec![0.0, 1.1, 20.0],
                original_label_action: 0,
                mirrored_label_action: -1,
            },
        ];
        let weights = vec![1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let diagnostics = symmetry_diagnostics(
            &pairs,
            &[
                "directional_slope".to_string(),
                "atr_ratio_10_30".to_string(),
                "adx_14".to_string(),
            ],
            &[0.0; 3],
            &[1.0; 3],
            &weights,
            3,
        )
        .unwrap();
        assert_eq!(diagnostics.pairs, 3);
        assert!((diagnostics.label_agreement_rate - 2.0 / 3.0).abs() < 1e-12);
        assert!(diagnostics.classification_disagreement_rate > 0.0);
        assert!(diagnostics.mean_js_divergence > 0.0);
        assert_eq!(diagnostics.normal_label.pairs, 1);
        assert_eq!(diagnostics.inverted_label.pairs, 1);
        assert_eq!(diagnostics.skip_label.pairs, 0);
        assert_eq!(diagnostics.atr_expansion.pairs, 2);
        assert_eq!(diagnostics.atr_compression.pairs, 1);
        assert_eq!(diagnostics.trending_adx_25.pairs, 1);
        assert_eq!(diagnostics.ranging_adx_below_25.pairs, 2);
    }

    #[test]
    fn softmax_and_js_divergence_remain_finite_for_extreme_logits() {
        let left = softmax(&[10_000.0, -10_000.0, 0.0]);
        let right = softmax(&[-10_000.0, 10_000.0, 0.0]);
        let js = js_divergence(&left, &right);
        assert!(left.iter().chain(&right).all(|value| value.is_finite()));
        assert!(js.is_finite());
        assert!((0.0..=std::f64::consts::LN_2 + 1e-9).contains(&js));
    }

    #[test]
    fn online_sampling_is_seeded_and_selects_one_member_of_each_pair() {
        let sampler = EpochSampling::OnlineMirror {
            original_count: 128,
            seed: 99,
        };
        let first = sampler.indices_for_epoch(0);
        let same = sampler.indices_for_epoch(0);
        let next = sampler.indices_for_epoch(1);
        assert_eq!(first.as_ref(), same.as_ref());
        assert_eq!(first.len(), 128);
        assert_ne!(first.as_ref(), next.as_ref());
        for (pair, index) in first.iter().enumerate() {
            assert!(*index == pair || *index == pair + 128);
        }
    }

    #[test]
    fn sample_fraction_keeps_the_earliest_complete_training_sessions() {
        let mut rows = ["one", "two", "three", "four", "five"]
            .into_iter()
            .map(row)
            .collect::<Vec<_>>();
        for (index, item) in rows.iter_mut().enumerate() {
            item.timestamp_ns = index as i64;
        }
        let selected = sample_training_sessions(&rows, &[0, 1, 2, 3, 4], 0.4).unwrap();
        assert_eq!(selected, vec![0, 1]);
        assert!(sample_training_sessions(&rows, &[0], 0.0).is_err());
    }

    #[test]
    fn scaler_transfer_preserves_pretrained_logits_for_raw_features() {
        let mut source = resume_fixture("cpu-linear");
        source.classes = 2;
        source.feature_count = 2;
        source.feature_names = vec!["a".into(), "b".into()];
        source.means = vec![1.0, -2.0];
        source.scales = vec![2.0, 0.5];
        source.weights = vec![0.4, -0.2, 0.1, -0.7, 0.3, -0.5];
        let target_means = [-3.0, 4.0];
        let target_scales = [5.0, 2.0];
        let transferred =
            transfer_weights_to_scaler(&source, &target_means, &target_scales).unwrap();
        let raw = [7.0, -1.5];
        let source_scaled = raw
            .iter()
            .enumerate()
            .map(|(index, value)| (value - source.means[index]) / source.scales[index])
            .collect::<Vec<_>>();
        let target_scaled = raw
            .iter()
            .enumerate()
            .map(|(index, value)| (value - target_means[index]) / target_scales[index])
            .collect::<Vec<_>>();
        let source_logits = logits(&source.weights, &source_scaled, source.classes);
        let target_logits = logits(&transferred, &target_scaled, source.classes);
        for (expected, actual) in source_logits.iter().zip(target_logits) {
            assert!((expected - actual).abs() < 1e-12);
        }
    }

    #[test]
    fn cross_market_evaluation_allows_only_execution_unit_changes() {
        let mut source = SupervisedConfig::default();
        source.contract_multiplier = 50.0;
        source.round_trip_cost = 2.50;
        let mut target = source.clone();
        target.contract_multiplier = 100.0;
        target.round_trip_cost = 4.00;
        assert!(policy_configs_compatible_for_evaluation(&source, &target));

        target.trigger_fast += 1;
        assert!(!policy_configs_compatible_for_evaluation(&source, &target));
    }

    fn fixture_split() -> SplitProvenance {
        session_splits(&[row("one"), row("two"), row("three")], 0.6, 0.2)
            .unwrap()
            .4
    }

    #[test]
    fn split_rejects_tiny_or_overlapping_fixtures() {
        assert!(session_splits(&[], 0.6, 0.2).is_err());
        assert!(session_splits(&[row("one")], 0.6, 0.2).is_err());
        assert!(session_splits(&[row("one"), row("one")], 0.6, 0.2).is_err());
        assert!(session_splits(&[row("one"), row("two"), row("three")], 0.6, 0.2).is_ok());
    }

    #[test]
    fn combined_markets_share_the_same_chronological_session_partition() {
        let mut rows = Vec::new();
        for (session, timestamp) in [("day-1", 1), ("day-2", 2), ("day-3", 3)] {
            for market in ["ES:ESU6", "GC:GCZ6"] {
                let mut sample = row(session);
                sample.market_id = market.to_string();
                sample.timestamp_ns = timestamp;
                rows.push(sample);
            }
        }
        let (train, validation, holdout, _, split) = session_splits(&rows, 0.6, 0.2).unwrap();
        assert_eq!(train, vec![0, 1]);
        assert_eq!(validation, vec![2, 3]);
        assert_eq!(holdout, vec![4, 5]);
        assert_eq!(split.train_session_ids, vec!["day-1"]);
        assert_eq!(split.validation_session_ids, vec!["day-2"]);
        assert_eq!(split.holdout_session_ids, vec!["day-3"]);
    }

    #[test]
    fn resume_rejects_every_backend_change_before_training() {
        for (source, requested) in [
            ("cpu-linear", "burn"),
            ("cpu-linear", "candle"),
            ("burn", "candle"),
            ("candle", "burn"),
        ] {
            let error =
                validate_resume_compatibility(&resume_fixture(source), requested, &fixture_split())
                    .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("does not match requested backend")
            );
        }
    }

    #[test]
    fn same_backend_resume_requires_adamw_epoch_provenance() {
        let mut policy = resume_fixture("burn");
        assert!(validate_resume_compatibility(&policy, "burn", &fixture_split()).is_ok());

        policy.optimizer_state = None;
        let error = validate_resume_compatibility(&policy, "burn", &fixture_split()).unwrap_err();
        assert!(error.to_string().contains("missing AdamW optimizer state"));

        let mut policy = resume_fixture("candle");
        policy.training_epochs = 4;
        let error = validate_resume_compatibility(&policy, "candle", &fixture_split()).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("does not match AdamW optimizer step")
        );
    }

    #[test]
    fn resume_rejects_missing_or_changed_split_provenance() {
        let expected = fixture_split();
        let mut policy = resume_fixture("cpu-linear");
        policy.split_provenance = None;
        let error = validate_resume_compatibility(&policy, "cpu-linear", &expected).unwrap_err();
        assert!(error.to_string().contains("no split provenance"));

        let mut changed_fraction = expected.clone();
        changed_fraction.train_fraction = 0.5;
        let error = validate_resume_compatibility(
            &resume_fixture("cpu-linear"),
            "cpu-linear",
            &changed_fraction,
        )
        .unwrap_err();
        assert!(error.to_string().contains("split provenance"));

        let mut changed_boundary = expected.clone();
        changed_boundary.holdout_session_ids = vec!["different".to_string()];
        let error = validate_resume_compatibility(
            &resume_fixture("cpu-linear"),
            "cpu-linear",
            &changed_boundary,
        )
        .unwrap_err();
        assert!(error.to_string().contains("split provenance"));
    }

    #[test]
    fn legacy_policy_schema_is_evaluation_only() {
        let mut policy = resume_fixture("cpu-linear");
        policy.schema_version = LEGACY_POLICY_SCHEMA.to_string();
        let error =
            validate_resume_compatibility(&policy, "cpu-linear", &fixture_split()).unwrap_err();
        assert!(error.to_string().contains("evaluation-only"));
    }

    #[test]
    fn legacy_policy_json_still_deserializes_without_split_provenance() {
        let mut value = serde_json::to_value(resume_fixture("cpu-linear")).unwrap();
        value.as_object_mut().unwrap().remove("split_provenance");
        let decoded: PolicyArtifact = serde_json::from_value(value).unwrap();
        assert!(decoded.split_provenance.is_none());
    }

    #[test]
    fn event_timestamps_must_be_integer_and_strictly_chronological() {
        let unsorted = DataFrame::new(vec![
            Series::new("timestamp_ns".into(), &[2_i64, 1_i64]).into(),
        ])
        .unwrap();
        let timestamps = timestamp_ns_column(&unsorted, "timestamp_ns").unwrap();
        let error = validate_event_timestamps(&timestamps).unwrap_err();
        assert!(error.to_string().contains("strictly increasing"));

        let floating = DataFrame::new(vec![
            Series::new("timestamp_ns".into(), &[1.0_f64, 2.0_f64]).into(),
        ])
        .unwrap();
        let error = timestamp_ns_column(&floating, "timestamp_ns").unwrap_err();
        assert!(error.to_string().contains("integer parquet type"));
    }

    #[test]
    fn provenance_requires_the_first_party_schema_and_consistent_metadata() {
        let config = SupervisedConfig::default();
        let provenance = EventDatasetProvenance {
            source_path: None,
            timestamp_source: "timestamp_ns".to_string(),
            timestamp_unit: "ns".to_string(),
            timestamp_timezone: config.session_timezone.clone(),
            index_timestamp_fallback: false,
            raw_price_scale: None,
            tick_size: None,
            bar_kind: config.bar_kind.clone(),
            bar_value: config.bar_value,
            source_row_count: 10,
            source_hash_sha256: "source".to_string(),
            dataset_fingerprint_sha256: "fingerprint".to_string(),
        };
        validate_event_dataset_provenance(
            &provenance,
            &config,
            "source",
            "fingerprint",
            "timestamp_ns",
            "ns",
            &config.session_timezone,
            false,
            1.0,
            &config.bar_kind,
            config.bar_value,
            10,
        )
        .unwrap();

        let mut changed = provenance.clone();
        changed.bar_kind = "range".to_string();
        let error = validate_event_dataset_provenance(
            &changed,
            &config,
            "source",
            "fingerprint",
            "timestamp_ns",
            "ns",
            &config.session_timezone,
            false,
            1.0,
            &config.bar_kind,
            config.bar_value,
            10,
        )
        .unwrap_err();
        assert!(error.to_string().contains("bar metadata"));

        let mut unknown = serde_json::to_value(provenance).unwrap();
        unknown
            .as_object_mut()
            .unwrap()
            .insert("untrusted_feature_value".to_string(), serde_json::json!(1));
        assert!(serde_json::from_value::<EventDatasetProvenance>(unknown).is_err());
    }

    fn integrity_fixture_payload() -> StoredEventPayload {
        let mut features = BTreeMap::new();
        features.insert("feature".to_string(), 1.25);
        let event = SupervisedEvent {
            event_id: 7,
            session_id: "session".to_string(),
            session_event_index: 2,
            row_idx: 3,
            timestamp_ns: 4,
            raw_direction: 1,
            decision_price: 101.0,
            interval_end_price: 102.0,
            interval_end_row_idx: 5,
            terminal_event: false,
            features,
            action_value_normal: 2.0,
            action_value_skip: 0.0,
            action_value_invert: -2.0,
            label_action: 1,
            label_name: "normal".to_string(),
            oracle_position_before: 0,
            oracle_position_after: 1,
            oracle_value: 2.0,
        };
        let source = LoadedSource {
            bars: SupervisedBars {
                open: vec![100.0, 100.0, 100.0, 101.0, 102.0, 103.0],
                high: vec![100.0, 100.0, 100.0, 101.5, 102.5, 103.5],
                low: vec![100.0, 100.0, 100.0, 100.5, 101.5, 102.5],
                close: vec![100.0, 100.0, 100.0, 101.0, 102.0, 103.0],
                volume: vec![1.0; 6],
                timestamp_ns: vec![1, 2, 3, 4, 5, 6],
            },
            raw_trades: None,
            raw_trade_bar_end_indices: None,
            timestamp_source: "timestamp_ns".to_string(),
            timestamp_unit: "ns".to_string(),
            timestamp_timezone: "UTC".to_string(),
            index_timestamp_fallback: false,
            raw_price_scale: None,
            tick_size: None,
            volume_present: true,
            source_row_count: 6,
        };
        generated_event_payloads(&[event], &source)
            .unwrap()
            .pop()
            .unwrap()
    }

    #[test]
    fn event_integrity_rejects_tampered_feature_payload() {
        let expected = integrity_fixture_payload();
        let mut tampered = expected.clone();
        tampered.event.features.insert("feature".to_string(), 999.0);

        let error = compare_event_payloads(&[tampered], &[expected]).unwrap_err();
        assert!(error.to_string().contains("event payload mismatch"));
        assert!(error.to_string().contains("feature"));
    }

    #[test]
    fn source_integrity_rejects_modified_original_source() {
        let directory = std::env::temp_dir().join(format!(
            "midas-supervised-source-integrity-{}-{}",
            std::process::id(),
            ARTIFACT_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let source = directory.join("bars.csv");
        std::fs::write(&source, b"timestamp,open,high,low,close\n1,1,1,1,1\n").unwrap();
        let expected = super::sha256_file(&source).unwrap();
        std::fs::write(&source, b"timestamp,open,high,low,close\n1,2,2,2,2\n").unwrap();

        let error = verify_source_hash(&source, &expected).unwrap_err();
        assert!(error.to_string().contains("source hash mismatch"));
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn source_snapshot_survives_replacement_after_root_validation() {
        let directory = std::env::temp_dir().join(format!(
            "midas-supervised-source-snapshot-{}-{}",
            std::process::id(),
            ARTIFACT_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let source = directory.join("bars.csv");
        let original = b"timestamp,open,high,low,close\n1,1,1,1,1\n2,1.5,1.5,1.5,1.5\n";
        let replacement = b"timestamp,open,high,low,close\n1,999,999,999,999\n2,998,998,998,998\n";
        std::fs::write(&source, original).unwrap();

        let resolved = resolve_source_path(
            &directory.join("events.parquet"),
            "bars.csv",
            Some(&directory),
            true,
        )
        .unwrap();
        let source_hash = super::super::sha256_file(&source).unwrap();

        // Exercise the actual validation-to-open race boundary: a regular
        // replacement must fail closed because its inode differs from the
        // metadata captured by resolve_source_path.
        std::fs::remove_file(&source).unwrap();
        std::fs::write(&source, replacement).unwrap();
        let rejected_snapshot = PrivateResumeSnapshot::create(&std::env::temp_dir()).unwrap();
        let error = rejected_snapshot
            .snapshot_source(
                &resolved.path,
                &resolved.metadata,
                "supervised dataset source",
                &source_snapshot_slot(&resolved.path),
            )
            .unwrap_err();
        assert!(error.to_string().contains("replaced"));
        drop(rejected_snapshot);

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let replacement_target = directory.join("replacement.csv");
            std::fs::write(&replacement_target, replacement).unwrap();
            std::fs::remove_file(&source).unwrap();
            symlink(&replacement_target, &source).unwrap();
            let symlink_snapshot = PrivateResumeSnapshot::create(&std::env::temp_dir()).unwrap();
            let error = symlink_snapshot
                .snapshot_source(
                    &resolved.path,
                    &resolved.metadata,
                    "supervised dataset source",
                    &source_snapshot_slot(&resolved.path),
                )
                .unwrap_err();
            assert!(error.to_string().contains("symlink"));
            drop(symlink_snapshot);
            std::fs::remove_file(&source).unwrap();
            std::fs::remove_file(replacement_target).unwrap();
        }

        if std::fs::symlink_metadata(&source).is_ok() {
            std::fs::remove_file(&source).unwrap();
        }
        std::fs::write(&source, original).unwrap();
        let resolved = resolve_source_path(
            &directory.join("events.parquet"),
            "bars.csv",
            Some(&directory),
            true,
        )
        .unwrap();
        let snapshot = PrivateResumeSnapshot::create(&std::env::temp_dir()).unwrap();
        let snapshot_path = snapshot
            .snapshot_source(
                &resolved.path,
                &resolved.metadata,
                "supervised dataset source",
                &source_snapshot_slot(&resolved.path),
            )
            .unwrap();

        // A replacement after root/symlink validation must not change the
        // bytes later hashed or parsed by the integrity validator.
        std::fs::remove_file(&source).unwrap();
        std::fs::write(&source, replacement).unwrap();
        verify_source_hash(&snapshot_path, &source_hash).unwrap();
        let config = SupervisedConfig::default();
        let loaded = super::super::load_source(
            &snapshot_path,
            Some("s"),
            false,
            &config.session_timezone,
            &config.bar_kind,
            config.bar_value,
            None,
            None,
        )
        .unwrap();
        assert_eq!(loaded.bars.close, vec![1.0, 1.5]);

        drop(snapshot);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn source_resolution_is_root_contained_and_rejects_traversal() {
        let directory = std::env::temp_dir().join(format!(
            "midas-supervised-source-root-{}-{}",
            std::process::id(),
            ARTIFACT_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let trusted = directory.join("trusted");
        let external = directory.join("external");
        std::fs::create_dir_all(&trusted).unwrap();
        std::fs::create_dir_all(&external).unwrap();
        let source = trusted.join("bars.csv");
        let outside = external.join("outside.csv");
        std::fs::write(&source, b"timestamp,open,high,low,close\n1,1,1,1,1\n").unwrap();
        std::fs::write(&outside, b"timestamp,open,high,low,close\n1,2,2,2,2\n").unwrap();
        let dataset = trusted.join("events.parquet");

        assert_eq!(
            resolve_source_path(&dataset, "bars.csv", Some(&trusted), true)
                .unwrap()
                .path,
            std::fs::canonicalize(&source).unwrap()
        );
        let traversal =
            resolve_source_path(&dataset, "../external/outside.csv", Some(&trusted), true)
                .unwrap_err();
        assert!(traversal.to_string().contains("contains `..`"));

        let outside_without_opt_in = resolve_source_path(
            &dataset,
            &outside.display().to_string(),
            Some(&trusted),
            true,
        )
        .unwrap_err();
        assert!(
            outside_without_opt_in
                .to_string()
                .contains("outside trusted source root")
        );

        let external_without_opt_in = resolve_source_path(
            &external.join("outside.csv"),
            "outside.csv",
            Some(&external),
            false,
        )
        .unwrap_err();
        assert!(
            external_without_opt_in
                .to_string()
                .contains("--allow-external-source")
        );
        assert_eq!(
            resolve_source_path(
                &external.join("events.parquet"),
                "outside.csv",
                Some(&external),
                true,
            )
            .unwrap()
            .path,
            std::fs::canonicalize(&outside).unwrap()
        );

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn source_resolution_rejects_symlinked_sources() {
        use std::os::unix::fs::symlink;

        let directory = std::env::temp_dir().join(format!(
            "midas-supervised-source-symlink-{}-{}",
            std::process::id(),
            ARTIFACT_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let source = directory.join("bars.csv");
        let link = directory.join("bars-link.csv");
        std::fs::write(&source, b"timestamp,open,high,low,close\n1,1,1,1,1\n").unwrap();
        symlink(&source, &link).unwrap();

        let error = resolve_source_path(
            &directory.join("events.parquet"),
            "bars-link.csv",
            Some(&directory),
            true,
        )
        .unwrap_err();
        assert!(error.to_string().contains("symlink"));
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn resume_requires_a_complete_hash_matching_manifest() {
        let directory = std::env::temp_dir().join(format!(
            "midas-supervised-resume-manifest-{}-{}",
            std::process::id(),
            ARTIFACT_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let policy_path = directory.join("policy.json");
        let metrics_path = directory.join("metrics.json");
        let policy = serde_json::json!({
            "schema_version": POLICY_SCHEMA,
            "dataset_fingerprint_sha256": "dataset-hash"
        });
        let metrics = serde_json::json!({
            "policy_schema": POLICY_SCHEMA,
            "dataset_fingerprint_sha256": "dataset-hash"
        });
        std::fs::write(&policy_path, serde_json::to_vec(&policy).unwrap()).unwrap();
        std::fs::write(&metrics_path, serde_json::to_vec(&metrics).unwrap()).unwrap();
        let manifest = RunCompletionManifest {
            schema_version: RUN_COMPLETION_SCHEMA.to_string(),
            status: "complete".to_string(),
            policy_file: "policy.json".to_string(),
            metrics_file: "metrics.json".to_string(),
            policy_sha256: super::super::sha256_file(&policy_path).unwrap(),
            metrics_sha256: super::super::sha256_file(&metrics_path).unwrap(),
            dataset_fingerprint_sha256: "dataset-hash".to_string(),
            total_epochs: 10,
        };
        std::fs::write(
            directory.join(RUN_COMPLETION_FILE),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();

        assert!(validate_resume_completion_manifest(&policy_path).is_ok());
        std::fs::write(&metrics_path, b"tampered").unwrap();
        let error = validate_resume_completion_manifest(&policy_path).unwrap_err();
        assert!(error.to_string().contains("metrics hash"));
        std::fs::write(&metrics_path, serde_json::to_vec(&metrics).unwrap()).unwrap();
        std::fs::write(&policy_path, b"tampered").unwrap();
        let error = validate_resume_completion_manifest(&policy_path).unwrap_err();
        assert!(error.to_string().contains("policy hash"));
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn resume_snapshot_survives_replacement_after_validation() {
        let directory = std::env::temp_dir().join(format!(
            "midas-supervised-resume-snapshot-{}-{}",
            std::process::id(),
            ARTIFACT_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let policy_path = directory.join("policy.json");
        let metrics_path = directory.join("metrics.json");
        let policy = serde_json::json!({
            "schema_version": POLICY_SCHEMA,
            "dataset_fingerprint_sha256": "dataset-hash"
        });
        let metrics = serde_json::json!({
            "policy_schema": POLICY_SCHEMA,
            "dataset_fingerprint_sha256": "dataset-hash"
        });
        let policy_bytes = serde_json::to_vec(&policy).unwrap();
        let metrics_bytes = serde_json::to_vec(&metrics).unwrap();
        std::fs::write(&policy_path, &policy_bytes).unwrap();
        std::fs::write(&metrics_path, &metrics_bytes).unwrap();
        let manifest = RunCompletionManifest {
            schema_version: RUN_COMPLETION_SCHEMA.to_string(),
            status: "complete".to_string(),
            policy_file: "policy.json".to_string(),
            metrics_file: "metrics.json".to_string(),
            policy_sha256: sha256_bytes(&policy_bytes),
            metrics_sha256: sha256_bytes(&metrics_bytes),
            dataset_fingerprint_sha256: "dataset-hash".to_string(),
            total_epochs: 10,
        };
        std::fs::write(
            directory.join(RUN_COMPLETION_FILE),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();

        let snapshot = validate_resume_completion_manifest(&policy_path).unwrap();

        // Replacing the caller paths after validation must not change what
        // run_train will deserialize from the returned snapshot.
        std::fs::remove_file(&policy_path).unwrap();
        std::fs::write(&policy_path, b"replacement").unwrap();
        std::fs::remove_file(&metrics_path).unwrap();
        std::fs::write(&metrics_path, b"replacement").unwrap();
        assert_eq!(snapshot.policy_bytes, policy_bytes);

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn private_resume_snapshot_rejects_symlink_sources() {
        use std::os::unix::fs::symlink;

        let directory = std::env::temp_dir().join(format!(
            "midas-supervised-resume-symlink-{}-{}",
            std::process::id(),
            ARTIFACT_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let source = directory.join("source.json");
        let link = directory.join("link.json");
        std::fs::write(&source, b"source").unwrap();
        symlink(&source, &link).unwrap();

        let snapshot = PrivateResumeSnapshot::create(&directory).unwrap();
        let error = snapshot
            .read_artifact(&link, "resume policy", "policy.json")
            .unwrap_err();
        assert!(error.to_string().contains("symlink"));
        drop(snapshot);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(feature = "backend-candle")]
    #[test]
    fn supervised_candle_device_selection_uses_shared_pascal_policy() {
        match midas_env::ml::candle_cuda::host_policy() {
            midas_env::ml::candle_cuda::HostPolicy::PascalBlocked
            | midas_env::ml::candle_cuda::HostPolicy::Unknown => {
                let (device, label) = candle_training_device("auto").unwrap();
                assert_eq!(label, "cpu");
                assert!(matches!(device, Device::Cpu));
                let error = candle_training_device("cuda").unwrap_err();
                let error = error.to_string();
                assert!(error.contains("Candle CUDA") || error.contains("backend-candle-cuda"));
            }
            midas_env::ml::candle_cuda::HostPolicy::Supported => {
                // On a supported host this test still exercises the shared
                // policy before the feature/device initialization branch.
                let _ = candle_training_device("auto");
            }
        }
    }

    #[test]
    fn completion_manifest_is_explicitly_complete_and_hash_addressed() {
        let manifest = RunCompletionManifest {
            schema_version: RUN_COMPLETION_SCHEMA.to_string(),
            status: "complete".to_string(),
            policy_file: "policy.json".to_string(),
            metrics_file: "metrics.json".to_string(),
            policy_sha256: "policy-hash".to_string(),
            metrics_sha256: "metrics-hash".to_string(),
            dataset_fingerprint_sha256: "dataset-hash".to_string(),
            total_epochs: 50,
        };
        let decoded: RunCompletionManifest =
            serde_json::from_value(serde_json::to_value(&manifest).unwrap()).unwrap();
        assert_eq!(decoded, manifest);
        assert_eq!(decoded.status, "complete");
        assert_eq!(decoded.policy_file, "policy.json");
        assert_eq!(decoded.metrics_file, "metrics.json");
    }

    #[test]
    fn json_publication_is_atomic_and_never_replaces_existing_artifacts() {
        let directory = std::env::temp_dir().join(format!(
            "midas-supervised-publish-test-{}-{}",
            std::process::id(),
            ARTIFACT_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let destination = directory.join("policy.json");

        publish_json_no_replace(&destination, &serde_json::json!({"value": 1})).unwrap();
        assert_eq!(
            std::fs::read_to_string(&destination).unwrap(),
            "{\n  \"value\": 1\n}\n"
        );

        let error =
            publish_json_no_replace(&destination, &serde_json::json!({"value": 2})).unwrap_err();
        assert!(error.to_string().contains("without replacing"));
        assert_eq!(
            std::fs::read_to_string(&destination).unwrap(),
            "{\n  \"value\": 1\n}\n"
        );
        let temporary_files = std::fs::read_dir(&directory)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .contains(".policy.json.tmp-")
            })
            .count();
        assert_eq!(temporary_files, 0);

        std::fs::remove_dir_all(directory).unwrap();
    }
}
