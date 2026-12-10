#![allow(dead_code)]

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

// ============================================================================
// Live Camera & Session Models
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LiveConfig {
    #[serde(default = "default_linear")]
    pub method: String,
    #[serde(default = "default_color")]
    pub mode: String,
    #[serde(default = "default_gain")]
    pub gain: f64,
    #[serde(default = "default_low")]
    pub low: f64,
    #[serde(default = "default_high")]
    pub high: f64,
    #[serde(default = "default_levels")]
    pub levels: u32,
    #[serde(default = "default_order")]
    pub order: u32,
    #[serde(default)]
    pub min_detail: u32,
    #[serde(default = "default_fps")]
    pub fps: u32,
    #[serde(default = "default_auto")]
    pub device: String,
    #[serde(default = "default_auto")]
    pub rppg_method: String,
    #[serde(default = "default_true")]
    pub adaptive_gain: bool,
}

fn default_linear() -> String {
    "linear".into()
}
fn default_color() -> String {
    "color".into()
}
fn default_motion() -> String {
    "motion".into()
}
fn default_auto() -> String {
    "auto".into()
}
fn default_gain() -> f64 {
    20.0
}
fn default_low() -> f64 {
    0.7
}
fn default_high() -> f64 {
    3.0
}
fn default_levels() -> u32 {
    4
}
fn default_order() -> u32 {
    2
}
fn default_fps() -> u32 {
    30
}
fn default_true() -> bool {
    true
}
fn default_margin() -> u32 {
    20
}
fn default_max_shift() -> u32 {
    18
}
fn default_gains() -> Vec<u32> {
    vec![5, 10, 20]
}

impl Default for LiveConfig {
    fn default() -> Self {
        Self {
            method: "linear".into(),
            mode: "color".into(),
            gain: 20.0,
            low: 0.7,
            high: 3.0,
            levels: 4,
            order: 2,
            min_detail: 0,
            fps: 30,
            device: "auto".into(),
            rppg_method: "auto".into(),
            adaptive_gain: true,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SettingsPayload {
    pub method: String,
    pub mode: String,
    pub gain: f64,
    pub low: f64,
    pub high: f64,
    pub levels: u32,
    pub order: u32,
    pub min_detail: u32,
    pub fps: u32,
    pub device: String,
    pub rppg_method: String,
    pub adaptive_gain: bool,
    pub actor: String,
    pub reason: String,
}

impl SettingsPayload {
    pub fn from_config(cfg: &LiveConfig, reason: impl Into<String>) -> Self {
        Self {
            method: cfg.method.clone(),
            mode: cfg.mode.clone(),
            gain: cfg.gain,
            low: cfg.low,
            high: cfg.high,
            levels: cfg.levels,
            order: cfg.order,
            min_detail: cfg.min_detail,
            fps: cfg.fps,
            device: cfg.device.clone(),
            rppg_method: cfg.rppg_method.clone(),
            adaptive_gain: cfg.adaptive_gain,
            actor: "user".into(),
            reason: reason.into(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct StartCapturePayload {
    pub source: String,
    pub serial: Option<String>,
    pub camera_id: Option<String>,
    pub camera_size: String,
    pub camera_torch: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct RoiUpdatePayload {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target: Option<[f64; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference: Option<[f64; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub white_marker: Option<[f64; 4]>,
    pub clear_target: bool,
    pub clear_reference: bool,
    pub clear_white_marker: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Rois {
    #[serde(default)]
    pub target: Option<[f64; 4]>,
    #[serde(default)]
    pub reference: Option<[f64; 4]>,
    #[serde(default)]
    pub white_marker: Option<[f64; 4]>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct RpmTachReport {
    #[serde(default)]
    pub active: bool,
    #[serde(default)]
    pub rpm: Option<f64>,
    #[serde(default)]
    pub freq_hz: Option<f64>,
    #[serde(default)]
    pub rpm_std: Option<f64>,
    #[serde(default)]
    pub confidence: f64,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub max_detectable_rpm: f64,
    #[serde(default)]
    pub effective_fps: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ChangeLogEntry {
    #[serde(default)]
    pub actor: String,
    #[serde(default)]
    pub revision: i64,
    #[serde(default)]
    pub reason: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct PulseScores {
    #[serde(default)]
    pub snr: f64,
    #[serde(default)]
    pub coherence: f64,
    #[serde(default)]
    pub chrom_purity: f64,
    #[serde(default = "default_one")]
    pub motion_stability: f64,
}

fn default_one() -> f64 {
    1.0
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct LivePulseStatus {
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub chosen_method: Option<String>,
    #[serde(default)]
    pub quality: f64,
    #[serde(default)]
    pub effective_gain: f64,
    #[serde(default)]
    pub estimated_bpm: Option<f64>,
    #[serde(default)]
    pub peak_hz: Option<f64>,
    #[serde(default)]
    pub scores: PulseScores,
    #[serde(default)]
    pub used_roi: bool,
    #[serde(default)]
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SweepBand {
    pub low_hz: f64,
    pub high_hz: f64,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SweepBandResult {
    pub low_hz: f64,
    pub high_hz: f64,
    #[serde(default)]
    pub center_hz: f64,
    #[serde(default)]
    pub rpm_equiv: f64,
    #[serde(default)]
    pub score: f64,
    #[serde(default)]
    pub target_rms: f64,
    #[serde(default)]
    pub reference_rms: f64,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SweepStatus {
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub phase: String,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub total_bands: usize,
    #[serde(default)]
    pub completed_bands: usize,
    #[serde(default)]
    pub progress_pct: f64,
    #[serde(default)]
    pub current_band: Option<SweepBand>,
    #[serde(default)]
    pub results: Vec<SweepBandResult>,
    #[serde(default)]
    pub peak_band: Option<SweepBandResult>,
    #[serde(default)]
    pub elapsed_s: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SweepStartPayload {
    pub low_hz: f64,
    pub high_hz: f64,
    pub step_hz: f64,
    pub settle_s: f64,
    pub measure_s: f64,
    pub gain: f64,
    pub expected_revision: Option<i64>,
    pub actor: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct RecordingInfo {
    pub id: String,
    #[serde(default)]
    pub mode: String,
    #[serde(default)]
    pub frames: u64,
    #[serde(default)]
    pub dropped: u64,
    #[serde(default)]
    pub elapsed: f64,
    #[serde(default)]
    pub fps: f64,
    #[serde(default)]
    pub actual_fps: Option<f64>,
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
    #[serde(default)]
    pub has_timestamps: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RecordingsList {
    #[serde(default)]
    pub recordings: Vec<RecordingInfo>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SessionStatus {
    #[serde(default = "default_idle")]
    pub state: String,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub fps: f64,
    #[serde(default)]
    pub frames: u64,
    #[serde(default)]
    pub clipping: f64,
    #[serde(default)]
    pub config: LiveConfig,
    #[serde(default)]
    pub revision: i64,
    #[serde(default)]
    pub filter_revision: i64,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub rois: Rois,
    #[serde(default)]
    pub change_log: Vec<ChangeLogEntry>,
    #[serde(default)]
    pub sweep: Option<SweepStatus>,
    #[serde(default)]
    pub pulse: Option<LivePulseStatus>,
    #[serde(default)]
    pub rpm_tach: Option<RpmTachReport>,
    #[serde(default)]
    pub device: String,
    #[serde(default)]
    pub device_message: String,
    #[serde(default)]
    pub recording: bool,
    #[serde(default)]
    pub recording_mode: Option<String>,
    #[serde(default)]
    pub last_recording: Option<RecordingInfo>,
    #[serde(default)]
    pub processing_ms: f64,
    #[serde(default)]
    pub preview_ms: f64,
    #[serde(default)]
    pub logs: Vec<String>,
}

fn default_idle() -> String {
    "idle".into()
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct DeviceInfo {
    pub serial: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub state: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct LoopbackInfo {
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub name: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct DeviceInventory {
    #[serde(default)]
    pub devices: Vec<DeviceInfo>,
    #[serde(default)]
    pub loopbacks: Vec<LoopbackInfo>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct CameraInfo {
    pub id: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub sizes: Vec<String>,
    #[serde(default)]
    pub fps: Vec<u32>,
    #[serde(default)]
    pub normal_fps: Vec<u32>,
    #[serde(default)]
    pub high_speed: HashMap<String, Vec<u32>>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct CamerasResponse {
    #[serde(default)]
    pub cameras: Vec<CameraInfo>,
    #[serde(default)]
    pub details: String,
}

// ============================================================================
// Process a Video (Offline Crop Magnification) Models
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoSettings {
    #[serde(default)]
    pub zero_phase: bool,
    #[serde(default = "default_linear")]
    pub method: String,
    #[serde(default = "default_motion")]
    pub mode: String,
    #[serde(default = "default_auto")]
    pub device: String,
    #[serde(default = "default_auto")]
    pub rppg_method: String,
    #[serde(default = "default_true")]
    pub adaptive_gain: bool,
    #[serde(default = "default_gains")]
    pub gains: Vec<u32>,
    #[serde(default = "default_levels")]
    pub levels: u32,
    #[serde(default = "default_order")]
    pub order: u32,
    #[serde(default)]
    pub min_detail: u32,
    #[serde(default = "default_true")]
    pub stabilize: bool,
    #[serde(default = "default_margin")]
    pub margin: u32,
    #[serde(default = "default_max_shift")]
    pub max_shift: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub white_marker_roi: Option<[f64; 4]>,
}

impl Default for VideoSettings {
    fn default() -> Self {
        Self {
            zero_phase: false,
            method: "linear".into(),
            mode: "motion".into(),
            device: "auto".into(),
            rppg_method: "auto".into(),
            adaptive_gain: true,
            gains: vec![5, 10, 20],
            levels: 4,
            order: 2,
            min_detail: 0,
            stabilize: true,
            margin: 20,
            max_shift: 18,
            white_marker_roi: None,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct OfflinePulseReport {
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub chosen_method: Option<String>,
    #[serde(default)]
    pub patch_count: usize,
    #[serde(default)]
    pub quality: f64,
    #[serde(default)]
    pub estimated_bpm: Option<f64>,
    #[serde(default)]
    pub peak_hz: Option<f64>,
    #[serde(default)]
    pub gain_scale: f64,
    #[serde(default)]
    pub scores: PulseScores,
    #[serde(default)]
    pub effective_gains: HashMap<String, f64>,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub note: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct VideoJobStatus {
    pub id: String,
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub filename: String,
    #[serde(default)]
    pub progress: f64,
    #[serde(default)]
    pub current_gain: Option<u32>,
    #[serde(default)]
    pub completed_gains: Vec<u32>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub files: Vec<String>,
    #[serde(default)]
    pub low_hz: f64,
    #[serde(default)]
    pub high_hz: f64,
    #[serde(default)]
    pub settings: Option<VideoSettings>,
    #[serde(default)]
    pub pulse_report: Option<OfflinePulseReport>,
    #[serde(default)]
    pub rpm_report: Option<RpmTachReport>,
    #[serde(default)]
    pub active_device: String,
}

// ============================================================================
// Method B: Vibration Analysis Models
// ============================================================================

#[derive(Debug, Clone, Default, Deserialize)]
pub struct UploadMeta {
    pub id: String,
    #[serde(default)]
    pub filename: String,
    #[serde(default)]
    pub fps: f64,
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
    #[serde(default)]
    pub frames: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct AnalysisRunPayload {
    pub source_type: String,
    pub source_id: String,
    pub target_roi: [f64; 4],
    pub reference_roi: Option<[f64; 4]>,
    pub capture_fps: Option<f64>,
    pub rpm: Option<f64>,
    pub part: String,
    pub label: String,
    pub start_s: Option<f64>,
    pub end_s: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct AnalysisMetrics {
    #[serde(default)]
    pub frames: usize,
    #[serde(default)]
    pub duration_s: f64,
    #[serde(default)]
    pub fs_hz: f64,
    #[serde(default)]
    pub nyquist_hz: f64,
    #[serde(default)]
    pub freq_resolution_hz: f64,
    #[serde(default)]
    pub used_timestamps_csv: bool,
    #[serde(default)]
    pub dropped_frames: usize,
    #[serde(default)]
    pub jitter_pct: f64,
    #[serde(default)]
    pub rms_x_px: f64,
    #[serde(default)]
    pub rms_y_px: f64,
    #[serde(default)]
    pub rms_total_px: f64,
    #[serde(default)]
    pub p2p_x_px: f64,
    #[serde(default)]
    pub p2p_y_px: f64,
    #[serde(default)]
    pub peak_hz: Option<f64>,
    #[serde(default)]
    pub peak_rpm_equiv: Option<f64>,
    #[serde(default)]
    pub peak_amp_px: f64,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SpectralPeak {
    pub frequency_hz: f64,
    pub rpm_equiv: f64,
    pub amp_total_px: f64,
    pub amp_x_px: f64,
    pub amp_y_px: f64,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct TracePreview {
    #[serde(default)]
    pub t: Vec<f64>,
    #[serde(default)]
    pub x: Vec<f64>,
    #[serde(default)]
    pub y: Vec<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SpectrumPreview {
    #[serde(default)]
    pub f: Vec<f64>,
    #[serde(default)]
    pub ax: Vec<f64>,
    #[serde(default)]
    pub ay: Vec<f64>,
    #[serde(default)]
    pub total: Vec<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct AnalysisSummary {
    pub id: String,
    #[serde(default)]
    pub created: f64,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub part: String,
    #[serde(default)]
    pub rpm: Option<f64>,
    #[serde(default)]
    pub expected_1x_hz: Option<f64>,
    #[serde(default)]
    pub source_name: String,
    #[serde(default)]
    pub metrics: AnalysisMetrics,
    #[serde(default)]
    pub peaks: Vec<SpectralPeak>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnalysesList {
    #[serde(default)]
    pub analyses: Vec<AnalysisSummary>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct AnalysisDetail {
    pub id: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub part: String,
    #[serde(default)]
    pub rpm: Option<f64>,
    #[serde(default)]
    pub expected_1x_hz: Option<f64>,
    #[serde(default)]
    pub source_name: String,
    #[serde(default)]
    pub metrics: AnalysisMetrics,
    #[serde(default)]
    pub peaks: Vec<SpectralPeak>,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub trace_preview: TracePreview,
    #[serde(default)]
    pub trajectory_preview: Vec<[f64; 2]>,
    #[serde(default)]
    pub spectrum_preview: SpectrumPreview,
}

// ============================================================================
// ML Diagnostics Models
// ============================================================================

#[derive(Debug, Clone, Serialize)]
pub struct FromVideoJobPayload {
    pub job_id: String,
    pub filename: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gain: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MLAnomalyPayload {
    pub baseline_run_ids: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub test_run_id: Option<String>,
    pub epochs: u32,
    pub threshold_pct: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub save_model_name: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MLSavePendingPayload {
    pub trained_token: String,
    pub name: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct MLVerifyRecordingPayload {
    pub recording_id: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SavedModelSummary {
    pub id: String,
    pub name: String,
    pub kind: String,
    #[serde(default)]
    pub format: String,
    #[serde(default)]
    pub file_name: String,
    #[serde(default)]
    pub file_size_bytes: u64,
    #[serde(default)]
    pub architecture: String,
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub created_at: f64,
    #[serde(default)]
    pub window_s: f64,
    #[serde(default)]
    pub classes: Vec<String>,
    #[serde(default)]
    pub threshold: Option<f64>,
    #[serde(default)]
    pub test_accuracy_pct: Option<f64>,
    #[serde(default)]
    pub macro_f1_pct: Option<f64>,
    #[serde(default)]
    pub pipeline_config: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SavedModelsList {
    #[serde(default)]
    pub models: Vec<SavedModelSummary>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MLModelPredictPayload {
    pub run_id: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SavedModelPredictResponse {
    pub kind: String,
    pub model_id: String,
    pub model_name: String,
    pub result: serde_json::Value,
    #[serde(default)]
    pub analysis_run_id: Option<String>,
    #[serde(default)]
    pub magnified_with_saved_settings: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct LossPoint {
    pub epoch: usize,
    pub loss: f64,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct AnomalyTimelinePoint {
    pub time_s: f64,
    pub score: f64,
    pub is_anomaly: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PcaTestPoint(pub f64, pub f64, pub bool, pub f64);

#[derive(Debug, Clone, Default, Deserialize)]
pub struct PcaProjection {
    #[serde(default)]
    pub explained_var_pct: Vec<f64>,
    #[serde(default)]
    pub baseline: Vec<[f64; 2]>,
    #[serde(default)]
    pub test: Vec<PcaTestPoint>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct FeatureContribution {
    #[serde(default)]
    pub feature: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub recon_error: f64,
    #[serde(default)]
    pub mean_z_shift: f64,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct MLAnomalyResult {
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub architecture: String,
    #[serde(default)]
    pub test_label: String,
    #[serde(default)]
    pub baseline_windows: usize,
    #[serde(default)]
    pub test_windows: usize,
    #[serde(default)]
    pub threshold: f64,
    #[serde(default)]
    pub baseline_mean_score: f64,
    #[serde(default)]
    pub test_mean_score: f64,
    #[serde(default)]
    pub anomaly_pct: f64,
    #[serde(default)]
    pub match_pct: f64,
    #[serde(default)]
    pub baseline_peak_hz: Option<f64>,
    #[serde(default)]
    pub test_peak_hz: Option<f64>,
    #[serde(default)]
    pub trained_token: Option<String>,
    #[serde(default)]
    pub verdict: String,
    #[serde(default)]
    pub loss_curve: Vec<LossPoint>,
    #[serde(default)]
    pub timeline: Vec<AnomalyTimelinePoint>,
    #[serde(default)]
    pub pca: PcaProjection,
    #[serde(default)]
    pub top_features: Vec<FeatureContribution>,
    #[serde(default)]
    pub saved_model: Option<SavedModelSummary>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MLLabeledRunPayload {
    pub run_id: String,
    pub label: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct MLClassifyPayload {
    pub labeled_runs: Vec<MLLabeledRunPayload>,
    pub predict_run_id: Option<String>,
    pub epochs: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub save_model_name: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct PerClassMetric {
    pub label: String,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub support: usize,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct FeatureImportanceItem {
    #[serde(default)]
    pub feature: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub importance: f64,
    #[serde(default)]
    pub importance_pct: f64,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ClassTimelinePoint {
    pub time_s: f64,
    #[serde(default)]
    pub predicted: String,
    #[serde(default)]
    pub probs: HashMap<String, f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ClassPrediction {
    #[serde(default)]
    pub run_id: String,
    #[serde(default)]
    pub run_label: String,
    #[serde(default)]
    pub predicted_class: String,
    #[serde(default)]
    pub confidence_pct: f64,
    #[serde(default)]
    pub timeline: Vec<ClassTimelinePoint>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct MLClassifyResult {
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub architecture: String,
    #[serde(default)]
    pub split_method: String,
    #[serde(default)]
    pub classes: Vec<String>,
    #[serde(default)]
    pub train_windows: usize,
    #[serde(default)]
    pub test_windows: usize,
    #[serde(default)]
    pub train_accuracy_pct: f64,
    #[serde(default)]
    pub test_accuracy_pct: f64,
    #[serde(default)]
    pub macro_f1_pct: f64,
    #[serde(default)]
    pub confusion_matrix: Vec<Vec<usize>>,
    #[serde(default)]
    pub per_class: Vec<PerClassMetric>,
    #[serde(default)]
    pub loss_curve: Vec<LossPoint>,
    #[serde(default)]
    pub feature_importance: Vec<FeatureImportanceItem>,
    #[serde(default)]
    pub prediction: Option<ClassPrediction>,
    #[serde(default)]
    pub saved_model: Option<SavedModelSummary>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MLSpectrogramPayload {
    pub run_id: String,
    pub n_clusters: u32,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SpectrogramGrid {
    #[serde(default)]
    pub freqs_hz: Vec<f64>,
    #[serde(default)]
    pub times_s: Vec<f64>,
    #[serde(default)]
    pub matrix: Vec<Vec<f64>>,
    #[serde(default)]
    pub max_amp_px: f64,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct RegimeTimelinePoint {
    pub time_s: f64,
    pub regime: usize,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct RegimeSummaryRow {
    pub regime: usize,
    pub name: String,
    pub windows: usize,
    pub pct: f64,
    pub mean_rms_px: f64,
    pub mean_peak_hz: f64,
    pub mean_centroid_hz: f64,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct RegimesInfo {
    #[serde(default)]
    pub k: usize,
    #[serde(default)]
    pub silhouette: f64,
    #[serde(default)]
    pub timeline: Vec<RegimeTimelinePoint>,
    #[serde(default)]
    pub summary: Vec<RegimeSummaryRow>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct MLSpectrogramResult {
    #[serde(default)]
    pub run_id: String,
    #[serde(default)]
    pub run_label: String,
    #[serde(default)]
    pub fs_hz: f64,
    #[serde(default)]
    pub duration_s: f64,
    #[serde(default)]
    pub spectrogram: SpectrogramGrid,
    #[serde(default)]
    pub regimes: RegimesInfo,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserialize_session_status_payload() {
        let raw = r#"{
            "state": "running",
            "error": null,
            "source": "demo",
            "fps": 29.8,
            "frames": 140,
            "clipping": 0.12,
            "config": {
                "method": "pulse",
                "mode": "color",
                "gain": 20.0,
                "low": 0.7,
                "high": 3.0,
                "levels": 4,
                "order": 2,
                "min_detail": 0,
                "fps": 30,
                "device": "cuda",
                "rppg_method": "auto",
                "adaptive_gain": true
            },
            "revision": 3,
            "filter_revision": 2,
            "warnings": [],
            "rois": {"target": [0.1, 0.2, 0.3, 0.4], "reference": null},
            "change_log": [{"actor": "user", "revision": 3, "reason": "Test"}],
            "sweep": {
                "state": "completed",
                "phase": "idle",
                "total_bands": 2,
                "completed_bands": 2,
                "progress_pct": 100.0,
                "results": [{"low_hz": 1.0, "high_hz": 2.0, "rpm_equiv": 90.0, "score": 0.42}],
                "peak_band": {"low_hz": 1.0, "high_hz": 2.0, "rpm_equiv": 90.0, "score": 0.42}
            },
            "pulse": {
                "status": "good",
                "chosen_method": "pos",
                "quality": 0.87,
                "effective_gain": 18.5,
                "estimated_bpm": 72.0,
                "peak_hz": 1.2,
                "scores": {"snr": 0.9, "coherence": 0.8, "chrom_purity": 0.85, "motion_stability": 0.95},
                "used_roi": true,
                "warnings": []
            },
            "device": "cuda",
            "device_message": "",
            "recording": false,
            "processing_ms": 4.2,
            "preview_ms": 1.1,
            "logs": ["started"]
        }"#;
        let parsed: SessionStatus = serde_json::from_str(raw).expect("valid SessionStatus JSON");
        assert_eq!(parsed.state, "running");
        assert_eq!(parsed.config.method, "pulse");
        assert_eq!(parsed.rois.target, Some([0.1, 0.2, 0.3, 0.4]));
        assert_eq!(parsed.pulse.as_ref().unwrap().estimated_bpm, Some(72.0));
        assert_eq!(parsed.sweep.as_ref().unwrap().results.len(), 1);
    }

    #[test]
    fn deserialize_ml_anomaly_pca_tuple() {
        let raw = r#"{
            "backend": "NumPy",
            "architecture": "Autoencoder",
            "test_label": "Motor 2500 RPM",
            "baseline_windows": 12,
            "test_windows": 10,
            "threshold": 1.25,
            "baseline_mean_score": 0.21,
            "test_mean_score": 2.45,
            "anomaly_pct": 80.0,
            "verdict": "anomaly_detected",
            "loss_curve": [{"epoch": 1, "loss": 0.9}, {"epoch": 2, "loss": 0.5}],
            "timeline": [{"time_s": 1.0, "score": 2.1, "is_anomaly": true}],
            "pca": {
                "explained_var_pct": [64.2, 21.5],
                "baseline": [[0.1, -0.2]],
                "test": [[1.4, 0.7, true, 1.0]]
            },
            "top_features": [{"feature": "rms_total", "label": "Total RMS", "recon_error": 1.2, "mean_z_shift": 3.4}]
        }"#;
        let parsed: MLAnomalyResult = serde_json::from_str(raw).expect("valid MLAnomalyResult");
        assert_eq!(parsed.verdict, "anomaly_detected");
        assert_eq!(parsed.pca.test.len(), 1);
        assert!(parsed.pca.test[0].2);
    }

    #[test]
    fn deserialize_persisted_mendeley_checkpoints() {
        let ckpt_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("repo root")
            .join("ml/checkpoints/mendeley_rotor");
        if !ckpt_dir.is_dir() {
            return;
        }
        let mut count = 0usize;
        for entry in std::fs::read_dir(&ckpt_dir).expect("read checkpoint dir") {
            let path = entry.expect("dir entry").path();
            if path.extension().and_then(|e| e.to_str()) == Some("json") {
                let raw = std::fs::read_to_string(&path).expect("read sidecar json");
                let summary: SavedModelSummary =
                    serde_json::from_str(&raw).expect("valid SavedModelSummary JSON");
                assert!(!summary.id.is_empty());
                assert!(!summary.name.is_empty());
                assert!(summary.kind == "classifier" || summary.kind == "autoencoder");
                assert!(summary.format == "pt" || summary.format == "npz");
                assert!(ckpt_dir.join(&summary.file_name).is_file());
                count += 1;
            }
        }
        assert_eq!(count, 5, "expected 5 Mendeley checkpoints in ml/checkpoints/mendeley_rotor");
    }

    #[test]
    fn deserialize_persisted_xjtu_checkpoints() {
        let repo_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("repo root")
            .to_path_buf();
        for (subdir, expected) in [
            ("ml/checkpoints/xjtu_dv_beam", 3usize),
            ("ml/checkpoints/xjtu_dv_rotor", 5usize),
        ] {
            let ckpt_dir = repo_root.join(subdir);
            if !ckpt_dir.is_dir() {
                continue;
            }
            let mut count = 0usize;
            for entry in std::fs::read_dir(&ckpt_dir).expect("read checkpoint dir") {
                let path = entry.expect("dir entry").path();
                if path.extension().and_then(|e| e.to_str()) == Some("json") {
                    let raw = std::fs::read_to_string(&path).expect("read sidecar json");
                    let summary: SavedModelSummary =
                        serde_json::from_str(&raw).expect("valid SavedModelSummary JSON");
                    assert!(!summary.id.is_empty());
                    assert!(!summary.name.is_empty());
                    assert!(summary.kind == "classifier" || summary.kind == "autoencoder");
                    assert!(summary.format == "pt" || summary.format == "npz");
                    assert!(ckpt_dir.join(&summary.file_name).is_file());
                    count += 1;
                }
            }
            assert_eq!(count, expected, "expected {expected} checkpoints in {subdir}");
        }
    }
}
