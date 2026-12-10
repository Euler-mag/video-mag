use crate::api::ApiClient;
use crate::mjpeg::MjpegStream;
use crate::models::*;
use crate::theme::*;
use crate::video_player::{SyncVideoGroup, VideoFirstFrame};
use crate::views;
use egui::{
    ColorImage, Context, CornerRadius, Frame, Margin, RichText, Stroke, TextureHandle,
    TextureOptions,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkspaceTab {
    Video,
    Live,
    Analysis,
    Ml,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoiBrush {
    Target,
    Reference,
    WhiteMarker,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveFullscreen {
    None,
    Original,
    Amplified,
    Split,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AnalysisSourceMode {
    Recording,
    Upload,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MlSubTab {
    Anomaly,
    Classify,
    Spectrogram,
    SavedModels,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyMode {
    LiveFeed,
    UploadFeed,
}

pub enum AppEvent {
    StatusPolled(Result<SessionStatus, String>),
    DevicesLoaded(Result<DeviceInventory, String>),
    CamerasLoaded(Result<CamerasResponse, String>),
    ActionStatus {
        res: Result<SessionStatus, String>,
        bump_stream: bool,
        toast: Option<String>,
    },
    RecordingStopped(Result<RecordingInfo, String>),
    VideoPickCancelled,
    VideoFirstFrameLoaded {
        path: PathBuf,
        res: Result<VideoFirstFrame, String>,
    },
    VideoJobUpdated(Result<VideoJobStatus, String>),
    VideoJobCleared(Result<(), String>),
    RecordingsLoaded(Result<Vec<RecordingInfo>, String>),
    AnalysesLoaded(Result<Vec<AnalysisSummary>, String>),
    AnalysisPickCancelled,
    AnalysisUploaded(Result<UploadMeta, String>),
    AnalysisFromVideoJobReady {
        label: String,
        res: Result<UploadMeta, String>,
    },
    AnalysisPreviewLoaded {
        key: String,
        res: Result<ColorImage, String>,
    },
    AnalysisRunDone(Result<AnalysisDetail, String>),
    AnalysisDetailLoaded(Result<AnalysisDetail, String>),
    AnalysisDeleted {
        run_id: String,
        res: Result<(), String>,
    },
    MlAnomalyDone(Result<MLAnomalyResult, String>),
    MlPendingModelSaved(Result<SavedModelSummary, String>),
    MlClassifyDone(Result<MLClassifyResult, String>),
    MlSpectrogramDone(Result<MLSpectrogramResult, String>),
    MlModelsLoaded(Result<Vec<SavedModelSummary>, String>),
    MlModelPredicted(Result<SavedModelPredictResponse, String>),
    MlVerifyRecordingStopped {
        model_id: String,
        res: Result<RecordingInfo, String>,
    },
    MlVerifyUploadPickCancelled,
    MlVerifyDone(Result<SavedModelPredictResponse, String>),
    MlModelDeleted {
        model_id: String,
        res: Result<(), String>,
    },
    FileSaved(Result<PathBuf, String>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SweepForm {
    pub low_hz: f64,
    pub high_hz: f64,
    pub step_hz: f64,
    pub settle_s: f64,
    pub measure_s: f64,
    pub gain: f64,
}

impl Default for SweepForm {
    fn default() -> Self {
        Self {
            low_hz: 1.0,
            high_hz: 14.0,
            step_hz: 1.0,
            settle_s: 3.0,
            measure_s: 1.5,
            gain: 15.0,
        }
    }
}

pub struct LiveState {
    pub status: SessionStatus,
    pub inventory: DeviceInventory,
    pub source: String,
    pub serial: String,
    pub auto_probed_serial: String,
    pub cameras: Vec<CameraInfo>,
    pub camera_id: String,
    pub camera_size: String,
    pub camera_torch: bool,
    pub camera_details: String,
    pub settings: LiveConfig,
    pub last_synced_revision: i64,
    pub recording_mode: String,
    pub last_recording: Option<RecordingInfo>,
    pub brush: RoiBrush,
    pub drag_start: Option<[f64; 2]>,
    pub drag_current: Option<[f64; 2]>,
    pub sweep: SweepForm,
    pub busy: bool,
    pub stream_gen: u64,
    pub original_stream: MjpegStream,
    pub amplified_stream: MjpegStream,
    pub fullscreen: LiveFullscreen,
}

impl Default for LiveState {
    fn default() -> Self {
        Self {
            status: SessionStatus::default(),
            inventory: DeviceInventory::default(),
            source: "phone".into(),
            serial: String::new(),
            auto_probed_serial: String::new(),
            cameras: Vec::new(),
            camera_id: String::new(),
            camera_size: "1280x720".into(),
            camera_torch: false,
            camera_details: String::new(),
            settings: LiveConfig::default(),
            last_synced_revision: -1,
            recording_mode: "original".into(),
            last_recording: None,
            brush: RoiBrush::Target,
            drag_start: None,
            drag_current: None,
            sweep: SweepForm::default(),
            busy: false,
            stream_gen: 0,
            original_stream: MjpegStream::new(),
            amplified_stream: MjpegStream::new(),
            fullscreen: LiveFullscreen::None,
        }
    }
}

impl Drop for LiveState {
    fn drop(&mut self) {
        // Trigger both streams' stop signals before either MjpegStream::drop blocks in join(),
        // so both worker threads wind down in parallel on window close.
        self.original_stream.stop_stream();
        self.amplified_stream.stop_stream();
    }
}

pub struct VideoState {
    pub selected_path: Option<PathBuf>,
    pub preview_texture: Option<TextureHandle>,
    pub preview_size: [u32; 2],
    pub preview_fps: f64,
    pub preview_duration: f64,
    pub loading_preview: bool,
    pub points: Vec<[f64; 2]>,
    pub drag_vertex: Option<usize>,
    pub white_marker_mode: bool,
    pub white_marker_drag_start: Option<[f64; 2]>,
    pub white_marker_drag_current: Option<[f64; 2]>,
    pub low_hz: f64,
    pub high_hz: f64,
    pub settings: VideoSettings,
    pub job: Option<VideoJobStatus>,
    pub uploading: bool,
    pub players: SyncVideoGroup,
    pub fullscreen_clip: Option<usize>,
    pub last_job_poll: Instant,
    pub job_poll_inflight: bool,
}

impl Default for VideoState {
    fn default() -> Self {
        Self {
            selected_path: None,
            preview_texture: None,
            preview_size: [1280, 720],
            preview_fps: 30.0,
            preview_duration: 0.0,
            loading_preview: false,
            points: Vec::new(),
            drag_vertex: None,
            white_marker_mode: false,
            white_marker_drag_start: None,
            white_marker_drag_current: None,
            low_hz: 0.7,
            high_hz: 3.0,
            settings: VideoSettings::default(),
            job: None,
            uploading: false,
            players: SyncVideoGroup::new(),
            fullscreen_clip: None,
            last_job_poll: Instant::now() - Duration::from_secs(5),
            job_poll_inflight: false,
        }
    }
}

pub struct AnalysisState {
    pub source_mode: AnalysisSourceMode,
    pub recordings: Vec<RecordingInfo>,
    pub selected_recording: String,
    pub upload_meta: Option<UploadMeta>,
    pub uploading: bool,
    pub preview_key: String,
    pub preview_texture: Option<TextureHandle>,
    pub preview_size: [usize; 2],
    pub loading_preview: bool,
    pub brush: RoiBrush,
    pub target_roi: Option<[f64; 4]>,
    pub ref_roi: Option<[f64; 4]>,
    pub drag_start: Option<[f64; 2]>,
    pub drag_current: Option<[f64; 2]>,
    pub part: String,
    pub rpm_text: String,
    pub label: String,
    pub capture_fps_text: String,
    pub start_s_text: String,
    pub end_s_text: String,
    pub running: bool,
    pub runs: Vec<AnalysisSummary>,
    pub active_run: Option<AnalysisDetail>,
}

impl Default for AnalysisState {
    fn default() -> Self {
        Self {
            source_mode: AnalysisSourceMode::Recording,
            recordings: Vec::new(),
            selected_recording: String::new(),
            upload_meta: None,
            uploading: false,
            preview_key: String::new(),
            preview_texture: None,
            preview_size: [16, 9],
            loading_preview: false,
            brush: RoiBrush::Target,
            target_roi: None,
            ref_roi: None,
            drag_start: None,
            drag_current: None,
            part: "Motor Housing".into(),
            rpm_text: String::new(),
            label: String::new(),
            capture_fps_text: String::new(),
            start_s_text: String::new(),
            end_s_text: String::new(),
            running: false,
            runs: Vec::new(),
            active_run: None,
        }
    }
}

pub struct MlState {
    pub sub_tab: MlSubTab,
    pub busy: bool,
    // Module 1: Anomaly Autoencoder
    pub baseline_ids: HashSet<String>,
    pub test_run_id: String,
    pub ae_epochs: u32,
    pub threshold_pct: f64,
    pub ae_save_name: String,
    pub anomaly_result: Option<MLAnomalyResult>,
    // Module 2: State Classifier
    pub run_labels: HashMap<String, String>,
    pub predict_run_id: String,
    pub predict_run_initialized: bool,
    pub clf_epochs: u32,
    pub clf_save_name: String,
    pub clf_result: Option<MLClassifyResult>,
    // Module 3: STFT Spectrogram + K-Means
    pub spec_run_id: String,
    pub spec_clusters: u32,
    pub spec_result: Option<MLSpectrogramResult>,
    // Module 4: Persistent Saved .pt Models & Guided Anomaly Verification
    pub saved_models: Vec<SavedModelSummary>,
    pub infer_run_id: String,
    pub post_train_save_name: String,
    pub verify_model_id: Option<String>,
    pub verify_mode: VerifyMode,
    pub verify_result: Option<MLAnomalyResult>,
    pub verify_model_name: String,
    pub verify_magnified_with_saved: bool,
    pub verify_status_msg: String,
}

impl Default for MlState {
    fn default() -> Self {
        Self {
            sub_tab: MlSubTab::Anomaly,
            busy: false,
            baseline_ids: HashSet::new(),
            test_run_id: String::new(),
            ae_epochs: 80,
            threshold_pct: 95.0,
            ae_save_name: String::new(),
            anomaly_result: None,
            run_labels: HashMap::new(),
            predict_run_id: String::new(),
            predict_run_initialized: false,
            clf_epochs: 120,
            clf_save_name: String::new(),
            clf_result: None,
            spec_run_id: String::new(),
            spec_clusters: 3,
            spec_result: None,
            saved_models: Vec::new(),
            infer_run_id: String::new(),
            post_train_save_name: String::new(),
            verify_model_id: None,
            verify_mode: VerifyMode::LiveFeed,
            verify_result: None,
            verify_model_name: String::new(),
            verify_magnified_with_saved: false,
            verify_status_msg: String::new(),
        }
    }
}

pub struct VideoMagApp {
    pub api: ApiClient,
    pub tab: WorkspaceTab,
    pub backend_online: bool,
    pub error_banner: Option<String>,
    pub info_banner: Option<(String, Instant)>,
    pub tx: Sender<AppEvent>,
    pub rx: Receiver<AppEvent>,
    pub last_status_poll: Instant,
    pub status_poll_inflight: bool,
    pub last_prefs_save: Instant,
    pub last_prefs_json: String,
    pub pending_live_restore: bool,
    pub live: LiveState,
    pub video: VideoState,
    pub analysis: AnalysisState,
    pub ml: MlState,
}

impl VideoMagApp {
    pub fn new(cc: &eframe::CreationContext<'_>, backend_url: String) -> Self {
        apply_theme(&cc.egui_ctx);
        let (tx, rx) = mpsc::channel();
        let api = ApiClient::new(backend_url);

        let mut app = Self {
            api,
            tab: WorkspaceTab::Live,
            backend_online: false,
            error_banner: None,
            info_banner: None,
            tx,
            rx,
            last_status_poll: Instant::now() - Duration::from_secs(5),
            status_poll_inflight: false,
            last_prefs_save: Instant::now(),
            last_prefs_json: String::new(),
            pending_live_restore: false,
            live: LiveState::default(),
            video: VideoState::default(),
            analysis: AnalysisState::default(),
            ml: MlState::default(),
        };

        // Restore persisted user settings across the entire app
        if let Some(prefs) = load_prefs(&prefs_path()) {
            app.apply_prefs(prefs);
            app.pending_live_restore = true;
            app.last_prefs_json = serde_json::to_string(&app.capture_prefs()).unwrap_or_default();
        }

        // Initial bootstrap fetches
        app.poll_status(&cc.egui_ctx);
        app.fetch_devices(&cc.egui_ctx);
        app.refresh_analysis_and_recordings(&cc.egui_ctx);

        // Restore persisted video job if any
        if let Some(saved_id) = load_saved_job_id() {
            app.poll_video_job(&saved_id, &cc.egui_ctx);
        }

        app
    }

    pub fn capture_prefs(&self) -> PersistedPrefs {
        PersistedPrefs {
            tab: self.tab,
            ml_sub_tab: self.ml.sub_tab,
            live_source: self.live.source.clone(),
            live_serial: self.live.serial.clone(),
            live_camera_id: self.live.camera_id.clone(),
            live_camera_size: self.live.camera_size.clone(),
            live_camera_torch: self.live.camera_torch,
            live_recording_mode: self.live.recording_mode.clone(),
            live_settings: self.live.settings.clone(),
            live_sweep: self.live.sweep.clone(),
            video_low_hz: self.video.low_hz,
            video_high_hz: self.video.high_hz,
            video_settings: self.video.settings.clone(),
            analysis_source_mode: self.analysis.source_mode,
            analysis_part: self.analysis.part.clone(),
            analysis_rpm_text: self.analysis.rpm_text.clone(),
            analysis_label: self.analysis.label.clone(),
            analysis_capture_fps_text: self.analysis.capture_fps_text.clone(),
            analysis_start_s_text: self.analysis.start_s_text.clone(),
            analysis_end_s_text: self.analysis.end_s_text.clone(),
            ml_ae_epochs: self.ml.ae_epochs,
            ml_threshold_pct: self.ml.threshold_pct,
            ml_clf_epochs: self.ml.clf_epochs,
            ml_spec_clusters: self.ml.spec_clusters,
            ml_run_labels: self.ml.run_labels.clone(),
        }
    }

    pub fn apply_prefs(&mut self, p: PersistedPrefs) {
        self.tab = p.tab;
        self.ml.sub_tab = p.ml_sub_tab;
        if matches!(p.live_source.as_str(), "phone" | "demo") {
            self.live.source = p.live_source;
        }
        self.live.serial = p.live_serial;
        self.live.camera_id = p.live_camera_id;
        if !p.live_camera_size.is_empty() {
            self.live.camera_size = p.live_camera_size;
        }
        self.live.camera_torch = p.live_camera_torch;
        if matches!(p.live_recording_mode.as_str(), "original" | "side_by_side") {
            self.live.recording_mode = p.live_recording_mode;
        }
        self.live.settings = p.live_settings;
        self.live.sweep = p.live_sweep;
        if p.video_low_hz > 0.0 && p.video_high_hz > p.video_low_hz {
            self.video.low_hz = p.video_low_hz;
            self.video.high_hz = p.video_high_hz;
        }
        self.video.settings = p.video_settings;
        self.analysis.source_mode = p.analysis_source_mode;
        if !p.analysis_part.is_empty() {
            self.analysis.part = p.analysis_part;
        }
        self.analysis.rpm_text = p.analysis_rpm_text;
        self.analysis.label = p.analysis_label;
        self.analysis.capture_fps_text = p.analysis_capture_fps_text;
        self.analysis.start_s_text = p.analysis_start_s_text;
        self.analysis.end_s_text = p.analysis_end_s_text;
        self.ml.ae_epochs = p.ml_ae_epochs.clamp(20, 300);
        self.ml.threshold_pct = p.ml_threshold_pct.clamp(80.0, 99.5);
        self.ml.clf_epochs = p.ml_clf_epochs.clamp(20, 400);
        self.ml.spec_clusters = p.ml_spec_clusters.clamp(2, 5);
        self.ml.run_labels = p.ml_run_labels;
    }

    pub fn persist_prefs_if_changed(&mut self, force: bool) {
        if !force && self.last_prefs_save.elapsed() < Duration::from_secs(2) {
            return;
        }
        self.last_prefs_save = Instant::now();
        let prefs = self.capture_prefs();
        if let Ok(json) = serde_json::to_string_pretty(&prefs) {
            if force || json != self.last_prefs_json {
                save_prefs(&prefs_path(), &prefs);
                self.last_prefs_json = json;
            }
        }
    }

    pub fn spawn_bg<F>(&self, ctx: &Context, task: F)
    where
        F: FnOnce(ApiClient, Sender<AppEvent>) + Send + 'static,
    {
        let api = self.api.clone();
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        thread::spawn(move || {
            task(api, tx);
            ctx.request_repaint();
        });
    }

    pub fn poll_status(&mut self, ctx: &Context) {
        if self.status_poll_inflight {
            return;
        }
        self.status_poll_inflight = true;
        self.last_status_poll = Instant::now();
        self.spawn_bg(ctx, |api, tx| {
            let _ = tx.send(AppEvent::StatusPolled(api.get_status()));
        });
    }

    pub fn fetch_devices(&self, ctx: &Context) {
        self.spawn_bg(ctx, |api, tx| {
            let _ = tx.send(AppEvent::DevicesLoaded(api.get_devices()));
        });
    }

    pub fn refresh_analysis_and_recordings(&self, ctx: &Context) {
        self.spawn_bg(ctx, |api, tx| {
            let _ = tx.send(AppEvent::RecordingsLoaded(api.list_recordings()));
            let _ = tx.send(AppEvent::AnalysesLoaded(api.list_analyses()));
            let _ = tx.send(AppEvent::MlModelsLoaded(api.list_ml_models()));
        });
    }

    pub fn poll_video_job(&mut self, job_id: &str, ctx: &Context) {
        if self.video.job_poll_inflight {
            return;
        }
        self.video.job_poll_inflight = true;
        self.video.last_job_poll = Instant::now();
        let id = job_id.to_string();
        self.spawn_bg(ctx, move |api, tx| {
            let _ = tx.send(AppEvent::VideoJobUpdated(api.get_video_job(&id)));
        });
    }

    pub fn fetch_analysis_preview(&mut self, key: String, path: String, ctx: &Context) {
        if self.analysis.preview_key == key && self.analysis.preview_texture.is_some() {
            return;
        }
        self.analysis.preview_key = key.clone();
        self.analysis.preview_texture = None;
        self.analysis.loading_preview = true;
        self.spawn_bg(ctx, move |api, tx| {
            let res = api.fetch_jpeg_bytes(&path).and_then(|bytes| {
                let img = image::load_from_memory(&bytes)
                    .map_err(|e| format!("Failed decoding preview image: {e}"))?;
                let rgba = img.to_rgba8();
                let (w, h) = rgba.dimensions();
                Ok(ColorImage::from_rgba_unmultiplied(
                    [w as usize, h as usize],
                    rgba.as_raw(),
                ))
            });
            let _ = tx.send(AppEvent::AnalysisPreviewLoaded { key, res });
        });
    }

    pub fn trigger_save_download(&self, api_path: String, suggested_name: String, ctx: &Context) {
        self.spawn_bg(ctx, move |api, tx| {
            if let Some(dest) = rfd::FileDialog::new()
                .set_file_name(&suggested_name)
                .save_file()
            {
                let _ = tx.send(AppEvent::FileSaved(api.download_to_file(&api_path, &dest)));
            }
        });
    }

    pub fn set_info(&mut self, msg: impl Into<String>) {
        self.info_banner = Some((msg.into(), Instant::now()));
    }

    fn process_events(&mut self, ctx: &Context) {
        while let Ok(ev) = self.rx.try_recv() {
            match ev {
                AppEvent::StatusPolled(res) => {
                    self.status_poll_inflight = false;
                    match res {
                        Ok(st) => {
                            self.backend_online = true;
                            if self
                                .error_banner
                                .as_deref()
                                .map(|e| e.starts_with("Backend unavailable"))
                                .unwrap_or(false)
                            {
                                self.error_banner = None;
                            }
                            self.apply_incoming_status(st, false, ctx);
                        }
                        Err(e) => {
                            self.backend_online = false;
                            self.error_banner = Some(format!(
                                "Backend unavailable ({}). Start the local server on {}.",
                                e,
                                self.api.base_url()
                            ));
                        }
                    }
                }
                AppEvent::DevicesLoaded(res) => match res {
                    Ok(inv) => {
                        let keep = inv
                            .devices
                            .iter()
                            .any(|d| d.serial == self.live.serial);
                        let next_serial = if keep {
                            self.live.serial.clone()
                        } else {
                            inv.devices
                                .iter()
                                .find(|d| d.state == "device")
                                .map(|d| d.serial.clone())
                                .unwrap_or_default()
                        };
                        if next_serial != self.live.serial {
                            self.live.cameras.clear();
                            self.live.camera_id.clear();
                            self.live.camera_details.clear();
                            self.live.auto_probed_serial.clear();
                        }
                        self.live.serial = next_serial.clone();
                        self.live.inventory = inv;
                        let is_online = self
                            .live
                            .inventory
                            .devices
                            .iter()
                            .any(|d| d.serial == next_serial && d.state == "device");
                        if is_online && !next_serial.is_empty() && self.live.auto_probed_serial != next_serial {
                            self.live.auto_probed_serial = next_serial.clone();
                            self.spawn_bg(ctx, move |api, tx| {
                                let _ = tx.send(AppEvent::CamerasLoaded(api.get_cameras(&next_serial)));
                            });
                        }
                    }
                    Err(e) => self.error_banner = Some(e),
                },
                AppEvent::CamerasLoaded(res) => {
                    self.live.busy = false;
                    match res {
                        Ok(resp) => {
                            self.live.cameras = resp.cameras;
                            self.live.camera_details = resp.details;
                            self.set_info(format!(
                                "Found {} camera lens(es).",
                                self.live.cameras.len()
                            ));
                        }
                        Err(e) => self.error_banner = Some(e),
                    }
                }
                AppEvent::ActionStatus {
                    res,
                    bump_stream,
                    toast,
                } => {
                    self.live.busy = false;
                    match res {
                        Ok(st) => {
                            self.backend_online = true;
                            self.error_banner = None;
                            self.apply_incoming_status(st, bump_stream, ctx);
                            if let Some(msg) = toast {
                                self.set_info(msg);
                            }
                        }
                        Err(e) => self.error_banner = Some(e),
                    }
                }
                AppEvent::RecordingStopped(res) => {
                    self.live.busy = false;
                    match res {
                        Ok(rec) => {
                            self.live.status.recording = false;
                            self.live.last_recording = Some(rec.clone());
                            self.set_info(format!(
                                "Saved recording {} ({} frames, {:.1}s).",
                                &rec.id[..8.min(rec.id.len())],
                                rec.frames,
                                rec.elapsed
                            ));
                            self.refresh_analysis_and_recordings(ctx);
                        }
                        Err(e) => self.error_banner = Some(e),
                    }
                }
                AppEvent::VideoPickCancelled => {
                    self.video.loading_preview = false;
                }
                AppEvent::VideoFirstFrameLoaded { path, res } => {
                    self.video.loading_preview = false;
                    match res {
                        Ok(first) => {
                            self.video.selected_path = Some(path);
                            self.video.preview_size = [first.width, first.height];
                            self.video.preview_fps = first.fps;
                            self.video.preview_duration = first.duration_s;
                            self.video.preview_texture = Some(ctx.load_texture(
                                "video_first_frame",
                                first.image,
                                TextureOptions::LINEAR,
                            ));
                            self.video.points.clear();
                            self.video.drag_vertex = None;
                            self.video.job = None;
                            self.video.players.clear();
                            clear_saved_job_id();
                            self.error_banner = None;
                        }
                        Err(e) => self.error_banner = Some(e),
                    }
                }
                AppEvent::VideoJobUpdated(res) => {
                    self.video.uploading = false;
                    self.video.job_poll_inflight = false;
                    match res {
                        Ok(job) => {
                            save_job_id(&job.id);
                            self.sync_video_players(&job, ctx);
                            self.video.job = Some(job);
                        }
                        Err(e) => {
                            if self.video.job.is_none() {
                                clear_saved_job_id();
                            } else {
                                self.error_banner = Some(e);
                            }
                        }
                    }
                }
                AppEvent::VideoJobCleared(res) => {
                    self.video.players.clear();
                    self.video.job = None;
                    self.video.fullscreen_clip = None;
                    clear_saved_job_id();
                    if let Err(e) = res {
                        if !e.to_lowercase().contains("not found") {
                            self.error_banner = Some(e);
                        }
                    }
                }
                AppEvent::RecordingsLoaded(res) => {
                    if let Ok(list) = res {
                        if self.analysis.selected_recording.is_empty() {
                            if let Some(first) = list.first() {
                                self.analysis.selected_recording = first.id.clone();
                            } else if self.analysis.upload_meta.is_none() {
                                self.analysis.source_mode = AnalysisSourceMode::Upload;
                            }
                        }
                        self.analysis.recordings = list;
                    }
                }
                AppEvent::AnalysesLoaded(res) => match res {
                    Ok(list) => {
                        self.sync_ml_defaults(&list);
                        self.analysis.runs = list;
                    }
                    Err(e) => self.error_banner = Some(e),
                },
                AppEvent::AnalysisPickCancelled => {
                    self.analysis.uploading = false;
                }
                AppEvent::AnalysisUploaded(res) => {
                    self.analysis.uploading = false;
                    match res {
                        Ok(meta) => {
                            self.analysis.source_mode = AnalysisSourceMode::Upload;
                            self.analysis.target_roi = None;
                            self.analysis.ref_roi = None;
                            self.analysis.preview_key.clear();
                            self.analysis.preview_texture = None;
                            self.set_info(format!(
                                "Uploaded {} ({:.1} FPS, {}×{}).",
                                meta.filename, meta.fps, meta.width, meta.height
                            ));
                            self.analysis.upload_meta = Some(meta);
                        }
                        Err(e) => self.error_banner = Some(e),
                    }
                }
                AppEvent::AnalysisFromVideoJobReady { label, res } => {
                    self.analysis.uploading = false;
                    match res {
                        Ok(meta) => {
                            let default_roi = [0.1, 0.1, 0.8, 0.8];
                            self.analysis.source_mode = AnalysisSourceMode::Upload;
                            self.analysis.target_roi = Some(default_roi);
                            self.analysis.ref_roi = None;
                            self.analysis.preview_key.clear();
                            self.analysis.preview_texture = None;
                            self.analysis.label = label.clone();
                            self.analysis.upload_meta = Some(meta.clone());
                            self.tab = WorkspaceTab::Analysis;
                            self.analysis.running = true;
                            self.set_info(format!(
                                "Loaded '{}' into Vibration Analysis — running spectrum & tracking…",
                                label
                            ));
                            let payload = AnalysisRunPayload {
                                source_type: "upload".into(),
                                source_id: meta.id.clone(),
                                target_roi: default_roi,
                                reference_roi: None,
                                capture_fps: None,
                                rpm: None,
                                part: if self.analysis.part.trim().is_empty() {
                                    "Motor".into()
                                } else {
                                    self.analysis.part.trim().to_string()
                                },
                                label,
                                start_s: None,
                                end_s: None,
                            };
                            self.spawn_bg(ctx, move |api, tx| {
                                let _ = tx.send(AppEvent::AnalysisRunDone(api.run_analysis(&payload)));
                            });
                        }
                        Err(e) => self.error_banner = Some(e),
                    }
                }
                AppEvent::AnalysisPreviewLoaded { key, res } => {
                    if self.analysis.preview_key == key {
                        self.analysis.loading_preview = false;
                        match res {
                            Ok(img) => {
                                self.analysis.preview_size = img.size;
                                self.analysis.preview_texture = Some(ctx.load_texture(
                                    format!("ana-preview-{key}"),
                                    img,
                                    TextureOptions::LINEAR,
                                ));
                            }
                            Err(e) => self.error_banner = Some(e),
                        }
                    }
                }
                AppEvent::AnalysisRunDone(res) => {
                    self.analysis.running = false;
                    match res {
                        Ok(detail) => {
                            self.set_info(format!("Vibration analysis completed: {}", detail.label));
                            self.analysis.active_run = Some(detail);
                            self.refresh_analysis_and_recordings(ctx);
                        }
                        Err(e) => self.error_banner = Some(e),
                    }
                }
                AppEvent::AnalysisDetailLoaded(res) => match res {
                    Ok(detail) => self.analysis.active_run = Some(detail),
                    Err(e) => self.error_banner = Some(e),
                },
                AppEvent::AnalysisDeleted { run_id, res } => match res {
                    Ok(()) => {
                        if self
                            .analysis
                            .active_run
                            .as_ref()
                            .map(|r| r.id == run_id)
                            .unwrap_or(false)
                        {
                            self.analysis.active_run = None;
                        }
                        self.set_info("Deleted analysis run.");
                        self.refresh_analysis_and_recordings(ctx);
                    }
                    Err(e) => self.error_banner = Some(e),
                },
                AppEvent::MlAnomalyDone(res) => {
                    self.ml.busy = false;
                    match res {
                        Ok(r) => {
                            if let Some(ref saved) = r.saved_model {
                                self.set_info(format!(
                                    "Saved model '{}' ({}).",
                                    saved.name, saved.file_name
                                ));
                                self.ml.ae_save_name.clear();
                                self.refresh_analysis_and_recordings(ctx);
                            } else {
                                self.set_info(
                                    "Autoencoder trained! Enter a name below and click Save Model to persist it.",
                                );
                            }
                            self.ml.anomaly_result = Some(r);
                        }
                        Err(e) => self.error_banner = Some(e),
                    }
                }
                AppEvent::MlPendingModelSaved(res) => {
                    self.ml.busy = false;
                    match res {
                        Ok(saved) => {
                            let name = saved.name.clone();
                            let mid = saved.id.clone();
                            self.ml.post_train_save_name.clear();
                            if let Some(ref mut anom) = self.ml.anomaly_result {
                                anom.saved_model = Some(saved.clone());
                            }
                            self.ml.saved_models.retain(|m| m.id != mid);
                            self.ml.saved_models.insert(0, saved);
                            self.ml.verify_model_id = Some(mid);
                            self.ml.verify_model_name = name.clone();
                            self.ml.verify_result = None;
                            self.ml.sub_tab = MlSubTab::SavedModels;
                            self.set_info(format!(
                                "Saved model '{name}' with its settings! Ready for Anomaly Detection (Verify)."
                            ));
                            self.refresh_analysis_and_recordings(ctx);
                        }
                        Err(e) => self.error_banner = Some(e),
                    }
                }
                AppEvent::MlClassifyDone(res) => {
                    self.ml.busy = false;
                    match res {
                        Ok(r) => {
                            if let Some(ref saved) = r.saved_model {
                                self.set_info(format!(
                                    "Saved checkpoint '{}' ({}).",
                                    saved.name, saved.file_name
                                ));
                                self.ml.clf_save_name.clear();
                                self.refresh_analysis_and_recordings(ctx);
                            }
                            self.ml.clf_result = Some(r);
                        }
                        Err(e) => self.error_banner = Some(e),
                    }
                }
                AppEvent::MlSpectrogramDone(res) => {
                    self.ml.busy = false;
                    match res {
                        Ok(r) => self.ml.spec_result = Some(r),
                        Err(e) => self.error_banner = Some(e),
                    }
                }
                AppEvent::MlModelsLoaded(res) => {
                    if let Ok(list) = res {
                        self.ml.saved_models = list;
                    }
                }
                AppEvent::MlModelPredicted(res) => {
                    self.ml.busy = false;
                    match res {
                        Ok(resp) => {
                            let label = resp.model_name.clone();
                            if resp.kind == "autoencoder" {
                                match serde_json::from_value::<MLAnomalyResult>(resp.result) {
                                    Ok(r) => {
                                        self.ml.anomaly_result = Some(r);
                                        self.ml.sub_tab = MlSubTab::Anomaly;
                                        self.set_info(format!(
                                            "Ran saved checkpoint '{label}' (inference only)."
                                        ));
                                    }
                                    Err(e) => {
                                        self.error_banner =
                                            Some(format!("Invalid anomaly inference payload: {e}"))
                                    }
                                }
                            } else {
                                match serde_json::from_value::<MLClassifyResult>(resp.result) {
                                    Ok(r) => {
                                        self.ml.clf_result = Some(r);
                                        self.ml.sub_tab = MlSubTab::Classify;
                                        self.set_info(format!(
                                            "Ran saved checkpoint '{label}' (inference only)."
                                        ));
                                    }
                                    Err(e) => {
                                        self.error_banner = Some(format!(
                                            "Invalid classifier inference payload: {e}"
                                        ))
                                    }
                                }
                            }
                        }
                        Err(e) => self.error_banner = Some(e),
                    }
                }
                AppEvent::MlVerifyRecordingStopped { model_id, res } => {
                    self.live.busy = false;
                    match res {
                        Ok(rec) => {
                            self.live.status.recording = false;
                            self.live.last_recording = Some(rec.clone());
                            self.ml.busy = true;
                            self.ml.verify_status_msg = format!(
                                "Recorded {} frames ({:.1}s) — running vibration analysis & ML anomaly check…",
                                rec.frames, rec.elapsed
                            );
                            let rec_id = rec.id.clone();
                            self.spawn_bg(ctx, move |api, tx| {
                                let _ = tx.send(AppEvent::MlVerifyDone(
                                    api.verify_recording_with_model(&model_id, &rec_id),
                                ));
                            });
                        }
                        Err(e) => {
                            self.ml.busy = false;
                            self.ml.verify_status_msg.clear();
                            self.error_banner = Some(e);
                        }
                    }
                }
                AppEvent::MlVerifyUploadPickCancelled => {
                    self.ml.busy = false;
                    self.ml.verify_status_msg.clear();
                }
                AppEvent::MlVerifyDone(res) => {
                    self.ml.busy = false;
                    self.ml.verify_status_msg.clear();
                    match res {
                        Ok(resp) => {
                            let label = resp.model_name.clone();
                            let mag_used = resp.magnified_with_saved_settings;
                            match serde_json::from_value::<MLAnomalyResult>(resp.result) {
                                Ok(r) => {
                                    self.set_info(format!(
                                        "Anomaly check ({label}): {:.1}% Anomaly · {:.1}% Match",
                                        r.anomaly_pct, r.match_pct
                                    ));
                                    self.ml.verify_model_name = label;
                                    self.ml.verify_magnified_with_saved = mag_used;
                                    self.ml.verify_result = Some(r);
                                    self.refresh_analysis_and_recordings(ctx);
                                }
                                Err(e) => {
                                    self.error_banner = Some(format!(
                                        "Invalid anomaly verification payload: {e}"
                                    ));
                                }
                            }
                        }
                        Err(e) => self.error_banner = Some(e),
                    }
                }
                AppEvent::MlModelDeleted { model_id, res } => match res {
                    Ok(()) => {
                        self.ml.saved_models.retain(|m| m.id != model_id);
                        if self.ml.verify_model_id.as_deref() == Some(model_id.as_str()) {
                            self.ml.verify_model_id = None;
                            self.ml.verify_result = None;
                        }
                        self.set_info("Deleted saved checkpoint.");
                    }
                    Err(e) => self.error_banner = Some(e),
                },
                AppEvent::FileSaved(res) => match res {
                    Ok(p) => self.set_info(format!("Saved to {}", p.display())),
                    Err(e) => self.error_banner = Some(e),
                },
            }
        }
    }

    fn apply_incoming_status(&mut self, st: SessionStatus, bump_stream: bool, ctx: &Context) {
        if let Some(ref rec) = st.last_recording {
            self.live.last_recording = Some(rec.clone());
        }
        if self.pending_live_restore && st.revision == 0 && st.state == "idle" {
            self.pending_live_restore = false;
            self.live.last_synced_revision = st.revision;
            let saved_cfg = self.live.settings.clone();
            let payload =
                SettingsPayload::from_config(&saved_cfg, "Restored saved desktop settings");
            self.spawn_bg(ctx, move |api, tx| {
                let _ = tx.send(AppEvent::ActionStatus {
                    res: api.apply_settings(&payload),
                    bump_stream: false,
                    toast: None,
                });
            });
        } else if st.revision != self.live.last_synced_revision {
            self.pending_live_restore = false;
            self.live.settings = st.config.clone();
            if self.live.last_synced_revision == -1 {
                if let Some(ref src) = st.source {
                    self.live.source = src.clone();
                }
            }
            self.live.last_synced_revision = st.revision;
        }

        let active = st.state == "starting" || st.state == "running";
        if bump_stream {
            self.live.stream_gen += 1;
            self.live.original_stream.stop_stream();
            self.live.amplified_stream.stop_stream();
        }

        if active {
            let orig_url = format!(
                "{}/api/stream/original?session={}",
                self.api.base_url(),
                self.live.stream_gen
            );
            let amp_url = format!(
                "{}/api/stream/amplified?session={}",
                self.api.base_url(),
                self.live.stream_gen
            );
            self.live.original_stream.start(orig_url, ctx.clone());
            self.live.amplified_stream.start(amp_url, ctx.clone());
        } else {
            self.live.original_stream.stop_stream();
            self.live.amplified_stream.stop_stream();
            if st.frames == 0 {
                self.live.original_stream.clear_texture();
                self.live.amplified_stream.clear_texture();
            }
        }

        self.live.status = st;
    }

    fn sync_video_players(&mut self, job: &VideoJobStatus, ctx: &Context) {
        if job.completed_gains.is_empty() {
            return;
        }
        let base = format!(
            "{}/api/video-jobs/{}/files",
            self.api.base_url(),
            urlencoding::encode(&job.id)
        );
        let mut desired: Vec<(String, String, String, Option<u32>)> = Vec::new();
        if job.files.iter().any(|f| f == "crop_original.mp4") {
            let title = if job.settings.as_ref().map(|s| s.stabilize).unwrap_or(true) {
                "Stabilized original crop".to_string()
            } else {
                "Original crop".to_string()
            };
            desired.push((
                title,
                "crop_original.mp4".into(),
                format!("{base}/crop_original.mp4"),
                None,
            ));
        }

        let method = job
            .settings
            .as_ref()
            .map(|s| s.method.as_str())
            .unwrap_or("linear");
        let tag = match method {
            "riesz" => "Riesz",
            "phase" => "Phase",
            "pulse" => "Pulse rPPG",
            _ => "EVM",
        };
        for &gain in &job.completed_gains {
            let file = format!("evm_{gain}x.mp4");
            let eff_suffix = job
                .pulse_report
                .as_ref()
                .and_then(|pr| pr.effective_gains.get(&gain.to_string()))
                .filter(|&&eff| (eff - gain as f64).abs() > 0.05)
                .map(|eff| format!(" ({eff:.1}× eff)"))
                .unwrap_or_default();
            desired.push((
                format!("{tag} · {gain}×{eff_suffix}"),
                file.clone(),
                format!("{base}/{}", urlencoding::encode(&file)),
                Some(gain),
            ));
        }
        self.video.players.sync_clips(&job.id, &desired, ctx);
    }

    fn sync_ml_defaults(&mut self, list: &[AnalysisSummary]) {
        if list.is_empty() {
            return;
        }
        let valid_ids: HashSet<&str> = list.iter().map(|r| r.id.as_str()).collect();
        self.ml.baseline_ids.retain(|id| valid_ids.contains(id.as_str()));
        if self.ml.baseline_ids.is_empty() {
            if let Some(last) = list.last() {
                self.ml.baseline_ids.insert(last.id.clone());
            }
        }
        if self.ml.test_run_id.is_empty() || !valid_ids.contains(self.ml.test_run_id.as_str()) {
            self.ml.test_run_id = list[0].id.clone();
        }
        if !self.ml.predict_run_initialized
            || (!self.ml.predict_run_id.is_empty()
                && !valid_ids.contains(self.ml.predict_run_id.as_str()))
        {
            self.ml.predict_run_id = list[0].id.clone();
            self.ml.predict_run_initialized = true;
        }
        if self.ml.spec_run_id.is_empty() || !valid_ids.contains(self.ml.spec_run_id.as_str()) {
            self.ml.spec_run_id = list[0].id.clone();
        }
        if self.ml.infer_run_id.is_empty() || !valid_ids.contains(self.ml.infer_run_id.as_str()) {
            self.ml.infer_run_id = list[0].id.clone();
        }
        for r in list {
            self.ml.run_labels.entry(r.id.clone()).or_insert_with(|| {
                if let Some(rpm) = r.rpm {
                    format!("{} {} RPM", r.part, rpm.round() as i64)
                } else {
                    r.part.clone()
                }
            });
        }
    }

    fn render_top_bar(&mut self, ctx: &Context) {
        egui::TopBottomPanel::top("top_nav_bar")
            .exact_height(56.0)
            .frame(
                Frame::new()
                    .fill(BG_SIDEBAR)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .inner_margin(Margin::symmetric(16, 8)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    // Brand monogram
                    Frame::new()
                        .fill(BG_SELECTED)
                        .stroke(Stroke::new(1.0, ACCENT))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(8, 4))
                        .show(ui, |ui| {
                            ui.label(RichText::new("VM").size(13.0).strong().color(ACCENT_SOLID));
                        });
                    ui.add_space(4.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 0.0;
                        ui.label(RichText::new("VideoMag").size(14.5).strong().color(TEXT_PRIMARY));
                        ui.label(RichText::new("Native Lab").size(10.0).color(TEXT_MUTED));
                    });

                    ui.add_space(12.0);

                    // Workspace switcher pills
                    Frame::new()
                        .fill(BG_WELL)
                        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(9))
                        .inner_margin(Margin::same(3))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                let live_label = if self.live.status.recording {
                                    "• Live Camera (REC)"
                                } else if self.live.status.state == "running" {
                                    "• Live Camera"
                                } else {
                                    "Live Camera"
                                };
                                let video_label = if let Some(ref j) = self.video.job {
                                    if matches!(
                                        j.state.as_str(),
                                        "uploading" | "queued" | "preparing" | "magnifying"
                                    ) {
                                        format!("Process Video ({:.0}%)", j.progress)
                                    } else {
                                        "Process Video".into()
                                    }
                                } else {
                                    "Process Video".into()
                                };

                                for (tab, label) in [
                                    (WorkspaceTab::Live, live_label.to_string()),
                                    (WorkspaceTab::Video, video_label),
                                    (WorkspaceTab::Analysis, "Vibration Analysis".into()),
                                    (WorkspaceTab::Ml, "ML Diagnostics".into()),
                                ] {
                                    let selected = self.tab == tab;
                                    if segmented_option(ui, &label, selected, true, None).clicked() {
                                        if self.tab != tab {
                                            crate::charts::clear_interactive_plot_zones(ctx);
                                        }
                                        self.tab = tab;
                                        if matches!(tab, WorkspaceTab::Analysis | WorkspaceTab::Ml) {
                                            self.refresh_analysis_and_recordings(ctx);
                                        }
                                    }
                                }
                            });
                        });

                    // Right-aligned live status badges
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if self.backend_online {
                            let dev = if self.live.status.device.is_empty() {
                                "CPU".to_string()
                            } else {
                                self.live.status.device.to_uppercase()
                            };
                            pill_badge(
                                ui,
                                &format!("• Connected · {dev}"),
                                SUCCESS,
                                SUCCESS_BG,
                                SUCCESS_BORDER,
                            );
                        } else {
                            pill_badge(
                                ui,
                                "○ Backend Offline",
                                DANGER,
                                DANGER_BG,
                                DANGER_BORDER,
                            );
                        }

                        if self.live.status.state == "running" {
                            pill_badge(
                                ui,
                                &format!("{:.1} FPS", self.live.status.fps),
                                ACCENT_SOLID,
                                BG_SELECTED,
                                ACCENT,
                            );
                        }
                    });
                });
            });
    }
}

impl eframe::App for VideoMagApp {
    fn update(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        // 1. Drain background events
        self.process_events(ctx);

        // 2. Periodic status poll (every 750ms)
        if self.last_status_poll.elapsed() >= Duration::from_millis(750) {
            self.poll_status(ctx);
        }

        // 3. Periodic video job poll when active
        if let Some(ref job) = self.video.job {
            let active = matches!(
                job.state.as_str(),
                "uploading" | "queued" | "preparing" | "magnifying"
            );
            if active && self.video.last_job_poll.elapsed() >= Duration::from_millis(900) {
                let id = job.id.clone();
                self.poll_video_job(&id, ctx);
            }
        }

        // 4. Advance GStreamer video players
        self.video.players.tick(ctx);

        // 5. Auto-expire info toast after 5s
        if let Some((_, ts)) = &self.info_banner {
            if ts.elapsed() >= Duration::from_secs(5) {
                self.info_banner = None;
            }
        }

        // 6. Global keyboard shortcuts
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.live.fullscreen = LiveFullscreen::None;
            self.video.fullscreen_clip = None;
        }
        if self.tab == WorkspaceTab::Video
            && !self.video.players.clips.is_empty()
            && !ctx.wants_keyboard_input()
            && ctx.input(|i| i.key_pressed(egui::Key::Space))
        {
            let next = !self.video.players.playing;
            self.video.players.set_playing(next);
        }

        // 7. Fullscreen takeover modes (Live or Comparison clip)
        if self.tab == WorkspaceTab::Live && self.live.fullscreen != LiveFullscreen::None {
            views::live::render_fullscreen(self, ctx);
            ctx.request_repaint_after(Duration::from_millis(200));
            return;
        }
        if self.tab == WorkspaceTab::Video && self.video.fullscreen_clip.is_some() {
            views::video::render_fullscreen(self, ctx);
            ctx.request_repaint_after(Duration::from_millis(50));
            return;
        }

        // 8. Standard Studio Chrome
        self.render_top_bar(ctx);

        // Global notification strip
        if self.error_banner.is_some() || self.info_banner.is_some() {
            egui::TopBottomPanel::top("notification_strip")
                .frame(Frame::new().fill(BG_APP).inner_margin(Margin::symmetric(16, 6)))
                .show(ctx, |ui| {
                    if let Some(err) = self.error_banner.clone() {
                        if banner_box(ui, &err, DANGER, DANGER_BG, DANGER_BORDER, true) {
                            self.error_banner = None;
                        }
                    }
                    if let Some((info, _)) = self.info_banner.clone() {
                        if banner_box(ui, &info, SUCCESS, SUCCESS_BG, SUCCESS_BORDER, true) {
                            self.info_banner = None;
                        }
                    }
                });
        }

        // 9. Active Workspace View
        match self.tab {
            WorkspaceTab::Live => views::live::render(self, ctx),
            WorkspaceTab::Video => views::video::render(self, ctx),
            WorkspaceTab::Analysis => views::analysis::render(self, ctx),
            WorkspaceTab::Ml => views::ml::render(self, ctx),
        }

        // 10. Auto-save persistent settings periodically when changed
        self.persist_prefs_if_changed(false);

        // Ensure smooth background polling cadence even when idle
        ctx.request_repaint_after(Duration::from_millis(350));
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.persist_prefs_if_changed(true);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistedPrefs {
    #[serde(default = "default_tab")]
    pub tab: WorkspaceTab,
    #[serde(default = "default_ml_sub_tab")]
    pub ml_sub_tab: MlSubTab,
    #[serde(default = "default_phone_src")]
    pub live_source: String,
    #[serde(default)]
    pub live_serial: String,
    #[serde(default)]
    pub live_camera_id: String,
    #[serde(default = "default_cam_size")]
    pub live_camera_size: String,
    #[serde(default)]
    pub live_camera_torch: bool,
    #[serde(default = "default_rec_mode")]
    pub live_recording_mode: String,
    #[serde(default)]
    pub live_settings: LiveConfig,
    #[serde(default)]
    pub live_sweep: SweepForm,
    #[serde(default = "default_vid_low")]
    pub video_low_hz: f64,
    #[serde(default = "default_vid_high")]
    pub video_high_hz: f64,
    #[serde(default)]
    pub video_settings: VideoSettings,
    #[serde(default = "default_analysis_src")]
    pub analysis_source_mode: AnalysisSourceMode,
    #[serde(default = "default_part")]
    pub analysis_part: String,
    #[serde(default)]
    pub analysis_rpm_text: String,
    #[serde(default)]
    pub analysis_label: String,
    #[serde(default)]
    pub analysis_capture_fps_text: String,
    #[serde(default)]
    pub analysis_start_s_text: String,
    #[serde(default)]
    pub analysis_end_s_text: String,
    #[serde(default = "default_ae_epochs")]
    pub ml_ae_epochs: u32,
    #[serde(default = "default_thresh_pct")]
    pub ml_threshold_pct: f64,
    #[serde(default = "default_clf_epochs")]
    pub ml_clf_epochs: u32,
    #[serde(default = "default_spec_k")]
    pub ml_spec_clusters: u32,
    #[serde(default)]
    pub ml_run_labels: HashMap<String, String>,
}

fn default_tab() -> WorkspaceTab {
    WorkspaceTab::Live
}
fn default_ml_sub_tab() -> MlSubTab {
    MlSubTab::Anomaly
}
fn default_phone_src() -> String {
    "phone".into()
}
fn default_cam_size() -> String {
    "1280x720".into()
}
fn default_rec_mode() -> String {
    "original".into()
}
fn default_vid_low() -> f64 {
    0.7
}
fn default_vid_high() -> f64 {
    3.0
}
fn default_analysis_src() -> AnalysisSourceMode {
    AnalysisSourceMode::Recording
}
fn default_part() -> String {
    "Motor Housing".into()
}
fn default_ae_epochs() -> u32 {
    80
}
fn default_thresh_pct() -> f64 {
    95.0
}
fn default_clf_epochs() -> u32 {
    120
}
fn default_spec_k() -> u32 {
    3
}

fn prefs_path() -> PathBuf {
    let local = PathBuf::from(".runtime/rust_ui_prefs.json");
    if local.parent().map(|p| p.exists()).unwrap_or(false) {
        local
    } else {
        std::env::temp_dir().join("videomag_ui_prefs.json")
    }
}

fn load_prefs(path: &std::path::Path) -> Option<PersistedPrefs> {
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn save_prefs(path: &std::path::Path, prefs: &PersistedPrefs) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(prefs) {
        let _ = std::fs::write(path, json);
    }
}

fn saved_job_path() -> PathBuf {
    let local = PathBuf::from(".runtime/rust_ui_job.txt");
    if local.parent().map(|p| p.exists()).unwrap_or(false) {
        local
    } else {
        std::env::temp_dir().join("videomag_last_job.txt")
    }
}

fn load_saved_job_id() -> Option<String> {
    let s = std::fs::read_to_string(saved_job_path()).ok()?;
    let trimmed = s.trim();
    if trimmed.len() == 32 && trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
        Some(trimmed.to_string())
    } else {
        None
    }
}

fn save_job_id(id: &str) {
    let _ = std::fs::write(saved_job_path(), id);
}

fn clear_saved_job_id() {
    let _ = std::fs::remove_file(saved_job_path());
}

#[cfg(test)]
mod ui_smoke_tests {
    use super::*;

    fn dummy_app() -> VideoMagApp {
        let (tx, rx) = mpsc::channel();
        let mut app = VideoMagApp {
            api: ApiClient::new("http://127.0.0.1:1"),
            tab: WorkspaceTab::Live,
            backend_online: true,
            error_banner: Some("Sample error banner text that wraps cleanly".into()),
            info_banner: Some(("Sample info toast".into(), Instant::now())),
            tx,
            rx,
            last_status_poll: Instant::now(),
            status_poll_inflight: true,
            last_prefs_save: Instant::now(),
            last_prefs_json: String::new(),
            pending_live_restore: false,
            live: LiveState::default(),
            video: VideoState::default(),
            analysis: AnalysisState::default(),
            ml: MlState::default(),
        };
        app.live.status.state = "running".into();
        app.live.status.fps = 29.8;
        app.live.status.frames = 120;
        app.live.status.device = "cuda".into();
        app.live.status.pulse = Some(LivePulseStatus {
            status: "good".into(),
            chosen_method: Some("pos".into()),
            quality: 0.86,
            effective_gain: 18.0,
            estimated_bpm: Some(72.0),
            peak_hz: Some(1.2),
            scores: PulseScores::default(),
            used_roi: true,
            warnings: vec![],
        });
        app.analysis.runs = vec![
            AnalysisSummary {
                id: "aaa11111bbbb2222".into(),
                label: "Motor Housing 1200 RPM".into(),
                part: "Motor Housing".into(),
                rpm: Some(1200.0),
                metrics: AnalysisMetrics {
                    frames: 180,
                    duration_s: 6.0,
                    fs_hz: 30.0,
                    rms_total_px: 0.25,
                    peak_hz: Some(20.0),
                    ..Default::default()
                },
                ..Default::default()
            },
            AnalysisSummary {
                id: "ccc33333dddd4444".into(),
                label: "Motor Housing 2500 RPM".into(),
                part: "Motor Housing".into(),
                rpm: Some(2500.0),
                metrics: AnalysisMetrics {
                    frames: 180,
                    duration_s: 6.0,
                    fs_hz: 30.0,
                    rms_total_px: 0.82,
                    peak_hz: Some(41.7),
                    ..Default::default()
                },
                ..Default::default()
            },
        ];
        app.sync_ml_defaults(&app.analysis.runs.clone());
        app
    }

    fn populated_analysis_detail() -> AnalysisDetail {
        AnalysisDetail {
            id: "aaa11111bbbb2222".into(),
            label: "Motor Housing 2500 RPM — Fevibond Imbalance Baseline Run".into(),
            part: "Motor Housing".into(),
            rpm: Some(2500.0),
            expected_1x_hz: Some(41.67),
            source_name: "motor_slowmo_240fps_high_rpm_reflector_capture.mp4".into(),
            metrics: AnalysisMetrics {
                frames: 480,
                duration_s: 2.0,
                fs_hz: 240.0,
                freq_resolution_hz: 0.5,
                rms_total_px: 0.4123,
                rms_x_px: 0.2911,
                rms_y_px: 0.2921,
                peak_hz: Some(41.67),
                peak_rpm_equiv: Some(2500.0),
                peak_amp_px: 0.5812,
                ..Default::default()
            },
            peaks: vec![
                SpectralPeak {
                    frequency_hz: 41.67,
                    rpm_equiv: 2500.0,
                    amp_total_px: 0.5812,
                    amp_x_px: 0.4101,
                    amp_y_px: 0.4118,
                },
                SpectralPeak {
                    frequency_hz: 83.33,
                    rpm_equiv: 5000.0,
                    amp_total_px: 0.1422,
                    amp_x_px: 0.0981,
                    amp_y_px: 0.1029,
                },
            ],
            warnings: vec![],
            spectrum_preview: SpectrumPreview {
                f: vec![0.0, 20.0, 41.67, 60.0, 83.33, 100.0],
                total: vec![0.01, 0.04, 0.58, 0.03, 0.14, 0.02],
                ax: vec![0.01, 0.02, 0.41, 0.02, 0.10, 0.01],
                ay: vec![0.01, 0.03, 0.41, 0.02, 0.10, 0.01],
            },
            trace_preview: TracePreview {
                t: (0..40).map(|i| i as f64 * 0.01).collect(),
                x: (0..40).map(|i| (i as f64 * 0.5).cos() * 0.4).collect(),
                y: (0..40).map(|i| (i as f64 * 0.5).sin() * 0.4).collect(),
            },
            trajectory_preview: (0..40)
                .map(|i| {
                    let a = i as f64 * 0.5;
                    [a.cos() * 0.4, a.sin() * 0.4]
                })
                .collect(),
        }
    }

    #[test]
    fn no_tab_overflows_viewport_horizontally_with_populated_analysis_and_ml() {
        for (w, h) in [(1460.0_f32, 920.0_f32), (1024.0_f32, 680.0_f32)] {
            let ctx = Context::default();
            apply_theme(&ctx);
            let mut app = dummy_app();
            app.analysis.active_run = Some(populated_analysis_detail());
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(w, h),
                )),
                ..Default::default()
            };

            let assert_no_overflow = |ctx: &Context, app: &mut VideoMagApp, label: &str| {
                let mut last_out = None;
                for _ in 0..2 {
                    last_out = Some(ctx.run(raw.clone(), |ctx| {
                        app.render_top_bar(ctx);
                        match app.tab {
                            WorkspaceTab::Live => views::live::render(app, ctx),
                            WorkspaceTab::Video => views::video::render(app, ctx),
                            WorkspaceTab::Analysis => views::analysis::render(app, ctx),
                            WorkspaceTab::Ml => views::ml::render(app, ctx),
                        }
                    }));
                }
                let out = last_out.unwrap();
                let mut max_x = 0.0_f32;
                let mut worst_desc = String::new();
                for cs in &out.shapes {
                    let bb = cs.shape.visual_bounding_rect();
                    if bb.is_finite() && bb.right() > max_x {
                        max_x = bb.right();
                        worst_desc = format!("bb={bb:?} clip={:?}", cs.clip_rect);
                    }
                }
                assert!(
                    max_x <= w + 4.0,
                    "{label} at {w}x{h} laid out content beyond viewport right edge: max_x = {max_x:.1} > {w:.1} ({worst_desc})"
                );
            };

            for tab in [
                WorkspaceTab::Live,
                WorkspaceTab::Video,
                WorkspaceTab::Analysis,
            ] {
                app.tab = tab;
                assert_no_overflow(&ctx, &mut app, &format!("{tab:?}"));
            }

            // Also verify Analysis in Upload mode with a very long filename
            app.tab = WorkspaceTab::Analysis;
            app.analysis.source_mode = AnalysisSourceMode::Upload;
            app.analysis.upload_meta = Some(UploadMeta {
                id: "upl12345".into(),
                filename: "20261210_191737_motor_max_rpm_fevibond_imbalance_slowmo_240fps_clip.mp4"
                    .into(),
                fps: 240.0,
                frames: 2009,
                width: 1920,
                height: 1080,
            });
            assert_no_overflow(&ctx, &mut app, "Analysis(Upload long filename)");

            // Verify all 4 ML sub-tabs
            app.tab = WorkspaceTab::Ml;
            for sub in [
                MlSubTab::Anomaly,
                MlSubTab::Classify,
                MlSubTab::Spectrogram,
                MlSubTab::SavedModels,
            ] {
                app.ml.sub_tab = sub;
                assert_no_overflow(&ctx, &mut app, &format!("Ml({sub:?})"));
            }
        }
    }

    #[test]
    fn headless_renders_all_tabs_at_default_and_min_window_sizes() {
        for (w, h) in [(1460.0_f32, 920.0_f32), (1024.0_f32, 680.0_f32)] {
            let ctx = Context::default();
            apply_theme(&ctx);
            let mut app = dummy_app();
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(w, h),
                )),
                ..Default::default()
            };

            for tab in [
                WorkspaceTab::Live,
                WorkspaceTab::Video,
                WorkspaceTab::Analysis,
                WorkspaceTab::Ml,
            ] {
                app.tab = tab;
                let out = ctx.run(raw.clone(), |ctx| {
                    app.render_top_bar(ctx);
                    match app.tab {
                        WorkspaceTab::Live => views::live::render(&mut app, ctx),
                        WorkspaceTab::Video => views::video::render(&mut app, ctx),
                        WorkspaceTab::Analysis => views::analysis::render(&mut app, ctx),
                        WorkspaceTab::Ml => views::ml::render(&mut app, ctx),
                    }
                });
                assert!(
                    !out.shapes.is_empty(),
                    "Expected rendered shapes for tab {:?} at {}x{}",
                    tab,
                    w,
                    h
                );
            }

            // Exercise all 4 ML sub-tabs too (including Saved Models with .npz checkpoints & inference-only payloads)
            app.tab = WorkspaceTab::Ml;
            app.ml.saved_models = vec![
                SavedModelSummary {
                    id: "8f98a36f143f".into(),
                    name: "Mendeley Rotor Speed Classifier (1000/2000/3000 RPM)".into(),
                    kind: "classifier".into(),
                    format: "npz".into(),
                    file_name: "8f98a36f143f.npz".into(),
                    file_size_bytes: 4260,
                    architecture: "Softmax MLP (14 → 16 → 3)".into(),
                    backend: "NumPy CPU (MLP)".into(),
                    created_at: 1796795251.2,
                    window_s: 0.45,
                    classes: vec!["1000 RPM".into(), "2000 RPM".into(), "3000 RPM".into()],
                    threshold: None,
                    test_accuracy_pct: Some(100.0),
                    macro_f1_pct: Some(100.0),
                    pipeline_config: None,
                },
                SavedModelSummary {
                    id: "7a64033a6a1e".into(),
                    name: "Mendeley Nominal 3000 RPM Unb1 Autoencoder".into(),
                    kind: "autoencoder".into(),
                    format: "npz".into(),
                    file_name: "7a64033a6a1e.npz".into(),
                    file_size_bytes: 6086,
                    architecture: "Autoencoder (14 → 8 → 3 → 8 → 14)".into(),
                    backend: "NumPy CPU (Autoencoder)".into(),
                    created_at: 1796795250.42,
                    window_s: 0.45,
                    classes: vec![],
                    threshold: Some(0.3524),
                    test_accuracy_pct: None,
                    macro_f1_pct: None,
                    pipeline_config: Some(serde_json::json!({
                        "target_roi": [0.2, 0.2, 0.6, 0.6],
                        "baseline_peak_hz": 41.89
                    })),
                },
            ];
            app.ml.verify_model_id = Some("7a64033a6a1e".into());
            app.ml.anomaly_result = Some(MLAnomalyResult {
                backend: "NumPy CPU · 7a64033a6a1e.npz".into(),
                architecture: "Autoencoder (14 → 8 → 3 → 8 → 14)".into(),
                test_label: "Rotor · 2000 RPM · Unb2".into(),
                baseline_windows: 9,
                test_windows: 9,
                threshold: 0.3524,
                baseline_mean_score: 0.001,
                test_mean_score: 38.5895,
                anomaly_pct: 100.0,
                match_pct: 0.0,
                baseline_peak_hz: Some(41.89),
                test_peak_hz: Some(28.66),
                trained_token: Some("tok123".into()),
                verdict: "anomaly_detected".into(),
                loss_curve: vec![], // Inference-only returns empty loss_curve
                timeline: vec![AnomalyTimelinePoint {
                    time_s: 0.25,
                    score: 38.5,
                    is_anomaly: true,
                }],
                pca: PcaProjection {
                    explained_var_pct: vec![92.1, 5.4],
                    baseline: vec![[-1.2, 0.1]],
                    test: vec![PcaTestPoint(4.8, -0.2, true, 0.25)],
                },
                top_features: vec![FeatureContribution {
                    feature: "p2p_y".into(),
                    label: "Peak-to-Peak Y".into(),
                    recon_error: 112.4,
                    mean_z_shift: 10.6,
                }],
                saved_model: None,
            });
            app.ml.clf_result = Some(MLClassifyResult {
                backend: "NumPy CPU · 8f98a36f143f.npz".into(),
                architecture: "Softmax MLP (14 → 16 → 3)".into(),
                split_method: "Loaded saved checkpoint (inference only)".into(),
                classes: vec!["1000 RPM".into(), "2000 RPM".into(), "3000 RPM".into()],
                train_windows: 0,
                test_windows: 9,
                train_accuracy_pct: 100.0,
                test_accuracy_pct: 100.0,
                macro_f1_pct: 100.0,
                confusion_matrix: vec![], // Inference-only returns empty confusion_matrix
                per_class: vec![],
                loss_curve: vec![],
                feature_importance: vec![FeatureImportanceItem {
                    feature: "peak_hz".into(),
                    label: "Dominant Freq (Hz)".into(),
                    importance: 0.0527,
                    importance_pct: 100.0,
                }],
                prediction: Some(ClassPrediction {
                    run_id: "aaa11111bbbb2222".into(),
                    run_label: "Rotor · 2000 RPM · Unb2".into(),
                    predicted_class: "2000 RPM".into(),
                    confidence_pct: 99.8,
                    timeline: vec![ClassTimelinePoint {
                        time_s: 0.25,
                        predicted: "2000 RPM".into(),
                        probs: HashMap::from([
                            ("1000 RPM".into(), 0.001),
                            ("2000 RPM".into(), 0.998),
                            ("3000 RPM".into(), 0.001),
                        ]),
                    }],
                }),
                saved_model: None,
            });
            for sub in [
                MlSubTab::Anomaly,
                MlSubTab::Classify,
                MlSubTab::Spectrogram,
                MlSubTab::SavedModels,
            ] {
                app.ml.sub_tab = sub;
                let out = ctx.run(raw.clone(), |ctx| {
                    app.render_top_bar(ctx);
                    views::ml::render(&mut app, ctx);
                });
                assert!(!out.shapes.is_empty());
            }
        }
    }

    #[test]
    fn sync_ml_defaults_preserves_explicit_holdout_only_selection() {
        let mut app = dummy_app();
        let runs = app.analysis.runs.clone();
        assert_eq!(app.ml.predict_run_id, runs[0].id);

        // User explicitly chooses "None (evaluate holdout only)" before training
        app.ml.predict_run_id.clear();
        assert!(app.ml.clf_result.is_none());

        // Subsequent refreshes must preserve the empty holdout-only choice
        app.sync_ml_defaults(&runs);
        assert!(
            app.ml.predict_run_id.is_empty(),
            "Expected holdout-only selection to persist across refreshes, got {:?}",
            app.ml.predict_run_id
        );

        // Selecting a run that later gets deleted should fall back to the first available run
        app.ml.predict_run_id = runs[1].id.clone();
        app.sync_ml_defaults(&runs[..1]);
        assert_eq!(app.ml.predict_run_id, runs[0].id);
    }

    #[test]
    fn persisted_prefs_round_trips_all_app_settings() {
        let mut app = dummy_app();
        app.tab = WorkspaceTab::Video;
        app.ml.sub_tab = MlSubTab::SavedModels;
        app.live.source = "demo".into();
        app.live.camera_torch = true;
        app.live.settings.device = "cuda".into();
        app.live.settings.method = "riesz".into();
        app.live.settings.mode = "motion".into();
        app.live.settings.fps = 60;
        app.live.settings.low = 12.0;
        app.live.settings.high = 68.0;
        app.live.settings.gain = 18.0;
        app.video.low_hz = 10.0;
        app.video.high_hz = 55.0;
        app.video.settings.device = "cuda".into();
        app.video.settings.method = "riesz".into();
        app.video.settings.gains = vec![15];
        app.video.settings.stabilize = false;
        app.analysis.part = "Motor Shaft".into();
        app.analysis.rpm_text = "2513".into();
        app.analysis.capture_fps_text = "240".into();
        app.ml.ae_epochs = 120;
        app.ml.threshold_pct = 97.5;
        app.ml.run_labels.insert("run_a".into(), "Max RPM".into());

        let tmp = std::env::temp_dir().join("videomag_test_prefs_roundtrip.json");
        let prefs = app.capture_prefs();
        save_prefs(&tmp, &prefs);
        let loaded = load_prefs(&tmp).expect("load persisted prefs");
        let _ = std::fs::remove_file(&tmp);

        let mut restored = dummy_app();
        restored.apply_prefs(loaded);
        assert_eq!(restored.tab, WorkspaceTab::Video);
        assert_eq!(restored.ml.sub_tab, MlSubTab::SavedModels);
        assert_eq!(restored.live.source, "demo");
        assert!(restored.live.camera_torch);
        assert_eq!(restored.live.settings.device, "cuda");
        assert_eq!(restored.live.settings.method, "riesz");
        assert_eq!(restored.live.settings.fps, 60);
        assert_eq!(restored.video.low_hz, 10.0);
        assert_eq!(restored.video.high_hz, 55.0);
        assert_eq!(restored.video.settings.device, "cuda");
        assert_eq!(restored.video.settings.method, "riesz");
        assert_eq!(restored.video.settings.gains, vec![15]);
        assert!(!restored.video.settings.stabilize);
        assert_eq!(restored.analysis.part, "Motor Shaft");
        assert_eq!(restored.analysis.rpm_text, "2513");
        assert_eq!(restored.analysis.capture_fps_text, "240");
        assert_eq!(restored.ml.ae_epochs, 120);
        assert_eq!(restored.ml.run_labels.get("run_a").map(|s| s.as_str()), Some("Max RPM"));
    }
}
