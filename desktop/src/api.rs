use crate::models::*;
use reqwest::blocking::Client;
use serde::de::DeserializeOwned;
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Clone)]
pub struct ApiClient {
    base_url: String,
    http: Client,
    long_http: Client,
}

impl ApiClient {
    pub fn new(base_url: impl Into<String>) -> Self {
        let http = Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(12))
            .build()
            .expect("HTTP client init");
        let long_http = Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(600))
            .build()
            .expect("Long HTTP client init");
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            http,
            long_http,
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn url(&self, path: &str) -> String {
        format!("{}{}", self.base_url, path)
    }

    fn parse_response<T: DeserializeOwned>(resp: reqwest::blocking::Response) -> Result<T, String> {
        let status = resp.status();
        let text = resp.text().unwrap_or_default();
        if !status.is_success() {
            return Err(format_http_error(status.as_u16(), &text));
        }
        serde_json::from_str(&text).map_err(|e| format!("Invalid backend JSON: {e}"))
    }

    fn get_json<T: DeserializeOwned>(&self, path: &str) -> Result<T, String> {
        let resp = self
            .http
            .get(self.url(path))
            .send()
            .map_err(|e| format!("Backend unavailable: {e}"))?;
        Self::parse_response(resp)
    }

    fn post_json<B: Serialize, T: DeserializeOwned>(
        &self,
        path: &str,
        body: Option<&B>,
        long: bool,
    ) -> Result<T, String> {
        let client = if long { &self.long_http } else { &self.http };
        let req = client.post(self.url(path));
        let req = match body {
            Some(b) => req.json(b),
            None => req,
        };
        let resp = req
            .send()
            .map_err(|e| format!("Backend request failed: {e}"))?;
        Self::parse_response(resp)
    }

    fn put_json<B: Serialize, T: DeserializeOwned>(
        &self,
        path: &str,
        body: &B,
    ) -> Result<T, String> {
        let resp = self
            .http
            .put(self.url(path))
            .json(body)
            .send()
            .map_err(|e| format!("Backend request failed: {e}"))?;
        Self::parse_response(resp)
    }

    fn delete_json(&self, path: &str) -> Result<(), String> {
        let resp = self
            .http
            .delete(self.url(path))
            .send()
            .map_err(|e| format!("Backend request failed: {e}"))?;
        let _: serde_json::Value = Self::parse_response(resp)?;
        Ok(())
    }

    // ---- Live Camera & Session ----

    pub fn get_status(&self) -> Result<SessionStatus, String> {
        self.get_json("/api/status")
    }

    pub fn get_devices(&self) -> Result<DeviceInventory, String> {
        self.get_json("/api/devices")
    }

    pub fn get_cameras(&self, serial: &str) -> Result<CamerasResponse, String> {
        let q = urlencoding::encode(serial);
        self.get_json(&format!("/api/cameras?serial={q}"))
    }

    pub fn apply_settings(&self, payload: &SettingsPayload) -> Result<SessionStatus, String> {
        self.put_json("/api/settings", payload)
    }

    pub fn reset_settings(&self) -> Result<SessionStatus, String> {
        #[derive(Serialize)]
        struct ResetBody {
            actor: &'static str,
            reason: &'static str,
        }
        self.post_json(
            "/api/settings/reset",
            Some(&ResetBody {
                actor: "user",
                reason: "Manual reset",
            }),
            false,
        )
    }

    pub fn update_rois(&self, payload: &RoiUpdatePayload) -> Result<SessionStatus, String> {
        self.put_json("/api/rois", payload)
    }

    pub fn start_capture(&self, payload: &StartCapturePayload) -> Result<SessionStatus, String> {
        self.post_json("/api/start", Some(payload), false)
    }

    pub fn stop_capture(&self) -> Result<SessionStatus, String> {
        self.post_json::<serde_json::Value, _>("/api/stop", None, false)
    }

    pub fn start_recording(&self, mode: &str) -> Result<SessionStatus, String> {
        #[derive(Serialize)]
        struct RecStart<'a> {
            mode: &'a str,
        }
        self.post_json("/api/recording/start", Some(&RecStart { mode }), false)
    }

    pub fn stop_recording(&self) -> Result<RecordingInfo, String> {
        self.post_json::<serde_json::Value, _>("/api/recording/stop", None, true)
    }

    pub fn list_recordings(&self) -> Result<Vec<RecordingInfo>, String> {
        let list: RecordingsList = self.get_json("/api/recordings")?;
        Ok(list.recordings)
    }

    pub fn start_sweep(&self, payload: &SweepStartPayload) -> Result<SessionStatus, String> {
        let _: serde_json::Value = self.post_json("/api/sweep/start", Some(payload), false)?;
        self.get_status()
    }

    pub fn stop_sweep(&self) -> Result<SessionStatus, String> {
        let _: serde_json::Value =
            self.post_json::<serde_json::Value, _>("/api/sweep/stop", None, false)?;
        self.get_status()
    }

    // ---- Process a Video ----

    pub fn upload_video_job(
        &self,
        file_path: &Path,
        points: &[[f64; 2]],
        low: f64,
        high: f64,
        settings: &VideoSettings,
    ) -> Result<VideoJobStatus, String> {
        let filename = file_path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| "Invalid filename".to_string())?;
        let points_json =
            serde_json::to_string(points).map_err(|e| format!("Serialize points: {e}"))?;
        let settings_json =
            serde_json::to_string(settings).map_err(|e| format!("Serialize settings: {e}"))?;
        let url = format!(
            "{}/api/video-jobs?filename={}&points={}&low={}&high={}&settings={}",
            self.base_url,
            urlencoding::encode(filename),
            urlencoding::encode(&points_json),
            low,
            high,
            urlencoding::encode(&settings_json),
        );
        let file = fs::File::open(file_path)
            .map_err(|e| format!("Could not open video file {}: {e}", file_path.display()))?;
        let resp = self
            .long_http
            .post(url)
            .header("Content-Type", "application/octet-stream")
            .body(reqwest::blocking::Body::new(file))
            .send()
            .map_err(|e| format!("Video upload failed: {e}"))?;
        Self::parse_response(resp)
    }

    pub fn get_video_job(&self, job_id: &str) -> Result<VideoJobStatus, String> {
        self.get_json(&format!("/api/video-jobs/{}", urlencoding::encode(job_id)))
    }

    pub fn delete_video_job(&self, job_id: &str) -> Result<(), String> {
        self.delete_json(&format!("/api/video-jobs/{}", urlencoding::encode(job_id)))
    }

    // ---- Method B Vibration Analysis ----

    pub fn upload_analysis_video(&self, file_path: &Path) -> Result<UploadMeta, String> {
        let filename = file_path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| "Invalid filename".to_string())?;
        let url = format!(
            "{}/api/analyses/upload?filename={}",
            self.base_url,
            urlencoding::encode(filename)
        );
        let file = fs::File::open(file_path)
            .map_err(|e| format!("Could not open video file {}: {e}", file_path.display()))?;
        let resp = self
            .long_http
            .post(url)
            .header("Content-Type", "application/octet-stream")
            .body(reqwest::blocking::Body::new(file))
            .send()
            .map_err(|e| format!("Upload failed: {e}"))?;
        Self::parse_response(resp)
    }

    pub fn import_video_job_to_analysis(
        &self,
        job_id: &str,
        filename: &str,
        gain: Option<u32>,
    ) -> Result<UploadMeta, String> {
        self.post_json(
            "/api/analyses/from-video-job",
            Some(&FromVideoJobPayload {
                job_id: job_id.to_string(),
                filename: filename.to_string(),
                gain,
            }),
            true,
        )
    }

    pub fn fetch_jpeg_bytes(&self, path: &str) -> Result<Vec<u8>, String> {
        let resp = self
            .http
            .get(self.url(path))
            .send()
            .map_err(|e| format!("Preview fetch failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("Preview unavailable (HTTP {})", resp.status().as_u16()));
        }
        resp.bytes()
            .map(|b| b.to_vec())
            .map_err(|e| format!("Could not read preview bytes: {e}"))
    }

    pub fn run_analysis(&self, payload: &AnalysisRunPayload) -> Result<AnalysisDetail, String> {
        self.post_json("/api/analyses/run", Some(payload), true)
    }

    pub fn list_analyses(&self) -> Result<Vec<AnalysisSummary>, String> {
        let list: AnalysesList = self.get_json("/api/analyses")?;
        Ok(list.analyses)
    }

    pub fn get_analysis(&self, run_id: &str) -> Result<AnalysisDetail, String> {
        self.get_json(&format!("/api/analyses/{}", urlencoding::encode(run_id)))
    }

    pub fn delete_analysis(&self, run_id: &str) -> Result<(), String> {
        self.delete_json(&format!("/api/analyses/{}", urlencoding::encode(run_id)))
    }

    // ---- ML Diagnostics ----

    pub fn run_ml_anomaly(&self, payload: &MLAnomalyPayload) -> Result<MLAnomalyResult, String> {
        self.post_json("/api/ml/anomaly", Some(payload), true)
    }

    pub fn run_ml_classify(&self, payload: &MLClassifyPayload) -> Result<MLClassifyResult, String> {
        self.post_json("/api/ml/classify", Some(payload), true)
    }

    pub fn run_ml_spectrogram(
        &self,
        payload: &MLSpectrogramPayload,
    ) -> Result<MLSpectrogramResult, String> {
        self.post_json("/api/ml/spectrogram", Some(payload), true)
    }

    pub fn list_ml_models(&self) -> Result<Vec<SavedModelSummary>, String> {
        let list: SavedModelsList = self.get_json("/api/ml/models")?;
        Ok(list.models)
    }

    pub fn save_pending_ml_model(
        &self,
        trained_token: &str,
        name: &str,
    ) -> Result<SavedModelSummary, String> {
        self.post_json(
            "/api/ml/models/save",
            Some(&MLSavePendingPayload {
                trained_token: trained_token.to_string(),
                name: name.to_string(),
            }),
            false,
        )
    }

    pub fn verify_recording_with_model(
        &self,
        model_id: &str,
        recording_id: &str,
    ) -> Result<SavedModelPredictResponse, String> {
        self.post_json(
            &format!(
                "/api/ml/models/{}/verify-recording",
                urlencoding::encode(model_id)
            ),
            Some(&MLVerifyRecordingPayload {
                recording_id: recording_id.to_string(),
            }),
            true,
        )
    }

    pub fn verify_upload_with_model(
        &self,
        model_id: &str,
        file_path: &Path,
    ) -> Result<SavedModelPredictResponse, String> {
        let filename = file_path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| "Invalid filename".to_string())?;
        let url = format!(
            "{}/api/ml/models/{}/verify-upload?filename={}",
            self.base_url,
            urlencoding::encode(model_id),
            urlencoding::encode(filename),
        );
        let file = fs::File::open(file_path)
            .map_err(|e| format!("Could not open video file {}: {e}", file_path.display()))?;
        let resp = self
            .long_http
            .post(url)
            .header("Content-Type", "application/octet-stream")
            .body(reqwest::blocking::Body::new(file))
            .send()
            .map_err(|e| format!("Verify upload failed: {e}"))?;
        Self::parse_response(resp)
    }

    pub fn predict_saved_ml_model(
        &self,
        model_id: &str,
        run_id: &str,
    ) -> Result<SavedModelPredictResponse, String> {
        self.post_json(
            &format!("/api/ml/models/{}/predict", urlencoding::encode(model_id)),
            Some(&MLModelPredictPayload {
                run_id: run_id.to_string(),
            }),
            true,
        )
    }

    pub fn delete_ml_model(&self, model_id: &str) -> Result<(), String> {
        self.delete_json(&format!("/api/ml/models/{}", urlencoding::encode(model_id)))
    }

    // ---- Generic file download to local destination ----

    pub fn download_to_file(&self, path: &str, dest: &PathBuf) -> Result<PathBuf, String> {
        let mut resp = self
            .long_http
            .get(self.url(path))
            .send()
            .map_err(|e| format!("Download failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!(
                "Download failed (HTTP {})",
                resp.status().as_u16()
            ));
        }
        let mut out = fs::File::create(dest)
            .map_err(|e| format!("Could not create {}: {e}", dest.display()))?;
        std::io::copy(&mut resp, &mut out)
            .map_err(|e| format!("Failed writing file: {e}"))?;
        Ok(dest.clone())
    }
}

pub fn format_http_error(status_code: u16, body: &str) -> String {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(body) {
        if let Some(detail) = v.get("detail") {
            if let Some(s) = detail.as_str() {
                return s.to_string();
            }
            if let Some(arr) = detail.as_array() {
                let msgs: Vec<String> = arr
                    .iter()
                    .filter_map(|item| {
                        let msg = item.get("msg").and_then(|m| m.as_str())?;
                        let cleaned = msg.strip_prefix("Value error, ").unwrap_or(msg);
                        let loc = item
                            .get("loc")
                            .and_then(|l| l.as_array())
                            .and_then(|parts| parts.last())
                            .and_then(|p| p.as_str())
                            .filter(|s| *s != "body");
                        Some(match loc {
                            Some(field) => format!("{field}: {cleaned}"),
                            None => cleaned.to_string(),
                        })
                    })
                    .collect();
                if !msgs.is_empty() {
                    return msgs.join("; ");
                }
            }
        }
    }
    if body.is_empty() {
        format!("HTTP {status_code}")
    } else {
        format!("HTTP {status_code}: {body}")
    }
}

#[cfg(test)]
mod e2e_tests {
    use super::*;
    use crate::mjpeg::read_next_mjpeg_frame;
    use crate::video_player::GstClipPlayer;
    use std::io::BufReader;
    use std::process::{Child, Command, Stdio};
    use std::thread;

    #[test]
    fn formats_fastapi_422_validation_errors_cleanly() {
        let raw = r#"{"detail":[{"type":"value_error","loc":["body"],"msg":"Value error, Require 0 < low < high < FPS / 2"},{"type":"greater_than","loc":["body","rpm"],"msg":"Input should be greater than 0"}]}"#;
        let msg = format_http_error(422, raw);
        assert_eq!(
            msg,
            "Require 0 < low < high < FPS / 2; rpm: Input should be greater than 0"
        );
        assert_eq!(
            format_http_error(400, r#"{"detail":"Select a Target ROI first"}"#),
            "Select a Target ROI first"
        );
    }

    struct ServerGuard(Child);
    impl Drop for ServerGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    fn pick_python(repo_root: &Path) -> PathBuf {
        let gpu = repo_root.join("backend/.venv-gpu/bin/python");
        if gpu.is_file() {
            gpu
        } else {
            repo_root.join("backend/.venv/bin/python")
        }
    }

    #[test]
    #[ignore = "spawns live Python FastAPI backend on 127.0.0.1:18765"]
    fn full_rust_client_mjpeg_gstreamer_and_ml_e2e() {
        gstreamer::init().expect("gst init");
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let repo_root = manifest_dir.parent().expect("repo root");
        let python = pick_python(repo_root);
        assert!(python.is_file(), "Python venv not found at {}", python.display());

        let port = 18765;
        let child = Command::new(&python)
            .args([
                "-m",
                "uvicorn",
                "app.main:app",
                "--app-dir",
                "backend",
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--no-access-log",
            ])
            .current_dir(repo_root)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn uvicorn");
        let _guard = ServerGuard(child);

        let api = ApiClient::new(format!("http://127.0.0.1:{port}"));
        let mut ready = false;
        for _ in 0..40 {
            if api.get_status().is_ok() {
                ready = true;
                break;
            }
            thread::sleep(Duration::from_millis(250));
        }
        assert!(ready, "Backend did not become ready on port {port}");

        // 1. Live demo capture + settings + pulse rPPG + ROIs + MJPEG stream decode
        let inv = api.get_devices().expect("get_devices");
        let _ = inv.devices.len();

        let cfg = LiveConfig {
            method: "pulse".into(),
            mode: "color".into(),
            device: "cpu".into(),
            ..Default::default()
        };
        let st = api
            .apply_settings(&SettingsPayload::from_config(&cfg, "E2E pulse test"))
            .expect("apply pulse settings");
        assert_eq!(st.config.method, "pulse");

        let st = api
            .start_capture(&StartCapturePayload {
                source: "demo".into(),
                serial: None,
                camera_id: None,
                camera_size: "1280x720".into(),
                camera_torch: false,
            })
            .expect("start demo capture");
        assert!(matches!(st.state.as_str(), "starting" | "running"));

        let mut frames = 0;
        for _ in 0..40 {
            let s = api.get_status().expect("poll status");
            frames = s.frames;
            if frames >= 10 {
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }
        assert!(frames >= 10, "Expected live demo frames >= 10, got {frames}");

        // Verify live MJPEG frames decode cleanly from both streams
        let raw_client = reqwest::blocking::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();
        for kind in ["original", "amplified"] {
            let resp = raw_client
                .get(api.url(&format!("/api/stream/{kind}")))
                .send()
                .expect("stream connect");
            assert!(resp.status().is_success());
            let mut reader = BufReader::new(resp);
            let mut jpeg = Vec::new();
            assert!(read_next_mjpeg_frame(&mut reader, &mut jpeg).expect("read mjpeg"));
            let decoded = image::load_from_memory_with_format(&jpeg, image::ImageFormat::Jpeg)
                .expect("decode mjpeg jpeg");
            assert_eq!(decoded.width(), 640);
            assert_eq!(decoded.height(), 360);
        }

        // Set Target & Reference ROIs
        let st = api
            .update_rois(&RoiUpdatePayload {
                target: Some([0.55, 0.25, 0.3, 0.5]),
                reference: Some([0.05, 0.05, 0.15, 0.2]),
                white_marker: None,
                clear_target: false,
                clear_reference: false,
                clear_white_marker: false,
            })
            .expect("update rois");
        assert!(st.rois.target.is_some());
        assert!(st.rois.reference.is_some());

        // 2. Record a short clip + preview + Method B analysis + ML Spectrogram & Anomaly
        api.start_recording("original").expect("start recording");
        thread::sleep(Duration::from_millis(1600));
        let rec = api.stop_recording().expect("stop recording");
        assert!(rec.frames >= 15, "Expected >=15 recorded frames, got {}", rec.frames);
        api.stop_capture().expect("stop capture");

        let preview_bytes = api
            .fetch_jpeg_bytes(&format!("/api/recording/{}/preview", rec.id))
            .expect("recording preview");
        let preview_img = image::load_from_memory(&preview_bytes).expect("decode rec preview");
        assert!(preview_img.width() > 0 && preview_img.height() > 0);

        let ana = api
            .run_analysis(&AnalysisRunPayload {
                source_type: "recording".into(),
                source_id: rec.id.clone(),
                target_roi: [0.55, 0.25, 0.3, 0.5],
                reference_roi: Some([0.05, 0.05, 0.15, 0.2]),
                capture_fps: None,
                rpm: Some(72.0),
                part: "Demo Stripe".into(),
                label: "E2E Rust Check".into(),
                start_s: None,
                end_s: None,
            })
            .expect("run analysis");
        assert!(ana.metrics.frames >= 15);
        assert!(!ana.spectrum_preview.f.is_empty());

        let spec = api
            .run_ml_spectrogram(&MLSpectrogramPayload {
                run_id: ana.id.clone(),
                n_clusters: 2,
            })
            .expect("ml spectrogram");
        assert!(!spec.spectrogram.freqs_hz.is_empty());
        assert_eq!(spec.regimes.k, 2);

        let anom = api
            .run_ml_anomaly(&MLAnomalyPayload {
                baseline_run_ids: vec![ana.id.clone()],
                test_run_id: Some(ana.id.clone()),
                epochs: 20,
                threshold_pct: 95.0,
                save_model_name: Some("E2E Saved AE".into()),
            })
            .expect("ml anomaly");
        assert!(!anom.loss_curve.is_empty());
        assert!(!anom.top_features.is_empty());
        let saved_ae = anom.saved_model.expect("saved ae checkpoint");
        assert_eq!(saved_ae.kind, "autoencoder");
        let models = api.list_ml_models().expect("list ml models");
        assert!(models.iter().any(|m| m.id == saved_ae.id));
        let pred_ae = api
            .predict_saved_ml_model(&saved_ae.id, &ana.id)
            .expect("predict with saved ae");
        assert_eq!(pred_ae.kind, "autoencoder");
        api.delete_ml_model(&saved_ae.id)
            .expect("delete saved ae");

        // Second analysis run on stationary/color region so we can verify /api/ml/classify E2E
        let ana2 = api
            .run_analysis(&AnalysisRunPayload {
                source_type: "recording".into(),
                source_id: rec.id.clone(),
                target_roi: [0.1, 0.25, 0.25, 0.45],
                reference_roi: None,
                capture_fps: None,
                rpm: Some(120.0),
                part: "Demo Patch".into(),
                label: "E2E Rust Check 2".into(),
                start_s: None,
                end_s: None,
            })
            .expect("run second analysis");

        // Verify /api/ml/classify with prediction timeline
        let clf_pred = api
            .run_ml_classify(&MLClassifyPayload {
                labeled_runs: vec![
                    MLLabeledRunPayload {
                        run_id: ana.id.clone(),
                        label: "Vibrating · 72 RPM".into(),
                    },
                    MLLabeledRunPayload {
                        run_id: ana2.id.clone(),
                        label: "Baseline — Idle".into(),
                    },
                ],
                predict_run_id: Some(ana.id.clone()),
                epochs: 25,
                save_model_name: None,
            })
            .expect("ml classify with prediction");
        assert_eq!(clf_pred.classes.len(), 2);
        assert!(clf_pred.prediction.is_some());
        assert!(!clf_pred.confusion_matrix.is_empty());
        assert!(!clf_pred.feature_importance.is_empty());

        // Verify /api/ml/classify holdout-only (predict_run_id = None)
        let clf_holdout = api
            .run_ml_classify(&MLClassifyPayload {
                labeled_runs: vec![
                    MLLabeledRunPayload {
                        run_id: ana.id.clone(),
                        label: "Vibrating".into(),
                    },
                    MLLabeledRunPayload {
                        run_id: ana2.id.clone(),
                        label: "Idle".into(),
                    },
                ],
                predict_run_id: None,
                epochs: 25,
                save_model_name: None,
            })
            .expect("ml classify holdout-only");
        assert!(clf_holdout.prediction.is_none());
        assert_eq!(clf_holdout.per_class.len(), 2);

        // Verify FastAPI 422 validation error is formatted cleanly (no raw JSON)
        let bad_cfg = LiveConfig {
            low: 5.0,
            high: 2.0,
            ..Default::default()
        };
        let err_msg = api
            .apply_settings(&SettingsPayload::from_config(&bad_cfg, "Bad band"))
            .expect_err("invalid frequency band should fail");
        assert!(
            err_msg.contains("0 < low < high"),
            "Expected clean 422 error message, got: {err_msg}"
        );
        assert!(!err_msg.starts_with("HTTP 422: {"));

        // Clean up test analysis runs
        api.delete_analysis(&ana.id).expect("delete test analysis");
        api.delete_analysis(&ana2.id).expect("delete second test analysis");

        // 3. Offline video job upload + processing + GStreamer HTTP playback
        let tmp_vid = std::env::temp_dir().join("videomag_e2e_clip.mp4");
        let ff_ok = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=1.2:size=240x160:rate=30",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                tmp_vid.to_str().unwrap(),
            ])
            .status()
            .expect("ffmpeg")
            .success();
        assert!(ff_ok);

        let vset = VideoSettings {
            mode: "motion".into(),
            method: "linear".into(),
            gains: vec![5],
            stabilize: false,
            ..Default::default()
        };
        let job = api
            .upload_video_job(
                &tmp_vid,
                &[[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
                0.7,
                3.0,
                &vset,
            )
            .expect("upload video job");
        let _ = std::fs::remove_file(&tmp_vid);

        let mut final_job = job.clone();
        for _ in 0..60 {
            final_job = api.get_video_job(&job.id).expect("poll video job");
            if final_job.state == "completed" || final_job.state == "error" {
                break;
            }
            thread::sleep(Duration::from_millis(250));
        }
        assert_eq!(
            final_job.state, "completed",
            "Video job failed: {:?}",
            final_job.error
        );
        assert!(final_job.files.contains(&"evm_5x.mp4".to_string()));

        // Verify GstClipPlayer plays the processed MP4 directly over HTTP from FastAPI!
        let ctx = egui::Context::default();
        let clip_url = api.url(&format!("/api/video-jobs/{}/files/evm_5x.mp4", job.id));
        let mut player = GstClipPlayer::open(
            "EVM 5x".into(),
            "evm_5x.mp4".into(),
            clip_url,
            Some(5),
            ctx,
        )
        .expect("open GstClipPlayer over HTTP");

        let mut got_frame = false;
        for _ in 0..40 {
            player.poll_bus();
            if player.has_decoded_frame() && player.width > 0 && player.duration_s > 0.0 {
                got_frame = true;
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }
        assert!(
            player.last_error().is_none(),
            "GStreamer error: {:?}",
            player.last_error()
        );
        assert!(got_frame, "GStreamer did not preroll HTTP MP4 clip");
        assert!(player.width >= 32 && player.height >= 32);
        player.seek(0.4, 1.0);
        drop(player);

        api.delete_video_job(&job.id).expect("delete video job");
    }
}
