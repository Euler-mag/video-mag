"""Tests for ML Diagnostics: Autoencoder anomaly detection, MLP state classifier, STFT + K-Means regimes, and REST endpoints."""
import csv
import json
import uuid
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import analysis as ana_mod
from app import main as app_main
from app import ml_diagnostics as ml_mod


def _save_synthetic_run(
    runs_dir: Path,
    *,
    label: str,
    part: str = "Motor Housing",
    rpm: float | None = 300.0,
    fps: float = 30.0,
    duration_s: float = 10.0,
    fn=None,
    seed: int = 1,
) -> str:
    """Create a realistic saved Method B run directory (result.json + trace.csv) for fast deterministic ML testing."""
    run_id = uuid.uuid4().hex
    folder = runs_dir / run_id
    folder.mkdir(parents=True, exist_ok=False)

    n = int(round(duration_s * fps))
    t = np.arange(n, dtype=np.float64) / fps
    rng = np.random.default_rng(seed)
    x, y = fn(t, rng)

    with (folder / "trace.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame_index", "time_s", "target_x_px", "target_y_px", "ref_x_px", "ref_y_px", "net_x_px", "net_y_px"])
        for i in range(n):
            writer.writerow([i, f"{t[i]:.6f}", f"{x[i]:.5f}", f"{y[i]:.5f}", "0.0", "0.0", f"{x[i]:.5f}", f"{y[i]:.5f}"])

    rms_x = float(np.sqrt(np.mean(x ** 2)))
    rms_y = float(np.sqrt(np.mean(y ** 2)))
    record = {
        "id": run_id,
        "created": 1700000000.0 + seed,
        "label": label,
        "part": part,
        "rpm": rpm,
        "metrics": {
            "frames": n,
            "duration_s": duration_s,
            "fs_hz": fps,
            "rms_x_px": round(rms_x, 4),
            "rms_y_px": round(rms_y, 4),
            "rms_total_px": round(float(np.hypot(rms_x, rms_y)), 4),
            "peak_hz": 5.0,
        },
        "peaks": [],
    }
    (folder / "result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return run_id


def test_autoencoder_separates_healthy_from_imbalanced_fault(tmp_path, monkeypatch):
    monkeypatch.setattr(ana_mod, "RUNS_DIR", tmp_path)

    healthy_1 = _save_synthetic_run(
        tmp_path, label="Healthy Base", seed=10, duration_s=10.0,
        fn=lambda t, rng: (
            0.25 * np.sin(2 * np.pi * 5.0 * t) + rng.normal(0, 0.02, len(t)),
            0.12 * np.cos(2 * np.pi * 5.0 * t) + rng.normal(0, 0.02, len(t)),
        ),
    )
    healthy_2 = _save_synthetic_run(
        tmp_path, label="Healthy Check", seed=11, duration_s=8.0,
        fn=lambda t, rng: (
            0.26 * np.sin(2 * np.pi * 5.0 * t + 0.4) + rng.normal(0, 0.02, len(t)),
            0.13 * np.cos(2 * np.pi * 5.0 * t + 0.4) + rng.normal(0, 0.02, len(t)),
        ),
    )
    faulty = _save_synthetic_run(
        tmp_path, label="Imbalanced + Loose", seed=12, duration_s=8.0,
        fn=lambda t, rng: (
            1.40 * np.sin(2 * np.pi * 5.0 * t) + 0.65 * np.sin(2 * np.pi * 10.0 * t) + rng.normal(0, 0.12, len(t)),
            0.90 * np.cos(2 * np.pi * 5.0 * t) + rng.normal(0, 0.10, len(t)),
        ),
    )

    # Healthy vs Healthy -> normal
    res_ok = ml_mod.run_anomaly_detection([healthy_1], healthy_2, window_s=2.0, epochs=60)
    assert res_ok["verdict"] == "normal"
    assert res_ok["anomaly_pct"] < 15.0
    assert res_ok["loss_curve"][-1]["loss"] < res_ok["loss_curve"][0]["loss"]

    # Healthy vs Faulty -> anomaly_detected
    res_bad = ml_mod.run_anomaly_detection([healthy_1], faulty, window_s=2.0, epochs=60)
    assert res_bad["verdict"] == "anomaly_detected"
    assert res_bad["anomaly_pct"] >= 80.0
    assert res_bad["test_mean_score"] > res_bad["threshold"] * 2.0
    assert len(res_bad["pca"]["baseline"]) == res_bad["baseline_windows"]
    assert len(res_bad["pca"]["test"]) == res_bad["test_windows"]
    assert len(res_bad["top_features"]) == 8


def test_supervised_classifier_honest_holdout_and_prediction(tmp_path, monkeypatch):
    monkeypatch.setattr(ana_mod, "RUNS_DIR", tmp_path)

    r_idle = _save_synthetic_run(
        tmp_path, label="Idle 180 RPM", rpm=180, seed=21, duration_s=10.0,
        fn=lambda t, rng: (
            0.18 * np.sin(2 * np.pi * 3.0 * t) + rng.normal(0, 0.02, len(t)),
            0.10 * np.cos(2 * np.pi * 3.0 * t) + rng.normal(0, 0.02, len(t)),
        ),
    )
    r_imbal = _save_synthetic_run(
        tmp_path, label="Imbalanced 300 RPM", rpm=300, seed=22, duration_s=10.0,
        fn=lambda t, rng: (
            1.25 * np.sin(2 * np.pi * 5.0 * t) + rng.normal(0, 0.05, len(t)),
            0.40 * np.cos(2 * np.pi * 5.0 * t) + rng.normal(0, 0.04, len(t)),
        ),
    )
    r_high = _save_synthetic_run(
        tmp_path, label="High 660 RPM", rpm=660, seed=23, duration_s=10.0,
        fn=lambda t, rng: (
            0.55 * np.sin(2 * np.pi * 11.0 * t) + rng.normal(0, 0.04, len(t)),
            0.55 * np.cos(2 * np.pi * 11.0 * t) + rng.normal(0, 0.04, len(t)),
        ),
    )
    r_unseen_imbal = _save_synthetic_run(
        tmp_path, label="Unseen Imbalanced", rpm=300, seed=24, duration_s=6.0,
        fn=lambda t, rng: (
            1.15 * np.sin(2 * np.pi * 5.0 * t + 1.0) + rng.normal(0, 0.05, len(t)),
            0.38 * np.cos(2 * np.pi * 5.0 * t + 1.0) + rng.normal(0, 0.04, len(t)),
        ),
    )

    res = ml_mod.run_state_classifier(
        labeled_runs=[
            {"run_id": r_idle, "label": "Idle"},
            {"run_id": r_imbal, "label": "Imbalanced"},
            {"run_id": r_high, "label": "High Speed"},
        ],
        predict_run_id=r_unseen_imbal,
        epochs=100,
    )
    assert res["test_accuracy_pct"] >= 85.0
    assert res["macro_f1_pct"] >= 85.0
    assert len(res["confusion_matrix"]) == 3
    assert res["prediction"]["predicted_class"] == "Imbalanced"
    assert res["prediction"]["confidence_pct"] >= 70.0
    assert len(res["feature_importance"]) == 8

    # Single class must fail validation
    with pytest.raises(ValueError, match="2 distinct"):
        ml_mod.run_state_classifier([{"run_id": r_idle, "label": "Same"}, {"run_id": r_high, "label": "Same"}])


def test_spectrogram_and_kmeans_regime_discovery(tmp_path, monkeypatch):
    monkeypatch.setattr(ana_mod, "RUNS_DIR", tmp_path)

    def two_stage(t, rng):
        x = np.where(t < 5.0, 0.20 * np.sin(2 * np.pi * 3.0 * t), 1.10 * np.sin(2 * np.pi * 9.0 * t))
        y = np.where(t < 5.0, 0.10 * np.cos(2 * np.pi * 3.0 * t), 0.70 * np.cos(2 * np.pi * 9.0 * t))
        return x + rng.normal(0, 0.02, len(t)), y + rng.normal(0, 0.02, len(t))

    rid = _save_synthetic_run(tmp_path, label="Speed Ramp", duration_s=10.0, seed=33, fn=two_stage)
    res = ml_mod.run_spectrogram_regimes(rid, n_clusters=2, window_s=1.5)

    assert res["spectrogram"]["max_amp_px"] > 0.7
    assert res["regimes"]["k"] == 2
    assert res["regimes"]["silhouette"] > 0.35
    summary = res["regimes"]["summary"]
    assert len(summary) == 2
    # Regimes sorted low -> high RMS
    assert summary[0]["mean_rms_px"] < summary[1]["mean_rms_px"]
    assert summary[0]["mean_peak_hz"] < 5.0
    assert summary[1]["mean_peak_hz"] > 7.0


def test_ml_rest_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(ana_mod, "RUNS_DIR", tmp_path)

    r1 = _save_synthetic_run(
        tmp_path, label="Base", seed=41, duration_s=8.0,
        fn=lambda t, rng: (0.2 * np.sin(2 * np.pi * 4.0 * t) + rng.normal(0, 0.02, len(t)), rng.normal(0, 0.02, len(t))),
    )
    r2 = _save_synthetic_run(
        tmp_path, label="Fault", seed=42, duration_s=8.0,
        fn=lambda t, rng: (1.2 * np.sin(2 * np.pi * 8.0 * t) + rng.normal(0, 0.05, len(t)), rng.normal(0, 0.04, len(t))),
    )

    client = TestClient(app_main.app)

    a = client.post("/api/ml/anomaly", json={"baseline_run_ids": [r1], "test_run_id": r2, "epochs": 50})
    assert a.status_code == 200
    assert a.json()["verdict"] == "anomaly_detected"

    c = client.post("/api/ml/classify", json={"labeled_runs": [{"run_id": r1, "label": "Normal"}, {"run_id": r2, "label": "Fault"}], "predict_run_id": r2, "epochs": 60})
    assert c.status_code == 200
    assert c.json()["prediction"]["predicted_class"] == "Fault"

    s = client.post("/api/ml/spectrogram", json={"run_id": r2, "n_clusters": 2})
    assert s.status_code == 200
    assert len(s.json()["spectrogram"]["matrix"]) > 4

    bad = client.post("/api/ml/spectrogram", json={"run_id": "0" * 32, "n_clusters": 2})
    assert bad.status_code == 400



def test_persistent_model_save_load_predict_and_delete(tmp_path, monkeypatch):
    runs_dir = tmp_path / "runs"
    models_dir = tmp_path / "models"
    runs_dir.mkdir()
    monkeypatch.setattr(ana_mod, "RUNS_DIR", runs_dir)
    monkeypatch.setattr(ml_mod, "MODELS_DIR", models_dir)

    r_healthy = _save_synthetic_run(
        runs_dir, label="Healthy Base", seed=51, duration_s=8.0,
        fn=lambda t, rng: (0.20 * np.sin(2 * np.pi * 4.0 * t) + rng.normal(0, 0.02, len(t)), rng.normal(0, 0.02, len(t))),
    )
    r_healthy_new = _save_synthetic_run(
        runs_dir, label="Healthy New", seed=52, duration_s=8.0,
        fn=lambda t, rng: (0.21 * np.sin(2 * np.pi * 4.0 * t) + rng.normal(0, 0.02, len(t)), rng.normal(0, 0.02, len(t))),
    )
    r_fault = _save_synthetic_run(
        runs_dir, label="Imbalanced Fault", seed=53, duration_s=8.0,
        fn=lambda t, rng: (1.25 * np.sin(2 * np.pi * 8.5 * t) + rng.normal(0, 0.05, len(t)), 0.7 * np.cos(2 * np.pi * 8.5 * t)),
    )

    client = TestClient(app_main.app)

    # 1. Train & save Autoencoder checkpoint
    ae_resp = client.post("/api/ml/anomaly", json={
        "baseline_run_ids": [r_healthy],
        "test_run_id": r_fault,
        "epochs": 50,
        "save_model_name": "Motor Healthy AE",
    })
    assert ae_resp.status_code == 200
    ae_saved = ae_resp.json()["saved_model"]
    assert ae_saved is not None
    assert ae_saved["kind"] == "autoencoder"
    assert ae_saved["name"] == "Motor Healthy AE"
    assert (models_dir / ae_saved["file_name"]).is_file()

    # 2. Train & save Classifier checkpoint
    clf_resp = client.post("/api/ml/classify", json={
        "labeled_runs": [
            {"run_id": r_healthy, "label": "Healthy"},
            {"run_id": r_fault, "label": "Faulty"},
        ],
        "epochs": 60,
        "save_model_name": "Motor 2-State MLP",
    })
    assert clf_resp.status_code == 200
    clf_saved = clf_resp.json()["saved_model"]
    assert clf_saved is not None
    assert clf_saved["kind"] == "classifier"
    assert (models_dir / clf_saved["file_name"]).is_file()

    # 3. List saved models
    listed = client.get("/api/ml/models")
    assert listed.status_code == 200
    models = listed.json()["models"]
    assert len(models) == 2

    # 4. Inference-only with saved Autoencoder on new healthy & faulty runs (no retraining!)
    pred_ok = client.post(f"/api/ml/models/{ae_saved['id']}/predict", json={"run_id": r_healthy_new})
    assert pred_ok.status_code == 200
    assert pred_ok.json()["kind"] == "autoencoder"
    assert pred_ok.json()["result"]["verdict"] == "normal"

    pred_bad = client.post(f"/api/ml/models/{ae_saved['id']}/predict", json={"run_id": r_fault})
    assert pred_bad.status_code == 200
    assert pred_bad.json()["result"]["verdict"] == "anomaly_detected"

    # 5. Inference-only with saved Classifier
    pred_clf = client.post(f"/api/ml/models/{clf_saved['id']}/predict", json={"run_id": r_fault})
    assert pred_clf.status_code == 200
    assert pred_clf.json()["kind"] == "classifier"
    assert pred_clf.json()["result"]["prediction"]["predicted_class"] == "Faulty"

    # 6. Delete saved model
    del_resp = client.delete(f"/api/ml/models/{ae_saved['id']}")
    assert del_resp.status_code == 200
    assert not (models_dir / ae_saved["file_name"]).is_file()
    assert len(client.get("/api/ml/models").json()["models"]) == 1


def test_classifier_chronological_holdout_has_zero_frame_overlap(tmp_path, monkeypatch):
    """Ensure train and test windows in run_state_classifier share zero raw frames on both 30fps and 500fps clips."""
    monkeypatch.setattr(ana_mod, "RUNS_DIR", tmp_path)

    for fps, dur, win_s in ((30.0, 10.0, 2.0), (500.0, 1.0, 0.5), (500.0, 1.0, 0.3)):
        r1 = _save_synthetic_run(
            tmp_path, label=f"A_{fps}_{win_s}", fps=fps, duration_s=dur, seed=71,
            fn=lambda t, rng: (0.2 * np.sin(2 * np.pi * 10.0 * t), 0.1 * np.cos(2 * np.pi * 10.0 * t)),
        )
        r2 = _save_synthetic_run(
            tmp_path, label=f"B_{fps}_{win_s}", fps=fps, duration_s=dur, seed=72,
            fn=lambda t, rng: (1.2 * np.sin(2 * np.pi * 12.0 * t), 0.8 * np.cos(2 * np.pi * 12.0 * t)),
        )
        t, x, y, fs, _ = ml_mod.load_run_trace(r1)
        _, _, _, starts, ends = ml_mod._extract_window_features_with_bounds(t, x, y, fs, window_s=win_s)
        cut = min(max(int(round(len(t) * 0.65)), ends[0]), starts[-1])
        tr_idx = [i for i, e in enumerate(ends) if e <= cut]
        te_idx = [i for i, s in enumerate(starts) if s >= cut]
        assert tr_idx and te_idx
        assert max(ends[i] for i in tr_idx) <= min(starts[i] for i in te_idx)

        res = ml_mod.run_state_classifier(
            labeled_runs=[{"run_id": r1, "label": "ClassA"}, {"run_id": r2, "label": "ClassB"}],
            window_s=win_s,
            epochs=40,
        )
        assert res["train_windows"] == 2 * len(tr_idx)
        assert res["test_windows"] == 2 * len(te_idx)
        assert res["test_accuracy_pct"] == 100.0

    with pytest.raises(ValueError, match="0.25 and 8"):
        ml_mod.run_state_classifier([{"run_id": r1, "label": "A"}, {"run_id": r2, "label": "B"}], window_s=0.1)


def test_motor_rpm_anomaly_grading_and_save_after_train_workflow(tmp_path, monkeypatch):
    """Verify smooth Anomaly % / Match % grading across Max -> Shifted -> Medium -> Low RPM,
    plus the Train -> Save Pending Model -> Verify flow.
    """
    runs_dir = tmp_path / "runs"
    models_dir = tmp_path / "models"
    runs_dir.mkdir()
    monkeypatch.setattr(ana_mod, "RUNS_DIR", runs_dir)
    monkeypatch.setattr(ml_mod, "MODELS_DIR", models_dir)

    fps = 120.0
    # Motor calibrated at Max = 41.89 Hz, Medium = 28.66 Hz, Low = 8.10 Hz
    r_max_train = _save_synthetic_run(
        runs_dir, label="Motor Max Train", fps=fps, duration_s=4.0, seed=101,
        fn=lambda t, rng: (
            0.35 * np.sin(2 * np.pi * 41.89 * t) + rng.normal(0, 0.02, len(t)),
            0.18 * np.cos(2 * np.pi * 41.89 * t) + rng.normal(0, 0.02, len(t)),
        ),
    )
    r_max_same = _save_synthetic_run(
        runs_dir, label="Motor Max Verify", fps=fps, duration_s=4.0, seed=102,
        fn=lambda t, rng: (
            0.36 * np.sin(2 * np.pi * 41.95 * t + 0.7) + rng.normal(0, 0.02, len(t)),
            0.19 * np.cos(2 * np.pi * 41.95 * t + 0.7) + rng.normal(0, 0.02, len(t)),
        ),
    )
    r_max_same_amp_jitter = _save_synthetic_run(
        runs_dir, label="Motor Max Verify +15% Amp", fps=fps, duration_s=4.0, seed=106,
        fn=lambda t, rng: (
            0.40 * np.sin(2 * np.pi * 41.75 * t + 1.1) + rng.normal(0, 0.025, len(t)),
            0.21 * np.cos(2 * np.pi * 41.75 * t + 1.1) + rng.normal(0, 0.025, len(t)),
        ),
    )
    r_slight_shift = _save_synthetic_run(
        runs_dir, label="Motor Slight Shift 35Hz", fps=fps, duration_s=4.0, seed=103,
        fn=lambda t, rng: (
            0.34 * np.sin(2 * np.pi * 35.0 * t) + rng.normal(0, 0.02, len(t)),
            0.17 * np.cos(2 * np.pi * 35.0 * t) + rng.normal(0, 0.02, len(t)),
        ),
    )
    r_medium = _save_synthetic_run(
        runs_dir, label="Motor Medium 28.66Hz", fps=fps, duration_s=4.0, seed=104,
        fn=lambda t, rng: (
            0.28 * np.sin(2 * np.pi * 28.66 * t) + rng.normal(0, 0.02, len(t)),
            0.15 * np.cos(2 * np.pi * 28.66 * t) + rng.normal(0, 0.02, len(t)),
        ),
    )
    r_low = _save_synthetic_run(
        runs_dir, label="Motor Low 8.10Hz", fps=fps, duration_s=4.0, seed=105,
        fn=lambda t, rng: (
            0.18 * np.sin(2 * np.pi * 8.10 * t) + rng.normal(0, 0.02, len(t)),
            0.10 * np.cos(2 * np.pi * 8.10 * t) + rng.normal(0, 0.02, len(t)),
        ),
    )

    client = TestClient(app_main.app)

    # 1. Train on single baseline run (test_run_id omitted) -> returns trained_token
    train_resp = client.post("/api/ml/anomaly", json={
        "baseline_run_ids": [r_max_train],
        "epochs": 60,
        "window_s": 1.0,
    })
    assert train_resp.status_code == 200
    train_data = train_resp.json()
    assert train_data["trained_token"]
    assert train_data["saved_model"] is None
    assert abs((train_data["anomaly_pct"] + train_data["match_pct"]) - 100.0) < 0.2

    # Edge cases on save-pending endpoint
    assert client.post("/api/ml/models/save", json={"trained_token": train_data["trained_token"], "name": "   "}).status_code == 400
    assert client.post("/api/ml/models/save", json={"trained_token": "nonexistent", "name": "Bad"}).status_code == 400

    # 2. Save trained model under custom name "Motor Test 2"
    save_resp = client.post("/api/ml/models/save", json={
        "trained_token": train_data["trained_token"],
        "name": "Motor Test 2",
    })
    assert save_resp.status_code == 200
    saved = save_resp.json()
    assert saved["name"] == "Motor Test 2"
    assert saved["kind"] == "autoencoder"
    model_id = saved["id"]

    # 3. Verify same Max RPM -> low anomaly, high match (even with realistic +15% camera/amplitude jitter)
    res_same = client.post(f"/api/ml/models/{model_id}/predict", json={"run_id": r_max_same}).json()["result"]
    assert res_same["verdict"] == "normal"
    assert res_same["anomaly_pct"] < 15.0
    assert res_same["match_pct"] > 85.0

    res_same_jit = client.post(f"/api/ml/models/{model_id}/predict", json={"run_id": r_max_same_amp_jitter}).json()["result"]
    assert res_same_jit["verdict"] == "normal"
    assert res_same_jit["anomaly_pct"] < 22.0
    assert res_same_jit["match_pct"] > 78.0

    # 4. Verify slight RPM shift -> clearly higher anomaly
    res_shift = client.post(f"/api/ml/models/{model_id}/predict", json={"run_id": r_slight_shift}).json()["result"]
    assert res_shift["anomaly_pct"] > res_same["anomaly_pct"] + 25.0
    assert res_shift["verdict"] == "anomaly_detected"

    # 5. Verify Medium & Low RPM -> very high anomaly, low match
    res_med = client.post(f"/api/ml/models/{model_id}/predict", json={"run_id": r_medium}).json()["result"]
    res_low = client.post(f"/api/ml/models/{model_id}/predict", json={"run_id": r_low}).json()["result"]
    assert res_med["anomaly_pct"] >= 65.0
    assert res_low["anomaly_pct"] >= 75.0
    assert res_low["match_pct"] <= 25.0


def test_process_video_to_analysis_to_ml_and_verify_upload_with_saved_settings(tmp_path, monkeypatch):
    """Full end-to-end test: Process Video -> import output to Vibration Analysis -> Train & Save -> Verify Upload auto-magnifies with same settings."""
    import cv2
    from app import video_jobs

    jobs_dir = tmp_path / "jobs"
    uploads_dir = tmp_path / "uploads"
    runs_dir = tmp_path / "runs"
    models_dir = tmp_path / "models"
    for d in (jobs_dir, uploads_dir, runs_dir, models_dir):
        d.mkdir(parents=True)

    monkeypatch.setattr(video_jobs, "JOBS", jobs_dir)
    monkeypatch.setattr(ana_mod, "UPLOADS_DIR", uploads_dir)
    monkeypatch.setattr(ana_mod, "RUNS_DIR", runs_dir)
    monkeypatch.setattr(ml_mod, "MODELS_DIR", models_dir)

    def _make_clip(path: Path, freq_hz: float, amp_px: float):
        w, h, fps, n = 160, 120, 30.0, 90
        base = np.full((h, w, 3), 120, dtype=np.uint8)
        cv2.rectangle(base, (50, 35), (110, 85), (40, 200, 80), -1)
        cv2.circle(base, (80, 60), 12, (230, 60, 40), -1)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        assert writer.isOpened()
        for i in range(n):
            dx = amp_px * np.sin(2.0 * np.pi * freq_hz * (i / fps))
            mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, 0.0]], dtype=np.float32)
            frame = cv2.warpAffine(base, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            writer.write(frame)
        writer.release()

    vid_train = tmp_path / "motor_train.mp4"
    vid_verify = tmp_path / "motor_verify.mp4"
    _make_clip(vid_train, freq_hz=4.0, amp_px=1.0)
    _make_clip(vid_verify, freq_hz=9.0, amp_px=2.5)

    # 1. Run a Process Video job synchronously
    job = video_jobs.create_job(
        "motor_train.mp4",
        [[0.15, 0.15], [0.85, 0.15], [0.85, 0.85], [0.15, 0.85]],
        1.0,
        12.0,
        {
            "zero_phase": False,
            "method": "linear",
            "mode": "motion",
            "device": "cpu",
            "rppg_method": "auto",
            "adaptive_gain": True,
            "gains": [5],
            "levels": 3,
            "order": 2,
            "min_detail": 0,
            "stabilize": False,
            "margin": 10,
            "max_shift": 10,
        },
    )
    src_dir = video_jobs.job_path(job["id"]) / "source"
    src_dir.mkdir()
    (src_dir / "motor_train.mp4").write_bytes(vid_train.read_bytes())
    video_jobs.set_uploaded(job["id"])
    video_jobs._run_job(job["id"])
    assert video_jobs.status(job["id"])["state"] == "completed"

    client = TestClient(app_main.app)

    # 2. Import magnified output directly into Vibration Analysis
    imp = client.post("/api/analyses/from-video-job", json={
        "job_id": job["id"],
        "filename": "evm_5x.mp4",
        "gain": 5,
    })
    assert imp.status_code == 200
    upload_meta = imp.json()
    assert upload_meta["mag_config"]["source"] == "video_job"
    assert upload_meta["mag_config"]["gain"] == 5

    # 3. Run vibration analysis on imported magnified video
    ana_resp = client.post("/api/analyses/run", json={
        "source_type": "upload",
        "source_id": upload_meta["id"],
        "target_roi": [0.15, 0.15, 0.7, 0.7],
        "part": "Motor",
        "label": "Motor 5x Baseline",
    })
    assert ana_resp.status_code == 200
    run_data = ana_resp.json()
    assert run_data["mag_config"]["source"] == "video_job"

    # 4. Train & save model
    tr = client.post("/api/ml/anomaly", json={"baseline_run_ids": [run_data["id"]], "epochs": 40, "window_s": 0.8})
    assert tr.status_code == 200
    saved = client.post("/api/ml/models/save", json={
        "trained_token": tr.json()["trained_token"],
        "name": "motor",
    }).json()
    assert saved["pipeline_config"]["mag_config"]["source"] == "video_job"

    # 5. Verify uploaded video -> automatically magnifies with saved settings!
    ver = client.post(
        f"/api/ml/models/{saved['id']}/verify-upload?filename=motor_verify.mp4",
        content=vid_verify.read_bytes(),
        headers={"Content-Type": "application/octet-stream"},
    )
    assert ver.status_code == 200
    ver_json = ver.json()
    assert ver_json["magnified_with_saved_settings"] is True
    assert ver_json["result"]["anomaly_pct"] > 25.0
    assert ver_json["result"]["match_pct"] < 75.0
