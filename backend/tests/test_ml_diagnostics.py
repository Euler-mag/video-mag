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
