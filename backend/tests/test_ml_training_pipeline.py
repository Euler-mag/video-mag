"""Tests for the offline ML training pipeline (`ml/`): dataset parsing, auto-aligned ROI detection,
sensor CSV cross-validation, end-to-end synthetic training, checkpoint mirroring, and REST inference.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import analysis as ana_mod  # noqa: E402
from app import main as app_main  # noqa: E402
from app import ml_diagnostics as ml_mod  # noqa: E402
from ml.datasets.event_io import load_dat_events, summarize_ldv_txt, write_dat_events  # noqa: E402
from ml.datasets.mendeley_rotor import (  # noqa: E402
    detect_rotor_geometry,
    load_sensor_csv,
    parse_mendeley_stem,
    summarize_sensor_channels,
)
from ml.datasets.xjtu_dv_beam import XJTUDVBeamDataset, parse_xjtu_beam_stem  # noqa: E402
from ml.datasets.xjtu_dv_rotor import XJTUDVRotorDataset, parse_xjtu_rotor_stem  # noqa: E402
from ml.extract import deterministic_run_id, extract_dataset_parallel  # noqa: E402
from ml.train import (  # noqa: E402
    install_checkpoints,
    main as train_cli_main,
    train_mendeley_rotor,
    train_xjtu_dv_beam,
    train_xjtu_dv_rotor,
)


def _make_synthetic_rotor_frame(
    *,
    width: int = 640,
    height: int = 400,
    y_shaft_norm: float = 0.61,
    disk_x_norm: tuple[float, float] = (0.135, 0.208),
    shift_y_px: float = 0.0,
) -> np.ndarray:
    """Render a realistic synthetic rotor test-rig frame with optional vertical camera shift & vibration."""
    img = np.full((height, width), 175.0, dtype=np.float32)

    y_shaft = y_shaft_norm * height + shift_y_px
    # Horizontal shaft across full span (dark steel band with highlight)
    s_top = int(round(y_shaft - 0.025 * height))
    s_bot = int(round(y_shaft + 0.025 * height))
    img[max(0, s_top) : min(height, s_bot), :] = 45.0
    img[max(0, int(round(y_shaft - 2))) : min(height, int(round(y_shaft + 2))), :] = 125.0

    # Rotor disk extending above and below shaft
    dx0, dx1 = int(round(disk_x_norm[0] * width)), int(round(disk_x_norm[1] * width))
    d_top = int(round(y_shaft - 0.155 * height))
    d_bot = int(round(y_shaft + 0.155 * height))
    img[max(0, d_top) : min(height, d_bot), dx0:dx1] = 38.0

    # Stepped collar around x ~ 0.71
    cx0, cx1 = int(round(0.69 * width)), int(round(0.75 * width))
    img[max(0, s_top - 12) : min(height, s_bot + 12), cx0:cx1] = 35.0

    # Stationary magnetic base block below shaft (fixed relative to camera, does NOT vibrate with shift_y_px)
    b_top = int(round((y_shaft_norm + 0.255) * height))
    b_bot = min(height, int(round((y_shaft_norm + 0.37) * height)))
    bx0, bx1 = int(round(0.455 * width)), int(round(0.535 * width))
    if b_top < b_bot:
        img[b_top:b_bot, bx0:bx1] = 60.0
        # High-contrast texture inside magnetic base
        img[b_top + 4 : b_bot - 4 : 6, bx0 + 4 : bx1 - 4 : 6] = 160.0

    # Subpixel vertical shift on the rotor region using warpAffine for realistic smooth motion
    if abs(shift_y_px) > 1e-6:
        # Already shifted shaft/disk above by integer; apply fractional part to upper rotor band cleanly
        frac = shift_y_px - round(shift_y_px)
        if abs(frac) > 1e-6:
            m = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, frac]], dtype=np.float32)
            band_end = min(height, int(round((y_shaft_norm + 0.20) * height)))
            img[:band_end, :] = cv2.warpAffine(
                img[:band_end, :], m, (width, band_end), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )

    # Slight Gaussian blur so Sobel edges are smooth for subpixel LK tracking
    img = cv2.GaussianBlur(img, (3, 3), 0.7)
    u8 = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)


def _write_synthetic_rotor_clip(
    video_path: Path,
    sensor_path: Path,
    *,
    vib_hz: float,
    amp_px: float,
    y_shaft_norm: float = 0.61,
    n_frames: int = 300,
    true_fps: float = 500.0,
    container_fps: float = 100.0,
) -> None:
    w, h = 480, 300
    base_frame = _make_synthetic_rotor_frame(width=w, height=h, y_shaft_norm=y_shaft_norm)
    band_end = min(h, int(round((y_shaft_norm + 0.20) * h)))

    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), container_fps, (w, h))
    assert writer.isOpened()

    for i in range(n_frames):
        t = i / true_fps
        dy = amp_px * np.sin(2.0 * np.pi * vib_hz * t)
        frame = base_frame.copy()
        m = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, dy]], dtype=np.float32)
        frame[:band_end, :] = cv2.warpAffine(
            base_frame[:band_end, :], m, (w, band_end), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        writer.write(frame)
    writer.release()

    # Corresponding 1000 sps 4-channel sensor CSV
    n_sen = int(round((n_frames / true_fps) * 1000.0))
    ts = np.arange(n_sen, dtype=np.float64) / 1000.0
    sig = (amp_px * 0.25) * np.sin(2.0 * np.pi * vib_hz * ts)
    with sensor_path.open("w", newline="", encoding="utf-8") as handle:
        cw = csv.writer(handle)
        for v in sig:
            cw.writerow([f"{v * 1.1:.6f}", f"{v * 1.3:.6f}", f"{v * 1.2:.6f}", f"{v:.6f}"])


def test_parse_mendeley_stem_valid_and_invalid():
    s1 = parse_mendeley_stem("1000rpm-Unb1")
    assert s1["regime_type"] == "steady"
    assert s1["rpm"] == 1000.0
    assert s1["condition"] == "Unb1"
    assert s1["speed_class"] == "1000 RPM"

    r1 = parse_mendeley_stem("6s-Unb3")
    assert r1["regime_type"] == "ramp"
    assert r1["rpm"] is None
    assert r1["ramp_duration_s"] == 6.0
    assert r1["condition"] == "Unb3"
    assert r1["speed_class"] == "Ramp-Up"

    # Case normalization on mixed-case stems
    mixed = parse_mendeley_stem("1000RPM-unb2")
    assert mixed["condition"] == "Unb2"
    assert mixed["state_label"] == "1000rpm-Unb2"
    mixed_ramp = parse_mendeley_stem("4S-UNB1")
    assert mixed_ramp["condition"] == "Unb1"
    assert mixed_ramp["state_label"] == "4s-Unb1"

    with pytest.raises(ValueError, match="Unrecognized"):
        parse_mendeley_stem("random_video_name")


def test_detect_rotor_geometry_compensates_for_camera_vertical_shift():
    frame_unb1 = _make_synthetic_rotor_frame(y_shaft_norm=0.61)
    frame_unb2 = _make_synthetic_rotor_frame(y_shaft_norm=0.51)  # ~10% vertical shift like real Unb2 clips

    g1 = detect_rotor_geometry(frame_unb1)
    g2 = detect_rotor_geometry(frame_unb2)

    assert abs(g1["y_shaft_norm"] - 0.61) < 0.02
    assert abs(g2["y_shaft_norm"] - 0.51) < 0.02
    # Auto-aligned mid_shaft ROI tracks the vertical shift cleanly
    assert abs((g1["rois"]["mid_shaft"][1] - g2["rois"]["mid_shaft"][1]) - 0.10) < 0.025
    assert abs((g1["reference_roi"][1] - g2["reference_roi"][1]) - 0.10) < 0.025

    # Grayscale 2D input and smaller resolution must also work without OpenCV channel/slice errors
    gray_small = cv2.cvtColor(_make_synthetic_rotor_frame(width=240, height=160, y_shaft_norm=0.55), cv2.COLOR_BGR2GRAY)
    g_small = detect_rotor_geometry(gray_small)
    assert abs(g_small["y_shaft_norm"] - 0.55) < 0.04

    with pytest.raises(ValueError, match="too small"):
        detect_rotor_geometry(np.zeros((16, 16), dtype=np.uint8))


def test_sensor_csv_loading_and_edge_cases(tmp_path):
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("bad,data\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty or malformed"):
        load_sensor_csv(empty_csv)

    valid_csv = tmp_path / "valid.csv"
    ts = np.arange(1000, dtype=np.float64) / 1000.0
    sig = 0.15 * np.sin(2.0 * np.pi * 50.0 * ts)
    with valid_csv.open("w", newline="", encoding="utf-8") as handle:
        cw = csv.writer(handle)
        for v in sig:
            cw.writerow([v, v, v, v])
    summ = summarize_sensor_channels(valid_csv, fs_hz=1000.0)
    assert summ["samples"] == 1000
    assert abs(summ["channels"][3]["peak_hz"] - 50.0) < 1.0

    # Non-finite rows (NaN / Inf) must be filtered out instead of poisoning metrics
    nan_csv = tmp_path / "with_nan.csv"
    nan_csv.write_text("0.1,0.2,nan,0.4\n0.1,inf,0.3,0.4\n0.1,0.2,0.3,0.4\n", encoding="utf-8")
    clean = load_sensor_csv(nan_csv)
    assert clean.shape == (1, 4)
    assert np.all(np.isfinite(clean))


def test_end_to_end_mendeley_training_pipeline_and_rest_inference(tmp_path, monkeypatch):
    """Full pipeline test on a synthetic mini Mendeley dataset (isolated from .runtime & ml/checkpoints)."""
    ds_root = tmp_path / "mendeley_mini"
    raw_dir = ds_root / "Raw videos"
    sen_dir = ds_root / "Sensor data"
    raw_dir.mkdir(parents=True)
    sen_dir.mkdir(parents=True)

    # Create 9 steady-state clips (3 speeds x 3 unbalance, with Unb2 vertically shifted!) + 1 ramp clip
    specs = [
        ("1000rpm-Unb1", 16.67, 0.20, 0.61, 350),
        ("1000rpm-Unb2", 16.67, 0.24, 0.51, 350),
        ("1000rpm-Unb3", 16.67, 0.28, 0.61, 350),
        ("2000rpm-Unb1", 33.33, 1.10, 0.61, 350),
        ("2000rpm-Unb2", 33.33, 1.45, 0.51, 350),
        ("2000rpm-Unb3", 33.33, 1.30, 0.61, 350),
        ("3000rpm-Unb1", 50.00, 0.18, 0.61, 350),
        ("3000rpm-Unb2", 50.00, 0.28, 0.51, 350),
        ("3000rpm-Unb3", 50.00, 0.38, 0.61, 350),
        ("4s-Unb1", 35.50, 0.90, 0.51, 500),
    ]
    for stem, hz, amp, y_norm, n_f in specs:
        _write_synthetic_rotor_clip(
            raw_dir / f"{stem}.avi",
            sen_dir / f"{stem}.csv",
            vib_hz=hz,
            amp_px=amp,
            y_shaft_norm=y_norm,
            n_frames=n_f,
        )

    runs_dir = tmp_path / "runs"
    models_dir = tmp_path / "models"
    artifacts_dir = tmp_path / "artifacts"
    checkpoints_dir = tmp_path / "checkpoints"

    report = train_mendeley_rotor(
        dataset_dir=ds_root,
        roi_preset="mid_shaft",
        window_s=0.5,
        workers=2,
        runs_dir=runs_dir,
        models_dir=models_dir,
        artifacts_dir=artifacts_dir,
        checkpoints_dir=checkpoints_dir,
    )

    assert report["n_clips"] == 10
    assert report["n_steady"] == 9
    assert report["n_ramp"] == 1
    assert report["window_s"] == report["saved_models"][0]["window_s"]
    assert len(report["ramp_classifier_eval"]["resonance"]) == 1
    assert len(report["ramp_classifier_eval"]["speed"]) == 1
    assert report["sensor_cross_validation"]["optical_vs_sensor_s4_rms_pearson_r"] > 0.95
    assert report["classifiers"]["speed_3class"]["holdout"]["test_accuracy_pct"] >= 90.0
    assert report["classifiers"]["speed_3class"]["logo_cv"]["video_accuracy_pct"] == 100.0
    assert report["classifiers"]["resonance_2class"]["logo_cv"]["video_accuracy_pct"] == 100.0
    assert len(report["saved_models"]) == 5
    assert (artifacts_dir / "training_report.md").is_file()
    assert (artifacts_dir / "training_report.json").is_file()
    assert (artifacts_dir / "extraction_manifest.json").is_file()

    # Check deterministic run IDs & mirrored checkpoints
    rid_2000 = deterministic_run_id("mendeley_rotor", "mid_shaft", "2000rpm-Unb2")
    assert (runs_dir / rid_2000 / "result.json").is_file()
    for m in report["saved_models"]:
        assert (checkpoints_dir / m["file_name"]).is_file()
        assert (checkpoints_dir / f"{m['id']}.json").is_file()

    # Verify Video Mag FastAPI REST endpoints list and execute inference on all 5 trained models
    monkeypatch.setattr(ana_mod, "RUNS_DIR", runs_dir)
    monkeypatch.setattr(ml_mod, "MODELS_DIR", models_dir)
    client = TestClient(app_main.app)

    ana_resp = client.get("/api/analyses")
    assert ana_resp.status_code == 200
    assert len(ana_resp.json()["analyses"]) == 10

    mod_resp = client.get("/api/ml/models")
    assert mod_resp.status_code == 200
    listed_models = mod_resp.json()["models"]
    assert len(listed_models) == 5

    speed_model = next(m for m in listed_models if "Speed Classifier" in m["name"])
    pred_speed = client.post(f"/api/ml/models/{speed_model['id']}/predict", json={"run_id": rid_2000})
    assert pred_speed.status_code == 200
    assert pred_speed.json()["result"]["prediction"]["predicted_class"] == "2000 RPM"

    ae_model = next(m for m in listed_models if "Nominal 3000 RPM" in m["name"])
    pred_ae = client.post(f"/api/ml/models/{ae_model['id']}/predict", json={"run_id": rid_2000})
    assert pred_ae.status_code == 200
    assert pred_ae.json()["result"]["verdict"] == "anomaly_detected"

    # Re-running training must be idempotent (no duplicate runs or duplicate saved checkpoints)
    report2 = train_mendeley_rotor(
        dataset_dir=ds_root,
        roi_preset="mid_shaft",
        window_s=0.5,
        workers=1,
        runs_dir=runs_dir,
        models_dir=models_dir,
        artifacts_dir=artifacts_dir,
        checkpoints_dir=checkpoints_dir,
    )
    assert len(report2["saved_models"]) == 5
    assert len(client.get("/api/ml/models").json()["models"]) == 5
    assert len(client.get("/api/analyses").json()["analyses"]) == 10


    # Test install_checkpoints into a brand-new empty models directory (fresh clone workflow)
    fresh_models_dir = tmp_path / "fresh_models"
    installed = install_checkpoints(checkpoints_dir=checkpoints_dir, models_dir=fresh_models_dir)
    assert len(installed) == 5
    monkeypatch.setattr(ml_mod, "MODELS_DIR", fresh_models_dir)
    assert len(client.get("/api/ml/models").json()["models"]) == 5


def test_extract_cache_invalidation_and_corrupt_recovery(tmp_path):
    """Extraction cache must re-run when ROI changes, spectrum.csv is missing, or result.json is corrupted."""
    from ml.datasets.mendeley_rotor import MendeleyRotorDataset

    ds_root = tmp_path / "cache_test"
    raw_dir = ds_root / "Raw videos"
    sen_dir = ds_root / "Sensor data"
    raw_dir.mkdir(parents=True)
    sen_dir.mkdir(parents=True)
    _write_synthetic_rotor_clip(
        raw_dir / "1000rpm-Unb1.avi", sen_dir / "1000rpm-Unb1.csv", vib_hz=16.67, amp_px=0.30, n_frames=120
    )

    runs_dir = tmp_path / "runs"
    ds1 = MendeleyRotorDataset(root_dir=ds_root, roi_preset="mid_shaft")
    s1 = ds1.discover()
    out1 = extract_dataset_parallel(s1, runs_dir=runs_dir, roi_preset="mid_shaft", workers=1)
    assert out1[0]["cached"] is False

    # Same parameters -> cache hit
    out2 = extract_dataset_parallel(s1, runs_dir=runs_dir, roi_preset="mid_shaft", workers=1)
    assert out2[0]["cached"] is True

    # Missing spectrum.csv -> cache miss & re-extract
    run_dir = runs_dir / out1[0]["run_id"]
    (run_dir / "spectrum.csv").unlink()
    out3 = extract_dataset_parallel(s1, runs_dir=runs_dir, roi_preset="mid_shaft", workers=1)
    assert out3[0]["cached"] is False
    assert (run_dir / "spectrum.csv").is_file()

    # Corrupted result.json -> recovers cleanly via re-extract
    (run_dir / "result.json").write_text("{corrupt json", encoding="utf-8")
    out4 = extract_dataset_parallel(s1, runs_dir=runs_dir, roi_preset="mid_shaft", workers=1)
    assert out4[0]["cached"] is False

    # Changed custom ROI under same preset -> cache miss & updated ROI persisted
    ds_custom = MendeleyRotorDataset(root_dir=ds_root, target_roi=[0.42, 0.56, 0.10, 0.09])
    s_custom = ds_custom.discover()
    out5 = extract_dataset_parallel(s_custom, runs_dir=runs_dir, roi_preset="custom", workers=1)
    assert out5[0]["cached"] is False
    assert out5[0]["target_roi"] == [0.42, 0.56, 0.10, 0.09]


def test_partial_dataset_and_window_validation(tmp_path):
    """window_s validation and partial dataset fallback baseline_clips must never lie or crash."""
    ds_root = tmp_path / "partial"
    raw_dir = ds_root / "Raw videos"
    sen_dir = ds_root / "Sensor data"
    raw_dir.mkdir(parents=True)
    sen_dir.mkdir(parents=True)
    # Only 2 clips, no 3000rpm-Unb1 and no 2000rpm
    _write_synthetic_rotor_clip(raw_dir / "1000rpm-Unb1.avi", sen_dir / "1000rpm-Unb1.csv", vib_hz=16.67, amp_px=0.25, n_frames=350)
    _write_synthetic_rotor_clip(raw_dir / "1000rpm-Unb2.avi", sen_dir / "1000rpm-Unb2.csv", vib_hz=16.67, amp_px=0.40, n_frames=350)

    with pytest.raises(ValueError, match="window_s"):
        train_mendeley_rotor(dataset_dir=ds_root, window_s=0.1)

    report = train_mendeley_rotor(
        dataset_dir=ds_root,
        window_s=0.35,
        workers=1,
        runs_dir=tmp_path / "runs",
        models_dir=tmp_path / "models",
        artifacts_dir=tmp_path / "artifacts",
        checkpoints_dir=tmp_path / "checkpoints",
    )
    # Fallback baseline_clips must reflect the actual clip used ('1000rpm-Unb1'), never hardcoded '3000rpm-Unb1'
    assert report["autoencoders"]["nominal_3000_unb1"]["baseline_clips"] == ["1000rpm-Unb1"]
    assert report["autoencoders"]["non_resonant_unb1"]["baseline_clips"] == ["1000rpm-Unb1"]
    assert "unbalance_3class" in report["classifiers"]
    assert "speed_3class" not in report["classifiers"]
    assert "resonance_2class" not in report["classifiers"]


def test_dataset_adapter_error_paths(tmp_path):
    from ml.datasets.mendeley_rotor import MendeleyRotorDataset

    with pytest.raises(ValueError, match="Unknown roi_preset"):
        MendeleyRotorDataset(root_dir=tmp_path, roi_preset="nonexistent_preset")

    # Missing Raw videos directory
    with pytest.raises(FileNotFoundError, match="Raw videos"):
        MendeleyRotorDataset(root_dir=tmp_path).discover()

    # Empty Raw videos directory
    (tmp_path / "Raw videos").mkdir()
    with pytest.raises(FileNotFoundError, match="No .avi files"):
        MendeleyRotorDataset(root_dir=tmp_path).discover()


def _write_synthetic_beam_dat_and_ldv(
    dat_path: Path,
    ldv_path: Path,
    *,
    vib_hz: float = 6.75,
    lights_on: bool = False,
    setup_scale: float = 1.0,
    duration_s: float = 4.0,
) -> None:
    """Create a synthetic Event2D H-beam .dat file and paired 256 Hz LDV .txt file."""
    fs = 256.0
    n_bins = int(round(duration_s * fs))
    ts = np.arange(n_bins, dtype=np.float64) / fs
    vel = np.cos(2.0 * np.pi * vib_hz * ts)

    # Beam edge events in upper-beam ROI x in [520..650], y in [80..260]
    n_ev = max(8, int(round(16 * setup_scale)))
    beam_pol = (vel >= 0).astype(np.int8)
    t_beam = np.repeat(ts + 0.0005, n_ev)
    x_beam = np.tile(np.linspace(540.0, 620.0, n_ev), n_bins)
    y_beam = np.tile(np.linspace(100.0, 240.0, n_ev), n_bins)
    p_beam = np.repeat(beam_pol, n_ev)

    if lights_on:
        # Realistic 100 Hz global AC lighting flicker (~600 events/bin like real XJTU-DV-Beam)
        n_flick = int(round(600 * setup_scale))
        flick_pol = (np.sin(2.0 * np.pi * 100.0 * ts) >= 0).astype(np.int8)
        t_all = np.concatenate([t_beam, np.repeat(ts + 0.001, n_flick)])
        x_all = np.concatenate([x_beam, np.full(n_bins * n_flick, 320.0)])
        y_all = np.concatenate([y_beam, np.full(n_bins * n_flick, 480.0)])
        p_all = np.concatenate([p_beam, np.repeat(flick_pol, n_flick)])
    else:
        t_all, x_all, y_all, p_all = t_beam, x_beam, y_beam, p_beam

    write_dat_events(
        dat_path,
        t_all,
        x_all,
        y_all,
        p_all,
        height=720,
        width=1280,
    )

    ldv_lines = [
        "Source File Name:\tScan\n",
        "Signal:\tTime - Vib Velocity - Samples\n",
        "\n",
        "Time\tTime Signal\n",
        "[ s ]\t[ m/s ]\n",
    ]
    for t_val, v_val in zip(ts, 0.35 * vel):
        ldv_lines.append(f"{t_val:.8f}\t{v_val:.8f}\n")
    ldv_path.parent.mkdir(parents=True, exist_ok=True)
    ldv_path.write_text("".join(ldv_lines), encoding="utf-8")


def _write_synthetic_rotor_dat(
    dat_path: Path,
    *,
    rpm: float,
    amp_x: float,
    amp_y: float,
    hf_amp: float = 0.0,
    shuffle_packets: bool = False,
    duration_s: float = 3.5,
) -> None:
    """Create a synthetic Event2D rotor .dat stream (optionally with out-of-order packets like Ball)."""
    fs = 1000.0
    n_bins = int(round(duration_s * fs))
    ts = np.arange(n_bins, dtype=np.float64) / fs
    f1x = rpm / 60.0
    x_pos = 320.0 + amp_x * np.sin(2.0 * np.pi * f1x * ts) + hf_amp * np.sin(2.0 * np.pi * 190.0 * ts)
    y_pos = 240.0 + amp_y * np.cos(2.0 * np.pi * f1x * ts) + hf_amp * np.sin(2.0 * np.pi * 240.0 * ts)
    pol = (np.arange(n_bins) % 2).astype(np.int8)

    if shuffle_packets:
        # Simulate minor ~3 ms non-monotonic packet disorder while keeping (t, x, y, p) paired
        perm = np.arange(n_bins)
        for i in range(0, n_bins - 4, 4):
            perm[i], perm[i + 3] = perm[i + 3], perm[i]
        ts, x_pos, y_pos, pol = ts[perm], x_pos[perm], y_pos[perm], pol[perm]

    write_dat_events(dat_path, ts, x_pos, y_pos, pol, height=480, width=640)


def test_xjtu_parsers_and_event_io_edge_cases(tmp_path):
    # Beam parser handles both normal spelling and upstream typo 'On_set1_trai4'
    b1 = parse_xjtu_beam_stem("Off_set2_trail3")
    assert b1["lighting"] == "Off"
    assert b1["setup"] == "set2"
    assert b1["canonical_id"] == "Off_set2_trail3"

    b_typo = parse_xjtu_beam_stem("On_set1_trai4")
    assert b_typo["lighting"] == "On"
    assert b_typo["canonical_id"] == "On_set1_trail4"

    with pytest.raises(ValueError, match="Unrecognized"):
        parse_xjtu_beam_stem("bad_beam_file")

    # Rotor parser handles case normalization and rejects unknown classes
    r1 = parse_xjtu_rotor_stem("angle2_ball_2000")
    assert r1["angle"] == "angle2"
    assert r1["fault_class"] == "Ball"
    assert r1["health_binary"] == "Faulty"
    assert r1["rpm"] == 2000.0

    r_ok = parse_xjtu_rotor_stem("angle1_Healthy_1000")
    assert r_ok["health_binary"] == "Healthy"

    with pytest.raises(ValueError, match="Unrecognized"):
        parse_xjtu_rotor_stem("angle1_Crack_1000")

    # Empty .dat and malformed LDV must raise clear ValueErrors
    empty_dat = tmp_path / "empty.dat"
    empty_dat.write_bytes(b"% Version 2\n\x00\x08")
    with pytest.raises(ValueError, match="zero events"):
        load_dat_events(empty_dat)

    # Non-positive max_duration_s must fail clearly
    valid_dat = tmp_path / "valid.dat"
    t_base = np.linspace(0.0, 4.0, 4000, dtype=np.float64)
    # Inject a realistic Prophesee 24-bit clock jump (+2^24 us minus ~2 ms disorder) mid-stream like Ball
    t_with_jump = t_base.copy()
    t_with_jump[1500:] += (16_777_216 - 2015) * 1e-6
    write_dat_events(
        valid_dat,
        t_with_jump,
        np.full_like(t_with_jump, 320.0),
        np.full_like(t_with_jump, 240.0),
        np.ones(len(t_with_jump), dtype=np.int8),
        height=480,
        width=640,
    )
    with pytest.raises(ValueError, match="max_duration_s"):
        load_dat_events(valid_dat, max_duration_s=0.0)

    # 24-bit clock jump must be repaired so max_duration_s=3.5 keeps full 3.5 s instead of truncating at 1.5 s
    t_repaired, _, _, _, hw = load_dat_events(valid_dat, max_duration_s=3.5)
    assert hw == (480, 640)
    assert 3.45 <= float(t_repaired.max()) <= 3.501
    assert len(t_repaired) >= 3400

    bad_ldv = tmp_path / "bad.txt"
    bad_ldv.write_text("Header only\nno numbers\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty or malformed"):
        summarize_ldv_txt(bad_ldv)

    # Missing directories
    with pytest.raises(FileNotFoundError, match="DV directory"):
        XJTUDVBeamDataset(root_dir=tmp_path).discover()
    with pytest.raises(FileNotFoundError, match="Data directory"):
        XJTUDVRotorDataset(root_dir=tmp_path).discover()


def test_end_to_end_xjtu_dv_beam_and_rotor_pipelines(tmp_path, monkeypatch):
    """End-to-end synthetic tests for XJTU-DV-Beam and XJTU-DV-Rotor + FastAPI inference."""
    # 1. Mini XJTU-DV-Beam dataset (with On_set1_trai4 typo!)
    beam_root = tmp_path / "XJTU-DV-Beam"
    beam_specs = [
        ("Off_set1_trail1", "Off_set1_trail1", False, 1.0),
        ("Off_set1_trail2", "Off_set1_trail2", False, 1.0),
        ("Off_set2_trail1", "Off_set2_trail1", False, 1.8),
        ("Off_set2_trail2", "Off_set2_trail2", False, 1.8),
        ("On_set1_trai4", "On_set1_trail4", True, 1.0),
        ("On_set1_trail2", "On_set1_trail2", True, 1.0),
        ("On_set2_trail1", "On_set2_trail1", True, 1.8),
        ("On_set2_trail2", "On_set2_trail2", True, 1.8),
    ]
    for dat_stem, ldv_stem, lights_on, scale in beam_specs:
        _write_synthetic_beam_dat_and_ldv(
            beam_root / "DV" / f"{dat_stem}.dat",
            beam_root / "LDV" / f"{ldv_stem}.txt",
            lights_on=lights_on,
            setup_scale=scale,
        )

    runs_dir = tmp_path / "runs"
    models_dir = tmp_path / "models"
    beam_report = train_xjtu_dv_beam(
        dataset_dir=beam_root,
        window_s=0.8,
        workers=1,
        runs_dir=runs_dir,
        models_dir=models_dir,
        artifacts_dir=tmp_path / "art_beam",
        checkpoints_dir=tmp_path / "ckpt_beam",
    )
    assert beam_report["n_clips"] == 8
    assert beam_report["ldv_cross_validation"]["trials_compared"] == 8
    assert beam_report["ldv_cross_validation"]["median_peak_diff_hz"] <= 0.5
    assert len(beam_report["saved_models"]) == 3
    assert beam_report["classifiers"]["lighting_2class"]["holdout"]["test_accuracy_pct"] >= 90.0
    assert (tmp_path / "art_beam" / "training_report.md").is_file()

    # 2. Mini XJTU-DV-Rotor dataset (with out-of-order Ball packets!)
    rotor_root = tmp_path / "XJTU-DV-Rotor"
    rotor_specs = [
        ("Healthy", "angle1", 1000, 25.0, 15.0, 0.0, False),
        ("Healthy", "angle2", 1000, 27.0, 16.0, 0.0, False),
        ("Healthy", "angle1", 2000, 22.0, 14.0, 0.0, False),
        ("Healthy", "angle2", 2000, 24.0, 15.0, 0.0, False),
        ("Ball", "angle1", 1000, 55.0, 22.0, 8.0, True),
        ("Ball", "angle2", 1000, 58.0, 24.0, 8.5, True),
        ("Ball", "angle1", 2000, 50.0, 20.0, 9.0, True),
        ("Ball", "angle2", 2000, 52.0, 21.0, 9.5, True),
    ]
    for fault, angle, rpm, ax, ay, hf, shuf in rotor_specs:
        _write_synthetic_rotor_dat(
            rotor_root / "Data" / fault / f"{angle}_{fault}_{rpm}.dat",
            rpm=float(rpm),
            amp_x=ax,
            amp_y=ay,
            hf_amp=hf,
            shuffle_packets=shuf,
        )

    rotor_report = train_xjtu_dv_rotor(
        dataset_dir=rotor_root,
        window_s=0.8,
        workers=1,
        runs_dir=runs_dir,
        models_dir=models_dir,
        artifacts_dir=tmp_path / "art_rotor",
        checkpoints_dir=tmp_path / "ckpt_rotor",
    )
    assert rotor_report["n_clips"] == 8
    assert rotor_report["median_1x_peak_err_hz"] <= 0.5
    assert len(rotor_report["saved_models"]) == 5
    assert rotor_report["classifiers"]["speed_2class"]["holdout"]["test_accuracy_pct"] == 100.0
    assert rotor_report["classifiers"]["bearing_fault_4class"]["holdout"]["test_accuracy_pct"] >= 90.0
    assert (tmp_path / "art_rotor" / "training_report.md").is_file()

    # 3. Verify all 8 saved models (3 Beam + 5 Rotor) work over FastAPI REST API
    monkeypatch.setattr(ana_mod, "RUNS_DIR", runs_dir)
    monkeypatch.setattr(ml_mod, "MODELS_DIR", models_dir)
    client = TestClient(app_main.app)

    models_resp = client.get("/api/ml/models")
    assert models_resp.status_code == 200
    assert len(models_resp.json()["models"]) == 8

    spd_model = next(m for m in models_resp.json()["models"] if m["name"] == "XJTU-DV-Rotor Speed Classifier (1000/2000 RPM)")
    rid_ball_2000 = deterministic_run_id("xjtu_dv_rotor", "event_centroid", "angle1_Ball_2000")
    pred_resp = client.post(f"/api/ml/models/{spd_model['id']}/predict", json={"run_id": rid_ball_2000})
    assert pred_resp.status_code == 200
    assert pred_resp.json()["result"]["prediction"]["predicted_class"] == "2000 RPM"

    # Verify detected_roi metadata is persisted and extraction_params change invalidates cache
    detail_resp = client.get(f"/api/analyses/{rid_ball_2000}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert isinstance(detail.get("detected_roi"), list) and len(detail["detected_roi"]) == 4
    assert detail.get("extraction_params", {}).get("extractor") == "xjtu_dv_rotor"

    # Changing max_duration_s must invalidate the cached extraction automatically
    ds_short = XJTUDVRotorDataset(root_dir=rotor_root, max_duration_s=2.5)
    s_ball = [s for s in ds_short.discover() if s.sample_id == "angle1_Ball_2000"]
    re_out = extract_dataset_parallel(s_ball, runs_dir=runs_dir, roi_preset="event_centroid", workers=1)
    assert re_out[0]["cached"] is False
    assert abs(re_out[0]["metrics"]["duration_s"] - 2.5) < 0.05


def test_list_analyses_default_limit_and_cli_install_all_checkpoints(tmp_path, monkeypatch):
    """GET /api/analyses must return >50 runs (so Mendeley+Beam+Rotor are all visible) and CLI --install-checkpoints must install all 3 datasets."""
    # Create 65 lightweight fake analysis records to verify default limit > 50 and ?limit= query param
    runs_dir = tmp_path / "many_runs"
    runs_dir.mkdir()
    import json
    for i in range(65):
        rid = f"{i:032x}"
        rdir = runs_dir / rid
        rdir.mkdir()
        (rdir / "result.json").write_text(
            json.dumps({
                "id": rid,
                "created": 1000.0 + i,
                "label": f"Run {i}",
                "part": "Test",
                "rpm": None,
                "source_name": f"run_{i}.dat",
                "metrics": {},
                "peaks": [],
            }),
            encoding="utf-8",
        )

    monkeypatch.setattr(ana_mod, "RUNS_DIR", runs_dir)
    client = TestClient(app_main.app)
    resp_all = client.get("/api/analyses")
    assert resp_all.status_code == 200
    assert len(resp_all.json()["analyses"]) == 65

    resp_lim = client.get("/api/analyses?limit=10")
    assert resp_lim.status_code == 200
    assert len(resp_lim.json()["analyses"]) == 10

    # Verify CLI `--dataset all --install-checkpoints` into a clean MODELS_DIR installs all 13 checked-in models
    fresh_models = tmp_path / "cli_models"
    monkeypatch.setattr(ml_mod, "MODELS_DIR", fresh_models)
    rc = train_cli_main(["--dataset", "all", "--install-checkpoints"])
    assert rc == 0
    installed = client.get("/api/ml/models").json()["models"]
    assert len(installed) == 13
