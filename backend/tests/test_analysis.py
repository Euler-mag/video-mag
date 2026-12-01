"""Tests for Method B subpixel tracking, camera-shake subtraction, Welch spectrum, slow-mo FPS override, and RPM reports."""
import csv
import io
from pathlib import Path

import cv2
import numpy as np
import pytest

from app import analysis as ana_mod


def _make_textured_patch(height: int, width: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(128.0, 42.0, (height, width)).astype(np.float32)
    base = cv2.GaussianBlur(base, (5, 5), 1.2)
    return np.clip(base, 20, 235).astype(np.float32)


def _write_synthetic_vibration_clip(
    path: Path,
    *,
    fps: float = 30.0,
    true_fps: float | None = None,
    duration_s: float = 6.0,
    vib_hz: float = 5.0,
    amp_x: float = 0.6,
    amp_y: float = 0.3,
    shake_hz: float = 1.2,
    shake_amp: float = 1.1,
    timestamps_path: Path | None = None,
) -> dict:
    """Create a synthetic video with a stationary background + vibrating housing + optional global camera shake."""
    eff_fps = true_fps or fps
    n_frames = int(round(duration_s * eff_fps))
    w, h = 256, 160
    bg_tex = _make_textured_patch(h, w, seed=11)
    housing_tex = _make_textured_patch(64, 64, seed=29)

    # Housing centered at (160, 80); stationary reference sits on the left half around (48, 80)
    hx0, hy0 = 132, 48

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    avi_path = path.with_suffix(".avi")
    writer = cv2.VideoWriter(str(avi_path), fourcc, float(fps), (w, h))
    assert writer.isOpened()

    ts_rows = []
    t0 = 1000.0
    rng = np.random.default_rng(99)
    for i in range(n_frames):
        # Slight realistic jitter if writing timestamps CSV
        jitter = float(rng.uniform(-0.002, 0.002)) if (timestamps_path is not None and i > 0) else 0.0
        t = i / eff_fps + jitter
        sx = shake_amp * np.sin(2.0 * np.pi * shake_hz * t) if shake_amp else 0.0
        sy = 0.5 * shake_amp * np.cos(2.0 * np.pi * shake_hz * t) if shake_amp else 0.0
        vx = amp_x * np.sin(2.0 * np.pi * vib_hz * t)
        vy = amp_y * np.cos(2.0 * np.pi * vib_hz * t)

        # Shift background by camera shake (sx, sy)
        m_bg = np.array([[1.0, 0.0, sx], [0.0, 1.0, sy]], dtype=np.float32)
        canvas = cv2.warpAffine(bg_tex, m_bg, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        # Shift housing patch by (sx + vx, sy + vy) and composite cleanly inside a 64x64 housing block
        m_h = np.array([[1.0, 0.0, sx + vx], [0.0, 1.0, sy + vy]], dtype=np.float32)
        shifted_h = cv2.warpAffine(housing_tex, m_h, (64, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        canvas[hy0 : hy0 + 64, hx0 : hx0 + 64] = shifted_h

        frame_u8 = np.rint(np.clip(canvas, 0, 255)).astype(np.uint8)
        bgr = cv2.cvtColor(frame_u8, cv2.COLOR_GRAY2BGR)
        writer.write(bgr)
        ts_rows.append((i, t0 + t, 0))
    writer.release()

    if timestamps_path is not None:
        with timestamps_path.open("w", encoding="utf-8", newline="") as f:
            cw = csv.writer(f)
            cw.writerow(["frame_index", "monotonic_s", "dropped_before"])
            for row in ts_rows:
                cw.writerow([row[0], f"{row[1]:.6f}", row[2]])

    return {
        "video": avi_path,
        "target_roi": [140 / w, 56 / h, 48 / w, 48 / h],
        "ref_roi": [24 / w, 56 / h, 48 / w, 48 / h],
    }


def test_tracker_cancels_camera_shake_and_recovers_exact_frequency_and_rms(tmp_path):
    ts_path = tmp_path / "timestamps.csv"
    fixture = _write_synthetic_vibration_clip(
        tmp_path / "motor_5hz.avi",
        fps=30.0,
        duration_s=6.0,
        vib_hz=5.0,
        amp_x=0.65,
        amp_y=0.35,
        shake_hz=1.2,
        shake_amp=1.2,
        timestamps_path=ts_path,
    )

    # Without reference subtraction, the 1.2 Hz camera shake dominates
    no_ref = ana_mod.track_video_displacements(
        fixture["video"],
        target_roi=fixture["target_roi"],
        reference_roi=None,
        timestamps_path=ts_path,
    )
    assert abs(no_ref["metrics"]["peak_hz"] - 1.2) < 0.25

    # With reference subtraction, 1.2 Hz shake is cancelled and 5.0 Hz housing vibration is recovered cleanly!
    with_ref = ana_mod.track_video_displacements(
        fixture["video"],
        target_roi=fixture["target_roi"],
        reference_roi=fixture["ref_roi"],
        timestamps_path=ts_path,
    )
    m = with_ref["metrics"]
    assert m["used_timestamps_csv"] is True
    assert abs(m["peak_hz"] - 5.0) < 0.2
    assert abs(m["peak_rpm_equiv"] - 300.0) < 12.0
    # Expected RMS for A_x=0.65, A_y=0.35 -> sqrt((0.65^2 + 0.35^2)/2) ≈ 0.522 px
    expected_rms = float(np.sqrt((0.65 ** 2 + 0.35 ** 2) / 2.0))
    assert expected_rms * 0.75 < m["rms_total_px"] < expected_rms * 1.25


def test_slow_mo_240fps_capture_override_recovers_50hz_bike_vibration(tmp_path):
    # Container says 30 FPS (like phone slow-mo MP4), true capture was 240 FPS, 3000 RPM = 50 Hz
    fixture = _write_synthetic_vibration_clip(
        tmp_path / "bike_3000rpm.avi",
        fps=30.0,
        true_fps=240.0,
        duration_s=1.2,
        vib_hz=50.0,
        amp_x=0.8,
        amp_y=0.2,
        shake_amp=0.0,
    )
    res = ana_mod.track_video_displacements(
        fixture["video"],
        target_roi=fixture["target_roi"],
        reference_roi=fixture["ref_roi"],
        capture_fps=240.0,
    )
    assert abs(res["metrics"]["peak_hz"] - 50.0) < 1.0
    assert abs(res["metrics"]["peak_rpm_equiv"] - 3000.0) < 60.0


def test_multi_run_rpm_report_and_csv_export(tmp_path, monkeypatch):
    monkeypatch.setattr(ana_mod, "ANALYSES_DIR", tmp_path)
    monkeypatch.setattr(ana_mod, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(ana_mod, "RUNS_DIR", tmp_path / "runs")

    for part, rpm, amp in [("Handlebar", 1500, 0.3), ("Handlebar", 3000, 0.9), ("Footpeg", 3000, 0.5)]:
        uid, dest = ana_mod.create_upload_slot(f"{part}_{rpm}.avi")
        fixture = _write_synthetic_vibration_clip(
            dest,
            fps=30.0,
            duration_s=3.0,
            vib_hz=4.0,
            amp_x=amp,
            amp_y=0.0,
            shake_amp=0.0,
        )
        ana_mod.save_upload_preview(uid, fixture["video"], f"{part}_{rpm}.avi")
        run = ana_mod.run_and_save_analysis(
            source_type="upload",
            source_id=uid,
            target_roi=fixture["target_roi"],
            reference_roi=fixture["ref_roi"],
            rpm=rpm,
            part=part,
        )
        assert ana_mod.analysis_csv_path(run["id"], "trace").is_file()
        assert ana_mod.analysis_csv_path(run["id"], "spectrum").is_file()

    # Also verify custom label is preserved when rpm is None
    uid_idle, dest_idle = ana_mod.create_upload_slot("idle_custom.avi")
    fix_idle = _write_synthetic_vibration_clip(dest_idle, fps=30.0, duration_s=2.0, vib_hz=4.0, amp_x=0.2, amp_y=0.0, shake_amp=0.0)
    ana_mod.save_upload_preview(uid_idle, fix_idle["video"], "idle_custom.avi")
    idle_run = ana_mod.run_and_save_analysis(
        source_type="upload",
        source_id=uid_idle,
        target_roi=fix_idle["target_roi"],
        rpm=None,
        part="Mirror",
        label="Custom Idle Mirror Check",
    )
    assert idle_run["label"] == "Custom Idle Mirror Check"

    listed = ana_mod.list_analyses()
    assert len(listed) == 4

    report_csv = ana_mod.build_rpm_report_csv()
    rows = list(csv.DictReader(io.StringIO(report_csv)))
    assert len(rows) == 3
    hb_rows = [r for r in rows if r["part"] == "Handlebar"]
    assert float(hb_rows[0]["rpm"]) == 1500.0
    assert float(hb_rows[1]["rpm"]) == 3000.0
    assert float(hb_rows[1]["rms_total_px"]) > float(hb_rows[0]["rms_total_px"]) * 2.0


def test_tracker_handles_1d_edge_aperture_without_spurious_perpendicular_jumps(tmp_path):
    """Regression test: a pure vertical stripe (zero vertical gradient) must not jump along Y on codec noise."""
    from app.evm import demo_frame

    avi_path = tmp_path / "demo_stripe.avi"
    w, h, fps = 640, 360, 30.0
    writer = cv2.VideoWriter(str(avi_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for i in range(180):
        writer.write(demo_frame(i / fps, width=w, height=h))
    writer.release()

    # ROI strictly inside the vertical stripe (x ~ 0.72, y in [0.3, 0.7]) where gy == 0
    res = ana_mod.track_video_displacements(avi_path, target_roi=[0.66, 0.30, 0.12, 0.40])
    m = res["metrics"]
    assert abs(m["peak_hz"] - 1.2) < 0.2
    assert m["rms_y_px"] < 0.02
    # 0.6 px sine wave -> expected RMS = 0.6 / sqrt(2) ≈ 0.424 px
    assert 0.30 < m["rms_x_px"] < 0.55
    assert 0.30 < m["rms_total_px"] < 0.55

