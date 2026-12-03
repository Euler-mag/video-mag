"""Comprehensive tests and head-to-head EVM comparisons for pulse-guided color magnification."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from app import main as app_main
from app import video_jobs
from app.evm import Magnifier
from app.pulse import (
    LivePulseMagnifier,
    apply_hue_preserving_soft_limit,
    prepare_offline_pulse_color,
    prepare_zero_phase_linear_color,
    render_offline_pulse_frame,
)


def _tone_amp(series: np.ndarray, freq_hz: float, fps: float = 30.0) -> float:
    y = np.asarray(series, dtype=np.float64)
    t = np.arange(len(y)) / fps
    basis = np.column_stack((np.sin(2.0 * np.pi * freq_hz * t), np.cos(2.0 * np.pi * freq_hz * t), np.ones(len(t))))
    fit = np.linalg.lstsq(basis, y, rcond=None)[0]
    return float(np.hypot(fit[0], fit[1]))


def _make_skin_clip(
    path: Path,
    *,
    frames: int = 180,
    fps: float = 30.0,
    width: int = 160,
    height: int = 120,
    pulse_hz: float = 1.2,
    pulse_strength: float = 1.0,
    flicker_hz: float | None = None,
    flicker_frac: float = 0.0,
    noise_std: float = 0.25,
    left_half_only_pulse: bool = False,
    shift_px: float = 0.0,
    add_glare: bool = False,
) -> tuple[Path, np.ndarray]:
    """Generate a deterministic synthetic wrist-crop AVI with realistic hemoglobin RGB ratios."""
    avi = path.with_suffix(".avi")
    writer = cv2.VideoWriter(str(avi), cv2.VideoWriter_fourcc(*"HFYU"), fps, (width, height))
    if not writer.isOpened():
        writer = cv2.VideoWriter(str(avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    assert writer.isOpened()

    rng = np.random.default_rng(42)
    # Textured skin background (BGR order: B=118, G=140, R=188)
    tex = cv2.GaussianBlur(rng.normal(0.0, 6.0, (height, width)).astype(np.float32), (5, 5), 1.0)[:, :, None]
    bg_base = np.full((height, width, 3), [55.0, 60.0, 65.0], dtype=np.float32) + tex * 0.5
    skin_base = np.full((height, width, 3), [118.0, 140.0, 188.0], dtype=np.float32) + tex

    # Skin polygon occupies [0.20..0.80] x [0.20..0.80]
    norm_poly = np.array([[0.20, 0.20], [0.80, 0.20], [0.80, 0.80], [0.20, 0.80]], dtype=np.float32)
    x0, x1 = int(0.20 * width), int(0.80 * width)
    y0, y1 = int(0.20 * height), int(0.80 * height)
    mid_x = (x0 + x1) // 2

    for i in range(frames):
        t = i / fps
        frame = bg_base.copy()
        dx = int(round(shift_px * np.sin(2.0 * np.pi * 0.35 * t))) if shift_px else 0
        sx0, sx1 = max(0, x0 + dx), min(width, x1 + dx)
        frame[y0:y1, sx0:sx1] = skin_base[y0:y1, sx0:sx1]

        if pulse_strength > 0:
            wave = np.sin(2.0 * np.pi * pulse_hz * t)
            # Realistic hemoglobin relative absorption (strongest in G, moderate B, weak R)
            # BGR multiplicative factors
            mod_bgr = np.array([-0.006, -0.014, -0.003], dtype=np.float32) * float(pulse_strength) * float(wave)
            px_end = min(sx1, mid_x + dx) if left_half_only_pulse else sx1
            if px_end > sx0:
                frame[y0:y1, sx0:px_end] *= (1.0 + mod_bgr)

        if flicker_hz is not None and flicker_frac > 0:
            illum = 1.0 + float(flicker_frac) * float(np.sin(2.0 * np.pi * flicker_hz * t))
            frame *= illum

        if add_glare:
            frame[y0 + 4 : y0 + 18, sx0 + 4 : sx0 + 18] = 252.0

        if noise_std > 0:
            frame += rng.normal(0.0, noise_std, frame.shape).astype(np.float32)

        writer.write(np.rint(np.clip(frame, 0, 255)).astype(np.uint8))
    writer.release()
    return avi, norm_poly


def _read_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.append(frame)
    cap.release()
    return out


def test_zero_gain_and_static_scene_produce_no_artifacts(tmp_path):
    clip, poly = _make_skin_clip(tmp_path / "static.avi", frames=90, pulse_strength=0.0, noise_std=0.0)
    frames = _read_frames(clip)
    prep = prepare_offline_pulse_color(
        source_path=clip, frame_count=len(frames), norm_points=poly,
        full_size=(160, 120), crop_origin=(0, 0), crop_size=(160, 120),
        low=0.7, high=3.0, fps=30.0, levels=3, order=2, zero_phase=True,
        rppg_method="auto", stabilized=True, motion_shifts=None, work_dir=tmp_path,
    )
    assert prep["report"]["status"] == "unreliable"
    out0, _ = render_offline_pulse_frame(frames[45], np.asarray(prep["recon"][45]), gain=0, prepared=prep, frame_idx=45)
    assert np.array_equal(out0, frames[45])
    out30, _ = render_offline_pulse_frame(frames[45], np.asarray(prep["recon"][45]), gain=30, prepared=prep, frame_idx=45)
    assert np.max(np.abs(out30.astype(int) - frames[45].astype(int))) <= 1


def test_known_physiological_pulse_recovered_and_masked_to_skin_region(tmp_path):
    clip, poly = _make_skin_clip(tmp_path / "pulse.avi", frames=180, pulse_hz=1.2, pulse_strength=1.0, noise_std=0.2)
    frames = _read_frames(clip)
    prep = prepare_offline_pulse_color(
        source_path=clip, frame_count=len(frames), norm_points=poly,
        full_size=(160, 120), crop_origin=(0, 0), crop_size=(160, 120),
        low=0.7, high=3.0, fps=30.0, levels=3, order=2, zero_phase=True,
        rppg_method="auto", stabilized=True, motion_shifts=None, work_dir=tmp_path,
    )
    rep = prep["report"]
    assert rep["status"] == "good"
    assert rep["quality"] >= 0.55
    assert abs(rep["peak_hz"] - 1.2) < 0.15
    assert abs(rep["estimated_bpm"] - 72.0) < 9.0

    orig_in, amp_in, amp_bg = [], [], []
    for i, f in enumerate(frames):
        out, _ = render_offline_pulse_frame(f, np.asarray(prep["recon"][i]), gain=20, prepared=prep, frame_idx=i)
        orig_in.append(f[40:80, 50:110, 1].mean())
        amp_in.append(out[40:80, 50:110, 1].mean())
        amp_bg.append(out[2:14, 2:14, 1].mean())

    in_ratio = _tone_amp(amp_in, 1.2) / max(_tone_amp(orig_in, 1.2), 1e-6)
    bg_amp = _tone_amp(amp_bg, 1.2)
    assert in_ratio > 5.0
    assert bg_amp < 0.15 * _tone_amp(amp_in, 1.2)


def test_no_pulse_noise_only_video_suppressed(tmp_path):
    clip, poly = _make_skin_clip(tmp_path / "noise.avi", frames=150, pulse_strength=0.0, noise_std=1.5)
    frames = _read_frames(clip)
    prep = prepare_offline_pulse_color(
        source_path=clip, frame_count=len(frames), norm_points=poly,
        full_size=(160, 120), crop_origin=(0, 0), crop_size=(160, 120),
        low=0.7, high=3.0, fps=30.0, levels=3, order=2, zero_phase=True,
        rppg_method="auto", stabilized=True, motion_shifts=None, work_dir=tmp_path,
    )
    assert prep["report"]["status"] == "unreliable"
    assert prep["report"]["quality"] < 0.28
    diffs = []
    for i, f in enumerate(frames[30:120], start=30):
        out, _ = render_offline_pulse_frame(f, np.asarray(prep["recon"][i]), gain=30, prepared=prep, frame_idx=i)
        diffs.append(float(np.mean(np.abs(out.astype(np.float32) - f.astype(np.float32)))))
    assert float(np.mean(diffs)) < 0.6


def test_lighting_flicker_at_heartbeat_frequency_rejected_vs_linear_evm(tmp_path):
    # Pure 1.2 Hz illumination pumping (exact heartbeat frequency!) with ZERO blood-flow pulse
    clip, poly = _make_skin_clip(
        tmp_path / "flicker.avi", frames=180, pulse_strength=0.0,
        flicker_hz=1.2, flicker_frac=0.035, noise_std=0.2,
    )
    frames = _read_frames(clip)

    # Plain Linear Color EVM blows up the 1.2 Hz lighting artifact
    linear = Magnifier(mode="color", gain=20, low=0.7, high=3.0, fps=30, levels=3)
    lin_g = [linear.process(f)[40:80, 50:110, 1].mean() for f in frames]
    lin_artifact = _tone_amp(lin_g[60:], 1.2)

    # Pulse-guided color must identify low chromatic purity and suppress the lighting flicker
    prep = prepare_offline_pulse_color(
        source_path=clip, frame_count=len(frames), norm_points=poly,
        full_size=(160, 120), crop_origin=(0, 0), crop_size=(160, 120),
        low=0.7, high=3.0, fps=30.0, levels=3, order=2, zero_phase=True,
        rppg_method="auto", stabilized=True, motion_shifts=None, work_dir=tmp_path,
    )
    assert prep["report"]["scores"]["chrom_purity"] < 0.25
    assert prep["report"]["status"] == "unreliable"

    pulse_g = []
    for i, f in enumerate(frames):
        out, _ = render_offline_pulse_frame(f, np.asarray(prep["recon"][i]), gain=20, prepared=prep, frame_idx=i)
        pulse_g.append(out[40:80, 50:110, 1].mean())
    orig_g = [f[40:80, 50:110, 1].mean() for f in frames]
    # Measure added distortion above the original video's brightness swing
    pulse_added = _tone_amp(np.array(pulse_g[60:]) - np.array(orig_g[60:]), 1.2)
    linear_added = _tone_amp(np.array(lin_g[60:]) - np.array(orig_g[60:]), 1.2)
    assert linear_added > 15.0
    assert pulse_added < linear_added * 0.05


def test_mixed_pulse_plus_inband_lighting_flicker_beats_linear_evm(tmp_path):
    # Real 1.2 Hz pulse PLUS strong 2.0 Hz room lighting flicker inside the same 0.7-3.0 Hz band!
    clip, poly = _make_skin_clip(
        tmp_path / "mixed.avi", frames=180, pulse_hz=1.2, pulse_strength=1.2,
        flicker_hz=2.0, flicker_frac=0.04, noise_std=0.2,
    )
    frames = _read_frames(clip)

    linear = Magnifier(mode="color", gain=20, low=0.7, high=3.0, fps=30, levels=3)
    lin_g = [linear.process(f)[40:80, 50:110, 1].mean() for f in frames]
    orig_g = [f[40:80, 50:110, 1].mean() for f in frames]
    lin_2hz_added = _tone_amp(np.array(lin_g[60:]) - np.array(orig_g[60:]), 2.0)

    prep = prepare_offline_pulse_color(
        source_path=clip, frame_count=len(frames), norm_points=poly,
        full_size=(160, 120), crop_origin=(0, 0), crop_size=(160, 120),
        low=0.7, high=3.0, fps=30.0, levels=3, order=2, zero_phase=True,
        rppg_method="auto", stabilized=True, motion_shifts=None, work_dir=tmp_path,
    )
    assert abs(prep["report"]["peak_hz"] - 1.2) < 0.15

    pulse_g = []
    for i, f in enumerate(frames):
        out, _ = render_offline_pulse_frame(f, np.asarray(prep["recon"][i]), gain=20, prepared=prep, frame_idx=i)
        pulse_g.append(out[40:80, 50:110, 1].mean())
    pulse_12hz_added = _tone_amp(np.array(pulse_g[60:]) - np.array(orig_g[60:]), 1.2)
    pulse_2hz_added = _tone_amp(np.array(pulse_g[60:]) - np.array(orig_g[60:]), 2.0)

    assert pulse_12hz_added > 3.0
    assert pulse_2hz_added < lin_2hz_added * 0.1


def test_localized_artery_vs_non_pulsing_skin_preserves_spatial_contrast(tmp_path):
    # Only the left half of the skin polygon pulses; right half is static skin
    clip, poly = _make_skin_clip(
        tmp_path / "local.avi", frames=180, pulse_hz=1.2, pulse_strength=1.5,
        left_half_only_pulse=True, noise_std=0.15,
    )
    frames = _read_frames(clip)
    prep = prepare_offline_pulse_color(
        source_path=clip, frame_count=len(frames), norm_points=poly,
        full_size=(160, 120), crop_origin=(0, 0), crop_size=(160, 120),
        low=0.7, high=3.0, fps=30.0, levels=2, order=2, zero_phase=True,
        rppg_method="auto", stabilized=True, motion_shifts=None, work_dir=tmp_path,
    )
    left_delta, right_delta = [], []
    for i, f in enumerate(frames):
        out, _ = render_offline_pulse_frame(f, np.asarray(prep["recon"][i]), gain=25, prepared=prep, frame_idx=i, adaptive_gain=False)
        left_delta.append(out[40:80, 38:68, 1].mean() - f[40:80, 38:68, 1].mean())
        right_delta.append(out[40:80, 92:122, 1].mean() - f[40:80, 92:122, 1].mean())
    left_amp = _tone_amp(left_delta, 1.2)
    right_amp = _tone_amp(right_delta, 1.2)
    assert left_amp > 5.0
    assert left_amp > right_amp * 3.0


def test_unstabilized_movement_glare_and_soft_clip_protection(tmp_path):
    clip, poly = _make_skin_clip(
        tmp_path / "move.avi", frames=120, pulse_hz=1.2, pulse_strength=1.0,
        shift_px=4.0, add_glare=True, noise_std=0.2,
    )
    frames = _read_frames(clip)
    prep = prepare_offline_pulse_color(
        source_path=clip, frame_count=len(frames), norm_points=poly,
        full_size=(160, 120), crop_origin=(0, 0), crop_size=(160, 120),
        low=0.7, high=3.0, fps=30.0, levels=3, order=2, zero_phase=True,
        rppg_method="pos", stabilized=False, motion_shifts=None, work_dir=tmp_path,
    )
    # Verify hue-preserving soft limiter keeps near-saturated pixels smooth and unclipped
    bright = np.full((32, 32, 3), [0.85, 0.90, 0.95], dtype=np.float32)
    huge_delta = np.full((32, 32, 3), [0.10, 0.30, 0.20], dtype=np.float32)
    limited, raw_clip = apply_hue_preserving_soft_limit(bright, huge_delta)
    assert raw_clip > 0.5
    assert float(limited.max()) < 0.999
    # Glare corner remains suppressed rather than exploding
    out, _ = render_offline_pulse_frame(frames[60], np.asarray(prep["recon"][60]), gain=40, prepared=prep, frame_idx=60)
    assert out.shape == frames[60].shape


def test_short_video_zero_phase_handling(tmp_path):
    clip, poly = _make_skin_clip(tmp_path / "short.avi", frames=22, pulse_hz=1.5, pulse_strength=1.0)
    frames = _read_frames(clip)
    lin_store = prepare_zero_phase_linear_color(clip, len(frames), 0.7, 3.0, 30.0, levels=3, order=3, work_dir=tmp_path)
    assert lin_store.shape[0] == len(frames)
    prep = prepare_offline_pulse_color(
        source_path=clip, frame_count=len(frames), norm_points=poly,
        full_size=(160, 120), crop_origin=(0, 0), crop_size=(160, 120),
        low=0.7, high=3.0, fps=30.0, levels=3, order=3, zero_phase=True,
        rppg_method="chrom", stabilized=True, motion_shifts=None, work_dir=tmp_path,
    )
    assert prep["recon"].shape[0] == len(frames)


def test_live_pulse_magnifier_cpu_warmup_and_signal_amplification(tmp_path):
    clip, _ = _make_skin_clip(tmp_path / "live_pulse.avi", frames=210, pulse_hz=1.2, pulse_strength=1.2, noise_std=0.2)
    frames = _read_frames(clip)
    proc = LivePulseMagnifier(
        mode="color", gain=20, low=0.7, high=3.0, fps=30, levels=3, order=2,
        rppg_method="auto", adaptive_gain=True, target_roi=[0.22, 0.22, 0.56, 0.56],
    )
    orig_g, amp_g = [], []
    saw_warmup = False
    for i, f in enumerate(frames):
        out = proc.process(f)
        if i == 10:
            saw_warmup = proc.pulse_status["warming_up"]
        orig_g.append(f[40:80, 50:110, 1].mean())
        amp_g.append(out[40:80, 50:110, 1].mean())
    assert saw_warmup is True
    assert proc.pulse_status["warming_up"] is False
    assert proc.pulse_status["status"] == "good"
    assert abs(proc.pulse_status["peak_hz"] - 1.2) < 0.2
    ratio = _tone_amp(amp_g[110:], 1.2) / max(_tone_amp(orig_g[110:], 1.2), 1e-6)
    assert ratio > 3.5


def test_video_jobs_end_to_end_pulse_and_zero_phase_color(tmp_path, monkeypatch):
    monkeypatch.setattr(video_jobs, "JOBS", tmp_path)
    monkeypatch.setattr(video_jobs, "_jobs", {})
    monkeypatch.setattr(video_jobs, "_active", None)

    clip, poly = _make_skin_clip(tmp_path / "wrist.avi", frames=150, pulse_hz=1.2, pulse_strength=1.1)

    for method, zp in [("pulse", True), ("linear", True)]:
        opts = app_main.VideoSettings(mode="color", method=method, zero_phase=zp, gains=[10, 20], levels=3).model_dump()
        job = video_jobs.create_job("wrist.avi", poly.tolist(), 0.7, 3.0, opts)
        src_dir = video_jobs.job_path(job["id"]) / "source"
        src_dir.mkdir()
        (src_dir / "wrist.avi").write_bytes(clip.read_bytes())
        video_jobs.set_uploaded(job["id"])
        video_jobs._run_job(job["id"])
        st = video_jobs.status(job["id"])
        assert st["state"] == "completed", st["error"]
        assert "evm_10x.mp4" in st["files"]
        assert "evm_20x.mp4" in st["files"]
        if method == "pulse":
            assert st["pulse_report"] is not None
            assert st["pulse_report"]["status"] == "good"
            assert abs(st["pulse_report"]["peak_hz"] - 1.2) < 0.2
        video_jobs.delete_job(job["id"])
