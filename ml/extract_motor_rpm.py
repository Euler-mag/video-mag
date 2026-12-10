#!/usr/bin/env python3
"""Optical Reflector Tachometer — extract motor RPM from slow-mo reflector videos.

Designed for a motor shaft tip with a half-reflective / half-black marker recorded
under a phone flashlight in slow motion (e.g. 120/240 FPS saved as 30 FPS playback,
or native high-FPS).

Usage:
    backend/.venv-gpu/bin/python ml/extract_motor_rpm.py \
        --capture-fps 240 \
        --out outputs/motor_rpm/ \
        /home/vinnavan/Downloads/vid_low.mp4 \
        /home/vinnavan/Downloads/vid_med.mp4 \
        /home/vinnavan/Downloads/vid_max.mp4

Notes on --capture-fps:
    Many phone slow-mo MP4s store playback FPS (e.g. 30 FPS) in the container header
    even though the sensor captured at 120 or 240 FPS. Pass --capture-fps 240 (or 120)
    to override container FPS when calculating real-world Hz and RPM. If omitted,
    container FPS is used.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, welch


def probe_capture_fps(video_path: Path) -> float | None:
    """Read Android/Samsung slow-mo `com.android.capture.fps` metadata tag via ffprobe if present."""
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format_tags=com.android.capture.fps:stream_tags=com.android.capture.fps",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        for line in out.splitlines():
            line = line.strip()
            if line:
                val = float(line)
                if val > 0:
                    return val
    except Exception:
        return None
    return None


def _parabolic_peak_x(y: np.ndarray, idx: int) -> float:
    """Sub-sample parabolic interpolation around a local maximum at `idx`."""
    if idx <= 0 or idx >= len(y) - 1:
        return float(idx)
    y0, y1, y2 = float(y[idx - 1]), float(y[idx]), float(y[idx + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-12:
        return float(idx)
    delta = 0.5 * (y0 - y2) / denom
    delta = max(-0.5, min(0.5, delta))
    return float(idx) + delta


def extract_brightness_signal(video_path: Path, capture_fps: float | None = None) -> dict:
    """Auto-locate the brightest oscillating reflector patch and extract its 1D luma trace."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    container_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if capture_fps and capture_fps > 0:
        fs = float(capture_fps)
        fps_source = "cli_override"
    else:
        meta_fps = probe_capture_fps(video_path)
        if meta_fps is not None:
            fs = meta_fps
            fps_source = "metadata(com.android.capture.fps)"
        else:
            fs = container_fps
            fps_source = "container_fps"
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Downscale to <= 320px wide for fast temporal std-dev map + luma extraction
    scale = min(1.0, 320.0 / max(width, 1))
    sw = max(32, int(round(width * scale)))
    sh = max(32, int(round(height * scale)))

    frames_small: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if scale < 1.0:
            gray = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        frames_small.append(gray.astype(np.float32))
    cap.release()

    if len(frames_small) < 30:
        raise ValueError(f"Video {video_path.name} has too few frames ({len(frames_small)})")

    stack = np.stack(frames_small, axis=0)  # (N, H, W)
    # Reflector under flashlight has BOTH high peak brightness AND high temporal variance
    p95 = np.percentile(stack, 95, axis=0)
    std_map = np.std(stack, axis=0)
    score_map = std_map * (p95 / 255.0)

    # Select top 0.5% highest-score pixels (at least 16 pixels) as the reflector mask
    flat = score_map.ravel()
    k = max(16, int(len(flat) * 0.005))
    thresh = np.partition(flat, -k)[-k]
    mask = score_map >= thresh

    signal = stack[:, mask].mean(axis=1).astype(np.float64)
    signal = signal - np.mean(signal)

    # 1. Zero-padded Welch PSD estimate (fine frequency grid + parabolic peak refinement)
    nperseg = min(len(signal), max(128, int(fs * 2.0)))
    nfft = max(nperseg * 16, 8192)
    freqs, psd = welch(signal, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, nfft=nfft)
    valid = (freqs >= 0.5) & (freqs <= fs * 0.45)
    f_valid = freqs[valid]
    p_valid = psd[valid]
    peak_idx = int(np.argmax(p_valid))
    df = float(f_valid[1] - f_valid[0]) if len(f_valid) > 1 else 0.0
    sub_idx = _parabolic_peak_x(p_valid, peak_idx)
    f_welch = float(f_valid[0] + sub_idx * df)
    rpm_welch = f_welch * 60.0

    # 2. Bandpass around Welch peak + sub-frame interpolated peak counting cross-check
    lo = max(0.3, f_welch * 0.5)
    hi = min(fs * 0.48, f_welch * 1.6)
    b, a = butter(3, [lo / (fs * 0.5), hi / (fs * 0.5)], btype="band")
    filtered = filtfilt(b, a, signal)
    min_dist = max(2, int(round(fs / max(f_welch * 1.4, 1.0))))
    prominence = max(1e-3, float(np.std(filtered)) * 0.5)
    peaks, _ = find_peaks(filtered, distance=min_dist, prominence=prominence)
    sub_peaks = np.array([_parabolic_peak_x(filtered, int(p)) for p in peaks], dtype=np.float64)

    if len(sub_peaks) >= 3:
        periods_s = np.diff(sub_peaks) / fs
        med_period_s = float(np.median(periods_s))
        f_peaks = 1.0 / med_period_s if med_period_s > 0 else f_welch
        rpm_peaks = f_peaks * 60.0
        # Multi-cycle window (5 revolutions when available) to measure true speed stability
        # without single-frame quantization jitter
        stride = min(5, max(1, len(sub_peaks) // 6))
        win_periods_s = (sub_peaks[stride:] - sub_peaks[:-stride]) / (fs * stride)
        win_rpms = 60.0 / win_periods_s
        rpm_std = float(np.std(win_rpms))
        inst_t = ((sub_peaks[:-stride] + sub_peaks[stride:]) * 0.5 / fs).tolist()
        inst_rpm = win_rpms.tolist()
    else:
        f_peaks = f_welch
        rpm_peaks = rpm_welch
        rpm_std = 0.0
        inst_t = []
        inst_rpm = []

    return {
        "file": video_path.name,
        "frames": int(len(frames_small)),
        "container_fps": round(container_fps, 3),
        "effective_fs_hz": round(fs, 3),
        "fps_source": fps_source,
        "duration_s": round(len(frames_small) / fs, 3),
        "freq_welch_hz": round(f_welch, 3),
        "rpm_welch": round(rpm_welch, 1),
        "freq_peaks_hz": round(f_peaks, 3),
        "rpm_peaks": round(rpm_peaks, 1),
        "rpm_std": round(rpm_std, 1),
        "harmonic_2x_hz": round(f_welch * 2.0, 3),
        "peak_count": int(len(peaks)),
        "inst_t": inst_t,
        "inst_rpm": inst_rpm,
        "freqs": f_valid.tolist(),
        "psd": p_valid.tolist(),
    }


def save_calibration_plot(results: list[dict], labels: list[str], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=140)
    fig.patch.set_facecolor("#0b0f17")
    for ax in axes:
        ax.set_facecolor("#141a26")
        ax.tick_params(colors="#9caac2")
        for sp in ax.spines.values():
            sp.set_color("#242e42")

    colors = ["#86aaff", "#7ae8b0", "#f5c084"]

    # Panel 1: Knob Level vs Measured RPM
    ax = axes[0]
    xs = np.arange(len(results))
    rpms = [r["rpm_welch"] for r in results]
    stds = [r["rpm_std"] for r in results]
    ax.bar(xs, rpms, yerr=stds, capsize=5, color=colors[: len(results)], width=0.55)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, color="#ecf1fa")
    ax.set_ylabel("Measured Speed (RPM)", color="#ecf1fa")
    ax.set_title("Motor Knob Calibration (RPM)", color="#ecf1fa", fontweight="bold")
    max_top = max((r + s for r, s in zip(rpms, stds)), default=1.0)
    ax.set_ylim(0.0, max_top * 1.22)
    for i, r in enumerate(results):
        y_pos = r["rpm_welch"] + r["rpm_std"] + max_top * 0.03
        ax.text(
            i,
            y_pos,
            f"{r['rpm_welch']:.0f} RPM\n({r['freq_welch_hz']:.2f} Hz)",
            ha="center",
            va="bottom",
            color="#ecf1fa",
            fontsize=9,
        )

    # Panel 2: Reflector Brightness Welch Spectrum
    ax = axes[1]
    for i, (r, lbl) in enumerate(zip(results, labels)):
        psd = np.asarray(r["psd"])
        psd_norm = psd / max(float(psd.max()), 1e-9)
        ax.plot(r["freqs"], psd_norm, label=f"{lbl} ({r['freq_welch_hz']:.2f} Hz)", color=colors[i % 3], lw=1.8)
    ax.set_xlabel("Frequency (Hz)", color="#ecf1fa")
    ax.set_ylabel("Normalized PSD", color="#ecf1fa")
    ax.set_title("Optical Tachometer Spectrum (1× Shaft)", color="#ecf1fa", fontweight="bold")
    ax.legend(facecolor="#0d121b", edgecolor="#242e42", labelcolor="#ecf1fa", fontsize=8.5)

    # Panel 3: Instantaneous RPM stability over clip
    ax = axes[2]
    for i, (r, lbl) in enumerate(zip(results, labels)):
        if r["inst_t"]:
            ax.plot(r["inst_t"], r["inst_rpm"], label=lbl, color=colors[i % 3], lw=1.4, alpha=0.9)
    ax.set_xlabel("Time (s)", color="#ecf1fa")
    ax.set_ylabel("Instantaneous RPM", color="#ecf1fa")
    ax.set_title("Speed Stability Over Clip", color="#ecf1fa", fontweight="bold")
    ax.legend(facecolor="#0d121b", edgecolor="#242e42", labelcolor="#ecf1fa", fontsize=8.5)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract motor RPM from slow-mo reflector videos.")
    parser.add_argument("videos", nargs="+", type=Path, help="Slow-mo video files (sorted earliest -> latest)")
    parser.add_argument(
        "--capture-fps",
        type=float,
        default=None,
        help="True sensor capture FPS (e.g. 120 or 240 for phone slow-mo saved as 30 FPS).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/motor_rpm"),
        help="Output directory for JSON summary and PNG calibration plot.",
    )
    args = parser.parse_args()

    default_labels = ["Low RPM", "Medium RPM", "Max RPM"]
    labels = [
        default_labels[i] if i < len(default_labels) else f"Run {i + 1}"
        for i in range(len(args.videos))
    ]

    results = []
    for vid, lbl in zip(args.videos, labels):
        res = extract_brightness_signal(vid, capture_fps=args.capture_fps)
        res["setting"] = lbl
        results.append(res)
        print(
            f"[{lbl}] {vid.name}: {res['rpm_welch']:.1f} RPM "
            f"(1× = {res['freq_welch_hz']:.2f} Hz, peak-count = {res['rpm_peaks']:.1f} ± {res['rpm_std']:.1f} RPM, "
            f"{res['frames']} frames @ {res['effective_fs_hz']:.1f} Hz)"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    summary_only = [
        {k: v for k, v in r.items() if k not in ("inst_t", "inst_rpm", "freqs", "psd")}
        for r in results
    ]
    (args.out / "motor_rpm_summary.json").write_text(json.dumps(summary_only, indent=2), encoding="utf-8")
    plot_path = args.out / "motor_rpm_calibration.png"
    save_calibration_plot(results, labels, plot_path)
    print(f"\nSaved calibration summary to {args.out / 'motor_rpm_summary.json'}")
    print(f"Saved calibration graph   to {plot_path}")


if __name__ == "__main__":
    main()
