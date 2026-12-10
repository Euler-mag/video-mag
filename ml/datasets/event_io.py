"""Prophesee Event2D ``.dat`` binary I/O, LDV ``.txt`` parsing, and Video Mag trace builder.

Shared utilities for event-camera vibration datasets (XJTU-DV-Beam, XJTU-DV-Rotor)
so extracted displacement traces conform 100% to Video Mag's native Method B
``trace.csv`` / ``spectrum.csv`` / ``result.json`` schema and 14-feature ML pipeline.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
from scipy.signal import detrend, find_peaks, welch

_DAT_DTYPE = np.dtype([("t", "<u4"), ("_", "<i4")])


def parse_dat_header(file_obj) -> tuple[int, int, int, tuple[int | None, int | None]]:
    """Parse a Prophesee Event2D ``.dat`` header.

    Returns ``(body_offset, ev_type, ev_size, (height, width))``.
    """
    file_obj.seek(0, os.SEEK_SET)
    num_comment = 0
    height: int | None = None
    width: int | None = None

    while True:
        bod = file_obj.tell()
        line = file_obj.readline()
        if not line or not line.startswith(b"% "):
            break
        words = line.split()
        if len(words) >= 3:
            if words[1] == b"Height":
                height = int(words[2])
            elif words[1] == b"Width":
                width = int(words[2])
        num_comment += 1

    file_obj.seek(bod, os.SEEK_SET)
    if num_comment > 0:
        meta = file_obj.read(2)
        if len(meta) < 2:
            raise ValueError("Truncated .dat header: missing event type/size bytes")
        ev_type = int(meta[0])
        ev_size = int(meta[1])
    else:
        ev_type = 0
        ev_size = 8

    return file_obj.tell(), ev_type, ev_size, (height, width)


def load_dat_events(
    dat_path: Path,
    max_duration_s: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    """Load Prophesee Event2D ``.dat`` file into vectorized NumPy arrays.

    Returns ``(t_s, x, y, p, (height, width))`` where:
      - ``t_s``: float64 seconds relative to minimum timestamp (handles minor out-of-order packets safely)
      - ``x``, ``y``: float32 pixel coordinates
      - ``p``: int8 polarity (0 or 1)
      - ``(height, width)``: sensor resolution from header (or inferred from max coordinates)
    """
    dat_path = Path(dat_path)
    if not dat_path.is_file():
        raise FileNotFoundError(f"Event .dat file not found: {dat_path}")

    with dat_path.open("rb") as handle:
        _, _, ev_size, (hdr_h, hdr_w) = parse_dat_header(handle)
        if ev_size != 8:
            raise ValueError(f"Unsupported .dat event size {ev_size} in {dat_path.name} (expected 8)")
        raw = np.fromfile(handle, dtype=_DAT_DTYPE)

    if len(raw) == 0:
        raise ValueError(f"Event .dat file contains zero events: {dat_path}")
    if max_duration_s is not None and float(max_duration_s) <= 0.0:
        raise ValueError(f"max_duration_s must be positive, got {max_duration_s}")

    t_us = raw["t"].astype(np.int64)
    # Repair Prophesee 24-bit hardware clock high-word jumps (+2^24 us ~ 16.777 s)
    # observed mid-stream in XJTU-DV-Rotor Ball recordings so streams stay continuous.
    if len(t_us) > 1:
        diffs = np.diff(t_us)
        jump_indices = np.where(diffs > 1_000_000)[0]
        if len(jump_indices) > 0:
            t_us = t_us.copy()
            for j in jump_indices:
                delta = int(diffs[j])
                corr = (1 << 24) if abs(delta - (1 << 24)) < 100_000 else delta
                t_us[j + 1 :] -= corr

    t_min = float(np.min(t_us))
    t_s = (t_us.astype(np.float64) - t_min) * 1e-6

    if max_duration_s is not None:
        keep = t_s <= float(max_duration_s)
        if np.any(keep):
            raw = raw[keep]
            t_s = t_s[keep]

    packed = raw["_"]
    x = np.bitwise_and(packed, 16383).astype(np.float32)
    y = np.right_shift(np.bitwise_and(packed, 268419072), 14).astype(np.float32)
    p = np.right_shift(np.bitwise_and(packed, 268435456), 28).astype(np.int8)

    width = int(hdr_w) if hdr_w is not None else int(np.max(x)) + 1
    height = int(hdr_h) if hdr_h is not None else int(np.max(y)) + 1
    return t_s, x, y, p, (height, width)


def write_dat_events(
    dat_path: Path,
    t_s: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    p: np.ndarray,
    *,
    height: int,
    width: int,
) -> None:
    """Write Event2D binary ``.dat`` file (used for unit/integration testing)."""
    dat_path = Path(dat_path)
    dat_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "% Data file containing Event2D events.\n"
        "% Version 2\n"
        f"% Height {int(height)}\n"
        f"% Width {int(width)}\n"
    ).encode("ascii")
    t_us = np.rint(np.maximum(np.asarray(t_s, dtype=np.float64), 0.0) * 1e6).astype("<u4")
    xi = np.clip(np.asarray(x, dtype=np.int32), 0, 16383)
    yi = np.clip(np.asarray(y, dtype=np.int32), 0, 16383)
    pi = (np.asarray(p) > 0).astype(np.int32)
    packed = (xi | np.left_shift(yi, 14) | np.left_shift(pi, 28)).astype("<i4")

    buf = np.empty(len(t_us), dtype=_DAT_DTYPE)
    buf["t"] = t_us
    buf["_"] = packed

    with dat_path.open("wb") as handle:
        handle.write(header)
        handle.write(bytes([0, 8]))
        buf.tofile(handle)


def load_ldv_txt(ldv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a Laser Doppler Vibrometer ``.txt`` velocity trace (time [s], velocity [m/s])."""
    ldv_path = Path(ldv_path)
    times: list[float] = []
    vals: list[float] = []
    with ldv_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            try:
                tv = float(parts[0])
                vv = float(parts[1])
            except ValueError:
                continue
            if math.isfinite(tv) and math.isfinite(vv):
                times.append(tv)
                vals.append(vv)
    if len(times) < 16:
        raise ValueError(f"LDV file is empty or malformed: {ldv_path}")
    return np.asarray(times, dtype=np.float64), np.asarray(vals, dtype=np.float64)


def summarize_ldv_txt(ldv_path: Path) -> dict:
    """Summarize LDV ground-truth velocity file (sampling rate, RMS, peak-to-peak, dominant Hz)."""
    t, vel = load_ldv_txt(ldv_path)
    diffs = np.diff(t)
    pos = diffs[diffs > 1e-9]
    if len(pos) == 0:
        raise ValueError(f"LDV timestamps are invalid: {ldv_path}")
    fs_hz = float(1.0 / np.median(pos))
    sig = vel - float(np.mean(vel))
    rms = float(np.sqrt(np.mean(sig * sig)))
    p2p = float(np.max(sig) - np.min(sig))

    n = len(sig)
    nperseg = min(n, max(256, int(round(fs_hz * 4.0))))
    nfft = max(nperseg, int(2 ** math.ceil(math.log2(max(nperseg, 2048)))))
    freqs, pxx = welch(sig, fs=fs_hz, window="hann", nperseg=nperseg, nfft=nfft, scaling="spectrum", detrend="linear")
    valid = (freqs >= 1.0) & (freqs <= min(fs_hz * 0.48, 120.0))
    vf, vp = freqs[valid], pxx[valid]
    idx = int(np.argmax(vp)) if len(vp) else 0
    peak_hz = float(vf[idx]) if len(vf) else 0.0
    peak_amp = float(math.sqrt(max(2.0 * float(vp[idx]), 0.0))) if len(vp) else 0.0
    return {
        "sensor_type": "ldv_velocity",
        "samples": n,
        "duration_s": round(float(t[-1] - t[0]), 3),
        "fs_hz": round(fs_hz, 3),
        "rms_mps": round(rms, 5),
        "p2p_mps": round(p2p, 5),
        "peak_hz": round(peak_hz, 3),
        "peak_amp_mps": round(peak_amp, 5),
    }


def build_trace_analysis_result(
    times: np.ndarray,
    net_x: np.ndarray,
    net_y: np.ndarray,
    fs_hz: float,
    warnings: list[str] | None = None,
) -> dict:
    """Compute Video Mag-compatible Method B metrics, Welch spectrum, and previews from (t, x, y)."""
    times = np.asarray(times, dtype=np.float64)
    times = times - times[0]
    x_uni = detrend(np.asarray(net_x, dtype=np.float64), type="linear")
    y_uni = detrend(np.asarray(net_y, dtype=np.float64), type="linear")
    if len(times) < 16:
        raise ValueError("Need at least 16 samples to build vibration spectrum")

    duration_s = float(times[-1])
    if duration_s <= 0.0:
        raise ValueError("Trace duration must be positive")

    n_samples = len(x_uni)
    target_seg = int(round(fs_hz * 4.0))
    nperseg = min(n_samples, max(64, target_seg))
    nfft = max(nperseg, int(2 ** math.ceil(math.log2(max(nperseg, int(round(fs_hz * 4.0)))))))
    nfft = min(nfft, 16384)

    freqs, px = welch(x_uni, fs=fs_hz, window="hann", nperseg=nperseg, nfft=nfft, scaling="spectrum", detrend="linear")
    _, py = welch(y_uni, fs=fs_hz, window="hann", nperseg=nperseg, nfft=nfft, scaling="spectrum", detrend="linear")

    amp_x = np.sqrt(np.maximum(2.0 * px, 0.0))
    amp_y = np.sqrt(np.maximum(2.0 * py, 0.0))
    amp_total = np.hypot(amp_x, amp_y)

    valid_mask = (freqs >= 0.4) & (freqs <= fs_hz * 0.48)
    peaks_list = []
    if np.any(valid_mask):
        df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
        min_dist = max(1, int(round(0.45 / max(df, 1e-6))))
        masked_amp = np.where(valid_mask, amp_total, 0.0)
        peak_indices, _ = find_peaks(masked_amp, distance=min_dist)
        if len(peak_indices) == 0 and np.max(masked_amp) > 0:
            peak_indices = np.array([int(np.argmax(masked_amp))])
        ranked = sorted(peak_indices, key=lambda idx: float(amp_total[idx]), reverse=True)[:5]
        for idx in ranked:
            f_hz = float(freqs[idx])
            peaks_list.append({
                "frequency_hz": round(f_hz, 3),
                "rpm_equiv": round(f_hz * 60.0, 1),
                "amp_total_px": round(float(amp_total[idx]), 4),
                "amp_x_px": round(float(amp_x[idx]), 4),
                "amp_y_px": round(float(amp_y[idx]), 4),
            })

    rms_x = float(np.sqrt(np.mean(x_uni ** 2)))
    rms_y = float(np.sqrt(np.mean(y_uni ** 2)))
    rms_total = float(math.hypot(rms_x, rms_y))
    p2p_x = float(np.max(x_uni) - np.min(x_uni))
    p2p_y = float(np.max(y_uni) - np.min(y_uni))

    trace_stride = max(1, len(times) // 600)
    traj_stride = max(1, len(times) // 450)
    spec_mask = freqs <= fs_hz * 0.49
    spec_freqs = freqs[spec_mask]
    spec_ax = amp_x[spec_mask]
    spec_ay = amp_y[spec_mask]
    spec_at = amp_total[spec_mask]
    spec_stride = max(1, len(spec_freqs) // 500)

    zeros = np.zeros_like(x_uni)
    return {
        "metrics": {
            "frames": len(times),
            "duration_s": round(duration_s, 3),
            "fs_hz": round(float(fs_hz), 3),
            "nyquist_hz": round(float(fs_hz / 2.0), 3),
            "freq_resolution_hz": round(float(fs_hz / nperseg), 4),
            "used_timestamps_csv": False,
            "dropped_frames": 0,
            "jitter_pct": 0.0,
            "rms_x_px": round(rms_x, 4),
            "rms_y_px": round(rms_y, 4),
            "rms_total_px": round(rms_total, 4),
            "p2p_x_px": round(p2p_x, 4),
            "p2p_y_px": round(p2p_y, 4),
            "peak_hz": peaks_list[0]["frequency_hz"] if peaks_list else None,
            "peak_rpm_equiv": peaks_list[0]["rpm_equiv"] if peaks_list else None,
            "peak_amp_px": peaks_list[0]["amp_total_px"] if peaks_list else 0.0,
        },
        "peaks": peaks_list,
        "warnings": list(warnings or []),
        "trace_preview": {
            "t": [round(float(v), 4) for v in times[::trace_stride]],
            "x": [round(float(v), 4) for v in x_uni[::trace_stride]],
            "y": [round(float(v), 4) for v in y_uni[::trace_stride]],
        },
        "trajectory_preview": [
            [round(float(xv), 4), round(float(yv), 4)]
            for xv, yv in zip(x_uni[::traj_stride], y_uni[::traj_stride])
        ],
        "spectrum_preview": {
            "f": [round(float(v), 3) for v in spec_freqs[::spec_stride]],
            "ax": [round(float(v), 4) for v in spec_ax[::spec_stride]],
            "ay": [round(float(v), 4) for v in spec_ay[::spec_stride]],
            "total": [round(float(v), 4) for v in spec_at[::spec_stride]],
        },
        "_full_trace": (times, x_uni, y_uni, zeros, zeros, x_uni, y_uni),
        "_full_spectrum": (spec_freqs, spec_ax, spec_ay, spec_at),
    }
