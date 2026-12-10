"""Optical white-strip / reflector tachometer for live and offline RPM measurement.

Measures shaft rotation frequency (1x Hz and RPM) from the periodic brightness flash
inside a user-placed White Marker ROI on a rotating shaft or paper strip.
"""
from __future__ import annotations

import math
import subprocess
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt, welch


def _roi_box(roi: list[float], w: int, h: int) -> tuple[int, int, int, int]:
    x0 = max(0, min(w - 4, int(round(float(roi[0]) * w))))
    y0 = max(0, min(h - 4, int(round(float(roi[1]) * h))))
    rw = max(4, min(w - x0, int(round(float(roi[2]) * w))))
    rh = max(4, min(h - y0, int(round(float(roi[3]) * h))))
    return x0, y0, rw, rh


def _parabolic_peak(y: np.ndarray, idx: int) -> float:
    if 0 < idx < len(y) - 1:
        y0, y1, y2 = float(y[idx - 1]), float(y[idx]), float(y[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            return float(idx) + float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    return float(idx)


def probe_capture_fps(video_path: Path, container_fps: float) -> tuple[float, str]:
    """Auto-detect Samsung/Android slow-mo capture FPS (com.android.capture.fps) via ffprobe."""
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format_tags=com.android.capture.fps",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            val = float(out)
            if 15.0 <= val <= 1000.0:
                return val, "metadata(com.android.capture.fps)"
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return float(container_fps), "container"


def estimate_rpm_from_trace(
    signal: np.ndarray,
    fs: float,
    min_hz: float = 0.8,
) -> dict:
    """Estimate shaft 1x frequency (Hz) and RPM from a 1D brightness time-series."""
    n = len(signal)
    nyq = fs / 2.0
    if n < 24 or fs <= 2.0:
        return {
            "rpm": None,
            "freq_hz": None,
            "rpm_std": None,
            "confidence": 0.0,
            "status": "warming_up",
            "max_detectable_rpm": round(nyq * 60.0 * 0.92, 1),
        }

    x = np.asarray(signal, dtype=np.float64)
    x = x - np.mean(x)
    sig_std = float(np.std(x))
    if sig_std < 0.15:
        return {
            "rpm": None,
            "freq_hz": None,
            "rpm_std": None,
            "confidence": 0.0,
            "status": "no_signal",
            "max_detectable_rpm": round(nyq * 60.0 * 0.92, 1),
        }

    nperseg = min(n, max(32, int(round(fs * 2.0))))
    nfft = max(nperseg * 8, 4096)
    freqs, psd = welch(x, fs=fs, window="hann", nperseg=nperseg, nfft=nfft, detrend="linear")

    hi_hz = nyq * 0.92
    mask = (freqs >= min_hz) & (freqs <= hi_hz)
    if not np.any(mask):
        return {
            "rpm": None,
            "freq_hz": None,
            "rpm_std": None,
            "confidence": 0.0,
            "status": "no_signal",
            "max_detectable_rpm": round(hi_hz * 60.0, 1),
        }

    f_band = freqs[mask]
    p_band = psd[mask]
    peak_i = int(np.argmax(p_band))
    peak_p = float(p_band[peak_i])
    total_p = float(np.sum(p_band)) + 1e-12

    # Concentration in +-0.8 Hz around peak (clean optical flash has sharp spectral peak)
    df = float(f_band[1] - f_band[0]) if len(f_band) > 1 else 0.1
    half_bins = max(2, int(round(0.8 / max(df, 1e-4))))
    lo_b = max(0, peak_i - half_bins)
    hi_b = min(len(p_band), peak_i + half_bins + 1)
    snr_frac = float(np.sum(p_band[lo_b:hi_b]) / total_p)

    # Parabolic sub-bin refinement
    ref_idx = _parabolic_peak(p_band, peak_i)
    freq_hz = float(f_band[0] + ref_idx * df)
    rpm = freq_hz * 60.0

    # Scale-invariant spectral sharpness: peak-to-noise-floor ratio + band concentration
    noise_floor = float(np.median(p_band)) + 1e-12
    peak_ratio = peak_p / noise_floor
    ratio_score = min(1.0, math.log10(max(peak_ratio, 1.0)) / 2.2)  # ~150x above floor -> 1.0
    confidence = round(float(np.clip(max(snr_frac * 1.4, ratio_score), 0.0, 1.0)), 3)
    if confidence < 0.28 or peak_ratio < 6.0:
        return {
            "rpm": None,
            "freq_hz": None,
            "rpm_std": None,
            "confidence": confidence,
            "status": "weak_signal",
            "max_detectable_rpm": round(hi_hz * 60.0, 1),
        }

    # Optional sub-frame peak-to-peak stability estimate when enough cycles exist
    rpm_std = None
    try:
        lo_bp = max(0.3, freq_hz * 0.55)
        hi_bp = min(nyq * 0.96, freq_hz * 1.45)
        if lo_bp < hi_bp and n > 24:
            sos = butter(2, [lo_bp, hi_bp], btype="bandpass", fs=fs, output="sos")
            xf = sosfiltfilt(sos, x)
            min_dist = max(2, int(round(0.65 * fs / max(freq_hz, 0.5))))
            peaks, _ = find_peaks(xf, distance=min_dist, prominence=max(float(np.std(xf)) * 0.35, 0.2))
            if len(peaks) >= 4:
                sub_p = np.array([_parabolic_peak(xf, int(p)) for p in peaks], dtype=np.float64)
                span = 5 if len(sub_p) >= 8 else 1
                dts = (sub_p[span:] - sub_p[:-span]) / (fs * span)
                valid = dts[dts > 1e-4]
                if len(valid) >= 2:
                    rpm_std = round(float(np.std(60.0 / valid)), 1)
    except Exception:
        rpm_std = None

    return {
        "rpm": round(rpm, 1),
        "freq_hz": round(freq_hz, 3),
        "rpm_std": rpm_std,
        "confidence": confidence,
        "status": "locked" if confidence >= 0.40 else "tracking",
        "max_detectable_rpm": round(hi_hz * 60.0, 1),
    }


class LiveOpticalTachometer:
    """Rolling-window live optical RPM estimator from a White Marker ROI."""

    def __init__(self, window_s: float = 3.5):
        self.window_s = float(window_s)
        self._times: deque[float] = deque(maxlen=400)
        self._vals: deque[float] = deque(maxlen=400)
        self._last_eval_t: float = 0.0
        self._last_report: dict = {
            "active": False,
            "rpm": None,
            "freq_hz": None,
            "rpm_std": None,
            "confidence": 0.0,
            "status": "inactive",
            "max_detectable_rpm": 0.0,
            "samples": 0,
        }

    def reset(self) -> None:
        self._times.clear()
        self._vals.clear()
        self._last_eval_t = 0.0
        self._last_report = {
            "active": False,
            "rpm": None,
            "freq_hz": None,
            "rpm_std": None,
            "confidence": 0.0,
            "status": "inactive",
            "max_detectable_rpm": 0.0,
            "samples": 0,
        }

    def _update_scalar(self, top_val: float, t_s: float, configured_fps: float) -> dict:
        self._times.append(float(t_s))
        self._vals.append(top_val)
        while len(self._times) > 2 and (t_s - self._times[0]) > self.window_s:
            self._times.popleft()
            self._vals.popleft()

        # Re-evaluate spectrum every ~0.20 s to keep live FPS ultra-fast
        if (t_s - self._last_eval_t) >= 0.20 or not self._last_report.get("active"):
            self._last_eval_t = float(t_s)
            n = len(self._times)
            if n >= 24:
                t_arr = np.asarray(self._times, dtype=np.float64)
                v_arr = np.asarray(self._vals, dtype=np.float64)
                dur = float(t_arr[-1] - t_arr[0])
                if dur > 0.4:
                    fs_eff = float((n - 1) / dur)
                    t_uni = np.linspace(t_arr[0], t_arr[-1], n)
                    v_uni = np.interp(t_uni, t_arr, v_arr)
                    est = estimate_rpm_from_trace(v_uni, fs_eff)
                else:
                    est = estimate_rpm_from_trace(np.array([]), float(configured_fps))
            else:
                est = estimate_rpm_from_trace(np.array([]), float(configured_fps))
            self._last_report = {
                "active": True,
                "samples": n,
                **est,
            }
        return dict(self._last_report)

    def update_nv12_y(self, y_plane: np.ndarray, t_s: float, roi: list[float] | None, configured_fps: float) -> dict:
        """Fast zero-D2H path for NV12 streams: measure mean luminance directly from the Y plane."""
        if roi is None or len(roi) != 4:
            if self._last_report.get("active"):
                self.reset()
            return dict(self._last_report)
        h, w = y_plane.shape[:2]
        x0, y0, rw, rh = _roi_box(roi, w, h)
        patch_y = y_plane[y0 : y0 + rh, x0 : x0 + rw]
        # Map studio-range Y [16..235] -> [0..255] matching BT.709 RGB gray scale
        top_val = float(np.clip((float(np.mean(patch_y)) - 16.0) * (255.0 / 219.0), 0.0, 255.0))
        return self._update_scalar(top_val, t_s, configured_fps)

    def update(self, bgr_frame: np.ndarray, t_s: float, roi: list[float] | None, configured_fps: float) -> dict:
        if roi is None or len(roi) != 4:
            if self._last_report.get("active"):
                self.reset()
            return dict(self._last_report)

        h, w = bgr_frame.shape[:2]
        x0, y0, rw, rh = _roi_box(roi, w, h)
        patch = bgr_frame[y0 : y0 + rh, x0 : x0 + rw]
        top_val = float(np.mean(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)))
        return self._update_scalar(top_val, t_s, configured_fps)

    def snapshot(self) -> dict:
        return dict(self._last_report)


def measure_video_rpm(video_path: Path, roi: list[float]) -> dict:
    """Measure optical RPM from an uploaded video file inside a normalized White Marker ROI."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open video for White Marker RPM measurement")
    container_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x0, y0, rw, rh = _roi_box(roi, w, h)
    vals: list[float] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            patch = frame[y0 : y0 + rh, x0 : x0 + rw]
            val = float(np.mean(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)))
            vals.append(val)
    finally:
        cap.release()

    eff_fps, fps_source = probe_capture_fps(video_path, container_fps)
    est = estimate_rpm_from_trace(np.asarray(vals, dtype=np.float64), eff_fps)
    return {
        "active": True,
        "frames": len(vals),
        "effective_fps": round(eff_fps, 3),
        "fps_source": fps_source,
        "roi": [round(float(v), 4) for v in roi],
        **est,
    }
