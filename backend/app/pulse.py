"""Pulse-guided color magnification using multi-patch POS/CHROM rPPG extraction,
chrominance-normalized local quadrature reconstruction, and quality-gated gain.

Supports both:
- Offline uploaded-video processing (zero-phase or causal, memmap-bounded RAM,
  feathered polygon skin masking with anti-glare and optional ROI tracking).
- Live streaming processing on CPU and PyTorch CUDA (causal, O(1) memory).

Note: Extracted pulse signals and estimated BPM are qualitative signal-processing
indicators for magnification guidance, not medical measurements.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, hilbert, sosfilt, sosfilt_zi, sosfiltfilt, welch

from .evm import Magnifier, TemporalBandpass, pyramid

VALID_RPPG_METHODS = ("auto", "pos", "chrom")


# ---------------------------------------------------------------------------
# Masking & Skin Region Helpers
# ---------------------------------------------------------------------------

def _feather_mask(mask: np.ndarray, feather_px: int) -> np.ndarray:
    mask_f = np.clip(mask.astype(np.float32), 0.0, 1.0)
    if feather_px <= 0:
        return mask_f
    k = max(3, int(feather_px) * 2 + 1)
    return np.clip(cv2.GaussianBlur(mask_f, (k, k), 0), 0.0, 1.0)


def polygon_crop_mask(
    crop_shape: tuple[int, int],
    norm_points: np.ndarray,
    full_size: tuple[int, int],
    crop_origin: tuple[int, int],
    feather_ratio: float = 0.06,
    shift_xy: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Rasterize the user's normalized 4-point polygon into the crop coordinate frame with soft feathering."""
    crop_h, crop_w = crop_shape
    full_w, full_h = full_size
    x0, y0 = crop_origin
    pts = np.asarray(norm_points, dtype=np.float32).reshape(-1, 2)
    px = pts * np.array([max(full_w - 1, 1), max(full_h - 1, 1)], dtype=np.float32)
    px[:, 0] = px[:, 0] - x0 + float(shift_xy[0])
    px[:, 1] = px[:, 1] - y0 + float(shift_xy[1])
    raw = np.zeros((crop_h, crop_w), dtype=np.float32)
    cv2.fillConvexPoly(raw, np.rint(px).astype(np.int32), 1.0)
    # Fallback to fillPoly if user clicked points slightly non-convexly
    if float(raw.sum()) < 16.0:
        cv2.fillPoly(raw, [np.rint(px).astype(np.int32)], 1.0)
    feather_px = max(3, int(round(min(crop_w, crop_h) * feather_ratio)))
    return _feather_mask(raw, feather_px)


def roi_rect_mask(shape: tuple[int, int], roi: list[float], feather_ratio: float = 0.08) -> np.ndarray:
    """Create a softly feathered rectangular mask for a normalized [x, y, w, h] ROI."""
    h, w = shape
    x0 = max(0, min(w - 2, int(round(roi[0] * w))))
    y0 = max(0, min(h - 2, int(round(roi[1] * h))))
    x1 = max(x0 + 2, min(w, int(round((roi[0] + roi[2]) * w))))
    y1 = max(y0 + 2, min(h, int(round((roi[1] + roi[3]) * h))))
    raw = np.zeros((h, w), dtype=np.float32)
    raw[y0:y1, x0:x1] = 1.0
    feather_px = max(3, int(round(min(x1 - x0, y1 - y0) * feather_ratio)))
    return _feather_mask(raw, feather_px)


def anti_glare_weight(bgr_f32: np.ndarray) -> np.ndarray:
    """Softly suppress saturated specular glare (>0.92) and deep shadows (<0.05)."""
    cmax = np.max(bgr_f32, axis=2)
    cmin = np.min(bgr_f32, axis=2)
    # Smooth ramp down above 0.90 -> 0 at 0.99; ramp up 0.02 -> 1 at 0.08
    hi = np.clip((0.99 - cmax) / 0.09, 0.0, 1.0)
    lo = np.clip((cmin - 0.02) / 0.06, 0.0, 1.0)
    return (hi * lo).astype(np.float32)


def auto_skin_mask(bgr_u8: np.ndarray) -> np.ndarray:
    """Soft YCrCb skin-likelihood mask used only as a fallback when no ROI is drawn on live feed."""
    h, w = bgr_u8.shape[:2]
    ycrcb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2YCrCb)
    y_ch, cr, cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
    skin = ((y_ch >= 45) & (cr >= 131) & (cr <= 178) & (cb >= 75) & (cb <= 130)).astype(np.float32)
    # Keep focus gently away from extreme image borders
    if float(skin.mean()) < 0.03:
        # Scene has non-skin synthetic or unusual lighting: fall back to central soft window
        return roi_rect_mask((h, w), [0.15, 0.15, 0.70, 0.70], feather_ratio=0.12)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel)
    feather_px = max(5, int(round(min(h, w) * 0.03)))
    return _feather_mask(skin, feather_px)


def build_patch_masks(base_mask: np.ndarray, grid: int = 3) -> list[np.ndarray]:
    """Split a continuous spatial mask into a grid x grid set of local skin sub-patches."""
    active = base_mask > 0.25
    ys, xs = np.nonzero(active)
    if len(xs) < 16:
        return [base_mask.astype(np.float32)]
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    patches: list[np.ndarray] = []
    min_pixels = max(8.0, float(active.sum()) / (grid * grid * 5.0))
    for gy in range(grid):
        py0 = y0 + (y1 - y0) * gy // grid
        py1 = y0 + (y1 - y0) * (gy + 1) // grid
        for gx in range(grid):
            px0 = x0 + (x1 - x0) * gx // grid
            px1 = x0 + (x1 - x0) * (gx + 1) // grid
            if py1 <= py0 or px1 <= px0:
                continue
            pmask = np.zeros_like(base_mask, dtype=np.float32)
            pmask[py0:py1, px0:px1] = base_mask[py0:py1, px0:px1]
            if float(pmask.sum()) >= min_pixels:
                patches.append(pmask)
    return patches if patches else [base_mask.astype(np.float32)]


def extract_patch_rgb_means(
    bgr_f32: np.ndarray,
    patch_masks: list[np.ndarray],
    glare_w: np.ndarray,
) -> np.ndarray:
    """Return shape (K, 3) masked RGB means for each patch on one frame."""
    rgb = bgr_f32[:, :, ::-1]
    out = np.zeros((len(patch_masks), 3), dtype=np.float64)
    for idx, pmask in enumerate(patch_masks):
        w = pmask * glare_w
        denom = float(w.sum())
        if denom < 1e-4:
            w = pmask
            denom = float(w.sum()) + 1e-6
        out[idx] = np.tensordot(w, rgb, axes=([0, 1], [0, 1])) / denom
    return out


# ---------------------------------------------------------------------------
# Temporal Filtering Helpers (Safe for Short Clips)
# ---------------------------------------------------------------------------

def _safe_bandpass_1d(
    signal: np.ndarray,
    low: float,
    high: float,
    fps: float,
    order: int = 2,
    zero_phase: bool = True,
) -> np.ndarray:
    x = np.asarray(signal, dtype=np.float64)
    n = len(x)
    if n < 8:
        return np.zeros_like(x)
    nyq = fps / 2.0
    lo = max(1e-3, min(low, nyq * 0.94))
    hi = max(lo + 1e-3, min(high, nyq * 0.98))
    if not zero_phase:
        sos = butter(order, [lo, hi], btype="bandpass", fs=fps, output="sos")
        zi = sosfilt_zi(sos) * x[0]
        y, _ = sosfilt(sos, x, zi=zi)
        return y
    # Adapt filter order downward if clip is very short so sosfiltfilt never crashes on padlen
    for eff_order in range(order, 0, -1):
        sos = butter(eff_order, [lo, hi], btype="bandpass", fs=fps, output="sos")
        padlen = 3 * (2 * len(sos) + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum())))
        if n > padlen:
            return sosfiltfilt(sos, x)
    # Ultra-short fallback (< ~16 frames): subtract mean and apply causal 1st-order filter
    sos = butter(1, [lo, hi], btype="bandpass", fs=fps, output="sos")
    zi = sosfilt_zi(sos) * x[0]
    y, _ = sosfilt(sos, x, zi=zi)
    return y


def _safe_bandpass_nd(
    arr: np.ndarray,
    low: float,
    high: float,
    fps: float,
    order: int = 2,
    zero_phase: bool = True,
) -> np.ndarray:
    """Bandpass filter along axis=0 for shape (T, ...), safe on short clips."""
    n = arr.shape[0]
    if n < 8:
        return np.zeros_like(arr, dtype=np.float32)
    nyq = fps / 2.0
    lo = max(1e-3, min(low, nyq * 0.94))
    hi = max(lo + 1e-3, min(high, nyq * 0.98))
    flat = np.asarray(arr, dtype=np.float64).reshape(n, -1)
    if zero_phase:
        for eff_order in range(order, 0, -1):
            sos = butter(eff_order, [lo, hi], btype="bandpass", fs=fps, output="sos")
            padlen = 3 * (2 * len(sos) + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum())))
            if n > padlen:
                out = sosfiltfilt(sos, flat, axis=0)
                return out.reshape(arr.shape).astype(np.float32)
    sos = butter(min(order, 2), [lo, hi], btype="bandpass", fs=fps, output="sos")
    zi = sosfilt_zi(sos)[:, :, None] * flat[0:1, :]
    out, _ = sosfilt(sos, flat, axis=0, zi=zi)
    return out.reshape(arr.shape).astype(np.float32)


# ---------------------------------------------------------------------------
# Canonical POS & CHROM rPPG Extractors + Multi-Patch Quality Scoring
# ---------------------------------------------------------------------------

def _overlap_add_windows(h: np.ndarray, n: int) -> np.ndarray:
    """Exact vectorized overlap-add averaging for shape (M, win) sliding windows into length n."""
    m, win = h.shape
    idx = np.arange(m, dtype=np.intp)[:, None] + np.arange(win, dtype=np.intp)[None, :]
    acc = np.bincount(idx.ravel(), weights=h.ravel(), minlength=n)
    counts = np.minimum(np.minimum(np.arange(1, n + 1), np.arange(n, 0, -1)), min(win, m)).astype(np.float64)
    return acc / np.maximum(counts, 1.0)


def extract_pos_1d(rgb: np.ndarray, fps: float, low: float, high: float, order: int = 2, zero_phase: bool = True) -> np.ndarray:
    """Canonical Plane-Orthogonal-to-Skin (Wang et al., IEEE TBME 2017) with vectorized overlap-add."""
    rgb = np.asarray(rgb, dtype=np.float64)
    n = len(rgb)
    if n < 8:
        return np.zeros(n, dtype=np.float64)
    win = max(6, min(n, int(round(1.6 * fps))))
    segs = sliding_window_view(rgb, win, axis=0).transpose(0, 2, 1)  # (M, win, 3)
    mean_rgb = np.mean(segs, axis=1, keepdims=True)
    mean_rgb = np.where(mean_rgb > 1e-5, mean_rgb, 1.0)
    cn = segs / mean_rgb
    s1 = cn[:, :, 1] - cn[:, :, 2]
    s2 = cn[:, :, 1] + cn[:, :, 2] - 2.0 * cn[:, :, 0]
    alpha = np.clip(np.std(s1, axis=1) / (np.std(s2, axis=1) + 1e-8), 0.0, 5.0)[:, None]
    h = s1 + alpha * s2
    h = h - np.mean(h, axis=1, keepdims=True)
    pos_raw = _overlap_add_windows(h, n)
    return _safe_bandpass_1d(pos_raw, low, high, fps, order=order, zero_phase=zero_phase)


def extract_chrom_1d(rgb: np.ndarray, fps: float, low: float, high: float, order: int = 2, zero_phase: bool = True) -> np.ndarray:
    """Canonical CHROM (De Haan & Jeanne, IEEE TBME 2013) with vectorized sliding-window normalization."""
    rgb = np.asarray(rgb, dtype=np.float64)
    n = len(rgb)
    if n < 8:
        return np.zeros(n, dtype=np.float64)
    win = max(6, min(n, int(round(1.6 * fps))))
    segs = sliding_window_view(rgb, win, axis=0).transpose(0, 2, 1)  # (M, win, 3)
    mean_rgb = np.mean(segs, axis=1, keepdims=True)
    mean_rgb = np.where(mean_rgb > 1e-5, mean_rgb, 1.0)
    cn = segs / mean_rgb
    xs = 3.0 * cn[:, :, 0] - 2.0 * cn[:, :, 1]
    ys = 1.5 * cn[:, :, 0] + cn[:, :, 1] - 1.5 * cn[:, :, 2]
    xf = xs - np.mean(xs, axis=1, keepdims=True)
    yf = ys - np.mean(ys, axis=1, keepdims=True)
    alpha = np.clip(np.std(xf, axis=1) / (np.std(yf, axis=1) + 1e-8), 0.0, 5.0)[:, None]
    # Negate to match green-reflectance polarity convention of POS (sign-invariant in regression)
    seg_s = -(xf - alpha * yf)
    seg_s = seg_s - np.mean(seg_s, axis=1, keepdims=True)
    chrom_raw = _overlap_add_windows(seg_s, n)
    return _safe_bandpass_1d(chrom_raw, low, high, fps, order=order, zero_phase=zero_phase)


def _spectral_concentration(sig: np.ndarray, fps: float, low: float, high: float) -> tuple[float, float | None]:
    """Return (spectral_snr_0_to_1, peak_hz) within [low, high]."""
    n = len(sig)
    if n < 16 or float(np.std(sig)) < 1e-9:
        return 0.0, None
    nperseg = min(n, max(32, int(round(fps * 4.0))))
    nfft = max(nperseg, int(2 ** math.ceil(math.log2(max(nperseg, int(round(fps * 6.0)))))))
    nfft = min(nfft, 8192)
    freqs, psd = welch(sig, fs=fps, window="hann", nperseg=nperseg, nfft=nfft, detrend="linear")
    band = (freqs >= low) & (freqs <= high)
    if not np.any(band):
        return 0.0, None
    band_psd = psd[band]
    band_freqs = freqs[band]
    total_power = float(np.sum(band_psd))
    if total_power <= 1e-18:
        return 0.0, None
    peak_idx = int(np.argmax(band_psd))
    peak_hz = float(band_freqs[peak_idx])
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 0.25
    half_bw = max(0.18, 1.5 * df)
    peak_mask = np.abs(band_freqs - peak_hz) <= half_bw
    # Include weak 2nd harmonic if inside band
    harm_mask = np.abs(band_freqs - 2.0 * peak_hz) <= half_bw
    signal_power = float(np.sum(band_psd[peak_mask | harm_mask]))
    conc = signal_power / total_power
    # Map concentration against expected noise baseline (bandwidth fraction)
    noise_floor = min(0.5, (2.0 * half_bw) / max(high - low, 0.5))
    snr_score = float(np.clip((conc - noise_floor) / max(1.0 - noise_floor, 0.25), 0.0, 1.0))
    return snr_score, peak_hz


def _corrcoef_safe(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-9 or sb < 1e-9:
        return 0.0
    c = float(np.dot(a - np.mean(a), b - np.mean(b)) / (len(a) * sa * sb))
    return float(np.clip(c, -1.0, 1.0))


def _evaluate_method_patches(
    patch_signals: np.ndarray,
    patch_rgb: np.ndarray,
    fps: float,
    low: float,
    high: float,
    order: int,
    zero_phase: bool,
    motion_stability: float,
) -> dict:
    """Score one rPPG method (POS or CHROM) across K patches."""
    k, n = patch_signals.shape
    patch_snrs = []
    patch_peaks = []
    patch_stds = []
    for i in range(k):
        snr_i, pk_i = _spectral_concentration(patch_signals[i], fps, low, high)
        patch_snrs.append(snr_i)
        patch_peaks.append(pk_i)
        patch_stds.append(float(np.std(patch_signals[i])))

    # Build quality-weighted reference across patches (unit-normalized per patch before weighting)
    weights = np.array([max(0.05, s) * (1.0 if st > 1e-8 else 0.0) for s, st in zip(patch_snrs, patch_stds)], dtype=np.float64)
    if float(weights.sum()) <= 1e-9:
        ref = np.zeros(n, dtype=np.float64)
    else:
        normed = np.zeros_like(patch_signals)
        for i in range(k):
            if patch_stds[i] > 1e-8:
                normed[i] = (patch_signals[i] - np.mean(patch_signals[i])) / patch_stds[i]
        # Align polarity of patches against highest-SNR anchor patch
        anchor = int(np.argmax(weights))
        for i in range(k):
            if i != anchor and _corrcoef_safe(normed[i], normed[anchor]) < 0:
                normed[i] = -normed[i]
        ref = np.average(normed, axis=0, weights=weights)
        ref = _safe_bandpass_1d(ref, low, high, fps, order=order, zero_phase=zero_phase)

    ref_std = float(np.std(ref))
    ref_unit = (ref - np.mean(ref)) / ref_std if ref_std > 1e-9 else np.zeros(n, dtype=np.float64)
    snr_score, peak_hz = _spectral_concentration(ref_unit, fps, low, high)

    # 1. Multi-patch coherence (correlation + peak-frequency agreement)
    if k == 1:
        coherence = snr_score * 0.75
    else:
        corrs = [max(0.0, _corrcoef_safe(patch_signals[i], ref_unit)) for i in range(k)]
        mean_corr = float(np.mean(corrs))
        if peak_hz is not None:
            agree = float(np.mean([1.0 if (pk is not None and abs(pk - peak_hz) <= 0.25) else 0.0 for pk in patch_peaks]))
        else:
            agree = 0.0
        coherence = float(np.clip(0.65 * mean_corr + 0.35 * agree, 0.0, 1.0))

    # 2. Chromatic purity: compare pulse-band chromatic amplitude vs achromatic luminance fluctuation
    mean_rgb_t = np.mean(patch_rgb, axis=0)  # (T, 3)
    dc = np.maximum(np.mean(mean_rgb_t, axis=0), 1e-4)
    rel = mean_rgb_t / dc - 1.0
    lum = np.mean(rel, axis=1)
    chrom = rel - lum[:, None]
    lum_bp = _safe_bandpass_1d(lum, low, high, fps, order=order, zero_phase=zero_phase)
    chrom_bp = _safe_bandpass_nd(chrom, low, high, fps, order=order, zero_phase=zero_phase)

    # Measured chromatic RMS (must exceed quantization noise floor ~5e-4 to be physically credible)
    chrom_rms = float(np.sqrt(np.mean(chrom_bp ** 2)))
    lum_rms = float(np.sqrt(np.mean(lum_bp ** 2)))
    # Amplitude presence ramp: 0 below 3e-4, 1 above 1.8e-3 (~0.45 gray levels on 255 scale)
    amp_presence = float(np.clip((chrom_rms - 3e-4) / 1.5e-3, 0.0, 1.0))
    # Chromatic-to-achromatic ratio: pure lighting flicker has chrom_rms << lum_rms -> ratio -> 0!
    ratio_score = float(np.clip(chrom_rms / (chrom_rms + 0.65 * lum_rms + 1e-7), 0.0, 1.0))
    # Also verify ref correlates with actual chromatic energy, not purely luminance
    chrom_proj = float(np.linalg.norm(np.mean(chrom_bp * ref_unit[:, None], axis=0))) if ref_std > 1e-9 else 0.0
    lum_proj = abs(float(np.mean(lum_bp * ref_unit))) if ref_std > 1e-9 else 0.0
    proj_purity = float(np.clip(chrom_proj / (chrom_proj + 0.5 * lum_proj + 1e-7), 0.0, 1.0))
    chrom_purity = float(np.clip(amp_presence * (0.5 * ratio_score + 0.5 * proj_purity), 0.0, 1.0))

    return {
        "ref_unit": ref_unit,
        "snr": snr_score,
        "coherence": coherence,
        "chrom_purity": chrom_purity,
        "chrom_rms": chrom_rms,
        "lum_rms": lum_rms,
        "motion_stability": motion_stability,
        "peak_hz": peak_hz,
        "patch_count": k,
    }


def extract_pulse_reference(
    patch_rgb: np.ndarray,
    fps: float,
    low: float,
    high: float,
    order: int = 2,
    zero_phase: bool = True,
    rppg_method: str = "auto",
    motion_shifts: np.ndarray | None = None,
) -> dict:
    """Extract POS & CHROM across patches, score multi-factor reliability, and build quadrature basis."""
    if rppg_method not in VALID_RPPG_METHODS:
        raise ValueError("rppg_method must be 'auto', 'pos', or 'chrom'")
    k, n, _ = patch_rgb.shape

    # Motion stability penalty from frame-to-frame registration shifts (px/frame)
    motion_stability = 1.0
    mean_shift_px = 0.0
    if motion_shifts is not None and len(motion_shifts) >= 2:
        step_mags = np.hypot(np.diff(motion_shifts[:, 0]), np.diff(motion_shifts[:, 1]))
        mean_shift_px = float(np.mean(step_mags))
        # Smoothly penalize heavy jitter (> 0.5 px/frame -> degrades, > 4 px/frame -> low stability)
        motion_stability = float(np.clip(1.0 / (1.0 + (mean_shift_px / 2.2) ** 2), 0.1, 1.0))

    pos_patches = np.stack([extract_pos_1d(patch_rgb[i], fps, low, high, order, zero_phase) for i in range(k)], axis=0)
    chrom_patches = np.stack([extract_chrom_1d(patch_rgb[i], fps, low, high, order, zero_phase) for i in range(k)], axis=0)

    pos_eval = _evaluate_method_patches(pos_patches, patch_rgb, fps, low, high, order, zero_phase, motion_stability)
    chrom_eval = _evaluate_method_patches(chrom_patches, patch_rgb, fps, low, high, order, zero_phase, motion_stability)

    # Cross-method agreement between POS and CHROM
    method_corr = abs(_corrcoef_safe(pos_eval["ref_unit"], chrom_eval["ref_unit"]))
    if pos_eval["peak_hz"] is not None and chrom_eval["peak_hz"] is not None:
        freq_close = 1.0 if abs(pos_eval["peak_hz"] - chrom_eval["peak_hz"]) <= 0.25 else 0.4
    else:
        freq_close = 0.0
    method_agreement = float(np.clip(0.7 * method_corr + 0.3 * freq_close, 0.0, 1.0))

    def _composite(ev: dict) -> float:
        # Multiplicative geometric score so lighting flicker, zero pulse, or incoherence cannot hide
        base = (
            max(ev["snr"], 1e-6) ** 0.32
            * max(ev["coherence"], 1e-6) ** 0.28
            * max(ev["chrom_purity"], 1e-6) ** 0.28
            * max(ev["motion_stability"], 1e-6) ** 0.12
        )
        # Mild bonus/penalty from POS <-> CHROM agreement
        return float(np.clip(base * (0.75 + 0.25 * method_agreement), 0.0, 1.0))

    pos_q = _composite(pos_eval)
    chrom_q = _composite(chrom_eval)

    if rppg_method == "pos":
        chosen_name, chosen_ev, quality = "pos", pos_eval, pos_q
    elif rppg_method == "chrom":
        chosen_name, chosen_ev, quality = "chrom", chrom_eval, chrom_q
    else:
        if pos_q >= chrom_q:
            chosen_name, chosen_ev, quality = "pos", pos_eval, pos_q
        else:
            chosen_name, chosen_ev, quality = "chrom", chrom_eval, chrom_q

    ref_unit = chosen_ev["ref_unit"]
    # Build orthonormal quadrature partner via Hilbert transform (preserves real local phase / transit time)
    if float(np.std(ref_unit)) > 1e-9 and n >= 8:
        quad = np.imag(hilbert(ref_unit))
        # Orthogonalize against ref_unit
        quad = quad - float(np.dot(quad, ref_unit) / (np.dot(ref_unit, ref_unit) + 1e-12)) * ref_unit
        q_std = float(np.std(quad))
        quad_unit = quad / q_std if q_std > 1e-9 else np.zeros_like(ref_unit)
    else:
        quad_unit = np.zeros_like(ref_unit)

    if quality >= 0.55:
        status = "good"
    elif quality >= 0.28:
        status = "weak"
    else:
        status = "unreliable"

    warnings: list[str] = []
    if chosen_ev["chrom_purity"] < 0.25:
        warnings.append("Chromatic signal is weak relative to illumination/intensity changes; lighting flicker or low perfusion may dominate.")
    if chosen_ev["coherence"] < 0.35 and k > 1:
        warnings.append("Skin sub-patches do not oscillate coherently; signal may be noise or local motion.")
    if motion_stability < 0.6:
        warnings.append(f"Elevated frame-to-frame motion ({mean_shift_px:.2f} px/frame); residual movement may contaminate color changes.")
    if status == "unreliable":
        warnings.append("No reliable pulse-like chromatic signal detected; color amplification is heavily attenuated to avoid amplifying noise.")

    peak_hz = chosen_ev["peak_hz"] if status != "unreliable" else None
    return {
        "ref_unit": ref_unit,
        "quad_unit": quad_unit,
        "chosen_method": chosen_name,
        "requested_method": rppg_method,
        "quality": round(quality, 3),
        "status": status,
        "peak_hz": round(peak_hz, 3) if peak_hz is not None else None,
        "estimated_bpm": round(peak_hz * 60.0, 1) if peak_hz is not None else None,
        "scores": {
            "snr": round(chosen_ev["snr"], 3),
            "coherence": round(chosen_ev["coherence"], 3),
            "chrom_purity": round(chosen_ev["chrom_purity"], 3),
            "motion_stability": round(chosen_ev["motion_stability"], 3),
            "method_agreement": round(method_agreement, 3),
        },
        "pos_quality": round(pos_q, 3),
        "chrom_quality": round(chrom_q, 3),
        "patch_count": k,
        "mean_shift_px": round(mean_shift_px, 3),
        "warnings": warnings,
        "note": "Qualitative chromatic signal indicator only; not a validated medical or physiological monitor.",
    }


def quality_gain_factor(quality: float, adaptive: bool = True) -> float:
    """Smoothstep gain multiplier in [0.05, 1.0] (or 0 when very unreliable) to suppress noise."""
    if not adaptive:
        return 1.0
    lo, hi = 0.22, 0.58
    t = float(np.clip((quality - lo) / (hi - lo), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def apply_hue_preserving_soft_limit(base_bgr: np.ndarray, delta_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Add delta_bgr to base_bgr with smooth hue-preserving headroom compression near 0 and 1.

    Unlike naive hard clipping (which clips one channel early and shifts skin hue to neon
    magenta/cyan), this scales the 3-channel delta vector uniformly per pixel when approaching
    the [0, 1] boundary so skin color transitions stay natural.
    """
    raw = base_bgr + delta_bgr
    raw_clipped = float(np.mean((raw < 0.0) | (raw > 1.0)))

    # Maximum allowable scalar scale k in [0, 1] before any channel hits 0 or 1
    headroom_pos = np.maximum(1.0 - base_bgr, 1e-4)
    headroom_neg = np.maximum(base_bgr, 1e-4)
    ratio = np.where(delta_bgr >= 0.0, delta_bgr / headroom_pos, -delta_bgr / headroom_neg)
    max_ratio = np.max(ratio, axis=2, keepdims=True)  # (H, W, 1)

    # Smooth tanh compression when max_ratio exceeds 0.65 of available headroom
    # For small deltas (max_ratio <= 0.65), scale == 1.0 (exact linear amplification!)
    soft_limit = 0.96
    excess = np.maximum(max_ratio - 0.65, 0.0)
    compressed_ratio = 0.65 + (soft_limit - 0.65) * np.tanh(excess / (soft_limit - 0.65))
    scale = np.where(max_ratio > 0.65, compressed_ratio / np.maximum(max_ratio, 1e-6), 1.0)

    result = np.clip(base_bgr + delta_bgr * scale, 0.0, 1.0)
    return result, raw_clipped


# ---------------------------------------------------------------------------
# Offline Zero-Phase Linear Color Helper & Pulse-Guided Color Processor
# ---------------------------------------------------------------------------

def prepare_zero_phase_linear_color(
    source_path: Path,
    frame_count: int,
    low: float,
    high: float,
    fps: float,
    levels: int,
    order: int,
    work_dir: Path,
) -> np.memmap:
    """Bounded-memory zero-phase Gaussian-top temporal bandpass for Linear Color EVM."""
    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise ValueError("Could not read prepared crop for zero-phase color filtering")
    store = None
    try:
        for idx in range(frame_count):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Could not read all frames for zero-phase color filtering")
            img = frame.astype(np.float32) / 255.0
            top = pyramid(img, levels)[-1]
            if store is None:
                store = np.memmap(work_dir / "linear_color_top.bin", mode="w+", dtype="float32", shape=(frame_count, *top.shape))
            store[idx] = top
    finally:
        cap.release()
    if store is None:
        raise ValueError("No frames available for zero-phase color filtering")
    filtered = _safe_bandpass_nd(store, low, high, fps, order=order, zero_phase=True)
    store[:] = filtered
    store.flush()
    return store


def prepare_offline_pulse_color(
    source_path: Path,
    frame_count: int,
    norm_points: np.ndarray,
    full_size: tuple[int, int],
    crop_origin: tuple[int, int],
    crop_size: tuple[int, int],
    low: float,
    high: float,
    fps: float,
    levels: int,
    order: int,
    zero_phase: bool,
    rppg_method: str,
    stabilized: bool,
    motion_shifts: np.ndarray | None,
    work_dir: Path,
) -> dict:
    """Pass 1 of offline pulse-guided color magnification (bounded RAM via memmap).

    1. Tracks ROI shift if crop was not stabilized.
    2. Extracts multi-patch anti-glare RGB means + chrominance-normalized low-res grid.
    3. Runs multi-patch POS/CHROM extraction & 4-factor reliability scoring.
    4. Bandpasses the chrominance grid and computes local quadrature regression so each
       spatial cell amplifies only its own measured, pulse-coherent chromatic variation.
    """
    crop_w, crop_h = crop_size
    base_mask = polygon_crop_mask((crop_h, crop_w), norm_points, full_size, crop_origin)
    patch_masks = build_patch_masks(base_mask, grid=3)

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise ValueError("Could not read prepared crop for pulse-guided processing")

    patch_rgb = np.zeros((len(patch_masks), frame_count, 3), dtype=np.float64)
    grid_store = None
    untracked_shifts = np.zeros((frame_count, 2), dtype=np.float32)
    tracker = None

    try:
        for idx in range(frame_count):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Could not read all frames for pulse-guided processing")
            img = frame.astype(np.float32) / 255.0

            # If crop wasn't stabilized, track the polygon's translation so the mask follows movement
            if not stabilized:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                if tracker is None:
                    ys, xs = np.nonzero(base_mask > 0.25)
                    if len(xs) >= 16:
                        from .analysis import _PatchTracker
                        roi = [
                            float(xs.min()) / crop_w,
                            float(ys.min()) / crop_h,
                            max(0.05, float(xs.max() - xs.min() + 1) / crop_w),
                            max(0.05, float(ys.max() - ys.min() + 1) / crop_h),
                        ]
                        tracker = _PatchTracker(gray, roi)
                else:
                    dx, dy = tracker.track(gray)
                    untracked_shifts[idx] = (dx, dy)

            shift_xy = (float(untracked_shifts[idx, 0]), float(untracked_shifts[idx, 1]))
            if not stabilized and (abs(shift_xy[0]) > 0.5 or abs(shift_xy[1]) > 0.5):
                frame_mask = polygon_crop_mask((crop_h, crop_w), norm_points, full_size, crop_origin, shift_xy=shift_xy)
                frame_patches = build_patch_masks(frame_mask, grid=3)
                if len(frame_patches) != len(patch_masks):
                    frame_patches = patch_masks
            else:
                frame_patches = patch_masks

            glare_w = anti_glare_weight(img)
            patch_rgb[:, idx, :] = extract_patch_rgb_means(img, frame_patches, glare_w)

            # Downsample via Gaussian pyramid (keeps local arterial/regional contrast while crushing sensor noise)
            top = pyramid(img, min(levels, 4))[-1]
            if grid_store is None:
                grid_store = np.memmap(
                    work_dir / "pulse_grid.bin", mode="w+", dtype="float32", shape=(frame_count, *top.shape)
                )
            grid_store[idx] = top
    finally:
        cap.release()

    if grid_store is None:
        raise ValueError("No frames available for pulse-guided processing")

    effective_shifts = motion_shifts if (stabilized and motion_shifts is not None) else untracked_shifts
    pulse_info = extract_pulse_reference(
        patch_rgb=patch_rgb,
        fps=fps,
        low=low,
        high=high,
        order=order,
        zero_phase=zero_phase,
        rppg_method=rppg_method,
        motion_shifts=effective_shifts,
    )

    # Chrominance-normalize every cell of the downsampled grid BEFORE temporal bandpass
    # This mathematically removes multiplicative lighting flicker pixel-by-pixel!
    arr = np.asarray(grid_store, dtype=np.float32)  # (T, gh, gw, 3) BGR
    dc_mean = np.maximum(np.mean(arr, axis=0, keepdims=True), 1e-3)
    rel = arr / dc_mean - 1.0
    achromatic = np.mean(rel, axis=3, keepdims=True)
    chrom_delta = (rel - achromatic) * dc_mean

    filtered = _safe_bandpass_nd(chrom_delta, low, high, fps, order=order, zero_phase=zero_phase)

    # Local quadrature projection onto (ref_unit, quad_unit) in overlapping temporal windows
    # Preserves local amplitude, local RGB absorption ratio, and local phase / pulse transit wave,
    # while eliminating out-of-band noise and uncorrelated motion!
    ref_u = pulse_info["ref_unit"].astype(np.float32)
    quad_u = pulse_info["quad_unit"].astype(np.float32)

    recon_store = np.memmap(work_dir / "pulse_recon.bin", mode="w+", dtype="float32", shape=filtered.shape)
    win = max(int(round(fps * 6.0)), 48)
    if frame_count <= win * 1.4:
        # Single full-clip quadrature projection
        r_pow = float(np.mean(ref_u * ref_u)) + 1e-8
        q_pow = float(np.mean(quad_u * quad_u)) + 1e-8
        beta_c = np.mean(filtered * ref_u[:, None, None, None], axis=0) / r_pow
        beta_s = np.mean(filtered * quad_u[:, None, None, None], axis=0) / q_pow
        proj = beta_c[None] * ref_u[:, None, None, None] + beta_s[None] * quad_u[:, None, None, None]
        # Local R^2 gate: suppress spatial cells whose variance is NOT explained by the coherent pulse
        tot_var = np.mean(filtered * filtered, axis=(0, 3), keepdims=True) + 1e-10
        exp_var = np.mean(proj * proj, axis=(0, 3), keepdims=True)
        r2 = np.clip(exp_var / tot_var, 0.0, 1.0)
        # Smooth spatial R^2 map and apply soft threshold so pulsing regions stay crisp and dead skin stays quiet
        r2_2d = cv2.GaussianBlur(r2[0, :, :, 0].astype(np.float32), (3, 3), 0)
        local_w = np.clip((r2_2d - 0.06) / 0.35, 0.0, 1.0)[None, :, :, None]
        recon_store[:] = proj * local_w
    else:
        # Windowed overlap-add for long clips (tracks genuine heart-rate & amplitude changes over time)
        hop = max(1, win // 2)
        acc = np.zeros_like(filtered, dtype=np.float32)
        wsum = np.zeros((frame_count, 1, 1, 1), dtype=np.float32)
        hann_1d = np.hanning(win).astype(np.float32)
        starts = list(range(0, max(1, frame_count - win + 1), hop))
        if starts[-1] + win < frame_count:
            starts.append(frame_count - win)
        for s0 in starts:
            s1 = min(frame_count, s0 + win)
            seg_f = filtered[s0:s1]
            seg_r = ref_u[s0:s1]
            seg_q = quad_u[s0:s1]
            hw = hann_1d[: s1 - s0][:, None, None, None]
            r_pow = float(np.mean(seg_r * seg_r)) + 1e-8
            q_pow = float(np.mean(seg_q * seg_q)) + 1e-8
            beta_c = np.mean(seg_f * seg_r[:, None, None, None], axis=0) / r_pow
            beta_s = np.mean(seg_f * seg_q[:, None, None, None], axis=0) / q_pow
            proj = beta_c[None] * seg_r[:, None, None, None] + beta_s[None] * seg_q[:, None, None, None]
            tot_var = np.mean(seg_f * seg_f, axis=(0, 3), keepdims=True) + 1e-10
            exp_var = np.mean(proj * proj, axis=(0, 3), keepdims=True)
            r2_2d = cv2.GaussianBlur(np.clip(exp_var / tot_var, 0.0, 1.0)[0, :, :, 0].astype(np.float32), (3, 3), 0)
            local_w = np.clip((r2_2d - 0.06) / 0.35, 0.0, 1.0)[None, :, :, None]
            acc[s0:s1] += (proj * local_w) * hw
            wsum[s0:s1] += hw
        recon_store[:] = acc / np.maximum(wsum, 1e-6)
    recon_store.flush()

    # Keep only public serializable metrics in pulse_report
    public_report = {k: v for k, v in pulse_info.items() if k not in ("ref_unit", "quad_unit")}
    return {
        "recon": recon_store,
        "base_mask": base_mask,
        "shifts": untracked_shifts,
        "stabilized": stabilized,
        "norm_points": norm_points,
        "full_size": full_size,
        "crop_origin": crop_origin,
        "report": public_report,
    }


def render_offline_pulse_frame(
    frame_bgr_u8: np.ndarray,
    recon_low: np.ndarray,
    gain: float,
    prepared: dict,
    frame_idx: int,
    adaptive_gain: bool = True,
) -> tuple[np.ndarray, float]:
    """Reconstruct one amplified BGR frame from prepared pulse-guided state."""
    if gain == 0:
        return frame_bgr_u8.copy(), 0.0
    h, w = frame_bgr_u8.shape[:2]
    img = frame_bgr_u8.astype(np.float32) / 255.0

    # Upsample smoothly back to full crop resolution
    signal = cv2.resize(recon_low, (w, h), interpolation=cv2.INTER_CUBIC)

    if not prepared["stabilized"]:
        dx, dy = float(prepared["shifts"][frame_idx, 0]), float(prepared["shifts"][frame_idx, 1])
        mask = (
            polygon_crop_mask((h, w), prepared["norm_points"], prepared["full_size"], prepared["crop_origin"], shift_xy=(dx, dy))
            if (abs(dx) > 0.5 or abs(dy) > 0.5)
            else prepared["base_mask"]
        )
    else:
        mask = prepared["base_mask"]

    glare_w = anti_glare_weight(img)
    eff_gain = float(gain) * quality_gain_factor(prepared["report"]["quality"], adaptive=adaptive_gain)
    delta = signal * (eff_gain * (mask * glare_w)[:, :, None])
    out_f, raw_clipped = apply_hue_preserving_soft_limit(img, delta)
    return np.rint(out_f * 255.0).astype(np.uint8), raw_clipped


# ---------------------------------------------------------------------------
# Live Streaming Pulse-Guided Color Magnifier (CPU + PyTorch CUDA)
# ---------------------------------------------------------------------------

class LivePulseMagnifier(Magnifier):
    """Causal, O(1)-memory streaming pulse-guided color magnifier (CPU)."""

    def __init__(
        self,
        mode: str = "color",
        gain: float = 20,
        low: float = 0.7,
        high: float = 3.0,
        fps: float = 30,
        levels: int = 4,
        order: int = 2,
        min_detail: int = 0,
        rppg_method: str = "auto",
        adaptive_gain: bool = True,
        target_roi: list[float] | None = None,
    ):
        if mode != "color":
            raise ValueError("Pulse-guided magnification requires color mode")
        if rppg_method not in VALID_RPPG_METHODS:
            raise ValueError("rppg_method must be 'auto', 'pos', or 'chrom'")
        super().__init__(mode="color", gain=gain, low=low, high=high, fps=fps, levels=levels, order=order, min_detail=min_detail)
        self.rppg_method = rppg_method
        self.adaptive_gain = adaptive_gain
        self.target_roi = list(target_roi) if target_roi is not None else None

        self._window_len = max(32, int(round(self.fps * 4.5)))
        self._warmup_frames = max(24, int(round(self.fps * 2.0)))
        self._eval_interval = max(4, int(round(self.fps * 0.25)))
        self._frame_count = 0

        self._mask_shape: tuple[int, int] | None = None
        self._cached_roi: list[float] | None = None
        self._base_mask: np.ndarray | None = None
        self._patch_masks: list[np.ndarray] = []
        self._small_patch_masks: list[np.ndarray] = []
        self._small_size: tuple[int, int] | None = None
        self._patch_history: deque[np.ndarray] = deque(maxlen=self._window_len)
        self._shift_history: deque[tuple[float, float]] = deque(maxlen=self._window_len)
        self._prev_gray_small: np.ndarray | None = None

        # Causal state for low-res chrominance EMA baseline + temporal bandpass + local quadrature EMA
        self._dc_ema: np.ndarray | None = None
        self._chrom_filter: TemporalBandpass | None = None
        self._beta_c_ema: np.ndarray | None = None
        self._beta_s_ema: np.ndarray | None = None
        self._r_pow_ema: float = 1e-4
        self._q_pow_ema: float = 1e-4
        self._f_pow_ema: np.ndarray | None = None
        self._prev_ref: float = 0.0
        self._ref_deriv_scale: float = max(1.0, 2.0 * math.pi * 0.5 * (self.low + self.high) / self.fps)

        # Latest causal rPPG telemetry (polled by Session.status)
        self._quality: float = 0.0
        self._quality_ema: float = 0.0
        self._latest_ref: float = 0.0
        self._eval_lock = threading.Lock()
        self._eval_inflight: bool = False
        self._pending_eval_info: dict | None = None
        self.pulse_status: dict = {
            "active": True,
            "warming_up": True,
            "quality": 0.0,
            "status": "warming_up",
            "chosen_method": rppg_method,
            "peak_hz": None,
            "estimated_bpm": None,
            "effective_gain": 0.0,
            "used_roi": target_roi is not None,
            "scores": {"snr": 0.0, "coherence": 0.0, "chrom_purity": 0.0, "motion_stability": 1.0, "method_agreement": 0.0},
            "warnings": ["Warming up causal rPPG window… allow ~2–4 s."],
        }

    def set_target_roi(self, roi: list[float] | None):
        next_roi = list(roi) if roi is not None else None
        if next_roi != self.target_roi:
            self.target_roi = next_roi
            self._cached_roi = None
            self._patch_history.clear()

    def _ensure_masks(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        if self._mask_shape == (h, w) and self._cached_roi == self.target_roi and self._base_mask is not None:
            # Refresh auto-skin mask gently every ~1s if no manual ROI is set
            if self.target_roi is not None or (self._frame_count % max(1, int(self.fps)) != 0):
                return
        if self.target_roi is not None:
            self._base_mask = roi_rect_mask((h, w), self.target_roi)
            used_roi = True
        else:
            self._base_mask = auto_skin_mask(frame)
            used_roi = False
        new_patches = build_patch_masks(self._base_mask, grid=3)
        if len(new_patches) != len(self._patch_masks):
            self._patch_history.clear()
        self._patch_masks = new_patches
        small_w, small_h = min(w, 320), min(h, 180)
        self._small_size = (small_w, small_h)
        self._small_patch_masks = [
            cv2.resize(pm, (small_w, small_h), interpolation=cv2.INTER_AREA) for pm in new_patches
        ]
        self._mask_shape = (h, w)
        self._cached_roi = list(self.target_roi) if self.target_roi is not None else None
        self.pulse_status["used_roi"] = used_roi

    def _estimate_live_shift(self, img_f32: np.ndarray) -> tuple[float, float]:
        small = cv2.resize(cv2.cvtColor(img_f32, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)
        if self._prev_gray_small is None:
            self._prev_gray_small = small
            return 0.0, 0.0
        try:
            (dx, dy), resp = cv2.phaseCorrelate(self._prev_gray_small, small)
            self._prev_gray_small = small
            if math.isfinite(dx) and math.isfinite(dy) and resp > 0.05:
                scale = img_f32.shape[1] / 160.0
                return float(dx * scale), float(dy * scale)
        except cv2.error:
            self._prev_gray_small = small
        return 0.0, 0.0

    def _apply_eval_info(self, info: dict) -> None:
        self._quality = info["quality"]
        self._quality_ema = info["quality"] if self.pulse_status["warming_up"] else (0.7 * self._quality_ema + 0.3 * info["quality"])
        q_smooth = round(self._quality_ema, 3)
        status = "good" if q_smooth >= 0.55 else ("weak" if q_smooth >= 0.28 else "unreliable")
        eff_gain = round(self.gain * quality_gain_factor(q_smooth, adaptive=self.adaptive_gain), 1)
        warns = list(info["warnings"])
        if not self.pulse_status["used_roi"]:
            warns.append("Tip: draw a Target ROI over skin (wrist/face) for cleaner live rPPG extraction.")
        self.pulse_status = {
            "active": True,
            "warming_up": False,
            "quality": q_smooth,
            "status": status,
            "chosen_method": info["chosen_method"],
            "peak_hz": info["peak_hz"] if status != "unreliable" else None,
            "estimated_bpm": info["estimated_bpm"] if status != "unreliable" else None,
            "effective_gain": eff_gain,
            "used_roi": self.target_roi is not None,
            "scores": info["scores"],
            "warnings": warns,
        }

    def _run_eval_async(self, hist: np.ndarray, shifts_arr: np.ndarray) -> None:
        try:
            info = extract_pulse_reference(
                patch_rgb=hist,
                fps=self.fps,
                low=self.low,
                high=self.high,
                order=self.order,
                zero_phase=False,
                rppg_method=self.rppg_method,
                motion_shifts=shifts_arr,
            )
            with self._eval_lock:
                self._pending_eval_info = info
        except Exception:
            pass
        finally:
            with self._eval_lock:
                self._eval_inflight = False

    def _update_rppg_state(
        self,
        patch_means: np.ndarray,
        shift_xy: tuple[float, float],
        async_eval: bool = False,
    ) -> tuple[float, float]:
        self._patch_history.append(patch_means)
        prev_cum = self._shift_history[-1] if self._shift_history else (0.0, 0.0)
        self._shift_history.append((prev_cum[0] + shift_xy[0], prev_cum[1] + shift_xy[1]))

        # Harvest any completed background quality evaluation first
        pending = None
        with self._eval_lock:
            if self._pending_eval_info is not None:
                pending = self._pending_eval_info
                self._pending_eval_info = None
        if pending is not None:
            self._apply_eval_info(pending)

        n = len(self._patch_history)
        if n < 12:
            return 0.0, 0.0

        # Compute instantaneous causal reference value on every frame (fast O(W) on 1D patch series),
        # and full spectral/multi-patch quality every ~0.25s
        hist = np.stack(self._patch_history, axis=1)  # (K, W, 3)
        # Fast causal POS projection on mean patch RGB for smooth per-frame reference
        mean_rgb = np.mean(hist, axis=0)  # (W, 3)
        win_pos = min(n, max(6, int(round(1.6 * self.fps))))
        seg = mean_rgb[-win_pos:]
        dc = np.maximum(np.mean(seg, axis=0), 1e-4)
        cn = seg / dc
        s1 = cn[:, 1] - cn[:, 2]
        s2 = cn[:, 1] + cn[:, 2] - 2.0 * cn[:, 0]
        alpha = float(np.clip(np.std(s1) / (np.std(s2) + 1e-8), 0.0, 5.0))
        raw_inst = float((s1[-1] + alpha * s2[-1]) - np.mean(s1 + alpha * s2))

        if not hasattr(self, "_ref_bp"):
            self._ref_bp = TemporalBandpass(self.low, self.high, self.fps, self.order)
        ref_val = float(self._ref_bp.apply(np.array([raw_inst], dtype=np.float32))[0])
        quad_val = (ref_val - self._prev_ref) / self._ref_deriv_scale
        self._prev_ref = ref_val

        # Periodic full multi-patch POS/CHROM quality evaluation
        if n >= self._warmup_frames and (self._frame_count % self._eval_interval == 0 or self.pulse_status["warming_up"]):
            shifts_arr = np.asarray(self._shift_history, dtype=np.float32)
            if async_eval:
                launch = False
                with self._eval_lock:
                    if not self._eval_inflight:
                        self._eval_inflight = True
                        launch = True
                if launch:
                    threading.Thread(
                        target=self._run_eval_async,
                        args=(hist, shifts_arr),
                        daemon=True,
                        name="pulse-rppg-eval",
                    ).start()
            else:
                info = extract_pulse_reference(
                    patch_rgb=hist,
                    fps=self.fps,
                    low=self.low,
                    high=self.high,
                    order=self.order,
                    zero_phase=False,
                    rppg_method=self.rppg_method,
                    motion_shifts=shifts_arr,
                )
                self._apply_eval_info(info)
        elif n < self._warmup_frames:
            pct = int(round(100.0 * n / self._warmup_frames))
            self.pulse_status["warming_up"] = True
            self.pulse_status["status"] = "warming_up"
            self.pulse_status["effective_gain"] = 0.0
            self.pulse_status["warnings"] = [f"Warming up causal rPPG window ({pct}%)…"]

        return ref_val, quad_val

    def _compute_lowres_chrom_filtered(self, img_f32: np.ndarray) -> np.ndarray:
        top = pyramid(img_f32, min(self.levels, 4))[-1]
        alpha_dc = 1.0 / max(self.fps * 1.8, 10.0)
        if self._dc_ema is None or self._dc_ema.shape != top.shape:
            self._dc_ema = top.copy()
            self._chrom_filter = TemporalBandpass(self.low, self.high, self.fps, self.order)
            self._beta_c_ema = np.zeros_like(top)
            self._beta_s_ema = np.zeros_like(top)
            self._f_pow_ema = np.full(top.shape[:2], 1e-8, dtype=np.float32)
        else:
            self._dc_ema = (1.0 - alpha_dc) * self._dc_ema + alpha_dc * top
        dc = np.maximum(self._dc_ema, 1e-3)
        rel = top / dc - 1.0
        achrom = np.mean(rel, axis=2, keepdims=True)
        chrom_delta = (rel - achrom) * dc
        return self._chrom_filter.apply(chrom_delta)

    def process(self, frame: np.ndarray) -> np.ndarray:
        self._frame_count += 1
        if self.gain == 0:
            self.clipped = 0.0
            self.pulse_status["effective_gain"] = 0.0
            return frame.copy()

        h, w = frame.shape[:2]
        self._ensure_masks(frame)
        img = frame.astype(np.float32) / 255.0
        glare_w = anti_glare_weight(img)
        small_w, small_h = self._small_size
        if (w, h) != (small_w, small_h):
            small_img = cv2.resize(img, (small_w, small_h), interpolation=cv2.INTER_AREA)
            small_glare = cv2.resize(glare_w, (small_w, small_h), interpolation=cv2.INTER_AREA)
        else:
            small_img, small_glare = img, glare_w
        patch_means = extract_patch_rgb_means(small_img, self._small_patch_masks, small_glare)
        shift_xy = self._estimate_live_shift(small_img)
        ref_val, quad_val = self._update_rppg_state(patch_means, shift_xy)

        f_low = self._compute_lowres_chrom_filtered(img)

        # Update causal EMA local quadrature regression on the tiny low-res grid
        eta = 1.0 / max(self.fps * 2.0, 12.0)
        self._r_pow_ema = (1.0 - eta) * self._r_pow_ema + eta * (ref_val * ref_val)
        self._q_pow_ema = (1.0 - eta) * self._q_pow_ema + eta * (quad_val * quad_val)
        self._beta_c_ema = (1.0 - eta) * self._beta_c_ema + eta * (f_low * ref_val)
        self._beta_s_ema = (1.0 - eta) * self._beta_s_ema + eta * (f_low * quad_val)
        f_energy = np.mean(f_low * f_low, axis=2)
        self._f_pow_ema = (1.0 - eta) * self._f_pow_ema + eta * f_energy

        if self.pulse_status["warming_up"]:
            self.clipped = 0.0
            return frame.copy()

        bc = self._beta_c_ema / (self._r_pow_ema + 1e-8)
        bs = self._beta_s_ema / (self._q_pow_ema + 1e-8)
        recon_low = bc * ref_val + bs * quad_val

        # Local explained-variance gating
        exp_energy = np.mean(bc * bc * self._r_pow_ema + bs * bs * self._q_pow_ema, axis=2)
        r2 = np.clip(exp_energy / (self._f_pow_ema + 1e-10), 0.0, 1.0)
        local_w = np.clip((cv2.GaussianBlur(r2.astype(np.float32), (3, 3), 0) - 0.06) / 0.35, 0.0, 1.0)
        recon_low = recon_low * local_w[:, :, None]

        eff_gain = float(self.gain) * quality_gain_factor(self._quality_ema, adaptive=self.adaptive_gain)
        self.pulse_status["effective_gain"] = round(eff_gain, 1)
        if eff_gain < 0.05:
            self.clipped = 0.0
            return frame.copy()

        signal = cv2.resize(recon_low, (w, h), interpolation=cv2.INTER_CUBIC)
        delta = signal * (eff_gain * (self._base_mask * glare_w)[:, :, None])
        out_f, raw_clipped = apply_hue_preserving_soft_limit(img, delta)
        self.clipped = raw_clipped
        return np.rint(out_f * 255.0).astype(np.uint8)


class CudaLivePulseMagnifier(LivePulseMagnifier):
    """GPU-accelerated causal streaming pulse-guided color magnifier (PyTorch CUDA).

    Runs Gaussian downsampling, anti-glare weighting, multi-patch RGB reduction,
    upsampling, hue-preserving soft limiting, and optional NV12/nvJPEG I/O directly
    on CUDA tensors with fused Triton kernels for smooth 60 FPS live execution.
    """

    def __init__(self, **settings):
        super().__init__(**settings)
        import torch
        import torch.nn.functional as F
        from . import cuda_kernels as ck

        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
        torch.empty(1, device="cuda")
        torch.backends.cudnn.benchmark = True
        self.torch = torch
        self.F = F
        self._ck = ck
        self._use_triton = ck.TRITON_AVAILABLE
        kernel = torch.tensor([1, 4, 6, 4, 1], device="cuda", dtype=torch.float32) / 16.0
        self.kernel = (kernel[:, None] * kernel[None, :])[None, None].repeat(3, 1, 1, 1)
        self._mask_tensor = None
        self._mask_tensor_key = None
        self._small_patches_gpu = None
        self._small_patches_key = None

        self._ws_shape: tuple[int, int] | None = None
        self._pinned_in = None
        self._pinned_in_np = None
        self._pinned_nv12 = None
        self._pinned_nv12_np = None
        self._pinned_out = None
        self._pinned_out_np = None
        self._pinned_orig_bgr = None
        self._pinned_orig_bgr_np = None
        self._gpu_u8_in = None
        self._gpu_nv12_in = None
        self._gpu_bgr_f32 = None
        self._gpu_orig_rgb_u8 = None
        self._gpu_orig_bgr_u8 = None
        self._gpu_out_bgr_u8 = None
        self._gpu_out_rgb_u8 = None
        self._gpu_prev_orig_rgb = None
        self._gpu_prev_amp_rgb = None
        self._clip_counter = torch.zeros(1, device="cuda", dtype=torch.int32)
        self._pyr_bufs = []

    def _ensure_workspace(self, height: int, width: int) -> None:
        if self._ws_shape == (height, width):
            return
        torch = self.torch
        self._ws_shape = (height, width)
        self._pinned_in = torch.empty((height, width, 3), dtype=torch.uint8, pin_memory=True)
        self._pinned_in_np = self._pinned_in.numpy()
        self._pinned_out = torch.empty((height, width, 3), dtype=torch.uint8, pin_memory=True)
        self._pinned_out_np = self._pinned_out.numpy()
        self._gpu_u8_in = torch.empty((height, width, 3), dtype=torch.uint8, device="cuda")
        self._gpu_bgr_f32 = torch.empty((1, 3, height, width), dtype=torch.float32, device="cuda")
        self._gpu_orig_rgb_u8 = torch.empty((3, height, width), dtype=torch.uint8, device="cuda")
        self._gpu_out_bgr_u8 = torch.empty((height, width, 3), dtype=torch.uint8, device="cuda")
        self._gpu_out_rgb_u8 = torch.empty((3, height, width), dtype=torch.uint8, device="cuda")
        if width > 1920:
            prev_h = max(2, int(round(height * (1920.0 / float(width)))) & ~1)
            self._gpu_prev_orig_rgb = torch.empty((3, prev_h, 1920), dtype=torch.uint8, device="cuda")
            self._gpu_prev_amp_rgb = torch.empty((3, prev_h, 1920), dtype=torch.uint8, device="cuda")
        else:
            self._gpu_prev_orig_rgb = None
            self._gpu_prev_amp_rgb = None

        shapes = [(height, width)]
        h, w = height, width
        for _ in range(min(self.levels, 4)):
            if min(h, w) < 8:
                break
            h, w = (h + 1) // 2, (w + 1) // 2
            shapes.append((h, w))
        self._pyr_bufs = [self._gpu_bgr_f32] + [
            torch.empty((1, 3, sh, sw), dtype=torch.float32, device="cuda")
            for sh, sw in shapes[1:]
        ]

    def _ensure_nv12_workspace(self, height: int, width: int) -> None:
        self._ensure_workspace(height, width)
        nv12_len = height * width * 3 // 2
        if self._gpu_nv12_in is not None and self._gpu_nv12_in.numel() == nv12_len:
            return
        torch = self.torch
        self._pinned_nv12 = torch.empty((nv12_len,), dtype=torch.uint8, pin_memory=True)
        self._pinned_nv12_np = self._pinned_nv12.numpy()
        self._gpu_nv12_in = torch.empty((nv12_len,), dtype=torch.uint8, device="cuda")
        self._gpu_orig_bgr_u8 = torch.empty((height, width, 3), dtype=torch.uint8, device="cuda")
        self._pinned_orig_bgr = torch.empty((height, width, 3), dtype=torch.uint8, pin_memory=True)
        self._pinned_orig_bgr_np = self._pinned_orig_bgr.numpy()

    def _down_gpu(self, tensor):
        return self.F.conv2d(self.F.pad(tensor, (2, 2, 2, 2), mode="reflect"), self.kernel, stride=2, groups=3)

    def _ensure_masks_from_shape(self, height: int, width: int, frame_for_auto: np.ndarray | None) -> None:
        if self._mask_shape == (height, width) and self._cached_roi == self.target_roi and self._base_mask is not None:
            if self.target_roi is not None or (self._frame_count % max(1, int(self.fps)) != 0):
                return
        if self.target_roi is not None:
            self._base_mask = roi_rect_mask((height, width), self.target_roi)
            used_roi = True
        else:
            if frame_for_auto is None:
                # Build auto skin mask from downsampled GPU image to avoid full-res D2H
                small_bgr = self.F.interpolate(self._gpu_bgr_f32, size=(min(height, 180), min(width, 320)), mode="area")
                small_u8 = (small_bgr[0].permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy()
                small_mask = auto_skin_mask(small_u8)
                self._base_mask = cv2.resize(small_mask, (width, height), interpolation=cv2.INTER_LINEAR)
            else:
                self._base_mask = auto_skin_mask(frame_for_auto)
            used_roi = False
        new_patches = build_patch_masks(self._base_mask, grid=3)
        if len(new_patches) != len(self._patch_masks):
            self._patch_history.clear()
        self._patch_masks = new_patches
        small_w, small_h = min(width, 320), min(height, 180)
        self._small_size = (small_w, small_h)
        self._small_patch_masks = [
            cv2.resize(pm, (small_w, small_h), interpolation=cv2.INTER_AREA) for pm in new_patches
        ]
        self._mask_shape = (height, width)
        self._cached_roi = list(self.target_roi) if self.target_roi is not None else None
        self.pulse_status["used_roi"] = used_roi

    def _run_pulse_gpu_core(
        self,
        height: int,
        width: int,
        frame_for_auto: np.ndarray | None,
        write_bgr: bool,
        write_rgb: bool,
        async_eval: bool = False,
    ) -> bool:
        """Run pulse-guided CUDA pipeline on self._gpu_bgr_f32.

        Returns True if amplified output was written to _gpu_out_* buffers, or False if
        warming up / eff_gain < 0.05 (caller should pass original frame through).
        """
        torch = self.torch
        F = self.F
        ck = self._ck
        img_t = self._gpu_bgr_f32

        self._ensure_masks_from_shape(height, width, frame_for_auto)

        # Anti-glare weight on GPU
        cmax = img_t.max(dim=1, keepdim=True).values
        cmin = img_t.min(dim=1, keepdim=True).values
        glare_t = ((0.99 - cmax) / 0.09).clamp(0.0, 1.0) * ((cmin - 0.02) / 0.06).clamp(0.0, 1.0)

        # Downsample Gaussian pyramid on GPU
        if self._use_triton:
            for i in range(len(self._pyr_bufs) - 1):
                ck.pyr_down_5x5(self._pyr_bufs[i], self._pyr_bufs[i + 1])
            top_t = self._pyr_bufs[-1]
        else:
            cur = img_t
            for _ in range(min(self.levels, 4)):
                if min(cur.shape[-2:]) < 8:
                    break
                cur = self._down_gpu(cur)
            top_t = cur
        top_np = top_t[0].permute(1, 2, 0).cpu().numpy()

        # Patch RGB means on GPU (tiny K x HW matmul) + shift on 160x90 gray
        small_w, small_h = self._small_size
        small_t = F.interpolate(img_t, size=(small_h, small_w), mode="area")
        small_glare_t = F.interpolate(glare_t, size=(small_h, small_w), mode="area")

        patches_key = (id(self._base_mask), len(self._small_patch_masks), small_h, small_w)
        if self._small_patches_key != patches_key:
            stacked = np.stack(self._small_patch_masks, axis=0).astype(np.float32)  # (K, sh, sw)
            self._small_patches_gpu = torch.from_numpy(np.ascontiguousarray(stacked)).to("cuda").reshape(len(self._small_patch_masks), -1)
            self._small_patches_key = patches_key

        w_mat = self._small_patches_gpu * small_glare_t.reshape(1, -1)  # (K, N)
        denom = w_mat.sum(dim=1, keepdim=True)
        fallback_mask = denom < 1e-4
        if fallback_mask.any():
            w_mat = torch.where(fallback_mask, self._small_patches_gpu, w_mat)
            denom = w_mat.sum(dim=1, keepdim=True) + 1e-6
        # BGR -> RGB order for rPPG extractors
        small_rgb_flat = small_t[0].flip(0).reshape(3, -1).transpose(0, 1)  # (N, 3)
        patch_means = (w_mat @ small_rgb_flat / denom).double().cpu().numpy()

        # Tiny 160x90 gray for phaseCorrelate shift estimate
        gray_160 = (
            small_t[:, 0:1] * 0.114 + small_t[:, 1:2] * 0.587 + small_t[:, 2:3] * 0.299
        )
        if (small_h, small_w) != (90, 160):
            gray_160 = F.interpolate(gray_160, size=(90, 160), mode="area")
        gray_np = gray_160[0, 0].cpu().numpy()
        shift_xy = self._estimate_live_shift_gray(gray_np, width)
        ref_val, quad_val = self._update_rppg_state(patch_means, shift_xy, async_eval=async_eval)

        # Causal chrominance bandpass & local regression on tiny low-res grid (e.g. 80x45)
        alpha_dc = 1.0 / max(self.fps * 1.8, 10.0)
        if self._dc_ema is None or self._dc_ema.shape != top_np.shape:
            self._dc_ema = top_np.copy()
            self._chrom_filter = TemporalBandpass(self.low, self.high, self.fps, self.order)
            self._beta_c_ema = np.zeros_like(top_np)
            self._beta_s_ema = np.zeros_like(top_np)
            self._f_pow_ema = np.full(top_np.shape[:2], 1e-8, dtype=np.float32)
        else:
            self._dc_ema = (1.0 - alpha_dc) * self._dc_ema + alpha_dc * top_np
        dc = np.maximum(self._dc_ema, 1e-3)
        rel = top_np / dc - 1.0
        chrom_delta = (rel - np.mean(rel, axis=2, keepdims=True)) * dc
        f_low = self._chrom_filter.apply(chrom_delta)

        eta = 1.0 / max(self.fps * 2.0, 12.0)
        self._r_pow_ema = (1.0 - eta) * self._r_pow_ema + eta * (ref_val * ref_val)
        self._q_pow_ema = (1.0 - eta) * self._q_pow_ema + eta * (quad_val * quad_val)
        self._beta_c_ema = (1.0 - eta) * self._beta_c_ema + eta * (f_low * ref_val)
        self._beta_s_ema = (1.0 - eta) * self._beta_s_ema + eta * (f_low * quad_val)
        self._f_pow_ema = (1.0 - eta) * self._f_pow_ema + eta * np.mean(f_low * f_low, axis=2)

        if self.pulse_status["warming_up"]:
            self.clipped = 0.0
            return False

        bc = self._beta_c_ema / (self._r_pow_ema + 1e-8)
        bs = self._beta_s_ema / (self._q_pow_ema + 1e-8)
        recon_low = bc * ref_val + bs * quad_val
        exp_energy = np.mean(bc * bc * self._r_pow_ema + bs * bs * self._q_pow_ema, axis=2)
        r2 = np.clip(exp_energy / (self._f_pow_ema + 1e-10), 0.0, 1.0)
        local_w = np.clip((cv2.GaussianBlur(r2.astype(np.float32), (3, 3), 0) - 0.06) / 0.35, 0.0, 1.0)
        recon_low = (recon_low * local_w[:, :, None]).astype(np.float32)

        eff_gain = float(self.gain) * quality_gain_factor(self._quality_ema, adaptive=self.adaptive_gain)
        self.pulse_status["effective_gain"] = round(eff_gain, 1)
        if eff_gain < 0.05:
            self.clipped = 0.0
            return False

        mask_key = (id(self._base_mask), height, width)
        if self._mask_tensor_key != mask_key:
            self._mask_tensor = torch.from_numpy(np.ascontiguousarray(self._base_mask)).to("cuda")[None, None].contiguous()
            self._mask_tensor_key = mask_key

        recon_t = torch.from_numpy(np.ascontiguousarray(recon_low)).to("cuda").permute(2, 0, 1)[None].contiguous()
        sig_full = F.interpolate(recon_t, size=(height, width), mode="bicubic", align_corners=False).contiguous()

        if self._use_triton:
            ck.pulse_soft_limit_u8(
                img_t,
                sig_full,
                self._mask_tensor,
                glare_t.contiguous(),
                eff_gain,
                self._clip_counter,
                bgr_u8=self._gpu_out_bgr_u8 if write_bgr else None,
                rgb_u8=self._gpu_out_rgb_u8 if write_rgb else None,
            )
            return True

        delta_t = sig_full * (eff_gain * self._mask_tensor * glare_t)
        raw = img_t + delta_t
        self._clip_counter.fill_(int(((raw < 0.0) | (raw > 1.0)).sum().item()))

        hr_pos = (1.0 - img_t).clamp(min=1e-4)
        hr_neg = img_t.clamp(min=1e-4)
        ratio = torch.where(delta_t >= 0.0, delta_t / hr_pos, -delta_t / hr_neg)
        max_ratio = ratio.max(dim=1, keepdim=True).values
        soft_limit = 0.96
        excess = (max_ratio - 0.65).clamp(min=0.0)
        compressed = 0.65 + (soft_limit - 0.65) * torch.tanh(excess / (soft_limit - 0.65))
        scale = torch.where(max_ratio > 0.65, compressed / max_ratio.clamp(min=1e-6), torch.ones_like(max_ratio))
        result = (img_t + delta_t * scale).clamp(0.0, 1.0)
        u8_nchw = (result * 255.0).round().byte()[0]
        if write_bgr:
            self._gpu_out_bgr_u8.copy_(u8_nchw.permute(1, 2, 0))
        if write_rgb:
            self._gpu_out_rgb_u8[0].copy_(u8_nchw[2])
            self._gpu_out_rgb_u8[1].copy_(u8_nchw[1])
            self._gpu_out_rgb_u8[2].copy_(u8_nchw[0])
        return True

    def _estimate_live_shift_gray(self, small_gray: np.ndarray, full_w: int) -> tuple[float, float]:
        if self._prev_gray_small is None:
            self._prev_gray_small = small_gray
            return 0.0, 0.0
        try:
            (dx, dy), resp = cv2.phaseCorrelate(self._prev_gray_small, small_gray)
            self._prev_gray_small = small_gray
            if math.isfinite(dx) and math.isfinite(dy) and resp > 0.05:
                scale = full_w / 160.0
                return float(dx * scale), float(dy * scale)
        except cv2.error:
            self._prev_gray_small = small_gray
        return 0.0, 0.0

    def process(self, frame: np.ndarray) -> np.ndarray:
        torch = self.torch
        self._frame_count += 1
        if self.gain == 0:
            self.clipped = 0.0
            self.pulse_status["effective_gain"] = 0.0
            return frame.copy()

        h, w = frame.shape[:2]
        self._ensure_workspace(h, w)
        with torch.inference_mode():
            np.copyto(self._pinned_in_np, frame)
            self._gpu_u8_in.copy_(self._pinned_in, non_blocking=True)
            self._ck.hwc_bgr_u8_to_nchw_f32(self._gpu_u8_in, self._gpu_bgr_f32)
            produced = self._run_pulse_gpu_core(h, w, frame, write_bgr=True, write_rgb=False)
            if not produced:
                return frame.copy()
            self._pinned_out.copy_(self._gpu_out_bgr_u8, non_blocking=True)
            self.clipped = float(int(self._clip_counter.item())) / float(h * w * 3)
            return self._pinned_out_np.copy()

    def process_live_nv12(
        self,
        nv12_buf: np.ndarray,
        height: int,
        width: int,
        need_cpu_frames: bool = False,
        encode_preview: bool = True,
        jpeg_quality: int = 85,
    ) -> dict:
        torch = self.torch
        ck = self._ck
        self._frame_count += 1
        self._ensure_nv12_workspace(height, width)
        use_nvjpeg = encode_preview and ck.nvjpeg_available()
        want_orig_bgr = need_cpu_frames or (encode_preview and not use_nvjpeg)

        with torch.inference_mode():
            np.copyto(self._pinned_nv12_np, nv12_buf)
            self._gpu_nv12_in.copy_(self._pinned_nv12, non_blocking=True)
            ck.nv12_to_bgr_f32(
                self._gpu_nv12_in,
                height,
                width,
                self._gpu_bgr_f32,
                rgb_u8=self._gpu_orig_rgb_u8 if use_nvjpeg else None,
                bgr_u8=self._gpu_orig_bgr_u8 if want_orig_bgr else None,
            )

            if self.gain == 0:
                self.clipped = 0.0
                self.pulse_status["effective_gain"] = 0.0
                t_prev = time.monotonic()
                orig_jpg = (
                    ck.encode_jpeg_cuda(self._gpu_orig_rgb_u8, quality=jpeg_quality, dst_buf=self._gpu_prev_orig_rgb)
                    if use_nvjpeg
                    else None
                )
                preview_ms = (time.monotonic() - t_prev) * 1000.0 if use_nvjpeg else 0.0
                orig_cpu = None
                if want_orig_bgr:
                    self._pinned_orig_bgr.copy_(self._gpu_orig_bgr_u8, non_blocking=True)
                    torch.cuda.synchronize()
                    orig_cpu = self._pinned_orig_bgr_np.copy()
                return {
                    "orig_bgr": orig_cpu,
                    "amp_bgr": orig_cpu.copy() if orig_cpu is not None else None,
                    "orig_jpeg": orig_jpg,
                    "amp_jpeg": orig_jpg,
                    "preview_ms": preview_ms,
                }

            want_amp_bgr = need_cpu_frames or (encode_preview and not use_nvjpeg)
            produced = self._run_pulse_gpu_core(
                height, width, None, write_bgr=want_amp_bgr, write_rgb=use_nvjpeg, async_eval=True
            )
            if want_orig_bgr:
                self._pinned_orig_bgr.copy_(self._gpu_orig_bgr_u8, non_blocking=True)
            if produced and want_amp_bgr:
                self._pinned_out.copy_(self._gpu_out_bgr_u8, non_blocking=True)

            t_prev = time.monotonic()
            orig_jpg = None
            amp_jpg = None
            preview_ms = 0.0
            if use_nvjpeg:
                if produced:
                    orig_jpg, amp_jpg = ck.encode_jpeg_pair_cuda(
                        self._gpu_orig_rgb_u8,
                        self._gpu_out_rgb_u8,
                        quality=jpeg_quality,
                        dst_orig_buf=self._gpu_prev_orig_rgb,
                        dst_amp_buf=self._gpu_prev_amp_rgb,
                    )
                else:
                    orig_jpg = ck.encode_jpeg_cuda(
                        self._gpu_orig_rgb_u8, quality=jpeg_quality, dst_buf=self._gpu_prev_orig_rgb
                    )
                    amp_jpg = orig_jpg
                preview_ms = (time.monotonic() - t_prev) * 1000.0

            if produced:
                self.clipped = float(int(self._clip_counter.item())) / float(height * width * 3)
            elif want_orig_bgr:
                torch.cuda.synchronize()

            orig_cpu = self._pinned_orig_bgr_np.copy() if want_orig_bgr else None
            amp_cpu = (self._pinned_out_np.copy() if produced else orig_cpu.copy()) if want_amp_bgr else None
            return {
                "orig_bgr": orig_cpu,
                "amp_bgr": amp_cpu,
                "orig_jpeg": orig_jpg,
                "amp_jpeg": amp_jpg,
                "preview_ms": preview_ms,
            }

    def process_live_bgr(
        self,
        frame: np.ndarray,
        need_cpu_amp: bool = True,
        encode_preview: bool = True,
        jpeg_quality: int = 85,
    ) -> dict:
        torch = self.torch
        ck = self._ck
        self._frame_count += 1
        height, width = frame.shape[:2]
        self._ensure_workspace(height, width)
        use_nvjpeg = encode_preview and ck.nvjpeg_available()

        with torch.inference_mode():
            np.copyto(self._pinned_in_np, frame)
            self._gpu_u8_in.copy_(self._pinned_in, non_blocking=True)
            ck.hwc_bgr_u8_to_nchw_f32(
                self._gpu_u8_in,
                self._gpu_bgr_f32,
                rgb_u8=self._gpu_orig_rgb_u8 if use_nvjpeg else None,
            )

            if self.gain == 0:
                self.clipped = 0.0
                self.pulse_status["effective_gain"] = 0.0
                t_prev = time.monotonic()
                orig_jpg = (
                    ck.encode_jpeg_cuda(self._gpu_orig_rgb_u8, quality=jpeg_quality, dst_buf=self._gpu_prev_orig_rgb)
                    if use_nvjpeg
                    else None
                )
                preview_ms = (time.monotonic() - t_prev) * 1000.0 if use_nvjpeg else 0.0
                return {
                    "orig_bgr": frame,
                    "amp_bgr": frame.copy() if need_cpu_amp else None,
                    "orig_jpeg": orig_jpg,
                    "amp_jpeg": orig_jpg,
                    "preview_ms": preview_ms,
                }

            want_amp_bgr = need_cpu_amp or (encode_preview and not use_nvjpeg)
            produced = self._run_pulse_gpu_core(
                height, width, frame, write_bgr=want_amp_bgr, write_rgb=use_nvjpeg, async_eval=True
            )
            if produced and want_amp_bgr:
                self._pinned_out.copy_(self._gpu_out_bgr_u8, non_blocking=True)

            t_prev = time.monotonic()
            orig_jpg = None
            amp_jpg = None
            preview_ms = 0.0
            if use_nvjpeg:
                if produced:
                    orig_jpg, amp_jpg = ck.encode_jpeg_pair_cuda(
                        self._gpu_orig_rgb_u8,
                        self._gpu_out_rgb_u8,
                        quality=jpeg_quality,
                        dst_orig_buf=self._gpu_prev_orig_rgb,
                        dst_amp_buf=self._gpu_prev_amp_rgb,
                    )
                else:
                    orig_jpg = ck.encode_jpeg_cuda(
                        self._gpu_orig_rgb_u8, quality=jpeg_quality, dst_buf=self._gpu_prev_orig_rgb
                    )
                    amp_jpg = orig_jpg
                preview_ms = (time.monotonic() - t_prev) * 1000.0

            if produced:
                self.clipped = float(int(self._clip_counter.item())) / float(height * width * 3)

            amp_cpu = (self._pinned_out_np.copy() if produced else frame.copy()) if want_amp_bgr else None
            return {
                "orig_bgr": frame,
                "amp_bgr": amp_cpu,
                "orig_jpeg": orig_jpg,
                "amp_jpeg": amp_jpg,
                "preview_ms": preview_ms,
            }
