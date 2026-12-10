"""ML Diagnostics on extracted Method B vibration displacement traces.

Provides three lightweight, per-machine ML workflows trained directly on real
captured video features (no synthetic training data or giant checkpoints):

1. Unsupervised Anomaly Detection — symmetric bottleneck Autoencoder (PyTorch
   CUDA when available, exact NumPy Adam backprop fallback on CPU) trained on
   healthy baseline windows, producing training loss curve, reconstruction-error
   anomaly timeline, 2D PCA feature-space scatter, and top contributing features.
2. Supervised Operating-State / Fault Classifier — 2-layer Softmax MLP trained
   with an honest time-blocked holdout split (with overlap guard gap to prevent
   window leakage), producing confusion matrix, accuracy/macro-F1, permutation
   feature importance, and per-window class probability timeline.
3. STFT Spectrogram & K-Means++ Regime Discovery — 2D time-frequency heatmap
   with automatic unsupervised segmentation of operating regimes.
"""
from __future__ import annotations

import csv
import json
import math
import time
import uuid
from pathlib import Path

import numpy as np
from scipy.signal import stft, welch

from . import analysis, video_jobs

MODELS_DIR = Path(__file__).resolve().parents[2] / ".runtime" / "ml_models"
_PENDING_MODELS: dict[str, dict] = {}
_MAX_PENDING_MODELS = 12

FEATURE_NAMES = [
    "rms_x",
    "rms_y",
    "rms_total",
    "p2p_x",
    "p2p_y",
    "crest_factor",
    "kurtosis",
    "xy_anisotropy",
    "peak_hz",
    "peak_amp",
    "spectral_centroid",
    "spectral_entropy",
    "low_band_ratio",
    "high_band_ratio",
]

FEATURE_LABELS = {
    "rms_x": "RMS X (px)",
    "rms_y": "RMS Y (px)",
    "rms_total": "Total RMS (px)",
    "p2p_x": "Peak-to-Peak X",
    "p2p_y": "Peak-to-Peak Y",
    "crest_factor": "Crest Factor",
    "kurtosis": "Kurtosis",
    "xy_anisotropy": "X/Y Anisotropy",
    "peak_hz": "Dominant Freq (Hz)",
    "peak_amp": "Peak Amplitude (px)",
    "spectral_centroid": "Spectral Centroid",
    "spectral_entropy": "Spectral Entropy",
    "low_band_ratio": "Low-Band Energy",
    "high_band_ratio": "High-Band Energy",
}


FEATURE_MIN_SCALES = np.array([
    0.05,  # rms_x
    0.05,  # rms_y
    0.05,  # rms_total
    0.10,  # p2p_x
    0.10,  # p2p_y
    0.35,  # crest_factor
    0.65,  # kurtosis (high finite-sample variance on short windows)
    0.15,  # xy_anisotropy
    0.40,  # peak_hz
    0.06,  # peak_amp
    0.40,  # spectral_centroid
    0.15,  # spectral_entropy
    0.15,  # low_band_ratio
    0.15,  # high_band_ratio
], dtype=np.float64)


FEATURE_REL_FLOORS = np.array([
    0.25,  # rms_x (tolerate normal 15-20% camera/lighting amplitude jitter at same RPM)
    0.25,  # rms_y
    0.25,  # rms_total
    0.25,  # p2p_x
    0.25,  # p2p_y
    0.20,  # crest_factor
    0.25,  # kurtosis
    0.20,  # xy_anisotropy
    0.05,  # peak_hz (5% RPM shift = 1 sigma, sensitive to motor speed changes)
    0.25,  # peak_amp
    0.05,  # spectral_centroid
    0.20,  # spectral_entropy
    0.20,  # low_band_ratio
    0.20,  # high_band_ratio
], dtype=np.float64)


def _compute_anomaly_metrics(
    test_scores: np.ndarray,
    base_mean: float,
    threshold: float,
) -> tuple[float, float, float, str, np.ndarray]:
    """Compute smooth 0-100% anomaly score, inverse match %, binary window %, and verdict.

    When test reconstruction MSE matches the healthy baseline (<= base_mean), anomaly_pct -> 0%
    (match_pct -> 100%). As excess MSE rises past the healthy-to-threshold margin, anomaly_pct
    increases smoothly toward 100% (match_pct -> 0%).
    """
    anomalies = test_scores > threshold
    anomalous_windows_pct = round(float(np.mean(anomalies) * 100.0), 1)
    margin = max(float(threshold) - float(base_mean), 0.15)
    excess = np.maximum(0.0, test_scores - float(base_mean))
    ratio = excess / margin
    # Smooth monotonic Hill curve: r=0 -> 0%, r=0.25 -> ~4%, r=1.0 -> ~36%, r=2.5 -> ~74%, r>=6 -> ~93-99%
    r_pow = np.power(ratio, 1.8)
    win_anom_pct = 100.0 * r_pow / (r_pow + 1.8)
    anomaly_pct = round(float(np.clip(np.mean(win_anom_pct), 0.0, 100.0)), 1)
    match_pct = round(float(np.clip(100.0 - anomaly_pct, 0.0, 100.0)), 1)
    verdict = (
        "anomaly_detected"
        if anomaly_pct >= 35.0
        else ("borderline" if anomaly_pct >= 22.0 else "normal")
    )
    return anomaly_pct, match_pct, anomalous_windows_pct, verdict, anomalies


def _extract_pipeline_config(meta: dict) -> dict:
    metrics = meta.get("metrics") or {}
    return {
        "source_type": meta.get("source_type", "recording"),
        "source_name": meta.get("source_name", ""),
        "target_roi": meta.get("target_roi"),
        "reference_roi": meta.get("reference_roi"),
        "capture_fps_override": meta.get("capture_fps_override"),
        "part": meta.get("part", "Motor Housing"),
        "rpm": meta.get("rpm"),
        "mag_config": meta.get("mag_config"),
        "baseline_peak_hz": metrics.get("peak_hz"),
        "baseline_rms_px": metrics.get("rms_total_px"),
    }


def _store_pending_model(payload: dict) -> str:
    token = uuid.uuid4().hex[:16]
    _PENDING_MODELS[token] = payload
    while len(_PENDING_MODELS) > _MAX_PENDING_MODELS:
        oldest = next(iter(_PENDING_MODELS))
        _PENDING_MODELS.pop(oldest, None)
    return token


def save_pending_model(trained_token: str, name: str) -> dict:
    """Persist a previously trained (unsaved) model under a user-chosen name."""
    clean_token = str(trained_token).strip()
    clean_name = str(name).strip()[:60]
    if not clean_name:
        raise ValueError("Enter a name for the saved model")
    payload = _PENDING_MODELS.get(clean_token)
    if payload is None:
        raise ValueError("Trained model session expired; click Train again before saving")
    return _save_checkpoint(
        kind=payload["kind"],
        name=clean_name,
        weights_payload=payload["weights_payload"],
        architecture=payload["architecture"],
        backend=payload["backend"],
        window_s=payload["window_s"],
        mean=payload["mean"],
        std=payload["std"],
        extra_ckpt=payload["extra_ckpt"],
        extra_meta=payload["extra_meta"],
    )


def _try_import_torch():
    try:
        import torch
        import torch.nn as nn
        return torch, nn
    except ImportError:
        return None, None


# ---------------------------------------------------------------------------
# Trace Loading & Windowed Feature Extraction
# ---------------------------------------------------------------------------

def load_run_trace(run_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, dict]:
    """Load uniform-grid (t, net_x, net_y, fs, metadata) for a saved Method B analysis run."""
    meta = analysis.get_analysis(run_id)
    csv_path: Path = analysis.analysis_csv_path(run_id, "trace")
    times, xs, ys = [], [], []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                times.append(float(row["time_s"]))
                xs.append(float(row["net_x_px"]))
                ys.append(float(row["net_y_px"]))
            except (KeyError, ValueError):
                continue
    if len(times) < 24:
        raise ValueError(f"Run {run_id[:8]} has too few frames ({len(times)}) for ML windowing (need >= 24)")
    t = np.asarray(times, dtype=np.float64)
    t = t - t[0]
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)

    diffs = np.diff(t)
    pos = diffs[diffs > 1e-6]
    if len(pos) == 0 or t[-1] <= 0:
        raise ValueError(f"Run {run_id[:8]} has invalid timestamps")
    fs = float(1.0 / np.median(pos))
    n_uni = max(24, int(round(t[-1] * fs)) + 1)
    t_uni = np.linspace(0.0, float(t[-1]), n_uni)
    x_uni = np.interp(t_uni, t, x)
    y_uni = np.interp(t_uni, t, y)
    fs_eff = float((n_uni - 1) / t[-1])
    return t_uni, x_uni, y_uni, fs_eff, meta


def _window_features_one(xw: np.ndarray, yw: np.ndarray, fs: float) -> np.ndarray:
    xw = xw - np.mean(xw)
    yw = yw - np.mean(yw)
    rms_x = float(np.sqrt(np.mean(xw * xw)))
    rms_y = float(np.sqrt(np.mean(yw * yw)))
    rms_tot = math.hypot(rms_x, rms_y)
    p2p_x = float(np.max(xw) - np.min(xw))
    p2p_y = float(np.max(yw) - np.min(yw))

    radial = np.hypot(xw, yw)
    peak_rad = float(np.max(radial))
    crest = peak_rad / (rms_tot + 1e-6)
    r_centered = radial - np.mean(radial)
    r_var = float(np.mean(r_centered ** 2))
    kurt = float(np.mean(r_centered ** 4) / (r_var ** 2 + 1e-12) - 3.0) if r_var > 1e-12 else 0.0
    kurt = float(np.clip(kurt, -3.0, 25.0))
    aniso = (rms_x - rms_y) / (rms_x + rms_y + 1e-6)

    n = len(xw)
    nfft = max(n, min(2048, int(2 ** math.ceil(math.log2(max(n, 64))))))
    freqs, px = welch(xw, fs=fs, window="hann", nperseg=n, nfft=nfft, scaling="spectrum", detrend="linear")
    _, py = welch(yw, fs=fs, window="hann", nperseg=n, nfft=nfft, scaling="spectrum", detrend="linear")
    power = np.maximum(px + py, 0.0)
    nyq = fs / 2.0
    valid = (freqs >= 0.4) & (freqs <= nyq * 0.96)
    if np.any(valid):
        vf = freqs[valid]
        vp = power[valid]
        p_sum = float(np.sum(vp))
        if p_sum > 1e-16:
            p_idx = int(np.argmax(vp))
            peak_hz = float(vf[p_idx])
            peak_amp = float(math.sqrt(max(2.0 * float(vp[p_idx]), 0.0)))
            centroid = float(np.sum(vf * vp) / p_sum)
            probs = vp / p_sum
            entropy = float(-np.sum(probs * np.log(probs + 1e-12)) / math.log(max(len(probs), 2)))
            low_ratio = float(np.sum(vp[vf <= nyq * 0.33]) / p_sum)
            high_ratio = float(np.sum(vp[vf >= nyq * 0.66]) / p_sum)
        else:
            peak_hz = peak_amp = centroid = entropy = low_ratio = high_ratio = 0.0
    else:
        peak_hz = peak_amp = centroid = entropy = low_ratio = high_ratio = 0.0

    return np.array([
        rms_x, rms_y, rms_tot, p2p_x, p2p_y, crest, kurt, aniso,
        peak_hz, peak_amp, centroid, entropy, low_ratio, high_ratio,
    ], dtype=np.float64)


def _extract_window_features_with_bounds(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    fs: float,
    window_s: float = 2.0,
    hop_ratio: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, float, list[int], list[int]]:
    """Slice (t, x, y) into overlapping windows and return (X, center_times, actual_window_s, starts, ends)."""
    n = len(t)
    duration = float(t[-1] - t[0]) if n > 1 else 0.0
    # Allow shorter minimum windows on high-speed (>=100 Hz) video so 1s clips retain fine temporal resolution
    min_win_floor = 0.25 if fs >= 100.0 else 0.4
    eff_win_s = min(float(window_s), max(min_win_floor, duration * 0.45))
    win_n = max(16, min(n - 4, int(round(eff_win_s * fs))))
    hop_n = max(1, int(round(win_n * hop_ratio)))
    # Ensure at least ~8 windows when clip is short
    if (n - win_n) // hop_n + 1 < 8 and n > win_n + 4:
        hop_n = max(1, (n - win_n) // 8)

    feats = []
    centers = []
    starts: list[int] = []
    ends: list[int] = []
    for start in range(0, n - win_n + 1, hop_n):
        end = start + win_n
        feats.append(_window_features_one(x[start:end], y[start:end], fs))
        centers.append(0.5 * (t[start] + t[end - 1]))
        starts.append(start)
        ends.append(end)
    if len(feats) < 4:
        raise ValueError("Recording is too short to form enough ML windows (need at least ~1.5 s)")
    return np.stack(feats, axis=0), np.asarray(centers, dtype=np.float64), round(win_n / fs, 2), starts, ends


def extract_window_features(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    fs: float,
    window_s: float = 2.0,
    hop_ratio: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Slice (t, x, y) into overlapping windows and return (X [N, D], center_times [N], actual_window_s)."""
    feats, centers, actual_win_s, _, _ = _extract_window_features_with_bounds(
        t, x, y, fs, window_s=window_s, hop_ratio=hop_ratio
    )
    return feats, centers, actual_win_s


# ---------------------------------------------------------------------------
# Lightweight Neural Models (PyTorch CUDA/CPU + Exact NumPy Adam Fallback)
# ---------------------------------------------------------------------------

def _fit_autoencoder_torch(x_train: np.ndarray, epochs: int, prefer_cuda: bool):
    torch, nn = _try_import_torch()
    device = torch.device("cuda" if (prefer_cuda and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(42)

    d_in = x_train.shape[1]
    model = nn.Sequential(
        nn.Linear(d_in, 8),
        nn.Tanh(),
        nn.Linear(8, 3),
        nn.Tanh(),
        nn.Linear(3, 8),
        nn.Tanh(),
        nn.Linear(8, d_in),
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=0.025, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    xt = torch.tensor(x_train, dtype=torch.float32, device=device)

    losses = []
    model.train()
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        # Denoising regularization prevents small-sample overfitting on short healthy baselines
        noisy = xt + 0.15 * torch.randn_like(xt)
        pred = model(noisy)
        loss = loss_fn(pred, xt)
        loss.backward()
        opt.step()
        losses.append({"epoch": ep, "loss": round(float(loss.item()), 5)})

    model.eval()

    def reconstruct(arr: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            ten = torch.tensor(arr, dtype=torch.float32, device=device)
            return model(ten).cpu().numpy().astype(np.float64)

    backend_name = f"PyTorch ({'CUDA' if device.type == 'cuda' else 'CPU'})"
    state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return reconstruct, losses, backend_name, ("torch", state_cpu)


def _fit_autoencoder_numpy(x_train: np.ndarray, epochs: int):
    """Exact NumPy 14->8->3->8->14 Tanh Autoencoder with Adam optimizer."""
    rng = np.random.default_rng(42)
    d_in = x_train.shape[1]
    dims = [d_in, 8, 3, 8, d_in]
    params = []
    for a, b in zip(dims[:-1], dims[1:]):
        lim = math.sqrt(6.0 / (a + b))
        w = rng.uniform(-lim, lim, (a, b))
        bias = np.zeros(b, dtype=np.float64)
        params.append([w, bias])

    m_state = [[np.zeros_like(w), np.zeros_like(b)] for w, b in params]
    v_state = [[np.zeros_like(w), np.zeros_like(b)] for w, b in params]
    lr, beta1, beta2, eps, wd = 0.025, 0.9, 0.999, 1e-8, 1e-4
    n = max(len(x_train), 1)
    losses = []

    def forward(x_in: np.ndarray):
        acts = [x_in]
        cur = x_in
        for idx, (w, b) in enumerate(params):
            z = cur @ w + b
            cur = np.tanh(z) if idx < len(params) - 1 else z
            acts.append(cur)
        return acts

    for ep in range(1, epochs + 1):
        # Denoising regularization prevents small-sample overfitting on short healthy baselines
        noisy_in = x_train + rng.normal(0.0, 0.15, x_train.shape)
        acts = forward(noisy_in)
        diff = acts[-1] - x_train
        loss = float(np.mean(diff * diff))
        losses.append({"epoch": ep, "loss": round(loss, 5)})

        grad = (2.0 / (n * d_in)) * diff
        for idx in reversed(range(len(params))):
            w, b = params[idx]
            h_prev = acts[idx]
            gw = h_prev.T @ grad + wd * w
            gb = np.sum(grad, axis=0)
            if idx > 0:
                grad = (grad @ w.T) * (1.0 - h_prev * h_prev)

            # Adam step
            for j, g in enumerate((gw, gb)):
                m_state[idx][j] = beta1 * m_state[idx][j] + (1.0 - beta1) * g
                v_state[idx][j] = beta2 * v_state[idx][j] + (1.0 - beta2) * (g * g)
                m_hat = m_state[idx][j] / (1.0 - beta1 ** ep)
                v_hat = v_state[idx][j] / (1.0 - beta2 ** ep)
                params[idx][j] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def reconstruct(arr: np.ndarray) -> np.ndarray:
        return forward(arr)[-1]

    np_weights = [(w.copy(), b.copy()) for w, b in params]
    return reconstruct, losses, "NumPy CPU (Autoencoder)", ("numpy", np_weights)


def _fit_mlp_classifier(x_train: np.ndarray, y_train: np.ndarray, n_classes: int, epochs: int, prefer_cuda: bool):
    torch, nn = _try_import_torch()
    if torch is not None:
        device = torch.device("cuda" if (prefer_cuda and torch.cuda.is_available()) else "cpu")
        torch.manual_seed(42)
        d_in = x_train.shape[1]
        model = nn.Sequential(
            nn.Linear(d_in, 16),
            nn.Tanh(),
            nn.Linear(16, n_classes),
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=0.03, weight_decay=2e-3)
        loss_fn = nn.CrossEntropyLoss()
        xt = torch.tensor(x_train, dtype=torch.float32, device=device)
        yt = torch.tensor(y_train, dtype=torch.long, device=device)
        losses = []
        model.train()
        for ep in range(1, epochs + 1):
            opt.zero_grad()
            logits = model(xt)
            loss = loss_fn(logits, yt)
            loss.backward()
            opt.step()
            losses.append({"epoch": ep, "loss": round(float(loss.item()), 5)})
        model.eval()

        def predict_proba(arr: np.ndarray) -> np.ndarray:
            with torch.inference_mode():
                ten = torch.tensor(arr, dtype=torch.float32, device=device)
                probs = torch.softmax(model(ten), dim=1)
                return probs.cpu().numpy().astype(np.float64)

        state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        return (
            predict_proba,
            losses,
            f"PyTorch ({'CUDA' if device.type == 'cuda' else 'CPU'})",
            ("torch", state_cpu),
        )

    # Pure-NumPy 14 -> 16 -> C Softmax MLP with Adam
    rng = np.random.default_rng(42)
    d_in = x_train.shape[1]
    lim1 = math.sqrt(6.0 / (d_in + 16))
    lim2 = math.sqrt(6.0 / (16 + n_classes))
    params = [
        [rng.uniform(-lim1, lim1, (d_in, 16)), np.zeros(16, dtype=np.float64)],
        [rng.uniform(-lim2, lim2, (16, n_classes)), np.zeros(n_classes, dtype=np.float64)],
    ]
    m_s = [[np.zeros_like(w), np.zeros_like(b)] for w, b in params]
    v_s = [[np.zeros_like(w), np.zeros_like(b)] for w, b in params]
    y_oh = np.eye(n_classes, dtype=np.float64)[y_train]
    lr, b1, b2, eps, wd = 0.03, 0.9, 0.999, 1e-8, 2e-3
    n = max(len(x_train), 1)
    losses = []

    def softmax(z: np.ndarray) -> np.ndarray:
        z_shift = z - np.max(z, axis=1, keepdims=True)
        e = np.exp(z_shift)
        return e / np.sum(e, axis=1, keepdims=True)

    for ep in range(1, epochs + 1):
        h = np.tanh(x_train @ params[0][0] + params[0][1])
        probs = softmax(h @ params[1][0] + params[1][1])
        loss = float(-np.mean(np.log(probs[np.arange(n), y_train] + 1e-12)))
        losses.append({"epoch": ep, "loss": round(loss, 5)})

        dz2 = (probs - y_oh) / n
        gw2 = h.T @ dz2 + wd * params[1][0]
        gb2 = np.sum(dz2, axis=0)
        dh = (dz2 @ params[1][0].T) * (1.0 - h * h)
        gw1 = x_train.T @ dh + wd * params[0][0]
        gb1 = np.sum(dh, axis=0)

        for idx, grads in enumerate(((gw1, gb1), (gw2, gb2))):
            for j, g in enumerate(grads):
                m_s[idx][j] = b1 * m_s[idx][j] + (1.0 - b1) * g
                v_s[idx][j] = b2 * v_s[idx][j] + (1.0 - b2) * (g * g)
                mh = m_s[idx][j] / (1.0 - b1 ** ep)
                vh = v_s[idx][j] / (1.0 - b2 ** ep)
                params[idx][j] -= lr * mh / (np.sqrt(vh) + eps)

    def predict_proba(arr: np.ndarray) -> np.ndarray:
        h = np.tanh(arr @ params[0][0] + params[0][1])
        return softmax(h @ params[1][0] + params[1][1])

    np_weights = [(w.copy(), b.copy()) for w, b in params]
    return predict_proba, losses, "NumPy CPU (MLP)", ("numpy", np_weights)


# ---------------------------------------------------------------------------
# Public Workflow 1: Unsupervised Anomaly Detection
# ---------------------------------------------------------------------------

def run_anomaly_detection(
    baseline_run_ids: list[str],
    test_run_id: str | None = None,
    window_s: float = 2.0,
    epochs: int = 80,
    threshold_pct: float = 95.0,
    prefer_cuda: bool = True,
    save_model_name: str | None = None,
) -> dict:
    if not baseline_run_ids:
        raise ValueError("Select at least one healthy baseline run")
    if not (20 <= epochs <= 300):
        raise ValueError("Epochs must be between 20 and 300")
    if not (80.0 <= threshold_pct <= 99.5):
        raise ValueError("Threshold percentile must be between 80 and 99.5")
    if not (0.25 <= window_s <= 8.0):
        raise ValueError("Window duration must be between 0.25 and 8 seconds")

    effective_test_run_id = (test_run_id or "").strip() or baseline_run_ids[0]

    base_feats_list = []
    base_labels = []
    first_base_meta: dict | None = None
    actual_win_s = window_s
    for rid in baseline_run_ids:
        t, x, y, fs, meta = load_run_trace(rid)
        if first_base_meta is None:
            first_base_meta = meta
        feats, _, w_used = extract_window_features(t, x, y, fs, window_s=window_s)
        actual_win_s = w_used
        base_feats_list.append(feats)
        base_labels.append(meta.get("label", rid[:8]))

    pipeline_config = _extract_pipeline_config(first_base_meta or {})

    x_base = np.vstack(base_feats_list)
    t_test, x_test_sig, y_test_sig, fs_test, test_meta = load_run_trace(effective_test_run_id)
    x_test, test_centers, _ = extract_window_features(t_test, x_test_sig, y_test_sig, fs_test, window_s=actual_win_s)

    # Standardize strictly using healthy baseline statistics (no test leakage!)
    # Apply physically scaled minimum floors (tighter 5% on peak_hz/centroid so RPM shifts stand out,
    # 15% on amplitude/shape features so normal finite-sample variance does not cause false positives).
    mean = np.mean(x_base, axis=0)
    raw_std = np.std(x_base, axis=0)
    scale_floor = np.maximum(FEATURE_REL_FLOORS * np.abs(mean), FEATURE_MIN_SCALES)
    std = np.maximum(raw_std, scale_floor)
    xb_norm = np.clip((x_base - mean) / std, -12.0, 12.0)
    xt_norm = np.clip((x_test - mean) / std, -12.0, 12.0)

    torch_mod, _ = _try_import_torch()
    if torch_mod is not None:
        reconstruct, loss_curve, backend_name, weights_payload = _fit_autoencoder_torch(
            xb_norm, epochs=epochs, prefer_cuda=prefer_cuda
        )
    else:
        reconstruct, loss_curve, backend_name, weights_payload = _fit_autoencoder_numpy(
            xb_norm, epochs=epochs
        )

    base_rec = reconstruct(xb_norm)
    test_rec = reconstruct(xt_norm)

    base_err_per_feat = (xb_norm - base_rec) ** 2
    test_err_per_feat = (xt_norm - test_rec) ** 2
    base_scores = np.mean(base_err_per_feat, axis=1)
    test_scores = np.mean(test_err_per_feat, axis=1)

    p_thresh = float(np.percentile(base_scores, threshold_pct))
    base_mean_score = float(np.mean(base_scores))
    stat_floor = float(base_mean_score + 3.0 * np.std(base_scores) + 0.35)
    threshold = max(p_thresh * 1.25, stat_floor)

    anomaly_pct, match_pct, anomalous_windows_pct, verdict, anomalies = _compute_anomaly_metrics(
        test_scores, base_mean_score, threshold
    )

    # 2D PCA projection on standardized baseline + test features for visual cluster separation
    combined = np.vstack([xb_norm, xt_norm])
    comb_centered = combined - np.mean(combined, axis=0, keepdims=True)
    _, s_vals, vt = np.linalg.svd(comb_centered, full_matrices=False)
    proj = comb_centered @ vt[:2].T
    var_tot = float(np.sum(s_vals ** 2)) + 1e-12
    exp_var = [round(float((s_vals[i] ** 2) / var_tot * 100.0), 1) for i in range(min(2, len(s_vals)))]

    n_base = len(xb_norm)
    base_pts = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in proj[:n_base]]
    test_pts = [
        [round(float(p[0]), 3), round(float(p[1]), 3), bool(anomalies[i]), round(float(test_centers[i]), 2)]
        for i, p in enumerate(proj[n_base:])
    ]

    # Explainable ML: top contributing features by reconstruction error increase + z-shift
    feat_err = np.mean(test_err_per_feat, axis=0)
    feat_z = np.mean(np.abs(xt_norm), axis=0)
    contributions = []
    for idx, name in enumerate(FEATURE_NAMES):
        contributions.append({
            "feature": name,
            "label": FEATURE_LABELS[name],
            "recon_error": round(float(feat_err[idx]), 4),
            "mean_z_shift": round(float(feat_z[idx]), 2),
            "baseline_mean": round(float(mean[idx]), 4),
            "test_mean": round(float(np.mean(x_test[:, idx])), 4),
        })
    contributions.sort(key=lambda item: item["recon_error"], reverse=True)

    extra_ckpt = {
        "threshold": float(threshold),
        "threshold_pct": float(threshold_pct),
        "baseline_mean_score": float(base_mean_score),
        "baseline_labels": base_labels,
        "baseline_norm": xb_norm.astype(np.float32),
        "pipeline_config": pipeline_config,
    }
    extra_meta = {
        "threshold": round(float(threshold), 4),
        "baseline_labels": base_labels,
        "baseline_windows": n_base,
        "pipeline_config": pipeline_config,
    }

    trained_token = _store_pending_model({
        "kind": "autoencoder",
        "weights_payload": weights_payload,
        "architecture": "Autoencoder (14 → 8 → 3 → 8 → 14)",
        "backend": backend_name,
        "window_s": actual_win_s,
        "mean": mean.copy(),
        "std": std.copy(),
        "extra_ckpt": extra_ckpt,
        "extra_meta": extra_meta,
    })

    saved_model = None
    clean_save_name = (save_model_name or "").strip()
    if clean_save_name:
        saved_model = _save_checkpoint(
            kind="autoencoder",
            name=clean_save_name,
            weights_payload=weights_payload,
            architecture="Autoencoder (14 → 8 → 3 → 8 → 14)",
            backend=backend_name,
            window_s=actual_win_s,
            mean=mean,
            std=std,
            extra_ckpt=extra_ckpt,
            extra_meta=extra_meta,
        )

    baseline_peak_hz = round(float(mean[8]), 2) if float(mean[8]) > 0 else pipeline_config.get("baseline_peak_hz")
    test_peak_hz = round(float(np.mean(x_test[:, 8])), 2) if len(x_test) else None

    return {
        "backend": backend_name,
        "architecture": "Autoencoder (14 → 8 → 3 → 8 → 14)",
        "baseline_labels": base_labels,
        "test_label": test_meta.get("label", effective_test_run_id[:8]),
        "window_s": actual_win_s,
        "baseline_windows": n_base,
        "test_windows": len(xt_norm),
        "threshold": round(threshold, 4),
        "threshold_pct": threshold_pct,
        "baseline_mean_score": round(float(base_mean_score), 4),
        "test_mean_score": round(float(np.mean(test_scores)), 4),
        "test_max_score": round(float(np.max(test_scores)), 4),
        "anomaly_pct": anomaly_pct,
        "match_pct": match_pct,
        "anomalous_windows_pct": anomalous_windows_pct,
        "baseline_peak_hz": baseline_peak_hz,
        "test_peak_hz": test_peak_hz,
        "verdict": verdict,
        "trained_token": trained_token,
        "loss_curve": loss_curve,
        "timeline": [
            {
                "time_s": round(float(test_centers[i]), 2),
                "score": round(float(test_scores[i]), 4),
                "is_anomaly": bool(anomalies[i]),
            }
            for i in range(len(test_scores))
        ],
        "pca": {
            "explained_var_pct": exp_var,
            "baseline": base_pts,
            "test": test_pts,
        },
        "top_features": contributions[:8],
        "saved_model": saved_model,
        "note": "Per-machine unsupervised autoencoder trained solely on the selected healthy baseline video features.",
    }


# ---------------------------------------------------------------------------
# Public Workflow 2: Supervised Operating-State / Fault Classifier
# ---------------------------------------------------------------------------

def run_state_classifier(
    labeled_runs: list[dict],
    predict_run_id: str | None = None,
    window_s: float = 2.0,
    epochs: int = 120,
    prefer_cuda: bool = True,
    save_model_name: str | None = None,
) -> dict:
    if len(labeled_runs) < 2:
        raise ValueError("Provide at least 2 labeled runs across >= 2 distinct classes")
    if not (20 <= epochs <= 400):
        raise ValueError("Epochs must be between 20 and 400")
    if not (0.25 <= window_s <= 8.0):
        raise ValueError("Window duration must be between 0.25 and 8 seconds")

    clean_pairs = []
    for item in labeled_runs:
        rid = str(item.get("run_id", "")).strip()
        lbl = str(item.get("label", "")).strip()[:40]
        if rid and lbl:
            clean_pairs.append((rid, lbl))

    classes = sorted({lbl for _, lbl in clean_pairs})
    if len(classes) < 2:
        raise ValueError("Assign at least 2 distinct class labels (e.g., Healthy vs Imbalanced)")
    class_to_idx = {c: i for i, c in enumerate(classes)}

    x_tr_list, y_tr_list = [], []
    x_te_list, y_te_list = [], []
    actual_win_s = window_s

    for rid, lbl in clean_pairs:
        t, x, y, fs, _ = load_run_trace(rid)
        feats, _, w_used, starts, ends = _extract_window_features_with_bounds(t, x, y, fs, window_s=window_s)
        actual_win_s = w_used
        n_w = len(feats)
        # Honest chronological split with strictly zero frame overlap (end(train) <= start(test))
        # whenever the clip has >= 2 full window lengths; falls back cleanly only on ultra-short clips.
        if starts[-1] >= ends[0]:
            cut_sample = min(max(int(round(len(t) * 0.65)), ends[0]), starts[-1])
            tr_idx = [i for i, e in enumerate(ends) if e <= cut_sample]
            te_idx = [i for i, s in enumerate(starts) if s >= cut_sample]
            if not tr_idx or not te_idx:
                tr_idx = [0]
                te_idx = [i for i, s in enumerate(starts) if s >= ends[0]] or [n_w - 1]
            x_tr_list.append(feats[tr_idx])
            y_tr_list.append(np.full(len(tr_idx), class_to_idx[lbl], dtype=np.int64))
            x_te_list.append(feats[te_idx])
            y_te_list.append(np.full(len(te_idx), class_to_idx[lbl], dtype=np.int64))
        else:
            split = max(2, int(round(n_w * 0.65)))
            guard = 2 if n_w >= 10 else (1 if n_w >= 6 else 0)
            te_start = min(n_w - 1, split + guard)
            x_tr_list.append(feats[:split])
            y_tr_list.append(np.full(split, class_to_idx[lbl], dtype=np.int64))
            x_te_list.append(feats[te_start:])
            y_te_list.append(np.full(n_w - te_start, class_to_idx[lbl], dtype=np.int64))

    x_tr = np.vstack(x_tr_list)
    y_tr = np.concatenate(y_tr_list)
    x_te = np.vstack(x_te_list)
    y_te = np.concatenate(y_te_list)

    mean = np.mean(x_tr, axis=0)
    std = np.std(x_tr, axis=0)
    std = np.where(std > 1e-5, std, 1.0)
    x_tr_n = np.clip((x_tr - mean) / std, -10.0, 10.0)
    x_te_n = np.clip((x_te - mean) / std, -10.0, 10.0)

    predict_proba, loss_curve, backend_name, weights_payload = _fit_mlp_classifier(
        x_tr_n, y_tr, len(classes), epochs=epochs, prefer_cuda=prefer_cuda
    )

    te_probs = predict_proba(x_te_n)
    te_preds = np.argmax(te_probs, axis=1)
    tr_preds = np.argmax(predict_proba(x_tr_n), axis=1)

    train_acc = round(float(np.mean(tr_preds == y_tr) * 100.0), 1)
    test_acc = round(float(np.mean(te_preds == y_te) * 100.0), 1)

    # Confusion matrix & Macro-F1
    n_c = len(classes)
    cm = np.zeros((n_c, n_c), dtype=int)
    for yt, yp in zip(y_te, te_preds):
        cm[int(yt), int(yp)] += 1

    f1s = []
    per_class = []
    for c_idx, cname in enumerate(classes):
        tp = int(cm[c_idx, c_idx])
        fp = int(np.sum(cm[:, c_idx]) - tp)
        fn = int(np.sum(cm[c_idx, :]) - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class.append({
            "label": cname,
            "precision": round(prec * 100.0, 1),
            "recall": round(rec * 100.0, 1),
            "f1": round(f1 * 100.0, 1),
            "support": int(np.sum(cm[c_idx, :])),
        })
    macro_f1 = round(float(np.mean(f1s) * 100.0), 1)

    # Permutation feature importance (log-loss increase on held-out test windows)
    rng = np.random.default_rng(7)
    base_ll = float(-np.mean(np.log(te_probs[np.arange(len(y_te)), y_te] + 1e-9)))
    importances = []
    for f_idx, fname in enumerate(FEATURE_NAMES):
        deltas = []
        for _ in range(5):
            perm = x_te_n.copy()
            perm[:, f_idx] = rng.permutation(perm[:, f_idx])
            p_perm = predict_proba(perm)
            ll_perm = float(-np.mean(np.log(p_perm[np.arange(len(y_te)), y_te] + 1e-9)))
            deltas.append(max(0.0, ll_perm - base_ll))
        importances.append({
            "feature": fname,
            "label": FEATURE_LABELS[fname],
            "importance": round(float(np.mean(deltas)), 4),
        })
    importances.sort(key=lambda item: item["importance"], reverse=True)
    max_imp = max((item["importance"] for item in importances), default=1.0) or 1.0
    for item in importances:
        item["importance_pct"] = round(item["importance"] / max_imp * 100.0, 1)

    # Optional inference on a target prediction run
    prediction = None
    if predict_run_id:
        tp, xp, yp, fsp, pmeta = load_run_trace(predict_run_id)
        fp_arr, p_centers, _ = extract_window_features(tp, xp, yp, fsp, window_s=actual_win_s)
        fp_n = np.clip((fp_arr - mean) / std, -10.0, 10.0)
        p_probs = predict_proba(fp_n)
        p_preds = np.argmax(p_probs, axis=1)
        mean_probs = np.mean(p_probs, axis=0)
        top_idx = int(np.argmax(mean_probs))
        prediction = {
            "run_id": predict_run_id,
            "run_label": pmeta.get("label", predict_run_id[:8]),
            "predicted_class": classes[top_idx],
            "confidence_pct": round(float(mean_probs[top_idx] * 100.0), 1),
            "mean_probabilities": {classes[i]: round(float(mean_probs[i] * 100.0), 1) for i in range(n_c)},
            "timeline": [
                {
                    "time_s": round(float(p_centers[i]), 2),
                    "predicted": classes[int(p_preds[i])],
                    "probs": {classes[c]: round(float(p_probs[i, c]), 3) for c in range(n_c)},
                }
                for i in range(len(p_centers))
            ],
        }

    saved_model = None
    clean_save_name = (save_model_name or "").strip()
    if clean_save_name:
        saved_model = _save_checkpoint(
            kind="classifier",
            name=clean_save_name,
            weights_payload=weights_payload,
            architecture=f"Softmax MLP (14 → 16 → {n_c})",
            backend=backend_name,
            window_s=actual_win_s,
            mean=mean,
            std=std,
            extra_ckpt={
                "classes": classes,
                "train_accuracy_pct": train_acc,
                "test_accuracy_pct": test_acc,
                "macro_f1_pct": macro_f1,
                "feature_importance": importances[:8],
            },
            extra_meta={
                "classes": classes,
                "train_accuracy_pct": train_acc,
                "test_accuracy_pct": test_acc,
                "macro_f1_pct": macro_f1,
            },
        )

    return {
        "backend": backend_name,
        "architecture": f"Softmax MLP (14 → 16 → {n_c})",
        "split_method": "Chronological zero-overlap time-blocked holdout (train ends <= test starts)",
        "classes": classes,
        "train_windows": len(x_tr),
        "test_windows": len(x_te),
        "train_accuracy_pct": train_acc,
        "test_accuracy_pct": test_acc,
        "macro_f1_pct": macro_f1,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "loss_curve": loss_curve,
        "feature_importance": importances[:8],
        "prediction": prediction,
        "saved_model": saved_model,
    }


# ---------------------------------------------------------------------------
# Public Workflow 3: 2D STFT Spectrogram + Unsupervised K-Means++ Regimes
# ---------------------------------------------------------------------------

def _kmeans_pp(x_norm: np.ndarray, k: int, iters: int = 30) -> tuple[np.ndarray, float]:
    """Deterministic K-Means++ clustering with silhouette score."""
    n = len(x_norm)
    k = max(2, min(k, n - 1))
    rng = np.random.default_rng(42)

    # K-Means++ init
    centers = [x_norm[int(rng.integers(0, n))].copy()]
    for _ in range(1, k):
        dists = np.min(np.stack([np.sum((x_norm - c) ** 2, axis=1) for c in centers], axis=0), axis=0)
        total = float(np.sum(dists))
        if total <= 1e-12:
            centers.append(x_norm[int(rng.integers(0, n))].copy())
        else:
            probs = dists / total
            centers.append(x_norm[int(rng.choice(n, p=probs))].copy())
    centers_arr = np.stack(centers, axis=0)

    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        dmat = np.sum((x_norm[:, None, :] - centers_arr[None, :, :]) ** 2, axis=2)
        next_labels = np.argmin(dmat, axis=1)
        if np.array_equal(next_labels, labels) and _ > 0:
            break
        labels = next_labels
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                centers_arr[c] = np.mean(x_norm[mask], axis=0)

    # Silhouette score
    dist_pair = np.sqrt(np.maximum(np.sum((x_norm[:, None, :] - x_norm[None, :, :]) ** 2, axis=2), 0.0))
    sils = []
    for i in range(n):
        own = labels == labels[i]
        a = float(np.sum(dist_pair[i, own]) / max(int(np.sum(own)) - 1, 1)) if int(np.sum(own)) > 1 else 0.0
        b = float("inf")
        for c in range(k):
            if c == labels[i]:
                continue
            other = labels == c
            if np.any(other):
                b = min(b, float(np.mean(dist_pair[i, other])))
        if math.isfinite(b) and max(a, b) > 1e-9:
            sils.append((b - a) / max(a, b))
    sil = round(float(np.mean(sils)), 3) if sils else 0.0
    return labels, sil


def run_spectrogram_regimes(
    run_id: str,
    n_clusters: int = 3,
    window_s: float = 1.5,
) -> dict:
    if not (2 <= n_clusters <= 5):
        raise ValueError("Number of regimes (k) must be between 2 and 5")
    if not (0.4 <= window_s <= 6.0):
        raise ValueError("Window duration must be between 0.4 and 6 seconds")

    t, x, y, fs, meta = load_run_trace(run_id)
    n = len(t)
    duration = float(t[-1] - t[0])
    eff_win_s = min(float(window_s), max(0.35, duration * 0.4))
    nperseg = max(16, min(n // 2, int(round(eff_win_s * fs))))
    noverlap = int(round(nperseg * 0.75))
    nfft = max(nperseg, min(1024, int(2 ** math.ceil(math.log2(max(nperseg, 64))))))

    f_stft, t_stft, zx = stft(x, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap, nfft=nfft, detrend="linear")
    _, _, zy = stft(y, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap, nfft=nfft, detrend="linear")

    # Convert to peak sinusoidal pixel amplitude
    mag = np.hypot(np.abs(zx), np.abs(zy)) * 2.0
    f_mask = (f_stft >= 0.4) & (f_stft <= fs * 0.48)
    f_sel = f_stft[f_mask]
    mag_sel = mag[f_mask, :]  # (F, T_bins)

    # Downsample grid cleanly for crisp SVG rendering (<= 40 freq bins x <= 80 time bins)
    f_stride = max(1, len(f_sel) // 40)
    t_stride = max(1, len(t_stft) // 80)
    f_out = f_sel[::f_stride]
    t_out = t_stft[::t_stride]
    grid = mag_sel[::f_stride, ::t_stride]  # (F_out, T_out)

    # Extract window features & run K-Means++ regime discovery
    feats, centers, actual_win_s = extract_window_features(t, x, y, fs, window_s=eff_win_s)
    mean = np.mean(feats, axis=0)
    std = np.std(feats, axis=0)
    std = np.where(std > 1e-5, std, 1.0)
    f_norm = np.clip((feats - mean) / std, -8.0, 8.0)

    k_eff = min(n_clusters, max(2, len(feats) // 3))
    raw_labels, silhouette = _kmeans_pp(f_norm, k_eff)

    # Re-index clusters from lowest to highest mean RMS so Regime 0 = quietest, Regime k-1 = strongest
    order = sorted(range(k_eff), key=lambda c: float(np.mean(feats[raw_labels == c, 2])) if np.any(raw_labels == c) else 0.0)
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[int(c)] for c in raw_labels], dtype=int)

    tier_names = {
        2: ["Low vibration", "High vibration"],
        3: ["Low / Quiet", "Moderate", "High / Peak"],
        4: ["Quiet", "Low-Mid", "Mid-High", "Peak"],
        5: ["Quiet", "Low", "Moderate", "Elevated", "Peak"],
    }[k_eff]

    summary = []
    for c in range(k_eff):
        mask = labels == c
        if not np.any(mask):
            continue
        summary.append({
            "regime": c,
            "name": f"Regime {c + 1} · {tier_names[c]}",
            "windows": int(np.sum(mask)),
            "pct": round(float(np.mean(mask) * 100.0), 1),
            "mean_rms_px": round(float(np.mean(feats[mask, 2])), 4),
            "mean_peak_hz": round(float(np.mean(feats[mask, 8])), 2),
            "mean_centroid_hz": round(float(np.mean(feats[mask, 10])), 2),
        })

    return {
        "run_id": run_id,
        "run_label": meta.get("label", run_id[:8]),
        "fs_hz": round(fs, 2),
        "duration_s": round(duration, 2),
        "window_s": actual_win_s,
        "spectrogram": {
            "freqs_hz": [round(float(v), 2) for v in f_out],
            "times_s": [round(float(v), 2) for v in t_out],
            "matrix": [[round(float(v), 4) for v in row] for row in grid],
            "max_amp_px": round(float(np.max(grid)) if grid.size else 0.0, 4),
        },
        "regimes": {
            "k": k_eff,
            "silhouette": silhouette,
            "timeline": [
                {"time_s": round(float(centers[i]), 2), "regime": int(labels[i])}
                for i in range(len(labels))
            ],
            "summary": summary,
        },
    }


# ---------------------------------------------------------------------------
# Persistent Model Checkpoints (.pt via PyTorch, .npz fallback on NumPy-only)
# ---------------------------------------------------------------------------

def _safe_model_id(model_id: str) -> str:
    clean = str(model_id).strip()
    if not clean or not all(ch.isalnum() or ch in ("-", "_") for ch in clean):
        raise ValueError("Invalid model ID")
    return clean


def _save_checkpoint(
    kind: str,
    name: str,
    weights_payload: tuple[str, object],
    architecture: str,
    backend: str,
    window_s: float,
    mean: np.ndarray,
    std: np.ndarray,
    extra_ckpt: dict,
    extra_meta: dict,
) -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_id = uuid.uuid4().hex[:12]
    clean_name = name.strip()[:60] or f"{kind}-{model_id[:6]}"
    created_at = round(time.time(), 2)
    weight_kind, weight_data = weights_payload

    torch, _ = _try_import_torch()
    if weight_kind == "torch" and torch is not None:
        fmt = "pt"
        weight_path = MODELS_DIR / f"{model_id}.pt"
        ckpt = {
            "id": model_id,
            "kind": kind,
            "name": clean_name,
            "created_at": created_at,
            "architecture": architecture,
            "backend": backend,
            "window_s": float(window_s),
            "feature_names": list(FEATURE_NAMES),
            "mean": mean.astype(np.float64),
            "std": std.astype(np.float64),
            "state_dict": weight_data,
            **extra_ckpt,
        }
        torch.save(ckpt, weight_path)
    else:
        fmt = "npz"
        weight_path = MODELS_DIR / f"{model_id}.npz"
        arrays: dict[str, np.ndarray] = {
            "mean": mean.astype(np.float64),
            "std": std.astype(np.float64),
        }
        if weight_kind == "numpy":
            for idx, (w, b) in enumerate(weight_data):  # type: ignore[arg-type]
                arrays[f"w_{idx}"] = np.asarray(w, dtype=np.float64)
                arrays[f"b_{idx}"] = np.asarray(b, dtype=np.float64)
            arrays["n_layers"] = np.array([len(weight_data)], dtype=np.int64)  # type: ignore[arg-type]
        if "baseline_norm" in extra_ckpt:
            arrays["baseline_norm"] = np.asarray(extra_ckpt["baseline_norm"], dtype=np.float32)
        np.savez(weight_path, **arrays)

    # Sidecar JSON holds lightweight summary & non-array fields for instant listing and NPZ loading
    meta_sidecar = {
        "id": model_id,
        "name": clean_name,
        "kind": kind,
        "format": fmt,
        "file_name": weight_path.name,
        "file_size_bytes": int(weight_path.stat().st_size),
        "architecture": architecture,
        "backend": backend,
        "created_at": created_at,
        "window_s": float(window_s),
        **extra_meta,
    }
    if fmt == "npz":
        meta_sidecar["ckpt_extras"] = {
            k: v for k, v in extra_ckpt.items() if k != "baseline_norm"
        }

    meta_path = MODELS_DIR / f"{model_id}.json"
    meta_path.write_text(json.dumps(meta_sidecar, indent=2), encoding="utf-8")
    return _public_model_summary(meta_sidecar)


def _public_model_summary(meta: dict) -> dict:
    return {k: v for k, v in meta.items() if k != "ckpt_extras"}


def list_saved_models() -> list[dict]:
    if not MODELS_DIR.is_dir():
        return []
    out: list[dict] = []
    for meta_path in MODELS_DIR.glob("*.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        w_file = MODELS_DIR / str(meta.get("file_name", ""))
        if not w_file.is_file():
            continue
        meta["file_size_bytes"] = int(w_file.stat().st_size)
        out.append(_public_model_summary(meta))
    out.sort(key=lambda item: float(item.get("created_at", 0.0)), reverse=True)
    return out


def delete_saved_model(model_id: str) -> None:
    mid = _safe_model_id(model_id)
    removed = False
    for ext in (".pt", ".npz", ".json"):
        p = MODELS_DIR / f"{mid}{ext}"
        if p.is_file():
            p.unlink()
            removed = True
    if not removed:
        raise ValueError(f"Saved model {mid} not found")


def _load_model_callable(model_id: str, prefer_cuda: bool = True) -> tuple[dict, callable]:
    mid = _safe_model_id(model_id)
    meta_path = MODELS_DIR / f"{mid}.json"
    if not meta_path.is_file():
        raise ValueError(f"Saved model {mid} not found")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fmt = meta.get("format", "pt")
    kind = meta.get("kind", "")
    weight_path = MODELS_DIR / str(meta.get("file_name", f"{mid}.{fmt}"))
    if not weight_path.is_file():
        raise ValueError(f"Checkpoint file missing for model {mid}")

    if fmt == "pt":
        torch, nn = _try_import_torch()
        if torch is None:
            raise ValueError(
                "This .pt checkpoint requires PyTorch (start backend with backend/.venv-gpu/bin/python)"
            )
        ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
        device = torch.device("cuda" if (prefer_cuda and torch.cuda.is_available()) else "cpu")
        d_in = len(FEATURE_NAMES)
        if kind == "autoencoder":
            model = nn.Sequential(
                nn.Linear(d_in, 8),
                nn.Tanh(),
                nn.Linear(8, 3),
                nn.Tanh(),
                nn.Linear(3, 8),
                nn.Tanh(),
                nn.Linear(8, d_in),
            )
            model.load_state_dict(ckpt["state_dict"])
            model.to(device).eval()

            def run_fn(arr: np.ndarray) -> np.ndarray:
                with torch.inference_mode():
                    ten = torch.tensor(arr, dtype=torch.float32, device=device)
                    return model(ten).cpu().numpy().astype(np.float64)

            ckpt["infer_backend"] = f"PyTorch ({'CUDA' if device.type == 'cuda' else 'CPU'}) · {weight_path.name}"
            return ckpt, run_fn

        if kind == "classifier":
            classes = ckpt["classes"]
            model = nn.Sequential(
                nn.Linear(d_in, 16),
                nn.Tanh(),
                nn.Linear(16, len(classes)),
            )
            model.load_state_dict(ckpt["state_dict"])
            model.to(device).eval()

            def run_fn(arr: np.ndarray) -> np.ndarray:
                with torch.inference_mode():
                    ten = torch.tensor(arr, dtype=torch.float32, device=device)
                    return torch.softmax(model(ten), dim=1).cpu().numpy().astype(np.float64)

            ckpt["infer_backend"] = f"PyTorch ({'CUDA' if device.type == 'cuda' else 'CPU'}) · {weight_path.name}"
            return ckpt, run_fn

        raise ValueError(f"Unsupported saved model kind: {kind}")

    # NumPy .npz fallback checkpoint
    data = np.load(weight_path)
    n_layers = int(data["n_layers"][0])
    params = [(data[f"w_{i}"], data[f"b_{i}"]) for i in range(n_layers)]
    ckpt = {
        **meta,
        **meta.get("ckpt_extras", {}),
        "mean": data["mean"],
        "std": data["std"],
    }
    if "baseline_norm" in data:
        ckpt["baseline_norm"] = data["baseline_norm"]

    if kind == "autoencoder":
        def run_fn(arr: np.ndarray) -> np.ndarray:
            cur = arr
            for idx, (w, b) in enumerate(params):
                z = cur @ w + b
                cur = np.tanh(z) if idx < len(params) - 1 else z
            return cur

        ckpt["infer_backend"] = f"NumPy CPU · {weight_path.name}"
        return ckpt, run_fn

    if kind == "classifier":
        def run_fn(arr: np.ndarray) -> np.ndarray:
            h = np.tanh(arr @ params[0][0] + params[0][1])
            z = h @ params[1][0] + params[1][1]
            z = z - np.max(z, axis=1, keepdims=True)
            e = np.exp(z)
            return e / np.sum(e, axis=1, keepdims=True)

        ckpt["infer_backend"] = f"NumPy CPU · {weight_path.name}"
        return ckpt, run_fn

    raise ValueError(f"Unsupported saved model kind: {kind}")


def predict_with_saved_model(model_id: str, run_id: str, prefer_cuda: bool = True) -> dict:
    """Run inference-only prediction on a saved Method B run using a persisted .pt/.npz checkpoint."""
    ckpt, run_fn = _load_model_callable(model_id, prefer_cuda=prefer_cuda)
    kind = ckpt["kind"]
    window_s = float(ckpt["window_s"])
    mean = np.asarray(ckpt["mean"], dtype=np.float64)
    std = np.asarray(ckpt["std"], dtype=np.float64)

    t_test, x_test_sig, y_test_sig, fs_test, test_meta = load_run_trace(run_id)
    x_test, test_centers, _ = extract_window_features(
        t_test, x_test_sig, y_test_sig, fs_test, window_s=window_s
    )

    if kind == "autoencoder":
        xt_norm = np.clip((x_test - mean) / std, -12.0, 12.0)
        test_rec = run_fn(xt_norm)
        test_err_per_feat = (xt_norm - test_rec) ** 2
        test_scores = np.mean(test_err_per_feat, axis=1)
        threshold = float(ckpt["threshold"])
        base_mean_score = float(ckpt.get("baseline_mean_score", 0.0))
        anomaly_pct, match_pct, anomalous_windows_pct, verdict, anomalies = _compute_anomaly_metrics(
            test_scores, base_mean_score, threshold
        )
        baseline_peak_hz = round(float(mean[8]), 2) if float(mean[8]) > 0 else None
        test_peak_hz = round(float(np.mean(x_test[:, 8])), 2) if len(x_test) else None

        xb_norm = np.asarray(ckpt.get("baseline_norm", np.zeros((0, len(FEATURE_NAMES)))), dtype=np.float64)
        combined = np.vstack([xb_norm, xt_norm]) if len(xb_norm) > 0 else xt_norm
        comb_centered = combined - np.mean(combined, axis=0, keepdims=True)
        _, s_vals, vt = np.linalg.svd(comb_centered, full_matrices=False)
        proj = comb_centered @ vt[:2].T
        var_tot = float(np.sum(s_vals ** 2)) + 1e-12
        exp_var = [round(float((s_vals[i] ** 2) / var_tot * 100.0), 1) for i in range(min(2, len(s_vals)))]
        n_base = len(xb_norm)
        base_pts = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in proj[:n_base]]
        test_pts = [
            [round(float(p[0]), 3), round(float(p[1]), 3), bool(anomalies[i]), round(float(test_centers[i]), 2)]
            for i, p in enumerate(proj[n_base:])
        ]

        feat_err = np.mean(test_err_per_feat, axis=0)
        feat_z = np.mean(np.abs(xt_norm), axis=0)
        contributions = [
            {
                "feature": name,
                "label": FEATURE_LABELS[name],
                "recon_error": round(float(feat_err[idx]), 4),
                "mean_z_shift": round(float(feat_z[idx]), 2),
                "baseline_mean": round(float(mean[idx]), 4),
                "test_mean": round(float(np.mean(x_test[:, idx])), 4),
            }
            for idx, name in enumerate(FEATURE_NAMES)
        ]
        contributions.sort(key=lambda item: item["recon_error"], reverse=True)

        return {
            "kind": "autoencoder",
            "model_id": ckpt["id"],
            "model_name": ckpt["name"],
            "result": {
                "backend": ckpt["infer_backend"],
                "architecture": ckpt["architecture"],
                "baseline_labels": ckpt.get("baseline_labels", [ckpt["name"]]),
                "test_label": test_meta.get("label", run_id[:8]),
                "window_s": window_s,
                "baseline_windows": n_base,
                "test_windows": len(xt_norm),
                "threshold": round(threshold, 4),
                "threshold_pct": float(ckpt.get("threshold_pct", 95.0)),
                "baseline_mean_score": round(float(base_mean_score), 4),
                "test_mean_score": round(float(np.mean(test_scores)), 4),
                "test_max_score": round(float(np.max(test_scores)), 4),
                "anomaly_pct": anomaly_pct,
                "match_pct": match_pct,
                "anomalous_windows_pct": anomalous_windows_pct,
                "baseline_peak_hz": baseline_peak_hz,
                "test_peak_hz": test_peak_hz,
                "verdict": verdict,
                "loss_curve": [],
                "timeline": [
                    {
                        "time_s": round(float(test_centers[i]), 2),
                        "score": round(float(test_scores[i]), 4),
                        "is_anomaly": bool(anomalies[i]),
                    }
                    for i in range(len(test_scores))
                ],
                "pca": {
                    "explained_var_pct": exp_var,
                    "baseline": base_pts,
                    "test": test_pts,
                },
                "top_features": contributions[:8],
                "note": f"Inference using saved checkpoint '{ckpt['name']}' (no retraining).",
            },
        }

    # Classifier inference
    classes = list(ckpt["classes"])
    n_c = len(classes)
    fp_n = np.clip((x_test - mean) / std, -10.0, 10.0)
    p_probs = run_fn(fp_n)
    p_preds = np.argmax(p_probs, axis=1)
    mean_probs = np.mean(p_probs, axis=0)
    top_idx = int(np.argmax(mean_probs))
    prediction = {
        "run_id": run_id,
        "run_label": test_meta.get("label", run_id[:8]),
        "predicted_class": classes[top_idx],
        "confidence_pct": round(float(mean_probs[top_idx] * 100.0), 1),
        "mean_probabilities": {classes[i]: round(float(mean_probs[i] * 100.0), 1) for i in range(n_c)},
        "timeline": [
            {
                "time_s": round(float(test_centers[i]), 2),
                "predicted": classes[int(p_preds[i])],
                "probs": {classes[c]: round(float(p_probs[i, c]), 3) for c in range(n_c)},
            }
            for i in range(len(test_centers))
        ],
    }

    return {
        "kind": "classifier",
        "model_id": ckpt["id"],
        "model_name": ckpt["name"],
        "result": {
            "backend": ckpt["infer_backend"],
            "architecture": ckpt["architecture"],
            "split_method": f"Loaded saved checkpoint '{ckpt['name']}' (inference only)",
            "classes": classes,
            "train_windows": 0,
            "test_windows": len(x_test),
            "train_accuracy_pct": float(ckpt.get("train_accuracy_pct", 0.0)),
            "test_accuracy_pct": float(ckpt.get("test_accuracy_pct", 0.0)),
            "macro_f1_pct": float(ckpt.get("macro_f1_pct", 0.0)),
            "confusion_matrix": [],
            "per_class": [],
            "loss_curve": [],
            "feature_importance": ckpt.get("feature_importance", []),
            "prediction": prediction,
        },
    }


def get_saved_model_meta(model_id: str) -> dict:
    mid = _safe_model_id(model_id)
    meta_path = MODELS_DIR / f"{mid}.json"
    if not meta_path.is_file():
        raise ValueError(f"Saved model {mid} not found")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def verify_recording_with_model(
    model_id: str,
    recording_id: str,
    prefer_cuda: bool = True,
) -> dict:
    """Analyze a live recording using the saved model's exact ROI & settings, then run anomaly detection."""
    meta = get_saved_model_meta(model_id)
    pipeline_cfg = meta.get("pipeline_config") or {}
    target_roi = pipeline_cfg.get("target_roi") or [0.2, 0.2, 0.6, 0.6]
    reference_roi = pipeline_cfg.get("reference_roi")
    capture_fps = pipeline_cfg.get("capture_fps_override")
    part = pipeline_cfg.get("part") or meta.get("name", "Motor")

    run = analysis.run_and_save_analysis(
        source_type="recording",
        source_id=recording_id,
        target_roi=target_roi,
        reference_roi=reference_roi,
        capture_fps=capture_fps,
        part=part,
        label=f"Verify · {meta.get('name', 'Model')} (Live)",
    )
    resp = predict_with_saved_model(model_id, run["id"], prefer_cuda=prefer_cuda)
    resp["analysis_run_id"] = run["id"]
    resp["magnified_with_saved_settings"] = False
    resp["pipeline_config"] = pipeline_cfg
    return resp


def verify_upload_with_model(
    model_id: str,
    source_video_path: Path,
    filename: str,
    prefer_cuda: bool = True,
) -> dict:
    """Verify an uploaded video against a saved model.

    If the model was trained from a Process Video magnified output, automatically magnifies
    the uploaded video with the exact saved magnification settings before vibration analysis & ML inference.
    """
    meta = get_saved_model_meta(model_id)
    pipeline_cfg = meta.get("pipeline_config") or {}
    mag_config = pipeline_cfg.get("mag_config")
    target_roi = pipeline_cfg.get("target_roi") or [0.1, 0.1, 0.8, 0.8]
    reference_roi = pipeline_cfg.get("reference_roi")
    capture_fps = pipeline_cfg.get("capture_fps_override")
    part = pipeline_cfg.get("part") or meta.get("name", "Motor")

    magnified_used = False
    upload_id, upload_dest = analysis.create_upload_slot(filename if Path(filename).suffix else f"{filename}.mp4")
    try:
        if isinstance(mag_config, dict) and mag_config.get("source") == "video_job":
            # Re-run exact magnification pipeline saved during training
            upload_dest = upload_dest.with_suffix(".mp4")
            video_jobs.magnify_video_sync(source_video_path, upload_dest, mag_config)
            magnified_used = True
        else:
            import shutil
            shutil.copy2(source_video_path, upload_dest)

        analysis.save_upload_preview(upload_id, upload_dest, Path(filename).name, mag_config=mag_config)
        run = analysis.run_and_save_analysis(
            source_type="upload",
            source_id=upload_id,
            target_roi=target_roi,
            reference_roi=reference_roi,
            capture_fps=capture_fps,
            part=part,
            label=f"Verify · {meta.get('name', 'Model')} ({Path(filename).name})",
        )
    except Exception:
        import shutil
        shutil.rmtree(upload_dest.parent, ignore_errors=True)
        raise

    resp = predict_with_saved_model(model_id, run["id"], prefer_cuda=prefer_cuda)
    resp["analysis_run_id"] = run["id"]
    resp["magnified_with_saved_settings"] = magnified_used
    resp["pipeline_config"] = pipeline_cfg
    return resp
