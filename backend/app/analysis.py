"""Method B vibration analysis: subpixel ROI tracking, camera-shake subtraction,
timestamp-resampled Welch spectrum, H/V traces, trajectory, and multi-RPM reporting.
"""
import csv
import io
import json
import math
import shutil
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import detrend, find_peaks, welch

from .capture import validate_roi
from .recording import recording_paths
from . import video_jobs

ROOT = Path(__file__).resolve().parents[2]
ANALYSES_DIR = ROOT / ".runtime" / "analyses"
UPLOADS_DIR = ANALYSES_DIR / "uploads"
RUNS_DIR = ANALYSES_DIR / "runs"
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}


def _valid_hex_id(value: str) -> bool:
    return len(value) == 32 and all(c in "0123456789abcdef" for c in value)


def _extract_first_frame(video_path: Path, left_half_only: bool = False) -> tuple[np.ndarray, dict]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open video file")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError("Could not read first frame of video")
        if left_half_only and width >= 128:
            frame = frame[:, : width // 2]
            width = frame.shape[1]
        if not (math.isfinite(fps) and 1 <= fps <= 1000):
            fps = 30.0
        return frame, {"fps": round(fps, 3), "width": width, "height": height, "frames": max(count, 1)}
    finally:
        cap.release()


def save_upload_preview(upload_id: str, video_path: Path, filename: str, mag_config: dict | None = None) -> dict:
    folder = UPLOADS_DIR / upload_id
    frame, info = _extract_first_frame(video_path)
    preview_path = folder / "preview.jpg"
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Could not encode video preview frame")
    preview_path.write_bytes(jpeg.tobytes())
    meta = {
        "id": upload_id,
        "filename": Path(filename).name,
        "video_name": video_path.name,
        "created": time.time(),
        **info,
    }
    if mag_config is not None:
        meta["mag_config"] = mag_config
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def import_video_job_output(job_id: str, filename: str, gain: int | None = None) -> dict:
    """Import a processed output clip from Process Video into Vibration Analysis, preserving its magnification settings."""
    src_path = video_jobs.file_path(job_id, filename)
    mag_config = video_jobs.job_mag_config(job_id, gain=gain)
    upload_id, destination = create_upload_slot(filename)
    try:
        shutil.copy2(src_path, destination)
        return save_upload_preview(upload_id, destination, filename, mag_config=mag_config)
    except Exception:
        shutil.rmtree(destination.parent, ignore_errors=True)
        raise


def create_upload_slot(filename: str) -> tuple[str, Path]:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Choose an MP4, MOV, MKV, AVI, or M4V video")
    upload_id = uuid.uuid4().hex
    folder = UPLOADS_DIR / upload_id
    folder.mkdir(parents=True, exist_ok=False)
    return upload_id, folder / f"source{ext}"


def upload_preview_path(upload_id: str) -> Path:
    if not _valid_hex_id(upload_id):
        raise ValueError("Upload not found")
    path = UPLOADS_DIR / upload_id / "preview.jpg"
    if not path.is_file():
        raise ValueError("Upload preview not found")
    return path


def recording_preview_jpeg(recording_id: str) -> tuple[bytes, dict]:
    paths = recording_paths(recording_id)
    if not paths["video"].is_file():
        raise ValueError("Recording not found")
    mode = "side_by_side"
    meta_fps = None
    if paths["meta"].is_file():
        try:
            meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
            mode = meta.get("mode", "side_by_side")
            meta_fps = meta.get("actual_fps") or meta.get("fps")
        except (OSError, json.JSONDecodeError):
            pass
    frame, info = _extract_first_frame(paths["video"], left_half_only=(mode == "side_by_side"))
    if meta_fps:
        info["fps"] = round(float(meta_fps), 3)
    info["mode"] = mode
    info["has_timestamps"] = paths["timestamps"].is_file()
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Could not encode recording preview")
    return jpeg.tobytes(), info


def _roi_pixels(roi: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    x0 = max(0, min(width - 12, int(round(roi[0] * width))))
    y0 = max(0, min(height - 12, int(round(roi[1] * height))))
    tw = max(12, min(width - x0, int(round(roi[2] * width))))
    th = max(12, min(height - y0, int(round(roi[3] * height))))
    return x0, y0, tw, th


def _parabolic_offset(res: np.ndarray, max_y: int, max_x: int) -> tuple[float, float]:
    sub_x, sub_y = 0.0, 0.0
    if 0 < max_x < res.shape[1] - 1:
        left, center, right = float(res[max_y, max_x - 1]), float(res[max_y, max_x]), float(res[max_y, max_x + 1])
        denom = left - 2.0 * center + right
        if abs(denom) > 1e-9:
            sub_x = float(np.clip(0.5 * (left - right) / denom, -0.5, 0.5))
    if 0 < max_y < res.shape[0] - 1:
        top, center, bottom = float(res[max_y - 1, max_x]), float(res[max_y, max_x]), float(res[max_y + 1, max_x])
        denom = top - 2.0 * center + bottom
        if abs(denom) > 1e-9:
            sub_y = float(np.clip(0.5 * (top - bottom) / denom, -0.5, 0.5))
    return sub_x, sub_y


class _PatchTracker:
    """Coarse normalized cross-correlation + inverse-compositional Lucas-Kanade subpixel tracker."""

    def __init__(self, first_gray: np.ndarray, roi: list[float]):
        h, w = first_gray.shape
        self.x0, self.y0, self.tw, self.th = _roi_pixels(roi, w, h)
        self.template = np.ascontiguousarray(first_gray[self.y0 : self.y0 + self.th, self.x0 : self.x0 + self.tw]).copy()
        self.pad = min(24, max(8, int(round(max(self.tw, self.th) * 0.25))))
        self.sx0 = max(0, self.x0 - self.pad)
        self.sy0 = max(0, self.y0 - self.pad)
        self.sx1 = min(w, self.x0 + self.tw + self.pad)
        self.sy1 = min(h, self.y0 + self.th + self.pad)
        self.base_x = self.x0 - self.sx0
        self.base_y = self.y0 - self.sy0
        self.template_std = float(np.std(self.template))

        # Precompute zero-mean template gradients and regularized Hessian for fast subpixel refinement
        t_zm = self.template - float(np.mean(self.template))
        gx = cv2.Sobel(t_zm, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(t_zm, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        s = slice(2, -2)
        self._slice = s
        self._t_inner = t_zm[s, s]
        self._gx = gx[s, s]
        self._gy = gy[s, s]
        h11 = float(np.sum(self._gx * self._gx))
        h12 = float(np.sum(self._gx * self._gy))
        h22 = float(np.sum(self._gy * self._gy))
        max_h = max(h11, h22)
        self._has_x_grad = h11 >= max(1e-6, 0.015 * max_h)
        self._has_y_grad = h22 >= max(1e-6, 0.015 * max_h)
        if max_h > 1e-6:
            reg = max_h * 1e-3
            self._h11 = h11 + reg
            self._h12 = h12 if (self._has_x_grad and self._has_y_grad) else 0.0
            self._h22 = h22 + reg
            self._det = self._h11 * self._h22 - self._h12 * self._h12
        else:
            self._h11 = self._h12 = self._h22 = self._det = 0.0

        # Tiny spatial tie-breaker grid so 1D edges (aperture problem) stay anchored at 0 shift along the edge
        res_h = (self.sy1 - self.sy0) - self.th + 1
        res_w = (self.sx1 - self.sx0) - self.tw + 1
        yy = (np.arange(res_h, dtype=np.float32) - self.base_y) / max(self.pad, 1)
        xx = (np.arange(res_w, dtype=np.float32) - self.base_x) / max(self.pad, 1)
        self._tie_break = 2e-3 * (yy[:, None] ** 2 + xx[None, :] ** 2)

    def _lk_refine(self, gray: np.ndarray, aligned_x: int, aligned_y: int, iters: int = 4) -> tuple[float, float] | None:
        if self._det <= 1e-12:
            return None
        gh, gw = gray.shape
        half_w = (self.tw - 1) * 0.5
        half_h = (self.th - 1) * 0.5
        du, dv = 0.0, 0.0
        for _ in range(iters):
            cx = aligned_x + half_w + du
            cy = aligned_y + half_h + dv
            if cx < half_w or cy < half_h or cx > gw - half_w - 1.0 or cy > gh - half_h - 1.0:
                return None
            patch = cv2.getRectSubPix(gray, (self.tw, self.th), (cx, cy))
            p_inner = (patch - float(np.mean(patch)))[self._slice, self._slice]
            err = p_inner - self._t_inner
            b1 = float(np.sum(self._gx * err))
            b2 = float(np.sum(self._gy * err))
            step_x = -(self._h22 * b1 - self._h12 * b2) / self._det if self._has_x_grad else 0.0
            step_y = -(-self._h12 * b1 + self._h11 * b2) / self._det if self._has_y_grad else 0.0
            if not (math.isfinite(step_x) and math.isfinite(step_y)):
                return None
            du += step_x
            dv += step_y
            if abs(du) > 1.25 or abs(dv) > 1.25:
                return None
            if abs(step_x) < 1e-4 and abs(step_y) < 1e-4:
                break
        return float(du), float(dv)

    def track(self, gray: np.ndarray) -> tuple[float, float]:
        if self.template_std < 1e-4:
            return 0.0, 0.0
        search = gray[self.sy0 : self.sy1, self.sx0 : self.sx1]
        res = cv2.matchTemplate(search, self.template, cv2.TM_CCOEFF_NORMED)
        scored = res - self._tie_break
        flat_idx = int(np.argmax(scored))
        max_y, max_x = divmod(flat_idx, res.shape[1])
        int_dx = (max_x - self.base_x) if self._has_x_grad else 0
        int_dy = (max_y - self.base_y) if self._has_y_grad else 0

        aligned_x = self.sx0 + self.base_x + int_dx
        aligned_y = self.sy0 + self.base_y + int_dy
        refined = self._lk_refine(gray, aligned_x, aligned_y)
        if refined is not None:
            sub_x, sub_y = refined
        else:
            px, py = _parabolic_offset(res, self.base_y + int_dy, self.base_x + int_dx)
            sub_x = px if self._has_x_grad else 0.0
            sub_y = py if self._has_y_grad else 0.0
        return float(int_dx + sub_x), float(int_dy + sub_y)


def _load_timestamps_csv(csv_path: Path) -> tuple[list[float], int]:
    timestamps: list[float] = []
    dropped_total = 0
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                timestamps.append(float(row["monotonic_s"]))
                dropped_total += int(row.get("dropped_before", 0) or 0)
            except (KeyError, ValueError):
                continue
    return timestamps, dropped_total


def track_video_displacements(
    video_path: Path,
    target_roi: list[float],
    reference_roi: list[float] | None = None,
    timestamps_path: Path | None = None,
    capture_fps: float | None = None,
    left_half_only: bool = False,
    start_s: float | None = None,
    end_s: float | None = None,
    max_frames: int = 18000,
) -> dict:
    """Track frame-by-frame subpixel H/V displacement of target_roi minus reference_roi."""
    target_roi = validate_roi(target_roi, "Target")
    reference_roi = validate_roi(reference_roi, "Reference") if reference_roi is not None else None
    if capture_fps is not None and not (1.0 <= capture_fps <= 1000.0):
        raise ValueError("Capture FPS override must be between 1 and 1000")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open video for tracking")

    csv_ts: list[float] = []
    dropped_total = 0
    if timestamps_path is not None and timestamps_path.is_file():
        csv_ts, dropped_total = _load_timestamps_csv(timestamps_path)

    warnings: list[str] = []
    try:
        container_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not (math.isfinite(container_fps) and 1.0 <= container_fps <= 1000.0):
            container_fps = 30.0
        effective_nominal_fps = float(capture_fps) if capture_fps is not None else container_fps

        raw_times: list[float] = []
        tx_list: list[float] = []
        ty_list: list[float] = []
        rx_list: list[float] = []
        ry_list: list[float] = []

        target_tracker = None
        ref_tracker = None
        frame_idx = 0
        used_csv = len(csv_ts) > 1 and capture_fps is None

        csv_median_dt = 1.0 / effective_nominal_fps
        if used_csv:
            csv_diffs = np.diff(np.asarray(csv_ts, dtype=np.float64))
            pos_csv = csv_diffs[csv_diffs > 1e-6]
            if len(pos_csv):
                csv_median_dt = float(np.median(pos_csv))

        while frame_idx < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if left_half_only and frame.shape[1] >= 128:
                frame = frame[:, : frame.shape[1] // 2]

            if used_csv:
                if frame_idx < len(csv_ts):
                    t_s = csv_ts[frame_idx] - csv_ts[0]
                else:
                    t_s = (csv_ts[-1] - csv_ts[0]) + (frame_idx - len(csv_ts) + 1) * csv_median_dt
            else:
                t_s = frame_idx / effective_nominal_fps

            frame_idx += 1
            if start_s is not None and t_s < start_s:
                continue
            if end_s is not None and t_s > end_s:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            if target_tracker is None:
                target_tracker = _PatchTracker(gray, target_roi)
                if target_tracker.template_std < 0.01:
                    warnings.append("Target ROI has very low texture contrast; tracking may be noisy.")
                if reference_roi is not None:
                    ref_tracker = _PatchTracker(gray, reference_roi)
                    if ref_tracker.template_std < 0.01:
                        warnings.append("Reference ROI has very low texture contrast; shake subtraction may be noisy.")
                tx, ty = 0.0, 0.0
                rx, ry = 0.0, 0.0
            else:
                tx, ty = target_tracker.track(gray)
                rx, ry = ref_tracker.track(gray) if ref_tracker is not None else (0.0, 0.0)

            raw_times.append(t_s)
            tx_list.append(tx)
            ty_list.append(ty)
            rx_list.append(rx)
            ry_list.append(ry)
    finally:
        cap.release()

    if len(raw_times) < 16:
        raise ValueError("Need at least 16 frames to compute displacement and frequency spectrum")

    times = np.asarray(raw_times, dtype=np.float64)
    times = times - times[0]
    tx_arr = np.asarray(tx_list, dtype=np.float64)
    ty_arr = np.asarray(ty_list, dtype=np.float64)
    rx_arr = np.asarray(rx_list, dtype=np.float64)
    ry_arr = np.asarray(ry_list, dtype=np.float64)

    net_x = detrend(tx_arr - rx_arr, type="linear")
    net_y = detrend(ty_arr - ry_arr, type="linear")

    if dropped_total > 0:
        warnings.append(f"Recording reported {dropped_total} dropped frame(s); spectrum resampled onto uniform grid.")

    # Measure effective sampling rate and resample if real arrival timestamps exist
    diffs = np.diff(times)
    positive_diffs = diffs[diffs > 1e-6]
    if len(positive_diffs) == 0:
        raise ValueError("Frame timestamps are not strictly increasing")
    median_dt = float(np.median(positive_diffs))
    fs_measured = 1.0 / median_dt
    jitter_ratio = float(np.std(positive_diffs) / median_dt) if len(positive_diffs) > 2 else 0.0
    if used_csv and jitter_ratio > 0.15:
        warnings.append(f"Frame arrival timing jitter is elevated ({jitter_ratio * 100:.1f}%); resampled before FFT.")

    duration_s = float(times[-1])
    if duration_s <= 0:
        raise ValueError("Video duration must be positive")

    if used_csv:
        n_uni = max(16, int(round(duration_s * fs_measured)) + 1)
        t_uni = np.linspace(0.0, duration_s, n_uni)
        x_uni = np.interp(t_uni, times, net_x)
        y_uni = np.interp(t_uni, times, net_y)
        fs = (n_uni - 1) / duration_s
    else:
        t_uni = times
        x_uni = net_x
        y_uni = net_y
        fs = effective_nominal_fps

    # Amplitude-calibrated Welch spectrum (finer than 1 Hz when duration >= 2 s)
    n_samples = len(x_uni)
    target_seg = int(round(fs * 4.0))
    nperseg = min(n_samples, max(64, target_seg))
    if nperseg > n_samples:
        nperseg = n_samples
    nfft = max(nperseg, int(2 ** math.ceil(math.log2(max(nperseg, int(round(fs * 4.0)))))))
    # Keep nfft bounded so high-FPS clips remain fast
    nfft = min(nfft, 16384)

    freqs, px = welch(x_uni, fs=fs, window="hann", nperseg=nperseg, nfft=nfft, scaling="spectrum", detrend="linear")
    _, py = welch(y_uni, fs=fs, window="hann", nperseg=nperseg, nfft=nfft, scaling="spectrum", detrend="linear")

    # For sinusoidal signal A*sin(2*pi*f*t), scaling='spectrum' peak is A^2 / 2
    amp_x = np.sqrt(np.maximum(2.0 * px, 0.0))
    amp_y = np.sqrt(np.maximum(2.0 * py, 0.0))
    amp_total = np.hypot(amp_x, amp_y)

    # Ignore near-DC bins (< 0.4 Hz) when identifying vibration peaks
    valid_mask = (freqs >= 0.4) & (freqs <= fs * 0.48)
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

    # Downsample traces for lightweight UI plotting (full resolution goes into CSV)
    trace_stride = max(1, len(times) // 600)
    traj_stride = max(1, len(times) // 450)
    spec_mask = freqs <= fs * 0.49
    spec_freqs = freqs[spec_mask]
    spec_ax = amp_x[spec_mask]
    spec_ay = amp_y[spec_mask]
    spec_at = amp_total[spec_mask]
    spec_stride = max(1, len(spec_freqs) // 500)

    return {
        "metrics": {
            "frames": len(times),
            "duration_s": round(duration_s, 3),
            "fs_hz": round(float(fs), 3),
            "nyquist_hz": round(float(fs / 2.0), 3),
            "freq_resolution_hz": round(float(fs / nperseg), 4),
            "used_timestamps_csv": used_csv,
            "dropped_frames": dropped_total,
            "jitter_pct": round(jitter_ratio * 100.0, 2),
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
        "warnings": warnings,
        "trace_preview": {
            "t": [round(float(v), 4) for v in times[::trace_stride]],
            "x": [round(float(v), 4) for v in net_x[::trace_stride]],
            "y": [round(float(v), 4) for v in net_y[::trace_stride]],
        },
        "trajectory_preview": [
            [round(float(xv), 4), round(float(yv), 4)]
            for xv, yv in zip(net_x[::traj_stride], net_y[::traj_stride])
        ],
        "spectrum_preview": {
            "f": [round(float(v), 3) for v in spec_freqs[::spec_stride]],
            "ax": [round(float(v), 4) for v in spec_ax[::spec_stride]],
            "ay": [round(float(v), 4) for v in spec_ay[::spec_stride]],
            "total": [round(float(v), 4) for v in spec_at[::spec_stride]],
        },
        "_full_trace": (times, tx_arr, ty_arr, rx_arr, ry_arr, net_x, net_y),
        "_full_spectrum": (spec_freqs, spec_ax, spec_ay, spec_at),
    }


def run_and_save_analysis(
    source_type: str,
    source_id: str,
    target_roi: list[float],
    reference_roi: list[float] | None = None,
    capture_fps: float | None = None,
    rpm: float | None = None,
    part: str = "Housing",
    label: str = "",
    start_s: float | None = None,
    end_s: float | None = None,
) -> dict:
    if source_type not in ("recording", "upload"):
        raise ValueError("source_type must be 'recording' or 'upload'")
    if rpm is not None and not (math.isfinite(rpm) and 0 < rpm <= 60000):
        raise ValueError("RPM must be a positive number up to 60000")
    if start_s is not None and end_s is not None and end_s <= start_s:
        raise ValueError("End time must be greater than start time")

    left_half_only = False
    timestamps_path = None
    source_name = source_id
    mag_config: dict | None = None

    if source_type == "recording":
        paths = recording_paths(source_id)
        video_path = paths["video"]
        if not video_path.is_file():
            raise ValueError("Recording not found")
        timestamps_path = paths["timestamps"] if paths["timestamps"].is_file() else None
        if paths["meta"].is_file():
            try:
                meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
                left_half_only = meta.get("mode", "side_by_side") == "side_by_side"
                if meta.get("live_config"):
                    mag_config = {
                        "source": "live",
                        "live_config": meta["live_config"],
                        "rois": meta.get("rois"),
                    }
            except (OSError, json.JSONDecodeError):
                pass
        source_name = f"recording-{source_id[:8]}.mp4"
    else:
        if not _valid_hex_id(source_id):
            raise ValueError("Upload not found")
        folder = UPLOADS_DIR / source_id
        meta_path = folder / "meta.json"
        if not meta_path.is_file():
            raise ValueError("Upload not found")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        video_path = folder / meta["video_name"]
        if not video_path.is_file():
            raise ValueError("Uploaded video file is missing")
        source_name = meta.get("filename", source_id)
        if isinstance(meta.get("mag_config"), dict):
            mag_config = meta["mag_config"]

    computed = track_video_displacements(
        video_path=video_path,
        target_roi=target_roi,
        reference_roi=reference_roi,
        timestamps_path=timestamps_path,
        capture_fps=capture_fps,
        left_half_only=left_half_only,
        start_s=start_s,
        end_s=end_s,
    )

    run_id = uuid.uuid4().hex
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    times, tx, ty, rx, ry, net_x, net_y = computed.pop("_full_trace")
    freqs, ax, ay, at = computed.pop("_full_spectrum")

    with (run_dir / "trace.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame_index", "time_s", "target_x_px", "target_y_px", "ref_x_px", "ref_y_px", "net_x_px", "net_y_px"])
        for i in range(len(times)):
            writer.writerow([i, f"{times[i]:.6f}", f"{tx[i]:.5f}", f"{ty[i]:.5f}", f"{rx[i]:.5f}", f"{ry[i]:.5f}", f"{net_x[i]:.5f}", f"{net_y[i]:.5f}"])

    with (run_dir / "spectrum.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frequency_hz", "rpm_equiv", "amp_x_px", "amp_y_px", "amp_total_px"])
        for i in range(len(freqs)):
            writer.writerow([f"{freqs[i]:.4f}", f"{freqs[i] * 60.0:.2f}", f"{ax[i]:.5f}", f"{ay[i]:.5f}", f"{at[i]:.5f}"])

    clean_part = (part or "Housing").strip()[:48] or "Housing"
    default_label = f"{clean_part} · {int(round(rpm))} RPM" if rpm is not None else f"{clean_part} · {source_name}"
    clean_label = ((label or "").strip() or default_label)[:96]

    record = {
        "id": run_id,
        "created": time.time(),
        "source_type": source_type,
        "source_id": source_id,
        "source_name": source_name,
        "label": clean_label,
        "part": clean_part,
        "rpm": round(float(rpm), 2) if rpm is not None else None,
        "expected_1x_hz": round(float(rpm) / 60.0, 3) if rpm is not None else None,
        "capture_fps_override": capture_fps,
        "target_roi": validate_roi(target_roi, "Target"),
        "reference_roi": validate_roi(reference_roi, "Reference") if reference_roi is not None else None,
        "start_s": start_s,
        "end_s": end_s,
        "mag_config": mag_config,
        "units": "pixels",
        **computed,
    }
    (run_dir / "result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def list_analyses(limit: int = 200) -> list[dict]:
    if not RUNS_DIR.is_dir():
        return []
    runs = []
    for folder in RUNS_DIR.iterdir():
        if not folder.is_dir() or not _valid_hex_id(folder.name):
            continue
        result_path = folder / "result.json"
        if not result_path.is_file():
            continue
        try:
            data = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        runs.append({
            "id": data["id"],
            "created": data.get("created", 0),
            "label": data.get("label", ""),
            "part": data.get("part", "Housing"),
            "rpm": data.get("rpm"),
            "expected_1x_hz": data.get("expected_1x_hz"),
            "source_name": data.get("source_name", ""),
            "metrics": data.get("metrics", {}),
            "peaks": data.get("peaks", [])[:3],
        })
    runs.sort(key=lambda item: item["created"], reverse=True)
    return runs[:limit]


def get_analysis(run_id: str) -> dict:
    if not _valid_hex_id(run_id):
        raise ValueError("Analysis run not found")
    path = RUNS_DIR / run_id / "result.json"
    if not path.is_file():
        raise ValueError("Analysis run not found")
    return json.loads(path.read_text(encoding="utf-8"))


def delete_analysis(run_id: str) -> None:
    if not _valid_hex_id(run_id):
        raise ValueError("Analysis run not found")
    folder = RUNS_DIR / run_id
    if not folder.is_dir():
        raise ValueError("Analysis run not found")
    shutil.rmtree(folder, ignore_errors=True)


def analysis_csv_path(run_id: str, kind: str) -> Path:
    if not _valid_hex_id(run_id) or kind not in ("trace", "spectrum"):
        raise ValueError("CSV not found")
    path = RUNS_DIR / run_id / f"{kind}.csv"
    if not path.is_file():
        raise ValueError("CSV not found")
    return path


def build_rpm_report_csv() -> str:
    runs = list_analyses(limit=200)
    rows = sorted(
        [r for r in runs if r.get("rpm") is not None],
        key=lambda r: (r.get("part", ""), float(r["rpm"])),
    )
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "run_id", "label", "part", "rpm", "expected_1x_hz", "peak_hz", "peak_amp_px",
        "rms_x_px", "rms_y_px", "rms_total_px", "p2p_x_px", "p2p_y_px", "fs_hz", "duration_s", "source_name",
    ])
    for r in rows:
        m = r.get("metrics", {})
        writer.writerow([
            r["id"], r["label"], r["part"], r["rpm"], r.get("expected_1x_hz", ""),
            m.get("peak_hz", ""), m.get("peak_amp_px", ""),
            m.get("rms_x_px", ""), m.get("rms_y_px", ""), m.get("rms_total_px", ""),
            m.get("p2p_x_px", ""), m.get("p2p_y_px", ""),
            m.get("fs_hz", ""), m.get("duration_s", ""), r.get("source_name", ""),
        ])
    return buf.getvalue()
