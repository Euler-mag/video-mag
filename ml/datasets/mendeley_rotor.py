"""Mendeley Rotor Vibration Displacement Dataset adapter.

Dataset: "Vibration Displacement Dataset of Rotors under Various Operational
Conditions: High-speed Camera Video Data and Eddy current displacement sensor data"
DOI: https://doi.org/10.17632/47y7rwc2yg.1

Specifications from dataset README:
- Phantom high-speed camera, 1280x800, true capture rate = 500 fps
  (AVI container header reports 100 fps playback -> must override capture_fps=500.0).
- 4 eddy current displacement sensors, 1000 sps, 10 V/mm sensitivity.
  Note from dataset authors:
    * At 2000 RPM steady-state, sensors #2 and #3 saturate (use #1 or #4 for comparison).
    * During 4s/6s ramp-ups (critical speed passage), use sensor #4 for comparison.
- 3 unbalance mass conditions: Unb1, Unb2, Unb3.
- Steady-state speeds: 1000 RPM (16.67 Hz), 2000 RPM (33.33 Hz), 3000 RPM (50.00 Hz).
- Ramp-up intervals (0 -> 3000 RPM): 4s and 6s.

Important empirical discovery:
- Camera vertical framing shifted by ~80 px (~10% frame height) between Unb1/Unb3
  and Unb2 recording sessions. ``detect_rotor_geometry()`` automatically locates
  the shaft centerline and rotor disk top edge on frame 0 of every clip so that
  optical Method B tracks the exact same physical landmark across all 15 clips
  without camera-placement confounders.
"""
from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import welch

from .base import DatasetAdapter, VideoSample

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MENDELEY_DIR = (
    REPO_ROOT
    / "Vibration Displacement Dataset of Rotors under Various Operational Conditions "
      "High-speed Camera Video Data and Eddy current displacement sensor data"
)

TRUE_CAPTURE_FPS = 500.0
SENSOR_FS_HZ = 1000.0
DEFAULT_TARGET_ROI_NAME = "mid_shaft"

# Valid ROI preset names (computed dynamically relative to detected shaft/disk landmarks)
VALID_ROI_PRESETS = ("disk_top", "mid_shaft", "collar", "right_shaft")

_STEADY_RE = re.compile(r"^(?P<rpm>\d+)rpm-unb(?P<unb_num>\d+)$", re.IGNORECASE)
_RAMP_RE = re.compile(r"^(?P<sec>\d+)s-unb(?P<unb_num>\d+)$", re.IGNORECASE)


def parse_mendeley_stem(stem: str) -> dict:
    """Parse filenames like '1000rpm-Unb1' or '4s-Unb3' into structured metadata."""
    m = _STEADY_RE.match(stem)
    if m:
        rpm = float(m.group("rpm"))
        unb = f"Unb{int(m.group('unb_num'))}"
        return {
            "regime_type": "steady",
            "rpm": rpm,
            "ramp_duration_s": None,
            "condition": unb,
            "speed_class": f"{int(rpm)} RPM",
            "state_label": f"{int(rpm)}rpm-{unb}",
        }
    m = _RAMP_RE.match(stem)
    if m:
        sec = float(m.group("sec"))
        unb = f"Unb{int(m.group('unb_num'))}"
        return {
            "regime_type": "ramp",
            "rpm": None,
            "ramp_duration_s": sec,
            "condition": unb,
            "speed_class": "Ramp-Up",
            "state_label": f"{int(sec)}s-{unb}",
        }
    raise ValueError(f"Unrecognized Mendeley rotor filename pattern: {stem!r}")


def _clamp_roi(x: float, y: float, w: float, h: float) -> list[float]:
    w = max(0.03, min(0.5, float(w)))
    h = max(0.03, min(0.5, float(h)))
    x = max(0.0, min(1.0 - w, float(x)))
    y = max(0.0, min(1.0 - h, float(y)))
    return [round(x, 4), round(y, 4), round(w, 4), round(h, 4)]


def detect_rotor_geometry(frame_bgr: np.ndarray) -> dict:
    """Detect normalized shaft centerline and rotor disk landmarks from frame 0.

    Compensates cleanly for vertical/horizontal camera framing shifts between
    recording sessions (e.g., Unb2 shifted ~80 px higher than Unb1/Unb3).
    """
    if frame_bgr.ndim == 2:
        gray = frame_bgr.astype(np.float32)
    elif frame_bgr.ndim == 3 and frame_bgr.shape[2] == 1:
        gray = frame_bgr[:, :, 0].astype(np.float32)
    elif frame_bgr.ndim == 3 and frame_bgr.shape[2] == 4:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2GRAY).astype(np.float32)
    elif frame_bgr.ndim == 3 and frame_bgr.shape[2] == 3:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        raise ValueError(f"Unsupported frame shape for rotor geometry detection: {frame_bgr.shape}")
    h, w = gray.shape
    if h < 32 or w < 32:
        raise ValueError(f"Frame too small for rotor geometry detection: {w}x{h}")

    # Background wall brightness from the clean upper band
    bg = float(np.median(gray[int(0.05 * h) : int(0.25 * h), int(0.20 * w) : int(0.80 * w)]))

    # 1. Mid-span horizontal shaft centerline (x in [0.30, 0.62] has unobstructed shaft vs wall)
    y_lo, y_hi = int(0.32 * h), int(0.75 * h)
    mid_strip = gray[y_lo:y_hi, int(0.30 * w) : int(0.62 * w)]
    row_med = np.median(mid_strip, axis=1)
    shaft_dark = row_med < (bg - 35.0)
    if np.any(shaft_dark):
        dark_rows = np.where(shaft_dark)[0] + y_lo
        y_shaft_top = int(dark_rows[0])
        y_shaft_bot = int(dark_rows[-1])
        y_shaft = 0.5 * (y_shaft_top + y_shaft_bot)
    else:
        y_shaft = 0.60 * h
        y_shaft_top = int(y_shaft - 0.025 * h)
        y_shaft_bot = int(y_shaft + 0.025 * h)

    # 2. Rotor disk horizontal span and top edge (above the shaft in x in [0.09, 0.28])
    probe_y0 = max(0, int(y_shaft - 0.14 * h))
    probe_y1 = max(probe_y0 + 10, int(y_shaft - 0.05 * h))
    x_lo, x_hi = int(0.09 * w), int(0.28 * w)
    disk_strip = gray[probe_y0:probe_y1, x_lo:x_hi]
    col_med = np.median(disk_strip, axis=0)
    disk_cols = np.where(col_med < (bg - 30.0))[0] + x_lo
    if len(disk_cols) >= 12:
        x_disk_left = int(disk_cols[0])
        x_disk_right = int(disk_cols[-1])
    else:
        x_disk_left, x_disk_right = int(0.13 * w), int(0.21 * w)

    # Find exact top edge of the rotor disk against the wall
    disk_margin = max(1, int(round(0.008 * w)))
    inner_x0 = min(max(0, x_disk_right - 2), x_disk_left + disk_margin)
    inner_x1 = max(inner_x0 + 2, x_disk_right - disk_margin)
    top_search_y0 = max(0, int(y_shaft - 0.28 * h))
    top_search_y1 = max(top_search_y0 + 4, int(y_shaft - 0.04 * h))
    disk_top_profile = np.median(gray[top_search_y0:top_search_y1, inner_x0:inner_x1], axis=1)
    top_dark = np.where(disk_top_profile < (bg - 30.0))[0]
    y_disk_top = int(top_search_y0 + top_dark[0]) if len(top_dark) else int(y_shaft - 0.16 * h)

    # 3. Coupling collar step (x in [0.64, 0.78])
    cx_lo, cx_hi = int(0.64 * w), int(0.78 * w)
    # Collar is thicker vertically than shaft -> rows just above shaft top are dark at collar
    collar_hi_off = max(4, int(round(0.020 * h)))
    collar_lo_off = max(1, int(round(0.005 * h)))
    band_y0 = max(0, y_shaft_top - collar_hi_off)
    band_y1 = max(band_y0 + 1, y_shaft_top - collar_lo_off)
    collar_band = gray[band_y0:band_y1, cx_lo:cx_hi]
    collar_cols = np.where(np.median(collar_band, axis=0) < (bg - 30.0))[0] + cx_lo
    x_collar_center = float(0.5 * (collar_cols[0] + collar_cols[-1])) if len(collar_cols) >= 4 else 0.715 * w

    y_shaft_n = y_shaft / h
    y_disk_top_n = y_disk_top / h
    x_disk_left_n = x_disk_left / w
    x_disk_right_n = x_disk_right / w
    x_collar_n = x_collar_center / w

    # Build landmark-aligned ROIs
    disk_w = max(0.06, x_disk_right_n - x_disk_left_n)
    rois = {
        # Top-left corner + top edge of rotor disk: crisp horizontal + vertical edges against wall
        "disk_top": _clamp_roi(x_disk_left_n - 0.010, y_disk_top_n - 0.030, disk_w + 0.020, 0.095),
        # Mid-span shaft centered on y_shaft (clean vertical motion measurement)
        "mid_shaft": _clamp_roi(0.440, y_shaft_n - 0.045, 0.100, 0.090),
        # Stepped shaft collar (both vertical + horizontal edges)
        "collar": _clamp_roi(x_collar_n - 0.045, y_shaft_n - 0.055, 0.095, 0.110),
        # Right-span shaft above Sensor #4
        "right_shaft": _clamp_roi(0.800, y_shaft_n - 0.045, 0.090, 0.090),
    }
    # Stationary center magnetic stand sits ~0.255*H below shaft centerline
    ref_roi = _clamp_roi(0.455, y_shaft_n + 0.255, 0.080, 0.115)

    return {
        "y_shaft_norm": round(y_shaft_n, 4),
        "y_disk_top_norm": round(y_disk_top_n, 4),
        "x_disk_span_norm": [round(x_disk_left_n, 4), round(x_disk_right_n, 4)],
        "x_collar_norm": round(x_collar_n, 4),
        "rois": rois,
        "reference_roi": ref_roi,
    }


def detect_video_rois(video_path: Path) -> dict:
    """Read frame 0 of a video file and return auto-aligned landmark ROIs."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError(f"Could not read first frame from: {video_path}")
        return detect_rotor_geometry(frame)
    finally:
        cap.release()


def load_sensor_csv(sensor_path: Path) -> np.ndarray:
    """Load 4-channel eddy current displacement CSV (shape [N, 4], 1000 sps)."""
    rows: list[list[float]] = []
    with sensor_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) < 4:
                continue
            try:
                vals = [float(row[0]), float(row[1]), float(row[2]), float(row[3])]
            except ValueError:
                continue
            if all(math.isfinite(v) for v in vals):
                rows.append(vals)
    if not rows:
        raise ValueError(f"Sensor CSV is empty or malformed: {sensor_path}")
    return np.asarray(rows, dtype=np.float64)


def summarize_sensor_channels(sensor_path: Path, fs_hz: float = SENSOR_FS_HZ) -> dict:
    """Compute per-channel RMS, peak-to-peak, and Welch dominant frequency (Hz)."""
    data = load_sensor_csv(sensor_path)
    n = len(data)
    nperseg = min(n, max(256, int(round(fs_hz * 2.0))))
    nfft = max(nperseg, int(2 ** math.ceil(math.log2(max(nperseg, 1024)))))
    channels = []
    for ch in range(4):
        sig = data[:, ch] - np.mean(data[:, ch])
        rms = float(np.sqrt(np.mean(sig * sig)))
        p2p = float(np.max(sig) - np.min(sig))
        freqs, pxx = welch(sig, fs=fs_hz, window="hann", nperseg=nperseg, nfft=nfft, scaling="spectrum", detrend="linear")
        valid = (freqs >= 1.0) & (freqs <= 200.0)
        vf, vp = freqs[valid], pxx[valid]
        idx = int(np.argmax(vp)) if len(vp) else 0
        peak_hz = float(vf[idx]) if len(vf) else 0.0
        peak_amp = float(math.sqrt(max(2.0 * float(vp[idx]), 0.0))) if len(vp) else 0.0
        channels.append({
            "channel": ch + 1,
            "rms": round(rms, 5),
            "p2p": round(p2p, 5),
            "peak_hz": round(peak_hz, 3),
            "peak_amp": round(peak_amp, 5),
        })
    return {
        "samples": n,
        "duration_s": round(n / fs_hz, 3),
        "fs_hz": fs_hz,
        "channels": channels,
    }


class MendeleyRotorDataset(DatasetAdapter):
    """Dataset adapter for the Mendeley 500 fps Rotor Vibration Displacement Dataset."""

    name = "mendeley_rotor"

    def __init__(
        self,
        root_dir: Path | str | None = None,
        roi_preset: str = DEFAULT_TARGET_ROI_NAME,
        target_roi: list[float] | None = None,
        reference_roi: list[float] | None = None,
        auto_align_roi: bool = True,
        part: str | None = None,
    ) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else DEFAULT_MENDELEY_DIR
        if target_roi is None and roi_preset not in VALID_ROI_PRESETS:
            raise ValueError(f"Unknown roi_preset {roi_preset!r}; choose from {VALID_ROI_PRESETS}")
        self.roi_preset = "custom" if target_roi is not None else roi_preset
        self.fixed_target_roi = list(target_roi) if target_roi is not None else None
        self.fixed_reference_roi = list(reference_roi) if reference_roi is not None else None
        self.auto_align_roi = auto_align_roi and (target_roi is None)
        self.part = part or f"Rotor ({self.roi_preset})"

    def discover(self) -> list[VideoSample]:
        raw_dir = self.root_dir / "Raw videos"
        sensor_dir = self.root_dir / "Sensor data"
        if not raw_dir.is_dir():
            raise FileNotFoundError(f"Mendeley raw videos directory not found: {raw_dir}")

        samples: list[VideoSample] = []
        for avi_path in sorted(raw_dir.glob("*.avi")):
            parsed = parse_mendeley_stem(avi_path.stem)
            sensor_candidate = sensor_dir / f"{avi_path.stem}.csv"
            sensor_path = sensor_candidate if sensor_candidate.is_file() else None

            geom = detect_video_rois(avi_path) if self.auto_align_roi else None
            if geom is not None:
                t_roi = geom["rois"][self.roi_preset]
                r_roi = self.fixed_reference_roi if self.fixed_reference_roi is not None else geom["reference_roi"]
            else:
                t_roi = list(self.fixed_target_roi) if self.fixed_target_roi is not None else [0.125, 0.435, 0.085, 0.095]
                r_roi = list(self.fixed_reference_roi) if self.fixed_reference_roi is not None else [0.465, 0.860, 0.075, 0.120]

            if parsed["regime_type"] == "steady":
                label = f"Rotor · {int(parsed['rpm'])} RPM · {parsed['condition']}"
            else:
                label = f"Rotor · {int(parsed['ramp_duration_s'])}s Ramp · {parsed['condition']}"
            samples.append(
                VideoSample(
                    sample_id=avi_path.stem,
                    dataset=self.name,
                    video_path=avi_path,
                    sensor_path=sensor_path,
                    capture_fps=TRUE_CAPTURE_FPS,
                    sensor_fs_hz=SENSOR_FS_HZ if sensor_path is not None else None,
                    rpm=parsed["rpm"],
                    ramp_duration_s=parsed["ramp_duration_s"],
                    condition=parsed["condition"],
                    regime_type=parsed["regime_type"],
                    part=self.part,
                    label=label,
                    target_roi=t_roi,
                    reference_roi=r_roi,
                    extra={
                        "speed_class": parsed["speed_class"],
                        "state_label": parsed["state_label"],
                        "roi_preset": self.roi_preset,
                        "geometry": geom,
                    },
                )
            )
        if not samples:
            raise FileNotFoundError(f"No .avi files found under {raw_dir}")
        return samples


def _probe_cli() -> None:
    """Verify auto-aligned ROIs across all 15 videos and compare optical tracking vs sensors."""
    import sys

    sys.path.insert(0, str(REPO_ROOT / "backend"))
    from app.analysis import track_video_displacements

    ds = MendeleyRotorDataset(roi_preset="mid_shaft")
    samples = ds.discover()
    print(f"Auto-aligned geometry across all {len(samples)} Mendeley clips:")
    for s in samples:
        g = s.extra["geometry"]
        print(
            f"  {s.sample_id:14s} y_shaft={g['y_shaft_norm']:.3f} y_disk_top={g['y_disk_top_norm']:.3f} "
            f"disk_x={g['x_disk_span_norm']} ref={s.reference_roi}"
        )

    steady = [s for s in samples if s.regime_type == "steady"]
    for preset in ("disk_top", "mid_shaft", "collar"):
        print(f"\n--- Auto-aligned preset '{preset}' (steady-state, 500 fps) ---")
        for s in steady:
            roi = s.extra["geometry"]["rois"][preset]
            res = track_video_displacements(
                video_path=s.video_path,
                target_roi=roi,
                reference_roi=s.reference_roi,
                capture_fps=TRUE_CAPTURE_FPS,
            )
            m = res["metrics"]
            exp_1x = (s.rpm or 0.0) / 60.0
            print(
                f"  {s.sample_id:14s} exp1x={exp_1x:5.2f}Hz | "
                f"pk={m['peak_hz']:6.2f}Hz amp={m['peak_amp_px']:.4f}px | "
                f"rms_x={m['rms_x_px']:.4f} rms_y={m['rms_y_px']:.4f} rms_tot={m['rms_total_px']:.4f}px"
            )


if __name__ == "__main__":
    _probe_cli()
