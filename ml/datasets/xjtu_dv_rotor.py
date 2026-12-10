"""XJTU-DV-Rotor Event-Camera Bearing Fault Diagnosis Dataset adapter.

Dataset: XJTU-DV-Rotor (Prophesee 640x480 event camera on rotating machinery test rig)
- 24 event-camera ``.dat`` recordings under ``Data/{Healthy,Ball,Inner,Outer}/``:
    * 4 bearing health / fault classes: ``Healthy``, ``Ball``, ``Inner``, ``Outer``
    * 2 shaft rotational speeds: ``1000 RPM`` (16.67 Hz) and ``2000 RPM`` (33.33 Hz)
    * 3 camera viewing angles: ``angle1``, ``angle2``, ``angle3``
- Note: ``Ball`` class ``.dat`` streams contain minor packet timestamp disorder (~4 ms);
  binning events directly by ``(t - t_min) * fs`` preserves exact ``(t, x, y, p)`` association.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .base import DatasetAdapter, VideoSample
from .event_io import build_trace_analysis_result, load_dat_events

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_XJTU_ROTOR_DIR = REPO_ROOT / "XJTU-DV-Rotor"

ROTOR_TRACE_FS_HZ = 1000.0  # 1 ms slices -> 500 Hz Nyquist captures shaft 1x + bearing BPFI/BPFO harmonics
ROTOR_MAX_DURATION_S = 9.0  # After 24-bit clock-jump repair, all 24 clips span >= 9.33 s -> uniform 9.0 s windows
ROTOR_DEFAULT_ROI = [0.15, 0.15, 0.70, 0.70]

_ROTOR_STEM_RE = re.compile(
    r"^angle(?P<angle_num>\d+)_(?P<fault>healthy|ball|inner|outer)_(?P<rpm>\d+)$",
    re.IGNORECASE,
)

_FAULT_CANONICAL = {
    "healthy": "Healthy",
    "ball": "Ball",
    "inner": "Inner",
    "outer": "Outer",
}


def parse_xjtu_rotor_stem(stem: str) -> dict:
    """Parse filenames like ``angle1_Ball_2000`` or ``angle3_Healthy_1000``."""
    m = _ROTOR_STEM_RE.match(stem)
    if not m:
        raise ValueError(f"Unrecognized XJTU-DV-Rotor filename pattern: {stem!r}")
    angle_num = int(m.group("angle_num"))
    fault = _FAULT_CANONICAL[m.group("fault").lower()]
    rpm = float(m.group("rpm"))
    return {
        "angle": f"angle{angle_num}",
        "angle_num": angle_num,
        "fault_class": fault,
        "health_binary": "Healthy" if fault == "Healthy" else "Faulty",
        "rpm": rpm,
        "speed_class": f"{int(rpm)} RPM",
        "state_label": f"angle{angle_num}_{fault}_{int(rpm)}",
    }


def extract_rotor_event_trace(
    dat_path: Path,
    fs_hz: float = ROTOR_TRACE_FS_HZ,
    max_duration_s: float = ROTOR_MAX_DURATION_S,
) -> dict:
    """Extract 2D event-centroid displacement trace ``(net_x_px, net_y_px)`` from a rotor ``.dat`` stream.

    Bins events onto a uniform ``fs_hz`` temporal grid (1 ms slices at 1000 Hz) using
    ``(t - t_min) * fs_hz`` so out-of-order packets in ``Ball`` recordings remain strictly
    paired with their true spatial coordinates. Also reports the normalized active event
    bounding box in ``detected_roi``.
    """
    t_s, x, y, _, (height, width) = load_dat_events(dat_path, max_duration_s=max_duration_s)
    duration = float(np.max(t_s))
    n_bins = max(32, int(round(duration * fs_hz)) + 1)
    bin_idx = np.clip((t_s * fs_hz).astype(np.int64), 0, n_bins - 1)

    cnt = np.bincount(bin_idx, minlength=n_bins).astype(np.float64)
    sx = np.bincount(bin_idx, weights=x.astype(np.float64), minlength=n_bins)
    sy = np.bincount(bin_idx, weights=y.astype(np.float64), minlength=n_bins)

    valid = cnt > 0
    if int(np.sum(valid)) < 16:
        raise ValueError(f"Too few populated event time bins ({int(np.sum(valid))}) in {dat_path.name}")

    idx = np.arange(n_bins, dtype=np.float64)
    cx = np.interp(idx, idx[valid], sx[valid] / cnt[valid])
    cy = np.interp(idx, idx[valid], sy[valid] / cnt[valid])

    times = idx / fs_hz
    result = build_trace_analysis_result(times, cx - float(np.mean(cx)), cy - float(np.mean(cy)), fs_hz=fs_hz)

    # Active 10th-90th percentile event box (strided for speed on 20M+ event streams)
    stride = max(1, len(x) // 200_000)
    x0, x1 = np.percentile(x[::stride], [10.0, 90.0])
    y0, y1 = np.percentile(y[::stride], [10.0, 90.0])
    rw = max(0.05, min(1.0, float((x1 - x0) / max(width, 1))))
    rh = max(0.05, min(1.0, float((y1 - y0) / max(height, 1))))
    rx = max(0.0, min(1.0 - rw, float(x0 / max(width, 1))))
    ry = max(0.0, min(1.0 - rh, float(y0 / max(height, 1))))
    result["detected_roi"] = [round(rx, 4), round(ry, 4), round(rw, 4), round(rh, 4)]
    return result


class XJTUDVRotorDataset(DatasetAdapter):
    """Dataset adapter for the XJTU-DV-Rotor event-camera bearing fault dataset."""

    name = "xjtu_dv_rotor"

    def __init__(
        self,
        root_dir: Path | str | None = None,
        fs_hz: float = ROTOR_TRACE_FS_HZ,
        max_duration_s: float = ROTOR_MAX_DURATION_S,
        part: str = "Bearing Rotor (Event Camera)",
    ) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else DEFAULT_XJTU_ROTOR_DIR
        self.fs_hz = float(fs_hz)
        self.max_duration_s = float(max_duration_s)
        self.part = part

    def discover(self) -> list[VideoSample]:
        data_dir = self.root_dir / "Data"
        if not data_dir.is_dir():
            raise FileNotFoundError(f"XJTU-DV-Rotor Data directory not found: {data_dir}")

        samples: list[VideoSample] = []
        for dat_path in sorted(data_dir.rglob("*.dat")):
            parsed = parse_xjtu_rotor_stem(dat_path.stem)
            samples.append(
                VideoSample(
                    sample_id=parsed["state_label"],
                    dataset=self.name,
                    video_path=dat_path,
                    capture_fps=self.fs_hz,
                    condition=parsed["fault_class"],
                    regime_type="steady",
                    label=f"DV-Rotor · {parsed['fault_class']} · {int(parsed['rpm'])} RPM · {parsed['angle']}",
                    part=self.part,
                    target_roi=list(ROTOR_DEFAULT_ROI),
                    reference_roi=None,
                    sensor_path=None,
                    sensor_fs_hz=None,
                    rpm=parsed["rpm"],
                    ramp_duration_s=None,
                    extra={
                        "extractor": "xjtu_dv_rotor",
                        "roi_preset": "event_centroid",
                        "max_duration_s": self.max_duration_s,
                        "angle": parsed["angle"],
                        "angle_num": parsed["angle_num"],
                        "fault_class": parsed["fault_class"],
                        "health_binary": parsed["health_binary"],
                        "speed_class": parsed["speed_class"],
                        "state_label": parsed["state_label"],
                    },
                )
            )
        if not samples:
            raise FileNotFoundError(f"No .dat files found under {data_dir}")
        samples.sort(key=lambda s: (s.extra["fault_class"], float(s.rpm or 0.0), s.extra["angle_num"]))
        return samples
