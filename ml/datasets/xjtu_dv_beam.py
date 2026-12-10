"""XJTU-DV-Beam Event-Camera H-Beam Vibration Dataset adapter.

Dataset: XJTU-DV-Beam (Prophesee 1280x720 event camera + Laser Doppler Vibrometer)
- 30 event-camera ``.dat`` recordings under ``DV/``:
    * 2 ambient lighting conditions: ``Off`` (lights off) vs. ``On`` (50 Hz AC / 100 Hz flicker on)
    * 3 event-camera bias / sensitivity setups: ``set1``, ``set2``, ``set3``
    * 5 hammer-impact trials per setup: ``trail1`` .. ``trail5``
      (handles upstream filename typo ``On_set1_trai4.dat`` -> ``On_set1_trail4.txt``)
- 30 paired LDV velocity ``.txt`` ground-truth files under ``LDV/`` (256 Hz, 8 s, ~6.8 Hz 1st mode).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

from .base import DatasetAdapter, VideoSample
from .event_io import build_trace_analysis_result, load_dat_events

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_XJTU_BEAM_DIR = REPO_ROOT / "XJTU-DV-Beam"

BEAM_TRACE_FS_HZ = 256.0  # Matches LDV ground truth (256 Hz, Nyquist 128 Hz captures both 6.8 Hz & 100 Hz)
BEAM_ACTIVE_WINDOW_S = 6.0
BEAM_DEFAULT_ROI = [0.3906, 0.0556, 0.1562, 0.3889]  # x=[500..700]/1280, y=[40..320]/720

_BEAM_STEM_RE = re.compile(
    r"^(?P<light>off|on)_set(?P<set_num>\d+)_trai(?:l)?(?P<trial_num>\d+)$",
    re.IGNORECASE,
)


def parse_xjtu_beam_stem(stem: str) -> dict:
    """Parse filenames like ``Off_set1_trail1`` or ``On_set1_trai4`` into structured metadata."""
    m = _BEAM_STEM_RE.match(stem)
    if not m:
        raise ValueError(f"Unrecognized XJTU-DV-Beam filename pattern: {stem!r}")
    light = "On" if m.group("light").lower() == "on" else "Off"
    set_num = int(m.group("set_num"))
    trial_num = int(m.group("trial_num"))
    setup = f"set{set_num}"
    canonical_id = f"{light}_{setup}_trail{trial_num}"
    return {
        "lighting": light,
        "lighting_class": f"Lights {light}",
        "setup": setup,
        "setup_class": f"Setup {set_num}",
        "trial": f"trail{trial_num}",
        "trial_num": trial_num,
        "canonical_id": canonical_id,
    }


def extract_beam_event_trace(
    dat_path: Path,
    fs_hz: float = BEAM_TRACE_FS_HZ,
    active_window_s: float = BEAM_ACTIVE_WINDOW_S,
) -> dict:
    """Extract 2-axis H-beam vibration displacement trace from a Prophesee ``.dat`` stream.

    - ``net_x_px``: Single-edge polarity-signed velocity on the upper H-beam span
      (x in [500..700], y in [40..320], left of median beam edge) integrated via
      zero-phase high-pass filtering (> 1.5 Hz) to recover true ~6.8 Hz bending motion
      without the 2x frequency-doubling artifact of unsigned event counts.
    - ``net_y_px``: Full-frame polarity balance normalized by a fixed sensor scale
      (2500 events/bin), preserving both 100 Hz ambient AC flicker (``Lights On``)
      and camera bias/sensitivity noise floor (``set1`` / ``set2`` / ``set3``) while
      keeping ``net_x_px`` dominant at the beam's fundamental structural frequency.
    """
    t_s, x, y, p, (height, width) = load_dat_events(dat_path)
    duration_total = float(np.max(t_s))
    n_bins = max(32, int(round(duration_total * fs_hz)) + 1)
    bin_idx = np.clip((t_s * fs_hz).astype(np.int64), 0, n_bins - 1)
    pol_signed = (2 * p.astype(np.int8) - 1).astype(np.float64)

    # Upper free-tip region of the vertical H-beam (falls back to full active box if synthetic/cropped)
    x_lo, x_hi = 0.39 * width, 0.55 * width
    y_lo, y_hi = 0.05 * height, 0.45 * height
    beam_mask = (x >= x_lo) & (x <= x_hi) & (y >= y_lo) & (y <= y_hi)
    if int(np.sum(beam_mask)) < 200:
        beam_mask = np.ones(len(x), dtype=bool)

    bm = bin_idx[beam_mask]
    xm = x[beam_mask]
    pm = pol_signed[beam_mask]

    # Single side of the beam edge avoids opposite-edge polarity cancellation and 2x doubling
    x_med = float(np.median(xm))
    left_side = xm <= x_med
    if int(np.sum(left_side)) < 50:
        left_side = np.ones(len(xm), dtype=bool)

    mean_beam_rate = max(1.0, float(np.sum(left_side)) / float(n_bins))
    vel_x = np.bincount(bm[left_side], weights=pm[left_side], minlength=n_bins) / mean_beam_rate

    # Full-frame polarity balance on fixed scale (preserves 100 Hz flicker + set1/2/3 event sensitivity)
    pol_global = np.bincount(bin_idx, weights=pol_signed, minlength=n_bins) / 2500.0

    # Locate the peak-activity hammer-impact ring-down window
    beam_cnt = np.bincount(bm, minlength=n_bins).astype(np.float64)
    win_n = min(n_bins, max(32, int(round(active_window_s * fs_hz))))
    if n_bins > win_n:
        csum = np.cumsum(np.insert(beam_cnt, 0, 0.0))
        wsum = csum[win_n:] - csum[:-win_n]
        s0 = int(np.argmax(wsum))
    else:
        s0 = 0
    s1 = s0 + win_n

    vx_seg = vel_x[s0:s1] - float(np.mean(vel_x[s0:s1]))
    # Integrate velocity -> displacement and apply zero-phase 1.5 Hz high-pass to eliminate drift
    # without introducing any low-frequency phase/magnitude tilt at 6.8 Hz!
    disp_raw = np.cumsum(vx_seg) / fs_hz
    py_seg = pol_global[s0:s1] - float(np.mean(pol_global[s0:s1]))
    if len(disp_raw) > 24:
        sos_b, sos_a = butter(2, 1.5 / (fs_hz * 0.5), btype="highpass")
        net_x = filtfilt(sos_b, sos_a, disp_raw) * 80.0
        net_y = filtfilt(sos_b, sos_a, py_seg)
    else:
        net_x = disp_raw * 80.0
        net_y = py_seg

    times = np.arange(len(net_x), dtype=np.float64) / fs_hz
    return build_trace_analysis_result(times, net_x, net_y, fs_hz=fs_hz)


def compute_ldv_cross_validation(extracted: list[dict]) -> dict:
    """Compare event-camera beam dominant frequency against LDV ground-truth across all trials."""
    rows = []
    freq_diffs = []
    for item in extracted:
        ss = item.get("sensor_summary")
        if not ss or ss.get("sensor_type") != "ldv_velocity":
            continue
        opt_pk = item["metrics"].get("peak_hz")
        ldv_pk = float(ss["peak_hz"])
        diff = abs(float(opt_pk) - ldv_pk) if opt_pk is not None else None
        if diff is not None:
            freq_diffs.append(diff)
        rows.append({
            "sample_id": item["sample_id"],
            "lighting": item.get("lighting", ""),
            "setup": item.get("setup", ""),
            "optical_peak_hz": opt_pk,
            "ldv_peak_hz": ldv_pk,
            "peak_diff_hz": round(diff, 3) if diff is not None else None,
            "optical_rms_x_px": item["metrics"].get("rms_x_px"),
            "optical_rms_y_px": item["metrics"].get("rms_y_px"),
            "ldv_rms_mps": ss.get("rms_mps"),
        })

    return {
        "trials_compared": len(freq_diffs),
        "median_peak_diff_hz": round(float(np.median(freq_diffs)), 3) if freq_diffs else None,
        "mean_peak_diff_hz": round(float(np.mean(freq_diffs)), 3) if freq_diffs else None,
        "within_0_5hz_pct": round(float(np.mean(np.array(freq_diffs) <= 0.5) * 100.0), 1) if freq_diffs else 0.0,
        "per_run": rows,
    }


class XJTUDVBeamDataset(DatasetAdapter):
    """Dataset adapter for the XJTU-DV-Beam event-camera H-beam vibration dataset."""

    name = "xjtu_dv_beam"

    def __init__(
        self,
        root_dir: Path | str | None = None,
        fs_hz: float = BEAM_TRACE_FS_HZ,
        active_window_s: float = BEAM_ACTIVE_WINDOW_S,
        part: str = "H-Beam (Event Camera)",
    ) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else DEFAULT_XJTU_BEAM_DIR
        self.fs_hz = float(fs_hz)
        self.active_window_s = float(active_window_s)
        self.part = part

    def discover(self) -> list[VideoSample]:
        dv_dir = self.root_dir / "DV"
        ldv_dir = self.root_dir / "LDV"
        if not dv_dir.is_dir():
            raise FileNotFoundError(f"XJTU-DV-Beam DV directory not found: {dv_dir}")

        samples: list[VideoSample] = []
        for dat_path in sorted(dv_dir.glob("*.dat")):
            parsed = parse_xjtu_beam_stem(dat_path.stem)
            # Match canonical LDV name (handles upstream typo On_set1_trai4.dat -> On_set1_trail4.txt)
            ldv_candidate = ldv_dir / f"{parsed['canonical_id']}.txt"
            if not ldv_candidate.is_file():
                alt = ldv_dir / f"{dat_path.stem}.txt"
                ldv_candidate = alt if alt.is_file() else None
            sensor_path = ldv_candidate if (ldv_candidate is not None and ldv_candidate.is_file()) else None

            samples.append(
                VideoSample(
                    sample_id=parsed["canonical_id"],
                    dataset=self.name,
                    video_path=dat_path,
                    capture_fps=self.fs_hz,
                    condition=parsed["setup"],
                    regime_type="transient",
                    label=f"Beam · Lights {parsed['lighting']} · {parsed['setup_class']} · T{parsed['trial_num']}",
                    part=self.part,
                    target_roi=list(BEAM_DEFAULT_ROI),
                    reference_roi=None,
                    sensor_path=sensor_path,
                    sensor_fs_hz=256.0 if sensor_path is not None else None,
                    rpm=None,
                    ramp_duration_s=None,
                    extra={
                        "extractor": "xjtu_dv_beam",
                        "roi_preset": "beam_edge",
                        "active_window_s": self.active_window_s,
                        "lighting": parsed["lighting"],
                        "lighting_class": parsed["lighting_class"],
                        "setup": parsed["setup"],
                        "setup_class": parsed["setup_class"],
                        "trial": parsed["trial"],
                        "trial_num": parsed["trial_num"],
                        "state_label": parsed["canonical_id"],
                    },
                )
            )
        if not samples:
            raise FileNotFoundError(f"No .dat files found under {dv_dir}")
        # Deterministic sort by (lighting, setup, trial_num)
        samples.sort(key=lambda s: (s.extra["lighting"], s.extra["setup"], s.extra["trial_num"]))
        return samples
