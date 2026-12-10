"""Parallel Method B optical displacement extraction & sensor cross-validation.

Extracts subpixel H/V displacement traces from high-speed videos using Video Mag's
exact ``backend/app/analysis.py`` tracker, registers runs idempotently into
``.runtime/analyses/runs/`` (so they appear immediately in the Video Mag UI),
and cross-validates optical metrics against ground-truth eddy-current sensors.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import analysis as ana_mod  # noqa: E402
from ml.datasets.base import VideoSample  # noqa: E402
from ml.datasets.event_io import summarize_ldv_txt  # noqa: E402
from ml.datasets.mendeley_rotor import summarize_sensor_channels  # noqa: E402
from ml.datasets.xjtu_dv_beam import extract_beam_event_trace  # noqa: E402
from ml.datasets.xjtu_dv_rotor import extract_rotor_event_trace  # noqa: E402


def deterministic_run_id(dataset: str, roi_preset: str, sample_id: str) -> str:
    """Return a valid 32-char lowercase hex run ID deterministic per (dataset, preset, sample)."""
    return uuid.uuid5(uuid.NAMESPACE_DNS, f"videomag.{dataset}.{roi_preset}.{sample_id}").hex


def _save_run_artifacts(
    runs_dir: Path,
    run_id: str,
    sample: VideoSample,
    computed: dict,
    sensor_summary: dict | None,
) -> dict:
    """Persist Method B trace.csv, spectrum.csv, and result.json in Video Mag's native format."""
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    times, tx, ty, rx, ry, net_x, net_y = computed["_full_trace"]
    freqs, ax, ay, at = computed["_full_spectrum"]
    public_computed = {
        k: v for k, v in computed.items() if k not in ("_full_trace", "_full_spectrum")
    }

    with (run_dir / "trace.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "frame_index", "time_s", "target_x_px", "target_y_px",
            "ref_x_px", "ref_y_px", "net_x_px", "net_y_px",
        ])
        for i in range(len(times)):
            writer.writerow([
                i,
                f"{times[i]:.6f}",
                f"{tx[i]:.5f}",
                f"{ty[i]:.5f}",
                f"{rx[i]:.5f}",
                f"{ry[i]:.5f}",
                f"{net_x[i]:.5f}",
                f"{net_y[i]:.5f}",
            ])

    with (run_dir / "spectrum.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frequency_hz", "rpm_equiv", "amp_x_px", "amp_y_px", "amp_total_px"])
        for i in range(len(freqs)):
            writer.writerow([
                f"{freqs[i]:.4f}",
                f"{freqs[i] * 60.0:.2f}",
                f"{ax[i]:.5f}",
                f"{ay[i]:.5f}",
                f"{at[i]:.5f}",
            ])

    record = {
        "id": run_id,
        "created": time.time(),
        "source_type": "dataset",
        "source_id": sample.sample_id,
        "source_name": sample.video_path.name,
        "dataset": sample.dataset,
        "condition": sample.condition,
        "regime_type": sample.regime_type,
        "label": sample.label,
        "part": sample.part,
        "rpm": round(float(sample.rpm), 2) if sample.rpm is not None else None,
        "expected_1x_hz": round(float(sample.rpm) / 60.0, 3) if sample.rpm is not None else None,
        "capture_fps_override": float(sample.capture_fps),
        "target_roi": list(sample.target_roi),
        "reference_roi": list(sample.reference_roi) if sample.reference_roi is not None else None,
        "start_s": None,
        "end_s": None,
        "units": "pixels",
        "extraction_params": _sample_extraction_params(sample),
        "sensor_summary": sensor_summary,
        **public_computed,
    }
    result_path = run_dir / "result.json"
    tmp_path = run_dir / f".result.{os.getpid()}.tmp"
    tmp_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    os.replace(tmp_path, result_path)
    return record


def _roi_close(a: list[float] | None, b: list[float] | None, tol: float = 1e-4) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None or len(a) != len(b):
        return False
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def _sample_extraction_params(sample: VideoSample) -> dict:
    """Return cache-sensitive extraction parameters for a dataset sample."""
    params: dict[str, object] = {"extractor": str(sample.extra.get("extractor") or "video")}
    for key in ("active_window_s", "max_duration_s"):
        if key in sample.extra and sample.extra[key] is not None:
            params[key] = round(float(sample.extra[key]), 4)
    return params


def _is_valid_cached_record(record: dict, sample: VideoSample) -> bool:
    """Confirm cached extraction matches requested sample ROI, FPS, params, and source filename."""
    if not isinstance(record, dict) or not isinstance(record.get("metrics"), dict):
        return False
    if record.get("source_name") != sample.video_path.name:
        return False
    cached_fps = record.get("capture_fps_override")
    if cached_fps is None or abs(float(cached_fps) - float(sample.capture_fps)) > 1e-3:
        return False
    if not _roi_close(record.get("target_roi"), sample.target_roi):
        return False
    if not _roi_close(record.get("reference_roi"), sample.reference_roi):
        return False
    expected_params = _sample_extraction_params(sample)
    if expected_params.get("extractor") != "video":
        if record.get("extraction_params") != expected_params:
            return False
    if sample.sensor_path is not None and sample.sensor_path.is_file() and record.get("sensor_summary") is None:
        return False
    return True


def _extract_one_worker(payload: dict) -> dict:
    """Worker entrypoint for parallel video tracking + sensor summary."""
    sample: VideoSample = payload["sample"]
    runs_dir = Path(payload["runs_dir"])
    roi_preset = str(sample.extra.get("roi_preset") or payload["roi_preset"])
    overwrite = bool(payload["overwrite"])

    run_id = deterministic_run_id(sample.dataset, roi_preset, sample.sample_id)
    result_path = runs_dir / run_id / "result.json"
    trace_path = runs_dir / run_id / "trace.csv"
    spectrum_path = runs_dir / run_id / "spectrum.csv"

    t0 = time.perf_counter()
    record = None
    cached = False
    if (not overwrite) and result_path.is_file() and trace_path.is_file() and spectrum_path.is_file():
        try:
            candidate = json.loads(result_path.read_text(encoding="utf-8"))
            if _is_valid_cached_record(candidate, sample):
                record = candidate
                cached = True
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            record = None

    if record is None:
        extractor = str(sample.extra.get("extractor") or "video")
        if extractor == "xjtu_dv_beam":
            computed = extract_beam_event_trace(
                sample.video_path,
                fs_hz=float(sample.capture_fps),
                active_window_s=float(sample.extra.get("active_window_s", 6.0)),
            )
        elif extractor == "xjtu_dv_rotor":
            computed = extract_rotor_event_trace(
                sample.video_path,
                fs_hz=float(sample.capture_fps),
                max_duration_s=float(sample.extra.get("max_duration_s", 10.0)),
            )
        else:
            computed = ana_mod.track_video_displacements(
                video_path=sample.video_path,
                target_roi=sample.target_roi,
                reference_roi=sample.reference_roi,
                capture_fps=sample.capture_fps,
            )
        sensor_summary = None
        if sample.sensor_path is not None and sample.sensor_path.is_file():
            if sample.sensor_path.suffix.lower() == ".txt":
                sensor_summary = summarize_ldv_txt(sample.sensor_path)
            else:
                sensor_summary = summarize_sensor_channels(
                    sample.sensor_path,
                    fs_hz=float(sample.sensor_fs_hz or 1000.0),
                )
        record = _save_run_artifacts(runs_dir, run_id, sample, computed, sensor_summary)
        cached = False

    elapsed_s = round(time.perf_counter() - t0, 2)
    item = {
        "sample_id": sample.sample_id,
        "run_id": run_id,
        "label": sample.label,
        "condition": sample.condition,
        "regime_type": sample.regime_type,
        "rpm": sample.rpm,
        "ramp_duration_s": sample.ramp_duration_s,
        "speed_class": sample.extra.get("speed_class", ""),
        "state_label": sample.extra.get("state_label", sample.sample_id),
        "target_roi": record.get("target_roi", sample.target_roi),
        "reference_roi": record.get("reference_roi", sample.reference_roi),
        "metrics": record["metrics"],
        "peaks": record.get("peaks", [])[:3],
        "sensor_summary": record.get("sensor_summary"),
        "cached": cached,
        "elapsed_s": elapsed_s,
    }
    for extra_key in (
        "lighting",
        "lighting_class",
        "setup",
        "setup_class",
        "trial",
        "trial_num",
        "angle",
        "angle_num",
        "fault_class",
        "health_binary",
    ):
        if extra_key in sample.extra:
            item[extra_key] = sample.extra[extra_key]
    return item


def extract_dataset_parallel(
    samples: list[VideoSample],
    runs_dir: Path | None = None,
    roi_preset: str = "mid_shaft",
    workers: int | None = None,
    overwrite: bool = False,
) -> list[dict]:
    """Extract Method B traces for all samples in parallel and save into ``runs_dir``."""
    target_runs_dir = Path(runs_dir) if runs_dir is not None else ana_mod.RUNS_DIR
    target_runs_dir.mkdir(parents=True, exist_ok=True)

    max_workers = workers if workers is not None else min(len(samples), max(1, (os.cpu_count() or 4) // 2))
    payloads = [
        {
            "sample": s,
            "runs_dir": str(target_runs_dir),
            "roi_preset": roi_preset,
            "overwrite": overwrite,
        }
        for s in samples
    ]

    results: list[dict] = []
    if max_workers <= 1 or len(samples) <= 1:
        for p in payloads:
            results.append(_extract_one_worker(p))
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_extract_one_worker, p) for p in payloads]
            for fut in as_completed(futures):
                results.append(fut.result())

    # Restore deterministic sample ordering
    order = {s.sample_id: i for i, s in enumerate(samples)}
    results.sort(key=lambda item: order.get(item["sample_id"], 999999))
    return results


def compute_sensor_cross_validation(extracted: list[dict]) -> dict:
    """Compare optical Method B measurements against ground-truth eddy-current sensors.

    Follows the Mendeley dataset authors' note:
    - Steady-state 1000 & 3000 RPM: compare against Sensor #3 (mid-span, unsaturated) and Sensor #4.
    - Steady-state 2000 RPM: Sensors #2 & #3 saturate -> compare against unsaturated Sensor #4 (and #1).
    - Ramp-ups (4s/6s): compare dominant critical-speed peak against Sensor #4.
    """
    rows = []
    opt_rms_vals = []
    sen_rms_vals = []
    freq_errors_hz = []

    for item in extracted:
        ss = item.get("sensor_summary")
        if not ss or not ss.get("channels"):
            continue
        channels = {c["channel"]: c for c in ss["channels"]}
        s4 = channels.get(4)
        s3 = channels.get(3)
        ref_ch = s4 if (item["regime_type"] == "ramp" or item["rpm"] == 2000.0) else (s3 or s4)
        if ref_ch is None:
            continue

        m = item["metrics"]
        opt_peak = m.get("peak_hz")
        opt_rms_y = float(m.get("rms_y_px", 0.0))
        opt_rms_tot = float(m.get("rms_total_px", 0.0))
        sen_peak = float(ref_ch["peak_hz"])
        sen_rms = float(ref_ch["rms"])
        exp_1x = (float(item["rpm"]) / 60.0) if item["rpm"] is not None else None

        peak_err = abs(float(opt_peak) - sen_peak) if opt_peak is not None else None
        exp_1x_err = abs(float(opt_peak) - exp_1x) if (opt_peak is not None and exp_1x is not None) else None
        if peak_err is not None and item["regime_type"] == "steady":
            freq_errors_hz.append(peak_err)

        # Compare steady-state optical RMS vs unsaturated Sensor #4 RMS (consistent sensor across all speeds!)
        if item["regime_type"] == "steady" and s4 is not None:
            opt_rms_vals.append(opt_rms_y)
            sen_rms_vals.append(float(s4["rms"]))

        rows.append({
            "sample_id": item["sample_id"],
            "regime_type": item["regime_type"],
            "rpm": item["rpm"],
            "condition": item["condition"],
            "expected_1x_hz": round(exp_1x, 3) if exp_1x is not None else None,
            "optical_peak_hz": opt_peak,
            "optical_rms_y_px": round(opt_rms_y, 4),
            "optical_rms_total_px": round(opt_rms_tot, 4),
            "sensor_ref_channel": ref_ch["channel"],
            "sensor_peak_hz": sen_peak,
            "sensor_ref_rms": sen_rms,
            "sensor_s4_rms": float(s4["rms"]) if s4 is not None else None,
            "peak_diff_vs_sensor_hz": round(peak_err, 3) if peak_err is not None else None,
            "peak_diff_vs_1x_hz": round(exp_1x_err, 3) if exp_1x_err is not None else None,
        })

    pearson_r = None
    px_per_sensor_unit = None
    if len(opt_rms_vals) >= 3:
        a = np.asarray(opt_rms_vals, dtype=np.float64)
        b = np.asarray(sen_rms_vals, dtype=np.float64)
        if np.std(a) > 1e-9 and np.std(b) > 1e-9:
            pearson_r = round(float(np.corrcoef(a, b)[0, 1]), 4)
        # Least-squares optical-px to sensor-unit scale (through origin)
        denom = float(np.dot(b, b))
        if denom > 1e-12:
            px_per_sensor_unit = round(float(np.dot(a, b) / denom), 3)

    return {
        "steady_runs_compared": len(opt_rms_vals),
        "optical_vs_sensor_s4_rms_pearson_r": pearson_r,
        "steady_median_peak_diff_hz": round(float(np.median(freq_errors_hz)), 3) if freq_errors_hz else None,
        "estimated_px_per_sensor_unit": px_per_sensor_unit,
        "per_run": rows,
    }
