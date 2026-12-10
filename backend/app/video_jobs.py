"""File based wrist crop stabilization and Eulerian / phase / pulse-guided magnification jobs."""
import math
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .evm import Magnifier, pyramid
from .pulse import (
    prepare_offline_pulse_color,
    prepare_zero_phase_linear_color,
    quality_gain_factor,
    render_offline_pulse_frame,
)

ROOT = Path(__file__).resolve().parents[2]
JOBS = ROOT / ".runtime" / "video-jobs"
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}
_lock = threading.RLock()
_jobs: dict[str, dict] = {}
_active: str | None = None


def create_job(filename: str, points: list, low_hz: float, high_hz: float, settings: dict) -> dict:
    global _active
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Choose an MP4, MOV, MKV, AVI, or M4V video")
    if not isinstance(points, list) or len(points) != 4 or any(not isinstance(point, list) or len(point) != 2 for point in points):
        raise ValueError("Select exactly four points around the wrist")
    polygon = np.asarray(points, dtype=np.float32)
    if not np.isfinite(polygon).all() or np.any(polygon < 0) or np.any(polygon > 1):
        raise ValueError("Wrist points must be inside the video")
    area = abs(cv2.contourArea(polygon))
    if area < 0.0005:
        raise ValueError("The four wrist points need to enclose a larger area")
    if not (math.isfinite(low_hz) and math.isfinite(high_hz) and 0 < low_hz < high_hz):
        raise ValueError("Set a valid frequency band in Hz")
    with _lock:
        if _active and _jobs.get(_active, {}).get("state") in {"uploading", "queued", "preparing", "magnifying"}:
            raise ValueError("Another video is still processing")
        job_id = uuid.uuid4().hex
        job_dir = JOBS / job_id
        job_dir.mkdir(parents=True, exist_ok=False)
        job = {
            "id": job_id,
            "state": "uploading",
            "filename": Path(filename).name,
            "points": polygon.tolist(),
            "settings": settings,
            "low_hz": float(low_hz),
            "high_hz": float(high_hz),
            "created": time.time(),
            "progress": 0,
            "current_gain": None,
            "completed_gains": [],
            "error": None,
            "files": [],
            "pulse_report": None,
            "rpm_report": None,
            "active_device": "",
        }
        _jobs[job_id] = job
        _active = job_id
        return public_status(job)


def job_path(job_id: str) -> Path:
    if not job_id.isalnum() or len(job_id) != 32 or job_id not in _jobs:
        raise ValueError("Video processing job not found")
    return JOBS / job_id


def set_uploaded(job_id: str):
    with _lock:
        job_path(job_id)
        _jobs[job_id]["state"] = "queued"


def public_status(job: dict) -> dict:
    return {
        key: job.get(key)
        for key in (
            "id",
            "state",
            "filename",
            "progress",
            "current_gain",
            "completed_gains",
            "error",
            "files",
            "low_hz",
            "high_hz",
            "settings",
            "pulse_report",
        )
    }


def status(job_id: str) -> dict:
    with _lock:
        job_path(job_id)
        return public_status(_jobs[job_id])


def file_path(job_id: str, name: str) -> Path:
    with _lock:
        base = job_path(job_id)
        if name not in _jobs[job_id]["files"]:
            raise ValueError("Result file is not ready")
        path = base / "results" / name
        if not path.is_file():
            raise ValueError("Result file is no longer available")
        return path


def delete_job(job_id: str):
    global _active
    with _lock:
        job_path(job_id)
        if _jobs[job_id]["state"] in {"uploading", "queued", "preparing", "magnifying"}:
            raise ValueError("Wait for processing to finish before clearing its files")
        shutil.rmtree(JOBS / job_id, ignore_errors=True)
        del _jobs[job_id]
        if _active == job_id:
            _active = None


def abort_upload(job_id: str):
    global _active
    with _lock:
        job_path(job_id)
        if _jobs[job_id]["state"] != "uploading":
            raise ValueError("Upload already started processing")
        shutil.rmtree(JOBS / job_id, ignore_errors=True)
        del _jobs[job_id]
        if _active == job_id:
            _active = None


def _update(job_id: str, **values):
    with _lock:
        if job_id in _jobs:
            _jobs[job_id].update(values)


def _expanded_crop(points: np.ndarray, width: int, height: int, margin: int):
    pixels = points * np.array([width - 1, height - 1], dtype=np.float32)
    x, y, w, h = cv2.boundingRect(pixels.reshape((-1, 1, 2)))
    margin_x, margin_y = round(w * margin / 100), round(h * margin / 100)
    x0, y0 = max(0, x - margin_x), max(0, y - margin_y)
    x1, y1 = min(width, x + w + margin_x), min(height, y + h + margin_y)
    crop_w, crop_h = x1 - x0, y1 - y0
    if crop_w < 32 or crop_h < 32:
        raise ValueError("Select a larger wrist region for processing")
    return x0, y0, crop_w, crop_h


def _prepare_stable_crop(job_id: str, crop_path: Path, original_crop_path: Path, shifts_path: Path):
    job = _jobs[job_id]
    source = JOBS / job_id / "source" / job["filename"]
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError("Could not open the uploaded video")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not (math.isfinite(fps) and 1 <= fps <= 240 and width >= 64 and height >= 64 and count > 1):
        capture.release()
        raise ValueError("The video has unsupported dimensions, frame rate, or duration")
    if job["high_hz"] >= fps / 2:
        capture.release()
        raise ValueError(f"High cutoff must be below Nyquist ({fps / 2:.3g} Hz at {fps:.3g} FPS)")
    x0, y0, crop_w, crop_h = _expanded_crop(np.asarray(job["points"], dtype=np.float32), width, height, job["settings"]["margin"])
    original_crop_path.parent.mkdir(parents=True, exist_ok=True)

    encode_crop = subprocess.Popen([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s:v", f"{crop_w}x{crop_h}", "-r", f"{fps:.9g}", "-i", "-", "-an", "-c:v", "ffv1",
        "-level", "3", str(crop_path),
    ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    reference = None
    warp = np.eye(2, 3, dtype=np.float32)
    ecc_shifts: list[tuple[float, float]] = []
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            crop = frame[y0:y0 + crop_h, x0:x0 + crop_w]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if job["settings"]["stabilize"] else None
            if gray is None:
                aligned = crop
                ecc_shifts.append((0.0, 0.0))
            elif reference is None:
                reference = gray.astype(np.float32) / 255
                aligned = crop
                ecc_shifts.append((0.0, 0.0))
            else:
                try:
                    cv2.findTransformECC(
                        reference,
                        gray.astype(np.float32) / 255,
                        warp,
                        cv2.MOTION_TRANSLATION,
                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-5),
                        None,
                        5,
                    )
                    limits = np.array([crop_w, crop_h]) * job["settings"]["max_shift"] / 100
                    warp[:, 2] = np.clip(warp[:, 2], -limits, limits)
                except cv2.error:
                    pass
                ecc_shifts.append((float(warp[0, 2]), float(warp[1, 2])))
                aligned = cv2.warpAffine(
                    crop,
                    warp,
                    (crop_w, crop_h),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REPLICATE,
                )
            encode_crop.stdin.write(aligned.tobytes())
            frame_index += 1
            if frame_index % 15 == 0:
                _update(job_id, progress=min(12, int(12 * frame_index / max(count, 1))))
    finally:
        capture.release()
        if encode_crop.stdin:
            encode_crop.stdin.close()
    err = encode_crop.stderr.read().decode(errors="replace") if encode_crop.stderr else ""
    code = encode_crop.wait()
    if code or frame_index < 2:
        raise ValueError(f"Could not prepare the stabilized crop: {err[-1200:]}")

    np.save(shifts_path, np.asarray(ecc_shifts, dtype=np.float32))

    preview = subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(crop_path), "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-crf", "16", "-preset", "veryfast", "-movflags", "+faststart", str(original_crop_path),
    ], capture_output=True, text=True, timeout=600)
    if preview.returncode:
        raise ValueError(f"Could not encode the stabilized crop preview: {preview.stderr[-1200:]}")
    _update(
        job_id,
        full_size=[width, height],
        crop_origin=[x0, y0],
        crop_size=[crop_w, crop_h],
        fps=round(fps, 4),
        frame_count=frame_index,
    )
    return fps


def _zero_phase_signals(source, processor, count, work):
    """Store unwrapped pyramid phases on disk and filter spatial tiles in time."""
    capture = cv2.VideoCapture(str(source))
    stores = {}
    previous = {}
    try:
        for frame_index in range(count):
            ok, frame = capture.read()
            if not ok:
                raise ValueError("Could not read all source frames for zero-phase filtering")
            image = cv2.cvtColor(frame.astype(np.float32) / 255, cv2.COLOR_BGR2GRAY)
            height = min(processor.levels, max(1, int(np.floor(np.log2(min(image.shape)))) - 2))
            pyr = processor.pyrtools.pyramids.SteerablePyramidFreq(image, height=height, order=3, is_complex=True)
            for key, coeff in pyr.pyr_coeffs.items():
                if not isinstance(key, tuple):
                    continue
                phase = np.angle(coeff).astype(np.float32)
                if key not in stores:
                    stores[key] = np.memmap(
                        work / f"phase-{key[0]}-{key[1]}.bin",
                        mode="w+",
                        dtype="float32",
                        shape=(count, *phase.shape),
                    )
                    previous[key] = (phase, np.zeros_like(phase))
                else:
                    old, unwrapped = previous[key]
                    unwrapped = unwrapped + np.angle(np.exp(1j * (phase - old)))
                    previous[key] = (phase, unwrapped)
                stores[key][frame_index] = previous[key][1]
    finally:
        capture.release()
    sos = butter(processor.order, [processor.low, processor.high], btype="bandpass", fs=processor.fps, output="sos")
    padlen = 3 * (2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum()))
    if count <= padlen:
        raise ValueError(f"Zero-phase filtering needs more than {padlen} frames")
    for key, store in stores.items():
        flat = store.reshape(count, -1)
        for start in range(0, flat.shape[1], 4096):
            section = np.asarray(flat[:, start:start + 4096], dtype=np.float64)
            flat[:, start:start + 4096] = sosfiltfilt(sos, section, axis=0).astype(np.float32)
        store.flush()
    return stores


def _encode_amplified(job_id, source, destination, processor, index, total, filtered=None):
    capture = cv2.VideoCapture(str(source))
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count = _jobs[job_id]["frame_count"]
        if not capture.isOpened():
            raise ValueError("Could not read the prepared crop")
        with subprocess.Popen([
            "ffmpeg", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s:v", f"{width}x{height}", "-r", f"{processor.fps:.9g}", "-i", "-", "-an",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "16", "-preset", "veryfast", "-movflags", "+faststart", str(destination),
        ], stdin=subprocess.PIPE) as encoder:
            frames = 0
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    phases = {key: data[frames] for key, data in filtered.items()} if filtered else None
                    output = processor.process(frame, phases) if phases is not None else processor.process(frame)
                    encoder.stdin.write(output.tobytes())
                    frames += 1
                    if frames % 10 == 0:
                        progress = 12 + 87 * (index + min(frames / count, 1)) / total
                        _update(job_id, progress=int(progress))
            finally:
                encoder.stdin.close()
            if encoder.wait() or frames != _jobs[job_id]["frame_count"]:
                raise ValueError("Could not encode all frames of the amplified crop")
    finally:
        capture.release()


def _encode_zero_phase_linear_color(job_id, source, destination, filtered_top, fps, gain, levels, index, total):
    capture = cv2.VideoCapture(str(source))
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count = _jobs[job_id]["frame_count"]
        if not capture.isOpened():
            raise ValueError("Could not read the prepared crop")
        with subprocess.Popen([
            "ffmpeg", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s:v", f"{width}x{height}", "-r", f"{fps:.9g}", "-i", "-", "-an",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "16", "-preset", "veryfast", "-movflags", "+faststart", str(destination),
        ], stdin=subprocess.PIPE) as encoder:
            frames = 0
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if gain == 0:
                        output = frame
                    else:
                        img = frame.astype(np.float32) / 255.0
                        gaussian = pyramid(img, levels)
                        sig = np.asarray(filtered_top[frames], dtype=np.float32)
                        for target in reversed(gaussian[:-1]):
                            sig = cv2.pyrUp(sig, dstsize=(target.shape[1], target.shape[0]))
                        result = np.clip(img + float(gain) * sig, 0.0, 1.0)
                        output = np.rint(result * 255.0).astype(np.uint8)
                    encoder.stdin.write(output.tobytes())
                    frames += 1
                    if frames % 10 == 0:
                        progress = 18 + 81 * (index + min(frames / count, 1)) / total
                        _update(job_id, progress=int(progress))
            finally:
                encoder.stdin.close()
            if encoder.wait() or frames != count:
                raise ValueError("Could not encode all frames of the zero-phase color crop")
    finally:
        capture.release()


def _encode_pulse_color(job_id, source, destination, prepared, fps, gain, adaptive_gain, index, total):
    capture = cv2.VideoCapture(str(source))
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count = _jobs[job_id]["frame_count"]
        if not capture.isOpened():
            raise ValueError("Could not read the prepared crop")
        clipped_vals = []
        with subprocess.Popen([
            "ffmpeg", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s:v", f"{width}x{height}", "-r", f"{fps:.9g}", "-i", "-", "-an",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "16", "-preset", "veryfast", "-movflags", "+faststart", str(destination),
        ], stdin=subprocess.PIPE) as encoder:
            frames = 0
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    recon_low = np.asarray(prepared["recon"][frames], dtype=np.float32)
                    output, raw_clip = render_offline_pulse_frame(
                        frame, recon_low, gain, prepared, frames, adaptive_gain=adaptive_gain
                    )
                    clipped_vals.append(raw_clip)
                    encoder.stdin.write(output.tobytes())
                    frames += 1
                    if frames % 10 == 0:
                        progress = 22 + 77 * (index + min(frames / count, 1)) / total
                        _update(job_id, progress=int(progress))
            finally:
                encoder.stdin.close()
            if encoder.wait() or frames != count:
                raise ValueError("Could not encode all frames of the pulse-guided crop")
        return round(float(np.mean(clipped_vals)) * 100.0, 2) if clipped_vals else 0.0
    finally:
        capture.release()


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _resolve_processor(options: dict):
    method = options.get("method", "linear")
    req_dev = options.get("device", "auto")
    has_cuda = _cuda_available()

    if method == "riesz":
        if req_dev == "cpu":
            raise ValueError("Riesz phase magnification requires NVIDIA CUDA (switch device to Auto or NVIDIA CUDA)")
        if not has_cuda:
            raise ValueError("Riesz phase magnification requires PyTorch CUDA (start with backend/.venv-gpu)")
        from .riesz_cuda import RieszMagnifier
        return RieszMagnifier, "NVIDIA CUDA"

    if method == "phase":
        from .phase import PhaseMagnifier
        return PhaseMagnifier, "CPU (Steerable)"

    # Linear EVM (motion or causal color)
    if req_dev == "cuda":
        if not has_cuda:
            raise ValueError("NVIDIA CUDA is not available in this Python environment")
        from .evm_cuda import CudaMagnifier
        return CudaMagnifier, "NVIDIA CUDA"
    if req_dev == "auto" and has_cuda:
        from .evm_cuda import CudaMagnifier
        return CudaMagnifier, "NVIDIA CUDA"
    return Magnifier, "CPU"


def _run_job(job_id: str):
    try:
        job_dir = job_path(job_id)
        work = job_dir / "work"
        work.mkdir(exist_ok=True)
        stable = work / "stabilized_crop.mkv"
        shifts_path = work / "ecc_shifts.npy"
        result_dir = job_dir / "results"
        result_dir.mkdir(exist_ok=True)
        original = result_dir / "crop_original.mp4"
        _update(job_id, state="preparing", progress=1, error=None)
        job = _jobs[job_id]
        wm_roi = job["settings"].get("white_marker_roi")
        if isinstance(wm_roi, list) and len(wm_roi) == 4:
            try:
                from .tachometer import measure_video_rpm
                src_video = job_dir / "source" / job["filename"]
                if src_video.is_file():
                    rpm_rep = measure_video_rpm(src_video, wm_roi)
                    _update(job_id, rpm_report=rpm_rep)
            except Exception:
                pass
        fps = _prepare_stable_crop(job_id, stable, original, shifts_path)
        shutil.rmtree(job_dir / "source", ignore_errors=True)
        job = _jobs[job_id]
        options = job["settings"]
        gains = options["gains"]
        completed = []
        files = [original.name]
        _update(job_id, state="magnifying", progress=12, files=files)

        if options["method"] == "pulse" and options["mode"] == "color":
            _update(job_id, active_device="CPU (Zero-Phase rPPG)")
            ecc_shifts = np.load(shifts_path) if shifts_path.is_file() else None
            prepared = prepare_offline_pulse_color(
                source_path=stable,
                frame_count=job["frame_count"],
                norm_points=np.asarray(job["points"], dtype=np.float32),
                full_size=tuple(job["full_size"]),
                crop_origin=tuple(job["crop_origin"]),
                crop_size=tuple(job["crop_size"]),
                low=job["low_hz"],
                high=job["high_hz"],
                fps=fps,
                levels=options["levels"],
                order=options["order"],
                zero_phase=bool(options.get("zero_phase", True)),
                rppg_method=options.get("rppg_method", "auto"),
                stabilized=bool(options["stabilize"]),
                motion_shifts=ecc_shifts,
                work_dir=work,
            )
            adaptive_gain = bool(options.get("adaptive_gain", True))
            q_factor = quality_gain_factor(prepared["report"]["quality"], adaptive=adaptive_gain)
            report = dict(prepared["report"])
            report["adaptive_gain"] = adaptive_gain
            report["gain_scale"] = round(q_factor, 3)
            report["effective_gains"] = {str(g): round(g * q_factor, 1) for g in gains}
            report["soft_limited_pct"] = {}
            _update(job_id, progress=22, pulse_report=report)

            for index, gain in enumerate(gains):
                _update(job_id, current_gain=gain)
                name = f"evm_{gain}x.mp4"
                clip_pct = _encode_pulse_color(
                    job_id, stable, result_dir / name, prepared, fps, gain, adaptive_gain, index, len(gains)
                )
                report["soft_limited_pct"][str(gain)] = clip_pct
                completed.append(gain)
                files.append(name)
                _update(job_id, completed_gains=completed.copy(), files=files.copy(), pulse_report=dict(report))
            prepared = None
        elif options["method"] == "linear" and options["mode"] == "color" and options.get("zero_phase"):
            _update(job_id, active_device="CPU (Zero-Phase)")
            filtered_top = prepare_zero_phase_linear_color(
                stable, job["frame_count"], job["low_hz"], job["high_hz"], fps, options["levels"], options["order"], work
            )
            _update(job_id, progress=18)
            for index, gain in enumerate(gains):
                _update(job_id, current_gain=gain)
                name = f"evm_{gain}x.mp4"
                _encode_zero_phase_linear_color(
                    job_id, stable, result_dir / name, filtered_top, fps, gain, options["levels"], index, len(gains)
                )
                completed.append(gain)
                files.append(name)
                _update(job_id, completed_gains=completed.copy(), files=files.copy())
            filtered_top = None
        else:
            filtered = None
            processor_class, active_dev = _resolve_processor(options)
            _update(job_id, active_device=active_dev)
            for index, gain in enumerate(gains):
                _update(job_id, current_gain=gain)
                processor = processor_class(
                    mode=options["mode"],
                    gain=gain,
                    low=job["low_hz"],
                    high=job["high_hz"],
                    fps=fps,
                    levels=options["levels"],
                    order=options["order"],
                    min_detail=options["min_detail"],
                )
                if options["zero_phase"] and options["method"] == "phase" and filtered is None:
                    filtered = _zero_phase_signals(stable, processor, job["frame_count"], work)
                name = f"evm_{gain}x.mp4"
                _encode_amplified(job_id, stable, result_dir / name, processor, index, len(gains), filtered)
                completed.append(gain)
                files.append(name)
                _update(job_id, completed_gains=completed.copy(), files=files.copy())
            filtered = None

        shutil.rmtree(work, ignore_errors=True)
        _update(job_id, state="completed", progress=100, current_gain=None)
    except Exception as exc:
        try:
            shutil.rmtree(JOBS / job_id / "work", ignore_errors=True)
        except OSError:
            pass
        _update(job_id, state="error", error=str(exc)[-2400:], current_gain=None)


def start_job(job_id: str):
    with _lock:
        job_path(job_id)
        if _jobs[job_id]["state"] != "queued":
            raise ValueError("Video upload is incomplete")
        _jobs[job_id]["state"] = "preparing"
    threading.Thread(target=_run_job, args=(job_id,), name=f"video-job-{job_id[:8]}", daemon=True).start()


def job_mag_config(job_id: str, gain: int | None = None) -> dict:
    """Return a self-contained copy of the magnification settings used for a processed output."""
    with _lock:
        job_path(job_id)
        job = _jobs[job_id]
        settings = dict(job.get("settings") or {})
        gains = list(settings.get("gains") or [])
        chosen_gain = int(gain) if gain is not None else (int(gains[0]) if gains else 10)
        return {
            "source": "video_job",
            "points": [list(pt) for pt in job.get("points", [])],
            "low_hz": float(job.get("low_hz", 0.7)),
            "high_hz": float(job.get("high_hz", 3.0)),
            "gain": chosen_gain,
            "settings": settings,
        }


def magnify_video_sync(source_path: Path, dest_path: Path, mag_config: dict) -> Path:
    """Synchronously magnify a video file using a previously saved Process Video mag_config."""
    if not source_path.is_file():
        raise ValueError("Source video file not found")
    points = mag_config.get("points")
    if not isinstance(points, list) or len(points) != 4:
        points = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    low_hz = float(mag_config.get("low_hz", 0.7))
    high_hz = float(mag_config.get("high_hz", 3.0))
    gain = int(mag_config.get("gain", 10))
    settings = dict(mag_config.get("settings") or {})
    settings["gains"] = [gain]
    settings.setdefault("method", "linear")
    settings.setdefault("mode", "motion")
    settings.setdefault("device", "auto")
    settings.setdefault("rppg_method", "auto")
    settings.setdefault("adaptive_gain", True)
    settings.setdefault("zero_phase", False)
    settings.setdefault("levels", 4)
    settings.setdefault("order", 2)
    settings.setdefault("min_detail", 0)
    settings.setdefault("stabilize", True)
    settings.setdefault("margin", 20)
    settings.setdefault("max_shift", 18)

    # Clamp high_hz safely below source video Nyquist if video FPS differs slightly
    cap = cv2.VideoCapture(str(source_path))
    if cap.isOpened():
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        if math.isfinite(fps) and 1.0 <= fps <= 240.0 and high_hz >= fps / 2.0:
            high_hz = max(low_hz + 0.1, round(fps / 2.0 - 0.1, 3))
            if low_hz >= high_hz:
                low_hz = max(0.1, round(high_hz * 0.25, 3))

    job_id = uuid.uuid4().hex
    job_dir = JOBS / job_id
    src_dir = job_dir / "source"
    src_dir.mkdir(parents=True, exist_ok=False)
    filename = source_path.name
    shutil.copy2(source_path, src_dir / filename)

    job = {
        "id": job_id,
        "state": "preparing",
        "filename": filename,
        "points": points,
        "settings": settings,
        "low_hz": low_hz,
        "high_hz": high_hz,
        "created": time.time(),
        "progress": 0,
        "current_gain": None,
        "completed_gains": [],
        "error": None,
        "files": [],
        "pulse_report": None,
        "active_device": "",
    }
    with _lock:
        _jobs[job_id] = job
    try:
        _run_job(job_id)
        with _lock:
            final_state = _jobs[job_id]["state"]
            final_error = _jobs[job_id].get("error")
        if final_state != "completed":
            raise ValueError(final_error or "Verification video magnification failed")
        out_name = f"evm_{gain}x.mp4"
        result_file = job_dir / "results" / out_name
        if not result_file.is_file():
            raise ValueError("Magnified verification output file was not created")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(result_file, dest_path)
        return dest_path
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)
        with _lock:
            _jobs.pop(job_id, None)
