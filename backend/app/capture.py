import base64
from concurrent.futures import ThreadPoolExecutor
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .evm import Magnifier, demo_frame
from .recording import Recording
from .tachometer import LiveOpticalTachometer

cv2.setNumThreads(min(8, max(2, os.cpu_count() or 4)))

DEFAULT_CONFIG = {
    "method": "linear",
    "mode": "color",
    "gain": 20.0,
    "low": 0.7,
    "high": 3.0,
    "levels": 4,
    "order": 2,
    "min_detail": 0,
    "fps": 30,
    "device": "auto",
    "rppg_method": "auto",
    "adaptive_gain": True,
}

MAX_PREVIEW_SAMPLES = 4
SAMPLE_RATE_WINDOW_S = 10.0
SAMPLE_RATE_MAX_CALLS = 12
CAMERA_CACHE_TTL_S = 30.0
PREVIEW_MAX_WIDTH = 1920

_FFMPEG_CAPS_LOCK = threading.Lock()
_FFMPEG_CAPS: dict | None = None
_CAMERA_CACHE_LOCK = threading.Lock()
_CAMERA_CACHE: dict[str, tuple[float, dict]] = {}
_WARMUP_LOCK = threading.Lock()
_WARMED_KERNELS: set[tuple[str, str, int, str]] = set()
_NVJPEG_READY: bool | None = None


def _nvjpeg_ready() -> bool:
    global _NVJPEG_READY
    if _NVJPEG_READY is None:
        try:
            from . import cuda_kernels as ck

            _NVJPEG_READY = bool(ck.nvjpeg_available())
        except Exception:
            _NVJPEG_READY = False
    return _NVJPEG_READY


def warmup_cuda_kernels(
    pixel_kind: str = "nv12",
    method: str = "linear",
    mode: str = "motion",
    order: int = 2,
) -> None:
    """Compile and cache Triton/CUDA + nvJPEG kernels once per (method, mode, order, pixel_kind)
    on a tiny 64x64 tensor so live streams never stall on frame 1 or build pipe backlogs.
    """
    key = (str(method), str(mode), int(order), str(pixel_kind))
    if key in _WARMED_KERNELS:
        return
    with _WARMUP_LOCK:
        if key in _WARMED_KERNELS:
            return
        try:
            import torch

            if not torch.cuda.is_available():
                return
            if method == "riesz" and mode == "motion":
                from .riesz_cuda import RieszMagnifier

                proc = RieszMagnifier(gain=10.0, low=0.7, high=3.0, levels=4, order=int(order), fps=60.0)
            elif method == "pulse" and mode == "color":
                from .pulse import CudaLivePulseMagnifier

                proc = CudaLivePulseMagnifier(gain=10.0, low=0.7, high=3.0, levels=4, order=int(order), fps=60.0)
            else:
                from .evm_cuda import CudaMagnifier

                proc = CudaMagnifier(mode=mode, gain=10.0, low=0.7, high=3.0, levels=4, order=int(order), fps=60.0)

            if pixel_kind == "nv12":
                dummy = np.zeros(64 * 64 * 3 // 2, dtype=np.uint8)
                proc.process_live_nv12(dummy, 64, 64, need_cpu_frames=False, encode_preview=True)
            else:
                dummy = np.zeros((64, 64, 3), dtype=np.uint8)
                proc.process_live_bgr(dummy, need_cpu_amp=False, encode_preview=True)
            torch.cuda.synchronize()
            _WARMED_KERNELS.add(key)
        except Exception:
            pass


def warmup_default_cuda_async() -> None:
    """Fire-and-forget startup warmup of the primary live GPU pipelines."""

    def _run():
        for args in (
            ("nv12", "linear", "color", 2),
            ("nv12", "linear", "motion", 2),
            ("nv12", "riesz", "motion", 2),
            ("nv12", "pulse", "color", 2),
            ("bgr", "linear", "motion", 2),
            ("bgr", "linear", "color", 2),
        ):
            warmup_cuda_kernels(*args)

    threading.Thread(target=_run, daemon=True).start()


def _probe_nvenc_runtime(ffmpeg_path: str) -> bool:
    """Verify that h264_nvenc actually initializes on an active NVIDIA GPU in this environment."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() in ("", "-1") and "CUDA_VISIBLE_DEVICES" in os.environ:
        return False
    if not os.path.exists("/dev/nvidiactl"):
        return False
    try:
        probe = subprocess.run(
            [
                ffmpeg_path, "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=black:s=160x120:d=0.04",
                "-frames:v", "1", "-c:v", "h264_nvenc", "-f", "null", "-",
            ],
            capture_output=True,
            timeout=5,
        )
        return probe.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def ffmpeg_capabilities() -> dict:
    """Locate the best ffmpeg executable, preferring one with working NVIDIA NVDEC/NVENC support."""
    global _FFMPEG_CAPS
    with _FFMPEG_CAPS_LOCK:
        if _FFMPEG_CAPS is not None:
            return dict(_FFMPEG_CAPS)

        candidates = []
        for path in ("/usr/bin/ffmpeg", shutil.which("ffmpeg"), "/usr/local/bin/ffmpeg"):
            if path and os.path.isfile(path) and os.access(path, os.X_OK) and path not in candidates:
                candidates.append(path)

        best = {
            "path": candidates[0] if candidates else None,
            "h264_cuvid": False,
            "h264_nvenc": False,
        }
        for path in candidates:
            try:
                dec = subprocess.run(
                    [path, "-hide_banner", "-decoders"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                enc = subprocess.run(
                    [path, "-hide_banner", "-encoders"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                has_cuvid = dec.returncode == 0 and "h264_cuvid" in dec.stdout
                has_nvenc = (
                    enc.returncode == 0
                    and "h264_nvenc" in enc.stdout
                    and _probe_nvenc_runtime(path)
                )
                if has_cuvid:
                    best = {"path": path, "h264_cuvid": True, "h264_nvenc": has_nvenc}
                    break
                if has_nvenc and not best["h264_nvenc"]:
                    best = {"path": path, "h264_cuvid": False, "h264_nvenc": True}
            except (OSError, subprocess.SubprocessError):
                continue

        _FFMPEG_CAPS = best
        return dict(_FFMPEG_CAPS)


class RevisionConflictError(ValueError):
    """Raised when an update targets a stale settings revision."""


class RateLimitError(ValueError):
    """Raised when a rate-limited endpoint is called too frequently."""


def validate_roi(roi, name: str) -> list[float] | None:
    if roi is None:
        return None
    if not isinstance(roi, (list, tuple)) or len(roi) != 4:
        raise ValueError(f"{name} ROI must be [x, y, w, h]")
    try:
        x, y, w, h = [float(v) for v in roi]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} ROI must contain finite numbers") from exc
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        raise ValueError(f"{name} ROI must contain finite numbers")
    if x < 0 or y < 0 or w < 0.02 or h < 0.02 or x + w > 1.001 or y + h > 1.001:
        raise ValueError(f"{name} ROI must lie inside [0, 1] with width and height >= 0.02")
    w = min(w, 1.0 - x)
    h = min(h, 1.0 - y)
    return [round(x, 4), round(y, 4), round(w, 4), round(h, 4)]


def command(args, timeout=8):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(str(exc)) from exc


def devices():
    result = command(["adb", "devices", "-l"])
    if result.returncode:
        raise ValueError(result.stderr.strip())
    found = []
    for line in result.stdout.splitlines()[1:]:
        fields = line.split()
        if len(fields) >= 2 and "usb:" in line:
            model = next((item[6:] for item in fields if item.startswith("model:")), fields[0])
            found.append({"serial": fields[0], "state": fields[1], "name": model.replace("_", " ")})
    return found


def loopbacks():
    return [{"path": f"/dev/{node.name}", "name": (node / "name").read_text().strip()}
            for node in sorted(Path("/sys/class/video4linux").glob("video*"))
            if "/virtual/" in str(node.resolve())]


def parse_camera_list(raw: str) -> list[dict]:
    """Parse `scrcpy --list-camera-sizes` output including high-speed capture profiles."""
    found = []
    sizes: dict[str, list[str]] = {}
    high_speed: dict[str, dict[str, list[int]]] = {}
    current: str | None = None
    in_high_speed = False

    for line in raw.splitlines():
        modern = re.search(r"--camera-id=([^\s]+)\s+\((.*)\)", line)
        if modern:
            cam_id, desc = modern[1], modern[2]
            found.append({"id": cam_id, "description": desc})
            current = cam_id
            in_high_speed = False
            sizes[current] = []
            high_speed[current] = {}
            continue
        if current is None:
            match = re.match(r"\s*-\s+['\"]?([^\s'\"]+)['\"]?\s+\((.*)\)", line)
            if match:
                found.append({"id": match[1], "description": match[2]})
            continue
        if "High speed capture" in line:
            in_high_speed = True
            continue
        if in_high_speed:
            hs = re.match(r"\s*-\s+(\d+x\d+)\s+\(fps=\{([^}]+)\}\)\s*$", line)
            if hs:
                hs_size = hs.group(1)
                hs_rates = sorted({int(v) for v in re.findall(r"\d+", hs.group(2))})
                high_speed[current][hs_size] = hs_rates
                if hs_size not in sizes[current]:
                    sizes[current].append(hs_size)
        else:
            size = re.match(r"\s*-\s+(\d+x\d+)\s*$", line)
            if size:
                sizes[current].append(size.group(1))

    for camera in found:
        cam_id = camera["id"]
        camera["sizes"] = sizes.get(cam_id, [])
        rates = re.search(r"fps=\{([^}]+)\}", camera["description"])
        normal_fps = sorted({int(value) for value in re.findall(r"\d+", rates.group(1))}) if rates else []
        hs_map = high_speed.get(cam_id, {})
        camera["normal_fps"] = normal_fps
        camera["high_speed"] = hs_map
        effective_fps = set(normal_fps)
        if any(any(rate >= 60 for rate in hs_rates) for hs_rates in hs_map.values()):
            effective_fps.add(60)
        camera["fps"] = sorted(effective_fps)
    return found


def cameras(serial, use_cache: bool = False):
    if use_cache:
        with _CAMERA_CACHE_LOCK:
            cached = _CAMERA_CACHE.get(serial)
            if cached and (time.monotonic() - cached[0]) < CAMERA_CACHE_TTL_S:
                return cached[1]
    if serial not in [d["serial"] for d in devices() if d["state"] == "device"]:
        raise ValueError("Connect and authorize this USB phone first")
    result = command(["scrcpy", "-s", serial, "--list-camera-sizes"], timeout=15)
    raw = result.stdout + result.stderr
    if result.returncode:
        raise ValueError(raw.strip()[-1800:])
    found = parse_camera_list(raw)
    payload = {"cameras": found, "details": raw}
    with _CAMERA_CACHE_LOCK:
        _CAMERA_CACHE[serial] = (time.monotonic(), payload)
    return payload


def resolve_camera_capture_mode(
    serial: str,
    camera_id: str | None,
    camera_size: str,
    target_fps: int,
) -> tuple[bool, int, int | None]:
    """Determine (use_high_speed, sensor_fps, max_fps) for the requested phone camera stream.

    Many Android phones cap standard Camera2 mode at 30 FPS and only allow 60+ FPS via
    CameraConstrainedHighSpeedCaptureSession (`--camera-high-speed --camera-fps=120 --max-fps=60`).
    """
    if target_fps <= 30:
        return False, target_fps, None
    try:
        info = cameras(serial, use_cache=True)
    except ValueError:
        return False, target_fps, None

    cam_list = info.get("cameras", [])
    selected = None
    if camera_id:
        selected = next((c for c in cam_list if c["id"] == str(camera_id)), None)
    if selected is None:
        selected = next((c for c in cam_list if "back" in c.get("description", "").lower()), None)
    if selected is None and cam_list:
        selected = cam_list[0]
    if selected is None:
        return False, target_fps, None

    normal_fps = selected.get("normal_fps", [])
    if target_fps in normal_fps:
        return False, target_fps, None

    hs_map: dict[str, list[int]] = selected.get("high_speed", {})
    hs_rates = hs_map.get(camera_size, [])
    eligible = [rate for rate in sorted(hs_rates) if rate >= target_fps]
    if eligible:
        sensor_fps = eligible[0]
        max_fps = target_fps if sensor_fps > target_fps else None
        return True, sensor_fps, max_fps

    if normal_fps:
        supported_sizes = [
            sz for sz, rates in hs_map.items() if any(r >= target_fps for r in rates)
        ]
        # Order largest resolution first for clarity
        supported_sizes.sort(
            key=lambda s: tuple(int(p) for p in s.split("x")),
            reverse=True,
        )
        if supported_sizes:
            raise ValueError(
                f"Camera {selected['id']} does not support {target_fps} FPS at {camera_size}. "
                f"Use {' or '.join(supported_sizes)} for {target_fps} FPS (high-speed mode), "
                f"or set Capture FPS to {max(normal_fps)}."
            )
        raise ValueError(
            f"Camera {selected['id']} only supports up to {max(normal_fps)} FPS (no high-speed mode available)."
        )
    return False, target_fps, None


def _read_exact(stream, buf: bytearray) -> bool:
    """Read exactly len(buf) bytes from a binary stream using readinto() with zero extra copies."""
    view = memoryview(buf)
    total = len(buf)
    received = 0
    while received < total:
        n = stream.readinto(view[received:])
        if not n:
            return False
        received += n
    return True


def _encode_jpeg_cpu(image: np.ndarray, quality: int = 85) -> bytes | None:
    h, w = image.shape[:2]
    if w > PREVIEW_MAX_WIDTH:
        new_h = max(2, int(round(h * (PREVIEW_MAX_WIDTH / float(w)))) & ~1)
        image = cv2.resize(image, (PREVIEW_MAX_WIDTH, new_h), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return jpeg.tobytes() if ok else None


class Session:
    def __init__(self):
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.worker = None
        self.processes = []
        self.logs = deque(maxlen=20)
        self.frames = {"original": None, "amplified": None}
        self._frame_version = 0
        self._stream_waiters: set[tuple] = set()
        self.sample_buffer: deque = deque(maxlen=12)
        self._sample_call_times: deque = deque(maxlen=SAMPLE_RATE_MAX_CALLS * 2)
        self.config = dict(DEFAULT_CONFIG)
        self.revision = 0
        self.filter_revision = 0
        self.change_log: deque = deque(maxlen=30)
        self.rois: dict[str, list[float] | None] = {"target": None, "reference": None, "white_marker": None}
        self.tachometer = LiveOpticalTachometer()
        self.state, self.error, self.source = "idle", None, None
        self.fps, self.count, self.clipping = 0.0, 0, 0.0
        self.recording = None
        self.recording_stopping = False
        self.last_recording = None
        self.device = "cpu"
        self.device_message = ""
        self.processing_ms = 0.0
        self.preview_ms = 0.0
        self.camera_size = "1280x720"
        self.camera_torch = False
        self.pulse: dict | None = None
        self._frame_listener = None
        self._sweep_status_provider = None

    def register_stream_waiter(self, loop, event) -> None:
        with self.lock:
            self._stream_waiters.add((loop, event))

    def unregister_stream_waiter(self, loop, event) -> None:
        with self.lock:
            self._stream_waiters.discard((loop, event))

    def _notify_stream_waiters_locked(self) -> None:
        for loop, event in list(self._stream_waiters):
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:
                self._stream_waiters.discard((loop, event))

    def set_frame_listener(self, listener):
        with self.lock:
            self._frame_listener = listener

    def set_sweep_status_provider(self, provider):
        with self.lock:
            self._sweep_status_provider = provider

    def _warnings_locked(self) -> list[str]:
        warnings = []
        if self.state == "running" and self.count > 90 and self.fps < self.config["fps"] * 0.9:
            warnings.append(
                f"Frame delivery ({self.fps:.1f} FPS) is below configured {self.config['fps']} FPS; frequency accuracy may degrade."
            )
        if self.clipping * 100 > 1.0:
            warnings.append(f"Amplified output is clipping ({self.clipping * 100:.1f}%). Reduce gain.")
        if self.recording is not None and self.recording.dropped > 0:
            warnings.append(f"Recording has dropped {self.recording.dropped} frame(s).")
        if self.device_message:
            warnings.append(self.device_message)
        if self.pulse and self.pulse.get("status") in ("weak", "unreliable"):
            warnings.append(
                f"Live pulse signal is {self.pulse['status']} (quality {int(round(self.pulse.get('quality', 0) * 100))}%)."
            )
        return warnings

    def status(self):
        with self.lock:
            sweep_status = self._sweep_status_provider() if self._sweep_status_provider else None
            return {
                "state": self.state,
                "error": self.error,
                "source": self.source,
                "fps": round(self.fps, 1),
                "frames": self.count,
                "clipping": round(self.clipping * 100, 2),
                "config": dict(self.config),
                "revision": self.revision,
                "filter_revision": self.filter_revision,
                "warnings": self._warnings_locked(),
                "rois": {k: (list(v) if v is not None else None) for k, v in self.rois.items()},
                "change_log": list(self.change_log),
                "sweep": sweep_status,
                "pulse": dict(self.pulse) if self.pulse is not None else None,
                "rpm_tach": self.tachometer.snapshot(),
                "device": self.device,
                "device_message": self.device_message,
                "recording": self.recording is not None,
                "recording_mode": self.recording.mode if self.recording is not None else None,
                "last_recording": self.last_recording,
                "processing_ms": round(self.processing_ms, 1),
                "preview_ms": round(self.preview_ms, 1),
                "logs": list(self.logs),
                "timing": "local frame arrival; not sensor timestamps",
            }

    def configure(self, values, expected_revision: int | None = None, actor: str = "user", reason: str = ""):
        with self.lock:
            if expected_revision is not None and expected_revision != self.revision:
                raise RevisionConflictError(
                    f"Stale settings revision: expected {expected_revision}, current is {self.revision}"
                )
            merged = {**DEFAULT_CONFIG, **self.config, **values}
            if merged.get("method") not in ("linear", "riesz", "pulse"):
                raise ValueError("Method must be 'linear', 'riesz', or 'pulse'")
            if merged.get("method") == "riesz" and merged.get("mode") != "motion":
                raise ValueError("Riesz phase processing requires motion mode")
            if merged.get("method") == "pulse" and merged.get("mode") != "color":
                raise ValueError("Pulse-guided magnification requires color mode")
            if merged.get("rppg_method") not in ("auto", "pos", "chrom"):
                raise ValueError("rppg_method must be 'auto', 'pos', or 'chrom'")
            if merged.get("device") not in ("auto", "cpu", "cuda"):
                raise ValueError("Device must be 'auto', 'cpu', or 'cuda'")
            if merged.get("fps") not in (15, 20, 24, 30, 60):
                raise ValueError("FPS must be one of 15, 20, 24, 30, 60")
            Magnifier(**{
                key: value
                for key, value in merged.items()
                if key not in ("device", "method", "rppg_method", "adaptive_gain")
            })
            if self.state in ("starting", "running") and merged["fps"] != self.config["fps"]:
                raise ValueError("Stop capture before changing FPS")
            old_config = dict(self.config)
            if any(merged.get(key) != self.config.get(key)
                   for key in ("mode", "low", "high", "fps", "levels", "order", "device", "method", "rppg_method")):
                self.filter_revision += 1
            if merged.get("method") != "pulse":
                self.pulse = None
            self.config = dict(merged)
            self.revision += 1
            diff = {k: {"from": old_config.get(k), "to": merged.get(k)}
                    for k in merged if old_config.get(k) != merged.get(k)}
            if diff or actor != "user":
                self.change_log.append({
                    "timestamp": round(time.time(), 2),
                    "actor": actor,
                    "reason": (reason or "").strip()[:240],
                    "revision": self.revision,
                    "changes": diff,
                })
        return self.status()

    def reset_settings(self, actor: str = "user", reason: str = "Reset settings to defaults"):
        with self.lock:
            target = dict(DEFAULT_CONFIG)
            if self.state in ("starting", "running"):
                target["fps"] = self.config["fps"]
        return self.configure(target, actor=actor, reason=reason)

    def set_rois(
        self,
        target=None,
        reference=None,
        white_marker=None,
        clear_target: bool = False,
        clear_reference: bool = False,
        clear_white_marker: bool = False,
    ):
        validated_target = None if clear_target else validate_roi(target, "Target")
        validated_ref = None if clear_reference else validate_roi(reference, "Reference")
        validated_wm = None if clear_white_marker else validate_roi(white_marker, "White Marker")
        with self.lock:
            if clear_target or target is not None:
                self.rois["target"] = validated_target
            if clear_reference or reference is not None:
                self.rois["reference"] = validated_ref
            if clear_white_marker or white_marker is not None:
                self.rois["white_marker"] = validated_wm
                self.tachometer.reset()
        return self.status()

    def get_preview_samples(self, kind: str = "amplified", count: int = 3, enforce_rate_limit: bool = True) -> dict:
        if kind not in ("original", "amplified"):
            raise ValueError("Sample kind must be 'original' or 'amplified'")
        if not isinstance(count, int) or not (1 <= count <= MAX_PREVIEW_SAMPLES):
            raise ValueError(f"Sample count must be between 1 and {MAX_PREVIEW_SAMPLES}")
        now = time.monotonic()
        with self.lock:
            if enforce_rate_limit:
                while self._sample_call_times and now - self._sample_call_times[0] > SAMPLE_RATE_WINDOW_S:
                    self._sample_call_times.popleft()
                if len(self._sample_call_times) >= SAMPLE_RATE_MAX_CALLS:
                    raise RateLimitError("Too many preview sample requests; wait a moment and retry")
                self._sample_call_times.append(now)
            if self.state != "running" or not self.sample_buffer:
                raise ValueError("Capture is not running or no frames are available yet")
            buffered = list(self.sample_buffer)
            revision = self.revision
            config = dict(self.config)
            fps = round(self.fps, 1)
            clipping = round(self.clipping * 100, 2)
            warnings = self._warnings_locked()

        if len(buffered) <= count:
            chosen = buffered
        else:
            indices = np.linspace(0, len(buffered) - 1, count, dtype=int)
            chosen = [buffered[int(i)] for i in indices]

        samples = []
        for ts, orig, amp in chosen:
            item = orig if kind == "original" else amp
            if isinstance(item, (bytes, bytearray)):
                img = cv2.imdecode(np.frombuffer(item, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
            else:
                img = item
            h, w = img.shape[:2]
            if w > 640:
                scale = 640.0 / w
                img = cv2.resize(img, (640, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
                h, w = img.shape[:2]
            ok, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                continue
            samples.append({
                "timestamp_s": round(ts, 4),
                "width": w,
                "height": h,
                "jpeg_base64": base64.b64encode(jpeg.tobytes()).decode("ascii"),
            })
        return {
            "kind": kind,
            "count": len(samples),
            "revision": revision,
            "config": config,
            "fps": fps,
            "clipping": clipping,
            "warnings": warnings,
            "samples": samples,
        }

    def start(self, source, serial=None, camera_id=None, sink=None, camera_size="1280x720", camera_torch=False):
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise ValueError("Stop the current capture first")
            if source == "phone":
                for executable in ("adb", "scrcpy"):
                    if not shutil.which(executable):
                        raise ValueError(f"Missing {executable}")
                if not ffmpeg_capabilities()["path"]:
                    raise ValueError("Missing ffmpeg")
                if serial not in [d["serial"] for d in devices() if d["state"] == "device"]:
                    raise ValueError("No authorized USB phone. Connect it and accept USB debugging.")
            if not re.fullmatch(r"\d{2,4}x\d{2,4}", camera_size):
                raise ValueError("Invalid camera size")
            width, height = map(int, camera_size.split("x"))
            if not (64 <= width <= 4096 and 64 <= height <= 4096):
                raise ValueError("Camera size must be between 64 and 4096 pixels per side")
            if source == "phone":
                # Validate high-speed / FPS compatibility eagerly so invalid combos return 400 immediately
                resolve_camera_capture_mode(serial, camera_id, camera_size, int(self.config["fps"]))
            self.camera_size = camera_size
            self.camera_torch = camera_torch
            self.stop_event.clear()
            self.state, self.error, self.source = "starting", None, source
            self.frames = {"original": None, "amplified": None}
            self.sample_buffer.clear()
            self.count, self.fps = 0, 0.0
            self.logs.clear()
            self.worker = threading.Thread(target=self._run, args=(source, serial, camera_id, sink), daemon=True)
            self.worker.start()
        return self.status()

    def start_recording(self, mode: str = "original"):
        with self.lock:
            if self.state != "running":
                raise ValueError("Start camera capture before recording")
            if self.recording is not None or self.recording_stopping:
                raise ValueError("A recording is already in progress")
            self.last_recording = None
            self.recording = Recording(
                self.config["fps"],
                mode=mode,
                live_config=dict(self.config),
                rois=dict(self.rois),
            )
        return self.status()

    def stop_recording(self):
        with self.lock:
            recording = self.recording
            if recording is None:
                raise ValueError("No recording is in progress")
            self.recording = None
            self.recording_stopping = True
        try:
            result = recording.stop()
            with self.lock:
                self.last_recording = result
            return result
        finally:
            with self.lock:
                self.recording_stopping = False

    def _spawn(self, args):
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        with self.lock:
            self.processes.append(process)
        threading.Thread(target=self._log, args=(process.stderr,), daemon=True).start()
        return process

    def _log(self, stream):
        for line in iter(stream.readline, b""):
            with self.lock:
                self.logs.append(line.decode(errors="replace").strip())
        stream.close()

    def _can_use_cuda_nvdec(self) -> bool:
        if self.config.get("device", "auto") == "cpu":
            return False
        if not ffmpeg_capabilities()["h264_cuvid"]:
            return False
        try:
            import torch
            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def _phone_frames(self, serial, camera_id, sink):
        with tempfile.TemporaryDirectory(prefix="video-mag-camera-") as temporary:
            fifo = str(Path(temporary) / "camera.mkv")
            os.mkfifo(fifo)
            yield from self._phone_fifo_frames(serial, camera_id, fifo)

    def _phone_fifo_frames(self, serial, camera_id, fifo):
        target_fps = int(self.config["fps"])
        width, height = map(int, self.camera_size.split("x"))
        use_hs, sensor_fps, max_fps = resolve_camera_capture_mode(
            serial, camera_id, self.camera_size, target_fps
        )
        pixels_per_sec = width * height * target_fps
        if pixels_per_sec > 1920 * 1080 * 45:
            bitrate = "28M"
        elif pixels_per_sec > 1280 * 720 * 35:
            bitrate = "24M"
        else:
            bitrate = "20M"

        args = [
            "scrcpy", "-s", serial,
            "--video-source=camera",
            "--no-audio", "--no-control", "--no-window",
            "--capture-orientation=0",
            f"--camera-size={self.camera_size}",
            f"--camera-fps={sensor_fps}",
            "--video-codec=h264",
            f"--video-bit-rate={bitrate}",
            "--video-codec-options=i-frame-interval=1",
            f"--record={fifo}", "--record-format=mkv",
        ]
        if use_hs:
            args.append("--camera-high-speed")
        if max_fps is not None:
            args.append(f"--max-fps={max_fps}")
        args.append(f"--camera-id={camera_id}" if camera_id else "--camera-facing=back")
        if self.camera_torch:
            args.append("--camera-torch")

        producer = self._spawn(args)
        threading.Thread(target=self._log, args=(producer.stdout,), daemon=True).start()

        ff_caps = ffmpeg_capabilities()
        ffmpeg_bin = ff_caps["path"] or "ffmpeg"
        use_nvdec = self._can_use_cuda_nvdec() and (width % 2 == 0 and height % 2 == 0)

        if use_nvdec:
            ff_args = [
                ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                "-fflags", "nobuffer", "-flags", "low_delay",
                "-probesize", "131072", "-analyzeduration", "200000",
                "-c:v", "h264_cuvid",
                "-i", fifo,
                "-an", "-fps_mode", "passthrough",
                "-pix_fmt", "nv12", "-f", "rawvideo", "pipe:1",
            ]
            frame_bytes = width * height * 3 // 2
            pixel_kind = "nv12"
        else:
            dec_threads = str(min(6, max(2, (os.cpu_count() or 4) // 2)))
            ff_args = [
                ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                "-fflags", "nobuffer", "-flags", "low_delay",
                "-probesize", "131072", "-analyzeduration", "200000",
                "-threads", dec_threads,
                "-i", fifo,
                "-an", "-fps_mode", "passthrough",
                "-threads", dec_threads, "-filter_threads", dec_threads,
                "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
            ]
            frame_bytes = width * height * 3
            pixel_kind = "bgr"

        reader = self._spawn(ff_args)

        # Dedicated background reader thread overlaps NVDEC/pipe I/O with GPU processing
        cond = threading.Condition()
        latest_item: list = [None]
        reader_eof = [False]

        def pump_frames():
            slots = [bytearray(frame_bytes), bytearray(frame_bytes)]
            slot_idx = 0
            try:
                while not self.stop_event.is_set():
                    buf = slots[slot_idx]
                    if not _read_exact(reader.stdout, buf):
                        break
                    arr = (
                        np.frombuffer(buf, dtype=np.uint8).copy()
                        if pixel_kind == "nv12"
                        else np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3).copy()
                    )
                    slot_idx ^= 1
                    with cond:
                        latest_item[0] = (pixel_kind, arr, width, height)
                        cond.notify()
            except (OSError, ValueError):
                pass
            finally:
                with cond:
                    reader_eof[0] = True
                    cond.notify_all()

        pump = threading.Thread(target=pump_frames, daemon=True)
        pump.start()

        last_frame = time.monotonic()
        try:
            while not self.stop_event.is_set():
                with cond:
                    if latest_item[0] is None and not reader_eof[0]:
                        cond.wait(timeout=0.2)
                    item = latest_item[0]
                    latest_item[0] = None
                    eof = reader_eof[0]

                if item is not None:
                    last_frame = time.monotonic()
                    yield item
                    continue

                if self.stop_event.is_set():
                    break
                if eof or producer.poll() is not None or reader.poll() is not None:
                    raise ValueError("Camera stream ended. Check USB connection and capture log.")
                if time.monotonic() - last_frame > 8.0:
                    raise ValueError("Camera stopped delivering frames")
        finally:
            self._cleanup()
            pump.join(timeout=2)

    def _demo_frames(self):
        fps = max(1.0, float(self.config.get("fps", 30.0)))
        step_s = 1.0 / fps
        next_deadline = None
        index = 0
        while not self.stop_event.is_set():
            frame = demo_frame(index / fps)
            yield ("bgr", frame, frame.shape[1], frame.shape[0])
            index += 1
            now_t = time.monotonic()
            if next_deadline is None:
                next_deadline = now_t + step_s
            else:
                next_deadline += step_s
                if now_t - next_deadline > 0.15:
                    next_deadline = now_t + step_s
            self.stop_event.wait(max(0.0, next_deadline - now_t))

    def _build_processor(self, config: dict, target_roi: list[float] | None):
        choice = config.get("device", "auto")
        method = config.get("method", "linear")
        rppg_method = config.get("rppg_method", "auto")
        adaptive_gain = bool(config.get("adaptive_gain", True))
        proc_kwargs = {
            k: v for k, v in config.items() if k not in ("device", "method", "rppg_method", "adaptive_gain")
        }
        self.device_message = ""
        if choice != "cpu":
            try:
                if method == "riesz" and proc_kwargs["mode"] == "motion":
                    from .riesz_cuda import RieszMagnifier

                    processor = RieszMagnifier(**proc_kwargs)
                elif method == "pulse" and proc_kwargs["mode"] == "color":
                    from .pulse import CudaLivePulseMagnifier

                    processor = CudaLivePulseMagnifier(
                        **proc_kwargs,
                        rppg_method=rppg_method,
                        adaptive_gain=adaptive_gain,
                        target_roi=target_roi,
                    )
                else:
                    from .evm_cuda import CudaMagnifier

                    processor = CudaMagnifier(**proc_kwargs)
                self.device = "cuda"
                return processor
            except (ImportError, RuntimeError, ValueError) as exc:
                if choice == "cuda":
                    raise ValueError(f"CUDA initialization failed: {exc}") from exc
                self.device_message = f"CUDA unavailable, using CPU: {exc}"
        if method == "riesz" and proc_kwargs["mode"] == "motion":
            raise ValueError("Riesz phase processing requires CUDA")
        if method == "pulse" and proc_kwargs["mode"] == "color":
            from .pulse import LivePulseMagnifier

            processor = LivePulseMagnifier(
                **proc_kwargs,
                rppg_method=rppg_method,
                adaptive_gain=adaptive_gain,
                target_roi=target_roi,
            )
        else:
            processor = Magnifier(**proc_kwargs)
        self.device = "cpu"
        return processor

    def _run(self, source, serial, camera_id, sink):
        preview_pool = ThreadPoolExecutor(max_workers=2)
        try:
            previous = None
            preview_queue = deque(maxlen=1)
            preview_event = threading.Event()
            preview_done = threading.Event()

            def encode_preview():
                while not preview_done.is_set():
                    if not preview_event.wait(0.2):
                        continue
                    preview_event.clear()
                    with self.lock:
                        pair = preview_queue.pop() if preview_queue else None
                    if pair is None:
                        continue
                    started = time.monotonic()
                    f_orig = preview_pool.submit(_encode_jpeg_cpu, pair[0][1], 85)
                    f_amp = preview_pool.submit(_encode_jpeg_cpu, pair[1][1], 85)
                    j_orig = f_orig.result()
                    j_amp = f_amp.result()
                    if j_orig is not None and j_amp is not None:
                        with self.lock:
                            self.frames = {"original": j_orig, "amplified": j_amp}
                            self._frame_version += 1
                            self.preview_ms = (time.monotonic() - started) * 1000.0
                            self._notify_stream_waiters_locked()

            preview_worker = threading.Thread(target=encode_preview, daemon=True)
            preview_worker.start()

            with self.lock:
                init_config = dict(self.config)
                init_revision = self.filter_revision
                init_target_roi = list(self.rois["target"]) if self.rois.get("target") is not None else None

            pixel_hint = "bgr" if source == "demo" else ("nv12" if self._can_use_cuda_nvdec() else "bgr")
            processor = self._build_processor(init_config, init_target_roi)
            if self.device == "cuda":
                warmup_cuda_kernels(
                    pixel_kind=pixel_hint,
                    method=init_config.get("method", "linear"),
                    mode=init_config.get("mode", "color"),
                    order=int(init_config.get("order", 2)),
                )
            revision = init_revision
            skip_fps_sample = True

            times = deque(maxlen=max(60, int(init_config.get("fps", 30) * 1.5)))
            frames = self._demo_frames() if source == "demo" else self._phone_frames(serial, camera_id, sink)
            last_sample_time = 0.0

            for packet in frames:
                if self.stop_event.is_set():
                    break
                pixel_kind, payload, f_w, f_h = packet
                now = time.monotonic()
                with self.lock:
                    config = dict(self.config)
                    current_revision = self.filter_revision
                    settings_revision = self.revision
                    target_roi = list(self.rois["target"]) if self.rois.get("target") is not None else None
                    white_marker_roi = (
                        list(self.rois["white_marker"]) if self.rois.get("white_marker") is not None else None
                    )
                    listener = self._frame_listener
                    recording_active = self.recording is not None
                    sample_count = len(self.sample_buffer)

                if revision != current_revision or (previous is not None and self.count > 2 and now - previous > 0.60):
                    processor = self._build_processor(config, target_roi)
                    if self.device == "cuda":
                        warmup_cuda_kernels(
                            pixel_kind=pixel_kind,
                            method=config.get("method", "linear"),
                            mode=config.get("mode", "color"),
                            order=int(config.get("order", 2)),
                        )
                    revision = current_revision
                    skip_fps_sample = True
                    times = deque(maxlen=max(60, int(config.get("fps", 30) * 1.5)))
                else:
                    processor.gain = config["gain"]
                    processor.min_detail = config.get("min_detail", 0)
                    if hasattr(processor, "set_target_roi"):
                        processor.set_target_roi(target_roi)
                    if hasattr(processor, "adaptive_gain"):
                        processor.adaptive_gain = bool(config.get("adaptive_gain", True))

                previous = now
                need_sample_snapshot = (sample_count < 6) or ((now - last_sample_time) >= 0.15)
                can_gpu_sample_jpeg = (
                    self.device == "cuda"
                    and _nvjpeg_ready()
                    and (
                        (pixel_kind == "nv12" and hasattr(processor, "process_live_nv12"))
                        or (pixel_kind == "bgr" and hasattr(processor, "process_live_bgr"))
                    )
                )
                need_cpu_frames = (
                    recording_active
                    or listener is not None
                    or (need_sample_snapshot and not can_gpu_sample_jpeg)
                )

                processing_start = time.monotonic()
                orig_bgr = None
                amp_bgr = None
                orig_jpeg = None
                amp_jpeg = None
                gpu_preview_ms = None

                if self.device == "cuda" and pixel_kind == "nv12" and hasattr(processor, "process_live_nv12"):
                    res = processor.process_live_nv12(
                        payload,
                        f_h,
                        f_w,
                        need_cpu_frames=need_cpu_frames,
                        encode_preview=True,
                        jpeg_quality=85,
                    )
                    orig_bgr = res["orig_bgr"]
                    amp_bgr = res["amp_bgr"]
                    orig_jpeg = res["orig_jpeg"]
                    amp_jpeg = res["amp_jpeg"]
                    gpu_preview_ms = res.get("preview_ms", 0.0)
                elif self.device == "cuda" and pixel_kind == "bgr" and hasattr(processor, "process_live_bgr"):
                    res = processor.process_live_bgr(
                        payload,
                        need_cpu_amp=need_cpu_frames,
                        encode_preview=True,
                        jpeg_quality=85,
                    )
                    orig_bgr = res["orig_bgr"]
                    amp_bgr = res["amp_bgr"]
                    orig_jpeg = res["orig_jpeg"]
                    amp_jpeg = res["amp_jpeg"]
                    gpu_preview_ms = res.get("preview_ms", 0.0)
                else:
                    if pixel_kind == "nv12":
                        orig_bgr = cv2.cvtColor(payload.reshape(f_h * 3 // 2, f_w), cv2.COLOR_YUV2BGR_NV12)
                    else:
                        orig_bgr = payload
                    amp_bgr = processor.process(orig_bgr)

                total_ms = (time.monotonic() - processing_start) * 1000.0
                processing_ms = max(0.0, total_ms - (gpu_preview_ms or 0.0))

                if white_marker_roi is not None:
                    if pixel_kind == "nv12":
                        y_plane = payload[: f_h * f_w].reshape(f_h, f_w)
                        self.tachometer.update_nv12_y(y_plane, now, white_marker_roi, config.get("fps", 30.0))
                    else:
                        tach_bgr = payload if orig_bgr is None else orig_bgr
                        self.tachometer.update(tach_bgr, now, white_marker_roi, config.get("fps", 30.0))
                elif white_marker_roi is None and self.tachometer.snapshot().get("active"):
                    self.tachometer.reset()

                clipping = processor.clipped
                pulse_snapshot = dict(processor.pulse_status) if hasattr(processor, "pulse_status") else None
                if listener is not None and orig_bgr is not None and amp_bgr is not None:
                    try:
                        listener(now, orig_bgr, amp_bgr, clipping, config, settings_revision)
                    except Exception:
                        pass

                now_done = time.monotonic()
                if skip_fps_sample:
                    skip_fps_sample = False
                    times.clear()
                else:
                    times.append(now_done)
                with self.lock:
                    if self.recording is not None and orig_bgr is not None and amp_bgr is not None:
                        self.recording.put(orig_bgr, amp_bgr, now)
                    if need_sample_snapshot:
                        if orig_jpeg is not None and amp_jpeg is not None:
                            self.sample_buffer.append((now, orig_jpeg, amp_jpeg))
                            last_sample_time = now
                        elif orig_bgr is not None and amp_bgr is not None:
                            self.sample_buffer.append((now, orig_bgr, amp_bgr))
                            last_sample_time = now
                    if orig_jpeg is not None and amp_jpeg is not None:
                        self.frames = {"original": orig_jpeg, "amplified": amp_jpeg}
                        self._frame_version += 1
                        self.preview_ms = gpu_preview_ms or 0.0
                        self._notify_stream_waiters_locked()
                    elif orig_bgr is not None and amp_bgr is not None:
                        preview_queue.append((("original", orig_bgr), ("amplified", amp_bgr)))
                        preview_event.set()
                    self.state = "running"
                    self.count += 1
                    self.clipping = clipping
                    self.pulse = pulse_snapshot
                    self.processing_ms = processing_ms
                    if len(times) >= 6:
                        elapsed = times[-1] - times[0]
                        if elapsed >= 0.15:
                            self.fps = (len(times) - 1) / elapsed
        except Exception as exc:
            with self.lock:
                self.state, self.error = "error", str(exc)
                self._notify_stream_waiters_locked()
        finally:
            with self.lock:
                recording_active = self.recording is not None
            if recording_active:
                try:
                    self.stop_recording()
                except ValueError as exc:
                    with self.lock:
                        self.error = f"Recording failed: {exc}"
            preview_done.set()
            preview_event.set()
            preview_worker.join(timeout=3)
            preview_pool.shutdown(wait=False)
            self._cleanup()
            with self.lock:
                if self.state != "error":
                    self.state = "idle"
                self._notify_stream_waiters_locked()

    def _cleanup(self):
        with self.lock:
            processes, self.processes = self.processes, []
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
            if process.stdout:
                try:
                    process.stdout.close()
                except OSError:
                    pass

    def stop(self):
        with self.lock:
            if self.recording is not None or self.recording_stopping:
                raise ValueError("Stop recording before stopping capture")
        self.stop_event.set()
        worker = self.worker
        if worker:
            worker.join(timeout=12)
            if worker.is_alive():
                raise ValueError("Capture is still stopping; try again shortly")
        return self.status()
