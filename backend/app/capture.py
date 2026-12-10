import base64
import math
import os
import re
import select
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

cv2.setNumThreads(2)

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


def cameras(serial):
    if serial not in [d["serial"] for d in devices() if d["state"] == "device"]:
        raise ValueError("Connect and authorize this USB phone first")
    result = command(["scrcpy", "-s", serial, "--list-camera-sizes"], timeout=15)
    raw = result.stdout + result.stderr
    if result.returncode:
        raise ValueError(raw.strip()[-1800:])
    found = []
    for line in raw.splitlines():
        modern = re.search(r"--camera-id=([^\s]+)\s+\((.*)\)", line)
        if modern:
            found.append({"id": modern[1], "description": modern[2]})
            continue
        match = re.match(r"\s*-\s+['\"]?([^\s'\"]+)['\"]?\s+\((.*)\)", line)
        if match:
            found.append({"id": match[1], "description": match[2]})
    sizes = {}
    current = None
    for line in raw.splitlines():
        match = re.search(r"--camera-id=([^\s]+)\s+\((.*)\)", line)
        if match:
            current = match.group(1)
            sizes[current] = []
        elif "High speed capture" in line:
            current = None
        elif current:
            size = re.match(r"\s*-\s+(\d+x\d+)\s*$", line)
            if size:
                sizes[current].append(size.group(1))
    for camera in found:
        camera["sizes"] = sizes.get(camera["id"], [])
        rates = re.search(r"fps=\{([^}]+)\}", camera["description"])
        camera["fps"] = [int(value) for value in re.findall(r"\d+", rates.group(1))] if rates else []
    return {"cameras": found, "details": raw}


class Session:
    def __init__(self):
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.worker = None
        self.processes = []
        self.logs = deque(maxlen=20)
        self.frames = {"original": None, "amplified": None}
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
            img = orig if kind == "original" else amp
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
                for executable in ("adb", "scrcpy", "ffmpeg"):
                    if not shutil.which(executable):
                        raise ValueError(f"Missing {executable}")
                if serial not in [d["serial"] for d in devices() if d["state"] == "device"]:
                    raise ValueError("No authorized USB phone. Connect it and accept USB debugging.")
            if not re.fullmatch(r"\d{2,4}x\d{2,4}", camera_size):
                raise ValueError("Invalid camera size")
            width, height = map(int, camera_size.split("x"))
            if not (64 <= width <= 4096 and 64 <= height <= 4096):
                raise ValueError("Camera size must be between 64 and 4096 pixels per side")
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
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        with self.lock:
            self.processes.append(process)
        threading.Thread(target=self._log, args=(process.stderr,), daemon=True).start()
        return process

    def _log(self, stream):
        for line in iter(stream.readline, b""):
            with self.lock:
                self.logs.append(line.decode(errors="replace").strip())
        stream.close()

    def _phone_frames(self, serial, camera_id, sink):
        with tempfile.TemporaryDirectory(prefix="video-mag-camera-") as temporary:
            fifo = str(Path(temporary) / "camera.mkv")
            os.mkfifo(fifo)
            yield from self._phone_fifo_frames(serial, camera_id, fifo)

    def _phone_fifo_frames(self, serial, camera_id, fifo):
        args = ["scrcpy", "-s", serial, "--video-source=camera", "--no-audio", "--no-control",
                "--no-video-playback", "--capture-orientation=0", f"--camera-size={self.camera_size}",
                f"--camera-fps={int(self.config['fps'])}",
                "--video-codec=h264", "--video-bit-rate=20M", f"--record={fifo}", "--record-format=mkv"]
        args.append(f"--camera-id={camera_id}" if camera_id else "--camera-facing=back")
        if self.camera_torch:
            args.append("--camera-torch")
        producer = self._spawn(args)
        threading.Thread(target=self._log, args=(producer.stdout,), daemon=True).start()
        reader = self._spawn(["ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "2",
                              "-i", fifo,
                              "-an", "-threads", "2", "-filter_threads", "2", "-pix_fmt", "bgr24",
                              "-f", "rawvideo", "pipe:1"])
        fd = reader.stdout.fileno()
        os.set_blocking(fd, False)
        buffer = bytearray()
        width, height = map(int, self.camera_size.split("x"))
        size = width * height * 3
        last_frame = time.monotonic()
        while not self.stop_event.is_set():
            if producer.poll() is not None or reader.poll() is not None:
                raise ValueError("Camera stream ended. Check USB connection and capture log.")
            if not select.select([fd], [], [], .2)[0]:
                if time.monotonic() - last_frame > 8:
                    raise ValueError("Camera stopped delivering frames")
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                raise ValueError("Camera decoder closed")
            buffer.extend(chunk)
            if len(buffer) >= size:
                frame = np.frombuffer(bytes(buffer[:size]), np.uint8).reshape(height, width, 3)
                del buffer[:size]
                last_frame = time.monotonic()
                yield frame

    def _demo_frames(self):
        start, index = time.monotonic(), 0
        while not self.stop_event.is_set():
            yield demo_frame(index / self.config["fps"])
            index += 1
            self.stop_event.wait(max(0, start + index / self.config["fps"] - time.monotonic()))

    def _run(self, source, serial, camera_id, sink):
        try:
            revision, processor, previous = -1, None, None
            preview_queue = deque(maxlen=1)
            preview_event = threading.Event()
            preview_done = threading.Event()

            def encode_preview():
                while not preview_done.is_set():
                    if not preview_event.wait(.2):
                        continue
                    preview_event.clear()
                    with self.lock:
                        pair = preview_queue.pop() if preview_queue else None
                    if pair is None:
                        continue
                    started = time.monotonic()
                    encoded = {}
                    for key, image in pair:
                        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        if not ok:
                            continue
                        encoded[key] = jpeg.tobytes()
                    if len(encoded) == 2:
                        with self.lock:
                            self.frames = encoded
                            self.preview_ms = (time.monotonic() - started) * 1000

            preview_worker = threading.Thread(target=encode_preview, daemon=True)
            preview_worker.start()
            times = deque(maxlen=60)
            frames = self._demo_frames() if source == "demo" else self._phone_frames(serial, camera_id, sink)
            for frame in frames:
                if self.stop_event.is_set():
                    break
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
                if revision != current_revision or (previous is not None and now - previous > .25):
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
                        except (ImportError, RuntimeError, ValueError) as exc:
                            if choice == "cuda":
                                raise ValueError(f"CUDA initialization failed: {exc}") from exc
                            self.device_message = f"CUDA unavailable, using CPU: {exc}"
                            if method == "riesz" and proc_kwargs["mode"] == "motion":
                                raise ValueError("Riesz phase processing requires CUDA") from exc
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
                    else:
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
                    revision = current_revision
                else:
                    processor.gain = config["gain"]
                    processor.min_detail = config.get("min_detail", 0)
                    if hasattr(processor, "set_target_roi"):
                        processor.set_target_roi(target_roi)
                    if hasattr(processor, "adaptive_gain"):
                        processor.adaptive_gain = bool(config.get("adaptive_gain", True))
                previous = now
                processing_start = time.monotonic()
                output = processor.process(frame)
                processing_ms = (time.monotonic() - processing_start) * 1000
                self.tachometer.update(frame, now, white_marker_roi, config.get("fps", 30.0))
                clipping = processor.clipped
                pulse_snapshot = dict(processor.pulse_status) if hasattr(processor, "pulse_status") else None
                if listener is not None:
                    try:
                        listener(now, frame, output, clipping, config, settings_revision)
                    except Exception:
                        pass
                with self.lock:
                    if self.recording is not None:
                        self.recording.put(frame, output, now)
                    self.sample_buffer.append((now, frame, output))
                    preview_queue.append((("original", frame), ("amplified", output)))
                preview_event.set()
                times.append(now)
                with self.lock:
                    self.state = "running"
                    self.count += 1
                    self.clipping = clipping
                    self.pulse = pulse_snapshot
                    self.processing_ms = processing_ms
                    if len(times) > 1:
                        self.fps = (len(times) - 1) / (times[-1] - times[0])
        except Exception as exc:
            with self.lock:
                self.state, self.error = "error", str(exc)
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
            self._cleanup()
            with self.lock:
                if self.state != "error":
                    self.state = "idle"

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
                process.stdout.close()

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
