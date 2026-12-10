"""Bounded, asynchronous live video recording with per-frame timestamps."""
import csv
import json
import queue
import subprocess
import threading
import time
import uuid
from pathlib import Path

import numpy as np

RECORDINGS = Path(__file__).resolve().parents[2] / ".runtime" / "recordings"
VALID_MODES = ("original", "side_by_side")


def valid_recording_id(recording_id: str) -> bool:
    return len(recording_id) == 32 and all(c in "0123456789abcdef" for c in recording_id)


def recording_paths(recording_id: str) -> dict[str, Path]:
    if not valid_recording_id(recording_id):
        raise ValueError("Recording not found")
    return {
        "video": RECORDINGS / f"{recording_id}.mp4",
        "timestamps": RECORDINGS / f"{recording_id}_timestamps.csv",
        "meta": RECORDINGS / f"{recording_id}_meta.json",
    }


def list_recordings(limit: int = 25) -> list[dict]:
    if not RECORDINGS.is_dir():
        return []
    entries = []
    for video in RECORDINGS.glob("*.mp4"):
        recording_id = video.stem
        if not valid_recording_id(recording_id):
            continue
        meta_path = RECORDINGS / f"{recording_id}_meta.json"
        ts_path = RECORDINGS / f"{recording_id}_timestamps.csv"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                meta = {}
        else:
            meta = {}
        stat = video.stat()
        entries.append({
            "id": recording_id,
            "mode": meta.get("mode", "side_by_side"),
            "fps": meta.get("fps", 30.0),
            "actual_fps": meta.get("actual_fps"),
            "frames": meta.get("frames", 0),
            "dropped": meta.get("dropped", 0),
            "elapsed": meta.get("elapsed", 0.0),
            "width": meta.get("width"),
            "height": meta.get("height"),
            "created": meta.get("created", stat.st_mtime),
            "has_timestamps": ts_path.is_file(),
            "size_bytes": stat.st_size,
            "live_config": meta.get("live_config"),
            "rois": meta.get("rois"),
        })
    entries.sort(key=lambda item: item["created"], reverse=True)
    return entries[:limit]


class Recording:
    def __init__(
        self,
        fps: float,
        mode: str = "original",
        live_config: dict | None = None,
        rois: dict | None = None,
    ):
        if mode not in VALID_MODES:
            raise ValueError("Recording mode must be 'original' or 'side_by_side'")
        self.fps = float(fps)
        self.mode = mode
        self.live_config = dict(live_config) if live_config is not None else None
        self.rois = dict(rois) if rois is not None else None
        self.id = uuid.uuid4().hex
        self.queue: queue.Queue = queue.Queue(maxsize=16)
        self.error: str | None = None
        self.frames = 0
        self.dropped = 0
        self._pending_dropped = 0
        self._put_lock = threading.Lock()
        self.started = time.monotonic()
        self.created = time.time()
        self.width: int | None = None
        self.height: int | None = None
        self.timestamps: list[float] = []
        paths = recording_paths(self.id)
        self.path = paths["video"]
        self.timestamps_path = paths["timestamps"]
        self.meta_path = paths["meta"]
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def put(self, original: np.ndarray, amplified: np.ndarray, timestamp: float | None = None):
        ts = time.monotonic() if timestamp is None else float(timestamp)
        with self._put_lock:
            item = (
                original.copy(),
                amplified.copy() if self.mode == "side_by_side" else None,
                ts,
                self._pending_dropped,
            )
            try:
                self.queue.put_nowait(item)
                self._pending_dropped = 0
            except queue.Full:
                self.dropped += 1
                self._pending_dropped += 1

    def _run(self):
        process = None
        csv_file = None
        csv_writer = None
        try:
            RECORDINGS.mkdir(parents=True, exist_ok=True)
            csv_file = self.timestamps_path.open("w", newline="", encoding="utf-8")
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(["frame_index", "monotonic_s", "dropped_before"])
            while True:
                item = self.queue.get()
                if item is None:
                    break
                original, amplified, ts, dropped_before = item
                height, width = original.shape[:2]
                self.width, self.height = width, height
                if process is None:
                    out_width = width * 2 if self.mode == "side_by_side" else width
                    crf = "14" if self.mode == "original" else "18"
                    process = subprocess.Popen([
                        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out_width}x{height}",
                        "-r", f"{self.fps:.9g}", "-i", "-", "-an",
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", crf, "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(self.path),
                    ], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
                frame_out = np.concatenate((original, amplified), axis=1) if self.mode == "side_by_side" else original
                process.stdin.write(frame_out.tobytes())
                csv_writer.writerow([self.frames, f"{ts:.6f}", dropped_before])
                self.timestamps.append(ts)
                self.frames += 1
        except (OSError, ValueError) as exc:
            self.error = str(exc)
        finally:
            if csv_file:
                csv_file.close()
            if process:
                if process.stdin:
                    process.stdin.close()
                if process.wait() != 0 and not self.error:
                    self.error = "Video encoding failed"
            if not self.frames and not self.error:
                self.error = "No frames were recorded"

    def stop(self) -> dict:
        if self.worker.is_alive():
            while self.worker.is_alive():
                try:
                    self.queue.put(None, timeout=.2)
                    break
                except queue.Full:
                    continue
        self.worker.join(timeout=30)
        if self.worker.is_alive():
            raise ValueError("Recording is still finishing")
        if self.error:
            raise ValueError(self.error)
        elapsed = round(time.monotonic() - self.started, 2)
        actual_fps = None
        if len(self.timestamps) >= 2:
            diffs = np.diff(np.asarray(self.timestamps, dtype=np.float64))
            positive = diffs[diffs > 0]
            if len(positive):
                actual_fps = round(float(1.0 / np.median(positive)), 2)
        result = {
            "id": self.id,
            "mode": self.mode,
            "frames": self.frames,
            "dropped": self.dropped,
            "elapsed": elapsed,
            "fps": self.fps,
            "actual_fps": actual_fps,
            "width": self.width,
            "height": self.height,
            "created": self.created,
            "has_timestamps": self.timestamps_path.is_file(),
            "live_config": self.live_config,
            "rois": self.rois,
        }
        try:
            self.meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        except OSError:
            pass
        return result
