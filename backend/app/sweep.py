"""Method A: Cancellable live frequency band sweep for real-time vibration profiling."""
import math
import threading
import time

import numpy as np

from .capture import RevisionConflictError, Session, validate_roi

MAX_SWEEP_BANDS = 30


def _crop_roi(frame: np.ndarray, roi: list[float]) -> np.ndarray:
    h, w = frame.shape[:2]
    x0 = max(0, min(w - 4, int(round(roi[0] * w))))
    y0 = max(0, min(h - 4, int(round(roi[1] * h))))
    x1 = max(x0 + 4, min(w, int(round((roi[0] + roi[2]) * w))))
    y1 = max(y0 + 4, min(h, int(round((roi[1] + roi[3]) * h))))
    return frame[y0:y1, x0:x1]


class BandSweepManager:
    def __init__(self, session: Session):
        self.session = session
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.state = "idle"
        self.error: str | None = None
        self.params: dict | None = None
        self.bands: list[dict] = []
        self.results: list[dict] = []
        self.current_index = -1
        self.phase = "idle"  # idle | settling | measuring
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self._measuring = False
        self._active_target_roi: list[float] | None = None
        self._active_ref_roi: list[float] | None = None
        self._active_gain: float = 15.0
        self._band_samples: list[tuple[float, float, float]] = []
        self.session.set_sweep_status_provider(self.status)

    def status(self) -> dict:
        with self.lock:
            total = len(self.bands)
            completed = len(self.results)
            peak = max(self.results, key=lambda item: item["score"]) if self.results else None
            current_band = (
                self.bands[self.current_index]
                if 0 <= self.current_index < total and self.state == "running"
                else None
            )
            progress = round((completed / total) * 100, 1) if total else 0.0
            elapsed = (
                round((self.finished_at or time.monotonic()) - self.started_at, 1)
                if self.started_at is not None
                else 0.0
            )
            return {
                "state": self.state,
                "phase": self.phase,
                "error": self.error,
                "params": dict(self.params) if self.params else None,
                "total_bands": total,
                "completed_bands": completed,
                "progress_pct": progress,
                "current_band": current_band,
                "results": [dict(r) for r in self.results],
                "peak_band": dict(peak) if peak else None,
                "elapsed_s": elapsed,
            }

    def start(
        self,
        low_hz: float = 1.0,
        high_hz: float = 14.0,
        step_hz: float = 1.0,
        settle_s: float = 3.0,
        measure_s: float = 1.5,
        gain: float = 15.0,
        expected_revision: int | None = None,
        target_roi: list[float] | None = None,
        reference_roi: list[float] | None = None,
        actor: str = "user",
    ) -> dict:
        with self.lock:
            if self.worker is not None and self.worker.is_alive():
                raise ValueError("A band sweep is already running")

        with self.session.lock:
            if self.session.state != "running":
                raise ValueError("Start live capture before running a band sweep")
            if expected_revision is not None and expected_revision != self.session.revision:
                raise RevisionConflictError(
                    f"Stale settings revision: expected {expected_revision}, current is {self.session.revision}"
                )
            fps = float(self.session.config["fps"])
            saved_config = dict(self.session.config)
            start_revision = self.session.revision
            session_target = self.session.rois.get("target")
            session_ref = self.session.rois.get("reference")

        resolved_target = validate_roi(target_roi, "Target") if target_roi is not None else session_target
        if resolved_target is None:
            raise ValueError("Select a housing Target ROI on the live preview before starting a band sweep")
        resolved_ref = validate_roi(reference_roi, "Reference") if reference_roi is not None else session_ref

        if not all(math.isfinite(v) for v in (low_hz, high_hz, step_hz, settle_s, measure_s, gain)):
            raise ValueError("All sweep parameters must be finite numbers")
        if not (0 < low_hz < high_hz < fps / 2.0):
            raise ValueError(f"Require 0 < low_hz < high_hz < {fps / 2.0:.3g} Hz for {int(fps)} FPS capture")
        if not (0.5 <= step_hz <= 10.0):
            raise ValueError("Step size must be between 0.5 and 10 Hz")
        if not (0.5 <= settle_s <= 8.0):
            raise ValueError("Settle time must be between 0.5 and 8 seconds")
        if not (0.5 <= measure_s <= 5.0):
            raise ValueError("Measure time must be between 0.5 and 5 seconds")
        if not (1.0 <= gain <= 40.0):
            raise ValueError("Sweep gain must be between 1 and 40")

        bands: list[dict] = []
        cursor = float(low_hz)
        while cursor < high_hz - 1e-6:
            nxt = min(float(high_hz), cursor + float(step_hz))
            if nxt - cursor >= 0.25:
                bands.append({"low_hz": round(cursor, 3), "high_hz": round(nxt, 3)})
            cursor = nxt
        if not bands:
            raise ValueError("Frequency range produced no valid bands")
        if len(bands) > MAX_SWEEP_BANDS:
            raise ValueError(f"Too many bands ({len(bands)}); narrow the range or increase step size (max {MAX_SWEEP_BANDS})")

        # Persist passed ROIs onto the session so UI reflects them
        if target_roi is not None or reference_roi is not None:
            self.session.set_rois(target=resolved_target, reference=resolved_ref)

        with self.lock:
            self.stop_event.clear()
            self.state = "running"
            self.phase = "settling"
            self.error = None
            self.bands = bands
            self.results = []
            self.current_index = 0
            self.started_at = time.monotonic()
            self.finished_at = None
            self._measuring = False
            self._band_samples = []
            self._active_target_roi = list(resolved_target)
            self._active_ref_roi = list(resolved_ref) if resolved_ref is not None else None
            self._active_gain = float(gain)
            self.params = {
                "low_hz": round(float(low_hz), 3),
                "high_hz": round(float(high_hz), 3),
                "step_hz": round(float(step_hz), 3),
                "settle_s": round(float(settle_s), 2),
                "measure_s": round(float(measure_s), 2),
                "gain": round(float(gain), 2),
                "fps": fps,
                "actor": actor,
                "target_roi": list(resolved_target),
                "reference_roi": list(resolved_ref) if resolved_ref is not None else None,
            }
            self.worker = threading.Thread(
                target=self._run,
                args=(bands, float(settle_s), float(measure_s), float(gain), saved_config, start_revision),
                daemon=True,
                name="band-sweep",
            )
            self.worker.start()
        return self.status()

    def stop(self) -> dict:
        self.stop_event.set()
        worker = self.worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=5)
        return self.status()

    def _on_frame(self, now, original: np.ndarray, amplified: np.ndarray, clipping: float, config: dict, revision: int):
        with self.lock:
            if not self._measuring or self._active_target_roi is None:
                return
            target_roi = self._active_target_roi
            ref_roi = self._active_ref_roi
            gain = max(self._active_gain, 1.0)

        t_orig = _crop_roi(original, target_roi).astype(np.float32)
        t_amp = _crop_roi(amplified, target_roi).astype(np.float32)
        t_diff = (t_amp - t_orig) / gain
        target_rms = float(np.sqrt(np.mean(t_diff * t_diff)))

        ref_rms = 0.0
        if ref_roi is not None:
            r_orig = _crop_roi(original, ref_roi).astype(np.float32)
            r_amp = _crop_roi(amplified, ref_roi).astype(np.float32)
            r_diff = (r_amp - r_orig) / gain
            ref_rms = float(np.sqrt(np.mean(r_diff * r_diff)))

        with self.lock:
            if self._measuring:
                self._band_samples.append((target_rms, ref_rms, float(clipping)))

    def _wait_checked(self, duration_s: float, expected_revision: int) -> str | None:
        deadline = time.monotonic() + duration_s
        while time.monotonic() < deadline:
            if self.stop_event.is_set():
                return "stopped"
            with self.session.lock:
                if self.session.state != "running":
                    return "capture_ended"
                if self.session.revision != expected_revision:
                    return "revision_changed"
            self.stop_event.wait(min(0.05, max(0.0, deadline - time.monotonic())))
        return None

    def _run(self, bands: list[dict], settle_s: float, measure_s: float, gain: float, saved_config: dict, start_revision: int):
        restore_needed = True
        expected_rev = start_revision
        self.session.set_frame_listener(self._on_frame)
        try:
            for index, band in enumerate(bands):
                if self.stop_event.is_set():
                    with self.lock:
                        self.state = "stopped"
                    return
                with self.lock:
                    self.current_index = index
                    self.phase = "settling"
                    self._measuring = False
                    self._band_samples = []

                try:
                    applied = self.session.configure(
                        {
                            "mode": "motion",
                            "method": "linear",
                            "low": band["low_hz"],
                            "high": band["high_hz"],
                            "gain": gain,
                        },
                        expected_revision=expected_rev,
                        actor="sweep",
                        reason=f"Band sweep {band['low_hz']}–{band['high_hz']} Hz",
                    )
                except RevisionConflictError:
                    self._handle_interrupt("revision_changed")
                    restore_needed = False
                    return
                band_rev = applied["revision"]
                expected_rev = band_rev

                interrupted = self._wait_checked(settle_s, band_rev)
                if interrupted is not None:
                    self._handle_interrupt(interrupted)
                    if interrupted == "revision_changed":
                        restore_needed = False
                    return

                with self.lock:
                    self.phase = "measuring"
                    self._band_samples = []
                    self._measuring = True

                interrupted = self._wait_checked(measure_s, band_rev)
                with self.lock:
                    self._measuring = False
                    samples = list(self._band_samples)

                if interrupted is not None:
                    self._handle_interrupt(interrupted)
                    if interrupted == "revision_changed":
                        restore_needed = False
                    return

                if samples:
                    target_mean = float(np.mean([s[0] for s in samples]))
                    ref_mean = float(np.mean([s[1] for s in samples]))
                    peak_clip = float(np.max([s[2] for s in samples])) * 100.0
                else:
                    target_mean, ref_mean, peak_clip = 0.0, 0.0, 0.0

                net_score = max(0.0, target_mean - ref_mean)
                center_hz = (band["low_hz"] + band["high_hz"]) / 2.0
                with self.lock:
                    self.results.append({
                        "low_hz": band["low_hz"],
                        "high_hz": band["high_hz"],
                        "center_hz": round(center_hz, 3),
                        "rpm_equiv": round(center_hz * 60.0, 1),
                        "score": round(net_score, 4),
                        "target_score": round(target_mean, 4),
                        "reference_score": round(ref_mean, 4),
                        "frames_measured": len(samples),
                        "peak_clipping_pct": round(peak_clip, 2),
                    })

            with self.lock:
                self.state = "completed"
                self.phase = "idle"
        except Exception as exc:
            with self.lock:
                self.state = "error"
                self.phase = "idle"
                self.error = str(exc)
        finally:
            with self.lock:
                self._measuring = False
                self.finished_at = time.monotonic()
            self.session.set_frame_listener(None)
            if restore_needed:
                try:
                    with self.session.lock:
                        can_restore = self.session.state == "running"
                    if can_restore:
                        self.session.configure(
                            saved_config,
                            actor="sweep",
                            reason="Restore settings after band sweep",
                        )
                except ValueError:
                    pass

    def _handle_interrupt(self, reason: str):
        with self.lock:
            self.phase = "idle"
            if reason == "stopped":
                self.state = "stopped"
            elif reason == "revision_changed":
                self.state = "aborted"
                self.error = "Band sweep stopped because settings were changed externally"
            else:
                self.state = "aborted"
                self.error = "Band sweep stopped because live capture ended"
