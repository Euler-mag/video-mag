import asyncio
import json
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from . import analysis, ml_diagnostics, video_jobs
from .capture import RateLimitError, RevisionConflictError, Session, cameras, devices, loopbacks, warmup_default_cuda_async
from .recording import list_recordings, recording_paths
from .sweep import BandSweepManager

session = Session()
sweep_manager = BandSweepManager(session)


@asynccontextmanager
async def lifespan(app):
    warmup_default_cuda_async()
    yield
    sweep_manager.stop()
    if session.recording is not None:
        session.stop_recording()
    session.stop()


app = FastAPI(title="Video Amplification", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Content-Type"],
)


class Settings(BaseModel):
    method: Literal["linear", "riesz", "pulse"] = "linear"
    mode: Literal["color", "motion"] = "color"
    gain: float = Field(default=20, ge=0, le=100, allow_inf_nan=False)
    low: float = Field(default=0.7, gt=0, allow_inf_nan=False)
    high: float = Field(default=3, gt=0, allow_inf_nan=False)
    levels: int = Field(default=4, ge=2, le=6)
    order: int = Field(default=2, ge=1, le=4)
    min_detail: int = Field(default=0, ge=0, le=256)
    fps: Literal[15, 20, 24, 30, 60] = 30
    device: Literal["auto", "cpu", "cuda"] = "auto"
    rppg_method: Literal["auto", "pos", "chrom"] = "auto"
    adaptive_gain: bool = True
    expected_revision: int | None = None
    actor: Literal["user", "ai"] = "user"
    reason: str = ""

    @model_validator(mode="after")
    def valid_band(self):
        if not self.low < self.high < self.fps / 2:
            raise ValueError("Require 0 < low < high < FPS / 2")
        if self.method == "riesz" and self.mode != "motion":
            raise ValueError("Riesz phase processing requires motion mode")
        if self.method == "pulse" and self.mode != "color":
            raise ValueError("Pulse-guided magnification requires color mode")
        return self


class ResetSettingsRequest(BaseModel):
    actor: Literal["user", "ai"] = "user"
    reason: str = "Reset settings to defaults"


class RoiUpdate(BaseModel):
    target: list[float] | None = None
    reference: list[float] | None = None
    white_marker: list[float] | None = None
    clear_target: bool = False
    clear_reference: bool = False
    clear_white_marker: bool = False


class RecordingStart(BaseModel):
    mode: Literal["original", "side_by_side"] = "original"


class SweepStart(BaseModel):
    low_hz: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    high_hz: float = Field(default=14.0, gt=0, allow_inf_nan=False)
    step_hz: float = Field(default=1.0, ge=0.5, le=10.0, allow_inf_nan=False)
    settle_s: float = Field(default=3.0, ge=0.5, le=8.0, allow_inf_nan=False)
    measure_s: float = Field(default=1.5, ge=0.5, le=5.0, allow_inf_nan=False)
    gain: float = Field(default=15.0, ge=1.0, le=40.0, allow_inf_nan=False)
    expected_revision: int | None = None
    target_roi: list[float] | None = None
    reference_roi: list[float] | None = None
    actor: Literal["user", "ai"] = "user"


class AnalysisRunRequest(BaseModel):
    source_type: Literal["recording", "upload"]
    source_id: str
    target_roi: list[float]
    reference_roi: list[float] | None = None
    capture_fps: float | None = Field(default=None, ge=1.0, le=1000.0, allow_inf_nan=False)
    rpm: float | None = Field(default=None, gt=0, le=60000, allow_inf_nan=False)
    part: str = "Housing"
    label: str = ""
    start_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    end_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class MLAnomalyRequest(BaseModel):
    baseline_run_ids: list[str] = Field(..., min_length=1)
    test_run_id: str | None = None
    window_s: float = Field(default=2.0, ge=0.25, le=8.0, allow_inf_nan=False)
    epochs: int = Field(default=80, ge=20, le=300)
    threshold_pct: float = Field(default=95.0, ge=80.0, le=99.5, allow_inf_nan=False)
    save_model_name: str | None = None


class FromVideoJobRequest(BaseModel):
    job_id: str
    filename: str
    gain: int | None = None


class MLSavePendingModelRequest(BaseModel):
    trained_token: str
    name: str


class MLVerifyRecordingRequest(BaseModel):
    recording_id: str


class MLLabeledRun(BaseModel):
    run_id: str
    label: str


class MLClassifyRequest(BaseModel):
    labeled_runs: list[MLLabeledRun] = Field(..., min_length=2)
    predict_run_id: str | None = None
    window_s: float = Field(default=2.0, ge=0.25, le=8.0, allow_inf_nan=False)
    epochs: int = Field(default=120, ge=20, le=400)
    save_model_name: str | None = None


class MLModelPredictRequest(BaseModel):
    run_id: str


class MLSpectrogramRequest(BaseModel):
    run_id: str
    n_clusters: int = Field(default=3, ge=2, le=5)
    window_s: float = Field(default=1.5, ge=0.4, le=6.0, allow_inf_nan=False)


class VideoSettings(BaseModel):
    zero_phase: bool = False
    method: Literal["linear", "riesz", "phase", "pulse"] = "linear"
    mode: Literal["color", "motion"] = "motion"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    rppg_method: Literal["auto", "pos", "chrom"] = "auto"
    adaptive_gain: bool = True
    gains: list[int] = Field(default_factory=lambda: [5, 10, 20], min_length=1, max_length=3)
    levels: int = Field(default=4, ge=2, le=6)
    order: int = Field(default=2, ge=1, le=4)
    min_detail: int = Field(default=0, ge=0, le=256)
    stabilize: bool = True
    margin: int = Field(default=20, ge=0, le=50)
    max_shift: int = Field(default=18, ge=1, le=30)
    white_marker_roi: list[float] | None = None

    @model_validator(mode="after")
    def valid_gains(self):
        if self.method in {"phase", "riesz"} and self.mode != "motion":
            raise ValueError("Phase / Riesz magnification requires motion mode")
        if self.method == "pulse" and self.mode != "color":
            raise ValueError("Pulse-guided magnification requires color mode")
        if self.zero_phase and self.mode == "motion" and self.method != "phase":
            raise ValueError("Zero-phase motion filtering requires Steerable phase motion mode")
        if len(set(self.gains)) != len(self.gains) or any(not 0 <= gain <= 100 for gain in self.gains):
            raise ValueError("Choose distinct gains between 0 and 100")
        return self


class Start(BaseModel):
    source: Literal["phone", "demo"] = "phone"
    serial: str | None = None
    camera_id: str | None = None
    sink: str | None = None
    camera_size: str = Field(default="1280x720", pattern=r"^\d{2,4}x\d{2,4}$")
    camera_torch: bool = False


def checked(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except RevisionConflictError as exc:
        raise HTTPException(409, str(exc)) from exc
    except RateLimitError as exc:
        raise HTTPException(429, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/devices")
def get_devices():
    return {"devices": checked(devices), "loopbacks": loopbacks()}


@app.get("/api/cameras")
def get_cameras(serial: str):
    return checked(cameras, serial)


@app.get("/api/status")
def status():
    return session.status()


@app.put("/api/settings")
def settings(values: Settings):
    data = values.model_dump()
    expected_revision = data.pop("expected_revision")
    actor = data.pop("actor")
    reason = data.pop("reason")
    return checked(session.configure, data, expected_revision=expected_revision, actor=actor, reason=reason)


@app.post("/api/settings/reset")
def reset_settings(values: ResetSettingsRequest | None = None):
    payload = values or ResetSettingsRequest()
    return checked(session.reset_settings, actor=payload.actor, reason=payload.reason)


@app.put("/api/rois")
def update_rois(values: RoiUpdate):
    return checked(
        session.set_rois,
        target=values.target,
        reference=values.reference,
        white_marker=values.white_marker,
        clear_target=values.clear_target,
        clear_reference=values.clear_reference,
        clear_white_marker=values.clear_white_marker,
    )


@app.get("/api/preview/samples")
def preview_samples(kind: Literal["original", "amplified"] = "amplified", count: int = 3):
    return checked(session.get_preview_samples, kind=kind, count=count)


@app.post("/api/start")
def start(values: Start):
    return checked(session.start, **values.model_dump())


@app.post("/api/stop")
def stop():
    sweep_manager.stop()
    return checked(session.stop)


@app.post("/api/recording/start")
def start_recording(values: RecordingStart | None = None):
    mode = values.mode if values is not None else "original"
    return checked(session.start_recording, mode=mode)


@app.post("/api/recording/stop")
def stop_recording():
    return checked(session.stop_recording)


@app.get("/api/recordings")
def get_recordings():
    return {"recordings": list_recordings()}


@app.get("/api/recording/{recording_id}")
def download_recording(recording_id: str):
    try:
        path = recording_paths(recording_id)["video"]
    except ValueError:
        raise HTTPException(404, "Recording not found")
    if not path.is_file():
        raise HTTPException(404, "Recording not found")
    return FileResponse(path, media_type="video/mp4", filename=f"video-mag-{recording_id[:8]}.mp4")


@app.get("/api/recording/{recording_id}/timestamps")
def download_recording_timestamps(recording_id: str):
    try:
        path = recording_paths(recording_id)["timestamps"]
    except ValueError:
        raise HTTPException(404, "Recording timestamps not found")
    if not path.is_file():
        raise HTTPException(404, "Recording timestamps not found")
    return FileResponse(path, media_type="text/csv", filename=f"video-mag-{recording_id[:8]}-timestamps.csv")


@app.get("/api/recording/{recording_id}/preview")
def recording_preview(recording_id: str):
    try:
        jpeg, _ = analysis.recording_preview_jpeg(recording_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return Response(content=jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/sweep/start")
def sweep_start(values: SweepStart):
    return checked(sweep_manager.start, **values.model_dump())


@app.post("/api/sweep/stop")
def sweep_stop():
    return sweep_manager.stop()


@app.get("/api/sweep/status")
def sweep_status():
    return sweep_manager.status()


@app.post("/api/analyses/upload")
async def upload_analysis_video(request: Request):
    filename = request.query_params.get("filename", "")
    try:
        upload_id, destination = analysis.create_upload_slot(filename)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    written = 0
    try:
        with destination.open("wb") as output:
            async for chunk in request.stream():
                written += len(chunk)
                if written > 2 * 1024 * 1024 * 1024:
                    raise HTTPException(413, "Video exceeds the 2 GB upload limit")
                output.write(chunk)
        if written == 0:
            raise HTTPException(400, "The selected video is empty")
        meta = await asyncio.to_thread(analysis.save_upload_preview, upload_id, destination, filename)
        return meta
    except HTTPException:
        import shutil
        shutil.rmtree(destination.parent, ignore_errors=True)
        raise
    except Exception as exc:
        import shutil
        shutil.rmtree(destination.parent, ignore_errors=True)
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/analyses/uploads/{upload_id}/preview")
def upload_analysis_preview(upload_id: str):
    try:
        path = analysis.upload_preview_path(upload_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/analyses/from-video-job")
async def import_analysis_from_video_job(values: FromVideoJobRequest):
    try:
        return await asyncio.to_thread(
            analysis.import_video_job_output,
            values.job_id,
            values.filename,
            values.gain,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/analyses/run")
async def run_analysis(values: AnalysisRunRequest):
    try:
        return await asyncio.to_thread(analysis.run_and_save_analysis, **values.model_dump())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/analyses")
def get_analyses(limit: int = Query(default=200, ge=1, le=500)):
    return {"analyses": analysis.list_analyses(limit=limit)}


@app.get("/api/analyses/rpm-report.csv")
def download_rpm_report_csv():
    content = analysis.build_rpm_report_csv()
    return PlainTextResponse(
        content=content,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="video-mag-rpm-report.csv"'},
    )


@app.get("/api/analyses/{run_id}")
def get_analysis_detail(run_id: str):
    try:
        return analysis.get_analysis(run_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.delete("/api/analyses/{run_id}")
def delete_analysis_run(run_id: str):
    try:
        analysis.delete_analysis(run_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"deleted": True}


@app.get("/api/analyses/{run_id}/csv/{kind}")
def download_analysis_csv(run_id: str, kind: Literal["trace", "spectrum"]):
    try:
        path = analysis.analysis_csv_path(run_id, kind)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return FileResponse(path, media_type="text/csv", filename=f"video-mag-{run_id[:8]}-{kind}.csv")


@app.post("/api/ml/anomaly")
async def ml_anomaly(values: MLAnomalyRequest):
    try:
        return await asyncio.to_thread(ml_diagnostics.run_anomaly_detection, **values.model_dump())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/ml/classify")
async def ml_classify(values: MLClassifyRequest):
    try:
        payload = values.model_dump()
        return await asyncio.to_thread(ml_diagnostics.run_state_classifier, **payload)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/ml/spectrogram")
async def ml_spectrogram(values: MLSpectrogramRequest):
    try:
        return await asyncio.to_thread(ml_diagnostics.run_spectrogram_regimes, **values.model_dump())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/ml/models")
def ml_list_models():
    return {"models": ml_diagnostics.list_saved_models()}


@app.post("/api/ml/models/save")
async def ml_save_pending_model(values: MLSavePendingModelRequest):
    try:
        return await asyncio.to_thread(
            ml_diagnostics.save_pending_model,
            values.trained_token,
            values.name,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/ml/models/{model_id}/predict")
async def ml_predict_saved_model(model_id: str, values: MLModelPredictRequest):
    try:
        return await asyncio.to_thread(ml_diagnostics.predict_with_saved_model, model_id, values.run_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/ml/models/{model_id}/verify-recording")
async def ml_verify_recording(model_id: str, values: MLVerifyRecordingRequest):
    try:
        return await asyncio.to_thread(
            ml_diagnostics.verify_recording_with_model,
            model_id,
            values.recording_id,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/ml/models/{model_id}/verify-upload")
async def ml_verify_upload(model_id: str, request: Request):
    import shutil
    import tempfile
    from pathlib import Path

    filename = request.query_params.get("filename", "") or "verify.mp4"
    ext = Path(filename).suffix.lower() or ".mp4"
    if ext not in analysis.ALLOWED_EXTENSIONS:
        raise HTTPException(400, "Choose an MP4, MOV, MKV, AVI, or M4V video")

    tmp_dir = Path(tempfile.mkdtemp(prefix="videomag_verify_"))
    tmp_src = tmp_dir / f"source{ext}"
    written = 0
    try:
        with tmp_src.open("wb") as output:
            async for chunk in request.stream():
                written += len(chunk)
                if written > 2 * 1024 * 1024 * 1024:
                    raise HTTPException(413, "Video exceeds the 2 GB upload limit")
                output.write(chunk)
        if written == 0:
            raise HTTPException(400, "The selected video is empty")
        return await asyncio.to_thread(
            ml_diagnostics.verify_upload_with_model,
            model_id,
            tmp_src,
            filename,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.delete("/api/ml/models/{model_id}")
def ml_delete_model(model_id: str):
    try:
        ml_diagnostics.delete_saved_model(model_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"deleted": True}


@app.post("/api/video-jobs")
async def upload_video(request: Request):
    filename = request.query_params.get("filename", "")
    points_raw = request.query_params.get("points", "")
    low_raw, high_raw = request.query_params.get("low", ""), request.query_params.get("high", "")
    try:
        points = json.loads(points_raw)
        low, high = float(low_raw), float(high_raw)
        options = VideoSettings.model_validate_json(request.query_params.get("settings", "{}"))
        job = video_jobs.create_job(filename, points, low, high, options.model_dump())
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc

    job_id = job["id"]
    folder = video_jobs.job_path(job_id) / "source"
    folder.mkdir()
    destination = folder / job["filename"]
    written = 0
    try:
        with destination.open("wb") as output:
            async for chunk in request.stream():
                written += len(chunk)
                if written > 2 * 1024 * 1024 * 1024:
                    raise HTTPException(413, "Video exceeds the 2 GB upload limit")
                output.write(chunk)
        if written == 0:
            raise HTTPException(400, "The selected video is empty")
        video_jobs.set_uploaded(job_id)
        video_jobs.start_job(job_id)
    except BaseException:
        try:
            video_jobs.abort_upload(job_id)
        except ValueError:
            pass
        raise
    return video_jobs.status(job_id)


@app.get("/api/video-jobs/{job_id}")
def video_job_status(job_id: str):
    return checked(video_jobs.status, job_id)


@app.get("/api/video-jobs/{job_id}/files/{name}")
def video_job_file(job_id: str, name: str):
    path = checked(video_jobs.file_path, job_id, name)
    return FileResponse(path, media_type="video/mp4", filename=name, content_disposition_type="inline")


@app.delete("/api/video-jobs/{job_id}")
def delete_video_job(job_id: str):
    checked(video_jobs.delete_job, job_id)
    return {"deleted": True}


@app.get("/api/stream/{kind}")
def stream(kind: Literal["original", "amplified"]):
    async def frames():
        loop = asyncio.get_running_loop()
        event = asyncio.Event()
        session.register_stream_waiter(loop, event)
        previous = None
        try:
            while True:
                event.clear()
                with session.lock:
                    frame = session.frames[kind]
                    active = session.state in ("starting", "running")
                if frame is not None and frame is not previous:
                    previous = frame
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(frame)).encode()
                        + b"\r\n\r\n"
                        + frame
                        + b"\r\n"
                    )
                    continue
                if not active:
                    return
                try:
                    await asyncio.wait_for(event.wait(), timeout=0.25)
                except asyncio.TimeoutError:
                    pass
        finally:
            session.unregister_stream_waiter(loop, event)

    return StreamingResponse(
        frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )
