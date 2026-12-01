# Video Amplification (Video Mag)

Local Linux prototype for Eulerian & phase-based video magnification and camera-based vibration analysis.

Three workspace tabs:
1. **Process a video:** Upload a local clip, mark a crop, optionally stabilize it, and compare linear EVM or steerable-pyramid phase magnification at up to three gains.
2. **Live camera:** Galaxy S24 rear camera → `scrcpy` over USB/ADB → Matroska pipe → FFmpeg → causal linear EVM or CUDA Riesz phase magnification (up to 60 FPS). Includes live **Target / Reference ROI** selection, **Method A live band sweep** bar chart, **original + timestamps** measurement recording (or side-by-side demo backup), and settings-revision locking for AI-assisted tuning via MCP.
3. **Vibration analysis (Method B):** Subpixel target tracking on original (non-magnified) frames with stationary reference camera-shake subtraction, timestamp-resampled Welch/FFT spectrum, H/V displacement traces, in-plane trajectory plot, multi-run **RPM-vs-vibration** report (supporting 30–240 FPS clips including slow-mo `capture_fps` override), and CSV export.

## Run

Start both backend (`127.0.0.1:8000`) and frontend (`127.0.0.1:5173`):

```bash
./run.sh
```

Open `http://127.0.0.1:5173`. Stop with `Ctrl+C`. Logs are in `.runtime/`.
`run.sh` automatically prefers `backend/.venv-gpu/bin/python` (CUDA PyTorch) when present.

For a fresh checkout (Python 3.12+, Node compatible with Vite 8):

```bash
python -m venv backend/.venv
backend/.venv/bin/python -m pip install -r backend/requirements.txt
cd frontend
npm ci
cd ..
./run.sh
```

The phone source requires `adb`, `scrcpy` with camera recording support, and `ffmpeg`.

## Connect the Galaxy S24

1. Enable Developer options and USB debugging on the phone.
2. Connect a USB data cable, unlock the phone, and accept the debugging prompt.
3. Close any phone app already using the camera.
4. In **Live camera**, choose **S24 · USB**, click **Refresh**, then **Find lenses**.
5. Pick the desired camera ID, resolution, and capture FPS (`30` or `60` when supported by the lens), then click **Start capture**.
6. Drag on the **Original** live preview to draw a **Target ROI** (motor housing) and optional stationary **Reference ROI**.
7. Record in **Original + timestamps** mode for Method B FFT analysis, or **Side-by-side backup** mode for demo playback.

## MCP Server (AI-Assisted Live Tuning)

Start `./run.sh` first, then point any stdio MCP client (Antigravity, Claude Desktop, Gemini CLI, Cursor) to `backend/mcp_server.py`:

```json
{
  "mcpServers": {
    "video-mag": {
      "command": "/home/vinnavan/user/MegaProjects/video-mag/backend/.venv/bin/python",
      "args": ["/home/vinnavan/user/MegaProjects/video-mag/backend/mcp_server.py"],
      "env": {
        "VIDEO_MAG_API_URL": "http://127.0.0.1:8000"
      }
    }
  }
}
```

Exposed tools (strictly localhost-only, rate-limited, no shell or file access):
- `get_session_status` — capture state, FPS, active band/gain/mode, settings revision, warnings, ROIs, audit log, and sweep status.
- `get_preview_samples` — up to 4 timestamped JPEG frames (`original` or `amplified`) with metrics.
- `set_preview_settings` — validated low/high/gain/mode updates requiring `expected_revision` (rejects stale revisions with HTTP 409 if a human changed settings), plus `reset=true`.
- `run_band_sweep` — runs (or stops) a live frequency band sweep over the selected Target/Reference ROIs and returns per-band scores + peak frequency.

## Algorithms, Units, and Limits

- **Amplitude units:** Displacement and spectrum amplitudes are measured in **pixels** on original (non-magnified) frames. Convert to millimetres only with an in-plane physical reference scale.
- **Frequency cap:** Automatically bounded below Nyquist (`< FPS / 2`): `< 15 Hz` at 30 FPS, `< 30 Hz` at 60 FPS, and up to `~115 Hz` on pre-recorded 240 FPS slow-mo clips (enter `Capture FPS override = 240` in Vibration Analysis if the MP4 container reports 30 FPS playback).
- **Live timing:** Live `scrcpy` → FFmpeg frames use local monotonic arrival timing (`_timestamps.csv`), resampled onto a uniform grid before FFT. This is a qualitative to semi-quantitative tool, not an accelerometer-calibrated instrument.
- **Live sweep:** Uses causal Linear EVM (`motion` mode) across bounded settle/measure windows; keep machine speed steady during a sweep.

## Verify

```bash
cd backend
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q
cd ../frontend
npm run build
npm run lint
```
