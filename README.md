<div align="center">

# Video Mag

**Make the subtle visible — real-time Eulerian & phase-based video magnification, camera-based vibration analysis, and AI-assisted live tuning.**

[![Rust Desktop UI](https://img.shields.io/badge/Rust-egui%20%2B%20GStreamer-CE422B?logo=rust&logoColor=white)](desktop/)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.116-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![CUDA](https://img.shields.io/badge/GPU-PyTorch%20CUDA-76B900?logo=nvidia&logoColor=white)](https://pytorch.org/)
[![MCP](https://img.shields.io/badge/MCP-2.3%20stdio-11161E)](https://modelcontextprotocol.io/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

</div>

---

**Video Mag** turns an ordinary phone camera (or recorded video) into a local, sensor-free visual vibration lab with a native Rust desktop interface (`eframe`/`egui` + GStreamer GPU-textured playback). Stream live video over USB from an Android phone, amplify invisible micro-motions on GPU or CPU, sweep frequency bands live, track subpixel displacements on original frames, run per-machine ML diagnostics, and let an MCP-connected AI assistant tune preview settings safely alongside you.

### Contents

- [Highlights](#highlights)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Using the Four Workspaces](#using-the-four-workspaces)
- [AI-Assisted Tuning (MCP Server)](#ai-assisted-tuning-mcp-server)
- [Algorithms, Units & Honest Limits](#algorithms-units--honest-limits)
- [Project Structure](#project-structure)
- [REST API Overview](#rest-api-overview)
- [Verification & Tests](#verification--tests)
- [References & License](#references--license)

---

## Highlights

| Capability | What it does |
| --- | --- |
| **Native Rust Desktop UI** | Default interface (`desktop/`) built with `eframe`/`egui`, `egui_plot` interactive charts, bounded-shutdown live MJPEG streaming, and **GStreamer** GPU-textured synchronized playback (with `./run.sh --web` preserved for the legacy React + Vite browser UI). |
| **Live Camera Magnification** | Streams Galaxy S24 rear camera over USB (`scrcpy` → MKV pipe → FFmpeg) up to **60 FPS** with causal **Linear EVM** (CPU/CUDA), **Pulse-guided rPPG color** (POS/CHROM, CPU/CUDA), and **Riesz phase** (CUDA), plus a built-in synthetic demo source. |
| **Method A · Live Band Sweep** | Steps through frequency bands on the live feed, waits for causal filter settling, measures net motion in `(Target ROI − Reference ROI)`, and fills a real-time vibration-vs-frequency bar chart. |
| **Method B · Vibration Analysis** | Tracks subpixel H/V displacement on **original (non-magnified)** frames using coarse NCC + inverse-compositional Lucas-Kanade with 1D-edge aperture protection, subtracts camera shake via a stationary reference ROI, and computes Welch/FFT spectra, orbit plots, multi-run **RPM-vs-vibration** reports, and CSVs. |
| **Offline Crop Magnification** | Upload local MP4/MOV/MKV/AVI/M4V clips, mark a 4-point crop, stabilize it via ECC translation, and compare **Pulse-guided rPPG color** (multi-patch POS/CHROM, chrominance normalization, quality-gated gain, hue-preserving soft limiter), **Linear EVM** (causal or zero-phase color), or **Steerable-Pyramid Phase** at up to 3 gains side-by-side. |
| **ML Diagnostics** | Trains lightweight per-machine ML models (PyTorch CUDA on GPU, NumPy Adam fallback on CPU) on 14 windowed vibration features from saved Method B runs: **Denoising Autoencoder** anomaly detection (loss curve, anomaly timeline, 2D PCA cluster plot, explainable feature contributions), **Softmax MLP State Classifier** (chronological time-blocked holdout, confusion matrix, macro-F1, permutation importance, probability timeline), and **2D STFT Spectrogram + K-Means++** regime discovery. |
| **Locked-Down MCP Copilot** | 4-tool stdio MCP server sharing live state with the desktop/web UI over `127.0.0.1` — enforces backend validation, stale-revision locks (`HTTP 409`), rate limits, bounded image sampling, and zero shell/filesystem exposure. |

---

## Architecture

```mermaid
flowchart LR
    subgraph Input["Capture Sources"]
        S24["Android Phone (USB/ADB)\nscrcpy → MKV FIFO → FFmpeg"]
        DEMO["Synthetic Demo\n1.2 Hz color & motion"]
        CLIP["Recorded Clips\n30–240 FPS MP4/MOV"]
    end

    subgraph Backend["FastAPI Backend (127.0.0.1:8000)"]
        SESS["Live Session\nCUDA/CPU EVM · Riesz · Revision Lock"]
        REC["Async Recorder\nOriginal MP4 + Timestamps CSV"]
        SWP["Method A\nLive Band Sweep Engine"]
        ANA["Method B & ML\nSubpixel Tracker · Welch FFT · PyTorch/NumPy ML"]
    end

    subgraph Clients["Local Interfaces"]
        DESKTOP["Rust Desktop UI (default)\neframe/egui · GStreamer · egui_plot"]
        WEB["Legacy Web UI (--web)\nReact + Vite (127.0.0.1:5173)"]
        MCP["MCP Server (stdio)\n4 Locked-Down Tools"]
    end

    S24 --> SESS
    DEMO --> SESS
    SESS --> REC
    SESS --> SWP
    REC --> ANA
    CLIP --> ANA
    SESS <-->|HTTP & MJPEG| DESKTOP
    SWP <-->|HTTP| DESKTOP
    ANA <-->|HTTP, MP4 & CSV| DESKTOP
    SESS <-->|HTTP & MJPEG| WEB
    SWP <-->|HTTP| WEB
    ANA <-->|HTTP & CSV| WEB
    MCP <-->|Localhost HTTP| SESS
    MCP <-->|Localhost HTTP| SWP
```

All services bind exclusively to **`127.0.0.1`**. Because the MCP server talks to the same FastAPI process as the native desktop UI (or optional `--web` browser UI), every AI-driven setting update immediately syncs into the live sliders and audit log.

---

## Quick Start

### Prerequisites

- **Python 3.12+** (tested on 3.12 CUDA and 3.15 CPU)
- **Rust toolchain (`cargo` / `rustc`)** and **GStreamer 1.x** development libraries & playback plugins (`gstreamer`, `gst-plugins-base`, `gst-plugins-good`, `gst-plugins-bad` / `gst-libav`) for the default native Rust desktop UI
- **System binaries** (for live phone capture and video encoding): `ffmpeg`, plus `adb` and `scrcpy` (with `--video-source=camera` support)
- **Node.js** *(optional)* — only required if running the legacy React + Vite browser UI via `./run.sh --web`

### 1. Install Dependencies

```bash
# Backend (CPU)
python -m venv backend/.venv
backend/.venv/bin/python -m pip install -r backend/requirements.txt

# Native Rust Desktop UI (also built automatically by ./run.sh)
cargo build --release --manifest-path desktop/Cargo.toml

# Optional: Legacy Browser UI (--web fallback)
cd frontend && npm ci && cd ..
```

<details>
<summary><strong>Optional: Enable NVIDIA CUDA GPU acceleration (recommended for 60 FPS & Riesz phase)</strong></summary>

Create a separate Python 3.12 virtual environment at `backend/.venv-gpu` with CUDA-enabled PyTorch plus `backend/requirements.txt`:

```bash
python3.12 -m venv backend/.venv-gpu
backend/.venv-gpu/bin/python -m pip install -r backend/requirements.txt
backend/.venv-gpu/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

`./run.sh` automatically detects and prefers `backend/.venv-gpu/bin/python` when present. CUDA accelerates both the classical Gaussian/Laplacian/Riesz tensor math and ML Diagnostics training.

</details>

### 2. Launch the App

```bash
# Default: FastAPI backend + Native Rust Desktop UI
./run.sh

# Legacy fallback: FastAPI backend + React/Vite browser UI (http://127.0.0.1:5173)
./run.sh --web
```

`./run.sh` builds `desktop/target/release/videomag-desktop` (when `cargo` is installed), starts the FastAPI backend on `http://127.0.0.1:8000`, waits for readiness, and opens the native Rust window. Closing the desktop window or pressing `Ctrl+C` stops the backend cleanly. Runtime logs are written to `.runtime/backend.log` (and `.runtime/frontend.log` in `--web` mode).

---

## Using the Four Workspaces

### 1. Live Camera & Method A Band Sweep

1. **Connect a phone (or choose `Synthetic demo`):**
   - Enable **Developer options → USB debugging** on your Android phone (tested on Galaxy S24), connect via USB data cable, unlock, and accept the RSA prompt. Close any camera app already open on the phone.
   - Click **Refresh** → **Find lenses**, choose a lens, resolution (e.g. `1280x720`), and capture FPS (`30` or `60`), then click **Start capture**.
2. **Draw Live ROIs:**
   - Drag directly on the **Original** preview to place a blue **Target ROI** (e.g., motor housing) and an optional amber **Reference ROI** on a stationary background feature.
3. **Run a Live Band Sweep (Method A):**
   - Keep the machine at a steady speed, set `Start Hz`, `End Hz`, `Step Hz`, `Settle s`, `Measure s`, and `Gain`, then click **Run band sweep**.
   - The backend steps Linear EVM (`motion` mode) band-by-band, fills the live bar chart, and highlights the peak frequency band and equivalent RPM.
4. **Record for Method B or Demo Backup:**
   - Choose **`Original + timestamps`** (encodes clean non-magnified frames at CRF 14 + `_timestamps.csv` for FFT analysis) or **`Side-by-side backup`** (saves the `(original | amplified)` demo MP4).
   - After stopping, click **Analyze →** to jump directly into Vibration Analysis with that recording pre-loaded.

### 2. Vibration Analysis (Method B) & Multi-RPM Reports

1. Select any saved **Live recording** or **Upload a video clip** (30–240 FPS MP4/MOV/MKV/AVI/M4V — e.g., motorcycle handlebar/footpeg clips at different dashboard RPMs).
2. Draw a **Target ROI** on a textured point of the vibrating part and an optional **Reference ROI** on a stationary background region (wall, floor, stand) to subtract tripod/camera movement.
3. Fill in optional tags:
   - **Part / Location** (e.g. `Motor Housing`, `Handlebar`, `Footpeg`) — groups runs into separate series on the RPM-vs-Vibration chart.
   - **RPM** — draws a vertical `1× = RPM / 60 Hz` reference marker on the spectrum and adds the run to the RPM report.
   - **Capture FPS override** — leave blank for normal clips; enter `120` or `240` for phone slow-motion videos whose container metadata reports `30 FPS` playback.
   - **Start / End (s)** — optionally analyze individual speed steps inside one longer recording.
4. Inspect the **Welch/FFT spectrum**, **H/V displacement traces (px)**, **in-plane orbit trajectory**, **top peaks table**, and **RPM-vs-RMS report**, or export `trace.csv`, `spectrum.csv`, and `rpm-report.csv`.

> **Tip — Reading the spectrum:**
> - A peak at `RPM / 60 Hz` is the primary shaft frequency (`1×`).
> - Peaks at `2×`, `3×` are harmonics (on 4-stroke single-cylinder engines, `0.5×` is the combustion firing order).
> - Peaks that do not shift when speed changes typically indicate structural resonances or stand/camera modes.

### 3. Process a Video (Offline Magnified Comparison)

Upload a local video, click 4 points clockwise around the wrist/skin area of interest, optionally enable ECC translation stabilization, and generate synchronized original + up to 3 amplified comparison clips using:
- **Color · Pulse-guided (rPPG · POS/CHROM):** Feathered polygon skin mask with anti-glare suppression, multi-patch POS/CHROM extraction, 4-factor reliability scoring (SNR, patch coherence, chromatic purity, motion stability), pixel-wise chrominance normalization to reject lighting flicker, local quadrature reconstruction (preserving local perfusion and phase differences without synthetic overlays), optional zero-phase `sosfiltfilt`, quality-adaptive gain, and hue-preserving soft clipping protection.
- **Color · Linear EVM:** Causal or zero-phase Gaussian-pyramid Eulerian color magnification.
- **Motion · Linear EVM / Steerable Pyramid Phase:** Optional zero-phase `sosfiltfilt` for phase motion.

In the native Rust UI, completed clips play back synchronized side-by-side via **GStreamer** GPU textures with play/pause, frame stepping, loop, playback speed, and scrub controls.

### 4. ML Diagnostics

Run per-machine diagnostics directly on saved Method B vibration analyses:
- **Anomaly Detection (Denoising Autoencoder):** Train on one or more healthy baseline runs, evaluate a test run, and inspect the training loss curve, anomaly timeline, 2D PCA cluster scatter, and top contributing features.
- **State Classifier (Softmax MLP):** Assign labels to saved runs, train with chronological time-blocked holdout, and inspect macro-F1, confusion matrix, permutation feature importance, and optional prediction probability timelines.
- **Spectrogram & Regimes (STFT + K-Means++):** Visualize the 2D time-frequency spectrogram alongside discovered operating regimes.

---

## AI-Assisted Tuning (MCP Server)

With `./run.sh` running, connect any stdio-compatible MCP client (Antigravity, Claude Desktop, Gemini CLI, Cursor) to [`backend/mcp_server.py`](backend/mcp_server.py):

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

### Exposed Tools

| Tool | Purpose |
| --- | --- |
| `get_session_status` | Capture state, measured FPS, active band/gain/mode, `revision`, warnings, ROIs, audit log, and sweep status. |
| `get_preview_samples` | Returns `1–4` timestamped JPEG frames (`original` or `amplified`) as MCP image blocks alongside current metrics. |
| `set_preview_settings` | Applies validated `low`, `high`, `gain`, `mode`, or `method` updates (or `reset=true`) with a required `expected_revision` and audit `reason`. |
| `run_band_sweep` | Runs (or stops with `stop=true`) a live frequency band sweep and returns per-band scores and peak frequency. |

### Built-In Safety Guardrails

- **Localhost-only:** Rejects any `VIDEO_MAG_API_URL` other than `http://127.0.0.1` or `http://localhost`.
- **No shell or file access:** Exposes only the 4 preview/sweep tools above.
- **Backend validation:** Enforces `0 < low < high < FPS / 2`, gain bounds (`0–100` live, `1–40` sweep), bounded settle/measure times, and max 30 sweep bands.
- **Human-first concurrency (`HTTP 409`):** Every AI setting write requires `expected_revision`; if a human edits a slider first, the stale AI call is rejected and any active sweep aborts safely without overwriting human settings.
- **Rate limits & audit log:** Caps preview sample count (`≤ 4`) and call frequency, logs every AI/user/sweep edit with timestamp and reason, and provides a one-click **Reset** action.

---

## Algorithms, Units & Honest Limits

| Capture Rate | Nyquist Limit | Practical Usable Vibration Band | Typical Use Case |
| --- | --- | --- | --- |
| **30 FPS (Live)** | 15 Hz | **1 – 14 Hz** (60 – 840 RPM) | Slow geared motors, low-frequency structural shake |
| **60 FPS (Live)** | 30 Hz | **1 – 28 Hz** (60 – 1,680 RPM) | Variable-speed fans, medium-speed rigs |
| **240 FPS (Slow-Mo Clip)** | 120 Hz | **1 – 110 Hz** (60 – 6,600 RPM) | Motorcycle handlebars, footpegs, primary engine orders |

- **Pixel units:** Displacements and spectral amplitudes are reported in **pixels** on original frames. Physical millimetres require an in-plane calibration scale at the target plane.
- **Qualitative to semi-quantitative:** Not calibrated against an independent accelerometer or laser vibrometer.
- **Timing:** Live `scrcpy` → FFmpeg frames are timestamped by local monotonic arrival time (`_timestamps.csv`) rather than hardware camera sensor PTS. Method B checks arrival jitter and linearly resamples displacement traces onto a uniform time grid before computing the Welch spectrum.
- **Optical best practices:** Mount the phone on a surface mechanically decoupled from the vibrating machine, use steady flicker-free lighting (daylight or DC LED / `--camera-torch`), and keep gain conservative so clipping stays near `0%`.

---

## Project Structure

```text
video-mag/
├── run.sh                                  # Launches FastAPI (:8000) & native Rust UI by default (or Vite :5173 with --web)
├── README.md
├── desktop/                                # Default Native Rust Desktop UI (eframe/egui + GStreamer + egui_plot)
│   ├── Cargo.toml                          # eframe 0.31, egui_plot, gstreamer 0.23, reqwest, rfd, image
│   └── src/
│       ├── main.rs                         # GStreamer init & eframe native window entry point
│       ├── app.rs                          # App state, background polling, top navigation, workspace routing
│       ├── api.rs                          # Typed FastAPI HTTP client, multipart uploads, E2E live-backend tests
│       ├── models.rs                       # Serde request/response DTOs shared across all workspaces
│       ├── mjpeg.rs                        # Bounded-shutdown MJPEG stream reader & GPU texture uploader
│       ├── video_player.rs                 # GStreamer appsink GPU-textured multi-clip synchronized player
│       ├── charts.rs                       # Interactive egui_plot charts, confusion matrix & STFT spectrogram
│       ├── theme.rs                        # Deep Obsidian Lab palette, reusable UI widgets & fallback fonts
│       └── views/
│           ├── live.rs                     # Live Camera, ROI drag overlay, Method A band sweep & recording
│           ├── video.rs                    # Offline 4-point crop picker, processing & synchronized playback
│           ├── analysis.rs                 # Method B ROI picker, spectra, traces, orbit & multi-RPM report
│           └── ml.rs                       # ML Diagnostics (Autoencoder, State Classifier, STFT Regimes)
├── backend/
│   ├── requirements.txt                    # FastAPI, NumPy, SciPy, OpenCV, pyrtools, MCP 2.3
│   ├── requirements-dev.txt                # pytest, httpx
│   ├── mcp_server.py                       # Locked-down 4-tool stdio MCP server
│   ├── app/
│   │   ├── main.py                         # REST API, MJPEG streams, lifespan cleanup
│   │   ├── capture.py                      # Live Session, scrcpy/FFmpeg pipeline, revision locks, sample buffer
│   │   ├── recording.py                    # Async original/side-by-side MP4 + timestamps CSV writer
│   │   ├── sweep.py                        # Method A cancellable live band sweep engine
│   │   ├── analysis.py                     # Method B subpixel tracker, ref subtraction, Welch FFT, CSV reports
│   │   ├── ml_diagnostics.py               # Autoencoder anomaly, MLP state classifier & STFT K-Means++ regimes
│   │   ├── evm.py                          # CPU causal Gaussian/Laplacian Eulerian magnifier + demo source
│   │   ├── evm_cuda.py                     # PyTorch CUDA causal EVM magnifier
│   │   ├── pulse.py                        # Multi-patch POS/CHROM pulse-guided color (offline + live CPU/CUDA)
│   │   ├── riesz_cuda.py                   # PyTorch CUDA streaming Riesz phase magnifier
│   │   ├── phase.py                        # Offline complex steerable-pyramid phase magnifier
│   │   └── video_jobs.py                   # Offline crop stabilization & multi-gain video jobs
│   └── tests/
│       ├── test_evm.py                     # Identity, static stability, passband/stopband, subpixel response
│       ├── test_capture.py                 # Demo capture lifecycle & MJPEG preview checks
│       ├── test_pulse.py                   # rPPG pulse recovery, flicker rejection, local contrast, live/job E2E
│       ├── test_session_and_recording.py   # Timestamped recording, HTTP 409 revision locks, sample rate limits
│       ├── test_analysis.py                # Shake cancellation, 1D-edge aperture fix, 240 FPS slow-mo, RPM CSV
│       ├── test_ml_diagnostics.py          # Anomaly detection, state classifier & spectrogram regime checks
│       └── test_sweep_and_mcp.py           # Live sweep peak detection, mid-sweep human abort, MCP end-to-end
├── frontend/                               # Legacy Browser UI (optional, launched via ./run.sh --web)
│   ├── package.json                        # React 19, Vite 8, oxlint
│   └── src/
│       ├── App.jsx / App.css               # Workspace shell, live camera, ROI overlay, Method A sweep, AI sync
│       ├── VibrationAnalysis.jsx / .css    # Method B ROI picker, spectra, traces, trajectory, RPM report
│       ├── MLDiagnostics.jsx / .css        # ML Diagnostics web view (Autoencoder, Classifier, STFT Regimes)
│       ├── Charts.jsx                      # Zero-dependency SVG charts (bars, spectrum, trace, orbit, RPM)
│       ├── VideoWorkflow.jsx / .css        # Offline crop selection, stabilization & side-by-side comparison
│       └── FilterSettings.jsx              # Shared pyramid / Butterworth filter controls
└── ml/
    └── README.md                           # Reserved for optional future learned comparators
```

---

## REST API Overview

<details>
<summary><strong>Expand endpoint reference (FastAPI @ 127.0.0.1:8000)</strong></summary>

| Group | Endpoints |
| --- | --- |
| **Live Capture & Settings** | `GET /api/devices`, `GET /api/cameras?serial=…`, `GET /api/status`, `POST /api/start`, `POST /api/stop`, `PUT /api/settings`, `POST /api/settings/reset`, `PUT /api/rois`, `GET /api/preview/samples`, `GET /api/stream/{original\|amplified}` |
| **Live Recording** | `POST /api/recording/start`, `POST /api/recording/stop`, `GET /api/recordings`, `GET /api/recording/{id}`, `GET /api/recording/{id}/timestamps`, `GET /api/recording/{id}/preview` |
| **Method A · Band Sweep** | `POST /api/sweep/start`, `POST /api/sweep/stop`, `GET /api/sweep/status` |
| **Method B · Analysis** | `POST /api/analyses/upload`, `GET /api/analyses/uploads/{id}/preview`, `POST /api/analyses/run`, `GET /api/analyses`, `GET /api/analyses/{id}`, `DELETE /api/analyses/{id}`, `GET /api/analyses/{id}/csv/{trace\|spectrum}`, `GET /api/analyses/rpm-report.csv` |
| **ML Diagnostics** | `POST /api/ml/anomaly`, `POST /api/ml/classify`, `POST /api/ml/spectrogram` |
| **Offline Video Jobs** | `POST /api/video-jobs`, `GET /api/video-jobs/{id}`, `GET /api/video-jobs/{id}/files/{name}`, `DELETE /api/video-jobs/{id}` |

Interactive OpenAPI docs are available while running at `http://127.0.0.1:8000/docs`.

</details>

---

## Verification & Tests

```bash
# Rust desktop UI: strict lint, full unit + live-backend E2E tests, and release build
cargo clippy --manifest-path desktop/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path desktop/Cargo.toml -- --include-ignored
cargo build --release --manifest-path desktop/Cargo.toml

# Backend automated suite (36 tests: EVM, capture, pulse, recording, Method B, ML diagnostics, sweep, MCP)
PYTHONPATH=backend PYTHONDONTWRITEBYTECODE=1 backend/.venv/bin/python -m pytest backend/tests -q

# Optional: Legacy browser UI lint & production bundle
cd frontend && npm run lint && npm run build
```

All automated checks run offline against deterministic synthetic signals and the built-in `demo` source — no connected phone or hardware required.

---

## References & License

- Wu, H.-Y., Rubinstein, M., Shih, E., Guttag, J., Durand, F., & Freeman, W. (2012). [*Eulerian Video Magnification for Revealing Subtle Changes in the World*](https://people.csail.mit.edu/mrub/evm/). ACM Transactions on Graphics (SIGGRAPH).
- Wadhwa, N., Rubinstein, M., Durand, F., & Freeman, W. T. (2013–2014). *Phase-Based Video Motion Processing* & *Riesz Pyramids for Fast Phase-Based Video Magnification*.
- Genymobile [`scrcpy` Camera](https://github.com/Genymobile/scrcpy/blob/master/doc/camera.md) and [Recording](https://github.com/Genymobile/scrcpy/blob/master/doc/recording.md) documentation.

Licensed under the [GNU General Public License v3.0](LICENSE).
