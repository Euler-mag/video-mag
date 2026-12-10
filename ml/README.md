# Video Mag — Offline ML Training & Dataset Pipeline (`ml/`)

This directory implements the reproducible offline dataset ingestion, Method B optical feature extraction, eddy-current sensor cross-validation, neural model training, and Video Mag checkpoint export pipeline.

Every checkpoint trained here uses the exact 14-feature representation and checkpoint schema expected by [`backend/app/ml_diagnostics.py`](../backend/app/ml_diagnostics.py), so trained models are immediately available for inference in Video Mag's **ML Diagnostics → Saved Models** tab and `POST /api/ml/models/{id}/predict` REST endpoint.

---

## Directory Structure

```text
ml/
├── __init__.py
├── README.md
├── datasets/
│   ├── __init__.py
│   ├── base.py                 # Pluggable DatasetAdapter & VideoSample interfaces
│   ├── event_io.py             # Prophesee Event2D .dat binary I/O, LDV .txt parser & trace builder
│   ├── mendeley_rotor.py       # Mendeley 500 fps Rotor dataset + auto-aligned ROI detector
│   ├── xjtu_dv_beam.py         # XJTU-DV-Beam event-camera H-beam + LDV ground-truth adapter
│   └── xjtu_dv_rotor.py        # XJTU-DV-Rotor event-camera bearing fault dataset adapter
├── extract.py                  # Parallel Method B / event-stream tracking & sensor CV
├── train.py                    # End-to-end training, LOO-group CV, STFT regimes & export CLI
├── checkpoints/
│   ├── mendeley_rotor/         # 5 persisted Mendeley Rotor checkpoints
│   ├── xjtu_dv_beam/           # 3 persisted XJTU-DV-Beam checkpoints
│   └── xjtu_dv_rotor/          # 5 persisted XJTU-DV-Rotor checkpoints
└── artifacts/
    ├── mendeley_rotor/         # Extraction manifest + JSON/Markdown training & validation reports
    ├── xjtu_dv_beam/           # Extraction manifest + LDV validation & training reports
    └── xjtu_dv_rotor/          # Extraction manifest + bearing fault training reports
```

---

## Quick Start

Run the full Mendeley Rotor extraction + training + cross-validation pipeline:

```bash
# Train any dataset individually or all 3 datasets together:
backend/.venv-gpu/bin/python -m ml.train --dataset mendeley --roi-preset mid_shaft --workers 8
backend/.venv-gpu/bin/python -m ml.train --dataset xjtu_dv_beam --workers 8
backend/.venv-gpu/bin/python -m ml.train --dataset xjtu_dv_rotor --workers 8
backend/.venv-gpu/bin/python -m ml.train --dataset all --workers 8
```

Options:
- `--dataset {mendeley,xjtu_dv_beam,xjtu_dv_rotor,all}` — dataset adapter(s) to train or install checkpoints for.
- `--roi-preset {mid_shaft,disk_top,collar,right_shaft}` — landmark ROI preset for Mendeley (default: `mid_shaft`, auto-aligned per clip on frame 0).
- `--window-s` — sliding window duration in seconds (`0.25–8.0` s; defaults to `0.5` s for Mendeley and `1.0` s for XJTU-DV).
- `--workers N` — worker processes for parallel extraction.
- `--overwrite` — re-extract traces even if cached in `.runtime/analyses/runs/`.
- `--install-checkpoints` — copy checked-in `ml/checkpoints/<dataset>/` models into `.runtime/ml_models/` without retraining (for fresh checkouts).

Install all 13 pre-trained checkpoints directly into `.runtime/ml_models/` without needing raw videos/event streams:

```bash
backend/.venv-gpu/bin/python -m ml.train --dataset all --install-checkpoints
```

Probe auto-aligned ROI geometry & sensor ground truth without training:

```bash
backend/.venv-gpu/bin/python -m ml.datasets.mendeley_rotor
```

---

## Trained Dataset 1: Mendeley Rotor Vibration Displacement Dataset

- **Source:** [DOI 10.17632/47y7rwc2yg.1](https://doi.org/10.17632/47y7rwc2yg.1) (Xi'an Jiaotong University single-disk, dual-span rotor test rig).
- **Recordings:** 15 Phantom high-speed camera `.avi` clips (`1280×800`, true `500 fps`, container header `100 fps` overridden via `capture_fps=500.0`) paired with 4-channel `1000 sps` eddy-current displacement sensor `.csv` files:
  - 9 steady-state runs (`1000`, `2000`, `3000` RPM × `Unb1`, `Unb2`, `Unb3`)
  - 6 ramp-up runs (`4s` and `6s` from `0 → 3000` RPM × `Unb1`, `Unb2`, `Unb3`, crossing first critical speed at `~35.6 Hz`)
- **Camera Shift Compensation:** Frame inspection revealed an ~80 px (~10% frame height) vertical camera framing shift on `Unb2`, `4s-Unb1`, and `6s-Unb1` clips compared to `Unb1`/`Unb3`. `detect_rotor_geometry()` automatically locates the horizontal mid-span shaft, rotor disk top edge, collar, and stationary magnetic base on frame 0 of every clip so optical tracking always targets the exact same physical landmark.

### Key Results (see [`artifacts/mendeley_rotor/training_report.md`](artifacts/mendeley_rotor/training_report.md))

- **Optical Method B vs. Eddy-Current Sensor #4 Validation:**
  - Steady-state RMS Pearson correlation: **`r = 0.9949`**
  - Steady-state median peak frequency error: **`0.244 Hz`**
  - Ramp-up critical speed recovery: **`35.645 Hz`** optical vs. **`35.65 Hz`** eddy-current sensor
- **Persisted Checkpoints** (saved to both `ml/checkpoints/mendeley_rotor/` and `.runtime/ml_models/`):
  1. **Mendeley Rotor Speed Classifier (1000/2000/3000 RPM)** — `100.0%` zero-overlap chronological holdout (`18` train / `9` test windows), **`100.0%` Leave-One-Condition-Out unseen-video CV** (`9/9` unseen videos, `81/81` windows); tracks `1000 → 2000 → 3000 RPM` across all 6 unseen ramp-up sweeps.
  2. **Mendeley Critical-Speed Resonance Classifier** — `100.0%` zero-overlap chronological holdout, **`93.8%` window / `100.0%` video-level Leave-One-Condition-Out unseen-video CV**; detects the critical-speed passage on all 6 unseen ramp-up sweeps (`7–8` windows / `~0.7s` on `4s` ramps, `10` windows / `~1.0s` on `6s` ramps).
  3. **Mendeley Rotor Unbalance Classifier (Unb1/Unb2/Unb3)** — `100.0%` zero-overlap chronological holdout at known speeds; **`35.8%` window / `33.3%` video-level Leave-One-Speed-Out CV** *(honest limitation: unbalance amplitude jumps ~8× at the 2000 RPM resonance, so raw amplitude features do not generalize zero-shot to unseen speeds without multi-speed training data)*.
  4. **Mendeley Nominal 3000 RPM Unb1 Autoencoder** — Unsupervised denoising autoencoder trained solely on `3000rpm-Unb1`. Mean MSE increases monotonically with unbalance (`0.0010` Unb1 → `0.4527` Unb2 → `0.9074` Unb3; `6.07 < 6.76 < 7.38` on 4s ramps; `7.58 < 8.08 < 8.13` on 6s ramps) and surges to `23.1–38.6` (65×–110× above threshold `0.3524`) at 2000 RPM critical resonance.
  5. **Mendeley Non-Resonant Baseline Autoencoder** — Trained on `1000rpm-Unb1` + `3000rpm-Unb1`; flags 100% of resonant `2000 RPM` clips and critical-speed ramp passages.
- **STFT + K-Means++ Regime Discovery (Ramp-Ups):** Unsupervised segmentation cleanly isolates the `~35 Hz` critical-speed resonance regime on all 6 ramp clips with monotonic peak RMS across unbalance levels (`4s: 0.508 < 0.616 < 0.703 px`; `6s: 0.668 < 0.770 < 0.816 px`).

### Backend Format Note (`.pt` vs `.npz`)

`backend/app/ml_diagnostics.py` automatically selects PyTorch CUDA/CPU (`.pt`) when `torch` is installed in the active Python environment, and falls back to exact NumPy Adam backpropagation (`.npz` + `.json`) otherwise. Both formats are natively supported by Video Mag's backend API and native Rust desktop UI. If PyTorch CUDA is installed into `backend/.venv-gpu`, re-running `ml.train` automatically exports `.pt` checkpoints.

---

## Trained Dataset 2: XJTU-DV-Beam (Event-Camera H-Beam Vibration)

- **Source:** Prophesee `1280×720` event-camera `.dat` streams (`30` clips under `XJTU-DV-Beam/DV/`) paired with `256 Hz` Laser Doppler Vibrometer velocity `.txt` ground truth (`XJTU-DV-Beam/LDV/`):
  - 2 ambient lighting conditions (`Off` vs. `On` with 100 Hz AC lighting flicker) × 3 camera bias/sensitivity setups (`set1`, `set2`, `set3`) × 5 hammer-impact trials (`trail1..5`, cleanly matching upstream typo `On_set1_trai4.dat` → `On_set1_trail4.txt`).
- **Key Results (see [`artifacts/xjtu_dv_beam/training_report.md`](artifacts/xjtu_dv_beam/training_report.md)):**
  - **Optical Event-Camera vs. LDV Ground Truth:** Median peak frequency error **`0.25 Hz`**, **`86.7%` (26/30)** within `±0.5 Hz` of the `~6.75–6.88 Hz` first bending mode (only 4 high-sensitivity `On_set3` trials are dominated by the 100 Hz ambient light flicker).
  - **Persisted Checkpoints** (`ml/checkpoints/xjtu_dv_beam/` + `.runtime/ml_models/`):
    1. **XJTU-DV-Beam Lighting Classifier (Off/On)** — `96.0%` zero-overlap holdout, `83.3%` video-level Leave-One-Setup-Out CV.
    2. **XJTU-DV-Beam Bias Setup Classifier (Set 1/2/3)** — `90.0%` video-level Leave-One-Trial-Out CV.
    3. **XJTU-DV-Beam Clean Baseline Autoencoder (Off Set1)** — flags **15/15 (`100%`)** of `Lights On` trials as `anomaly_detected` while keeping all `Off_set1`/`Off_set2` trials `normal`.

---

## Trained Dataset 3: XJTU-DV-Rotor (Event-Camera Bearing Fault Diagnosis)

- **Source:** Prophesee `640×480` event-camera `.dat` streams (`24` clips under `XJTU-DV-Rotor/Data/`) across 4 bearing health classes (`Healthy`, `Ball`, `Inner`, `Outer`) × 2 speeds (`1000 RPM` / `2000 RPM`) × 3 viewing angles (`angle1`, `angle2`, `angle3`), binned at `1000 Hz` (`1 ms` slices, Nyquist `500 Hz`, uniform `9.0 s` / `9001` samples per clip). Repairs both the mid-stream `2^24 µs` (~16.78 s) hardware clock jump and ~4 ms packet timestamp disorder present in `Ball` recordings without breaking `(t, x, y, p)` pairing.
- **Key Results (see [`artifacts/xjtu_dv_rotor/training_report.md`](artifacts/xjtu_dv_rotor/training_report.md)):**
  - **Shaft 1× Frequency Recovery:** Median peak frequency error **`0.117 Hz`** across all 24 recordings (`16.60–16.85 Hz` vs `16.67 Hz` at 1000 RPM; `33.45 Hz` vs `33.33 Hz` at 2000 RPM).
  - **Persisted Checkpoints** (`ml/checkpoints/xjtu_dv_rotor/` + `.runtime/ml_models/`):
    1. **XJTU-DV-Rotor Bearing Fault Classifier (4-Class)** — **`94.4%`** zero-overlap chronological holdout (`480` train / `216` test balanced windows, `94.5%` Macro-F1); `33.3%` video-level Leave-One-Angle-Out CV *(honest limitation: camera perspective changes raw displacement scale 2–3× across `angle1/2/3`)*.
    2. **XJTU-DV-Rotor Health Binary Classifier (Healthy vs Faulty)** — **`98.6%`** zero-overlap holdout (`98.2%` Macro-F1); `41.7%` video-level Leave-One-Angle-Out CV.
    3. **XJTU-DV-Rotor Speed Classifier (1000/2000 RPM)** — **`100.0%`** holdout, **`100.0%`** Leave-One-Fault-Out unseen-fault CV, **`95.8%`** video-level Leave-One-Angle-Out unseen-viewpoint CV.
    4. **XJTU-DV-Rotor Healthy Baseline Autoencoder (All Speeds)** — trained strictly on all 6 `Healthy` recordings (`0.0%` false-positive rate on healthy baseline).
    5. **XJTU-DV-Rotor Healthy 1000 RPM Autoencoder** — trained strictly on `Healthy 1000 RPM`, flagging **100%** of `2000 RPM` speed shifts (`MSE 3.3–4.5` vs `0.005–0.016` baseline).
