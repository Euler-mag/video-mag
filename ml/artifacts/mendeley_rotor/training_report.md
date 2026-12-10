# Mendeley Rotor ML Training Report (`mendeley_rotor`)

- **ROI preset:** `mid_shaft` (auto-aligned per video to compensate for ~80 px camera framing shift on Unb2 / 4s-Unb1 / 6s-Unb1)
- **True capture rate:** `500.0 fps` (overrides 100 fps AVI container metadata)
- **Clips extracted:** `15` (9 steady-state, 6 ramp-up)
- **Window duration:** `0.45 s` (requested `0.5 s`)
- **ML Backend:** `NumPy CPU (MLP)`
- **Total pipeline time:** `2.35 s`

## 1. Optical Method B vs. Ground-Truth Eddy-Current Sensors

- **Steady-state RMS Pearson correlation (Optical Y vs. Sensor #4):** `0.9949`
- **Steady-state median frequency diff vs. sensor:** `0.244 Hz`
- **Empirical pixel-to-sensor scale:** `3.451 px / sensor-unit`

| Clip | Type | Exp 1× (Hz) | Optical Peak (Hz) | Optical RMS Y (px) | Ref Sensor | Sensor Peak (Hz) | Sensor S4 RMS |
| --- | --- | ---: | ---: | ---: | :---: | ---: | ---: |
| `1000rpm-Unb1` | steady | 16.67 | 16.602 | 0.0673 | S3 | 33.20 | 0.0211 |
| `1000rpm-Unb2` | steady | 16.67 | 16.602 | 0.0749 | S3 | 33.20 | 0.0229 |
| `1000rpm-Unb3` | steady | 16.67 | 33.447 | 0.0749 | S3 | 33.20 | 0.0216 |
| `2000rpm-Unb1` | steady | 33.33 | 33.447 | 0.4404 | S4 | 33.20 | 0.1295 |
| `2000rpm-Unb2` | steady | 33.33 | 33.447 | 0.5967 | S4 | 33.20 | 0.1678 |
| `2000rpm-Unb3` | steady | 33.33 | 33.447 | 0.5519 | S4 | 33.20 | 0.1573 |
| `3000rpm-Unb1` | steady | 50.00 | 50.049 | 0.0633 | S3 | 49.80 | 0.0346 |
| `3000rpm-Unb2` | steady | 50.00 | 50.049 | 0.0774 | S3 | 49.80 | 0.0179 |
| `3000rpm-Unb3` | steady | 50.00 | 50.049 | 0.0940 | S3 | 49.80 | 0.0393 |
| `4s-Unb1` | ramp | ramp | 35.645 | 0.2147 | S4 | 35.65 | 0.0352 |
| `4s-Unb2` | ramp | ramp | 35.645 | 0.2415 | S4 | 35.65 | 0.0331 |
| `4s-Unb3` | ramp | ramp | 35.645 | 0.2618 | S4 | 35.65 | 0.0484 |
| `6s-Unb1` | ramp | ramp | 35.645 | 0.2596 | S4 | 35.65 | 0.0385 |
| `6s-Unb2` | ramp | ramp | 35.4 | 0.2775 | S4 | 35.65 | 0.0389 |
| `6s-Unb3` | ramp | ramp | 35.645 | 0.3007 | S4 | 35.65 | 0.0517 |

## 2. Trained & Persisted Video Mag Checkpoints

| Model Name | Kind | Format | Architecture | File | Size (KB) |
| --- | --- | :---: | --- | --- | ---: |
| **Mendeley Rotor Speed Classifier (1000/2000/3000 RPM)** | `classifier` | `.npz` | Softmax MLP (14 → 16 → 3) | `ml/checkpoints/mendeley_rotor/e0ba725ffc95.npz` | 4.2 |
| **Mendeley Critical-Speed Resonance Classifier** | `classifier` | `.npz` | Softmax MLP (14 → 16 → 2) | `ml/checkpoints/mendeley_rotor/018c2ed4f367.npz` | 4.0 |
| **Mendeley Rotor Unbalance Classifier (Unb1/Unb2/Unb3)** | `classifier` | `.npz` | Softmax MLP (14 → 16 → 3) | `ml/checkpoints/mendeley_rotor/1a47d48754dd.npz` | 4.2 |
| **Mendeley Nominal 3000 RPM Unb1 Autoencoder** | `autoencoder` | `.npz` | Autoencoder (14 → 8 → 3 → 8 → 14) | `ml/checkpoints/mendeley_rotor/b0909d10dabe.npz` | 5.9 |
| **Mendeley Non-Resonant Baseline Autoencoder** | `autoencoder` | `.npz` | Autoencoder (14 → 8 → 3 → 8 → 14) | `ml/checkpoints/mendeley_rotor/5c94761fccd2.npz` | 6.4 |

## 3. Supervised Classification Benchmarks

### Steady-State Speed Classifier (1000 / 2000 / 3000 RPM)
- **Zero-overlap time-blocked holdout (Video Mag native):** Test Acc `100.0%`, Macro-F1 `100.0%` (`18` train / `9` test windows)
- **Unseen-video CV (Leave-One-condition-Out (3 folds, zero video leakage)):** Window Acc `100.0%`, Macro-F1 `100.0%`, **Video-level Acc `100.0%`**
- **Top permutation features:** `peak_hz` (100.0%), `spectral_centroid` (40.5%), `p2p_x` (15.8%)

### Critical-Speed Resonance Fault Classifier (Normal vs. 2000 RPM Resonance)
- **Zero-overlap time-blocked holdout (Video Mag native):** Test Acc `100.0%`, Macro-F1 `100.0%` (`18` train / `9` test windows)
- **Unseen-video CV (Leave-One-condition-Out (3 folds, zero video leakage)):** Window Acc `93.8%`, Macro-F1 `93.3%`, **Video-level Acc `100.0%`**
- **Top permutation features:** `rms_y` (100.0%), `p2p_y` (64.3%), `peak_amp` (31.0%)

### Unbalance Condition Classifier (Unb1 / Unb2 / Unb3, Steady-State)
- **Zero-overlap time-blocked holdout (Video Mag native):** Test Acc `100.0%`, Macro-F1 `100.0%` (`18` train / `9` test windows)
- **Unseen-video CV (Leave-One-speed_class-Out (3 folds, zero video leakage)):** Window Acc `35.8%`, Macro-F1 `30.9%`, **Video-level Acc `33.3%`**
- **Top permutation features:** `p2p_x` (100.0%), `high_band_ratio` (84.3%), `rms_x` (44.7%)

## 4. Unsupervised Anomaly Autoencoder Evaluation (Inference-Only Across All 15 Clips)

### Nominal 3000 RPM Unb1 Autoencoder
- **Baseline:** `3000rpm-Unb1` · Threshold: `0.3524` · Final loss: `0.00095`

| Clip | Verdict | Anomaly % | Mean MSE | Max MSE | Top Contributing Feature |
| --- | :---: | ---: | ---: | ---: | --- |
| `1000rpm-Unb1` | `anomaly_detected` | 100.0% | 1.1848 | 1.2032 | `spectral_centroid` |
| `1000rpm-Unb2` | `anomaly_detected` | 100.0% | 2.1589 | 2.2031 | `peak_hz` |
| `1000rpm-Unb3` | `anomaly_detected` | 100.0% | 1.2259 | 1.2860 | `spectral_centroid` |
| `2000rpm-Unb1` | `anomaly_detected` | 100.0% | 23.0623 | 23.1493 | `p2p_y` |
| `2000rpm-Unb2` | `anomaly_detected` | 100.0% | 38.5895 | 38.6663 | `p2p_y` |
| `2000rpm-Unb3` | `anomaly_detected` | 100.0% | 35.2135 | 35.3466 | `p2p_y` |
| `3000rpm-Unb1` | `normal` | 0.0% | 0.0010 | 0.0016 | `crest_factor` |
| `3000rpm-Unb2` | `anomaly_detected` | 100.0% | 0.4527 | 0.5172 | `xy_anisotropy` |
| `3000rpm-Unb3` | `anomaly_detected` | 100.0% | 0.9074 | 0.9360 | `xy_anisotropy` |
| `4s-Unb1` | `anomaly_detected` | 61.9% | 6.0671 | 42.8342 | `p2p_y` |
| `4s-Unb2` | `anomaly_detected` | 100.0% | 6.7553 | 42.8449 | `p2p_y` |
| `4s-Unb3` | `anomaly_detected` | 100.0% | 7.3812 | 42.9107 | `p2p_y` |
| `6s-Unb1` | `anomaly_detected` | 85.9% | 7.5830 | 42.7724 | `p2p_y` |
| `6s-Unb2` | `anomaly_detected` | 100.0% | 8.0805 | 42.8702 | `p2p_y` |
| `6s-Unb3` | `anomaly_detected` | 100.0% | 8.1317 | 42.9173 | `p2p_y` |

### Non-Resonant Baseline Autoencoder (1000 + 3000 RPM Unb1)
- **Baseline:** `1000rpm-Unb1, 3000rpm-Unb1` · Threshold: `0.355` · Final loss: `0.00209`

| Clip | Verdict | Anomaly % | Mean MSE | Max MSE | Top Contributing Feature |
| --- | :---: | ---: | ---: | ---: | --- |
| `1000rpm-Unb1` | `normal` | 0.0% | 0.0022 | 0.0033 | `kurtosis` |
| `1000rpm-Unb2` | `anomaly_detected` | 77.8% | 0.3919 | 0.4615 | `peak_hz` |
| `1000rpm-Unb3` | `normal` | 0.0% | 0.0617 | 0.0850 | `xy_anisotropy` |
| `2000rpm-Unb1` | `anomaly_detected` | 100.0% | 22.1445 | 22.2441 | `p2p_y` |
| `2000rpm-Unb2` | `anomaly_detected` | 100.0% | 38.0762 | 38.1508 | `peak_amp` |
| `2000rpm-Unb3` | `anomaly_detected` | 100.0% | 34.9185 | 35.0526 | `peak_amp` |
| `3000rpm-Unb1` | `normal` | 0.0% | 0.0019 | 0.0036 | `crest_factor` |
| `3000rpm-Unb2` | `anomaly_detected` | 100.0% | 0.5247 | 0.6075 | `xy_anisotropy` |
| `3000rpm-Unb3` | `anomaly_detected` | 100.0% | 0.9247 | 0.9570 | `xy_anisotropy` |
| `4s-Unb1` | `anomaly_detected` | 61.9% | 5.3173 | 42.4593 | `p2p_y` |
| `4s-Unb2` | `anomaly_detected` | 100.0% | 6.0247 | 42.4691 | `p2p_y` |
| `4s-Unb3` | `anomaly_detected` | 100.0% | 6.5370 | 42.6527 | `p2p_y` |
| `6s-Unb1` | `anomaly_detected` | 85.9% | 6.3850 | 42.3031 | `p2p_y` |
| `6s-Unb2` | `anomaly_detected` | 100.0% | 7.0552 | 42.5575 | `p2p_y` |
| `6s-Unb3` | `anomaly_detected` | 100.0% | 7.1725 | 42.6575 | `p2p_y` |

## 5. Ramp-Up STFT Spectrogram & K-Means++ Regime Discovery

| Ramp Clip | Duration (s) | k | Silhouette | Quiet Regime (RMS / Peak Hz) | Peak/Resonance Regime (RMS / Peak Hz) |
| --- | ---: | :---: | ---: | --- | --- |
| `4s-Unb1` | 7.44 | 3 | 0.505 | 0.0647 px / 49.8 Hz (41.3%) | 0.5082 px / 34.7 Hz (15.2%) |
| `4s-Unb2` | 7.34 | 3 | 0.506 | 0.0627 px / 9.9 Hz (20.0%) | 0.6161 px / 35.0 Hz (13.3%) |
| `4s-Unb3` | 8.23 | 3 | 0.613 | 0.0071 px / 6.8 Hz (9.8%) | 0.7033 px / 35.0 Hz (11.8%) |
| `6s-Unb1` | 7.52 | 3 | 0.322 | 0.0839 px / 41.6 Hz (29.8%) | 0.6677 px / 35.0 Hz (12.8%) |
| `6s-Unb2` | 7.61 | 3 | 0.380 | 0.0738 px / 49.5 Hz (21.3%) | 0.7695 px / 35.2 Hz (10.6%) |
| `6s-Unb3` | 8.23 | 3 | 0.481 | 0.0423 px / 7.8 Hz (31.4%) | 0.8164 px / 34.8 Hz (11.8%) |

## 6. Steady-State Classifier Generalization on Unseen Transient Ramp-Ups

| Ramp Clip | Resonance Windows Detected | Total Windows | Resonance Time Span (s) | Speed Trajectory Counts |
| --- | ---: | ---: | :---: | --- |
| `4s-Unb1` | 7 | 63 | 2.91–3.58 | 1000 RPM: 23, 2000 RPM: 9, 3000 RPM: 31 |
| `4s-Unb2` | 7 | 62 | 2.69–3.36 | 1000 RPM: 17, 2000 RPM: 10, 3000 RPM: 35 |
| `4s-Unb3` | 8 | 70 | 3.70–4.48 | 1000 RPM: 30, 2000 RPM: 11, 3000 RPM: 29 |
| `6s-Unb1` | 10 | 64 | 4.14–5.15 | 1000 RPM: 39, 2000 RPM: 10, 3000 RPM: 15 |
| `6s-Unb2` | 10 | 64 | 3.92–4.93 | 1000 RPM: 24, 2000 RPM: 12, 3000 RPM: 28 |
| `6s-Unb3` | 10 | 70 | 4.37–5.38 | 1000 RPM: 29, 2000 RPM: 13, 3000 RPM: 28 |
