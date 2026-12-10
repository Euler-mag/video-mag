# XJTU-DV-Rotor Event-Camera Bearing Fault ML Training Report (`xjtu_dv_rotor`)

- **Sampling rate:** `1000.0 Hz` (1 ms event slices; Nyquist `500 Hz`)
- **Clips extracted:** `24` (4 classes: Healthy / Ball / Inner / Outer × 2 speeds × 3 camera angles)
- **Window duration:** `1.0 s` (requested `1.0 s`)
- **ML Backend:** `NumPy CPU (MLP)`
- **Total pipeline time:** `30.03 s`

## 1. Extracted Optical Signal Summary (All 24 Recordings)

| Clip | Fault Class | Angle | RPM | Exp 1× (Hz) | Peak Hz | RMS X (px) | RMS Y (px) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `angle1_Ball_1000` | Ball | angle1 | 1000 | 16.67 | 16.602 | 65.4946 | 24.9288 |
| `angle2_Ball_1000` | Ball | angle2 | 1000 | 16.67 | 16.602 | 94.7468 | 27.9912 |
| `angle3_Ball_1000` | Ball | angle3 | 1000 | 16.67 | 16.602 | 65.3023 | 19.2557 |
| `angle1_Ball_2000` | Ball | angle1 | 2000 | 33.33 | 33.447 | 40.0397 | 24.7519 |
| `angle2_Ball_2000` | Ball | angle2 | 2000 | 33.33 | 33.447 | 87.7539 | 26.0742 |
| `angle3_Ball_2000` | Ball | angle3 | 2000 | 33.33 | 33.447 | 72.0135 | 17.1357 |
| `angle1_Healthy_1000` | Healthy | angle1 | 1000 | 16.67 | 16.846 | 49.1794 | 30.4047 |
| `angle2_Healthy_1000` | Healthy | angle2 | 1000 | 16.67 | 16.846 | 87.15 | 28.3358 |
| `angle3_Healthy_1000` | Healthy | angle3 | 1000 | 16.67 | 16.846 | 56.8409 | 20.8937 |
| `angle1_Healthy_2000` | Healthy | angle1 | 2000 | 33.33 | 33.447 | 33.5403 | 25.5522 |
| `angle2_Healthy_2000` | Healthy | angle2 | 2000 | 33.33 | 33.447 | 77.1486 | 15.9907 |
| `angle3_Healthy_2000` | Healthy | angle3 | 2000 | 33.33 | 33.447 | 68.4475 | 11.8241 |
| `angle1_Inner_1000` | Inner | angle1 | 1000 | 16.67 | 16.602 | 52.2837 | 34.4801 |
| `angle2_Inner_1000` | Inner | angle2 | 1000 | 16.67 | 16.602 | 76.3103 | 41.0306 |
| `angle3_Inner_1000` | Inner | angle3 | 1000 | 16.67 | 16.602 | 51.1042 | 25.0936 |
| `angle1_Inner_2000` | Inner | angle1 | 2000 | 33.33 | 33.447 | 35.5864 | 25.0123 |
| `angle2_Inner_2000` | Inner | angle2 | 2000 | 33.33 | 33.447 | 80.6644 | 24.3882 |
| `angle3_Inner_2000` | Inner | angle3 | 2000 | 33.33 | 33.447 | 56.2526 | 17.9685 |
| `angle1_Outer_1000` | Outer | angle1 | 1000 | 16.67 | 16.602 | 57.4407 | 25.4369 |
| `angle2_Outer_1000` | Outer | angle2 | 1000 | 16.67 | 16.602 | 93.6294 | 26.4017 |
| `angle3_Outer_1000` | Outer | angle3 | 1000 | 16.67 | 16.602 | 79.7724 | 21.5361 |
| `angle1_Outer_2000` | Outer | angle1 | 2000 | 33.33 | 33.447 | 33.7357 | 23.8241 |
| `angle2_Outer_2000` | Outer | angle2 | 2000 | 33.33 | 33.447 | 93.0238 | 23.4047 |
| `angle3_Outer_2000` | Outer | angle3 | 2000 | 33.33 | 33.447 | 79.179 | 15.4411 |

## 2. Trained & Persisted Video Mag Checkpoints

| Model Name | Kind | Format | Architecture | File | Size (KB) |
| --- | --- | :---: | --- | --- | ---: |
| **XJTU-DV-Rotor Bearing Fault Classifier (4-Class)** | `classifier` | `.npz` | Softmax MLP (14 → 16 → 4) | `ml/checkpoints/xjtu_dv_rotor/c1ea72a3a3d0.npz` | 4.3 |
| **XJTU-DV-Rotor Health Binary Classifier (Healthy vs Faulty)** | `classifier` | `.npz` | Softmax MLP (14 → 16 → 2) | `ml/checkpoints/xjtu_dv_rotor/e7b04ee6af9a.npz` | 4.0 |
| **XJTU-DV-Rotor Speed Classifier (1000/2000 RPM)** | `classifier` | `.npz` | Softmax MLP (14 → 16 → 2) | `ml/checkpoints/xjtu_dv_rotor/1530dd4f593f.npz` | 4.0 |
| **XJTU-DV-Rotor Healthy Baseline Autoencoder (All Speeds)** | `autoencoder` | `.npz` | Autoencoder (14 → 8 → 3 → 8 → 14) | `ml/checkpoints/xjtu_dv_rotor/ad64c49f1e9d.npz` | 16.3 |
| **XJTU-DV-Rotor Healthy 1000 RPM Autoencoder** | `autoencoder` | `.npz` | Autoencoder (14 → 8 → 3 → 8 → 14) | `ml/checkpoints/xjtu_dv_rotor/9bfd2d7b1424.npz` | 10.9 |

## 3. Supervised Bearing Fault & Speed Classification Benchmarks

### Bearing Fault Classifier (Healthy / Ball / Inner / Outer)
- **Zero-overlap time-blocked holdout:** Test Acc `94.4%`, Macro-F1 `94.5%` (`480` train / `216` test windows)
- **Unseen-viewpoint CV (Leave-One-angle-Out (3 folds, zero video leakage)):** Window Acc `32.8%`, Macro-F1 `32.0%`, **Video-level Acc `33.3%`**
- **Top permutation features:** `p2p_y` (100.0%), `rms_y` (76.9%), `spectral_entropy` (65.8%)

### Bearing Health Binary Classifier (Healthy vs. Faulty)
- **Zero-overlap time-blocked holdout:** Test Acc `98.6%`, Macro-F1 `98.2%` (`480` train / `216` test windows)
- **Unseen-viewpoint CV (Leave-One-angle-Out (3 folds, zero video leakage)):** Window Acc `46.8%`, Macro-F1 `44.6%`, **Video-level Acc `41.7%`**
- **Top permutation features:** `p2p_y` (100.0%), `low_band_ratio` (73.2%), `spectral_entropy` (68.0%)

### Rotor Speed Classifier (1000 / 2000 RPM)
- **Zero-overlap time-blocked holdout:** Test Acc `100.0%`, Macro-F1 `100.0%` (`480` train / `216` test windows)
- **Unseen-viewpoint CV (Leave-One-angle-Out (3 folds, zero video leakage)):** Window Acc `95.6%`, Macro-F1 `95.6%`, **Video-level Acc `95.8%`**
- **Secondary CV (Leave-One-fault_class-Out (4 folds, zero video leakage)):** Window Acc `100.0%`, Macro-F1 `100.0%`, **Video-level Acc `100.0%`**
- **Top permutation features:** `peak_hz` (100.0%), `spectral_centroid` (4.3%), `spectral_entropy` (2.9%)

## 4. Unsupervised Healthy-Baseline Anomaly Autoencoders (All 24 Clips)

### Healthy Baseline Autoencoder (All Angles & Speeds)
- **Baseline:** `angle1_Healthy_1000, angle2_Healthy_1000, angle3_Healthy_1000, angle1_Healthy_2000, angle2_Healthy_2000, angle3_Healthy_2000` · Threshold: `0.4138` · Final loss: `0.01573`

| Clip | Fault | RPM | Verdict | Anomaly % | Mean MSE | Max MSE | Top Feature |
| --- | :---: | ---: | :---: | ---: | ---: | ---: | --- |
| `angle1_Ball_1000` | Ball | 1000 | `borderline` | 15.2% | 0.2547 | 0.4605 | `peak_amp` |
| `angle2_Ball_1000` | Ball | 1000 | `normal` | 0.0% | 0.0834 | 0.1477 | `p2p_y` |
| `angle3_Ball_1000` | Ball | 1000 | `normal` | 0.0% | 0.2325 | 0.2969 | `spectral_centroid` |
| `angle1_Ball_2000` | Ball | 2000 | `normal` | 0.0% | 0.1142 | 0.1379 | `spectral_centroid` |
| `angle2_Ball_2000` | Ball | 2000 | `normal` | 0.0% | 0.2325 | 0.3948 | `rms_y` |
| `angle3_Ball_2000` | Ball | 2000 | `normal` | 0.0% | 0.1872 | 0.2480 | `spectral_centroid` |
| `angle1_Healthy_1000` | Healthy | 1000 | `normal` | 0.0% | 0.0139 | 0.0427 | `kurtosis` |
| `angle2_Healthy_1000` | Healthy | 1000 | `normal` | 0.0% | 0.0285 | 0.0929 | `p2p_y` |
| `angle3_Healthy_1000` | Healthy | 1000 | `normal` | 0.0% | 0.0037 | 0.0149 | `p2p_y` |
| `angle1_Healthy_2000` | Healthy | 2000 | `normal` | 0.0% | 0.0178 | 0.0665 | `crest_factor` |
| `angle2_Healthy_2000` | Healthy | 2000 | `normal` | 0.0% | 0.0112 | 0.0264 | `spectral_centroid` |
| `angle3_Healthy_2000` | Healthy | 2000 | `normal` | 0.0% | 0.0082 | 0.0174 | `p2p_y` |
| `angle1_Inner_1000` | Inner | 1000 | `normal` | 0.0% | 0.2897 | 0.3736 | `spectral_centroid` |
| `angle2_Inner_1000` | Inner | 1000 | `anomaly_detected` | 84.8% | 0.4404 | 0.5230 | `rms_y` |
| `angle3_Inner_1000` | Inner | 1000 | `normal` | 0.0% | 0.2720 | 0.3212 | `spectral_centroid` |
| `angle1_Inner_2000` | Inner | 2000 | `normal` | 0.0% | 0.0549 | 0.1302 | `spectral_centroid` |
| `angle2_Inner_2000` | Inner | 2000 | `normal` | 0.0% | 0.0960 | 0.1038 | `rms_y` |
| `angle3_Inner_2000` | Inner | 2000 | `anomaly_detected` | 100.0% | 0.6736 | 0.8264 | `crest_factor` |
| `angle1_Outer_1000` | Outer | 1000 | `normal` | 0.0% | 0.1287 | 0.1992 | `kurtosis` |
| `angle2_Outer_1000` | Outer | 1000 | `normal` | 0.0% | 0.0895 | 0.1433 | `p2p_y` |
| `angle3_Outer_1000` | Outer | 1000 | `normal` | 0.0% | 0.0401 | 0.0608 | `rms_y` |
| `angle1_Outer_2000` | Outer | 2000 | `normal` | 0.0% | 0.1087 | 0.1521 | `p2p_y` |
| `angle2_Outer_2000` | Outer | 2000 | `normal` | 0.0% | 0.0974 | 0.1145 | `peak_hz` |
| `angle3_Outer_2000` | Outer | 2000 | `normal` | 0.0% | 0.0442 | 0.0634 | `crest_factor` |

### Healthy 1000 RPM Nominal Autoencoder
- **Baseline:** `angle1_Healthy_1000, angle2_Healthy_1000, angle3_Healthy_1000` · Threshold: `0.3946` · Final loss: `0.01191`

| Clip | Fault | RPM | Verdict | Anomaly % | Mean MSE | Max MSE | Top Feature |
| --- | :---: | ---: | :---: | ---: | ---: | ---: | --- |
| `angle1_Ball_1000` | Ball | 1000 | `normal` | 0.0% | 0.1165 | 0.2434 | `kurtosis` |
| `angle2_Ball_1000` | Ball | 1000 | `normal` | 0.0% | 0.1350 | 0.2065 | `p2p_y` |
| `angle3_Ball_1000` | Ball | 1000 | `normal` | 0.0% | 0.2030 | 0.2555 | `spectral_centroid` |
| `angle1_Ball_2000` | Ball | 2000 | `anomaly_detected` | 100.0% | 3.5733 | 3.6579 | `peak_hz` |
| `angle2_Ball_2000` | Ball | 2000 | `anomaly_detected` | 100.0% | 3.6899 | 3.9432 | `peak_hz` |
| `angle3_Ball_2000` | Ball | 2000 | `anomaly_detected` | 100.0% | 3.9875 | 4.1634 | `peak_hz` |
| `angle1_Healthy_1000` | Healthy | 1000 | `normal` | 0.0% | 0.0115 | 0.0433 | `spectral_centroid` |
| `angle2_Healthy_1000` | Healthy | 1000 | `normal` | 0.0% | 0.0160 | 0.0677 | `rms_y` |
| `angle3_Healthy_1000` | Healthy | 1000 | `normal` | 0.0% | 0.0047 | 0.0152 | `p2p_y` |
| `angle1_Healthy_2000` | Healthy | 2000 | `anomaly_detected` | 100.0% | 3.8182 | 4.1665 | `peak_hz` |
| `angle2_Healthy_2000` | Healthy | 2000 | `anomaly_detected` | 100.0% | 3.6344 | 3.7312 | `peak_hz` |
| `angle3_Healthy_2000` | Healthy | 2000 | `anomaly_detected` | 100.0% | 3.8904 | 4.0280 | `peak_hz` |
| `angle1_Inner_1000` | Inner | 1000 | `normal` | 0.0% | 0.2178 | 0.3293 | `crest_factor` |
| `angle2_Inner_1000` | Inner | 1000 | `anomaly_detected` | 93.9% | 0.9319 | 1.1433 | `rms_y` |
| `angle3_Inner_1000` | Inner | 1000 | `normal` | 9.1% | 0.3508 | 0.4176 | `crest_factor` |
| `angle1_Inner_2000` | Inner | 2000 | `anomaly_detected` | 100.0% | 3.7292 | 3.9650 | `peak_hz` |
| `angle2_Inner_2000` | Inner | 2000 | `anomaly_detected` | 100.0% | 3.3030 | 3.3369 | `peak_hz` |
| `angle3_Inner_2000` | Inner | 2000 | `anomaly_detected` | 100.0% | 4.5381 | 5.0899 | `peak_hz` |
| `angle1_Outer_1000` | Outer | 1000 | `normal` | 0.0% | 0.1573 | 0.3098 | `xy_anisotropy` |
| `angle2_Outer_1000` | Outer | 1000 | `normal` | 0.0% | 0.0844 | 0.1480 | `p2p_y` |
| `angle3_Outer_1000` | Outer | 1000 | `normal` | 0.0% | 0.0250 | 0.0398 | `crest_factor` |
| `angle1_Outer_2000` | Outer | 2000 | `anomaly_detected` | 100.0% | 3.8628 | 4.0594 | `peak_hz` |
| `angle2_Outer_2000` | Outer | 2000 | `anomaly_detected` | 100.0% | 3.4124 | 3.4488 | `peak_hz` |
| `angle3_Outer_2000` | Outer | 2000 | `anomaly_detected` | 100.0% | 3.7505 | 3.8029 | `peak_hz` |
