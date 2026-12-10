# XJTU-DV-Beam Event-Camera ML Training Report (`xjtu_dv_beam`)

- **Sampling rate:** `256.0 Hz` (matches 256 Hz LDV ground truth; Nyquist `128 Hz`)
- **Clips extracted:** `30` (`15` Lights Off, `15` Lights On across 3 setups × 5 trials)
- **Window duration:** `1.0 s` (requested `1.0 s`)
- **ML Backend:** `NumPy CPU (MLP)`
- **Total pipeline time:** `14.71 s`

## 1. Event-Camera Optical Tracking vs. LDV Ground Truth

- **Trials cross-validated:** `30`
- **Median peak frequency error vs. LDV:** `0.25 Hz` (mean `12.625 Hz`)
- **Trials within ±0.5 Hz of LDV:** `86.7%`

| Trial | Lighting | Setup | Optical Peak (Hz) | LDV Peak (Hz) | Diff (Hz) | Optical RMS X | Optical RMS Y | LDV RMS (m/s) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Off_set1_trail1` | Off | set1 | 6.5 | 6.75 | 0.25 | 2.1215 | 0.2254 | 0.34233 |
| `Off_set1_trail2` | Off | set1 | 6.5 | 6.875 | 0.375 | 1.5736 | 0.2492 | 0.35874 |
| `Off_set1_trail3` | Off | set1 | 6.5 | 6.875 | 0.375 | 1.7913 | 0.2854 | 0.38641 |
| `Off_set1_trail4` | Off | set1 | 6.5 | 6.875 | 0.375 | 1.3634 | 0.3028 | 0.43163 |
| `Off_set1_trail5` | Off | set1 | 6.5 | 6.75 | 0.25 | 1.8457 | 0.2657 | 0.26653 |
| `Off_set2_trail1` | Off | set2 | 6.5 | 6.75 | 0.25 | 1.582 | 0.2112 | 0.33117 |
| `Off_set2_trail2` | Off | set2 | 6.5 | 6.75 | 0.25 | 1.7943 | 0.1289 | 0.3276 |
| `Off_set2_trail3` | Off | set2 | 6.5 | 6.75 | 0.25 | 1.7162 | 0.151 | 0.30223 |
| `Off_set2_trail4` | Off | set2 | 6.5 | 6.875 | 0.375 | 1.7536 | 0.1426 | 0.33901 |
| `Off_set2_trail5` | Off | set2 | 6.5 | 6.875 | 0.375 | 1.5751 | 0.1721 | 0.36265 |
| `Off_set3_trail1` | Off | set3 | 6.75 | 6.875 | 0.125 | 1.0398 | 0.3541 | 0.35292 |
| `Off_set3_trail2` | Off | set3 | 6.5 | 6.875 | 0.375 | 1.0394 | 0.3294 | 0.33417 |
| `Off_set3_trail3` | Off | set3 | 6.5 | 6.875 | 0.375 | 1.1436 | 0.3432 | 0.32296 |
| `Off_set3_trail4` | Off | set3 | 6.5 | 6.75 | 0.25 | 1.1079 | 0.2863 | 0.27808 |
| `Off_set3_trail5` | Off | set3 | 6.5 | 6.75 | 0.25 | 1.1821 | 0.3575 | 0.26404 |
| `On_set1_trail1` | On | set1 | 6.5 | 6.75 | 0.25 | 2.4784 | 0.1817 | 0.29968 |
| `On_set1_trail2` | On | set1 | 6.75 | 6.75 | 0.0 | 2.7919 | 0.1831 | 0.2822 |
| `On_set1_trail3` | On | set1 | 6.75 | 6.75 | 0.0 | 2.0723 | 0.21 | 0.30997 |
| `On_set1_trail4` | On | set1 | 6.75 | 6.875 | 0.125 | 2.0372 | 0.2128 | 0.35508 |
| `On_set1_trail5` | On | set1 | 6.75 | 6.875 | 0.125 | 1.5156 | 0.2627 | 0.45669 |
| `On_set2_trail1` | On | set2 | 6.75 | 6.875 | 0.125 | 1.4931 | 0.2832 | 0.47379 |
| `On_set2_trail2` | On | set2 | 6.75 | 6.875 | 0.125 | 1.7564 | 0.2363 | 0.36456 |
| `On_set2_trail3` | On | set2 | 6.5 | 6.75 | 0.25 | 2.6586 | 0.1979 | 0.26203 |
| `On_set2_trail4` | On | set2 | 6.5 | 6.75 | 0.25 | 2.037 | 0.2128 | 0.26184 |
| `On_set2_trail5` | On | set2 | 6.75 | 6.75 | 0.0 | 2.1324 | 0.2265 | 0.31995 |
| `On_set3_trail1` | On | set3 | 100.0 | 6.75 | 93.25 | 0.9931 | 0.5948 | 0.23451 |
| `On_set3_trail2` | On | set3 | 100.0 | 6.75 | 93.25 | 1.0531 | 0.5887 | 0.27046 |
| `On_set3_trail3` | On | set3 | 100.0 | 6.75 | 93.25 | 1.1173 | 0.5973 | 0.26428 |
| `On_set3_trail4` | On | set3 | 100.0 | 6.75 | 93.25 | 1.0505 | 0.601 | 0.27615 |
| `On_set3_trail5` | On | set3 | 6.75 | 6.75 | 0.0 | 1.0467 | 0.6217 | 0.3036 |

## 2. Trained & Persisted Video Mag Checkpoints

| Model Name | Kind | Format | Architecture | File | Size (KB) |
| --- | --- | :---: | --- | --- | ---: |
| **XJTU-DV-Beam Lighting Classifier (Off/On)** | `classifier` | `.npz` | Softmax MLP (14 → 16 → 2) | `ml/checkpoints/xjtu_dv_beam/d247d01e19a0.npz` | 4.0 |
| **XJTU-DV-Beam Bias Setup Classifier (Set 1/2/3)** | `classifier` | `.npz` | Softmax MLP (14 → 16 → 3) | `ml/checkpoints/xjtu_dv_beam/3c4e8f6baed6.npz` | 4.2 |
| **XJTU-DV-Beam Clean Baseline Autoencoder (Off Set1)** | `autoencoder` | `.npz` | Autoencoder (14 → 8 → 3 → 8 → 14) | `ml/checkpoints/xjtu_dv_beam/3f42f74c6053.npz` | 11.2 |

## 3. Supervised Classification Benchmarks

### Ambient Lighting Condition Classifier (Lights Off vs. Lights On)
- **Zero-overlap time-blocked holdout:** Test Acc `96.0%`, Macro-F1 `96.0%` (`360` train / `150` test windows)
- **Unseen-group CV (Leave-One-setup-Out (3 folds, zero video leakage)):** Window Acc `80.3%`, Macro-F1 `80.0%`, **Video-level Acc `83.3%`**
- **Top permutation features:** `spectral_entropy` (100.0%), `high_band_ratio` (70.7%), `rms_y` (20.1%)

### Event-Camera Bias / Sensitivity Regime Classifier (Setup 1 / 2 / 3)
- **Zero-overlap time-blocked holdout:** Test Acc `51.3%`, Macro-F1 `44.0%` (`360` train / `150` test windows)
- **Unseen-group CV (Leave-One-trial-Out (5 folds, zero video leakage)):** Window Acc `77.3%`, Macro-F1 `77.2%`, **Video-level Acc `90.0%`**
- **Top permutation features:** `xy_anisotropy` (100.0%), `rms_y` (42.0%), `peak_hz` (8.1%)

## 4. Unsupervised Anomaly Autoencoder Evaluation (All Trials)

### Clean Baseline Autoencoder (Lights Off · Setup 1)
- **Baseline:** `Off_set1_trail1, Off_set1_trail2, Off_set1_trail3, Off_set1_trail4, Off_set1_trail5` · Threshold: `1.0446` · Final loss: `0.10684`

| Trial | Verdict | Anomaly % | Mean MSE | Max MSE | Top Feature |
| --- | :---: | ---: | ---: | ---: | --- |
| `Off_set1_trail1` | `normal` | 0.0% | 0.0745 | 0.2457 | `peak_hz` |
| `Off_set1_trail2` | `normal` | 0.0% | 0.0783 | 0.3551 | `peak_hz` |
| `Off_set1_trail3` | `normal` | 0.0% | 0.0568 | 0.2634 | `peak_hz` |
| `Off_set1_trail4` | `normal` | 0.0% | 0.1408 | 0.7221 | `peak_hz` |
| `Off_set1_trail5` | `normal` | 4.8% | 0.1597 | 1.8256 | `peak_hz` |
| `Off_set2_trail1` | `normal` | 0.0% | 0.0932 | 0.3544 | `peak_hz` |
| `Off_set2_trail2` | `normal` | 0.0% | 0.1220 | 0.4043 | `peak_hz` |
| `Off_set2_trail3` | `normal` | 0.0% | 0.1066 | 0.4156 | `peak_hz` |
| `Off_set2_trail4` | `normal` | 0.0% | 0.1177 | 0.4312 | `peak_hz` |
| `Off_set2_trail5` | `normal` | 0.0% | 0.0674 | 0.1902 | `peak_hz` |
| `Off_set3_trail1` | `borderline` | 19.0% | 2.1434 | 13.1986 | `peak_hz` |
| `Off_set3_trail2` | `borderline` | 19.0% | 2.9340 | 13.9592 | `peak_hz` |
| `Off_set3_trail3` | `borderline` | 14.3% | 0.5542 | 2.5029 | `kurtosis` |
| `Off_set3_trail4` | `normal` | 9.5% | 1.4909 | 13.6052 | `peak_hz` |
| `Off_set3_trail5` | `normal` | 4.8% | 0.2410 | 1.1535 | `peak_hz` |
| `On_set1_trail1` | `anomaly_detected` | 42.9% | 6.3190 | 15.3229 | `peak_hz` |
| `On_set1_trail2` | `anomaly_detected` | 33.3% | 4.7825 | 14.8218 | `peak_hz` |
| `On_set1_trail3` | `anomaly_detected` | 57.1% | 7.2401 | 18.0431 | `peak_hz` |
| `On_set1_trail4` | `anomaly_detected` | 28.6% | 3.9269 | 14.1741 | `peak_hz` |
| `On_set1_trail5` | `anomaly_detected` | 57.1% | 9.1244 | 16.5198 | `peak_hz` |
| `On_set2_trail1` | `anomaly_detected` | 47.6% | 7.0763 | 17.0475 | `peak_hz` |
| `On_set2_trail2` | `anomaly_detected` | 42.9% | 6.4943 | 16.3835 | `peak_hz` |
| `On_set2_trail3` | `anomaly_detected` | 47.6% | 6.9675 | 16.6822 | `peak_hz` |
| `On_set2_trail4` | `anomaly_detected` | 61.9% | 9.5190 | 16.3411 | `peak_hz` |
| `On_set2_trail5` | `anomaly_detected` | 47.6% | 7.0476 | 16.9727 | `peak_hz` |
| `On_set3_trail1` | `anomaly_detected` | 100.0% | 14.4279 | 18.7972 | `peak_hz` |
| `On_set3_trail2` | `anomaly_detected` | 100.0% | 14.3326 | 18.0058 | `peak_hz` |
| `On_set3_trail3` | `anomaly_detected` | 100.0% | 14.2921 | 19.2148 | `peak_hz` |
| `On_set3_trail4` | `anomaly_detected` | 100.0% | 14.2751 | 18.0046 | `peak_hz` |
| `On_set3_trail5` | `anomaly_detected` | 100.0% | 11.5981 | 18.4991 | `peak_hz` |
