"""End-to-end offline ML training, cross-validation, and checkpoint export CLI.

Usage:
    backend/.venv-gpu/bin/python -m ml.train --dataset mendeley
    backend/.venv/bin/python -m ml.train --dataset mendeley --roi-preset mid_shaft --workers 8

Outputs:
    1. Method B extracted runs registered idempotently in ``.runtime/analyses/runs/``
    2. Trained Video Mag-compatible checkpoints (.pt if PyTorch installed, else .npz + .json)
       saved in ``.runtime/ml_models/`` AND mirrored to ``ml/checkpoints/<dataset>/``
    3. Extraction manifest, optical-vs-sensor cross-validation, LOO-group CV,
       anomaly matrix, STFT regime discovery, and Markdown/JSON reports in
       ``ml/artifacts/<dataset>/``
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import analysis as ana_mod  # noqa: E402
from app import ml_diagnostics as ml_mod  # noqa: E402
from ml.datasets.mendeley_rotor import (  # noqa: E402
    DEFAULT_MENDELEY_DIR,
    DEFAULT_TARGET_ROI_NAME,
    VALID_ROI_PRESETS,
    MendeleyRotorDataset,
)
from ml.datasets.xjtu_dv_beam import (  # noqa: E402
    BEAM_TRACE_FS_HZ,
    DEFAULT_XJTU_BEAM_DIR,
    XJTUDVBeamDataset,
    compute_ldv_cross_validation,
)
from ml.datasets.xjtu_dv_rotor import (  # noqa: E402
    DEFAULT_XJTU_ROTOR_DIR,
    ROTOR_TRACE_FS_HZ,
    XJTUDVRotorDataset,
)
from ml.extract import compute_sensor_cross_validation, extract_dataset_parallel  # noqa: E402

ML_DIR = Path(__file__).resolve().parent
ARTIFACTS_ROOT = ML_DIR / "artifacts"
CHECKPOINTS_ROOT = ML_DIR / "checkpoints"


def _remove_existing_models_by_name(names: set[str]) -> None:
    """Ensure re-running training replaces previous checkpoints with the same name cleanly."""
    for meta in ml_mod.list_saved_models():
        if meta.get("name") in names:
            try:
                ml_mod.delete_saved_model(meta["id"])
            except ValueError:
                pass


def _mirror_checkpoints(saved_models: list[dict], dest_dir: Path) -> list[dict]:
    """Copy persisted checkpoints (.pt/.npz + .json) into ``ml/checkpoints/<dataset>/``."""
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    mirrored = []
    for summary in saved_models:
        if not summary:
            continue
        mid = summary["id"]
        w_name = summary["file_name"]
        src_w = ml_mod.MODELS_DIR / w_name
        src_j = ml_mod.MODELS_DIR / f"{mid}.json"
        if src_w.is_file():
            shutil.copy2(src_w, dest_dir / w_name)
        if src_j.is_file():
            shutil.copy2(src_j, dest_dir / f"{mid}.json")
        dest_w = dest_dir / w_name
        try:
            rel_path = str(dest_w.relative_to(REPO_ROOT))
        except ValueError:
            rel_path = str(dest_w)
        mirrored.append({
            **summary,
            "checkpoint_path": rel_path,
        })
    return mirrored


def _leave_one_group_out_cv(
    items: list[dict],
    label_fn,
    group_key: str = "condition",
    window_s: float = 0.5,
    epochs: int = 160,
) -> dict:
    """Strict Leave-One-Group-Out CV across videos (zero same-video window leakage).

    Trains the exact Video Mag Softmax MLP on all videos outside the held-out group
    and evaluates both window-level and video-level (mean probability) accuracy & macro-F1.
    """
    groups = sorted({str(it[group_key]) for it in items})
    classes = sorted({str(label_fn(it)) for it in items})
    class_to_idx = {c: i for i, c in enumerate(classes)}
    n_c = len(classes)

    # Pre-extract windows once per video
    feats_by_run: dict[str, np.ndarray] = {}
    for it in items:
        t, x, y, fs, _ = ml_mod.load_run_trace(it["run_id"])
        feats, _, _ = ml_mod.extract_window_features(t, x, y, fs, window_s=window_s)
        feats_by_run[it["run_id"]] = feats

    all_y_true: list[int] = []
    all_y_pred: list[int] = []
    video_results: list[dict] = []
    fold_summaries: list[dict] = []

    for held_out in groups:
        tr_items = [it for it in items if str(it[group_key]) != held_out]
        te_items = [it for it in items if str(it[group_key]) == held_out]
        if not tr_items or not te_items:
            continue

        x_tr = np.vstack([feats_by_run[it["run_id"]] for it in tr_items])
        y_tr = np.concatenate([
            np.full(len(feats_by_run[it["run_id"]]), class_to_idx[str(label_fn(it))], dtype=np.int64)
            for it in tr_items
        ])

        mean = np.mean(x_tr, axis=0)
        std = np.std(x_tr, axis=0)
        std = np.where(std > 1e-5, std, 1.0)
        x_tr_n = np.clip((x_tr - mean) / std, -10.0, 10.0)

        predict_proba, _, _, _ = ml_mod._fit_mlp_classifier(
            x_tr_n, y_tr, n_c, epochs=epochs, prefer_cuda=True
        )

        fold_true = []
        fold_pred = []
        fold_vid_ok = 0
        for it in te_items:
            f_te = feats_by_run[it["run_id"]]
            f_te_n = np.clip((f_te - mean) / std, -10.0, 10.0)
            probs = predict_proba(f_te_n)
            preds = np.argmax(probs, axis=1)
            true_lbl = str(label_fn(it))
            true_idx = class_to_idx[true_lbl]
            mean_probs = np.mean(probs, axis=0)
            vid_pred_idx = int(np.argmax(mean_probs))
            vid_ok = vid_pred_idx == true_idx
            fold_vid_ok += int(vid_ok)

            fold_true.extend([true_idx] * len(preds))
            fold_pred.extend(preds.tolist())
            video_results.append({
                "fold": held_out,
                "sample_id": it["sample_id"],
                "true_class": true_lbl,
                "predicted_class": classes[vid_pred_idx],
                "confidence_pct": round(float(mean_probs[vid_pred_idx] * 100.0), 1),
                "correct": vid_ok,
                "window_accuracy_pct": round(float(np.mean(preds == true_idx) * 100.0), 1),
            })

        all_y_true.extend(fold_true)
        all_y_pred.extend(fold_pred)
        fold_acc = round(float(np.mean(np.array(fold_true) == np.array(fold_pred)) * 100.0), 1)
        fold_summaries.append({
            "held_out_group": held_out,
            "test_videos": len(te_items),
            "video_correct": fold_vid_ok,
            "video_accuracy_pct": round(fold_vid_ok / max(len(te_items), 1) * 100.0, 1),
            "window_accuracy_pct": fold_acc,
        })

    cm = np.zeros((n_c, n_c), dtype=int)
    for yt, yp in zip(all_y_true, all_y_pred):
        cm[yt, yp] += 1

    f1s = []
    for c_idx in range(n_c):
        tp = int(cm[c_idx, c_idx])
        fp = int(np.sum(cm[:, c_idx]) - tp)
        fn = int(np.sum(cm[c_idx, :]) - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)

    win_acc = round(float(np.mean(np.array(all_y_true) == np.array(all_y_pred)) * 100.0), 1) if all_y_true else 0.0
    vid_acc = round(float(np.mean([v["correct"] for v in video_results]) * 100.0), 1) if video_results else 0.0
    return {
        "scheme": f"Leave-One-{group_key}-Out ({len(groups)} folds, zero video leakage)",
        "classes": classes,
        "window_accuracy_pct": win_acc,
        "window_macro_f1_pct": round(float(np.mean(f1s) * 100.0), 1),
        "video_accuracy_pct": vid_acc,
        "confusion_matrix": cm.tolist(),
        "folds": fold_summaries,
        "per_video": video_results,
    }


def install_checkpoints(
    dataset: str = "mendeley_rotor",
    checkpoints_dir: Path | None = None,
    models_dir: Path | None = None,
) -> list[dict]:
    """Install checked-in checkpoints from ``ml/checkpoints/<dataset>/`` into ``.runtime/ml_models/``.

    Useful on a fresh checkout (where ``.runtime/`` is empty) so Video Mag's Saved Models UI
    and ``/api/ml/models`` immediately serve the pre-trained models without re-running training.
    """
    src_dir = Path(checkpoints_dir) if checkpoints_dir is not None else (CHECKPOINTS_ROOT / dataset)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {src_dir}")

    dest_dir = Path(models_dir) if models_dir is not None else ml_mod.MODELS_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)

    installed: list[dict] = []
    for meta_path in sorted(src_dir.glob("*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        w_name = str(meta.get("file_name", ""))
        w_src = src_dir / w_name
        if not w_name or not w_src.is_file():
            continue
        shutil.copy2(w_src, dest_dir / w_name)
        shutil.copy2(meta_path, dest_dir / meta_path.name)
        installed.append({k: v for k, v in meta.items() if k != "ckpt_extras"})
    if not installed:
        raise FileNotFoundError(f"No valid checkpoints found under {src_dir}")
    return installed


def _evaluate_classifier_on_ramps(model_id: str, ramps: list[dict]) -> list[dict]:
    """Evaluate a steady-state trained classifier on unseen transient ramp-up sweeps."""
    rows = []
    for item in ramps:
        pred = ml_mod.predict_with_saved_model(model_id, item["run_id"])
        p = pred["result"]["prediction"]
        counts: dict[str, int] = {}
        res_times: list[float] = []
        for pt in p["timeline"]:
            lbl = pt["predicted"]
            counts[lbl] = counts.get(lbl, 0) + 1
            if "Resonance" in lbl or lbl == "2000 RPM":
                res_times.append(float(pt["time_s"]))
        rows.append({
            "sample_id": item["sample_id"],
            "overall_predicted": p["predicted_class"],
            "confidence_pct": p["confidence_pct"],
            "total_windows": len(p["timeline"]),
            "class_window_counts": counts,
            "resonance_window_count": len(res_times),
            "resonance_time_span_s": [round(min(res_times), 2), round(max(res_times), 2)] if res_times else None,
        })
    return rows


def _evaluate_autoencoder_on_all(model_id: str, extracted: list[dict]) -> list[dict]:
    """Run inference-only anomaly scoring across every extracted video using a saved checkpoint."""
    rows = []
    for item in extracted:
        pred = ml_mod.predict_with_saved_model(model_id, item["run_id"])
        res = pred["result"]
        rows.append({
            "sample_id": item["sample_id"],
            "regime_type": item["regime_type"],
            "rpm": item["rpm"],
            "condition": item["condition"],
            "verdict": res["verdict"],
            "anomaly_pct": res["anomaly_pct"],
            "test_mean_score": res["test_mean_score"],
            "test_max_score": res["test_max_score"],
            "threshold": res["threshold"],
            "top_feature": res["top_features"][0]["feature"] if res.get("top_features") else None,
        })
    return rows


def _format_markdown_report(report: dict) -> str:
    """Render a clean Markdown report summarizing dataset validation and all trained models."""
    lines: list[str] = []
    lines.append(f"# Mendeley Rotor ML Training Report (`{report['dataset']}`)")
    lines.append("")
    lines.append(f"- **ROI preset:** `{report['roi_preset']}` (auto-aligned per video to compensate for ~80 px camera framing shift on Unb2 / 4s-Unb1 / 6s-Unb1)")
    lines.append(f"- **True capture rate:** `{report['capture_fps']} fps` (overrides 100 fps AVI container metadata)")
    lines.append(f"- **Clips extracted:** `{report['n_clips']}` ({report['n_steady']} steady-state, {report['n_ramp']} ramp-up)")
    lines.append(f"- **Window duration:** `{report['window_s']} s` (requested `{report.get('requested_window_s', report['window_s'])} s`)")
    lines.append(f"- **ML Backend:** `{report['backend']}`")
    lines.append(f"- **Total pipeline time:** `{report['elapsed_s']} s`")
    lines.append("")

    # Section 1: Sensor cross-validation
    cv = report["sensor_cross_validation"]
    lines.append("## 1. Optical Method B vs. Ground-Truth Eddy-Current Sensors")
    lines.append("")
    lines.append(f"- **Steady-state RMS Pearson correlation (Optical Y vs. Sensor #4):** `{cv['optical_vs_sensor_s4_rms_pearson_r']}`")
    lines.append(f"- **Steady-state median frequency diff vs. sensor:** `{cv['steady_median_peak_diff_hz']} Hz`")
    lines.append(f"- **Empirical pixel-to-sensor scale:** `{cv['estimated_px_per_sensor_unit']} px / sensor-unit`")
    lines.append("")
    lines.append("| Clip | Type | Exp 1× (Hz) | Optical Peak (Hz) | Optical RMS Y (px) | Ref Sensor | Sensor Peak (Hz) | Sensor S4 RMS |")
    lines.append("| --- | --- | ---: | ---: | ---: | :---: | ---: | ---: |")
    for row in cv["per_run"]:
        exp_str = f"{row['expected_1x_hz']:.2f}" if row["expected_1x_hz"] is not None else "ramp"
        lines.append(
            f"| `{row['sample_id']}` | {row['regime_type']} | {exp_str} | "
            f"{row['optical_peak_hz']} | {row['optical_rms_y_px']:.4f} | "
            f"S{row['sensor_ref_channel']} | {row['sensor_peak_hz']:.2f} | {row['sensor_s4_rms']:.4f} |"
        )
    lines.append("")

    # Section 2: Saved Checkpoints
    lines.append("## 2. Trained & Persisted Video Mag Checkpoints")
    lines.append("")
    lines.append("| Model Name | Kind | Format | Architecture | File | Size (KB) |")
    lines.append("| --- | --- | :---: | --- | --- | ---: |")
    for m in report["saved_models"]:
        lines.append(
            f"| **{m['name']}** | `{m['kind']}` | `.{m['format']}` | {m['architecture']} | "
            f"`{m['checkpoint_path']}` | {m['file_size_bytes'] / 1024:.1f} |"
        )
    lines.append("")

    # Section 3: Supervised Classifiers
    lines.append("## 3. Supervised Classification Benchmarks")
    lines.append("")
    for clf_key, clf in report["classifiers"].items():
        lines.append(f"### {clf['title']}")
        lines.append(f"- **Zero-overlap time-blocked holdout (Video Mag native):** Test Acc `{clf['holdout']['test_accuracy_pct']}%`, Macro-F1 `{clf['holdout']['macro_f1_pct']}%` (`{clf['holdout']['train_windows']}` train / `{clf['holdout']['test_windows']}` test windows)")
        if clf.get("logo_cv"):
            logo = clf["logo_cv"]
            lines.append(f"- **Unseen-video CV ({logo['scheme']}):** Window Acc `{logo['window_accuracy_pct']}%`, Macro-F1 `{logo['window_macro_f1_pct']}%`, **Video-level Acc `{logo['video_accuracy_pct']}%`**")
        top3 = ", ".join(f"`{f['feature']}` ({f['importance_pct']}%)" for f in clf["holdout"]["feature_importance"][:3])
        lines.append(f"- **Top permutation features:** {top3}")
        lines.append("")

    # Section 4: Unsupervised Anomaly Autoencoders
    lines.append("## 4. Unsupervised Anomaly Autoencoder Evaluation (Inference-Only Across All 15 Clips)")
    lines.append("")
    for ae_key, ae in report["autoencoders"].items():
        lines.append(f"### {ae['title']}")
        lines.append(f"- **Baseline:** `{', '.join(ae['baseline_clips'])}` · Threshold: `{ae['threshold']}` · Final loss: `{ae['final_loss']}`")
        lines.append("")
        lines.append("| Clip | Verdict | Anomaly % | Mean MSE | Max MSE | Top Contributing Feature |")
        lines.append("| --- | :---: | ---: | ---: | ---: | --- |")
        for r in ae["all_clips_eval"]:
            lines.append(
                f"| `{r['sample_id']}` | `{r['verdict']}` | {r['anomaly_pct']:.1f}% | "
                f"{r['test_mean_score']:.4f} | {r['test_max_score']:.4f} | `{r['top_feature']}` |"
            )
        lines.append("")

    # Section 5: Ramp-Up STFT Regimes & Transient Classifier Generalization
    lines.append("## 5. Ramp-Up STFT Spectrogram & K-Means++ Regime Discovery")
    lines.append("")
    lines.append("| Ramp Clip | Duration (s) | k | Silhouette | Quiet Regime (RMS / Peak Hz) | Peak/Resonance Regime (RMS / Peak Hz) |")
    lines.append("| --- | ---: | :---: | ---: | --- | --- |")
    for st in report["ramp_regimes"]:
        summ = st["summary"]
        low_s = f"{summ[0]['mean_rms_px']:.4f} px / {summ[0]['mean_peak_hz']:.1f} Hz ({summ[0]['pct']}%)" if summ else "—"
        hi_s = f"{summ[-1]['mean_rms_px']:.4f} px / {summ[-1]['mean_peak_hz']:.1f} Hz ({summ[-1]['pct']}%)" if summ else "—"
        lines.append(
            f"| `{st['sample_id']}` | {st['duration_s']:.2f} | {st['k']} | {st['silhouette']:.3f} | {low_s} | {hi_s} |"
        )
    lines.append("")

    ramp_clf = report.get("ramp_classifier_eval") or {}
    if ramp_clf.get("resonance") or ramp_clf.get("speed"):
        lines.append("## 6. Steady-State Classifier Generalization on Unseen Transient Ramp-Ups")
        lines.append("")
        if ramp_clf.get("resonance"):
            lines.append("| Ramp Clip | Resonance Windows Detected | Total Windows | Resonance Time Span (s) | Speed Trajectory Counts |")
            lines.append("| --- | ---: | ---: | :---: | --- |")
            speed_by_id = {r["sample_id"]: r for r in ramp_clf.get("speed", [])}
            for row in ramp_clf["resonance"]:
                span = row["resonance_time_span_s"]
                span_str = f"{span[0]:.2f}–{span[1]:.2f}" if span else "—"
                sp = speed_by_id.get(row["sample_id"])
                sp_str = ", ".join(f"{k}: {v}" for k, v in sorted(sp["class_window_counts"].items())) if sp else "—"
                lines.append(
                    f"| `{row['sample_id']}` | {row['resonance_window_count']} | {row['total_windows']} | {span_str} | {sp_str} |"
                )
            lines.append("")
    return "\n".join(lines)


def train_mendeley_rotor(
    dataset_dir: Path | str | None = None,
    roi_preset: str = DEFAULT_TARGET_ROI_NAME,
    window_s: float = 0.5,
    workers: int | None = None,
    overwrite_extraction: bool = False,
    runs_dir: Path | None = None,
    models_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    checkpoints_dir: Path | None = None,
) -> dict:
    """Run the full Mendeley Rotor ML pipeline end-to-end and return the structured report."""
    if not (0.25 <= float(window_s) <= 8.0):
        raise ValueError("window_s must be between 0.25 and 8.0 seconds")
    t_start = time.perf_counter()

    # Optional path overrides (for isolated testing)
    orig_runs_dir = ana_mod.RUNS_DIR
    orig_models_dir = ml_mod.MODELS_DIR
    if runs_dir is not None:
        ana_mod.RUNS_DIR = Path(runs_dir)
    if models_dir is not None:
        ml_mod.MODELS_DIR = Path(models_dir)

    try:
        ds = MendeleyRotorDataset(root_dir=dataset_dir or DEFAULT_MENDELEY_DIR, roi_preset=roi_preset)
        samples = ds.discover()
        print(f"[ml.train] Discovered {len(samples)} Mendeley clips (roi_preset={roi_preset}).")

        # Step 1: Parallel Method B optical displacement extraction
        print("[ml.train] Extracting Method B subpixel optical traces in parallel...")
        extracted = extract_dataset_parallel(
            samples=samples,
            runs_dir=ana_mod.RUNS_DIR,
            roi_preset=roi_preset,
            workers=workers,
            overwrite=overwrite_extraction,
        )
        by_id = {it["sample_id"]: it for it in extracted}
        steady = [it for it in extracted if it["regime_type"] == "steady"]
        ramps = [it for it in extracted if it["regime_type"] == "ramp"]
        if len(steady) < 2:
            raise ValueError(f"Need at least 2 steady-state clips to train classifiers; found {len(steady)}")

        sensor_cv = compute_sensor_cross_validation(extracted)
        print(
            f"[ml.train] Extraction complete: {len(extracted)} clips | "
            f"Optical vs Sensor S4 RMS r={sensor_cv['optical_vs_sensor_s4_rms_pearson_r']} | "
            f"median peak diff={sensor_cv['steady_median_peak_diff_hz']} Hz"
        )

        # Clean previously trained Mendeley checkpoints by name before saving fresh ones
        model_names = {
            "Mendeley Rotor Speed Classifier (1000/2000/3000 RPM)",
            "Mendeley Critical-Speed Resonance Classifier",
            "Mendeley Rotor Unbalance Classifier (Unb1/Unb2/Unb3)",
            "Mendeley Nominal 3000 RPM Unb1 Autoencoder",
            "Mendeley Non-Resonant Baseline Autoencoder",
        }
        _remove_existing_models_by_name(model_names)

        # Step 2: Train models & cross-validation in parallel threads (NumPy/SciPy release GIL)
        print("[ml.train] Training classifiers, anomaly autoencoders, LOO-group CV, and ramp STFT regimes...")

        def _task_speed_clf():
            if len({it["speed_class"] for it in steady}) < 2:
                return None, None
            labeled = [{"run_id": it["run_id"], "label": it["speed_class"]} for it in steady]
            res = ml_mod.run_state_classifier(
                labeled_runs=labeled,
                predict_run_id=ramps[0]["run_id"] if ramps else steady[0]["run_id"],
                window_s=window_s,
                epochs=180,
                save_model_name="Mendeley Rotor Speed Classifier (1000/2000/3000 RPM)",
            )
            logo = (
                _leave_one_group_out_cv(
                    steady,
                    label_fn=lambda it: it["speed_class"],
                    group_key="condition",
                    window_s=window_s,
                    epochs=180,
                )
                if len({it["condition"] for it in steady}) >= 2
                else None
            )
            return res, logo

        def _task_resonance_clf():
            def res_label(it: dict) -> str:
                return "Critical Resonance (2000 RPM)" if it["rpm"] == 2000.0 else "Normal Non-Resonant"

            if len({res_label(it) for it in steady}) < 2:
                return None, None
            labeled = [{"run_id": it["run_id"], "label": res_label(it)} for it in steady]
            res = ml_mod.run_state_classifier(
                labeled_runs=labeled,
                predict_run_id=ramps[0]["run_id"] if ramps else steady[0]["run_id"],
                window_s=window_s,
                epochs=180,
                save_model_name="Mendeley Critical-Speed Resonance Classifier",
            )
            logo = (
                _leave_one_group_out_cv(
                    steady,
                    label_fn=res_label,
                    group_key="condition",
                    window_s=window_s,
                    epochs=180,
                )
                if len({it["condition"] for it in steady}) >= 2
                else None
            )
            return res, logo

        def _task_unbalance_clf():
            if len({it["condition"] for it in steady}) < 2:
                return None, None
            labeled = [{"run_id": it["run_id"], "label": it["condition"]} for it in steady]
            res = ml_mod.run_state_classifier(
                labeled_runs=labeled,
                predict_run_id=by_id["3000rpm-Unb3"]["run_id"] if "3000rpm-Unb3" in by_id else steady[-1]["run_id"],
                window_s=window_s,
                epochs=220,
                save_model_name="Mendeley Rotor Unbalance Classifier (Unb1/Unb2/Unb3)",
            )
            logo = (
                _leave_one_group_out_cv(
                    steady,
                    label_fn=lambda it: it["condition"],
                    group_key="speed_class",
                    window_s=window_s,
                    epochs=220,
                )
                if len({it["speed_class"] for it in steady}) >= 2
                else None
            )
            return res, logo

        def _task_ae_nominal_3000():
            base_item = by_id["3000rpm-Unb1"] if "3000rpm-Unb1" in by_id else steady[0]
            test_id = by_id["2000rpm-Unb2"]["run_id"] if "2000rpm-Unb2" in by_id else steady[-1]["run_id"]
            res = ml_mod.run_anomaly_detection(
                baseline_run_ids=[base_item["run_id"]],
                test_run_id=test_id,
                window_s=window_s,
                epochs=120,
                threshold_pct=95.0,
                save_model_name="Mendeley Nominal 3000 RPM Unb1 Autoencoder",
            )
            all_eval = _evaluate_autoencoder_on_all(res["saved_model"]["id"], extracted)
            return res, all_eval, [base_item["sample_id"]]

        def _task_ae_non_resonant():
            base_clips = [c for c in ("1000rpm-Unb1", "3000rpm-Unb1") if c in by_id]
            if base_clips:
                base_ids = [by_id[c]["run_id"] for c in base_clips]
            else:
                base_clips = [steady[0]["sample_id"]]
                base_ids = [steady[0]["run_id"]]
            test_id = by_id["2000rpm-Unb3"]["run_id"] if "2000rpm-Unb3" in by_id else steady[-1]["run_id"]
            res = ml_mod.run_anomaly_detection(
                baseline_run_ids=base_ids,
                test_run_id=test_id,
                window_s=window_s,
                epochs=120,
                threshold_pct=95.0,
                save_model_name="Mendeley Non-Resonant Baseline Autoencoder",
            )
            all_eval = _evaluate_autoencoder_on_all(res["saved_model"]["id"], extracted)
            return res, all_eval, base_clips

        def _task_ramp_regimes():
            out = []
            for it in ramps:
                sr = ml_mod.run_spectrogram_regimes(it["run_id"], n_clusters=3, window_s=0.6)
                out.append({
                    "sample_id": it["sample_id"],
                    "run_id": it["run_id"],
                    "duration_s": sr["duration_s"],
                    "fs_hz": sr["fs_hz"],
                    "k": sr["regimes"]["k"],
                    "silhouette": sr["regimes"]["silhouette"],
                    "summary": sr["regimes"]["summary"],
                })
            return out

        with ThreadPoolExecutor(max_workers=6) as pool:
            f_speed = pool.submit(_task_speed_clf)
            f_res = pool.submit(_task_resonance_clf)
            f_unb = pool.submit(_task_unbalance_clf)
            f_ae1 = pool.submit(_task_ae_nominal_3000)
            f_ae2 = pool.submit(_task_ae_non_resonant)
            f_ramps = pool.submit(_task_ramp_regimes)

            speed_res, speed_logo = f_speed.result()
            res_clf, res_logo = f_res.result()
            unb_res, unb_logo = f_unb.result()
            ae1_res, ae1_eval, ae1_clips = f_ae1.result()
            ae2_res, ae2_eval, ae2_clips = f_ae2.result()
            ramp_regimes = f_ramps.result()

        # Step 3: Mirror saved checkpoints into ml/checkpoints/mendeley_rotor/
        raw_saved = [
            m
            for m in (
                speed_res["saved_model"] if speed_res else None,
                res_clf["saved_model"] if res_clf else None,
                unb_res["saved_model"] if unb_res else None,
                ae1_res["saved_model"],
                ae2_res["saved_model"],
            )
            if m is not None
        ]
        ckpt_dir = Path(checkpoints_dir) if checkpoints_dir is not None else (CHECKPOINTS_ROOT / "mendeley_rotor")
        mirrored_models = _mirror_checkpoints(raw_saved, ckpt_dir)

        # Step 4: Evaluate steady-state classifiers on unseen transient ramp-ups + round-trip checks
        ramp_classifier_eval = {
            "speed": _evaluate_classifier_on_ramps(speed_res["saved_model"]["id"], ramps)
            if (speed_res and ramps)
            else [],
            "resonance": _evaluate_classifier_on_ramps(res_clf["saved_model"]["id"], ramps)
            if (res_clf and ramps)
            else [],
        }

        smoke_run = by_id["2000rpm-Unb2"]["run_id"] if "2000rpm-Unb2" in by_id else extracted[0]["run_id"]
        roundtrip_checks = []
        for m in mirrored_models:
            pred = ml_mod.predict_with_saved_model(m["id"], smoke_run)
            if pred["kind"] == "autoencoder":
                outcome = f"{pred['result']['verdict']} ({pred['result']['anomaly_pct']}%)"
            else:
                p = pred["result"]["prediction"]
                outcome = f"{p['predicted_class']} ({p['confidence_pct']}%)"
            roundtrip_checks.append({
                "model_id": m["id"],
                "name": m["name"],
                "kind": pred["kind"],
                "probe_clip": "2000rpm-Unb2" if "2000rpm-Unb2" in by_id else extracted[0]["sample_id"],
                "outcome": outcome,
            })

        classifiers_report: dict[str, dict] = {}
        if speed_res is not None:
            classifiers_report["speed_3class"] = {
                "title": "Steady-State Speed Classifier (1000 / 2000 / 3000 RPM)",
                "holdout": {
                    "classes": speed_res["classes"],
                    "train_windows": speed_res["train_windows"],
                    "test_windows": speed_res["test_windows"],
                    "train_accuracy_pct": speed_res["train_accuracy_pct"],
                    "test_accuracy_pct": speed_res["test_accuracy_pct"],
                    "macro_f1_pct": speed_res["macro_f1_pct"],
                    "confusion_matrix": speed_res["confusion_matrix"],
                    "per_class": speed_res["per_class"],
                    "feature_importance": speed_res["feature_importance"],
                },
                "logo_cv": speed_logo,
            }
        if res_clf is not None:
            classifiers_report["resonance_2class"] = {
                "title": "Critical-Speed Resonance Fault Classifier (Normal vs. 2000 RPM Resonance)",
                "holdout": {
                    "classes": res_clf["classes"],
                    "train_windows": res_clf["train_windows"],
                    "test_windows": res_clf["test_windows"],
                    "train_accuracy_pct": res_clf["train_accuracy_pct"],
                    "test_accuracy_pct": res_clf["test_accuracy_pct"],
                    "macro_f1_pct": res_clf["macro_f1_pct"],
                    "confusion_matrix": res_clf["confusion_matrix"],
                    "per_class": res_clf["per_class"],
                    "feature_importance": res_clf["feature_importance"],
                },
                "logo_cv": res_logo,
            }
        if unb_res is not None:
            classifiers_report["unbalance_3class"] = {
                "title": "Unbalance Condition Classifier (Unb1 / Unb2 / Unb3, Steady-State)",
                "holdout": {
                    "classes": unb_res["classes"],
                    "train_windows": unb_res["train_windows"],
                    "test_windows": unb_res["test_windows"],
                    "train_accuracy_pct": unb_res["train_accuracy_pct"],
                    "test_accuracy_pct": unb_res["test_accuracy_pct"],
                    "macro_f1_pct": unb_res["macro_f1_pct"],
                    "confusion_matrix": unb_res["confusion_matrix"],
                    "per_class": unb_res["per_class"],
                    "feature_importance": unb_res["feature_importance"],
                },
                "logo_cv": unb_logo,
            }

        actual_window_s = float(mirrored_models[0]["window_s"]) if mirrored_models else float(window_s)
        backend_label = speed_res["backend"] if speed_res else ae1_res["backend"]
        elapsed_s = round(time.perf_counter() - t_start, 2)
        report = {
            "dataset": ds.name,
            "roi_preset": roi_preset,
            "capture_fps": 500.0,
            "requested_window_s": float(window_s),
            "window_s": actual_window_s,
            "backend": backend_label,
            "n_clips": len(extracted),
            "n_steady": len(steady),
            "n_ramp": len(ramps),
            "elapsed_s": elapsed_s,
            "sensor_cross_validation": sensor_cv,
            "saved_models": mirrored_models,
            "roundtrip_inference_checks": roundtrip_checks,
            "classifiers": classifiers_report,
            "autoencoders": {
                "nominal_3000_unb1": {
                    "title": "Nominal 3000 RPM Unb1 Autoencoder",
                    "baseline_clips": ae1_clips,
                    "threshold": ae1_res["threshold"],
                    "baseline_mean_score": ae1_res["baseline_mean_score"],
                    "final_loss": ae1_res["loss_curve"][-1]["loss"] if ae1_res["loss_curve"] else None,
                    "all_clips_eval": ae1_eval,
                },
                "non_resonant_unb1": {
                    "title": "Non-Resonant Baseline Autoencoder (1000 + 3000 RPM Unb1)",
                    "baseline_clips": ae2_clips,
                    "threshold": ae2_res["threshold"],
                    "baseline_mean_score": ae2_res["baseline_mean_score"],
                    "final_loss": ae2_res["loss_curve"][-1]["loss"] if ae2_res["loss_curve"] else None,
                    "all_clips_eval": ae2_eval,
                },
            },
            "ramp_regimes": ramp_regimes,
            "ramp_classifier_eval": ramp_classifier_eval,
        }

        # Step 5: Write artifacts & reports
        art_dir = Path(artifacts_dir) if artifacts_dir is not None else (ARTIFACTS_ROOT / "mendeley_rotor")
        art_dir.mkdir(parents=True, exist_ok=True)
        (art_dir / "extraction_manifest.json").write_text(
            json.dumps(extracted, indent=2), encoding="utf-8"
        )
        (art_dir / "training_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        md_text = _format_markdown_report(report)
        (art_dir / "training_report.md").write_text(md_text, encoding="utf-8")

        print(f"[ml.train] Saved {len(mirrored_models)} checkpoints to {ckpt_dir} and {ml_mod.MODELS_DIR}")
        print(f"[ml.train] Wrote report to {art_dir / 'training_report.md'} in {elapsed_s}s.")
        return report
    finally:
        ana_mod.RUNS_DIR = orig_runs_dir
        ml_mod.MODELS_DIR = orig_models_dir


def _pack_classifier_holdout(res: dict) -> dict:
    return {
        "classes": res["classes"],
        "train_windows": res["train_windows"],
        "test_windows": res["test_windows"],
        "train_accuracy_pct": res["train_accuracy_pct"],
        "test_accuracy_pct": res["test_accuracy_pct"],
        "macro_f1_pct": res["macro_f1_pct"],
        "confusion_matrix": res["confusion_matrix"],
        "per_class": res["per_class"],
        "feature_importance": res["feature_importance"],
    }


def _format_xjtu_beam_markdown_report(report: dict) -> str:
    """Render Markdown report for XJTU-DV-Beam event-camera training & LDV validation."""
    lines: list[str] = []
    lines.append(f"# XJTU-DV-Beam Event-Camera ML Training Report (`{report['dataset']}`)")
    lines.append("")
    lines.append(f"- **Sampling rate:** `{report['capture_fps']} Hz` (matches 256 Hz LDV ground truth; Nyquist `128 Hz`)")
    lines.append(f"- **Clips extracted:** `{report['n_clips']}` (`{report['n_off']}` Lights Off, `{report['n_on']}` Lights On across 3 setups × 5 trials)")
    lines.append(f"- **Window duration:** `{report['window_s']} s` (requested `{report.get('requested_window_s', report['window_s'])} s`)")
    lines.append(f"- **ML Backend:** `{report['backend']}`")
    lines.append(f"- **Total pipeline time:** `{report['elapsed_s']} s`")
    lines.append("")

    ldv = report["ldv_cross_validation"]
    lines.append("## 1. Event-Camera Optical Tracking vs. LDV Ground Truth")
    lines.append("")
    lines.append(f"- **Trials cross-validated:** `{ldv['trials_compared']}`")
    lines.append(f"- **Median peak frequency error vs. LDV:** `{ldv['median_peak_diff_hz']} Hz` (mean `{ldv['mean_peak_diff_hz']} Hz`)")
    lines.append(f"- **Trials within ±0.5 Hz of LDV:** `{ldv['within_0_5hz_pct']}%`")
    lines.append("")
    lines.append("| Trial | Lighting | Setup | Optical Peak (Hz) | LDV Peak (Hz) | Diff (Hz) | Optical RMS X | Optical RMS Y | LDV RMS (m/s) |")
    lines.append("| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in ldv["per_run"]:
        lines.append(
            f"| `{r['sample_id']}` | {r['lighting']} | {r['setup']} | "
            f"{r['optical_peak_hz']} | {r['ldv_peak_hz']} | {r['peak_diff_hz']} | "
            f"{r['optical_rms_x_px']} | {r['optical_rms_y_px']} | {r['ldv_rms_mps']} |"
        )
    lines.append("")

    lines.append("## 2. Trained & Persisted Video Mag Checkpoints")
    lines.append("")
    lines.append("| Model Name | Kind | Format | Architecture | File | Size (KB) |")
    lines.append("| --- | --- | :---: | --- | --- | ---: |")
    for m in report["saved_models"]:
        lines.append(
            f"| **{m['name']}** | `{m['kind']}` | `.{m['format']}` | {m['architecture']} | "
            f"`{m['checkpoint_path']}` | {m['file_size_bytes'] / 1024:.1f} |"
        )
    lines.append("")

    lines.append("## 3. Supervised Classification Benchmarks")
    lines.append("")
    for clf in report["classifiers"].values():
        lines.append(f"### {clf['title']}")
        h = clf["holdout"]
        lines.append(
            f"- **Zero-overlap time-blocked holdout:** Test Acc `{h['test_accuracy_pct']}%`, "
            f"Macro-F1 `{h['macro_f1_pct']}%` (`{h['train_windows']}` train / `{h['test_windows']}` test windows)"
        )
        if clf.get("logo_cv"):
            logo = clf["logo_cv"]
            lines.append(
                f"- **Unseen-group CV ({logo['scheme']}):** Window Acc `{logo['window_accuracy_pct']}%`, "
                f"Macro-F1 `{logo['window_macro_f1_pct']}%`, **Video-level Acc `{logo['video_accuracy_pct']}%`**"
            )
        top3 = ", ".join(f"`{f['feature']}` ({f['importance_pct']}%)" for f in h["feature_importance"][:3])
        lines.append(f"- **Top permutation features:** {top3}")
        lines.append("")

    lines.append("## 4. Unsupervised Anomaly Autoencoder Evaluation (All Trials)")
    lines.append("")
    for ae in report["autoencoders"].values():
        lines.append(f"### {ae['title']}")
        lines.append(
            f"- **Baseline:** `{', '.join(ae['baseline_clips'])}` · Threshold: `{ae['threshold']}` · Final loss: `{ae['final_loss']}`"
        )
        lines.append("")
        lines.append("| Trial | Verdict | Anomaly % | Mean MSE | Max MSE | Top Feature |")
        lines.append("| --- | :---: | ---: | ---: | ---: | --- |")
        for r in ae["all_clips_eval"]:
            lines.append(
                f"| `{r['sample_id']}` | `{r['verdict']}` | {r['anomaly_pct']:.1f}% | "
                f"{r['test_mean_score']:.4f} | {r['test_max_score']:.4f} | `{r['top_feature']}` |"
            )
        lines.append("")
    return "\n".join(lines)


def _format_xjtu_rotor_markdown_report(report: dict) -> str:
    """Render Markdown report for XJTU-DV-Rotor event-camera bearing fault training."""
    lines: list[str] = []
    lines.append(f"# XJTU-DV-Rotor Event-Camera Bearing Fault ML Training Report (`{report['dataset']}`)")
    lines.append("")
    lines.append(f"- **Sampling rate:** `{report['capture_fps']} Hz` (1 ms event slices; Nyquist `{report['capture_fps'] / 2.0:.0f} Hz`)")
    lines.append(f"- **Clips extracted:** `{report['n_clips']}` (4 classes: Healthy / Ball / Inner / Outer × 2 speeds × 3 camera angles)")
    lines.append(f"- **Window duration:** `{report['window_s']} s` (requested `{report.get('requested_window_s', report['window_s'])} s`)")
    lines.append(f"- **ML Backend:** `{report['backend']}`")
    lines.append(f"- **Total pipeline time:** `{report['elapsed_s']} s`")
    lines.append("")

    lines.append("## 1. Extracted Optical Signal Summary (All 24 Recordings)")
    lines.append("")
    lines.append("| Clip | Fault Class | Angle | RPM | Exp 1× (Hz) | Peak Hz | RMS X (px) | RMS Y (px) |")
    lines.append("| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |")
    for r in report["signal_summary"]:
        lines.append(
            f"| `{r['sample_id']}` | {r['fault_class']} | {r['angle']} | {int(r['rpm'])} | "
            f"{r['expected_1x_hz']:.2f} | {r['peak_hz']} | {r['rms_x_px']} | {r['rms_y_px']} |"
        )
    lines.append("")

    lines.append("## 2. Trained & Persisted Video Mag Checkpoints")
    lines.append("")
    lines.append("| Model Name | Kind | Format | Architecture | File | Size (KB) |")
    lines.append("| --- | --- | :---: | --- | --- | ---: |")
    for m in report["saved_models"]:
        lines.append(
            f"| **{m['name']}** | `{m['kind']}` | `.{m['format']}` | {m['architecture']} | "
            f"`{m['checkpoint_path']}` | {m['file_size_bytes'] / 1024:.1f} |"
        )
    lines.append("")

    lines.append("## 3. Supervised Bearing Fault & Speed Classification Benchmarks")
    lines.append("")
    for clf in report["classifiers"].values():
        lines.append(f"### {clf['title']}")
        h = clf["holdout"]
        lines.append(
            f"- **Zero-overlap time-blocked holdout:** Test Acc `{h['test_accuracy_pct']}%`, "
            f"Macro-F1 `{h['macro_f1_pct']}%` (`{h['train_windows']}` train / `{h['test_windows']}` test windows)"
        )
        if clf.get("logo_cv"):
            logo = clf["logo_cv"]
            lines.append(
                f"- **Unseen-viewpoint CV ({logo['scheme']}):** Window Acc `{logo['window_accuracy_pct']}%`, "
                f"Macro-F1 `{logo['window_macro_f1_pct']}%`, **Video-level Acc `{logo['video_accuracy_pct']}%`**"
            )
        if clf.get("secondary_cv"):
            scv = clf["secondary_cv"]
            lines.append(
                f"- **Secondary CV ({scv['scheme']}):** Window Acc `{scv['window_accuracy_pct']}%`, "
                f"Macro-F1 `{scv['window_macro_f1_pct']}%`, **Video-level Acc `{scv['video_accuracy_pct']}%`**"
            )
        top3 = ", ".join(f"`{f['feature']}` ({f['importance_pct']}%)" for f in h["feature_importance"][:3])
        lines.append(f"- **Top permutation features:** {top3}")
        lines.append("")

    lines.append("## 4. Unsupervised Healthy-Baseline Anomaly Autoencoders (All 24 Clips)")
    lines.append("")
    for ae in report["autoencoders"].values():
        lines.append(f"### {ae['title']}")
        lines.append(
            f"- **Baseline:** `{', '.join(ae['baseline_clips'])}` · Threshold: `{ae['threshold']}` · Final loss: `{ae['final_loss']}`"
        )
        lines.append("")
        lines.append("| Clip | Fault | RPM | Verdict | Anomaly % | Mean MSE | Max MSE | Top Feature |")
        lines.append("| --- | :---: | ---: | :---: | ---: | ---: | ---: | --- |")
        for r in ae["all_clips_eval"]:
            rpm_str = str(int(r["rpm"])) if r["rpm"] is not None else "—"
            lines.append(
                f"| `{r['sample_id']}` | {r['condition']} | {rpm_str} | `{r['verdict']}` | "
                f"{r['anomaly_pct']:.1f}% | {r['test_mean_score']:.4f} | {r['test_max_score']:.4f} | `{r['top_feature']}` |"
            )
        lines.append("")
    return "\n".join(lines)


def train_xjtu_dv_beam(
    dataset_dir: Path | str | None = None,
    window_s: float = 1.0,
    workers: int | None = None,
    overwrite_extraction: bool = False,
    runs_dir: Path | None = None,
    models_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    checkpoints_dir: Path | None = None,
) -> dict:
    """Run the full XJTU-DV-Beam event-camera ML training & LDV cross-validation pipeline."""
    if not (0.25 <= float(window_s) <= 8.0):
        raise ValueError("window_s must be between 0.25 and 8.0 seconds")
    t_start = time.perf_counter()

    orig_runs_dir = ana_mod.RUNS_DIR
    orig_models_dir = ml_mod.MODELS_DIR
    if runs_dir is not None:
        ana_mod.RUNS_DIR = Path(runs_dir)
    if models_dir is not None:
        ml_mod.MODELS_DIR = Path(models_dir)

    try:
        ds = XJTUDVBeamDataset(root_dir=dataset_dir or DEFAULT_XJTU_BEAM_DIR)
        samples = ds.discover()
        print(f"[ml.train] Discovered {len(samples)} XJTU-DV-Beam event-camera clips.")

        print("[ml.train] Extracting H-beam event-stream traces & LDV ground truth in parallel...")
        extracted = extract_dataset_parallel(
            samples=samples,
            runs_dir=ana_mod.RUNS_DIR,
            roi_preset="beam_edge",
            workers=workers,
            overwrite=overwrite_extraction,
        )
        ldv_cv = compute_ldv_cross_validation(extracted)
        print(
            f"[ml.train] Beam extraction complete: {len(extracted)} clips | "
            f"Optical vs LDV median peak diff={ldv_cv['median_peak_diff_hz']} Hz "
            f"({ldv_cv['within_0_5hz_pct']}% within ±0.5 Hz)"
        )

        model_names = {
            "XJTU-DV-Beam Lighting Classifier (Off/On)",
            "XJTU-DV-Beam Bias Setup Classifier (Set 1/2/3)",
            "XJTU-DV-Beam Clean Baseline Autoencoder (Off Set1)",
        }
        _remove_existing_models_by_name(model_names)

        print("[ml.train] Training XJTU-DV-Beam classifiers, anomaly autoencoder & LOO-group CV...")

        def _task_lighting_clf():
            if len({it["lighting_class"] for it in extracted}) < 2:
                return None, None
            labeled = [{"run_id": it["run_id"], "label": it["lighting_class"]} for it in extracted]
            res = ml_mod.run_state_classifier(
                labeled_runs=labeled,
                predict_run_id=extracted[-1]["run_id"],
                window_s=window_s,
                epochs=180,
                save_model_name="XJTU-DV-Beam Lighting Classifier (Off/On)",
            )
            logo = (
                _leave_one_group_out_cv(
                    extracted,
                    label_fn=lambda it: it["lighting_class"],
                    group_key="setup",
                    window_s=window_s,
                    epochs=180,
                )
                if len({it["setup"] for it in extracted}) >= 2
                else None
            )
            return res, logo

        def _task_setup_clf():
            if len({it["setup_class"] for it in extracted}) < 2:
                return None, None
            labeled = [{"run_id": it["run_id"], "label": it["setup_class"]} for it in extracted]
            res = ml_mod.run_state_classifier(
                labeled_runs=labeled,
                predict_run_id=extracted[-1]["run_id"],
                window_s=window_s,
                epochs=200,
                save_model_name="XJTU-DV-Beam Bias Setup Classifier (Set 1/2/3)",
            )
            logo = (
                _leave_one_group_out_cv(
                    extracted,
                    label_fn=lambda it: it["setup_class"],
                    group_key="trial",
                    window_s=window_s,
                    epochs=200,
                )
                if len({it["trial"] for it in extracted}) >= 2
                else None
            )
            return res, logo

        def _task_beam_ae():
            base_items = [it for it in extracted if it["lighting"] == "Off" and it["setup"] == "set1"]
            if not base_items:
                base_items = [extracted[0]]
            test_item = next((it for it in extracted if it["lighting"] == "On"), extracted[-1])
            res = ml_mod.run_anomaly_detection(
                baseline_run_ids=[it["run_id"] for it in base_items],
                test_run_id=test_item["run_id"],
                window_s=window_s,
                epochs=120,
                threshold_pct=95.0,
                save_model_name="XJTU-DV-Beam Clean Baseline Autoencoder (Off Set1)",
            )
            all_eval = _evaluate_autoencoder_on_all(res["saved_model"]["id"], extracted)
            return res, all_eval, [it["sample_id"] for it in base_items]

        with ThreadPoolExecutor(max_workers=3) as pool:
            f_light = pool.submit(_task_lighting_clf)
            f_setup = pool.submit(_task_setup_clf)
            f_ae = pool.submit(_task_beam_ae)

            light_res, light_logo = f_light.result()
            setup_res, setup_logo = f_setup.result()
            ae_res, ae_eval, ae_clips = f_ae.result()

        raw_saved = [
            m
            for m in (
                light_res["saved_model"] if light_res else None,
                setup_res["saved_model"] if setup_res else None,
                ae_res["saved_model"],
            )
            if m is not None
        ]
        ckpt_dir = Path(checkpoints_dir) if checkpoints_dir is not None else (CHECKPOINTS_ROOT / "xjtu_dv_beam")
        mirrored_models = _mirror_checkpoints(raw_saved, ckpt_dir)

        smoke_item = next((it for it in extracted if it["lighting"] == "On"), extracted[0])
        roundtrip_checks = []
        for m in mirrored_models:
            pred = ml_mod.predict_with_saved_model(m["id"], smoke_item["run_id"])
            if pred["kind"] == "autoencoder":
                outcome = f"{pred['result']['verdict']} ({pred['result']['anomaly_pct']}%)"
            else:
                p = pred["result"]["prediction"]
                outcome = f"{p['predicted_class']} ({p['confidence_pct']}%)"
            roundtrip_checks.append({
                "model_id": m["id"],
                "name": m["name"],
                "kind": pred["kind"],
                "probe_clip": smoke_item["sample_id"],
                "outcome": outcome,
            })

        classifiers_report: dict[str, dict] = {}
        if light_res is not None:
            classifiers_report["lighting_2class"] = {
                "title": "Ambient Lighting Condition Classifier (Lights Off vs. Lights On)",
                "holdout": _pack_classifier_holdout(light_res),
                "logo_cv": light_logo,
            }
        if setup_res is not None:
            classifiers_report["setup_3class"] = {
                "title": "Event-Camera Bias / Sensitivity Regime Classifier (Setup 1 / 2 / 3)",
                "holdout": _pack_classifier_holdout(setup_res),
                "logo_cv": setup_logo,
            }

        actual_window_s = float(mirrored_models[0]["window_s"]) if mirrored_models else float(window_s)
        backend_label = light_res["backend"] if light_res else ae_res["backend"]
        elapsed_s = round(time.perf_counter() - t_start, 2)
        report = {
            "dataset": ds.name,
            "capture_fps": BEAM_TRACE_FS_HZ,
            "requested_window_s": float(window_s),
            "window_s": actual_window_s,
            "backend": backend_label,
            "n_clips": len(extracted),
            "n_off": sum(1 for it in extracted if it["lighting"] == "Off"),
            "n_on": sum(1 for it in extracted if it["lighting"] == "On"),
            "elapsed_s": elapsed_s,
            "ldv_cross_validation": ldv_cv,
            "saved_models": mirrored_models,
            "roundtrip_inference_checks": roundtrip_checks,
            "classifiers": classifiers_report,
            "autoencoders": {
                "clean_off_set1": {
                    "title": "Clean Baseline Autoencoder (Lights Off · Setup 1)",
                    "baseline_clips": ae_clips,
                    "threshold": ae_res["threshold"],
                    "baseline_mean_score": ae_res["baseline_mean_score"],
                    "final_loss": ae_res["loss_curve"][-1]["loss"] if ae_res["loss_curve"] else None,
                    "all_clips_eval": ae_eval,
                },
            },
        }

        art_dir = Path(artifacts_dir) if artifacts_dir is not None else (ARTIFACTS_ROOT / "xjtu_dv_beam")
        art_dir.mkdir(parents=True, exist_ok=True)
        (art_dir / "extraction_manifest.json").write_text(json.dumps(extracted, indent=2), encoding="utf-8")
        (art_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (art_dir / "training_report.md").write_text(_format_xjtu_beam_markdown_report(report), encoding="utf-8")

        print(f"[ml.train] Saved {len(mirrored_models)} XJTU-DV-Beam checkpoints to {ckpt_dir} and {ml_mod.MODELS_DIR}")
        print(f"[ml.train] Wrote XJTU-DV-Beam report to {art_dir / 'training_report.md'} in {elapsed_s}s.")
        return report
    finally:
        ana_mod.RUNS_DIR = orig_runs_dir
        ml_mod.MODELS_DIR = orig_models_dir


def train_xjtu_dv_rotor(
    dataset_dir: Path | str | None = None,
    window_s: float = 1.0,
    workers: int | None = None,
    overwrite_extraction: bool = False,
    runs_dir: Path | None = None,
    models_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    checkpoints_dir: Path | None = None,
) -> dict:
    """Run the full XJTU-DV-Rotor event-camera bearing fault training & unseen-angle CV pipeline."""
    if not (0.25 <= float(window_s) <= 8.0):
        raise ValueError("window_s must be between 0.25 and 8.0 seconds")
    t_start = time.perf_counter()

    orig_runs_dir = ana_mod.RUNS_DIR
    orig_models_dir = ml_mod.MODELS_DIR
    if runs_dir is not None:
        ana_mod.RUNS_DIR = Path(runs_dir)
    if models_dir is not None:
        ml_mod.MODELS_DIR = Path(models_dir)

    try:
        ds = XJTUDVRotorDataset(root_dir=dataset_dir or DEFAULT_XJTU_ROTOR_DIR)
        samples = ds.discover()
        print(f"[ml.train] Discovered {len(samples)} XJTU-DV-Rotor event-camera clips.")

        print("[ml.train] Extracting bearing-rotor 1000 Hz event-centroid traces in parallel...")
        extracted = extract_dataset_parallel(
            samples=samples,
            runs_dir=ana_mod.RUNS_DIR,
            roi_preset="event_centroid",
            workers=workers,
            overwrite=overwrite_extraction,
        )

        signal_summary = [
            {
                "sample_id": it["sample_id"],
                "fault_class": it["fault_class"],
                "angle": it["angle"],
                "rpm": it["rpm"],
                "expected_1x_hz": round(float(it["rpm"]) / 60.0, 2) if it["rpm"] else 0.0,
                "peak_hz": it["metrics"].get("peak_hz"),
                "rms_x_px": it["metrics"].get("rms_x_px"),
                "rms_y_px": it["metrics"].get("rms_y_px"),
            }
            for it in extracted
        ]
        peak_errs = [
            abs(float(r["peak_hz"]) - r["expected_1x_hz"])
            for r in signal_summary
            if r["peak_hz"] is not None and r["expected_1x_hz"] > 0
        ]
        med_1x_err = round(float(np.median(peak_errs)), 3) if peak_errs else None
        print(
            f"[ml.train] Rotor extraction complete: {len(extracted)} clips | "
            f"median 1x shaft peak error={med_1x_err} Hz"
        )

        model_names = {
            "XJTU-DV-Rotor Bearing Fault Classifier (4-Class)",
            "XJTU-DV-Rotor Health Binary Classifier (Healthy vs Faulty)",
            "XJTU-DV-Rotor Speed Classifier (1000/2000 RPM)",
            "XJTU-DV-Rotor Healthy Baseline Autoencoder (All Speeds)",
            "XJTU-DV-Rotor Healthy 1000 RPM Autoencoder",
        }
        _remove_existing_models_by_name(model_names)

        print("[ml.train] Training XJTU-DV-Rotor classifiers, healthy autoencoders & unseen-angle CV...")

        def _task_fault_4class():
            if len({it["fault_class"] for it in extracted}) < 2:
                return None, None
            labeled = [{"run_id": it["run_id"], "label": it["fault_class"]} for it in extracted]
            probe = next((it for it in extracted if it["fault_class"] == "Ball"), extracted[-1])
            res = ml_mod.run_state_classifier(
                labeled_runs=labeled,
                predict_run_id=probe["run_id"],
                window_s=window_s,
                epochs=220,
                save_model_name="XJTU-DV-Rotor Bearing Fault Classifier (4-Class)",
            )
            logo = (
                _leave_one_group_out_cv(
                    extracted,
                    label_fn=lambda it: it["fault_class"],
                    group_key="angle",
                    window_s=window_s,
                    epochs=220,
                )
                if len({it["angle"] for it in extracted}) >= 2
                else None
            )
            return res, logo

        def _task_health_binary():
            if len({it["health_binary"] for it in extracted}) < 2:
                return None, None
            labeled = [{"run_id": it["run_id"], "label": it["health_binary"]} for it in extracted]
            probe = next((it for it in extracted if it["fault_class"] == "Outer"), extracted[-1])
            res = ml_mod.run_state_classifier(
                labeled_runs=labeled,
                predict_run_id=probe["run_id"],
                window_s=window_s,
                epochs=200,
                save_model_name="XJTU-DV-Rotor Health Binary Classifier (Healthy vs Faulty)",
            )
            logo = (
                _leave_one_group_out_cv(
                    extracted,
                    label_fn=lambda it: it["health_binary"],
                    group_key="angle",
                    window_s=window_s,
                    epochs=200,
                )
                if len({it["angle"] for it in extracted}) >= 2
                else None
            )
            return res, logo

        def _task_speed_clf():
            if len({it["speed_class"] for it in extracted}) < 2:
                return None, None, None
            labeled = [{"run_id": it["run_id"], "label": it["speed_class"]} for it in extracted]
            res = ml_mod.run_state_classifier(
                labeled_runs=labeled,
                predict_run_id=extracted[-1]["run_id"],
                window_s=window_s,
                epochs=180,
                save_model_name="XJTU-DV-Rotor Speed Classifier (1000/2000 RPM)",
            )
            logo_angle = (
                _leave_one_group_out_cv(
                    extracted,
                    label_fn=lambda it: it["speed_class"],
                    group_key="angle",
                    window_s=window_s,
                    epochs=180,
                )
                if len({it["angle"] for it in extracted}) >= 2
                else None
            )
            logo_fault = (
                _leave_one_group_out_cv(
                    extracted,
                    label_fn=lambda it: it["speed_class"],
                    group_key="fault_class",
                    window_s=window_s,
                    epochs=180,
                )
                if len({it["fault_class"] for it in extracted}) >= 2
                else None
            )
            return res, logo_angle, logo_fault

        def _task_ae_healthy_all():
            base_items = [it for it in extracted if it["fault_class"] == "Healthy"]
            if not base_items:
                base_items = [extracted[0]]
            test_item = next((it for it in extracted if it["fault_class"] == "Ball"), extracted[-1])
            res = ml_mod.run_anomaly_detection(
                baseline_run_ids=[it["run_id"] for it in base_items],
                test_run_id=test_item["run_id"],
                window_s=window_s,
                epochs=140,
                threshold_pct=95.0,
                save_model_name="XJTU-DV-Rotor Healthy Baseline Autoencoder (All Speeds)",
            )
            all_eval = _evaluate_autoencoder_on_all(res["saved_model"]["id"], extracted)
            return res, all_eval, [it["sample_id"] for it in base_items]

        def _task_ae_healthy_1000():
            base_items = [it for it in extracted if it["fault_class"] == "Healthy" and it["rpm"] == 1000.0]
            if not base_items:
                base_items = [extracted[0]]
            test_item = next((it for it in extracted if it["fault_class"] == "Ball" and it["rpm"] == 1000.0), extracted[-1])
            res = ml_mod.run_anomaly_detection(
                baseline_run_ids=[it["run_id"] for it in base_items],
                test_run_id=test_item["run_id"],
                window_s=window_s,
                epochs=140,
                threshold_pct=95.0,
                save_model_name="XJTU-DV-Rotor Healthy 1000 RPM Autoencoder",
            )
            all_eval = _evaluate_autoencoder_on_all(res["saved_model"]["id"], extracted)
            return res, all_eval, [it["sample_id"] for it in base_items]

        with ThreadPoolExecutor(max_workers=5) as pool:
            f_fault = pool.submit(_task_fault_4class)
            f_bin = pool.submit(_task_health_binary)
            f_spd = pool.submit(_task_speed_clf)
            f_ae_all = pool.submit(_task_ae_healthy_all)
            f_ae_1k = pool.submit(_task_ae_healthy_1000)

            fault_res, fault_logo = f_fault.result()
            bin_res, bin_logo = f_bin.result()
            spd_res, spd_logo_angle, spd_logo_fault = f_spd.result()
            ae_all_res, ae_all_eval, ae_all_clips = f_ae_all.result()
            ae_1k_res, ae_1k_eval, ae_1k_clips = f_ae_1k.result()

        raw_saved = [
            m
            for m in (
                fault_res["saved_model"] if fault_res else None,
                bin_res["saved_model"] if bin_res else None,
                spd_res["saved_model"] if spd_res else None,
                ae_all_res["saved_model"],
                ae_1k_res["saved_model"],
            )
            if m is not None
        ]
        ckpt_dir = Path(checkpoints_dir) if checkpoints_dir is not None else (CHECKPOINTS_ROOT / "xjtu_dv_rotor")
        mirrored_models = _mirror_checkpoints(raw_saved, ckpt_dir)

        smoke_item = next((it for it in extracted if it["fault_class"] == "Ball"), extracted[0])
        roundtrip_checks = []
        for m in mirrored_models:
            pred = ml_mod.predict_with_saved_model(m["id"], smoke_item["run_id"])
            if pred["kind"] == "autoencoder":
                outcome = f"{pred['result']['verdict']} ({pred['result']['anomaly_pct']}%)"
            else:
                p = pred["result"]["prediction"]
                outcome = f"{p['predicted_class']} ({p['confidence_pct']}%)"
            roundtrip_checks.append({
                "model_id": m["id"],
                "name": m["name"],
                "kind": pred["kind"],
                "probe_clip": smoke_item["sample_id"],
                "outcome": outcome,
            })

        classifiers_report: dict[str, dict] = {}
        if fault_res is not None:
            classifiers_report["bearing_fault_4class"] = {
                "title": "Bearing Fault Classifier (Healthy / Ball / Inner / Outer)",
                "holdout": _pack_classifier_holdout(fault_res),
                "logo_cv": fault_logo,
            }
        if bin_res is not None:
            classifiers_report["health_binary_2class"] = {
                "title": "Bearing Health Binary Classifier (Healthy vs. Faulty)",
                "holdout": _pack_classifier_holdout(bin_res),
                "logo_cv": bin_logo,
            }
        if spd_res is not None:
            classifiers_report["speed_2class"] = {
                "title": "Rotor Speed Classifier (1000 / 2000 RPM)",
                "holdout": _pack_classifier_holdout(spd_res),
                "logo_cv": spd_logo_angle,
                "secondary_cv": spd_logo_fault,
            }

        actual_window_s = float(mirrored_models[0]["window_s"]) if mirrored_models else float(window_s)
        backend_label = fault_res["backend"] if fault_res else ae_all_res["backend"]
        elapsed_s = round(time.perf_counter() - t_start, 2)
        report = {
            "dataset": ds.name,
            "capture_fps": ROTOR_TRACE_FS_HZ,
            "requested_window_s": float(window_s),
            "window_s": actual_window_s,
            "backend": backend_label,
            "n_clips": len(extracted),
            "median_1x_peak_err_hz": med_1x_err,
            "elapsed_s": elapsed_s,
            "signal_summary": signal_summary,
            "saved_models": mirrored_models,
            "roundtrip_inference_checks": roundtrip_checks,
            "classifiers": classifiers_report,
            "autoencoders": {
                "healthy_all_speeds": {
                    "title": "Healthy Baseline Autoencoder (All Angles & Speeds)",
                    "baseline_clips": ae_all_clips,
                    "threshold": ae_all_res["threshold"],
                    "baseline_mean_score": ae_all_res["baseline_mean_score"],
                    "final_loss": ae_all_res["loss_curve"][-1]["loss"] if ae_all_res["loss_curve"] else None,
                    "all_clips_eval": ae_all_eval,
                },
                "healthy_1000_rpm": {
                    "title": "Healthy 1000 RPM Nominal Autoencoder",
                    "baseline_clips": ae_1k_clips,
                    "threshold": ae_1k_res["threshold"],
                    "baseline_mean_score": ae_1k_res["baseline_mean_score"],
                    "final_loss": ae_1k_res["loss_curve"][-1]["loss"] if ae_1k_res["loss_curve"] else None,
                    "all_clips_eval": ae_1k_eval,
                },
            },
        }

        art_dir = Path(artifacts_dir) if artifacts_dir is not None else (ARTIFACTS_ROOT / "xjtu_dv_rotor")
        art_dir.mkdir(parents=True, exist_ok=True)
        (art_dir / "extraction_manifest.json").write_text(json.dumps(extracted, indent=2), encoding="utf-8")
        (art_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (art_dir / "training_report.md").write_text(_format_xjtu_rotor_markdown_report(report), encoding="utf-8")

        print(f"[ml.train] Saved {len(mirrored_models)} XJTU-DV-Rotor checkpoints to {ckpt_dir} and {ml_mod.MODELS_DIR}")
        print(f"[ml.train] Wrote XJTU-DV-Rotor report to {art_dir / 'training_report.md'} in {elapsed_s}s.")
        return report
    finally:
        ana_mod.RUNS_DIR = orig_runs_dir
        ml_mod.MODELS_DIR = orig_models_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Video Mag ML diagnostic models on vibration video datasets.")
    parser.add_argument(
        "--dataset",
        choices=["mendeley", "xjtu_dv_beam", "xjtu_dv_rotor", "all"],
        default="mendeley",
        help="Dataset adapter to train on.",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Override path to dataset root directory.")
    parser.add_argument("--roi-preset", choices=list(VALID_ROI_PRESETS), default=DEFAULT_TARGET_ROI_NAME)
    parser.add_argument("--window-s", type=float, default=None, help="Feature window duration in seconds (default: 0.5 for Mendeley, 1.0 for XJTU-DV).")
    parser.add_argument("--workers", type=int, default=None, help="Parallel worker processes for video/event tracking.")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract traces even if cached.")
    parser.add_argument(
        "--install-checkpoints",
        action="store_true",
        help="Copy pre-trained checkpoints from ml/checkpoints/<dataset>/ into .runtime/ml_models/ without retraining.",
    )
    args = parser.parse_args(argv)

    if args.install_checkpoints:
        targets = (
            ["mendeley_rotor", "xjtu_dv_beam", "xjtu_dv_rotor"]
            if args.dataset == "all"
            else ["mendeley_rotor" if args.dataset == "mendeley" else args.dataset]
        )
        total = 0
        for ds_name in targets:
            installed = install_checkpoints(dataset=ds_name)
            total += len(installed)
            print(f"[ml.train] Installed {len(installed)} checkpoint(s) for {ds_name} into {ml_mod.MODELS_DIR}.")
        print(f"[ml.train] Total installed checkpoints: {total}.")
        return 0

    if args.dataset in ("mendeley", "all"):
        train_mendeley_rotor(
            dataset_dir=args.data_dir if args.dataset == "mendeley" else None,
            roi_preset=args.roi_preset,
            window_s=args.window_s if args.window_s is not None else 0.5,
            workers=args.workers,
            overwrite_extraction=args.overwrite,
        )
    if args.dataset in ("xjtu_dv_beam", "all"):
        train_xjtu_dv_beam(
            dataset_dir=args.data_dir if args.dataset == "xjtu_dv_beam" else None,
            window_s=args.window_s if args.window_s is not None else 1.0,
            workers=args.workers,
            overwrite_extraction=args.overwrite,
        )
    if args.dataset in ("xjtu_dv_rotor", "all"):
        train_xjtu_dv_rotor(
            dataset_dir=args.data_dir if args.dataset == "xjtu_dv_rotor" else None,
            window_s=args.window_s if args.window_s is not None else 1.0,
            workers=args.workers,
            overwrite_extraction=args.overwrite,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
