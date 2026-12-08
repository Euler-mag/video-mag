use crate::app::{AppEvent, MlSubTab, VideoMagApp};
use crate::charts::{
    anomaly_timeline_chart, class_probability_chart, confusion_matrix_chart, horizontal_bar_chart,
    loss_curve_chart, pca_scatter_chart, spectrogram_chart,
};
use crate::models::*;
use crate::theme::*;
use egui::{Context, Frame, Margin, RichText, Stroke, Ui};

pub fn render(app: &mut VideoMagApp, ctx: &Context) {
    egui::CentralPanel::default()
        .frame(Frame::new().fill(BG_APP).inner_margin(Margin::same(18)))
        .show(ctx, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    // Header
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            section_eyebrow(ui, "MACHINE LEARNING · VIBRATION FEATURE DIAGNOSTICS");
                            ui.label(
                                RichText::new("Autoencoder anomaly detection, state classification & spectrogram clustering")
                                    .size(20.0)
                                    .strong()
                                    .color(TEXT_PRIMARY),
                            );
                            muted_note(
                                ui,
                                "Trains lightweight per-machine ML models directly on 14 time- and frequency-domain vibration features extracted from your saved Method B video runs.",
                            );
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if secondary_button(
                                ui,
                                &format!("↻ Refresh runs ({})", app.analysis.runs.len()),
                                !app.ml.busy,
                            )
                            .clicked()
                            {
                                app.refresh_analysis_and_recordings(ctx);
                            }
                        });
                    });

                    ui.add_space(10.0);

                    // Sub-tab switcher
                    well_frame().inner_margin(Margin::same(4)).show(ui, |ui| {
                        ui.columns(4, |cols| {
                            if segmented_option(
                                &mut cols[0],
                                "1. Anomaly Autoencoder",
                                app.ml.sub_tab == MlSubTab::Anomaly,
                                true,
                                None,
                            )
                            .clicked()
                            {
                                app.ml.sub_tab = MlSubTab::Anomaly;
                            }
                            if segmented_option(
                                &mut cols[1],
                                "2. State Classifier",
                                app.ml.sub_tab == MlSubTab::Classify,
                                true,
                                None,
                            )
                            .clicked()
                            {
                                app.ml.sub_tab = MlSubTab::Classify;
                            }
                            if segmented_option(
                                &mut cols[2],
                                "3. STFT Spectrogram",
                                app.ml.sub_tab == MlSubTab::Spectrogram,
                                true,
                                None,
                            )
                            .clicked()
                            {
                                app.ml.sub_tab = MlSubTab::Spectrogram;
                            }
                            let saved_lbl = format!(
                                "4. Saved .pt Models ({})",
                                app.ml.saved_models.len()
                            );
                            if segmented_option(
                                &mut cols[3],
                                &saved_lbl,
                                app.ml.sub_tab == MlSubTab::SavedModels,
                                true,
                                None,
                            )
                            .clicked()
                            {
                                app.ml.sub_tab = MlSubTab::SavedModels;
                            }
                        });
                    });

                    ui.add_space(12.0);

                    if app.ml.sub_tab == MlSubTab::SavedModels {
                        render_saved_models_tab(app, ctx, ui);
                    } else if app.analysis.runs.is_empty() {
                        card_frame().inner_margin(Margin::same(32)).show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.vertical_centered(|ui| {
                                ui.label(RichText::new("◎").size(34.0).color(BORDER_STRONG));
                                ui.add_space(6.0);
                                section_title(ui, "No saved vibration analysis runs yet");
                                ui.add_space(4.0);
                                muted_note(
                                    ui,
                                    "Record or upload a clip on the Vibration Analysis tab and run tracking first — ML diagnostics trains directly on those displacement traces.",
                                );
                            });
                        });
                    } else {
                        match app.ml.sub_tab {
                            MlSubTab::Anomaly => render_anomaly_tab(app, ctx, ui),
                            MlSubTab::Classify => render_classify_tab(app, ctx, ui),
                            MlSubTab::Spectrogram => render_spectrogram_tab(app, ctx, ui),
                            MlSubTab::SavedModels => render_saved_models_tab(app, ctx, ui),
                        }
                    }

                    ui.add_space(12.0);
                    muted_note(
                        ui,
                        "Per-machine ML trained on real extracted video displacement features (pixel units). Not a calibrated industrial diagnostic or medical instrument.",
                    );
                });
        });
}

fn render_anomaly_tab(app: &mut VideoMagApp, ctx: &Context, ui: &mut Ui) {
    let runs = app.analysis.runs.clone();

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.columns(2, |cols| {
            // Left: Healthy baseline checkboxes
            cols[0].vertical(|ui| {
                section_title(ui, "Healthy baseline run(s) (train autoencoder)");
                ui.add_space(6.0);
                well_frame().show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .max_height(150.0)
                        .show(ui, |ui| {
                            for r in &runs {
                                let mut checked = app.ml.baseline_ids.contains(&r.id);
                                let lbl = format!(
                                    "{} · peak {} Hz · RMS {:.4} px",
                                    r.label,
                                    r.metrics
                                        .peak_hz
                                        .map(|h| format!("{h:.2}"))
                                        .unwrap_or_else(|| "—".into()),
                                    r.metrics.rms_total_px
                                );
                                if ui.checkbox(&mut checked, lbl).changed() {
                                    if checked {
                                        app.ml.baseline_ids.insert(r.id.clone());
                                    } else {
                                        app.ml.baseline_ids.remove(&r.id);
                                    }
                                }
                            }
                        });
                });
            });

            // Right: Test run + hyperparams + Run button
            cols[1].vertical(|ui| {
                field_label(ui, "Test run to inspect for anomalies");
                let sel_txt = runs
                    .iter()
                    .find(|r| r.id == app.ml.test_run_id)
                    .map(|r| format!("{} ({:.4} px)", r.label, r.metrics.rms_total_px))
                    .unwrap_or_else(|| "Select run".into());
                egui::ComboBox::from_id_salt("ml_test_run_combo")
                    .width(ui.available_width())
                    .selected_text(sel_txt)
                    .show_ui(ui, |ui| {
                        for r in &runs {
                            let lbl = format!("{} ({:.4} px)", r.label, r.metrics.rms_total_px);
                            ui.selectable_value(&mut app.ml.test_run_id, r.id.clone(), lbl);
                        }
                    });

                ui.add_space(8.0);
                ui.columns(2, |c| {
                    field_label(&mut c[0], "Epochs");
                    c[0].add(egui::DragValue::new(&mut app.ml.ae_epochs).range(20..=300).speed(5));
                    field_label(&mut c[1], "Threshold %ile");
                    c[1].add(
                        egui::DragValue::new(&mut app.ml.threshold_pct)
                            .range(80.0..=99.5)
                            .speed(0.5)
                            .fixed_decimals(1)
                            .suffix("%"),
                    );
                });

                ui.add_space(8.0);
                field_label(ui, "Save .pt checkpoint (optional)");
                ui.add(
                    egui::TextEdit::singleline(&mut app.ml.ae_save_name)
                        .hint_text("e.g. Motor Healthy Baseline")
                        .desired_width(ui.available_width()),
                );

                ui.add_space(10.0);
                let ready =
                    !app.ml.busy && !app.ml.baseline_ids.is_empty() && !app.ml.test_run_id.is_empty();
                let btn_lbl = if app.ml.busy {
                    "Training autoencoder…"
                } else if !app.ml.ae_save_name.trim().is_empty() {
                    "▶ Train, save .pt & detect anomalies"
                } else {
                    "▶ Train baseline & detect anomalies"
                };
                if primary_button(ui, btn_lbl, ready).clicked() {
                    app.ml.busy = true;
                    let save_name = app.ml.ae_save_name.trim().to_string();
                    let payload = MLAnomalyPayload {
                        baseline_run_ids: app.ml.baseline_ids.iter().cloned().collect(),
                        test_run_id: app.ml.test_run_id.clone(),
                        epochs: app.ml.ae_epochs,
                        threshold_pct: app.ml.threshold_pct,
                        save_model_name: if save_name.is_empty() {
                            None
                        } else {
                            Some(save_name)
                        },
                    };
                    app.spawn_bg(ctx, move |api, tx| {
                        let _ = tx.send(AppEvent::MlAnomalyDone(api.run_ml_anomaly(&payload)));
                    });
                }
            });
        });
    });

    if let Some(res) = app.ml.anomaly_result.clone() {
        ui.add_space(12.0);
        let (pill_txt, fg, bg, border) = match res.verdict.as_str() {
            "normal" => (
                "Normal (within baseline)",
                SUCCESS,
                SUCCESS_BG,
                SUCCESS_BORDER,
            ),
            "borderline" => (
                "Borderline deviation",
                WARNING,
                WARNING_BG,
                WARNING_BORDER,
            ),
            _ => ("Anomaly detected", DANGER, DANGER_BG, DANGER_BORDER),
        };

        card_frame().stroke(Stroke::new(1.0, border)).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                section_title(ui, &res.test_label);
                pill_badge(ui, pill_txt, fg, bg, border);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!(
                            "{} · {} · {} train / {} test windows",
                            res.backend, res.architecture, res.baseline_windows, res.test_windows
                        ))
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                    );
                });
            });

            ui.add_space(10.0);
            ui.columns(4, |cols| {
                kpi_card(
                    &mut cols[0],
                    "Anomaly windows",
                    &format!("{:.1}", res.anomaly_pct),
                    "%",
                );
                kpi_card(
                    &mut cols[1],
                    "Test mean MSE",
                    &format!("{:.4}", res.test_mean_score),
                    "",
                );
                kpi_card(
                    &mut cols[2],
                    "Baseline mean MSE",
                    &format!("{:.4}", res.baseline_mean_score),
                    "",
                );
                kpi_card(
                    &mut cols[3],
                    "Learned threshold",
                    &format!("{:.4}", res.threshold),
                    "",
                );
            });

            ui.add_space(12.0);
            ui.columns(2, |cols| {
                well_frame().show(&mut cols[0], |ui| {
                    section_title(ui, "Anomaly score timeline");
                    ui.add_space(4.0);
                    anomaly_timeline_chart(ui, &res.timeline, res.threshold);
                });
                well_frame().show(&mut cols[1], |ui| {
                    section_title(ui, "2D PCA feature-space separation");
                    ui.add_space(4.0);
                    pca_scatter_chart(ui, &res.pca);
                });
            });

            ui.add_space(10.0);
            ui.columns(2, |cols| {
                well_frame().show(&mut cols[0], |ui| {
                    section_title(ui, "Autoencoder training loss");
                    ui.add_space(4.0);
                    loss_curve_chart(ui, "ae_loss_plot", &res.loss_curve, "Reconstruction MSE");
                });
                well_frame().show(&mut cols[1], |ui| {
                    section_title(ui, "Top contributing features (explainability)");
                    ui.add_space(4.0);
                    let bars: Vec<(String, f64)> = res
                        .top_features
                        .iter()
                        .map(|f| (f.label.clone(), f.recon_error))
                        .collect();
                    horizontal_bar_chart(ui, &bars, "", WARNING);
                });
            });
        });
    }
}

fn render_classify_tab(app: &mut VideoMagApp, ctx: &Context, ui: &mut Ui) {
    let runs = app.analysis.runs.clone();

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.columns(2, |cols| {
            // Left: editable class labels per run
            cols[0].vertical(|ui| {
                section_title(ui, "Assign class labels to training runs (blank = exclude)");
                ui.add_space(6.0);
                well_frame().show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .max_height(170.0)
                        .show(ui, |ui| {
                            for r in &runs {
                                ui.horizontal(|ui| {
                                    ui.add_sized(
                                        [160.0, 24.0],
                                        egui::Label::new(
                                            RichText::new(&r.label)
                                                .size(11.5)
                                                .color(TEXT_SECONDARY),
                                        )
                                        .truncate(),
                                    );
                                    let entry = app.ml.run_labels.entry(r.id.clone()).or_default();
                                    ui.add(
                                        egui::TextEdit::singleline(entry)
                                            .desired_width(f32::INFINITY)
                                            .hint_text("e.g. Healthy, Imbalanced, Idle…"),
                                    );
                                });
                            }
                        });
                });
            });

            // Right: predict target + epochs + train button
            cols[1].vertical(|ui| {
                field_label(ui, "Predict class timeline on run");
                let sel_txt = if app.ml.predict_run_id.is_empty() {
                    "None (evaluate holdout only)".to_string()
                } else {
                    runs.iter()
                        .find(|r| r.id == app.ml.predict_run_id)
                        .map(|r| r.label.clone())
                        .unwrap_or_else(|| "None".into())
                };
                egui::ComboBox::from_id_salt("ml_pred_run_combo")
                    .width(ui.available_width())
                    .selected_text(sel_txt)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut app.ml.predict_run_id,
                            String::new(),
                            "None (evaluate holdout only)",
                        );
                        for r in &runs {
                            ui.selectable_value(
                                &mut app.ml.predict_run_id,
                                r.id.clone(),
                                &r.label,
                            );
                        }
                    });

                ui.add_space(8.0);
                field_label(ui, "Training epochs");
                ui.add(egui::DragValue::new(&mut app.ml.clf_epochs).range(20..=400).speed(5));

                ui.add_space(8.0);
                field_label(ui, "Save .pt checkpoint (optional)");
                ui.add(
                    egui::TextEdit::singleline(&mut app.ml.clf_save_name)
                        .hint_text("e.g. Fan 3-State Classifier")
                        .desired_width(ui.available_width()),
                );

                ui.add_space(10.0);
                let labeled_preview: Vec<MLLabeledRunPayload> = runs
                    .iter()
                    .filter_map(|r| {
                        let lbl = app
                            .ml
                            .run_labels
                            .get(&r.id)
                            .map(|s| s.trim())
                            .unwrap_or("");
                        if lbl.is_empty() {
                            None
                        } else {
                            Some(MLLabeledRunPayload {
                                run_id: r.id.clone(),
                                label: lbl.to_string(),
                            })
                        }
                    })
                    .collect();
                let distinct_classes: std::collections::HashSet<&str> =
                    labeled_preview.iter().map(|i| i.label.as_str()).collect();
                let has_enough_classes =
                    labeled_preview.len() >= 2 && distinct_classes.len() >= 2;
                if !has_enough_classes {
                    ui.label(
                        RichText::new(
                            "Assign at least 2 distinct class labels across runs to train.",
                        )
                        .size(11.5)
                        .color(WARNING),
                    );
                    ui.add_space(4.0);
                }
                let ready = !app.ml.busy && has_enough_classes;
                let btn_lbl = if app.ml.busy {
                    "Training classifier…"
                } else if !app.ml.clf_save_name.trim().is_empty() {
                    "▶ Train, save .pt & evaluate"
                } else {
                    "▶ Train & evaluate state classifier"
                };
                if primary_button(ui, btn_lbl, ready).clicked() {
                    let save_name = app.ml.clf_save_name.trim().to_string();
                    let payload = MLClassifyPayload {
                        labeled_runs: labeled_preview,
                        predict_run_id: if app.ml.predict_run_id.is_empty() {
                            None
                        } else {
                            Some(app.ml.predict_run_id.clone())
                        },
                        epochs: app.ml.clf_epochs,
                        save_model_name: if save_name.is_empty() {
                            None
                        } else {
                            Some(save_name)
                        },
                    };
                    app.ml.busy = true;
                    app.spawn_bg(ctx, move |api, tx| {
                        let _ = tx.send(AppEvent::MlClassifyDone(api.run_ml_classify(&payload)));
                    });
                }

                ui.add_space(6.0);
                muted_note(
                    ui,
                    "Uses chronological time-blocked holdout with an overlap guard gap so overlapping windows cannot leak between train and test.",
                );
            });
        });
    });

    if let Some(res) = app.ml.clf_result.clone() {
        ui.add_space(12.0);
        card_frame().show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                section_title(ui, &res.architecture);
                pill_badge(
                    ui,
                    &format!("{} classes", res.classes.len()),
                    SUCCESS,
                    SUCCESS_BG,
                    SUCCESS_BORDER,
                );
                if let Some(ref pred) = res.prediction {
                    pill_badge(
                        ui,
                        &format!(
                            "Predicted: {} ({:.1}%)",
                            pred.predicted_class, pred.confidence_pct
                        ),
                        ACCENT_SOLID,
                        BG_SELECTED,
                        ACCENT,
                    );
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!("{} · {}", res.backend, res.split_method))
                            .size(12.0)
                            .color(TEXT_SECONDARY),
                    );
                });
            });

            ui.add_space(10.0);
            ui.columns(4, |cols| {
                kpi_card(
                    &mut cols[0],
                    "Holdout test accuracy",
                    &format!("{:.1}", res.test_accuracy_pct),
                    "%",
                );
                kpi_card(
                    &mut cols[1],
                    "Macro F1-score",
                    &format!("{:.1}", res.macro_f1_pct),
                    "%",
                );
                kpi_card(
                    &mut cols[2],
                    "Train accuracy",
                    &format!("{:.1}", res.train_accuracy_pct),
                    "%",
                );
                kpi_card(
                    &mut cols[3],
                    "Train / Test windows",
                    &format!("{} / {}", res.train_windows, res.test_windows),
                    "",
                );
            });

            ui.add_space(12.0);
            ui.columns(2, |cols| {
                well_frame().show(&mut cols[0], |ui| {
                    section_title(ui, "Holdout confusion matrix");
                    ui.add_space(4.0);
                    confusion_matrix_chart(ui, &res.classes, &res.confusion_matrix);
                });
                well_frame().show(&mut cols[1], |ui| {
                    section_title(ui, "Permutation feature importance");
                    ui.add_space(4.0);
                    let bars: Vec<(String, f64)> = res
                        .feature_importance
                        .iter()
                        .map(|f| (f.label.clone(), f.importance_pct))
                        .collect();
                    horizontal_bar_chart(ui, &bars, "%", ACCENT_SOLID);
                });
            });

            ui.add_space(10.0);
            ui.columns(2, |cols| {
                well_frame().show(&mut cols[0], |ui| {
                    section_title(ui, "Classifier training loss");
                    ui.add_space(4.0);
                    loss_curve_chart(ui, "clf_loss_plot", &res.loss_curve, "Cross-Entropy Loss");
                });
                well_frame().show(&mut cols[1], |ui| {
                    if let Some(ref pred) = res.prediction {
                        section_title(
                            ui,
                            &format!("Predicted state timeline · {}", pred.run_label),
                        );
                        ui.add_space(4.0);
                        class_probability_chart(ui, &pred.timeline, &res.classes);
                    } else {
                        section_title(ui, "Per-class holdout metrics");
                        ui.add_space(6.0);
                        egui::Grid::new("per_class_grid")
                            .num_columns(5)
                            .striped(true)
                            .spacing([12.0, 6.0])
                            .show(ui, |ui| {
                                for h in ["Class", "Precision", "Recall", "F1", "Support"] {
                                    ui.label(
                                        RichText::new(h).strong().size(11.5).color(TEXT_MUTED),
                                    );
                                }
                                ui.end_row();
                                for c in &res.per_class {
                                    ui.label(&c.label);
                                    ui.label(format!("{:.1}%", c.precision));
                                    ui.label(format!("{:.1}%", c.recall));
                                    ui.label(format!("{:.1}%", c.f1));
                                    ui.label(format!("{}", c.support));
                                    ui.end_row();
                                }
                            });
                    }
                });
            });
        });
    }
}

fn render_spectrogram_tab(app: &mut VideoMagApp, ctx: &Context, ui: &mut Ui) {
    let runs = app.analysis.runs.clone();

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            field_label(ui, "Saved analysis run:");
            let sel_txt = runs
                .iter()
                .find(|r| r.id == app.ml.spec_run_id)
                .map(|r| {
                    format!(
                        "{} ({:.1}s @ {:.1} Hz)",
                        r.label, r.metrics.duration_s, r.metrics.fs_hz
                    )
                })
                .unwrap_or_else(|| "Select run".into());
            egui::ComboBox::from_id_salt("ml_spec_run_combo")
                .width(300.0)
                .selected_text(sel_txt)
                .show_ui(ui, |ui| {
                    for r in &runs {
                        let lbl = format!(
                            "{} ({:.1}s @ {:.1} Hz)",
                            r.label, r.metrics.duration_s, r.metrics.fs_hz
                        );
                        ui.selectable_value(&mut app.ml.spec_run_id, r.id.clone(), lbl);
                    }
                });

            ui.add_space(10.0);
            field_label(ui, "K-Means regimes (k):");
            ui.add(egui::DragValue::new(&mut app.ml.spec_clusters).range(2..=5));

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let ready = !app.ml.busy && !app.ml.spec_run_id.is_empty();
                let lbl = if app.ml.busy {
                    "Computing…"
                } else {
                    "▶ Compute spectrogram & regimes"
                };
                if primary_button(ui, lbl, ready).clicked() {
                    app.ml.busy = true;
                    let payload = MLSpectrogramPayload {
                        run_id: app.ml.spec_run_id.clone(),
                        n_clusters: app.ml.spec_clusters,
                    };
                    app.spawn_bg(ctx, move |api, tx| {
                        let _ = tx.send(AppEvent::MlSpectrogramDone(
                            api.run_ml_spectrogram(&payload),
                        ));
                    });
                }
            });
        });
    });

    if let Some(res) = app.ml.spec_result.clone() {
        ui.add_space(12.0);
        card_frame().show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                section_title(
                    ui,
                    &format!("STFT Spectrogram & K-Means Regimes · {}", res.run_label),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    pill_badge(
                        ui,
                        &format!(
                            "k={} · Silhouette={:.3} · {:.1} Hz",
                            res.regimes.k, res.regimes.silhouette, res.fs_hz
                        ),
                        TEXT_SECONDARY,
                        BG_WELL,
                        BORDER_SUBTLE,
                    );
                });
            });
            ui.add_space(8.0);
            spectrogram_chart(ui, &res.spectrogram, &res.regimes);

            ui.add_space(12.0);
            section_title(ui, "Discovered operating regimes (unsupervised K-Means++)");
            ui.add_space(6.0);
            egui::Grid::new("regimes_summary_grid")
                .num_columns(5)
                .striped(true)
                .spacing([16.0, 6.0])
                .show(ui, |ui| {
                    for h in [
                        "Regime",
                        "Share",
                        "Mean RMS (px)",
                        "Mean Peak Hz",
                        "Spectral Centroid",
                    ] {
                        ui.label(RichText::new(h).strong().size(11.5).color(TEXT_MUTED));
                    }
                    ui.end_row();
                    for row in &res.regimes.summary {
                        let col = CHART_PALETTE[row.regime % CHART_PALETTE.len()];
                        ui.horizontal(|ui| {
                            color_dot(ui, col, 4.5);
                            ui.label(&row.name);
                        });
                        ui.label(format!("{:.1}% ({} win)", row.pct, row.windows));
                        ui.label(format!("{:.4}", row.mean_rms_px));
                        ui.label(format!("{:.2}", row.mean_peak_hz));
                        ui.label(format!("{:.2}", row.mean_centroid_hz));
                        ui.end_row();
                    }
                });
        });
    }
}


fn render_saved_models_tab(app: &mut VideoMagApp, ctx: &Context, ui: &mut Ui) {
    let runs = app.analysis.runs.clone();
    let models = app.ml.saved_models.clone();

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            section_title(ui, "Saved PyTorch (.pt) model checkpoints");
            pill_badge(
                ui,
                &format!("{} saved", models.len()),
                ACCENT_SOLID,
                BG_SELECTED,
                ACCENT,
            );
        });
        ui.add_space(4.0);
        muted_note(
            ui,
            "Models saved from Anomaly Autoencoder or State Classifier persist on disk (.runtime/ml_models/*.pt). Pick any vibration run below to run instant inference without retraining.",
        );

        ui.add_space(10.0);
        ui.horizontal_wrapped(|ui| {
            field_label(ui, "Target run for inference:");
            if runs.is_empty() {
                ui.label(
                    RichText::new("Run Method B Vibration Analysis on a video first")
                        .size(12.0)
                        .color(WARNING),
                );
            } else {
                let sel_txt = runs
                    .iter()
                    .find(|r| r.id == app.ml.infer_run_id)
                    .map(|r| format!("{} ({:.4} px)", r.label, r.metrics.rms_total_px))
                    .unwrap_or_else(|| "Select run".into());
                egui::ComboBox::from_id_salt("ml_saved_infer_run")
                    .width(290.0)
                    .selected_text(sel_txt)
                    .show_ui(ui, |ui| {
                        for r in &runs {
                            let lbl = format!("{} ({:.4} px)", r.label, r.metrics.rms_total_px);
                            ui.selectable_value(&mut app.ml.infer_run_id, r.id.clone(), lbl);
                        }
                    });
            }
        });
    });

    ui.add_space(12.0);

    if models.is_empty() {
        card_frame().inner_margin(Margin::same(28)).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.vertical_centered(|ui| {
                ui.label(RichText::new("◎").size(30.0).color(BORDER_STRONG));
                ui.add_space(6.0);
                section_title(ui, "No saved .pt checkpoints yet");
                ui.add_space(4.0);
                muted_note(
                    ui,
                    "Enter a checkpoint name in Tab 1 (Anomaly Autoencoder) or Tab 2 (State Classifier) and click Train to persist weights as a .pt file.",
                );
            });
        });
        return;
    }

    for m in &models {
        card_frame().show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                section_title(ui, &m.name);
                let kind_lbl = if m.kind == "autoencoder" {
                    "Autoencoder"
                } else {
                    "State Classifier"
                };
                pill_badge(ui, kind_lbl, ACCENT_SOLID, BG_SELECTED, ACCENT);
                pill_badge(
                    ui,
                    &format!(".{}", m.format),
                    SUCCESS,
                    SUCCESS_BG,
                    SUCCESS_BORDER,
                );
                ui.label(
                    RichText::new(format!(
                        "{} · {:.1} KB · window {:.1}s",
                        m.file_name,
                        m.file_size_bytes as f64 / 1024.0,
                        m.window_s
                    ))
                    .size(11.5)
                    .monospace()
                    .color(TEXT_MUTED),
                );
            });
            ui.add_space(4.0);

            let detail = if m.kind == "autoencoder" {
                format!(
                    "{} · {} · threshold {:.4}",
                    m.architecture,
                    m.backend,
                    m.threshold.unwrap_or(0.0)
                )
            } else {
                format!(
                    "{} · {} · classes: {} · holdout acc {:.1}% · macro-F1 {:.1}%",
                    m.architecture,
                    m.backend,
                    m.classes.join(", "),
                    m.test_accuracy_pct.unwrap_or(0.0),
                    m.macro_f1_pct.unwrap_or(0.0),
                )
            };
            muted_note(ui, &detail);

            ui.add_space(8.0);
            ui.horizontal(|ui| {
                let can_infer = !app.ml.busy && !app.ml.infer_run_id.is_empty();
                let infer_lbl = if app.ml.busy {
                    "Running inference…"
                } else {
                    "▶ Run inference on selected run"
                };
                if primary_button(ui, infer_lbl, can_infer).clicked() {
                    app.ml.busy = true;
                    let mid = m.id.clone();
                    let rid = app.ml.infer_run_id.clone();
                    app.spawn_bg(ctx, move |api, tx| {
                        let _ = tx.send(AppEvent::MlModelPredicted(
                            api.predict_saved_ml_model(&mid, &rid),
                        ));
                    });
                }
                if danger_button(ui, "Delete", false, !app.ml.busy).clicked() {
                    let mid = m.id.clone();
                    app.spawn_bg(ctx, move |api, tx| {
                        let res = api.delete_ml_model(&mid);
                        let _ = tx.send(AppEvent::MlModelDeleted { model_id: mid, res });
                    });
                }
            });
        });
        ui.add_space(8.0);
    }
}
