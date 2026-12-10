use crate::app::{AppEvent, MlSubTab, VerifyMode, VideoMagApp, WorkspaceTab};
use crate::charts::{
    anomaly_timeline_chart, class_probability_chart, confusion_matrix_chart, horizontal_bar_chart,
    loss_curve_chart, pca_scatter_chart, spectrogram_chart,
};
use crate::models::*;
use crate::theme::*;
use egui::{
    Align2, Color32, Context, CornerRadius, FontId, Frame, Margin, Pos2, Rect, RichText, Sense,
    Stroke, Ui, Vec2,
};

pub fn render(app: &mut VideoMagApp, ctx: &Context) {
    egui::CentralPanel::default()
        .frame(Frame::new().fill(BG_APP).inner_margin(Margin::same(18)))
        .show(ctx, |ui| {
            let scroll_enabled = !crate::charts::is_pointer_over_interactive_plot(ctx);
            egui::ScrollArea::vertical()
                .id_salt("ml_main_scroll")
                .auto_shrink([false, false])
                .enable_scrolling(scroll_enabled)
                .show(ui, |ui| {
                    page_header(
                        ui,
                        "MACHINE LEARNING · VIBRATION FEATURE DIAGNOSTICS",
                        "Autoencoder anomaly detection, state classification & spectrogram clustering",
                        "Trains lightweight per-machine ML models directly on 14 time- and frequency-domain vibration features extracted from your saved Method B video runs.",
                        |ui| {
                            if secondary_button(
                                ui,
                                &format!("↻ Refresh runs ({})", app.analysis.runs.len()),
                                !app.ml.busy,
                            )
                            .clicked()
                            {
                                app.refresh_analysis_and_recordings(ctx);
                            }
                        },
                    );

                    ui.add_space(10.0);

                    // Sub-tab switcher (full-width equal columns)
                    let prev_sub = app.ml.sub_tab;
                    well_frame().inner_margin(Margin::same(4)).show(ui, |ui| {
                        ui.columns(4, |cols| {
                            if segmented_option_fill(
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
                            if segmented_option_fill(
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
                            if segmented_option_fill(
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
                                "4. Saved Models & Verify ({})",
                                app.ml.saved_models.len()
                            );
                            if segmented_option_fill(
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
                    if app.ml.sub_tab != prev_sub {
                        crate::charts::clear_interactive_plot_zones(ctx);
                    }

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
                let ready = !app.ml.busy && !app.ml.baseline_ids.is_empty();
                let btn_lbl = if app.ml.busy {
                    "Training autoencoder…"
                } else if !app.ml.ae_save_name.trim().is_empty() {
                    "▶ Train & Save Model"
                } else {
                    "▶ Train Autoencoder"
                };
                if primary_button(ui, btn_lbl, ready).clicked() {
                    app.ml.busy = true;
                    let save_name = app.ml.ae_save_name.trim().to_string();
                    let payload = MLAnomalyPayload {
                        baseline_run_ids: app.ml.baseline_ids.iter().cloned().collect(),
                        test_run_id: if app.ml.test_run_id.is_empty() {
                            None
                        } else {
                            Some(app.ml.test_run_id.clone())
                        },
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
            ui.horizontal_wrapped(|ui| {
                section_title(ui, &res.test_label);
                pill_badge(ui, pill_txt, fg, bg, border);
            });
            ui.add_space(2.0);
            muted_note(
                ui,
                &format!(
                    "{} · {} · {} train / {} test windows",
                    res.backend, res.architecture, res.baseline_windows, res.test_windows
                ),
            );

            ui.add_space(10.0);
            // Post-training Save Model bar (Train -> Name -> Save -> Verify flow!)
            if let Some(ref token) = res.trained_token {
                if res.saved_model.is_none() {
                    well_frame()
                        .stroke(Stroke::new(1.0, ACCENT))
                        .inner_margin(Margin::same(10))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new("💾 Save this trained model for Verification / Anomaly Detection:")
                                        .strong()
                                        .size(12.5)
                                        .color(ACCENT_SOLID),
                                );
                                ui.add(
                                    egui::TextEdit::singleline(&mut app.ml.post_train_save_name)
                                        .hint_text("e.g. motor, Motor Test 2")
                                        .desired_width(220.0),
                                );
                                let can_save =
                                    !app.ml.busy && !app.ml.post_train_save_name.trim().is_empty();
                                if primary_button(ui, "💾 Save Model", can_save).clicked() {
                                    app.ml.busy = true;
                                    let tok = token.clone();
                                    let name = app.ml.post_train_save_name.trim().to_string();
                                    app.spawn_bg(ctx, move |api, tx| {
                                        let _ = tx.send(AppEvent::MlPendingModelSaved(
                                            api.save_pending_ml_model(&tok, &name),
                                        ));
                                    });
                                }
                            });
                        });
                    ui.add_space(10.0);
                }
            }

            let match_pct = if res.match_pct > 0.0 || res.anomaly_pct > 0.0 {
                res.match_pct
            } else {
                (100.0 - res.anomaly_pct).clamp(0.0, 100.0)
            };
            ui.columns(4, |cols| {
                kpi_card(
                    &mut cols[0],
                    "Anomaly",
                    &format!("{:.1}", res.anomaly_pct),
                    "%",
                );
                kpi_card(
                    &mut cols[1],
                    "Match",
                    &format!("{:.1}", match_pct),
                    "%",
                );
                kpi_card(
                    &mut cols[2],
                    "Test / Base MSE",
                    &format!("{:.3} / {:.3}", res.test_mean_score, res.baseline_mean_score),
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
                    ui.set_min_width(ui.available_width());
                    section_title(ui, "Anomaly score timeline");
                    chart_hint(ui);
                    ui.add_space(4.0);
                    anomaly_timeline_chart(ui, &res.timeline, res.threshold);
                });
                well_frame().show(&mut cols[1], |ui| {
                    ui.set_min_width(ui.available_width());
                    section_title(ui, "2D PCA feature-space separation");
                    chart_hint(ui);
                    ui.add_space(4.0);
                    pca_scatter_chart(ui, &res.pca);
                });
            });

            ui.add_space(10.0);
            ui.columns(2, |cols| {
                well_frame().show(&mut cols[0], |ui| {
                    ui.set_min_width(ui.available_width());
                    section_title(ui, "Autoencoder training loss");
                    chart_hint(ui);
                    ui.add_space(4.0);
                    loss_curve_chart(ui, "ae_loss_plot", &res.loss_curve, "Reconstruction MSE");
                });
                well_frame().show(&mut cols[1], |ui| {
                    ui.set_min_width(ui.available_width());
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
            ui.horizontal_wrapped(|ui| {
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
            });
            ui.add_space(2.0);
            muted_note(ui, &format!("{} · {}", res.backend, res.split_method));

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
                    ui.set_min_width(ui.available_width());
                    section_title(ui, "Holdout confusion matrix");
                    ui.add_space(4.0);
                    confusion_matrix_chart(ui, &res.classes, &res.confusion_matrix);
                });
                well_frame().show(&mut cols[1], |ui| {
                    ui.set_min_width(ui.available_width());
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
                    ui.set_min_width(ui.available_width());
                    section_title(ui, "Classifier training loss");
                    chart_hint(ui);
                    ui.add_space(4.0);
                    loss_curve_chart(ui, "clf_loss_plot", &res.loss_curve, "Cross-Entropy Loss");
                });
                well_frame().show(&mut cols[1], |ui| {
                    ui.set_min_width(ui.available_width());
                    if let Some(ref pred) = res.prediction {
                        section_title(
                            ui,
                            &format!("Predicted state timeline · {}", pred.run_label),
                        );
                        chart_hint(ui);
                        ui.add_space(4.0);
                        class_probability_chart(ui, &pred.timeline, &res.classes);
                    } else {
                        section_title(ui, "Per-class holdout metrics");
                        ui.add_space(6.0);
                        egui::ScrollArea::horizontal()
                            .id_salt("per_class_hscroll")
                            .show(ui, |ui| {
                                egui::Grid::new("per_class_grid")
                                    .num_columns(5)
                                    .striped(true)
                                    .spacing([12.0, 6.0])
                                    .show(ui, |ui| {
                                        for h in ["Class", "Precision", "Recall", "F1", "Support"] {
                                            ui.label(
                                                RichText::new(h)
                                                    .strong()
                                                    .size(11.5)
                                                    .color(TEXT_MUTED),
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
        ui.horizontal_wrapped(|ui| {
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
            let combo_w = ui.available_width().clamp(180.0, 300.0);
            egui::ComboBox::from_id_salt("ml_spec_run_combo")
                .width(combo_w)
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

            ui.add_space(6.0);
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
            card_header(
                ui,
                &format!("STFT Spectrogram & K-Means Regimes · {}", res.run_label),
                |ui| {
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
                },
            );
            ui.add_space(8.0);
            spectrogram_chart(ui, &res.spectrogram, &res.regimes);

            ui.add_space(12.0);
            section_title(ui, "Discovered operating regimes (unsupervised K-Means++)");
            ui.add_space(6.0);
            egui::ScrollArea::horizontal()
                .id_salt("regimes_summary_hscroll")
                .show(ui, |ui| {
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
                                ui.label(
                                    RichText::new(h).strong().size(11.5).color(TEXT_MUTED),
                                );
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
        });
    }
}


fn format_pipeline_summary(cfg: &Option<serde_json::Value>) -> String {
    let Some(v) = cfg.as_ref() else {
        return String::new();
    };
    let mut parts: Vec<String> = Vec::new();
    if let Some(mag) = v.get("mag_config") {
        if mag.get("source").and_then(|s| s.as_str()) == Some("video_job") {
            let mode = mag
                .get("settings")
                .and_then(|s| s.get("mode"))
                .and_then(|s| s.as_str())
                .unwrap_or("motion");
            let method = mag
                .get("settings")
                .and_then(|s| s.get("method"))
                .and_then(|s| s.as_str())
                .unwrap_or("linear");
            let gain = mag.get("gain").and_then(|g| g.as_u64()).unwrap_or(10);
            let low = mag.get("low_hz").and_then(|g| g.as_f64()).unwrap_or(0.7);
            let high = mag.get("high_hz").and_then(|g| g.as_f64()).unwrap_or(3.0);
            parts.push(format!(
                "Process Video: {mode}/{method} {gain}× ({low:.1}–{high:.1} Hz)"
            ));
        } else if let Some(lc) = mag.get("live_config") {
            let mode = lc.get("mode").and_then(|s| s.as_str()).unwrap_or("motion");
            let method = lc.get("method").and_then(|s| s.as_str()).unwrap_or("linear");
            let gain = lc.get("gain").and_then(|g| g.as_f64()).unwrap_or(10.0);
            let low = lc.get("low").and_then(|g| g.as_f64()).unwrap_or(0.7);
            let high = lc.get("high").and_then(|g| g.as_f64()).unwrap_or(3.0);
            parts.push(format!(
                "Live: {mode}/{method} {gain:.0}× ({low:.1}–{high:.1} Hz)"
            ));
        }
    }
    if let Some(hz) = v.get("baseline_peak_hz").and_then(|h| h.as_f64()) {
        if hz > 0.0 {
            parts.push(format!("Baseline Peak {hz:.2} Hz ({:.0} RPM)", hz * 60.0));
        }
    }
    if v.get("target_roi").and_then(|r| r.as_array()).is_some() {
        parts.push("ROI saved".into());
    }
    parts.join(" · ")
}

fn apply_saved_live_settings(app: &mut VideoMagApp, ctx: &Context, model: &SavedModelSummary) {
    let Some(ref cfg) = model.pipeline_config else {
        return;
    };
    let mut live_cfg_opt: Option<LiveConfig> = None;
    if let Some(lc_val) = cfg
        .get("mag_config")
        .and_then(|m| m.get("live_config"))
        .cloned()
    {
        if let Ok(mut lc) = serde_json::from_value::<LiveConfig>(lc_val) {
            // If capture is already running, preserve current FPS and clamp frequency band below Nyquist
            // so backend accepts the live setting update without requiring capture restart.
            if matches!(app.live.status.state.as_str(), "starting" | "running") {
                lc.fps = app.live.status.config.fps;
                let max_hz = (lc.fps as f64 / 2.0 - 0.1).max(0.2);
                if lc.high >= lc.fps as f64 / 2.0 {
                    lc.high = max_hz;
                }
                if lc.low >= lc.high {
                    lc.low = (lc.high * 0.25).max(0.1).min((lc.high - 0.05).max(0.05));
                }
            }
            live_cfg_opt = Some(lc);
        }
    }
    let target_roi: Option<[f64; 4]> = cfg
        .get("target_roi")
        .and_then(|v| serde_json::from_value(v.clone()).ok());
    let ref_roi: Option<[f64; 4]> = cfg
        .get("reference_roi")
        .and_then(|v| serde_json::from_value(v.clone()).ok());

    if live_cfg_opt.is_none() && target_roi.is_none() {
        return;
    }

    let model_name = model.name.clone();
    app.spawn_bg(ctx, move |api, tx| {
        let res = match (live_cfg_opt, target_roi.is_some() || ref_roi.is_some()) {
            (Some(lc), true) => {
                let payload = SettingsPayload::from_config(
                    &lc,
                    format!("Applied saved settings from '{model_name}'"),
                );
                let roi_payload = RoiUpdatePayload {
                    target: target_roi,
                    reference: ref_roi,
                    white_marker: None,
                    clear_target: false,
                    clear_reference: ref_roi.is_none(),
                    clear_white_marker: false,
                };
                api.apply_settings(&payload)
                    .and_then(|_| api.update_rois(&roi_payload))
            }
            (Some(lc), false) => {
                let payload = SettingsPayload::from_config(
                    &lc,
                    format!("Applied saved settings from '{model_name}'"),
                );
                api.apply_settings(&payload)
            }
            (None, true) => {
                let roi_payload = RoiUpdatePayload {
                    target: target_roi,
                    reference: ref_roi,
                    white_marker: None,
                    clear_target: false,
                    clear_reference: ref_roi.is_none(),
                    clear_white_marker: false,
                };
                api.update_rois(&roi_payload)
            }
            (None, false) => return,
        };
        let _ = tx.send(AppEvent::ActionStatus {
            res,
            bump_stream: false,
            toast: Some(format!("Applied saved settings & ROI from '{model_name}'.")),
        });
    });
}

fn render_verify_panel(
    app: &mut VideoMagApp,
    ctx: &Context,
    ui: &mut Ui,
    model: &SavedModelSummary,
) {
    card_frame()
        .stroke(Stroke::new(1.5, ACCENT))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            card_header(
                ui,
                &format!("🔍 Anomaly Detection · {}", model.name),
                |ui| {
                    if secondary_button(ui, "× Close", !app.ml.busy && !app.live.status.recording)
                        .clicked()
                    {
                        app.ml.verify_model_id = None;
                        app.ml.verify_result = None;
                    }
                },
            );
            let summary = format_pipeline_summary(&model.pipeline_config);
            if !summary.is_empty() {
                muted_note(ui, &format!("Using saved settings: {summary}"));
            } else {
                muted_note(
                    ui,
                    "Verify vibration against this saved baseline using Live Feed or Upload Video.",
                );
            }

            ui.add_space(10.0);
            // Mode selector: Live Feed vs Upload Feed
            well_frame().inner_margin(Margin::same(4)).show(ui, |ui| {
                ui.columns(2, |cols| {
                    if segmented_option_fill(
                        &mut cols[0],
                        "📹 Live Feed (Record & Check)",
                        app.ml.verify_mode == VerifyMode::LiveFeed,
                        !app.ml.busy && !app.live.status.recording,
                        None,
                    )
                    .clicked()
                    {
                        app.ml.verify_mode = VerifyMode::LiveFeed;
                        apply_saved_live_settings(app, ctx, model);
                    }
                    if segmented_option_fill(
                        &mut cols[1],
                        "📂 Upload Video (Auto-Magnify & Check)",
                        app.ml.verify_mode == VerifyMode::UploadFeed,
                        !app.ml.busy && !app.live.status.recording,
                        None,
                    )
                    .clicked()
                    {
                        app.ml.verify_mode = VerifyMode::UploadFeed;
                    }
                });
            });

            ui.add_space(10.0);

            match app.ml.verify_mode {
                VerifyMode::LiveFeed => {
                    let is_running = app.live.status.state == "running";
                    let rec_active = app.live.status.recording;

                    // Controls row
                    ui.horizontal_wrapped(|ui| {
                        if !is_running {
                            let selected_ready = app
                                .live
                                .inventory
                                .devices
                                .iter()
                                .find(|d| d.serial == app.live.serial)
                                .map(|d| d.state == "device")
                                .unwrap_or(false);
                            let can_start =
                                !app.live.busy && (app.live.source == "demo" || selected_ready);
                            if primary_button(ui, "▶ Start Live Camera", can_start).clicked() {
                                app.live.busy = true;
                                let settings_payload = SettingsPayload::from_config(
                                    &app.live.settings,
                                    "Started from Verify Live Feed",
                                );
                                let start_payload = StartCapturePayload {
                                    source: app.live.source.clone(),
                                    serial: if app.live.serial.is_empty() {
                                        None
                                    } else {
                                        Some(app.live.serial.clone())
                                    },
                                    camera_id: if app.live.camera_id.is_empty() {
                                        None
                                    } else {
                                        Some(app.live.camera_id.clone())
                                    },
                                    camera_size: app.live.camera_size.clone(),
                                    camera_torch: app.live.camera_torch,
                                };
                                app.spawn_bg(ctx, move |api, tx| {
                                    let res = api
                                        .apply_settings(&settings_payload)
                                        .and_then(|_| api.start_capture(&start_payload));
                                    let _ = tx.send(AppEvent::ActionStatus {
                                        res,
                                        bump_stream: true,
                                        toast: Some("Live camera started.".into()),
                                    });
                                });
                            }
                            if secondary_button(ui, "Open Live Camera tab…", true).clicked() {
                                app.tab = WorkspaceTab::Live;
                            }
                        } else {
                            let rec_lbl = if rec_active {
                                "■ Stop & Detect Anomaly"
                            } else {
                                "● Record for Anomaly Check"
                            };
                            let rec_enabled = !app.live.busy && !app.ml.busy;
                            if danger_button(ui, rec_lbl, rec_active, rec_enabled).clicked() {
                                if rec_active {
                                    app.live.busy = true;
                                    let mid = model.id.clone();
                                    app.spawn_bg(ctx, move |api, tx| {
                                        let _ = tx.send(AppEvent::MlVerifyRecordingStopped {
                                            model_id: mid,
                                            res: api.stop_recording(),
                                        });
                                    });
                                } else {
                                    app.live.busy = true;
                                    app.ml.verify_result = None;
                                    app.spawn_bg(ctx, move |api, tx| {
                                        let _ = tx.send(AppEvent::ActionStatus {
                                            res: api.start_recording("original"),
                                            bump_stream: false,
                                            toast: Some(
                                                "Recording live vibration… Click Stop & Detect Anomaly when ready (3–5s recommended)."
                                                    .into(),
                                            ),
                                        });
                                    });
                                }
                            }
                            if secondary_button(
                                ui,
                                "↻ Re-apply Saved Settings",
                                !rec_active && !app.live.busy,
                            )
                            .clicked()
                            {
                                apply_saved_live_settings(app, ctx, model);
                            }
                            if rec_active {
                                pill_badge(
                                    ui,
                                    "● RECORDING LIVE…",
                                    DANGER,
                                    DANGER_BG,
                                    DANGER_BORDER,
                                );
                            }
                        }
                    });

                    ui.add_space(8.0);
                    // Live Original + Amplified preview viewports
                    let vw = ((ui.available_width() - 14.0) * 0.5).max(200.0);
                    let vh = (vw * 9.0 / 16.0).clamp(160.0, 290.0);
                    ui.columns(2, |cols| {
                        for (idx, (title, is_orig)) in
                            [("Live Original (same camera)", true), ("Live Magnified", false)]
                                .into_iter()
                                .enumerate()
                        {
                            well_frame().inner_margin(Margin::same(8)).show(&mut cols[idx], |ui| {
                                ui.label(
                                    RichText::new(title)
                                        .size(11.5)
                                        .strong()
                                        .color(TEXT_SECONDARY),
                                );
                                ui.add_space(4.0);
                                let w = ui.available_width().max(120.0);
                                let (rect, _) =
                                    ui.allocate_exact_size(Vec2::new(w, vh), Sense::hover());
                                let painter = ui.painter_at(rect);
                                painter.rect_filled(
                                    rect,
                                    CornerRadius::same(6),
                                    Color32::from_rgb(8, 11, 17),
                                );
                                let tex_info = if is_orig {
                                    app.live
                                        .original_stream
                                        .texture(ctx, "verify_live_orig_tex")
                                        .map(|t| (t.id(), t.size()))
                                } else {
                                    app.live
                                        .amplified_stream
                                        .texture(ctx, "verify_live_amp_tex")
                                        .map(|t| (t.id(), t.size()))
                                };
                                if let Some((tex_id, size)) = tex_info {
                                    let aspect = if size[1] > 0 {
                                        size[0] as f32 / size[1] as f32
                                    } else {
                                        16.0 / 9.0
                                    };
                                    let img_rect = fit_aspect_rect(rect, aspect);
                                    painter.image(
                                        tex_id,
                                        img_rect,
                                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                        Color32::WHITE,
                                    );
                                    if is_orig {
                                        crate::views::live::draw_roi_overlays(
                                            &painter,
                                            img_rect,
                                            app.live.status.rois.target,
                                            app.live.status.rois.reference,
                                            None,
                                            crate::app::RoiBrush::Target,
                                        );
                                    }
                                } else {
                                    painter.text(
                                        rect.center(),
                                        Align2::CENTER_CENTER,
                                        if is_running {
                                            "Waiting for frames…"
                                        } else {
                                            "Start Live Camera above"
                                        },
                                        FontId::proportional(12.0),
                                        TEXT_MUTED,
                                    );
                                }
                            });
                        }
                    });
                }
                VerifyMode::UploadFeed => {
                    ui.horizontal_wrapped(|ui| {
                        let btn_lbl = if app.ml.busy {
                            "Processing & verifying video…"
                        } else {
                            "📂 Choose Video to Verify Anomaly…"
                        };
                        if primary_button(ui, btn_lbl, !app.ml.busy).clicked() {
                            app.ml.busy = true;
                            app.ml.verify_result = None;
                            app.ml.verify_status_msg =
                                "Uploading video, applying saved settings, and running ML anomaly detection…"
                                    .into();
                            let mid = model.id.clone();
                            app.spawn_bg(ctx, move |api, tx| {
                                let picked = rfd::FileDialog::new()
                                    .add_filter(
                                        "Video files",
                                        &["mp4", "mov", "mkv", "avi", "m4v"],
                                    )
                                    .pick_file();
                                match picked {
                                    Some(path) => {
                                        let _ = tx.send(AppEvent::MlVerifyDone(
                                            api.verify_upload_with_model(&mid, &path),
                                        ));
                                    }
                                    None => {
                                        let _ = tx.send(AppEvent::MlVerifyUploadPickCancelled);
                                    }
                                }
                            });
                        }
                        muted_note(
                            ui,
                            "Automatically reuses the exact magnification settings & ROI saved with this model.",
                        );
                    });
                }
            }

            if app.ml.busy && !app.ml.verify_status_msg.is_empty() {
                ui.add_space(10.0);
                well_frame().inner_margin(Margin::same(10)).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(
                            RichText::new(&app.ml.verify_status_msg)
                                .size(12.5)
                                .color(ACCENT_SOLID),
                        );
                    });
                });
            }

            // Verification Result Display (Big Anomaly % & Match %)
            if let Some(res) = app.ml.verify_result.clone() {
                ui.add_space(12.0);
                let (verdict_txt, fg, bg, border) = match res.verdict.as_str() {
                    "normal" => (
                        "MATCHES BASELINE (LOW ANOMALY)",
                        SUCCESS,
                        SUCCESS_BG,
                        SUCCESS_BORDER,
                    ),
                    "borderline" => (
                        "MODERATE DEVIATION",
                        WARNING,
                        WARNING_BG,
                        WARNING_BORDER,
                    ),
                    _ => ("ANOMALY DETECTED", DANGER, DANGER_BG, DANGER_BORDER),
                };

                let match_pct = if res.match_pct > 0.0 || res.anomaly_pct > 0.0 {
                    res.match_pct
                } else {
                    (100.0 - res.anomaly_pct).clamp(0.0, 100.0)
                };

                well_frame()
                    .stroke(Stroke::new(1.5, border))
                    .inner_margin(Margin::same(14))
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            section_title(
                                ui,
                                &format!("Result · {}", app.ml.verify_model_name),
                            );
                            pill_badge(ui, verdict_txt, fg, bg, border);
                            if app.ml.verify_magnified_with_saved {
                                pill_badge(
                                    ui,
                                    "Auto-magnified with saved settings",
                                    ACCENT_SOLID,
                                    BG_SELECTED,
                                    ACCENT,
                                );
                            }
                        });
                        ui.add_space(10.0);

                        // Big prominent Anomaly % and Match % readout
                        ui.columns(4, |cols| {
                            well_frame()
                                .stroke(Stroke::new(1.0, border))
                                .inner_margin(Margin::same(10))
                                .show(&mut cols[0], |ui| {
                                    ui.set_min_width(ui.available_width());
                                    ui.label(
                                        RichText::new("ANOMALY")
                                            .size(10.5)
                                            .strong()
                                            .color(TEXT_MUTED),
                                    );
                                    ui.label(
                                        RichText::new(format!("{:.1}%", res.anomaly_pct))
                                            .size(28.0)
                                            .strong()
                                            .color(fg),
                                    );
                                });
                            well_frame()
                                .inner_margin(Margin::same(10))
                                .show(&mut cols[1], |ui| {
                                    ui.set_min_width(ui.available_width());
                                    ui.label(
                                        RichText::new("MATCH SCORE")
                                            .size(10.5)
                                            .strong()
                                            .color(TEXT_MUTED),
                                    );
                                    ui.label(
                                        RichText::new(format!("{:.1}%", match_pct))
                                            .size(28.0)
                                            .strong()
                                            .color(if match_pct >= 78.0 {
                                                SUCCESS
                                            } else if match_pct >= 65.0 {
                                                WARNING
                                            } else {
                                                DANGER
                                            }),
                                    );
                                });
                            let freq_cmp = match (res.baseline_peak_hz, res.test_peak_hz) {
                                (Some(b), Some(t)) => format!("{b:.1} → {t:.1}"),
                                (_, Some(t)) => format!("{t:.1}"),
                                _ => "—".into(),
                            };
                            kpi_card(&mut cols[2], "Peak Freq (Base → Now)", &freq_cmp, "Hz");
                            kpi_card(
                                &mut cols[3],
                                "MSE (Now / Thresh)",
                                &format!("{:.3} / {:.3}", res.test_mean_score, res.threshold),
                                "",
                            );
                        });

                        ui.add_space(8.0);
                        ui.add(
                            egui::ProgressBar::new((res.anomaly_pct as f32 / 100.0).clamp(0.0, 1.0))
                                .text(format!(
                                    "Anomaly: {:.1}%   |   Match: {:.1}%",
                                    res.anomaly_pct, match_pct
                                ))
                                .fill(fg),
                        );

                        ui.add_space(10.0);
                        ui.columns(2, |cols| {
                            well_frame().show(&mut cols[0], |ui| {
                                ui.set_min_width(ui.available_width());
                                section_title(ui, "Anomaly score timeline");
                                chart_hint(ui);
                                ui.add_space(4.0);
                                anomaly_timeline_chart(ui, &res.timeline, res.threshold);
                            });
                            well_frame().show(&mut cols[1], |ui| {
                                ui.set_min_width(ui.available_width());
                                section_title(ui, "Top contributing differences");
                                ui.add_space(4.0);
                                let bars: Vec<(String, f64)> = res
                                    .top_features
                                    .iter()
                                    .map(|f| (f.label.clone(), f.recon_error))
                                    .collect();
                                horizontal_bar_chart(ui, &bars, "", fg);
                            });
                        });
                    });
            }
        });
}

fn render_saved_models_tab(app: &mut VideoMagApp, ctx: &Context, ui: &mut Ui) {
    let runs = app.analysis.runs.clone();
    let models = app.ml.saved_models.clone();

    // If a saved model is selected for Verification / Anomaly Detection, show the Verify panel on top!
    if let Some(active_mid) = app.ml.verify_model_id.clone() {
        if let Some(model) = models.iter().find(|m| m.id == active_mid).cloned() {
            render_verify_panel(app, ctx, ui, &model);
            ui.add_space(12.0);
        }
    }

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            section_title(ui, "Saved Models & Anomaly Verification");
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
            "Each saved model stores its neural weights (.pt) plus its exact magnification & ROI settings. Click 'Anomaly Detection' beside any model to verify with Live Feed or Upload Video.",
        );

        ui.add_space(10.0);
        ui.horizontal_wrapped(|ui| {
            field_label(ui, "Quick inference on existing run:");
            if runs.is_empty() {
                ui.label(
                    RichText::new("No saved analysis runs yet")
                        .size(12.0)
                        .color(TEXT_MUTED),
                );
            } else {
                let sel_txt = runs
                    .iter()
                    .find(|r| r.id == app.ml.infer_run_id)
                    .map(|r| format!("{} ({:.4} px)", r.label, r.metrics.rms_total_px))
                    .unwrap_or_else(|| "Select run".into());
                let combo_w = ui.available_width().clamp(180.0, 340.0);
                egui::ComboBox::from_id_salt("ml_saved_infer_run")
                    .width(combo_w)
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
                section_title(ui, "No saved models yet");
                ui.add_space(4.0);
                muted_note(
                    ui,
                    "Train an Autoencoder in Tab 1, give it a name (e.g. 'motor' or 'Motor Test 2'), and click Save Model.",
                );
            });
        });
        return;
    }

    for m in &models {
        let is_verifying = app.ml.verify_model_id.as_deref() == Some(m.id.as_str());
        card_frame()
            .stroke(Stroke::new(
                if is_verifying { 1.5 } else { 1.0 },
                if is_verifying { ACCENT } else { BORDER_SUBTLE },
            ))
            .show(ui, |ui| {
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

                let pipe_summary = format_pipeline_summary(&m.pipeline_config);
                if !pipe_summary.is_empty() {
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new(format!("⚙ Saved settings: {pipe_summary}"))
                            .size(11.5)
                            .color(ACCENT),
                    );
                }

                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    if m.kind == "autoencoder" {
                        let verify_lbl = if is_verifying {
                            "🔍 Anomaly Detection (Active)"
                        } else {
                            "🔍 Anomaly Detection"
                        };
                        if primary_button(
                            ui,
                            verify_lbl,
                            !app.ml.busy && !app.live.status.recording,
                        )
                        .on_hover_text("Verify with Live Feed or Upload Video using saved settings")
                        .clicked()
                        {
                            app.ml.verify_model_id = Some(m.id.clone());
                            app.ml.verify_result = None;
                            app.ml.verify_model_name = m.name.clone();
                            if app.ml.verify_mode == VerifyMode::LiveFeed {
                                apply_saved_live_settings(app, ctx, m);
                            }
                        }
                    }

                    let can_infer = !app.ml.busy && !app.ml.infer_run_id.is_empty();
                    let infer_lbl = if app.ml.busy {
                        "Running…"
                    } else {
                        "▶ Run on existing run"
                    };
                    if secondary_button(ui, infer_lbl, can_infer).clicked() {
                        app.ml.busy = true;
                        let mid = m.id.clone();
                        let rid = app.ml.infer_run_id.clone();
                        app.spawn_bg(ctx, move |api, tx| {
                            let _ = tx.send(AppEvent::MlModelPredicted(
                                api.predict_saved_ml_model(&mid, &rid),
                            ));
                        });
                    }
                    if danger_button(
                        ui,
                        "Delete",
                        false,
                        !app.ml.busy && !app.live.status.recording,
                    )
                    .clicked()
                    {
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
