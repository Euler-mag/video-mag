use crate::app::{AnalysisSourceMode, AppEvent, RoiBrush, VideoMagApp};
use crate::charts::{rpm_report_chart, spectrum_chart, time_trace_chart, trajectory_chart};
use crate::models::{AnalysisDetail, AnalysisRunPayload};
use crate::theme::*;
use crate::views::live::{draft_box_from_drag, draw_roi_overlays, to_norm};
use egui::{
    Align2, Color32, Context, CornerRadius, FontId, Frame, Margin, Pos2, Rect, RichText, Sense,
    Stroke, Ui, Vec2,
};

pub fn render(app: &mut VideoMagApp, ctx: &Context) {
    // Ensure preview image is loaded whenever the active recording/upload changes
    let desired_preview = match app.analysis.source_mode {
        AnalysisSourceMode::Recording => {
            if app.analysis.selected_recording.is_empty() {
                None
            } else {
                let id = app.analysis.selected_recording.clone();
                Some((format!("rec:{id}"), format!("/api/recording/{id}/preview")))
            }
        }
        AnalysisSourceMode::Upload => app.analysis.upload_meta.as_ref().map(|m| {
            (
                format!("upl:{}", m.id),
                format!("/api/analyses/uploads/{}/preview", m.id),
            )
        }),
    };
    match desired_preview {
        Some((key, path)) => {
            if app.analysis.preview_key != key {
                app.fetch_analysis_preview(key, path, ctx);
            }
        }
        None => {
            if !app.analysis.preview_key.is_empty() || app.analysis.preview_texture.is_some() {
                app.analysis.preview_key.clear();
                app.analysis.preview_texture = None;
                app.analysis.loading_preview = false;
                app.analysis.target_roi = None;
                app.analysis.ref_roi = None;
            }
        }
    }

    egui::CentralPanel::default()
        .frame(Frame::new().fill(BG_APP).inner_margin(Margin::same(18)))
        .show(ctx, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    // Header
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            section_eyebrow(ui, "METHOD B · ORIGINAL FRAMES & RPM REPORT");
                            ui.label(
                                RichText::new("Vibration spectrum & RPM analysis")
                                    .size(21.0)
                                    .strong()
                                    .color(TEXT_PRIMARY),
                            );
                            muted_note(
                                ui,
                                "Track a textured target on original frames, subtract camera shake via a stationary reference ROI, and plot Welch/FFT spectra, traces, orbits, and multi-RPM curves.",
                            );
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if secondary_button(ui, "⬇ Export RPM Report CSV…", true).clicked() {
                                app.trigger_save_download(
                                    "/api/analyses/rpm-report.csv".into(),
                                    "video-mag-rpm-report.csv".into(),
                                    ctx,
                                );
                            }
                            if secondary_button(ui, "↻ Refresh runs", true).clicked() {
                                app.refresh_analysis_and_recordings(ctx);
                            }
                        });
                    });

                    ui.add_space(12.0);
                    render_setup_row(app, ctx, ui);

                    if let Some(detail) = app.analysis.active_run.clone() {
                        ui.add_space(14.0);
                        render_active_run(app, ctx, ui, &detail);
                    }

                    ui.add_space(14.0);
                    render_rpm_report_section(app, ctx, ui);
                });
        });
}

fn render_setup_row(app: &mut VideoMagApp, ctx: &Context, ui: &mut Ui) {
    let total_w = ui.available_width();
    let gap = 14.0_f32;
    let form_w = 340.0_f32.min(total_w * 0.36);
    let stage_w = (total_w - form_w - gap).max(320.0);

    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        // Left: Source + ROI drawing stage
        ui.allocate_ui_with_layout(
            Vec2::new(stage_w, 0.0),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                card_frame().show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        section_title(ui, "1. Pick source & draw ROIs");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            well_frame().inner_margin(Margin::same(3)).show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 3.0;
                                    if segmented_option(
                                        ui,
                                        "Target ROI",
                                        app.analysis.brush == RoiBrush::Target,
                                        true,
                                        Some(BG_SELECTED),
                                    )
                                    .clicked()
                                    {
                                        app.analysis.brush = RoiBrush::Target;
                                    }
                                    if segmented_option(
                                        ui,
                                        "Reference ROI",
                                        app.analysis.brush == RoiBrush::Reference,
                                        true,
                                        Some(Color32::from_rgb(107, 78, 43)),
                                    )
                                    .clicked()
                                    {
                                        app.analysis.brush = RoiBrush::Reference;
                                    }
                                });
                            });
                        });
                    });

                    ui.add_space(8.0);
                    ui.horizontal_wrapped(|ui| {
                        well_frame().inner_margin(Margin::same(3)).show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 3.0;
                                if segmented_option(
                                    ui,
                                    "Live recording",
                                    app.analysis.source_mode == AnalysisSourceMode::Recording,
                                    true,
                                    None,
                                )
                                .clicked()
                                    && app.analysis.source_mode != AnalysisSourceMode::Recording
                                {
                                    app.analysis.source_mode = AnalysisSourceMode::Recording;
                                    app.analysis.target_roi = None;
                                    app.analysis.ref_roi = None;
                                }
                                if segmented_option(
                                    ui,
                                    "Upload clip (bike / slow-mo)",
                                    app.analysis.source_mode == AnalysisSourceMode::Upload,
                                    true,
                                    None,
                                )
                                .clicked()
                                    && app.analysis.source_mode != AnalysisSourceMode::Upload
                                {
                                    app.analysis.source_mode = AnalysisSourceMode::Upload;
                                    app.analysis.target_roi = None;
                                    app.analysis.ref_roi = None;
                                }
                            });
                        });

                        if app.analysis.source_mode == AnalysisSourceMode::Recording {
                            let selected_label = app
                                .analysis
                                .recordings
                                .iter()
                                .find(|r| r.id == app.analysis.selected_recording)
                                .map(|r| {
                                    let short = &r.id[..8.min(r.id.len())];
                                    let fps = r.actual_fps.unwrap_or(r.fps);
                                    format!(
                                        "{short} · {} · {fps:.1} FPS · {:.1}s{}",
                                        r.mode,
                                        r.elapsed,
                                        if r.has_timestamps { " · timestamps" } else { "" }
                                    )
                                })
                                .unwrap_or_else(|| "No live recordings yet".into());

                            egui::ComboBox::from_id_salt("ana_rec_combo")
                                .width((ui.available_width() - 8.0).max(200.0))
                                .selected_text(selected_label)
                                .show_ui(ui, |ui| {
                                    for rec in &app.analysis.recordings {
                                        let short = &rec.id[..8.min(rec.id.len())];
                                        let fps = rec.actual_fps.unwrap_or(rec.fps);
                                        let lbl = format!(
                                            "{short} · {} · {fps:.1} FPS · {:.1}s{}",
                                            rec.mode,
                                            rec.elapsed,
                                            if rec.has_timestamps { " · timestamps" } else { "" }
                                        );
                                        if ui
                                            .selectable_value(
                                                &mut app.analysis.selected_recording,
                                                rec.id.clone(),
                                                lbl,
                                            )
                                            .clicked()
                                        {
                                            app.analysis.target_roi = None;
                                            app.analysis.ref_roi = None;
                                        }
                                    }
                                });
                        } else {
                            let btn_lbl = if app.analysis.uploading {
                                "Uploading clip…"
                            } else if let Some(ref m) = app.analysis.upload_meta {
                                &m.filename
                            } else {
                                "📂 Choose MP4 / MOV / MKV clip…"
                            };
                            if secondary_button(ui, btn_lbl, !app.analysis.uploading).clicked() {
                                app.analysis.uploading = true;
                                app.spawn_bg(ctx, move |api, tx| {
                                    let picked = rfd::FileDialog::new()
                                        .add_filter(
                                            "Video files",
                                            &["mp4", "mov", "mkv", "avi", "m4v"],
                                        )
                                        .pick_file();
                                    match picked {
                                        Some(path) => {
                                            let _ = tx.send(AppEvent::AnalysisUploaded(
                                                api.upload_analysis_video(&path),
                                            ));
                                        }
                                        None => {
                                            let _ = tx.send(AppEvent::AnalysisPickCancelled);
                                        }
                                    }
                                });
                            }
                            if let Some(ref m) = app.analysis.upload_meta {
                                pill_badge(
                                    ui,
                                    &format!("{:.1} FPS · {}×{}", m.fps, m.width, m.height),
                                    TEXT_SECONDARY,
                                    BG_WELL,
                                    BORDER_SUBTLE,
                                );
                            }
                        }
                    });

                    ui.add_space(8.0);

                    // Interactive preview canvas
                    let aspect = if app.analysis.preview_size[1] > 0 {
                        app.analysis.preview_size[0] as f32 / app.analysis.preview_size[1] as f32
                    } else {
                        16.0 / 9.0
                    };
                    let inner_w = ui.available_width().max(260.0);
                    let canvas_h = (inner_w / aspect).clamp(240.0, 440.0);
                    let (outer_rect, response) =
                        ui.allocate_exact_size(Vec2::new(inner_w, canvas_h), Sense::click_and_drag());
                    let painter = ui.painter_at(outer_rect);
                    painter.rect_filled(
                        outer_rect,
                        CornerRadius::same(8),
                        Color32::from_rgb(8, 11, 17),
                    );

                    if let Some(ref tex) = app.analysis.preview_texture {
                        let img_rect = fit_aspect_rect(outer_rect, aspect);
                        if response.hovered() {
                            ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
                        }
                        painter.image(
                            tex.id(),
                            img_rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );

                        if response.drag_started() {
                            if let Some(pos) = response.interact_pointer_pos() {
                                if img_rect.contains(pos) {
                                    let norm = to_norm(pos, img_rect);
                                    app.analysis.drag_start = Some(norm);
                                    app.analysis.drag_current = Some(norm);
                                }
                            }
                        }
                        if response.dragged() && app.analysis.drag_start.is_some() {
                            if let Some(pos) = response.interact_pointer_pos() {
                                app.analysis.drag_current = Some(to_norm(pos, img_rect));
                            }
                        }
                        if response.drag_stopped() {
                            if let Some(box_roi) = draft_box_from_drag(
                                app.analysis.drag_start,
                                app.analysis.drag_current,
                            ) {
                                if box_roi[2] >= 0.025 && box_roi[3] >= 0.025 {
                                    let rounded = [
                                        (box_roi[0] * 10000.0).round() / 10000.0,
                                        (box_roi[1] * 10000.0).round() / 10000.0,
                                        (box_roi[2] * 10000.0).round() / 10000.0,
                                        (box_roi[3] * 10000.0).round() / 10000.0,
                                    ];
                                    match app.analysis.brush {
                                        RoiBrush::Target => app.analysis.target_roi = Some(rounded),
                                        RoiBrush::Reference => app.analysis.ref_roi = Some(rounded),
                                    }
                                }
                            }
                            app.analysis.drag_start = None;
                            app.analysis.drag_current = None;
                        }

                        draw_roi_overlays(
                            &painter,
                            img_rect,
                            app.analysis.target_roi,
                            app.analysis.ref_roi,
                            draft_box_from_drag(app.analysis.drag_start, app.analysis.drag_current),
                            app.analysis.brush,
                        );
                    } else {
                        let msg = if app.analysis.loading_preview {
                            "Loading preview frame…"
                        } else {
                            "Record a live clip or upload a video to mark Target and Reference ROIs."
                        };
                        painter.text(
                            outer_rect.center(),
                            Align2::CENTER_CENTER,
                            msg,
                            FontId::proportional(12.5),
                            TEXT_MUTED,
                        );
                    }

                    painter.rect_stroke(
                        outer_rect,
                        CornerRadius::same(8),
                        Stroke::new(1.0, BORDER_SUBTLE),
                        egui::StrokeKind::Inside,
                    );

                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        let tip = match app.analysis.brush {
                            RoiBrush::Target => "Drag to draw Target ROI (blue).",
                            RoiBrush::Reference => "Drag to draw stationary Reference ROI (amber).",
                        };
                        muted_note(ui, tip);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if secondary_button(ui, "Clear ref", app.analysis.ref_roi.is_some())
                                .clicked()
                            {
                                app.analysis.ref_roi = None;
                            }
                            if secondary_button(
                                ui,
                                "Clear target",
                                app.analysis.target_roi.is_some(),
                            )
                            .clicked()
                            {
                                app.analysis.target_roi = None;
                            }
                        });
                    });
                });
            },
        );

        // Right: Run Settings Form
        ui.allocate_ui_with_layout(
            Vec2::new(form_w, 0.0),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                card_frame().show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    section_eyebrow(ui, "2. RUN PARAMETERS");
                    section_title(ui, "Run settings & RPM tag");
                    ui.add_space(8.0);

                    field_label(ui, "Part / Location");
                    ui.add(
                        egui::TextEdit::singleline(&mut app.analysis.part)
                            .desired_width(f32::INFINITY)
                            .hint_text("Motor Housing, Handlebar, Footpeg…"),
                    );

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        field_label(ui, "RPM (optional)");
                        if let Ok(rpm_val) = app.analysis.rpm_text.trim().parse::<f64>() {
                            if rpm_val > 0.0 {
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        ui.label(
                                            RichText::new(format!("1× = {:.2} Hz", rpm_val / 60.0))
                                                .size(11.5)
                                                .strong()
                                                .color(WARNING),
                                        );
                                    },
                                );
                            }
                        }
                    });
                    ui.add(
                        egui::TextEdit::singleline(&mut app.analysis.rpm_text)
                            .desired_width(f32::INFINITY)
                            .hint_text("e.g. 300 or 2500"),
                    );

                    ui.add_space(6.0);
                    field_label(ui, "Run label (optional)");
                    ui.add(
                        egui::TextEdit::singleline(&mut app.analysis.label)
                            .desired_width(f32::INFINITY)
                            .hint_text("Auto-filled from Part + RPM"),
                    );

                    ui.add_space(6.0);
                    let fps_hint = match app.analysis.source_mode {
                        AnalysisSourceMode::Upload => app
                            .analysis
                            .upload_meta
                            .as_ref()
                            .map(|m| format!("Detected: {:.1} FPS", m.fps))
                            .unwrap_or_else(|| "Auto".into()),
                        AnalysisSourceMode::Recording => app
                            .analysis
                            .recordings
                            .iter()
                            .find(|r| r.id == app.analysis.selected_recording)
                            .map(|r| format!("Recorded: {:.1} FPS", r.actual_fps.unwrap_or(r.fps)))
                            .unwrap_or_else(|| "Auto".into()),
                    };
                    field_label(ui, "Capture FPS override (for slow-mo)");
                    ui.add(
                        egui::TextEdit::singleline(&mut app.analysis.capture_fps_text)
                            .desired_width(f32::INFINITY)
                            .hint_text(fps_hint),
                    );

                    ui.add_space(6.0);
                    ui.columns(2, |cols| {
                        field_label(&mut cols[0], "Start · s");
                        cols[0].add(
                            egui::TextEdit::singleline(&mut app.analysis.start_s_text)
                                .desired_width(f32::INFINITY)
                                .hint_text("0"),
                        );
                        field_label(&mut cols[1], "End · s");
                        cols[1].add(
                            egui::TextEdit::singleline(&mut app.analysis.end_s_text)
                                .desired_width(f32::INFINITY)
                                .hint_text("Full"),
                        );
                    });

                    ui.add_space(10.0);
                    let parsed_params = parse_analysis_numeric_fields(
                        &app.analysis.rpm_text,
                        &app.analysis.capture_fps_text,
                        &app.analysis.start_s_text,
                        &app.analysis.end_s_text,
                    );
                    if let Err(ref msg) = parsed_params {
                        ui.label(RichText::new(msg).size(11.5).color(WARNING));
                        ui.add_space(4.0);
                    }
                    let source_id = match app.analysis.source_mode {
                        AnalysisSourceMode::Recording => {
                            if app.analysis.selected_recording.is_empty() {
                                None
                            } else {
                                Some(app.analysis.selected_recording.clone())
                            }
                        }
                        AnalysisSourceMode::Upload => {
                            app.analysis.upload_meta.as_ref().map(|m| m.id.clone())
                        }
                    };
                    let can_run = !app.analysis.running
                        && source_id.is_some()
                        && app.analysis.target_roi.is_some()
                        && parsed_params.is_ok();
                    let btn_lbl = if app.analysis.running {
                        "Tracking & computing FFT…"
                    } else {
                        "▶ Run vibration analysis"
                    };

                    if ui
                        .add_enabled(
                            can_run,
                            egui::Button::new(RichText::new(btn_lbl).size(13.0).strong().color(
                                if can_run { ACCENT_TEXT_DARK } else { TEXT_MUTED },
                            ))
                            .fill(if can_run {
                                ACCENT_SOLID
                            } else {
                                Color32::from_rgb(34, 42, 58)
                            })
                            .min_size(Vec2::new(ui.available_width(), 36.0))
                            .corner_radius(CornerRadius::same(8)),
                        )
                        .clicked()
                    {
                        if let (Some(src_id), Some(target_roi), Ok((rpm, capture_fps, start_s, end_s))) =
                            (source_id, app.analysis.target_roi, parsed_params)
                        {
                            let payload = AnalysisRunPayload {
                                source_type: match app.analysis.source_mode {
                                    AnalysisSourceMode::Recording => "recording".into(),
                                    AnalysisSourceMode::Upload => "upload".into(),
                                },
                                source_id: src_id,
                                target_roi,
                                reference_roi: app.analysis.ref_roi,
                                capture_fps,
                                rpm,
                                part: if app.analysis.part.trim().is_empty() {
                                    "Housing".into()
                                } else {
                                    app.analysis.part.trim().to_string()
                                },
                                label: app.analysis.label.trim().to_string(),
                                start_s,
                                end_s,
                            };
                            app.analysis.running = true;
                            app.spawn_bg(ctx, move |api, tx| {
                                let _ = tx.send(AppEvent::AnalysisRunDone(api.run_analysis(&payload)));
                            });
                        }
                    }

                    ui.add_space(8.0);
                    muted_note(
                        ui,
                        "Amplitudes are measured in pixels on original (non-magnified) frames. Reference ROI subtracts camera shake.",
                    );
                });
            },
        );
    });
}

fn render_active_run(app: &mut VideoMagApp, ctx: &Context, ui: &mut Ui, run: &AnalysisDetail) {
    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            section_title(ui, &run.label);
            ui.label(
                RichText::new(format!(
                    "· {} · {} frames @ {:.2} Hz (Δf ≈ {:.3} Hz)",
                    run.source_name,
                    run.metrics.frames,
                    run.metrics.fs_hz,
                    run.metrics.freq_resolution_hz
                ))
                .size(12.0)
                .color(TEXT_SECONDARY),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let short = &run.id[..8.min(run.id.len())];
                if secondary_button(ui, "⬇ Spectrum CSV…", true).clicked() {
                    app.trigger_save_download(
                        format!("/api/analyses/{}/csv/spectrum", run.id),
                        format!("video-mag-{short}-spectrum.csv"),
                        ctx,
                    );
                }
                if secondary_button(ui, "⬇ Trace CSV…", true).clicked() {
                    app.trigger_save_download(
                        format!("/api/analyses/{}/csv/trace", run.id),
                        format!("video-mag-{short}-trace.csv"),
                        ctx,
                    );
                }
            });
        });

        if !run.warnings.is_empty() {
            ui.add_space(6.0);
            banner_box(
                ui,
                &run.warnings.join(" "),
                WARNING,
                WARNING_BG,
                WARNING_BORDER,
                false,
            );
        }

        ui.add_space(10.0);
        let peak_val = run
            .metrics
            .peak_hz
            .map(|h| format!("{h:.2}"))
            .unwrap_or_else(|| "—".into());
        let peak_suf = match (run.metrics.peak_hz, run.metrics.peak_rpm_equiv) {
            (Some(_), Some(rpm)) => format!("Hz ({rpm:.0} RPM)"),
            (Some(_), None) => "Hz".into(),
            _ => String::new(),
        };
        ui.columns(4, |cols| {
            kpi_card(&mut cols[0], "Dominant peak", &peak_val, &peak_suf);
            kpi_card(
                &mut cols[1],
                "Total RMS",
                &format!("{:.4}", run.metrics.rms_total_px),
                "px",
            );
            kpi_card(
                &mut cols[2],
                "H / V RMS",
                &format!("{:.4} / {:.4}", run.metrics.rms_x_px, run.metrics.rms_y_px),
                "px",
            );
            kpi_card(
                &mut cols[3],
                "Peak amplitude",
                &format!("{:.4}", run.metrics.peak_amp_px),
                "px",
            );
        });

        ui.add_space(12.0);
        ui.columns(2, |cols| {
            well_frame().show(&mut cols[0], |ui| {
                section_title(ui, "Frequency spectrum (Welch / FFT)");
                ui.add_space(4.0);
                spectrum_chart(
                    ui,
                    &format!("spec_{}", run.id),
                    &run.spectrum_preview,
                    &run.peaks,
                    run.expected_1x_hz,
                );
            });
            well_frame().show(&mut cols[1], |ui| {
                section_title(ui, "Horizontal & vertical displacement");
                ui.add_space(4.0);
                time_trace_chart(ui, &format!("trace_{}", run.id), &run.trace_preview);
            });
        });

        ui.add_space(10.0);
        ui.columns(2, |cols| {
            well_frame().show(&mut cols[0], |ui| {
                section_title(ui, "In-plane trajectory (orbit)");
                ui.add_space(4.0);
                trajectory_chart(ui, &format!("traj_{}", run.id), &run.trajectory_preview);
            });
            well_frame().show(&mut cols[1], |ui| {
                section_title(ui, "Top spectral peaks");
                ui.add_space(6.0);
                if run.peaks.is_empty() {
                    muted_note(ui, "No significant peaks above 0.4 Hz.");
                } else {
                    egui::Grid::new("peaks_table_grid")
                        .num_columns(4)
                        .striped(true)
                        .spacing([14.0, 6.0])
                        .show(ui, |ui| {
                            for h in ["Freq (Hz)", "Equiv RPM", "Total (px)", "H / V (px)"] {
                                ui.label(RichText::new(h).strong().size(11.5).color(TEXT_MUTED));
                            }
                            ui.end_row();
                            for p in &run.peaks {
                                ui.label(format!("{:.2}", p.frequency_hz));
                                ui.label(format!("{:.0}", p.rpm_equiv));
                                ui.label(format!("{:.4}", p.amp_total_px));
                                ui.label(format!("{:.4} / {:.4}", p.amp_x_px, p.amp_y_px));
                                ui.end_row();
                            }
                        });
                }
            });
        });
    });
}

fn render_rpm_report_section(app: &mut VideoMagApp, ctx: &Context, ui: &mut Ui) {
    let mut inspect_id: Option<String> = None;
    let mut delete_id: Option<String> = None;

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            section_title(ui, "RPM vs. Vibration Report");
            ui.label(
                RichText::new("· Grouped by part across all saved runs with RPM tags")
                    .size(12.0)
                    .color(TEXT_MUTED),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if secondary_button(ui, "⬇ Export combined CSV…", true).clicked() {
                    app.trigger_save_download(
                        "/api/analyses/rpm-report.csv".into(),
                        "video-mag-rpm-report.csv".into(),
                        ctx,
                    );
                }
            });
        });
        ui.add_space(8.0);

        rpm_report_chart(ui, &app.analysis.runs);

        if !app.analysis.runs.is_empty() {
            ui.add_space(12.0);
            let active_id = app.analysis.active_run.as_ref().map(|r| r.id.as_str());
            egui::ScrollArea::horizontal()
                .id_salt("saved_runs_hscroll")
                .show(ui, |ui| {
                    egui::Grid::new("saved_runs_table")
                        .num_columns(6)
                        .striped(true)
                        .spacing([14.0, 6.0])
                        .min_col_width(60.0)
                        .show(ui, |ui| {
                            for h in ["Label", "Part", "RPM", "Peak Hz", "RMS (px)", "Actions"] {
                                ui.label(RichText::new(h).strong().size(11.5).color(TEXT_MUTED));
                            }
                            ui.end_row();

                            for run in &app.analysis.runs {
                                let is_sel = active_id == Some(run.id.as_str());
                                let label_txt = if is_sel {
                                    RichText::new(&run.label).strong().color(ACCENT_SOLID)
                                } else {
                                    RichText::new(&run.label).color(TEXT_PRIMARY)
                                };
                                ui.label(label_txt);
                                ui.label(&run.part);
                                ui.label(
                                    run.rpm
                                        .map(|r| format!("{r:.0}"))
                                        .unwrap_or_else(|| "—".into()),
                                );
                                ui.label(
                                    run.metrics
                                        .peak_hz
                                        .map(|h| format!("{h:.2}"))
                                        .unwrap_or_else(|| "—".into()),
                                );
                                ui.label(format!("{:.4}", run.metrics.rms_total_px));
                                ui.horizontal(|ui| {
                                    if secondary_button(ui, "View", true).clicked() {
                                        inspect_id = Some(run.id.clone());
                                    }
                                    if danger_button(ui, "Delete", false, true).clicked() {
                                        delete_id = Some(run.id.clone());
                                    }
                                });
                                ui.end_row();
                            }
                        });
                });
        }
    });

    if let Some(id) = inspect_id {
        app.spawn_bg(ctx, move |api, tx| {
            let _ = tx.send(AppEvent::AnalysisDetailLoaded(api.get_analysis(&id)));
        });
    }
    if let Some(id) = delete_id {
        let id_clone = id.clone();
        app.spawn_bg(ctx, move |api, tx| {
            let res = api.delete_analysis(&id_clone);
            let _ = tx.send(AppEvent::AnalysisDeleted { run_id: id_clone, res });
        });
    }
}

fn parse_optional_f64(raw: &str, name: &str) -> Result<Option<f64>, String> {
    let t = raw.trim();
    if t.is_empty() {
        return Ok(None);
    }
    let val = t
        .parse::<f64>()
        .map_err(|_| format!("{name} must be a valid number."))?;
    if !val.is_finite() {
        return Err(format!("{name} must be finite."));
    }
    Ok(Some(val))
}

#[allow(clippy::type_complexity)]
pub fn parse_analysis_numeric_fields(
    rpm_text: &str,
    fps_text: &str,
    start_text: &str,
    end_text: &str,
) -> Result<(Option<f64>, Option<f64>, Option<f64>, Option<f64>), String> {
    let rpm = parse_optional_f64(rpm_text, "RPM")?;
    if let Some(v) = rpm {
        if !(v > 0.0 && v <= 60000.0) {
            return Err("RPM must be between 1 and 60000.".into());
        }
    }
    let fps = parse_optional_f64(fps_text, "Capture FPS")?;
    if let Some(v) = fps {
        if !(1.0..=1000.0).contains(&v) {
            return Err("Capture FPS override must be between 1 and 1000.".into());
        }
    }
    let start_s = parse_optional_f64(start_text, "Start time")?;
    if let Some(v) = start_s {
        if v < 0.0 {
            return Err("Start time must be >= 0.".into());
        }
    }
    let end_s = parse_optional_f64(end_text, "End time")?;
    if let Some(v) = end_s {
        if v <= 0.0 {
            return Err("End time must be > 0.".into());
        }
        if let Some(s) = start_s {
            if v <= s {
                return Err("End time must be greater than start time.".into());
            }
        }
    }
    Ok((rpm, fps, start_s, end_s))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_malformed_and_out_of_range_analysis_inputs() {
        assert!(parse_analysis_numeric_fields("", "", "", "").is_ok());
        assert!(parse_analysis_numeric_fields("2500", "240", "1.0", "5.5").is_ok());
        assert!(parse_analysis_numeric_fields("abc", "", "", "").is_err());
        assert!(parse_analysis_numeric_fields("2,500", "", "", "").is_err());
        assert!(parse_analysis_numeric_fields("-10", "", "", "").is_err());
        assert!(parse_analysis_numeric_fields("", "0", "", "").is_err());
        assert!(parse_analysis_numeric_fields("", "", "5.0", "2.0").is_err());
    }
}
