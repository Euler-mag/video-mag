use crate::app::{AppEvent, VideoMagApp};
use crate::models::{OfflinePulseReport, VideoJobStatus};
use crate::theme::*;
use crate::video_player::extract_first_frame;
use crate::views::live::{draft_box_from_drag, draw_white_marker_box, to_norm};
use egui::{
    Align2, Color32, Context, CornerRadius, FontId, Frame, Margin, Pos2, Rect, RichText, Sense,
    Stroke, Ui, Vec2,
};

pub fn render(app: &mut VideoMagApp, ctx: &Context) {
    let processing = app
        .video
        .job
        .as_ref()
        .map(|j| {
            matches!(
                j.state.as_str(),
                "uploading" | "queued" | "preparing" | "magnifying"
            )
        })
        .unwrap_or(false);
    let has_results = app
        .video
        .job
        .as_ref()
        .map(|j| !j.completed_gains.is_empty())
        .unwrap_or(false);

    egui::CentralPanel::default()
        .frame(Frame::new().fill(BG_APP).inner_margin(Margin::same(18)))
        .show(ctx, |ui| {
            let scroll_enabled = !crate::charts::is_pointer_over_interactive_plot(ctx);
            egui::ScrollArea::vertical()
                .id_salt("video_main_scroll")
                .auto_shrink([false, false])
                .enable_scrolling(scroll_enabled)
                .show(ui, |ui| {
                    page_header(
                        ui,
                        "LOCAL VIDEO · OFFLINE CROP MAGNIFICATION",
                        "Magnify a selected wrist / region crop",
                        "Choose a local clip, place 4 points around the target area, and compare original vs. magnified outputs in lockstep.",
                        |ui| {
                            let label = if app.video.selected_path.is_some() {
                                "📂 Choose another video…"
                            } else {
                                "📂 Choose a video…"
                            };
                            if primary_button(
                                ui,
                                label,
                                !processing && !app.video.uploading && !app.video.loading_preview,
                            )
                            .clicked()
                            {
                                pick_local_video(app, ctx);
                            }
                        },
                    );

                    ui.add_space(12.0);

                    if let Some(err) = app.video.job.as_ref().and_then(|j| j.error.clone()) {
                        banner_box(ui, &err, DANGER, DANGER_BG, DANGER_BORDER, false);
                        ui.add_space(8.0);
                    }

                    // Step 1: Video selected, no comparison results yet
                    if app.video.selected_path.is_some() && !has_results {
                        render_selection_and_settings(app, ctx, ui, processing);
                    } else if !has_results {
                        render_empty_or_processing_card(app, ctx, ui, processing);
                    } else {
                        render_comparison_player(app, ctx, ui, processing);
                    }

                    if app
                        .video
                        .job
                        .as_ref()
                        .map(|j| j.state == "error")
                        .unwrap_or(false)
                    {
                        ui.add_space(8.0);
                        if secondary_button(ui, "Dismiss failed job", true).clicked() {
                            clear_video_job(app, ctx);
                        }
                    }

                    ui.add_space(12.0);
                    muted_note(
                        ui,
                        "Compare the stabilized original crop and amplified outputs with synchronized GStreamer playback (Space = Play/Pause, Esc = Exit Fullscreen).",
                    );
                });
        });
}

fn pick_local_video(app: &mut VideoMagApp, ctx: &Context) {
    app.video.loading_preview = true;
    app.spawn_bg(ctx, move |_api, tx| {
        let dialog = rfd::FileDialog::new()
            .add_filter("Video files", &["mp4", "mov", "mkv", "avi", "m4v"])
            .pick_file();
        match dialog {
            Some(path) => {
                let res = extract_first_frame(&path);
                let _ = tx.send(AppEvent::VideoFirstFrameLoaded { path, res });
            }
            None => {
                let _ = tx.send(AppEvent::VideoPickCancelled);
            }
        }
    });
}

fn render_empty_or_processing_card(
    app: &mut VideoMagApp,
    ctx: &Context,
    ui: &mut Ui,
    processing: bool,
) {
    card_frame().inner_margin(Margin::same(36)).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.vertical_centered(|ui| {
            ui.label(RichText::new("🎞").size(36.0).color(ACCENT));
            ui.add_space(8.0);
            if app.video.loading_preview {
                section_title(ui, "Extracting first frame via GStreamer…");
                ui.add_space(6.0);
                ui.spinner();
            } else if processing {
                if let Some(ref job) = app.video.job {
                    section_title(ui, "Processing your selected crop");
                    ui.add_space(4.0);
                    let status_text = if job.state == "magnifying" {
                        format!(
                            "Magnifying {}× · {:.0}% complete",
                            job.current_gain.unwrap_or(0),
                            job.progress
                        )
                    } else {
                        format!("{} · {:.0}% complete", job.state, job.progress)
                    };
                    ui.label(RichText::new(status_text).color(TEXT_SECONDARY));
                    ui.add_space(10.0);
                    ui.add(
                        egui::ProgressBar::new((job.progress as f32 / 100.0).clamp(0.0, 1.0))
                            .desired_width(360.0)
                            .show_percentage()
                            .fill(ACCENT_SOLID),
                    );
                }
            } else {
                section_title(ui, "Select a local video to begin");
                ui.add_space(4.0);
                muted_note(
                    ui,
                    "Supports MP4, MOV, MKV, AVI, and M4V clips. Processing runs locally on your backend.",
                );
                ui.add_space(12.0);
                if primary_button(ui, "📂 Choose a video…", true).clicked() {
                    pick_local_video(app, ctx);
                }
            }
        });
    });
}

fn render_selection_and_settings(
    app: &mut VideoMagApp,
    ctx: &Context,
    ui: &mut Ui,
    processing: bool,
) {
    let total_w = ui.available_width();
    let gap = 14.0_f32;

    if total_w >= 860.0 {
        let side_w = (total_w * 0.34).clamp(290.0, 360.0);
        let stage_w = (total_w - side_w - gap).max(200.0);

        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            ui.allocate_ui_with_layout(
                Vec2::new(stage_w, 0.0),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui.set_max_width(stage_w);
                    render_polygon_stage_card(app, ctx, ui);
                },
            );
            ui.allocate_ui_with_layout(
                Vec2::new(side_w, 0.0),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui.set_max_width(side_w);
                    render_video_settings_card(app, ctx, ui, processing);
                },
            );
        });
    } else {
        render_polygon_stage_card(app, ctx, ui);
        ui.add_space(12.0);
        render_video_settings_card(app, ctx, ui, processing);
    }
}

fn render_polygon_stage_card(app: &mut VideoMagApp, ctx: &Context, ui: &mut Ui) {
    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let filename = app
            .video
            .selected_path
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("video");
        card_header(ui, "1. Mark 4-point region", |ui| {
            pill_badge(
                ui,
                &format!(
                    "{}×{} · {:.1} FPS · {:.1}s",
                    app.video.preview_size[0],
                    app.video.preview_size[1],
                    app.video.preview_fps,
                    app.video.preview_duration
                ),
                TEXT_SECONDARY,
                BG_WELL,
                BORDER_SUBTLE,
            );
        });
        muted_note(ui, filename);
        ui.add_space(8.0);

        let aspect = if app.video.preview_size[1] > 0 {
            app.video.preview_size[0] as f32 / app.video.preview_size[1] as f32
        } else {
            16.0 / 9.0
        };
        let inner_w = ui.available_width().max(160.0);
        let stage_h = (inner_w / aspect).clamp(260.0, 500.0);

        let (outer_rect, response) =
            ui.allocate_exact_size(Vec2::new(inner_w, stage_h), Sense::click_and_drag());
        let painter = ui.painter_at(outer_rect);
        painter.rect_filled(
            outer_rect,
            CornerRadius::same(8),
            Color32::from_rgb(8, 11, 17),
        );

        let img_rect = fit_aspect_rect(outer_rect, aspect);
        if let Some(ref tex) = app.video.preview_texture {
            painter.image(
                tex.id(),
                img_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        }

        // Handle either optional White Marker drag OR 4-point polygon vertex drag/click
        if app.video.white_marker_mode {
            if response.hovered() {
                ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
            }
            if response.drag_started() {
                if let Some(pos) = response.interact_pointer_pos() {
                    if img_rect.contains(pos) {
                        let p = to_norm(pos, img_rect);
                        app.video.white_marker_drag_start = Some(p);
                        app.video.white_marker_drag_current = Some(p);
                    }
                }
            }
            if response.dragged() && app.video.white_marker_drag_start.is_some() {
                if let Some(pos) = response.interact_pointer_pos() {
                    app.video.white_marker_drag_current = Some(to_norm(pos, img_rect));
                }
            }
            if response.drag_stopped() {
                if let Some(box_roi) = draft_box_from_drag(
                    app.video.white_marker_drag_start,
                    app.video.white_marker_drag_current,
                ) {
                    if box_roi[2] >= 0.02 && box_roi[3] >= 0.02 {
                        app.video.settings.white_marker_roi = Some([
                            (box_roi[0] * 10000.0).round() / 10000.0,
                            (box_roi[1] * 10000.0).round() / 10000.0,
                            (box_roi[2] * 10000.0).round() / 10000.0,
                            (box_roi[3] * 10000.0).round() / 10000.0,
                        ]);
                        app.video.white_marker_mode = false;
                    }
                }
                app.video.white_marker_drag_start = None;
                app.video.white_marker_drag_current = None;
            }
        } else {
            if response.hovered() {
                if app.video.drag_vertex.is_some() {
                    ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
                } else if app.video.points.len() < 4 {
                    ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
                } else {
                    ctx.set_cursor_icon(egui::CursorIcon::Grab);
                }
            }
            handle_polygon_interaction(app, &response, img_rect);
        }
        draw_polygon_overlay(&painter, img_rect, &app.video.points, app.video.drag_vertex);
        if let Some(wm) = draft_box_from_drag(
            app.video.white_marker_drag_start,
            app.video.white_marker_drag_current,
        ) {
            draw_white_marker_box(&painter, img_rect, wm, true);
        } else if let Some(wm) = app.video.settings.white_marker_roi {
            draw_white_marker_box(&painter, img_rect, wm, false);
        }

        painter.rect_stroke(
            outer_rect,
            CornerRadius::same(8),
            Stroke::new(1.0, BORDER_SUBTLE),
            egui::StrokeKind::Inside,
        );

        ui.add_space(8.0);
        ui.horizontal_wrapped(|ui| {
            let count = app.video.points.len();
            pill_badge(
                ui,
                &format!("{count}/4 points"),
                if count == 4 { SUCCESS } else { ACCENT_SOLID },
                if count == 4 { SUCCESS_BG } else { BG_SELECTED },
                if count == 4 { SUCCESS_BORDER } else { ACCENT },
            );
            let wm_lbl = if app.video.white_marker_mode {
                "Drawing White Strip… (Cancel)"
            } else if app.video.settings.white_marker_roi.is_some() {
                "White Strip Set (Redraw)"
            } else {
                "Mark White Strip (RPM · Optional)"
            };
            if segmented_option(
                ui,
                wm_lbl,
                app.video.white_marker_mode || app.video.settings.white_marker_roi.is_some(),
                !app.video.uploading,
                Some(Color32::from_rgb(38, 102, 118)),
            )
            .on_hover_text(
                "Optional: drag a small box over the rotating white/black paper strip to automatically measure Optical RPM.",
            )
            .clicked()
            {
                app.video.white_marker_mode = !app.video.white_marker_mode;
                app.video.white_marker_drag_start = None;
                app.video.white_marker_drag_current = None;
            }
            if app.video.settings.white_marker_roi.is_some()
                && secondary_button(ui, "Clear strip", !app.video.uploading).clicked()
            {
                app.video.settings.white_marker_roi = None;
                app.video.white_marker_mode = false;
            }
            if secondary_button(
                ui,
                "Undo",
                !app.video.points.is_empty() && !app.video.uploading,
            )
            .clicked()
            {
                app.video.points.pop();
                app.video.drag_vertex = None;
            }
            if secondary_button(
                ui,
                "Clear",
                !app.video.points.is_empty() && !app.video.uploading,
            )
            .clicked()
            {
                app.video.points.clear();
                app.video.drag_vertex = None;
            }
        });
    });
}

fn handle_polygon_interaction(
    app: &mut VideoMagApp,
    response: &egui::Response,
    img_rect: Rect,
) {
    let to_screen = |pt: [f64; 2]| {
        Pos2::new(
            img_rect.left() + pt[0] as f32 * img_rect.width(),
            img_rect.top() + pt[1] as f32 * img_rect.height(),
        )
    };
    let to_norm = |p: Pos2| {
        [
            ((p.x - img_rect.left()) / img_rect.width().max(1.0)).clamp(0.0, 1.0) as f64,
            ((p.y - img_rect.top()) / img_rect.height().max(1.0)).clamp(0.0, 1.0) as f64,
        ]
    };

    if response.drag_started() {
        if let Some(pos) = response.interact_pointer_pos() {
            let mut closest = None;
            let mut best_dist = 20.0_f32;
            for (idx, &pt) in app.video.points.iter().enumerate() {
                let d = to_screen(pt).distance(pos);
                if d < best_dist {
                    best_dist = d;
                    closest = Some(idx);
                }
            }
            app.video.drag_vertex = closest;
        }
    }

    if response.dragged() {
        if let (Some(idx), Some(pos)) = (app.video.drag_vertex, response.interact_pointer_pos()) {
            if let Some(pt) = app.video.points.get_mut(idx) {
                *pt = to_norm(pos);
            }
        }
    }

    if response.drag_stopped() {
        app.video.drag_vertex = None;
    }

    if response.clicked() && app.video.points.len() < 4 && app.video.drag_vertex.is_none() {
        if let Some(pos) = response.interact_pointer_pos() {
            if img_rect.contains(pos) {
                let hit_existing = app
                    .video
                    .points
                    .iter()
                    .any(|&pt| to_screen(pt).distance(pos) < 16.0);
                if !hit_existing {
                    app.video.points.push(to_norm(pos));
                }
            }
        }
    }
}

fn draw_polygon_overlay(
    painter: &egui::Painter,
    img_rect: Rect,
    points: &[[f64; 2]],
    dragging: Option<usize>,
) {
    if points.is_empty() {
        return;
    }
    let screen_pts: Vec<Pos2> = points
        .iter()
        .map(|pt| {
            Pos2::new(
                img_rect.left() + pt[0] as f32 * img_rect.width(),
                img_rect.top() + pt[1] as f32 * img_rect.height(),
            )
        })
        .collect();

    if screen_pts.len() >= 3 {
        painter.add(egui::Shape::convex_polygon(
            screen_pts.clone(),
            Color32::from_rgba_unmultiplied(120, 172, 255, 36),
            Stroke::NONE,
        ));
    }

    if screen_pts.len() >= 2 {
        let mut poly = screen_pts.clone();
        if poly.len() == 4 {
            poly.push(poly[0]);
        }
        painter.add(egui::Shape::line(
            poly,
            Stroke::new(2.2, ACCENT_SOLID),
        ));
    }

    for (idx, &p) in screen_pts.iter().enumerate() {
        let is_drag = dragging == Some(idx);
        let radius = if is_drag { 13.0 } else { 11.0 };
        painter.circle_filled(p, radius, if is_drag { SUCCESS } else { ACCENT_SOLID });
        painter.circle_stroke(p, radius, Stroke::new(2.0, BG_APP));
        painter.text(
            p,
            Align2::CENTER_CENTER,
            format!("{}", idx + 1),
            FontId::proportional(11.0),
            ACCENT_TEXT_DARK,
        );
    }
}

fn render_video_settings_card(
    app: &mut VideoMagApp,
    ctx: &Context,
    ui: &mut Ui,
    processing: bool,
) {
    let locked = processing || app.video.uploading;

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        section_eyebrow(ui, "2. PROCESSING PIPELINE");
        section_title(ui, "Magnification settings");
        ui.add_space(8.0);

        ui.add_enabled_ui(!locked, |ui| {
            // Mode toggle
            field_label(ui, "Amplification mode");
            well_frame().inner_margin(Margin::same(3)).show(ui, |ui| {
                ui.columns(2, |cols| {
                    if segmented_option_fill(
                        &mut cols[0],
                        "Motion",
                        app.video.settings.mode == "motion",
                        true,
                        None,
                    )
                    .clicked()
                    {
                        app.video.settings.mode = "motion".into();
                        app.video.settings.method = "linear".into();
                        app.video.settings.zero_phase = false;
                    }
                    if segmented_option_fill(
                        &mut cols[1],
                        "Color",
                        app.video.settings.mode == "color",
                        true,
                        None,
                    )
                    .clicked()
                    {
                        app.video.settings.mode = "color".into();
                        app.video.settings.method = "pulse".into();
                        app.video.settings.zero_phase = true;
                    }
                });
            });

            ui.add_space(6.0);
            field_label(ui, "Compute device");
            let dev_lbl = match app.video.settings.device.as_str() {
                "cuda" => "NVIDIA CUDA (GPU)",
                "cpu" => "CPU",
                _ => "Auto (NVIDIA CUDA if available)",
            };
            egui::ComboBox::from_id_salt("vid_compute_device")
                .width(ui.available_width())
                .selected_text(dev_lbl)
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        &mut app.video.settings.device,
                        "auto".into(),
                        "Auto (NVIDIA CUDA if available)",
                    );
                    ui.selectable_value(
                        &mut app.video.settings.device,
                        "cuda".into(),
                        "NVIDIA CUDA (GPU)",
                    );
                    ui.selectable_value(&mut app.video.settings.device, "cpu".into(), "CPU");
                });

            ui.add_space(6.0);
            if app.video.settings.mode == "motion" {
                field_label(ui, "Motion method");
                let lbl = match app.video.settings.method.as_str() {
                    "riesz" => "Riesz phase (CUDA · Fast GPU)",
                    "phase" => "Steerable pyramid phase (CPU)",
                    _ => "Linear EVM (CUDA / CPU)",
                };
                egui::ComboBox::from_id_salt("vid_motion_method")
                    .width(ui.available_width())
                    .selected_text(lbl)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_value(
                                &mut app.video.settings.method,
                                "linear".into(),
                                "Linear EVM (CUDA / CPU)",
                            )
                            .clicked()
                        {
                            app.video.settings.zero_phase = false;
                        }
                        if ui
                            .selectable_value(
                                &mut app.video.settings.method,
                                "riesz".into(),
                                "Riesz phase (CUDA · Fast GPU)",
                            )
                            .clicked()
                        {
                            app.video.settings.zero_phase = false;
                            if app.video.settings.device == "cpu" {
                                app.video.settings.device = "cuda".into();
                            }
                        }
                        if ui
                            .selectable_value(
                                &mut app.video.settings.method,
                                "phase".into(),
                                "Steerable pyramid phase (CPU)",
                            )
                            .clicked()
                        {
                            app.video.settings.zero_phase = false;
                        }
                    });
            } else {
                field_label(ui, "Color method");
                let lbl = if app.video.settings.method == "pulse" {
                    "Pulse-guided (rPPG · POS/CHROM)"
                } else {
                    "Linear Color EVM"
                };
                egui::ComboBox::from_id_salt("vid_color_method")
                    .width(ui.available_width())
                    .selected_text(lbl)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_value(
                                &mut app.video.settings.method,
                                "pulse".into(),
                                "Pulse-guided (rPPG · POS/CHROM)",
                            )
                            .clicked()
                        {
                            app.video.settings.zero_phase = true;
                        }
                        ui.selectable_value(
                            &mut app.video.settings.method,
                            "linear".into(),
                            "Linear Color EVM",
                        );
                    });

                if app.video.settings.method == "pulse" {
                    ui.add_space(6.0);
                    field_label(ui, "rPPG extractor");
                    let rlbl = match app.video.settings.rppg_method.as_str() {
                        "pos" => "POS (Plane-Orthogonal-to-Skin)",
                        "chrom" => "CHROM (Chrominance)",
                        _ => "Auto (best of POS / CHROM)",
                    };
                    egui::ComboBox::from_id_salt("vid_rppg_combo")
                        .width(ui.available_width())
                        .selected_text(rlbl)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut app.video.settings.rppg_method,
                                "auto".into(),
                                "Auto (best of POS / CHROM)",
                            );
                            ui.selectable_value(
                                &mut app.video.settings.rppg_method,
                                "pos".into(),
                                "POS (Plane-Orthogonal-to-Skin)",
                            );
                            ui.selectable_value(
                                &mut app.video.settings.rppg_method,
                                "chrom".into(),
                                "CHROM (Chrominance)",
                            );
                        });
                    ui.add_space(4.0);
                    ui.checkbox(
                        &mut app.video.settings.adaptive_gain,
                        "Quality-adaptive gain",
                    );
                }
            }

            if (app.video.settings.mode == "motion" && app.video.settings.method == "phase")
                || app.video.settings.mode == "color"
            {
                ui.add_space(4.0);
                ui.checkbox(&mut app.video.settings.zero_phase, "Zero-phase filter");
            }

            // Comparison outputs count & gain sliders
            ui.add_space(6.0);
            let mut count = app.video.settings.gains.len().clamp(1, 3);
            ui.horizontal(|ui| {
                field_label(ui, "Comparison outputs");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    egui::ComboBox::from_id_salt("vid_gain_count")
                        .width(68.0)
                        .selected_text(format!("{count}"))
                        .show_ui(ui, |ui| {
                            for c in 1..=3 {
                                if ui.selectable_value(&mut count, c, format!("{c}")).clicked() {
                                    let defaults = [5_u32, 10, 20];
                                    let next: Vec<u32> = (0..c)
                                        .map(|i| {
                                            app.video
                                                .settings
                                                .gains
                                                .get(i)
                                                .copied()
                                                .unwrap_or(defaults[i])
                                        })
                                        .collect();
                                    app.video.settings.gains = next;
                                }
                            }
                        });
                });
            });

            for idx in 0..app.video.settings.gains.len() {
                ui.horizontal(|ui| {
                    field_label(ui, &format!("Added gain {}", idx + 1));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("{}×", app.video.settings.gains[idx]))
                                .strong()
                                .color(ACCENT_SOLID),
                        );
                    });
                });
                ui.add(
                    egui::Slider::new(&mut app.video.settings.gains[idx], 0..=100)
                        .show_value(false),
                );
            }

            // Frequency band
            ui.add_space(6.0);
            ui.columns(2, |cols| {
                field_label(&mut cols[0], "Low · Hz");
                cols[0].add(
                    egui::DragValue::new(&mut app.video.low_hz)
                        .range(0.1..=119.9)
                        .speed(0.05)
                        .fixed_decimals(2)
                        .suffix(" Hz"),
                );
                field_label(&mut cols[1], "High · Hz");
                cols[1].add(
                    egui::DragValue::new(&mut app.video.high_hz)
                        .range(0.2..=119.9)
                        .speed(0.05)
                        .fixed_decimals(2)
                        .suffix(" Hz"),
                );
            });
            muted_note(ui, "Default band: 0.7–3.0 Hz (below video FPS / 2).");

            // Crop & Filter Settings
            ui.add_space(8.0);
            egui::CollapsingHeader::new("Crop, stabilization & filter settings")
                .default_open(false)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        field_label(ui, "Crop margin per side");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(format!("{}%", app.video.settings.margin));
                        });
                    });
                    ui.add(
                        egui::Slider::new(&mut app.video.settings.margin, 0..=50).show_value(false),
                    );

                    ui.checkbox(&mut app.video.settings.stabilize, "Stabilize crop (ECC)");
                    if app.video.settings.stabilize {
                        ui.horizontal(|ui| {
                            field_label(ui, "Max stabilization shift");
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    ui.label(format!("{}%", app.video.settings.max_shift));
                                },
                            );
                        });
                        ui.add(
                            egui::Slider::new(&mut app.video.settings.max_shift, 1..=30)
                                .show_value(false),
                        );
                    }

                    ui.horizontal(|ui| {
                        field_label(ui, "Minimum detail size");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(format!("{} px", app.video.settings.min_detail));
                        });
                    });
                    ui.add(
                        egui::Slider::new(&mut app.video.settings.min_detail, 0..=256)
                            .show_value(false),
                    );

                    ui.horizontal(|ui| {
                        field_label(ui, "Pyramid levels");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(format!("{}", app.video.settings.levels));
                        });
                    });
                    ui.add(
                        egui::Slider::new(&mut app.video.settings.levels, 2..=6).show_value(false),
                    );

                    ui.horizontal(|ui| {
                        field_label(ui, "Butterworth order");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(format!("{}", app.video.settings.order));
                        });
                    });
                    ui.add(
                        egui::Slider::new(&mut app.video.settings.order, 1..=4).show_value(false),
                    );
                });
        });

        ui.add_space(10.0);
        let distinct_gains = {
            let mut s = app.video.settings.gains.clone();
            s.sort_unstable();
            s.dedup();
            s.len() == app.video.settings.gains.len()
        };
        if !distinct_gains {
            ui.label(
                RichText::new("Choose distinct gain values for each comparison output.")
                    .size(11.5)
                    .color(WARNING),
            );
            ui.add_space(4.0);
        }
        let nyquist = if app.video.preview_fps > 1.0 {
            app.video.preview_fps / 2.0
        } else {
            120.0
        };
        let band_ok = app.video.low_hz > 0.0
            && app.video.low_hz < app.video.high_hz
            && app.video.high_hz < nyquist;
        if !band_ok {
            ui.label(
                RichText::new(format!(
                    "Require 0 < low < high < {:.1} Hz (video Nyquist).",
                    nyquist
                ))
                .size(11.5)
                .color(WARNING),
            );
            ui.add_space(4.0);
        }
        let ready = app.video.selected_path.is_some()
            && app.video.points.len() == 4
            && distinct_gains
            && band_ok
            && !locked;
        let btn_lbl = if app.video.uploading {
            "Uploading video…"
        } else {
            "▶ Start crop processing"
        };
        if ui
            .add_enabled(
                ready,
                egui::Button::new(RichText::new(btn_lbl).size(13.0).strong().color(
                    if ready { ACCENT_TEXT_DARK } else { TEXT_MUTED },
                ))
                .fill(if ready {
                    ACCENT_SOLID
                } else {
                    Color32::from_rgb(34, 42, 58)
                })
                .min_size(Vec2::new(ui.available_width(), 36.0))
                .corner_radius(CornerRadius::same(8)),
            )
            .clicked()
        {
            if let Some(path) = app.video.selected_path.clone() {
                app.video.uploading = true;
                let points = app.video.points.clone();
                let low = app.video.low_hz;
                let high = app.video.high_hz;
                let settings = app.video.settings.clone();
                app.spawn_bg(ctx, move |api, tx| {
                    let res = api.upload_video_job(&path, &points, low, high, &settings);
                    let _ = tx.send(AppEvent::VideoJobUpdated(res));
                });
            }
        }

        if let Some(ref job) = app.video.job {
            ui.add_space(8.0);
            let dev_suffix = if job.active_device.is_empty() {
                String::new()
            } else {
                format!(" · {}", job.active_device)
            };
            let label = match job.state.as_str() {
                "magnifying" => format!(
                    "Magnifying {}×{}",
                    job.current_gain.unwrap_or(0),
                    dev_suffix
                ),
                "preparing" => "Stabilizing crop".into(),
                other => format!("{other}{dev_suffix}"),
            };
            ui.horizontal(|ui| {
                ui.label(RichText::new(label).size(12.0).color(TEXT_SECONDARY));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(format!("{:.0}%", job.progress)).strong());
                });
            });
            ui.add(
                egui::ProgressBar::new((job.progress as f32 / 100.0).clamp(0.0, 1.0))
                    .fill(ACCENT_SOLID),
            );
        }
    });
}

fn render_comparison_player(
    app: &mut VideoMagApp,
    ctx: &Context,
    ui: &mut Ui,
    processing: bool,
) {
    let job: VideoJobStatus = match app.video.job.clone() {
        Some(j) => j,
        None => return,
    };

    // Top summary & clear actions
    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        card_header(ui, &format!("Crop comparison · {}", job.filename), |ui| {
            if secondary_button(ui, "Clear results", !processing).clicked() {
                clear_video_job(app, ctx);
            }
            let play_lbl = if app.video.players.playing {
                "⏸ Pause all"
            } else {
                "▶ Play all"
            };
            if primary_button(ui, play_lbl, !app.video.players.clips.is_empty()).clicked() {
                let next = !app.video.players.playing;
                app.video.players.set_playing(next);
            }
        });
        ui.add_space(2.0);
        if processing {
            let running_msg = if job.state == "magnifying" {
                format!(
                    "Processing {}× · {:.0}% · finished gains: {}",
                    job.current_gain.unwrap_or(0),
                    job.progress,
                    job.completed_gains
                        .iter()
                        .map(|g| format!("{g}×"))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            } else {
                format!("Preparing stabilized crop · {:.0}%", job.progress)
            };
            ui.add(egui::Label::new(RichText::new(running_msg).size(12.0).color(ACCENT)).wrap());
        } else {
            muted_note(
                ui,
                "All clips share the same crop, frame rate, and synchronized GStreamer playback clock.",
            );
        }

        if let Some(ref pr) = job.pulse_report {
            ui.add_space(10.0);
            render_offline_pulse_report(ui, pr);
        }

        if let Some(ref rpm_rep) = job.rpm_report {
            ui.add_space(10.0);
            well_frame().show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    section_title(ui, "Optical Tachometer (White Strip)");
                    if let (Some(rpm), Some(hz)) = (rpm_rep.rpm, rpm_rep.freq_hz) {
                        pill_badge(ui, "RPM Measured", SUCCESS, SUCCESS_BG, SUCCESS_BORDER);
                        ui.label(
                            RichText::new(format!("{rpm:.1} RPM"))
                                .size(17.0)
                                .strong()
                                .color(SUCCESS),
                        );
                        let fps_txt = rpm_rep
                            .effective_fps
                            .map(|f| format!(" · {f:.1} FPS"))
                            .unwrap_or_default();
                        ui.label(
                            RichText::new(format!(
                                "({hz:.2} Hz · conf {:.0}%{fps_txt})",
                                rpm_rep.confidence * 100.0
                            ))
                            .size(12.0)
                            .color(TEXT_SECONDARY),
                        );
                    } else {
                        pill_badge(ui, "No RPM Signal", WARNING, WARNING_BG, WARNING_BORDER);
                        muted_note(
                            ui,
                            "No periodic flash detected inside the White Strip box.",
                        );
                    }
                });
            });
        }

        // Pro Shared Transport Bar
        ui.add_space(10.0);
        render_transport_bar(app, ui);

        // Synchronized Comparison Video Grid (2 columns)
        ui.add_space(12.0);
        let clip_count = app.video.players.clips.len();
        if clip_count == 0 {
            muted_note(ui, "Initializing GStreamer video pipelines…");
            return;
        }

        let job_id = job.id.clone();
        let mut save_req: Option<(String, String)> = None;
        let mut fs_req: Option<usize> = None;
        let mut analyze_req: Option<(String, String, Option<u32>, String)> = None;

        let cols_per_row = if clip_count <= 2 { clip_count.max(1) } else { 2 };

        for row_start in (0..clip_count).step_by(cols_per_row) {
            let row_end = (row_start + cols_per_row).min(clip_count);
            ui.columns(cols_per_row, |cols| {
                for (col_idx, clip_idx) in (row_start..row_end).enumerate() {
                    let clip = &mut app.video.players.clips[clip_idx];
                    well_frame().inner_margin(Margin::same(10)).show(&mut cols[col_idx], |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(&clip.title)
                                    .size(13.0)
                                    .strong()
                                    .color(TEXT_PRIMARY),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("⛶").size(13.0).color(TEXT_SECONDARY),
                                        )
                                        .frame(false),
                                    )
                                    .on_hover_text("Fullscreen clip")
                                    .clicked()
                                {
                                    fs_req = Some(clip_idx);
                                }
                                if clip.gain.is_some()
                                    && ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("⬇ Save")
                                                    .size(11.5)
                                                    .color(ACCENT),
                                            )
                                            .frame(false),
                                        )
                                        .clicked()
                                {
                                    save_req = Some((
                                        format!(
                                            "/api/video-jobs/{}/files/{}",
                                            urlencoding::encode(&job_id),
                                            urlencoding::encode(&clip.filename)
                                        ),
                                        clip.filename.clone(),
                                    ));
                                }
                                if clip.gain.is_some()
                                    && primary_button(
                                        ui,
                                        "📊 Vibration Analysis ->",
                                        !app.analysis.uploading && !app.analysis.running,
                                    )
                                    .on_hover_text("Do vibration analysis for this magnified output")
                                    .clicked()
                                {
                                    analyze_req = Some((
                                        job_id.clone(),
                                        clip.filename.clone(),
                                        clip.gain,
                                        format!("{} ({})", job.filename, clip.title),
                                    ));
                                }
                            });
                        });
                        ui.add_space(6.0);

                        let aspect = if clip.height > 0 && clip.width > 0 {
                            clip.width as f32 / clip.height as f32
                        } else {
                            16.0 / 9.0
                        };
                        let vw = ui.available_width().max(160.0);
                        let vh = (vw / aspect).clamp(190.0, 360.0);
                        let (rect, _) = ui.allocate_exact_size(Vec2::new(vw, vh), Sense::hover());
                        let painter = ui.painter_at(rect);
                        painter.rect_filled(rect, CornerRadius::same(6), Color32::BLACK);

                        if let Some(tex) = clip.texture(ctx) {
                            let img_rect = fit_aspect_rect(rect, aspect);
                            painter.image(
                                tex.id(),
                                img_rect,
                                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                Color32::WHITE,
                            );
                        } else if let Some(err) = clip.last_error() {
                            painter.text(
                                rect.center(),
                                Align2::CENTER_CENTER,
                                format!("Playback error: {err}"),
                                FontId::proportional(11.5),
                                DANGER,
                            );
                        } else {
                            painter.text(
                                rect.center(),
                                Align2::CENTER_CENTER,
                                "Loading video stream…",
                                FontId::proportional(12.0),
                                TEXT_MUTED,
                            );
                        }
                    });
                }
            });
            ui.add_space(10.0);
        }

        if let Some((api_path, name)) = save_req {
            app.trigger_save_download(api_path, name, ctx);
        }
        if let Some(idx) = fs_req {
            app.video.fullscreen_clip = Some(idx);
        }
        if let Some((jid, fname, gain, label)) = analyze_req {
            app.analysis.uploading = true;
            app.spawn_bg(ctx, move |api, tx| {
                let res = api.import_video_job_to_analysis(&jid, &fname, gain);
                let _ = tx.send(AppEvent::AnalysisFromVideoJobReady { label, res });
            });
        }
    });
}

fn render_transport_bar(app: &mut VideoMagApp, ui: &mut Ui) {
    well_frame()
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                let play_lbl = if app.video.players.playing {
                    "⏸ Pause"
                } else {
                    "▶ Play"
                };
                if secondary_button(ui, play_lbl, true).clicked() {
                    let next = !app.video.players.playing;
                    app.video.players.set_playing(next);
                }
                if secondary_button(ui, "⏮ -1f", true)
                    .on_hover_text("Step back 1 frame")
                    .clicked()
                {
                    app.video.players.step_frames(-1);
                }
                if secondary_button(ui, "+1f ⏭", true)
                    .on_hover_text("Step forward 1 frame")
                    .clicked()
                {
                    app.video.players.step_frames(1);
                }

                // Timeline Scrubber
                let dur = app.video.players.duration_s.max(0.01);
                let mut pos = app.video.players.position_s.clamp(0.0, dur);
                let scrub_w = (ui.available_width() - 320.0).max(160.0);
                ui.spacing_mut().slider_width = scrub_w;
                let scrub_resp = ui.add(egui::Slider::new(&mut pos, 0.0..=dur).show_value(false));
                if scrub_resp.drag_stopped() {
                    app.video.players.seek_all(pos);
                } else if scrub_resp.changed() {
                    if scrub_resp.dragged() {
                        app.video.players.scrub_all(pos);
                    } else {
                        app.video.players.seek_all(pos);
                    }
                }

                ui.label(
                    RichText::new(format!(
                        "{} / {}",
                        fmt_time(app.video.players.position_s),
                        fmt_time(app.video.players.duration_s)
                    ))
                    .monospace()
                    .size(11.5)
                    .color(TEXT_SECONDARY),
                );

                ui.checkbox(&mut app.video.players.looping, "Loop");

                // Speed selector
                let cur_rate = app.video.players.rate;
                let mut next_rate = cur_rate;
                egui::ComboBox::from_id_salt("playback_speed")
                    .width(66.0)
                    .selected_text(format!("{cur_rate:.2}×"))
                    .show_ui(ui, |ui| {
                        for r in [0.25, 0.5, 1.0, 1.5, 2.0] {
                            ui.selectable_value(&mut next_rate, r, format!("{r:.2}×"));
                        }
                    });
                if (next_rate - cur_rate).abs() > 0.01 {
                    app.video.players.set_rate(next_rate);
                }
            });
        });
}

pub fn render_fullscreen(app: &mut VideoMagApp, ctx: &Context) {
    let Some(idx) = app.video.fullscreen_clip else {
        return;
    };
    if idx >= app.video.players.clips.len() {
        app.video.fullscreen_clip = None;
        return;
    }

    egui::CentralPanel::default()
        .frame(Frame::new().fill(Color32::from_rgb(6, 9, 14)).inner_margin(Margin::same(12)))
        .show(ctx, |ui| {
            let title = app.video.players.clips[idx].title.clone();
            ui.horizontal(|ui| {
                section_title(ui, &format!("Fullscreen · {title}"));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if secondary_button(ui, "× Exit Fullscreen (Esc)", true).clicked() {
                        app.video.fullscreen_clip = None;
                    }
                });
            });
            ui.add_space(6.0);

            let video_h = (ui.available_height() - 56.0).max(200.0);
            let video_w = ui.available_width();
            let (rect, _) = ui.allocate_exact_size(Vec2::new(video_w, video_h), Sense::hover());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, CornerRadius::same(6), Color32::BLACK);

            let clip = &mut app.video.players.clips[idx];
            let aspect = if clip.height > 0 && clip.width > 0 {
                clip.width as f32 / clip.height as f32
            } else {
                16.0 / 9.0
            };
            if let Some(tex) = clip.texture(ctx) {
                let img_rect = fit_aspect_rect(rect, aspect);
                painter.image(
                    tex.id(),
                    img_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
            }

            ui.add_space(6.0);
            render_transport_bar(app, ui);
        });
}

fn render_offline_pulse_report(ui: &mut Ui, pr: &OfflinePulseReport) {
    let (pill_text, fg, bg, border) = match pr.status.as_str() {
        "good" => (
            "Clear coherent chromatic signal",
            SUCCESS,
            SUCCESS_BG,
            SUCCESS_BORDER,
        ),
        "weak" => (
            "Weak signal — gain attenuated",
            WARNING,
            WARNING_BG,
            WARNING_BORDER,
        ),
        _ => (
            "Unreliable — amplification suppressed",
            DANGER,
            DANGER_BG,
            DANGER_BORDER,
        ),
    };

    well_frame()
        .stroke(Stroke::new(1.0, border))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                section_title(ui, "Pulse-guided signal quality");
                pill_badge(ui, pill_text, fg, bg, border);
            });
            ui.add_space(2.0);
            let bpm_txt = match (pr.estimated_bpm, pr.peak_hz) {
                (Some(b), Some(h)) => format!(" · est. {b:.1} BPM ({h:.2} Hz)"),
                (Some(b), None) => format!(" · est. {b:.1} BPM"),
                _ => String::new(),
            };
            let meta = format!(
                "{} · {} patches · quality {}%{}",
                pr.chosen_method.as_deref().unwrap_or("pos").to_uppercase(),
                pr.patch_count,
                (pr.quality * 100.0).round() as i64,
                bpm_txt
            );
            muted_note(ui, &meta);
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                for (k, v) in [
                    ("SNR", format!("{}%", (pr.scores.snr * 100.0).round() as i64)),
                    (
                        "Patch coherence",
                        format!("{}%", (pr.scores.coherence * 100.0).round() as i64),
                    ),
                    (
                        "Chromatic purity",
                        format!("{}%", (pr.scores.chrom_purity * 100.0).round() as i64),
                    ),
                    (
                        "Motion stability",
                        format!("{}%", (pr.scores.motion_stability * 100.0).round() as i64),
                    ),
                    (
                        "Gain scale",
                        format!("{}%", (pr.gain_scale * 100.0).round() as i64),
                    ),
                ] {
                    ui.label(RichText::new(format!("{k}:")).size(11.5).color(TEXT_MUTED));
                    ui.label(RichText::new(v).size(11.5).strong().color(TEXT_PRIMARY));
                    ui.add_space(8.0);
                }
            });
            if !pr.warnings.is_empty() {
                ui.add_space(4.0);
                ui.label(RichText::new(pr.warnings.join(" ")).size(11.5).color(WARNING));
            }
            if !pr.note.is_empty() {
                ui.add_space(2.0);
                muted_note(ui, &pr.note);
            }
        });
}

fn clear_video_job(app: &mut VideoMagApp, ctx: &Context) {
    if let Some(ref job) = app.video.job {
        if matches!(job.state.as_str(), "completed" | "error") {
            let id = job.id.clone();
            app.spawn_bg(ctx, move |api, tx| {
                let _ = tx.send(AppEvent::VideoJobCleared(api.delete_video_job(&id)));
            });
            return;
        }
    }
    app.video.players.clear();
    app.video.job = None;
    app.video.fullscreen_clip = None;
}

fn fmt_time(sec: f64) -> String {
    let s = sec.max(0.0);
    let mins = (s / 60.0).floor() as u32;
    let rem = s - mins as f64 * 60.0;
    format!("{mins:02}:{rem:05.2}")
}
