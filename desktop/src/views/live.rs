use crate::app::{
    AnalysisSourceMode, AppEvent, LiveFullscreen, RoiBrush, SweepForm, VideoMagApp, WorkspaceTab,
};
use crate::charts::band_sweep_chart;
use crate::models::*;
use crate::theme::*;
use egui::{
    Align2, Color32, Context, CornerRadius, FontId, Frame, Margin, Pos2, Rect, RichText, Sense,
    Stroke, Ui, Vec2,
};

pub fn render(app: &mut VideoMagApp, ctx: &Context) {
    // Left Inspector Sidebar
    egui::SidePanel::left("live_inspector")
        .resizable(true)
        .default_width(310.0)
        .min_width(275.0)
        .max_width(390.0)
        .frame(
            Frame::new()
                .fill(BG_SIDEBAR)
                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                .inner_margin(Margin::same(12)),
        )
        .show(ctx, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    render_source_card(app, ctx, ui);
                    ui.add_space(10.0);
                    render_processing_card(app, ctx, ui);
                });
        });

    // Main Viewport + Telemetry + Sweep Stage
    egui::CentralPanel::default()
        .frame(Frame::new().fill(BG_APP).inner_margin(Margin::same(16)))
        .show(ctx, |ui| {
            egui::ScrollArea::vertical()
                .id_salt("live_main_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    if let Some(ref err) = app.live.status.error {
                        if !err.is_empty() {
                            banner_box(ui, err, DANGER, DANGER_BG, DANGER_BORDER, false);
                            ui.add_space(8.0);
                        }
                    }

                    render_action_toolbar(app, ctx, ui);
                    ui.add_space(12.0);
                    render_dual_viewports(app, ctx, ui);
                    ui.add_space(12.0);
                    render_metrics_ribbon(app, ui);

                    // Warnings
                    let fps_low = app.live.status.state == "running"
                        && app.live.status.frames > 90
                        && app.live.status.fps < app.live.settings.fps as f64 * 0.9;
                    if fps_low {
                        ui.add_space(8.0);
                        banner_box(
                            ui,
                            "Frame delivery is below the configured FPS. Frequency filtering may be inaccurate; treat this feed as a qualitative preview.",
                            WARNING,
                            WARNING_BG,
                            WARNING_BORDER,
                            false,
                        );
                    }
                    if app.live.status.clipping > 1.0 {
                        ui.add_space(8.0);
                        banner_box(
                            ui,
                            &format!(
                                "Output is clipping ({:.1}%). Reduce gain for a cleaner result.",
                                app.live.status.clipping
                            ),
                            WARNING,
                            WARNING_BG,
                            WARNING_BORDER,
                            false,
                        );
                    }

                    if let Some(pulse) = app.live.status.pulse.clone() {
                        ui.add_space(10.0);
                        render_live_pulse_banner(ui, &pulse);
                    }

                    if let Some(tach) = app.live.status.rpm_tach.clone() {
                        if tach.active || app.live.status.rois.white_marker.is_some() {
                            ui.add_space(10.0);
                            render_live_rpm_banner(ui, &tach);
                        }
                    }

                    ui.add_space(12.0);
                    render_sweep_panel(app, ctx, ui);

                    ui.add_space(10.0);
                    muted_note(
                        ui,
                        "Configured FPS capture target · local processing · frame-arrival timing · qualitative to semi-quantitative tool (pixel units)",
                    );

                    if !app.live.status.logs.is_empty() {
                        ui.add_space(8.0);
                        egui::CollapsingHeader::new(format!(
                            "Capture log ({} lines)",
                            app.live.status.logs.len()
                        ))
                        .default_open(false)
                        .show(ui, |ui| {
                            well_frame().show(ui, |ui| {
                                let text = app.live.status.logs.join("\n");
                                ui.label(RichText::new(text).monospace().size(11.0).color(TEXT_SECONDARY));
                            });
                        });
                    }
                });
        });
}

fn clamp_fps_and_band(settings: &mut LiveConfig, sweep: &mut SweepForm, target_fps: u32) {
    settings.fps = target_fps;
    let cap = (target_fps as f64 / 2.0 - 0.1).max(0.2);
    settings.high = settings.high.min(cap);
    settings.low = settings.low.min((settings.high - 0.2).max(0.1));
    sweep.high_hz = sweep
        .high_hz
        .min((target_fps as f64 / 2.0 - 0.5).floor().max(1.0));
}

fn effective_camera<'a>(cameras: &'a [CameraInfo], camera_id: &str) -> Option<&'a CameraInfo> {
    if camera_id.is_empty() {
        cameras
            .iter()
            .find(|c| c.description.to_lowercase().contains("back") || c.id == "0")
    } else {
        cameras.iter().find(|c| c.id == camera_id)
    }
}

fn camera_size_supports_60(cam: Option<&CameraInfo>, size: &str) -> bool {
    cam.map(|c| {
        if c.high_speed.is_empty() {
            c.fps.contains(&60)
        } else {
            c.high_speed.contains_key(size)
        }
    })
    .unwrap_or_else(|| size == "1280x720" || size == "1920x1080")
}

fn render_source_card(app: &mut VideoMagApp, ctx: &Context, ui: &mut Ui) {
    let active = matches!(app.live.status.state.as_str(), "starting" | "running");
    let busy = app.live.busy;

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        section_eyebrow(ui, "CAPTURE INPUT");
        ui.add_space(2.0);
        section_title(ui, "Camera source");
        ui.add_space(8.0);

        // Source segmented toggle
        well_frame().inner_margin(Margin::same(4)).show(ui, |ui| {
            ui.columns(2, |cols| {
                if segmented_option_fill(
                    &mut cols[0],
                    "Phone · USB",
                    app.live.source == "phone",
                    !active && !busy,
                    None,
                )
                .clicked()
                {
                    app.live.source = "phone".into();
                }
                if segmented_option_fill(
                    &mut cols[1],
                    "Synthetic Demo",
                    app.live.source == "demo",
                    !active && !busy,
                    None,
                )
                .clicked()
                {
                    app.live.source = "demo".into();
                }
            });
        });

        ui.add_space(8.0);

        if app.live.source == "phone" {
            field_label(ui, "USB Device");
            let selected_label = app
                .live
                .inventory
                .devices
                .iter()
                .find(|d| d.serial == app.live.serial)
                .map(|d| format!("{} · {}", d.name, d.state))
                .unwrap_or_else(|| "No phone connected".into());

            ui.add_enabled_ui(!active, |ui| {
                egui::ComboBox::from_id_salt("usb_device_combo")
                    .width(ui.available_width())
                    .selected_text(selected_label)
                    .show_ui(ui, |ui| {
                        if app.live.inventory.devices.is_empty() {
                            ui.label(RichText::new("No ADB devices detected").color(TEXT_MUTED));
                        }
                        for dev in &app.live.inventory.devices {
                            let label = format!("{} · {}", dev.name, dev.state);
                            if ui
                                .selectable_value(&mut app.live.serial, dev.serial.clone(), label)
                                .clicked()
                            {
                                app.live.cameras.clear();
                                app.live.camera_id.clear();
                                app.live.camera_details.clear();
                            }
                        }
                    });
            });

            ui.add_space(4.0);
            ui.columns(2, |cols| {
                if secondary_button(&mut cols[0], "Refresh", !active && !busy).clicked() {
                    app.fetch_devices(ctx);
                }
                if secondary_button(
                    &mut cols[1],
                    "Find lenses",
                    !app.live.serial.is_empty() && !active && !busy,
                )
                .clicked()
                {
                    let serial = app.live.serial.clone();
                    app.live.busy = true;
                    app.spawn_bg(ctx, move |api, tx| {
                        let _ = tx.send(AppEvent::CamerasLoaded(api.get_cameras(&serial)));
                    });
                }
            });

            ui.add_space(6.0);
            field_label(ui, "Camera lens");
            let lens_label = if app.live.camera_id.is_empty() {
                "Automatic rear camera".to_string()
            } else {
                app.live
                    .cameras
                    .iter()
                    .find(|c| c.id == app.live.camera_id)
                    .map(|c| format!("{} · {}", c.id, c.description))
                    .unwrap_or_else(|| app.live.camera_id.clone())
            };
            ui.add_enabled_ui(!active, |ui| {
                egui::ComboBox::from_id_salt("lens_combo")
                    .width(ui.available_width())
                    .selected_text(lens_label)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_value(
                                &mut app.live.camera_id,
                                String::new(),
                                "Automatic rear camera",
                            )
                            .clicked()
                        {
                            let cam = effective_camera(&app.live.cameras, "");
                            if app.live.settings.fps == 60
                                && !camera_size_supports_60(cam, &app.live.camera_size)
                            {
                                clamp_fps_and_band(&mut app.live.settings, &mut app.live.sweep, 30);
                            }
                        }
                        for cam in &app.live.cameras {
                            let text = format!("{} · {}", cam.id, cam.description);
                            let supports_60 = camera_size_supports_60(Some(cam), &app.live.camera_size);
                            if ui
                                .selectable_value(&mut app.live.camera_id, cam.id.clone(), text)
                                .clicked()
                                && app.live.settings.fps == 60
                                && !supports_60
                            {
                                clamp_fps_and_band(&mut app.live.settings, &mut app.live.sweep, 30);
                            }
                        }
                    });
            });

            // Resolution & FPS side-by-side
            ui.add_space(6.0);
            let selected_cam = effective_camera(&app.live.cameras, &app.live.camera_id);
            let mut sizes: Vec<String> = vec!["1280x720".into(), "1920x1080".into()];
            if let Some(cam) = selected_cam {
                for s in &cam.sizes {
                    if !sizes.contains(s) {
                        sizes.push(s.clone());
                    }
                }
            }
            let size_supports_60 = camera_size_supports_60(selected_cam, &app.live.camera_size);
            if app.live.source == "phone" && app.live.settings.fps == 60 && !size_supports_60 {
                clamp_fps_and_band(&mut app.live.settings, &mut app.live.sweep, 30);
            }
            let allowed_fps: Vec<u32> = [15, 20, 24, 30, 60]
                .into_iter()
                .filter(|&fps| {
                    if fps == 60 {
                        return size_supports_60;
                    }
                    selected_cam
                        .map(|c| c.fps.is_empty() || c.normal_fps.is_empty() || c.normal_fps.contains(&fps) || c.fps.contains(&fps))
                        .unwrap_or(true)
                })
                .collect();

            ui.columns(2, |cols| {
                field_label(&mut cols[0], "Resolution");
                cols[0].add_enabled_ui(!active, |ui| {
                    egui::ComboBox::from_id_salt("cam_size_combo")
                        .width(ui.available_width())
                        .selected_text(&app.live.camera_size)
                        .show_ui(ui, |ui| {
                            for s in &sizes {
                                let label = if let Some(cam) = selected_cam {
                                    if cam.high_speed.contains_key(s) {
                                        format!("{s} (60 FPS)")
                                    } else {
                                        s.clone()
                                    }
                                } else if s == "1280x720" || s == "1920x1080" {
                                    format!("{s} (60 FPS)")
                                } else {
                                    s.clone()
                                };
                                if ui
                                    .selectable_value(&mut app.live.camera_size, s.clone(), label)
                                    .clicked()
                                {
                                    let next_supports_60 = camera_size_supports_60(selected_cam, s);
                                    if app.live.settings.fps == 60 && !next_supports_60 {
                                        clamp_fps_and_band(
                                            &mut app.live.settings,
                                            &mut app.live.sweep,
                                            30,
                                        );
                                    }
                                }
                            }
                        });
                });

                field_label(&mut cols[1], "Capture FPS");
                cols[1].add_enabled_ui(!active, |ui| {
                    egui::ComboBox::from_id_salt("cam_fps_combo")
                        .width(ui.available_width())
                        .selected_text(format!("{} FPS", app.live.settings.fps))
                        .show_ui(ui, |ui| {
                            for &fps in &allowed_fps {
                                if ui
                                    .selectable_value(
                                        &mut app.live.settings.fps,
                                        fps,
                                        format!("{fps} FPS"),
                                    )
                                    .clicked()
                                {
                                    clamp_fps_and_band(
                                        &mut app.live.settings,
                                        &mut app.live.sweep,
                                        fps,
                                    );
                                }
                            }
                        });
                });
            });
            if !size_supports_60 {
                muted_note(
                    ui,
                    "This phone resolution is capped at 30 FPS by Camera2; use 1920x1080 or 1280x720 for 60 FPS.",
                );
            }

            ui.add_space(6.0);
            ui.add_enabled(
                !active && !busy,
                egui::Checkbox::new(&mut app.live.camera_torch, "Camera flashlight (torch)"),
            );
            muted_note(ui, "Set before starting capture; changing requires restart.");

            if !app.live.camera_details.is_empty() {
                ui.add_space(4.0);
                egui::CollapsingHeader::new("Camera capabilities")
                    .default_open(false)
                    .show(ui, |ui| {
                        well_frame().show(ui, |ui| {
                            ui.label(
                                RichText::new(&app.live.camera_details)
                                    .monospace()
                                    .size(10.5)
                                    .color(TEXT_SECONDARY),
                            );
                        });
                    });
            }

            if app.live.serial.is_empty() {
                ui.add_space(4.0);
                muted_note(
                    ui,
                    "Connect your Android phone over USB, enable USB debugging, authorize this PC, then click Refresh.",
                );
            }
        } else {
            muted_note(
                ui,
                "Built-in synthetic source: 1.2 Hz chromatic pulse on the left and a subtle vibrating stripe on the right.",
            );
        }

        ui.add_space(10.0);
        let selected_ready = app
            .live
            .inventory
            .devices
            .iter()
            .find(|d| d.serial == app.live.serial)
            .map(|d| d.state == "device")
            .unwrap_or(false);
        let can_start = app.live.source == "demo" || selected_ready;
        let btn_enabled = !busy && !app.live.status.recording && (active || can_start);
        let btn_label = if busy {
            "Please wait…"
        } else if active {
            "■ Stop Capture"
        } else {
            "▶ Start Capture"
        };

        let clicked = if active {
            ui.add_enabled(
                btn_enabled,
                egui::Button::new(
                    RichText::new(btn_label)
                        .size(13.0)
                        .strong()
                        .color(if btn_enabled { Color32::WHITE } else { TEXT_MUTED }),
                )
                .fill(if btn_enabled {
                    DANGER_SOLID
                } else {
                    Color32::from_rgb(44, 30, 34)
                })
                .stroke(Stroke::new(1.0, DANGER_BORDER))
                .corner_radius(CornerRadius::same(8))
                .min_size(Vec2::new(ui.available_width(), 36.0)),
            )
            .on_hover_text("Stop live capture")
            .clicked()
        } else {
            ui.add_enabled(
                btn_enabled,
                egui::Button::new(
                    RichText::new(btn_label)
                        .size(13.0)
                        .strong()
                        .color(if btn_enabled { ACCENT_TEXT_DARK } else { TEXT_MUTED }),
                )
                .fill(if btn_enabled {
                    ACCENT_SOLID
                } else {
                    Color32::from_rgb(34, 42, 58)
                })
                .corner_radius(CornerRadius::same(8))
                .min_size(Vec2::new(ui.available_width(), 36.0)),
            )
            .clicked()
        };

        if clicked {
            if active {
                app.live.busy = true;
                app.spawn_bg(ctx, |api, tx| {
                    let _ = tx.send(AppEvent::ActionStatus {
                        res: api.stop_capture(),
                        bump_stream: false,
                        toast: Some("Live capture stopped.".into()),
                    });
                });
            } else {
                app.live.busy = true;
                let settings_payload =
                    SettingsPayload::from_config(&app.live.settings, "Applied before capture start");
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
                        toast: Some("Capture started.".into()),
                    });
                });
            }
        }
    });
}

fn render_processing_card(app: &mut VideoMagApp, ctx: &Context, ui: &mut Ui) {
    let active = matches!(app.live.status.state.as_str(), "starting" | "running");
    let sweep_running = app
        .live
        .status
        .sweep
        .as_ref()
        .map(|s| s.state == "running")
        .unwrap_or(false);
    let busy = app.live.busy;
    let locked = busy || sweep_running;
    let max_band_hz = (app.live.settings.fps as f64 / 2.0 - 0.1).max(0.2);

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            section_title(ui, "Processing settings");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                pill_badge(
                    ui,
                    &format!("rev {}", app.live.status.revision),
                    TEXT_SECONDARY,
                    BG_WELL,
                    BORDER_SUBTLE,
                );
            });
        });

        ui.add_space(6.0);
        field_label(ui, "Compute device");
        ui.add_enabled_ui(!active, |ui| {
            let dev_label = match app.live.settings.device.as_str() {
                "cuda" => "NVIDIA CUDA",
                "cpu" => "CPU",
                _ => "Auto",
            };
            egui::ComboBox::from_id_salt("compute_device_combo")
                .width(ui.available_width())
                .selected_text(dev_label)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut app.live.settings.device, "auto".into(), "Auto");
                    ui.selectable_value(&mut app.live.settings.device, "cuda".into(), "NVIDIA CUDA");
                    ui.selectable_value(&mut app.live.settings.device, "cpu".into(), "CPU");
                });
        });
        if !app.live.status.device_message.is_empty() {
            muted_note(ui, &app.live.status.device_message);
        }

        // Color vs Motion segmented switch
        ui.add_space(8.0);
        well_frame().inner_margin(Margin::same(4)).show(ui, |ui| {
            ui.columns(2, |cols| {
                if segmented_option_fill(
                    &mut cols[0],
                    "Color Amp",
                    app.live.settings.mode == "color",
                    !locked,
                    None,
                )
                .clicked()
                {
                    let mut next = app.live.settings.clone();
                    next.mode = "color".into();
                    if next.method == "riesz" {
                        next.method = "linear".into();
                    }
                    next.gain = 20.0;
                    apply_live_settings(app, ctx, next, "Switched mode to color");
                }
                if segmented_option_fill(
                    &mut cols[1],
                    "Motion Amp",
                    app.live.settings.mode == "motion",
                    !locked,
                    None,
                )
                .clicked()
                {
                    let mut next = app.live.settings.clone();
                    next.mode = "motion".into();
                    if next.method == "pulse" {
                        next.method = "linear".into();
                    }
                    next.gain = 10.0;
                    apply_live_settings(app, ctx, next, "Switched mode to motion");
                }
            });
        });

        ui.add_space(8.0);
        if app.live.settings.mode == "color" {
            field_label(ui, "Color method");
            let current = app.live.settings.method.clone();
            let mut chosen = current.clone();
            ui.add_enabled_ui(!locked, |ui| {
                let label = if chosen == "pulse" {
                    "Pulse-guided (rPPG · POS/CHROM)"
                } else {
                    "Linear Color EVM"
                };
                egui::ComboBox::from_id_salt("live_color_method")
                    .width(ui.available_width())
                    .selected_text(label)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut chosen, "linear".into(), "Linear Color EVM");
                        ui.selectable_value(
                            &mut chosen,
                            "pulse".into(),
                            "Pulse-guided (rPPG · POS/CHROM)",
                        );
                    });
            });
            if chosen != current {
                let mut next = app.live.settings.clone();
                next.method = chosen.clone();
                apply_live_settings(app, ctx, next, &format!("Switched color method to {chosen}"));
            }

            if app.live.settings.method == "pulse" {
                ui.add_space(6.0);
                field_label(ui, "rPPG extractor");
                let cur_rppg = app.live.settings.rppg_method.clone();
                let mut next_rppg = cur_rppg.clone();
                ui.add_enabled_ui(!locked, |ui| {
                    let lbl = match next_rppg.as_str() {
                        "pos" => "POS",
                        "chrom" => "CHROM",
                        _ => "Auto (POS / CHROM)",
                    };
                    egui::ComboBox::from_id_salt("live_rppg_combo")
                        .width(ui.available_width())
                        .selected_text(lbl)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut next_rppg, "auto".into(), "Auto (POS / CHROM)");
                            ui.selectable_value(&mut next_rppg, "pos".into(), "POS");
                            ui.selectable_value(&mut next_rppg, "chrom".into(), "CHROM");
                        });
                });
                if next_rppg != cur_rppg {
                    let mut next = app.live.settings.clone();
                    next.rppg_method = next_rppg.clone();
                    apply_live_settings(
                        app,
                        ctx,
                        next,
                        &format!("Set rPPG method to {next_rppg}"),
                    );
                }

                ui.add_space(4.0);
                let mut adaptive = app.live.settings.adaptive_gain;
                if ui
                    .add_enabled(
                        !locked,
                        egui::Checkbox::new(&mut adaptive, "Quality-adaptive gain"),
                    )
                    .changed()
                {
                    let mut next = app.live.settings.clone();
                    next.adaptive_gain = adaptive;
                    apply_live_settings(
                        app,
                        ctx,
                        next,
                        &format!("Set adaptive gain to {adaptive}"),
                    );
                }
            }
        } else {
            field_label(ui, "Motion method");
            let current = app.live.settings.method.clone();
            let mut chosen = current.clone();
            ui.add_enabled_ui(!locked, |ui| {
                let label = if chosen == "riesz" {
                    "Riesz phase (CUDA)"
                } else {
                    "Linear EVM"
                };
                egui::ComboBox::from_id_salt("live_motion_method")
                    .width(ui.available_width())
                    .selected_text(label)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut chosen, "linear".into(), "Linear EVM");
                        ui.selectable_value(&mut chosen, "riesz".into(), "Riesz phase (CUDA)");
                    });
            });
            if chosen != current {
                let mut next = app.live.settings.clone();
                next.method = chosen.clone();
                apply_live_settings(
                    app,
                    ctx,
                    next,
                    &format!("Switched motion method to {chosen}"),
                );
            }
        }

        // Gain slider
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            field_label(ui, "Added gain");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{:.0}×", app.live.settings.gain))
                        .strong()
                        .color(ACCENT_SOLID),
                );
            });
        });
        ui.spacing_mut().slider_width = ui.available_width();
        ui.add_enabled(
            !sweep_running,
            egui::Slider::new(&mut app.live.settings.gain, 0.0..=100.0)
                .show_value(false)
                .step_by(1.0),
        );

        // Low / High Hz
        ui.add_space(6.0);
        ui.columns(2, |cols| {
            field_label(&mut cols[0], "Low · Hz");
            cols[0].add_enabled(
                !sweep_running,
                egui::DragValue::new(&mut app.live.settings.low)
                    .range(0.05..=max_band_hz)
                    .speed(0.05)
                    .fixed_decimals(2)
                    .suffix(" Hz"),
            );

            field_label(&mut cols[1], "High · Hz");
            cols[1].add_enabled(
                !sweep_running,
                egui::DragValue::new(&mut app.live.settings.high)
                    .range(0.1..=max_band_hz)
                    .speed(0.05)
                    .fixed_decimals(2)
                    .suffix(" Hz"),
            );
        });

        // Advanced filter settings
        ui.add_space(8.0);
        egui::CollapsingHeader::new("Advanced filter settings")
            .default_open(false)
            .show(ui, |ui| {
                ui.add_enabled_ui(!sweep_running, |ui| {
                    ui.horizontal(|ui| {
                        field_label(ui, "Min detail size");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(format!("{} px", app.live.settings.min_detail));
                        });
                    });
                    ui.add(
                        egui::Slider::new(&mut app.live.settings.min_detail, 0..=256)
                            .show_value(false),
                    );

                    ui.horizontal(|ui| {
                        field_label(ui, "Pyramid levels");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(format!("{}", app.live.settings.levels));
                        });
                    });
                    ui.add(
                        egui::Slider::new(&mut app.live.settings.levels, 2..=6).show_value(false),
                    );

                    ui.horizontal(|ui| {
                        field_label(ui, "Butterworth order");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(format!("{}", app.live.settings.order));
                        });
                    });
                    ui.add(
                        egui::Slider::new(&mut app.live.settings.order, 1..=4).show_value(false),
                    );
                });
            });

        ui.add_space(8.0);
        let band_valid = app.live.settings.low > 0.0
            && app.live.settings.low < app.live.settings.high
            && app.live.settings.high < app.live.settings.fps as f64 / 2.0;
        if !band_valid {
            ui.label(
                RichText::new(format!(
                    "Require 0 < low < high < {:.1} Hz",
                    app.live.settings.fps as f64 / 2.0
                ))
                .size(11.5)
                .color(WARNING),
            );
            ui.add_space(4.0);
        }
        let dirty = app.live.settings != app.live.status.config;
        let apply_label = if dirty {
            "Apply settings *"
        } else {
            "Apply settings"
        };
        ui.columns(2, |cols| {
            if primary_button(&mut cols[0], apply_label, !locked && band_valid).clicked() {
                let next = app.live.settings.clone();
                apply_live_settings(app, ctx, next, "Updated in UI");
            }
            if secondary_button(&mut cols[1], "Reset", !locked).clicked() {
                app.live.busy = true;
                app.spawn_bg(ctx, |api, tx| {
                    let _ = tx.send(AppEvent::ActionStatus {
                        res: api.reset_settings(),
                        bump_stream: false,
                        toast: Some("Reset processing settings to defaults.".into()),
                    });
                });
            }
        });

        ui.add_space(6.0);
        let hint = if app.live.settings.mode == "color" {
            if app.live.settings.method == "pulse" {
                "Causal POS/CHROM pulse-guided chromatic magnification. Draw a Target ROI on skin for best extraction."
            } else {
                "Eulerian color magnification. Allow a few seconds for the causal filter to settle."
            }
        } else {
            "Laplacian / Riesz motion magnification. Allow a few seconds for the causal filter to settle."
        };
        muted_note(ui, hint);

        // AI & Settings Audit Log
        if !app.live.status.change_log.is_empty() {
            ui.add_space(8.0);
            egui::CollapsingHeader::new(format!(
                "AI & settings log ({})",
                app.live.status.change_log.len()
            ))
            .default_open(false)
            .show(ui, |ui| {
                well_frame().show(ui, |ui| {
                    for entry in app.live.status.change_log.iter().rev().take(8) {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "[{} · r{}]",
                                    entry.actor.to_uppercase(),
                                    entry.revision
                                ))
                                .size(11.0)
                                .strong()
                                .color(ACCENT),
                            );
                            ui.label(
                                RichText::new(if entry.reason.is_empty() {
                                    "Settings changed"
                                } else {
                                    &entry.reason
                                })
                                .size(11.0)
                                .color(TEXT_SECONDARY),
                            );
                        });
                    }
                });
            });
        }
    });
}

fn apply_live_settings(app: &mut VideoMagApp, ctx: &Context, next: LiveConfig, reason: &str) {
    app.live.busy = true;
    let payload = SettingsPayload::from_config(&next, reason);
    app.spawn_bg(ctx, move |api, tx| {
        let _ = tx.send(AppEvent::ActionStatus {
            res: api.apply_settings(&payload),
            bump_stream: false,
            toast: None,
        });
    });
}

fn render_action_toolbar(app: &mut VideoMagApp, ctx: &Context, ui: &mut Ui) {
    card_frame()
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                // Live ROI Brush selector
                field_label(ui, "Live ROI:");
                well_frame().inner_margin(Margin::same(3)).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        if segmented_option(
                            ui,
                            "Target",
                            app.live.brush == RoiBrush::Target,
                            true,
                            Some(BG_SELECTED),
                        )
                        .clicked()
                        {
                            app.live.brush = RoiBrush::Target;
                        }
                        if segmented_option(
                            ui,
                            "Reference",
                            app.live.brush == RoiBrush::Reference,
                            true,
                            Some(Color32::from_rgb(107, 78, 43)),
                        )
                        .clicked()
                        {
                            app.live.brush = RoiBrush::Reference;
                        }
                        if segmented_option(
                            ui,
                            "Mark White Strip",
                            app.live.brush == RoiBrush::WhiteMarker,
                            true,
                            Some(Color32::from_rgb(38, 102, 118)),
                        )
                        .on_hover_text("Draw a small box over the rotating white/black paper strip to measure live optical RPM.")
                        .clicked()
                        {
                            app.live.brush = RoiBrush::WhiteMarker;
                        }
                    });
                });

                if (app.live.status.rois.target.is_some()
                    || app.live.status.rois.reference.is_some()
                    || app.live.status.rois.white_marker.is_some())
                    && secondary_button(ui, "Clear ROIs", !app.live.busy).clicked()
                {
                    app.live.busy = true;
                    let payload = RoiUpdatePayload {
                        target: None,
                        reference: None,
                        white_marker: None,
                        clear_target: true,
                        clear_reference: true,
                        clear_white_marker: true,
                    };
                    app.spawn_bg(ctx, move |api, tx| {
                        let _ = tx.send(AppEvent::ActionStatus {
                            res: api.update_rois(&payload),
                            bump_stream: false,
                            toast: Some("Cleared live ROIs.".into()),
                        });
                    });
                }

                // Turbo Mode (NVIDIA CUDA + Riesz Phase + 60 FPS target)
                let turbo_active = app.live.settings.device == "cuda"
                    && app.live.settings.mode == "motion"
                    && app.live.settings.method == "riesz";
                let turbo_lbl = if turbo_active {
                    "Turbo Mode (CUDA ON)"
                } else {
                    "Turbo Mode (CUDA)"
                };
                if segmented_option(
                    ui,
                    turbo_lbl,
                    turbo_active,
                    !app.live.busy,
                    Some(SUCCESS_BG),
                )
                .on_hover_text(
                    "One-click CUDA GPU acceleration (NVIDIA CUDA + Riesz Phase Motion + 60 FPS when idle) for fast live magnification & optical RPM.",
                )
                .clicked()
                {
                    let mut next = app.live.settings.clone();
                    if turbo_active {
                        next.device = "auto".into();
                        next.method = "linear".into();
                        if app.live.status.state == "idle" {
                            next.fps = 30;
                            next.low = 0.7;
                            next.high = 3.0;
                        }
                        app.live.settings = next.clone();
                        apply_live_settings(app, ctx, next, "Disabled Turbo Mode");
                    } else {
                        next.device = "cuda".into();
                        next.mode = "motion".into();
                        next.method = "riesz".into();
                        if app.live.status.state == "idle" {
                            next.fps = 60;
                            next.low = 1.0;
                            next.high = 25.0;
                            if app.live.source == "phone" {
                                let cam = effective_camera(&app.live.cameras, &app.live.camera_id);
                                if !camera_size_supports_60(cam, &app.live.camera_size) {
                                    app.live.camera_size = "1920x1080".into();
                                }
                            }
                        }
                        next.gain = next.gain.max(12.0);
                        app.live.settings = next.clone();
                        apply_live_settings(app, ctx, next, "Enabled Turbo Mode (CUDA + Riesz)");
                    }
                }

                ui.separator();
                if secondary_button(ui, "⛶ Split Fullscreen", true).clicked() {
                    app.live.fullscreen = LiveFullscreen::Split;
                }

                // Right-aligned Recording & Post-Recording Flow Controls
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let rec_active = app.live.status.recording;
                    let rec_enabled =
                        !app.live.busy && (rec_active || app.live.status.state == "running");
                    let rec_btn_label = if rec_active {
                        "■ Stop Recording"
                    } else {
                        "● Record"
                    };
                    if danger_button(ui, rec_btn_label, rec_active, rec_enabled).clicked() {
                        app.live.busy = true;
                        if rec_active {
                            app.spawn_bg(ctx, |api, tx| {
                                let _ = tx.send(AppEvent::RecordingStopped(api.stop_recording()));
                            });
                        } else {
                            app.live.last_recording = None;
                            let mode = app.live.recording_mode.clone();
                            app.spawn_bg(ctx, move |api, tx| {
                                let _ = tx.send(AppEvent::ActionStatus {
                                    res: api.start_recording(&mode),
                                    bump_stream: false,
                                    toast: Some("Recording started.".into()),
                                });
                            });
                        }
                    }

                    ui.add_enabled_ui(!app.live.status.recording && !app.live.busy, |ui| {
                        let rec_lbl = if app.live.recording_mode == "side_by_side" {
                            "Side-by-side backup"
                        } else {
                            "Original + timestamps"
                        };
                        egui::ComboBox::from_id_salt("rec_mode_combo")
                            .width(164.0)
                            .selected_text(rec_lbl)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut app.live.recording_mode,
                                    "original".into(),
                                    "Original + timestamps",
                                );
                                ui.selectable_value(
                                    &mut app.live.recording_mode,
                                    "side_by_side".into(),
                                    "Side-by-side backup",
                                );
                            });
                    });

                    // Post-recording actions
                    if let Some(rec) = app.live.last_recording.clone() {
                        let short = &rec.id[..8.min(rec.id.len())];
                        if primary_button(ui, "📊 Vibration Analysis ->", !app.analysis.running)
                            .on_hover_text("Send this recording straight to Vibration Analysis (and then ML Analysis)")
                            .clicked()
                        {
                            let target_roi = app
                                .live
                                .status
                                .rois
                                .target
                                .unwrap_or([0.2, 0.2, 0.6, 0.6]);
                            let ref_roi = app.live.status.rois.reference;
                            app.analysis.source_mode = AnalysisSourceMode::Recording;
                            app.analysis.selected_recording = rec.id.clone();
                            app.analysis.preview_key.clear();
                            app.analysis.preview_texture = None;
                            app.analysis.target_roi = Some(target_roi);
                            app.analysis.ref_roi = ref_roi;
                            app.tab = WorkspaceTab::Analysis;
                            app.refresh_analysis_and_recordings(ctx);

                            // Auto-run vibration analysis immediately so results appear right away
                            let payload = AnalysisRunPayload {
                                source_type: "recording".into(),
                                source_id: rec.id.clone(),
                                target_roi,
                                reference_roi: ref_roi,
                                capture_fps: None,
                                rpm: None,
                                part: if app.analysis.part.trim().is_empty() {
                                    "Motor".into()
                                } else {
                                    app.analysis.part.trim().to_string()
                                },
                                label: format!("Live {short}"),
                                start_s: None,
                                end_s: None,
                            };
                            app.analysis.running = true;
                            app.spawn_bg(ctx, move |api, tx| {
                                let _ = tx.send(AppEvent::AnalysisRunDone(api.run_analysis(&payload)));
                            });
                        }
                        if secondary_button(ui, "Save MP4…", true).clicked() {
                            app.trigger_save_download(
                                format!("/api/recording/{}", rec.id),
                                format!("video-mag-{short}.mp4"),
                                ctx,
                            );
                        }
                        if rec.has_timestamps
                            && secondary_button(ui, "Save CSV…", true).clicked()
                        {
                            app.trigger_save_download(
                                format!("/api/recording/{}/timestamps", rec.id),
                                format!("video-mag-{short}-timestamps.csv"),
                                ctx,
                            );
                        }
                        if rec.dropped > 0
                            || (rec.fps > 0.0
                                && rec.elapsed > 0.0
                                && (rec.frames as f64 / rec.fps) < rec.elapsed * 0.9)
                        {
                            pill_badge(
                                ui,
                                "Frames dropped",
                                WARNING,
                                WARNING_BG,
                                WARNING_BORDER,
                            );
                        }
                    }
                });
            });
        });
}

fn render_dual_viewports(app: &mut VideoMagApp, ctx: &Context, ui: &mut Ui) {
    let aspect = parse_aspect(
        if app.live.source == "demo" {
            "16x9"
        } else {
            &app.live.camera_size
        },
        app.live.original_stream.frame_size(),
    );
    let avail_w = ui.available_width();
    let col_w = ((avail_w - 14.0) * 0.5).max(240.0);
    let inner_w = (col_w - 22.0).max(200.0);
    let frame_h = (inner_w / aspect).clamp(200.0, 440.0);

    ui.columns(2, |cols| {
        render_single_live_card(
            &mut cols[0],
            ctx,
            "Original",
            "DRAG TO SET ROI",
            true,
            frame_h,
            aspect,
            app,
        );
        render_single_live_card(
            &mut cols[1],
            ctx,
            "Amplified",
            &format!(
                "{} · {:.1}–{:.1} HZ",
                app.live.settings.mode.to_uppercase(),
                app.live.settings.low,
                app.live.settings.high
            ),
            false,
            frame_h,
            aspect,
            app,
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn render_single_live_card(
    ui: &mut Ui,
    ctx: &Context,
    title: &str,
    subtitle: &str,
    is_original: bool,
    viewport_h: f32,
    fallback_aspect: f32,
    app: &mut VideoMagApp,
) {
    card_frame().inner_margin(Margin::same(10)).show(ui, |ui| {
        ui.horizontal(|ui| {
            section_title(ui, title);
            ui.add_space(6.0);
            ui.label(RichText::new(subtitle).size(10.5).color(TEXT_MUTED));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add(
                        egui::Button::new(RichText::new("⛶").size(13.0).color(TEXT_SECONDARY))
                            .frame(false),
                    )
                    .on_hover_text(format!("Fullscreen {title}"))
                    .clicked()
                {
                    app.live.fullscreen = if is_original {
                        LiveFullscreen::Original
                    } else {
                        LiveFullscreen::Amplified
                    };
                }
            });
        });
        ui.add_space(6.0);

        let w = ui.available_width().max(160.0);
        let sense = if is_original {
            Sense::click_and_drag()
        } else {
            Sense::hover()
        };
        let (outer_rect, response) = ui.allocate_exact_size(Vec2::new(w, viewport_h), sense);
        let painter = ui.painter_at(outer_rect);
        painter.rect_filled(outer_rect, CornerRadius::same(8), Color32::from_rgb(8, 11, 17));

        let tex_info = if is_original {
            app.live
                .original_stream
                .texture(ctx, "live_original_tex")
                .map(|t| (t.id(), t.size()))
        } else {
            app.live
                .amplified_stream
                .texture(ctx, "live_amplified_tex")
                .map(|t| (t.id(), t.size()))
        };

        if let Some((tex_id, size)) = tex_info {
            let aspect = if size[1] > 0 {
                size[0] as f32 / size[1] as f32
            } else {
                fallback_aspect
            };
            let img_rect = fit_aspect_rect(outer_rect, aspect);
            painter.image(
                tex_id,
                img_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );

            // Interactive ROI drawing & overlay on Original viewport
            if is_original && app.live.status.frames > 0 {
                if response.hovered() {
                    ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
                }
                handle_live_roi_interaction(app, ctx, &response, img_rect);
                draw_roi_overlays(
                    &painter,
                    img_rect,
                    app.live.status.rois.target,
                    app.live.status.rois.reference,
                    draft_box_from_drag(app.live.drag_start, app.live.drag_current),
                    app.live.brush,
                );
                if let Some(wm) = app.live.status.rois.white_marker {
                    draw_white_marker_box(&painter, img_rect, wm, false);
                }
            }
        } else {
            let msg = if app.live.status.state == "starting" {
                "Opening camera…"
            } else if app.live.status.state == "running" {
                "Waiting for frames…"
            } else {
                "Ready for capture"
            };
            painter.text(
                outer_rect.center() - Vec2::new(0.0, 10.0),
                Align2::CENTER_CENTER,
                "◎",
                FontId::proportional(28.0),
                BORDER_STRONG,
            );
            painter.text(
                outer_rect.center() + Vec2::new(0.0, 16.0),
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
    });
}

fn handle_live_roi_interaction(
    app: &mut VideoMagApp,
    ctx: &Context,
    response: &egui::Response,
    img_rect: Rect,
) {
    if response.drag_started() {
        if let Some(pos) = response.interact_pointer_pos() {
            if img_rect.contains(pos) {
                let norm = to_norm(pos, img_rect);
                app.live.drag_start = Some(norm);
                app.live.drag_current = Some(norm);
            }
        }
    }
    if response.dragged() && app.live.drag_start.is_some() {
        if let Some(pos) = response.interact_pointer_pos() {
            app.live.drag_current = Some(to_norm(pos, img_rect));
        }
    }
    if response.drag_stopped() {
        if let Some(box_roi) = draft_box_from_drag(app.live.drag_start, app.live.drag_current) {
            if box_roi[2] >= 0.025 && box_roi[3] >= 0.025 {
                let rounded = [
                    (box_roi[0] * 10000.0).round() / 10000.0,
                    (box_roi[1] * 10000.0).round() / 10000.0,
                    (box_roi[2] * 10000.0).round() / 10000.0,
                    (box_roi[3] * 10000.0).round() / 10000.0,
                ];
                let payload = match app.live.brush {
                    RoiBrush::Target => RoiUpdatePayload {
                        target: Some(rounded),
                        reference: None,
                        white_marker: None,
                        clear_target: false,
                        clear_reference: false,
                        clear_white_marker: false,
                    },
                    RoiBrush::Reference => RoiUpdatePayload {
                        target: None,
                        reference: Some(rounded),
                        white_marker: None,
                        clear_target: false,
                        clear_reference: false,
                        clear_white_marker: false,
                    },
                    RoiBrush::WhiteMarker => RoiUpdatePayload {
                        target: None,
                        reference: None,
                        white_marker: Some(rounded),
                        clear_target: false,
                        clear_reference: false,
                        clear_white_marker: false,
                    },
                };
                app.live.busy = true;
                app.spawn_bg(ctx, move |api, tx| {
                    let _ = tx.send(AppEvent::ActionStatus {
                        res: api.update_rois(&payload),
                        bump_stream: false,
                        toast: None,
                    });
                });
            }
        }
        app.live.drag_start = None;
        app.live.drag_current = None;
    }
}

pub fn render_fullscreen(app: &mut VideoMagApp, ctx: &Context) {
    let mode = app.live.fullscreen;
    egui::CentralPanel::default()
        .frame(Frame::new().fill(Color32::from_rgb(6, 9, 14)).inner_margin(Margin::same(10)))
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                let title = match mode {
                    LiveFullscreen::Original => "Fullscreen · Original Live Feed",
                    LiveFullscreen::Amplified => "Fullscreen · Amplified Live Feed",
                    LiveFullscreen::Split => "Fullscreen · Original vs. Amplified",
                    LiveFullscreen::None => "",
                };
                section_title(ui, title);
                ui.add_space(10.0);
                pill_badge(
                    ui,
                    &format!("{:.1} FPS · {}×", app.live.status.fps, app.live.settings.gain),
                    ACCENT_SOLID,
                    BG_SELECTED,
                    ACCENT,
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if secondary_button(ui, "× Exit Fullscreen (Esc)", true).clicked() {
                        app.live.fullscreen = LiveFullscreen::None;
                    }
                });
            });
            ui.add_space(8.0);

            let avail = ui.available_size();
            let aspect = parse_aspect(
                if app.live.source == "demo" {
                    "16x9"
                } else {
                    &app.live.camera_size
                },
                app.live.original_stream.frame_size(),
            );

            match mode {
                LiveFullscreen::Original => {
                    render_fullscreen_surface(ui, ctx, true, avail, aspect, app);
                }
                LiveFullscreen::Amplified => {
                    render_fullscreen_surface(ui, ctx, false, avail, aspect, app);
                }
                LiveFullscreen::Split => {
                    ui.columns(2, |cols| {
                        let half = Vec2::new(cols[0].available_width(), avail.y);
                        render_fullscreen_surface(&mut cols[0], ctx, true, half, aspect, app);
                        render_fullscreen_surface(&mut cols[1], ctx, false, half, aspect, app);
                    });
                }
                LiveFullscreen::None => {}
            }
        });
}

fn render_fullscreen_surface(
    ui: &mut Ui,
    ctx: &Context,
    is_original: bool,
    size: Vec2,
    fallback_aspect: f32,
    app: &mut VideoMagApp,
) {
    let (rect, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::same(6), Color32::BLACK);

    let tex_info = if is_original {
        app.live
            .original_stream
            .texture(ctx, "live_original_tex")
            .map(|t| (t.id(), t.size()))
    } else {
        app.live
            .amplified_stream
            .texture(ctx, "live_amplified_tex")
            .map(|t| (t.id(), t.size()))
    };

    if let Some((tex_id, tsize)) = tex_info {
        let aspect = if tsize[1] > 0 {
            tsize[0] as f32 / tsize[1] as f32
        } else {
            fallback_aspect
        };
        let img_rect = fit_aspect_rect(rect, aspect);
        painter.image(
            tex_id,
            img_rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
        if is_original && app.live.status.frames > 0 {
            handle_live_roi_interaction(app, ctx, &response, img_rect);
            draw_roi_overlays(
                &painter,
                img_rect,
                app.live.status.rois.target,
                app.live.status.rois.reference,
                draft_box_from_drag(app.live.drag_start, app.live.drag_current),
                app.live.brush,
            );
        }
    }
}

fn render_metrics_ribbon(app: &VideoMagApp, ui: &mut Ui) {
    let dev = if app.live.status.device.is_empty() {
        "CPU".to_string()
    } else {
        app.live.status.device.to_uppercase()
    };
    let size_label = if app.live.source == "demo" {
        "640×360".to_string()
    } else {
        app.live.camera_size.replace('x', "×")
    };
    ui.columns(4, |cols| {
        kpi_card(
            &mut cols[0],
            "Processing rate",
            &format!("{:.1}", app.live.status.fps),
            "FPS",
        );
        kpi_card(&mut cols[1], "Compute device", &dev, "");
        kpi_card(
            &mut cols[2],
            "EVM / Preview",
            &format!(
                "{:.1} / {:.1}",
                app.live.status.processing_ms, app.live.status.preview_ms
            ),
            "ms",
        );
        kpi_card(&mut cols[3], "Processing size", &size_label, "");
    });
}

fn render_live_pulse_banner(ui: &mut Ui, pulse: &LivePulseStatus) {
    let (pill_text, fg, bg, border) = match pulse.status.as_str() {
        "good" => ("Clear chromatic signal", SUCCESS, SUCCESS_BG, SUCCESS_BORDER),
        "weak" => ("Weak signal", WARNING, WARNING_BG, WARNING_BORDER),
        "unreliable" => (
            "Unreliable — suppressed",
            DANGER,
            DANGER_BG,
            DANGER_BORDER,
        ),
        _ => ("Warming up", ACCENT_SOLID, BG_SELECTED, ACCENT),
    };

    card_frame()
        .fill(if matches!(pulse.status.as_str(), "weak" | "unreliable") {
            Color32::from_rgb(36, 26, 24)
        } else {
            BG_CARD
        })
        .stroke(Stroke::new(1.0, border))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                section_title(ui, "Live pulse-guided color");
                pill_badge(ui, pill_text, fg, bg, border);
            });
            ui.add_space(2.0);
            let bpm_part = match (pulse.estimated_bpm, pulse.peak_hz) {
                (Some(bpm), Some(hz)) => format!(" · est. {bpm:.1} BPM ({hz:.2} Hz)"),
                (Some(bpm), None) => format!(" · est. {bpm:.1} BPM"),
                _ => String::new(),
            };
            let meta = format!(
                "{} · quality {}% · eff. gain {:.1}×{}",
                pulse
                    .chosen_method
                    .as_deref()
                    .unwrap_or("auto")
                    .to_uppercase(),
                (pulse.quality * 100.0).round() as i64,
                pulse.effective_gain,
                bpm_part
            );
            muted_note(ui, &meta);
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                let items = [
                    ("SNR", format!("{}%", (pulse.scores.snr * 100.0).round() as i64)),
                    (
                        "Coherence",
                        format!("{}%", (pulse.scores.coherence * 100.0).round() as i64),
                    ),
                    (
                        "Chromatic purity",
                        format!("{}%", (pulse.scores.chrom_purity * 100.0).round() as i64),
                    ),
                    (
                        "Motion stability",
                        format!("{}%", (pulse.scores.motion_stability * 100.0).round() as i64),
                    ),
                    (
                        "Region",
                        if pulse.used_roi {
                            "Target ROI".into()
                        } else {
                            "Auto skin fallback".into()
                        },
                    ),
                ];
                for (k, v) in items {
                    ui.label(RichText::new(format!("{k}:")).size(11.5).color(TEXT_MUTED));
                    ui.label(RichText::new(v).size(11.5).strong().color(TEXT_PRIMARY));
                    ui.add_space(8.0);
                }
            });
            if !pulse.warnings.is_empty() {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(pulse.warnings.join(" "))
                        .size(11.5)
                        .color(WARNING),
                );
            }
        });
}

fn render_sweep_panel(app: &mut VideoMagApp, ctx: &Context, ui: &mut Ui) {
    let sweep = app.live.status.sweep.clone();
    let sweep_running = sweep
        .as_ref()
        .map(|s| s.state == "running")
        .unwrap_or(false);
    let max_band_hz = (app.live.settings.fps as f64 / 2.0 - 0.1).max(0.2);

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        section_eyebrow(ui, "METHOD A · LIVE FREQUENCY PROFILING");
        ui.add_space(2.0);
        card_header(ui, "Live band sweep", |ui| {
            if !sweep_running {
                let sweep_band_ok = app.live.sweep.low_hz > 0.0
                    && app.live.sweep.low_hz < app.live.sweep.high_hz
                    && app.live.sweep.high_hz < app.live.settings.fps as f64 / 2.0;
                let can_sweep = !app.live.busy
                    && app.live.status.state == "running"
                    && app.live.status.rois.target.is_some()
                    && sweep_band_ok;
                if primary_button(ui, "▶ Run band sweep", can_sweep).clicked() {
                    app.live.busy = true;
                    let payload = SweepStartPayload {
                        low_hz: app.live.sweep.low_hz,
                        high_hz: app.live.sweep.high_hz,
                        step_hz: app.live.sweep.step_hz,
                        settle_s: app.live.sweep.settle_s,
                        measure_s: app.live.sweep.measure_s,
                        gain: app.live.sweep.gain,
                        expected_revision: Some(app.live.status.revision),
                        actor: "user".into(),
                    };
                    app.spawn_bg(ctx, move |api, tx| {
                        let _ = tx.send(AppEvent::ActionStatus {
                            res: api.start_sweep(&payload),
                            bump_stream: false,
                            toast: Some("Band sweep started.".into()),
                        });
                    });
                }
            } else if danger_button(ui, "■ Stop sweep", true, !app.live.busy).clicked() {
                app.live.busy = true;
                app.spawn_bg(ctx, |api, tx| {
                    let _ = tx.send(AppEvent::ActionStatus {
                        res: api.stop_sweep(),
                        bump_stream: false,
                        toast: Some("Band sweep stopped.".into()),
                    });
                });
            }
        });
        ui.add_space(2.0);
        let sub = if sweep_running {
            if let Some(ref s) = sweep {
                if let Some(ref b) = s.current_band {
                    format!(
                        "Band {}/{}: {:.1}–{:.1} Hz ({}) · {:.0}%",
                        s.completed_bands + 1,
                        s.total_bands,
                        b.low_hz,
                        b.high_hz,
                        s.phase,
                        s.progress_pct
                    )
                } else {
                    format!("Running… {:.0}%", s.progress_pct)
                }
            } else {
                String::new()
            }
        } else if let Some(peak) = sweep.as_ref().and_then(|s| s.peak_band.as_ref()) {
            format!(
                "Peak band: {:.1}–{:.1} Hz (~{:.0} RPM) · status: {}",
                peak.low_hz,
                peak.high_hz,
                peak.rpm_equiv,
                sweep.as_ref().map(|s| s.state.as_str()).unwrap_or("idle")
            )
        } else {
            "Draw a Target ROI on the Original preview, then sweep across bands while keeping speed steady.".into()
        };
        muted_note(ui, &sub);

        if let Some(ref err) = sweep.as_ref().and_then(|s| s.error.clone()) {
            if !err.is_empty() {
                ui.add_space(6.0);
                banner_box(ui, err, WARNING, WARNING_BG, WARNING_BORDER, false);
            }
        }

        ui.add_space(8.0);
        ui.columns(6, |cols| {
            cols[0].add_enabled_ui(!sweep_running, |ui| {
                field_label(ui, "Start Hz");
                ui.add(
                    egui::DragValue::new(&mut app.live.sweep.low_hz)
                        .range(0.2..=max_band_hz)
                        .speed(0.1)
                        .fixed_decimals(1),
                );
            });
            cols[1].add_enabled_ui(!sweep_running, |ui| {
                field_label(ui, "End Hz");
                ui.add(
                    egui::DragValue::new(&mut app.live.sweep.high_hz)
                        .range(0.5..=max_band_hz)
                        .speed(0.1)
                        .fixed_decimals(1),
                );
            });
            cols[2].add_enabled_ui(!sweep_running, |ui| {
                field_label(ui, "Step Hz");
                ui.add(
                    egui::DragValue::new(&mut app.live.sweep.step_hz)
                        .range(0.5..=5.0)
                        .speed(0.1)
                        .fixed_decimals(1),
                );
            });
            cols[3].add_enabled_ui(!sweep_running, |ui| {
                field_label(ui, "Settle s");
                ui.add(
                    egui::DragValue::new(&mut app.live.sweep.settle_s)
                        .range(0.5..=8.0)
                        .speed(0.1)
                        .fixed_decimals(1),
                );
            });
            cols[4].add_enabled_ui(!sweep_running, |ui| {
                field_label(ui, "Measure s");
                ui.add(
                    egui::DragValue::new(&mut app.live.sweep.measure_s)
                        .range(0.5..=5.0)
                        .speed(0.1)
                        .fixed_decimals(1),
                );
            });
            cols[5].add_enabled_ui(!sweep_running, |ui| {
                field_label(ui, "Gain");
                ui.add(
                    egui::DragValue::new(&mut app.live.sweep.gain)
                        .range(1.0..=40.0)
                        .speed(0.5)
                        .fixed_decimals(0),
                );
            });
        });

        if sweep_running {
            if let Some(ref s) = sweep {
                ui.add_space(6.0);
                ui.add(
                    egui::ProgressBar::new((s.progress_pct as f32 / 100.0).clamp(0.0, 1.0))
                        .show_percentage()
                        .fill(SUCCESS),
                );
            }
        }

        ui.add_space(8.0);
        let results = sweep.as_ref().map(|s| s.results.as_slice()).unwrap_or(&[]);
        let peak = sweep.as_ref().and_then(|s| s.peak_band.as_ref());
        let current = sweep.as_ref().and_then(|s| s.current_band.as_ref());
        band_sweep_chart(ui, results, peak, current);
    });
}

// Shared ROI overlay helpers (also reused by Vibration Analysis)
pub fn to_norm(pos: Pos2, rect: Rect) -> [f64; 2] {
    [
        ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0) as f64,
        ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0) as f64,
    ]
}

pub fn draft_box_from_drag(start: Option<[f64; 2]>, cur: Option<[f64; 2]>) -> Option<[f64; 4]> {
    let (a, b) = (start?, cur?);
    Some([
        a[0].min(b[0]),
        a[1].min(b[1]),
        (b[0] - a[0]).abs(),
        (b[1] - a[1]).abs(),
    ])
}

pub fn draw_roi_overlays(
    painter: &egui::Painter,
    img_rect: Rect,
    target: Option<[f64; 4]>,
    reference: Option<[f64; 4]>,
    draft: Option<[f64; 4]>,
    draft_brush: RoiBrush,
) {
    let draw_box = |box_roi: [f64; 4], color: Color32, tag: Option<&str>, dashed: bool| {
        let r = Rect::from_min_size(
            Pos2::new(
                img_rect.left() + box_roi[0] as f32 * img_rect.width(),
                img_rect.top() + box_roi[1] as f32 * img_rect.height(),
            ),
            Vec2::new(
                box_roi[2] as f32 * img_rect.width(),
                box_roi[3] as f32 * img_rect.height(),
            ),
        );
        let fill = Color32::from_rgba_unmultiplied(
            color.r(),
            color.g(),
            color.b(),
            if dashed { 38 } else { 28 },
        );
        painter.rect(
            r,
            CornerRadius::same(3),
            fill,
            Stroke::new(if dashed { 1.8 } else { 2.0 }, color),
            egui::StrokeKind::Inside,
        );
        if let Some(label) = tag {
            let pill = Rect::from_min_size(
                Pos2::new(r.left() + 4.0, r.top() + 4.0),
                Vec2::new(label.len() as f32 * 6.8 + 10.0, 17.0),
            );
            painter.rect_filled(pill, CornerRadius::same(4), color);
            painter.text(
                pill.center(),
                Align2::CENTER_CENTER,
                label,
                FontId::proportional(10.0),
                Color32::from_rgb(12, 16, 24),
            );
        }
    };

    if let Some(t) = target {
        draw_box(t, ROI_TARGET_COLOR, Some("TARGET"), false);
    }
    if let Some(r) = reference {
        draw_box(r, ROI_REF_COLOR, Some("REF"), false);
    }
    if let Some(d) = draft {
        let col = match draft_brush {
            RoiBrush::Target => ROI_TARGET_COLOR,
            RoiBrush::Reference => ROI_REF_COLOR,
            RoiBrush::WhiteMarker => Color32::from_rgb(160, 245, 255),
        };
        draw_box(d, col, None, true);
    }
}

pub fn draw_white_marker_box(
    painter: &egui::Painter,
    img_rect: Rect,
    box_roi: [f64; 4],
    dashed: bool,
) {
    let color = Color32::from_rgb(160, 245, 255);
    let r = Rect::from_min_size(
        Pos2::new(
            img_rect.left() + box_roi[0] as f32 * img_rect.width(),
            img_rect.top() + box_roi[1] as f32 * img_rect.height(),
        ),
        Vec2::new(
            box_roi[2] as f32 * img_rect.width(),
            box_roi[3] as f32 * img_rect.height(),
        ),
    );
    painter.rect(
        r,
        CornerRadius::same(3),
        Color32::from_rgba_unmultiplied(160, 245, 255, if dashed { 38 } else { 24 }),
        Stroke::new(2.0, color),
        egui::StrokeKind::Inside,
    );
    let label = "WHITE STRIP (RPM)";
    let pill = Rect::from_min_size(
        Pos2::new(r.left() + 4.0, r.top() + 4.0),
        Vec2::new(label.len() as f32 * 6.5 + 10.0, 17.0),
    );
    painter.rect_filled(pill, CornerRadius::same(4), color);
    painter.text(
        pill.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(10.0),
        Color32::from_rgb(12, 16, 24),
    );
}

fn render_live_rpm_banner(ui: &mut Ui, tach: &RpmTachReport) {
    let (pill_txt, fg, bg, border) = match tach.status.as_str() {
        "locked" => ("Optical RPM Locked", SUCCESS, SUCCESS_BG, SUCCESS_BORDER),
        "tracking" => ("Tracking White Strip", ACCENT_SOLID, BG_SELECTED, ACCENT),
        "warming_up" => ("Warming up…", WARNING, WARNING_BG, WARNING_BORDER),
        _ => ("No Rotation Signal", TEXT_SECONDARY, BG_WELL, BORDER_SUBTLE),
    };

    card_frame().stroke(Stroke::new(1.0, border)).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            section_title(ui, "Live Optical Tachometer (White Strip)");
            pill_badge(ui, pill_txt, fg, bg, border);
            if let (Some(rpm), Some(hz)) = (tach.rpm, tach.freq_hz) {
                ui.add_space(6.0);
                ui.label(
                    RichText::new(format!("{rpm:.1} RPM"))
                        .size(18.0)
                        .strong()
                        .color(SUCCESS),
                );
                ui.label(
                    RichText::new(format!(
                        "({hz:.2} Hz · conf {:.0}% · max {:.0} RPM at current FPS)",
                        tach.confidence * 100.0,
                        tach.max_detectable_rpm
                    ))
                    .size(12.0)
                    .color(TEXT_SECONDARY),
                );
            } else {
                ui.label(
                    RichText::new(format!(
                        "Spin the white/black paper strip inside the cyan box (max {:.0} RPM at current FPS).",
                        tach.max_detectable_rpm.max(900.0)
                    ))
                    .size(12.0)
                    .color(TEXT_MUTED),
                );
            }
        });
    });
}

fn parse_aspect(size_str: &str, actual: Option<[usize; 2]>) -> f32 {
    if let Some([w, h]) = actual {
        if w > 0 && h > 0 {
            return w as f32 / h as f32;
        }
    }
    if let Some((w, h)) = size_str.split_once('x') {
        if let (Ok(wf), Ok(hf)) = (w.parse::<f32>(), h.parse::<f32>()) {
            if wf > 0.0 && hf > 0.0 {
                return wf / hf;
            }
        }
    }
    16.0 / 9.0
}
