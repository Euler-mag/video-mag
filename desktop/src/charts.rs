use crate::models::*;
use crate::theme::{
    heat_color, BG_WELL, BORDER_SUBTLE, CHART_PALETTE, DANGER, SUCCESS, TEXT_MUTED, TEXT_PRIMARY,
    TEXT_SECONDARY, WARNING,
};
use egui::{
    Align2, Color32, Context, CornerRadius, FontId, Id, Pos2, Rect, RichText, Sense, Stroke, Ui,
    Vec2,
};
use egui_plot::{
    Bar, BarChart, HLine, Legend, Line, LineStyle, Plot, PlotPoints, Points, VLine,
};
use std::collections::BTreeMap;

#[derive(Clone, Default)]
struct PlotHitZones {
    pass_nr: u64,
    prev_frame: Vec<Rect>,
    curr_frame: Vec<Rect>,
}

const PLOT_HIT_ZONES_ID: &str = "videomag_interactive_plot_hit_zones";

fn roll_zones_if_needed(zones: &mut PlotHitZones, pass_nr: u64) {
    if zones.pass_nr != pass_nr {
        zones.prev_frame = std::mem::take(&mut zones.curr_frame);
        zones.pass_nr = pass_nr;
    }
}

/// Register the visible (clipped) screen rectangle of an interactive (scrollable/zoomable)
/// `egui_plot::Plot`. Intersecting with `ui.clip_rect()` ensures a plot scrolled outside a
/// `ScrollArea` viewport never leaves an invisible ghost hit zone that traps outer scrolling.
pub fn register_interactive_plot_rect(ui: &Ui, rect: Rect) {
    let visible = rect.intersect(ui.clip_rect());
    if !visible.is_positive() {
        return;
    }
    let ctx = ui.ctx();
    let pass_nr = ctx.cumulative_pass_nr();
    ctx.data_mut(|d| {
        let zones = d.get_temp_mut_or_default::<PlotHitZones>(Id::new(PLOT_HIT_ZONES_ID));
        roll_zones_if_needed(zones, pass_nr);
        zones.curr_frame.push(visible);
    });
}

/// Returns `true` when the pointer is currently positioned inside any visible interactive `Plot`
/// rendered on the previous frame (or earlier in the current frame), so outer `ScrollArea`s
/// disable scrolling and let the plot exclusively handle wheel events.
#[allow(dead_code)]
pub fn is_pointer_over_interactive_plot(ctx: &Context) -> bool {
    let pass_nr = ctx.cumulative_pass_nr();
    let pointer = ctx.input(|i| i.pointer.hover_pos());
    ctx.data_mut(|d| {
        let zones = d.get_temp_mut_or_default::<PlotHitZones>(Id::new(PLOT_HIT_ZONES_ID));
        roll_zones_if_needed(zones, pass_nr);
        match pointer {
            Some(pos) => {
                zones.prev_frame.iter().any(|r| r.contains(pos))
                    || zones.curr_frame.iter().any(|r| r.contains(pos))
            }
            None => false,
        }
    })
}

/// Clear cached interactive plot hit rectangles (e.g. when switching workspace tabs).
pub fn clear_interactive_plot_zones(ctx: &Context) {
    ctx.data_mut(|d| {
        d.remove_temp::<PlotHitZones>(Id::new(PLOT_HIT_ZONES_ID));
    });
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        let trimmed: String = prefix.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{trimmed}…")
    } else {
        prefix
    }
}

fn empty_chart_box(ui: &mut Ui, height: f32, message: &str) {
    let width = ui.available_width().max(1.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    ui.painter().rect(
        rect,
        CornerRadius::same(8),
        BG_WELL,
        Stroke::new(1.0, BORDER_SUBTLE),
        egui::StrokeKind::Inside,
    );
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        message,
        FontId::proportional(12.0),
        TEXT_MUTED,
    );
}

// 1. Live Band Sweep Bar Chart (Method A)
pub fn band_sweep_chart(
    ui: &mut Ui,
    results: &[SweepBandResult],
    peak_band: Option<&SweepBandResult>,
    current_band: Option<&SweepBand>,
) {
    if results.is_empty() {
        let msg = if let Some(b) = current_band {
            format!(
                "Sweeping {:.1}–{:.1} Hz… waiting for first band score.",
                b.low_hz, b.high_hz
            )
        } else {
            "Select a Target ROI on the Original live preview and run a band sweep.".into()
        };
        empty_chart_box(ui, 190.0, &msg);
        return;
    }

    let mut normal_bars = Vec::new();
    let mut peak_bars = Vec::new();
    let mut labels: Vec<(f64, String)> = Vec::new();

    for (idx, b) in results.iter().enumerate() {
        let x = idx as f64;
        let is_peak = peak_band
            .map(|p| (p.low_hz - b.low_hz).abs() < 1e-6 && (p.high_hz - b.high_hz).abs() < 1e-6)
            .unwrap_or(false);
        let label = format!(
            "{:.1}–{:.1} Hz (~{:.0} RPM): {:.4}",
            b.low_hz, b.high_hz, b.rpm_equiv, b.score
        );
        labels.push((x, format!("{:.1}–{:.1}", b.low_hz, b.high_hz)));
        let bar = Bar::new(x, b.score).width(0.72).name(label);
        if is_peak {
            peak_bars.push(bar);
        } else {
            normal_bars.push(bar);
        }
    }

    let labels_clone = labels.clone();
    Plot::new("band_sweep_plot")
        .height(210.0)
        .include_y(0.0)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .x_axis_label("Frequency band (Hz)")
        .y_axis_label("Net motion score")
        .x_axis_formatter(move |mark, _| {
            let idx = mark.value.round() as isize;
            if (mark.value - idx as f64).abs() < 0.05 && idx >= 0 && (idx as usize) < labels_clone.len() {
                labels_clone[idx as usize].1.clone()
            } else {
                String::new()
            }
        })
        .show(ui, |plot_ui| {
            if !normal_bars.is_empty() {
                plot_ui.bar_chart(
                    BarChart::new(normal_bars)
                        .color(Color32::from_rgb(111, 143, 232))
                        .name("Bands"),
                );
            }
            if !peak_bars.is_empty() {
                plot_ui.bar_chart(
                    BarChart::new(peak_bars)
                        .color(SUCCESS)
                        .name("Peak band"),
                );
            }
        });
}

// 2. Welch / FFT Frequency Spectrum Chart
pub fn spectrum_chart(
    ui: &mut Ui,
    id: &str,
    spectrum: &SpectrumPreview,
    peaks: &[SpectralPeak],
    expected_hz: Option<f64>,
) {
    if spectrum.f.len() < 2 {
        empty_chart_box(ui, 220.0, "No spectrum data available.");
        return;
    }

    let total_pts: PlotPoints = spectrum
        .f
        .iter()
        .zip(spectrum.total.iter())
        .map(|(&f, &a)| [f, a])
        .collect();
    let ax_pts: PlotPoints = spectrum
        .f
        .iter()
        .zip(spectrum.ax.iter())
        .map(|(&f, &a)| [f, a])
        .collect();
    let ay_pts: PlotPoints = spectrum
        .f
        .iter()
        .zip(spectrum.ay.iter())
        .map(|(&f, &a)| [f, a])
        .collect();

    let max_f = spectrum.f.last().copied().unwrap_or(1.0);

    let resp = Plot::new(id)
        .height(225.0)
        .allow_drag(true)
        .allow_scroll(false)
        .allow_zoom(false)
        .allow_boxed_zoom(true)
        .include_y(0.0)
        .legend(Legend::default())
        .x_axis_label("Frequency (Hz)")
        .y_axis_label("Amplitude (px)")
        .show(ui, |plot_ui| {
            if !spectrum.ax.is_empty() {
                plot_ui.line(
                    Line::new(ax_pts)
                        .name("Horizontal (X)")
                        .color(Color32::from_rgba_unmultiplied(111, 143, 232, 110))
                        .width(1.1),
                );
            }
            if !spectrum.ay.is_empty() {
                plot_ui.line(
                    Line::new(ay_pts)
                        .name("Vertical (Y)")
                        .color(Color32::from_rgba_unmultiplied(157, 232, 186, 110))
                        .width(1.1),
                );
            }
            plot_ui.line(
                Line::new(total_pts)
                    .name("Total amplitude")
                    .color(CHART_PALETTE[0])
                    .width(2.0),
            );

            if let Some(exp) = expected_hz {
                if exp > 0.0 && exp <= max_f {
                    plot_ui.vline(
                        VLine::new(exp)
                            .name(format!("1× RPM ({:.2} Hz)", exp))
                            .color(WARNING)
                            .style(LineStyle::Dashed { length: 5.0 }),
                    );
                }
            }

            if !peaks.is_empty() {
                let top_pts: PlotPoints = peaks
                    .iter()
                    .take(3)
                    .map(|p| [p.frequency_hz, p.amp_total_px])
                    .collect();
                plot_ui.points(
                    Points::new(top_pts)
                        .name("Top peaks")
                        .color(SUCCESS)
                        .radius(4.5),
                );
            }
        });
    register_interactive_plot_rect(ui, resp.response.rect);
}

// 3. Horizontal & Vertical Displacement Trace Chart
pub fn time_trace_chart(ui: &mut Ui, id: &str, trace: &TracePreview) {
    if trace.t.len() < 2 {
        empty_chart_box(ui, 220.0, "No displacement trace available.");
        return;
    }

    let x_pts: PlotPoints = trace
        .t
        .iter()
        .zip(trace.x.iter())
        .map(|(&t, &v)| [t, v])
        .collect();
    let y_pts: PlotPoints = trace
        .t
        .iter()
        .zip(trace.y.iter())
        .map(|(&t, &v)| [t, v])
        .collect();

    let resp = Plot::new(id)
        .height(225.0)
        .allow_drag(true)
        .allow_scroll(false)
        .allow_zoom(false)
        .allow_boxed_zoom(true)
        .legend(Legend::default())
        .x_axis_label("Time (s)")
        .y_axis_label("Displacement (px)")
        .show(ui, |plot_ui| {
            plot_ui.hline(HLine::new(0.0).color(BORDER_SUBTLE).width(1.0));
            plot_ui.line(
                Line::new(x_pts)
                    .name("Horizontal (X px)")
                    .color(CHART_PALETTE[0])
                    .width(1.6),
            );
            plot_ui.line(
                Line::new(y_pts)
                    .name("Vertical (Y px)")
                    .color(CHART_PALETTE[1])
                    .width(1.6),
            );
        });
    register_interactive_plot_rect(ui, resp.response.rect);
}

// 4. In-Plane Trajectory (Orbit) Chart
pub fn trajectory_chart(ui: &mut Ui, id: &str, trajectory: &[[f64; 2]]) {
    if trajectory.len() < 2 {
        empty_chart_box(ui, 225.0, "No trajectory points available.");
        return;
    }

    let pts: PlotPoints = trajectory.iter().copied().collect();

    let resp = Plot::new(id)
        .height(225.0)
        .allow_drag(true)
        .allow_scroll(false)
        .allow_zoom(false)
        .allow_boxed_zoom(true)
        .data_aspect(1.0)
        .set_margin_fraction(Vec2::splat(0.12))
        .x_axis_label("X displacement (px)")
        .y_axis_label("Y displacement (px)")
        .show(ui, |plot_ui| {
            plot_ui.hline(HLine::new(0.0).color(BORDER_SUBTLE).width(1.0));
            plot_ui.vline(VLine::new(0.0).color(BORDER_SUBTLE).width(1.0));
            plot_ui.line(
                Line::new(pts)
                    .name("Orbit")
                    .color(CHART_PALETTE[0])
                    .width(1.5),
            );
        });
    register_interactive_plot_rect(ui, resp.response.rect);
}

// 5. RPM vs. Total RMS Report Chart (Grouped by Part)
pub fn rpm_report_chart(ui: &mut Ui, runs: &[AnalysisSummary]) {
    let mut by_part: BTreeMap<String, Vec<(f64, f64)>> = BTreeMap::new();
    for r in runs {
        if let Some(rpm) = r.rpm {
            if rpm > 0.0 {
                let part = if r.part.is_empty() {
                    "Housing".to_string()
                } else {
                    r.part.clone()
                };
                by_part
                    .entry(part)
                    .or_default()
                    .push((rpm, r.metrics.rms_total_px));
            }
        }
    }

    if by_part.is_empty() {
        empty_chart_box(
            ui,
            195.0,
            "Run analyses with an RPM tag entered to build the RPM-vs-vibration plot.",
        );
        return;
    }

    for pts in by_part.values_mut() {
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    }

    let resp = Plot::new("rpm_report_plot")
        .height(220.0)
        .allow_drag(true)
        .allow_scroll(false)
        .allow_zoom(false)
        .allow_boxed_zoom(true)
        .include_y(0.0)
        .legend(Legend::default())
        .x_axis_label("Speed (RPM)")
        .y_axis_label("Total RMS (px)")
        .show(ui, |plot_ui| {
            for (idx, (part, list)) in by_part.iter().enumerate() {
                let color = CHART_PALETTE[idx % CHART_PALETTE.len()];
                if list.len() > 1 {
                    let line_pts: PlotPoints = list.iter().map(|&(r, v)| [r, v]).collect();
                    plot_ui.line(Line::new(line_pts).name(part).color(color).width(2.0));
                }
                let scatter: PlotPoints = list.iter().map(|&(r, v)| [r, v]).collect();
                plot_ui.points(Points::new(scatter).name(part).color(color).radius(5.0));
            }
        });
    register_interactive_plot_rect(ui, resp.response.rect);
}

// 6. Autoencoder / Classifier Training Loss Curve
pub fn loss_curve_chart(ui: &mut Ui, id: &str, curve: &[LossPoint], label: &str) {
    if curve.len() < 2 {
        empty_chart_box(ui, 200.0, "No training curve available.");
        return;
    }

    let start_loss = curve.first().map(|p| p.loss).unwrap_or(0.0);
    let end_loss = curve.last().map(|p| p.loss).unwrap_or(0.0);
    ui.label(
        RichText::new(format!("Start {:.4} -> End {:.4}", start_loss, end_loss))
            .size(11.5)
            .color(SUCCESS),
    );

    let pts: PlotPoints = curve.iter().map(|p| [p.epoch as f64, p.loss]).collect();

    let resp = Plot::new(id)
        .height(195.0)
        .allow_drag(true)
        .allow_scroll(false)
        .allow_zoom(false)
        .allow_boxed_zoom(true)
        .include_y(0.0)
        .x_axis_label("Epoch")
        .y_axis_label(label)
        .show(ui, |plot_ui| {
            plot_ui.line(Line::new(pts).name(label).color(SUCCESS).width(2.0));
        });
    register_interactive_plot_rect(ui, resp.response.rect);
}

// 7. Anomaly Score Timeline Chart
pub fn anomaly_timeline_chart(ui: &mut Ui, timeline: &[AnomalyTimelinePoint], threshold: f64) {
    if timeline.len() < 2 {
        empty_chart_box(ui, 210.0, "No anomaly timeline data available.");
        return;
    }

    let line_pts: PlotPoints = timeline.iter().map(|p| [p.time_s, p.score]).collect();
    let normal_pts: PlotPoints = timeline
        .iter()
        .filter(|p| !p.is_anomaly)
        .map(|p| [p.time_s, p.score])
        .collect();
    let anom_pts: PlotPoints = timeline
        .iter()
        .filter(|p| p.is_anomaly)
        .map(|p| [p.time_s, p.score])
        .collect();

    let resp = Plot::new("anomaly_timeline_plot")
        .height(215.0)
        .allow_drag(true)
        .allow_scroll(false)
        .allow_zoom(false)
        .allow_boxed_zoom(true)
        .include_y(0.0)
        .include_y(threshold * 1.2)
        .legend(Legend::default())
        .x_axis_label("Time (s)")
        .y_axis_label("Reconstruction MSE")
        .show(ui, |plot_ui| {
            plot_ui.hline(
                HLine::new(threshold)
                    .name(format!("Threshold ({:.3})", threshold))
                    .color(DANGER)
                    .style(LineStyle::Dashed { length: 5.0 })
                    .width(1.6),
            );
            plot_ui.line(
                Line::new(line_pts)
                    .name("Score")
                    .color(CHART_PALETTE[0])
                    .width(1.8),
            );
            plot_ui.points(Points::new(normal_pts).name("Normal").color(SUCCESS).radius(3.8));
            plot_ui.points(Points::new(anom_pts).name("Anomaly").color(DANGER).radius(4.5));
        });
    register_interactive_plot_rect(ui, resp.response.rect);
}

// 8. 2D PCA Feature-Space Scatter Plot
pub fn pca_scatter_chart(ui: &mut Ui, pca: &PcaProjection) {
    if pca.baseline.is_empty() && pca.test.is_empty() {
        empty_chart_box(ui, 210.0, "No PCA projection data.");
        return;
    }

    let ev0 = pca.explained_var_pct.first().copied().unwrap_or(0.0);
    let ev1 = pca.explained_var_pct.get(1).copied().unwrap_or(0.0);

    let base_pts: PlotPoints = pca.baseline.iter().copied().collect();
    let test_norm: PlotPoints = pca
        .test
        .iter()
        .filter(|p| !p.2)
        .map(|p| [p.0, p.1])
        .collect();
    let test_anom: PlotPoints = pca
        .test
        .iter()
        .filter(|p| p.2)
        .map(|p| [p.0, p.1])
        .collect();

    let resp = Plot::new("pca_scatter_plot")
        .height(215.0)
        .allow_drag(true)
        .allow_scroll(false)
        .allow_zoom(false)
        .allow_boxed_zoom(true)
        .legend(Legend::default())
        .x_axis_label(format!("PC1 ({:.1}% var)", ev0))
        .y_axis_label(format!("PC2 ({:.1}% var)", ev1))
        .show(ui, |plot_ui| {
            plot_ui.points(
                Points::new(base_pts)
                    .name("Healthy baseline")
                    .color(Color32::from_rgb(111, 143, 232))
                    .radius(4.2),
            );
            plot_ui.points(
                Points::new(test_norm)
                    .name("Test (normal)")
                    .color(SUCCESS)
                    .radius(4.5),
            );
            plot_ui.points(
                Points::new(test_anom)
                    .name("Test (anomaly)")
                    .color(DANGER)
                    .radius(5.0),
            );
        });
    register_interactive_plot_rect(ui, resp.response.rect);
}

// 9. Horizontal Feature Ranking Bar Chart
pub fn horizontal_bar_chart(
    ui: &mut Ui,
    items: &[(String, f64)],
    unit: &str,
    accent: Color32,
) {
    if items.is_empty() {
        empty_chart_box(ui, 160.0, "No feature contribution scores available.");
        return;
    }

    let row_h = 26.0;
    let total_h = (items.len() as f32 * row_h + 12.0).max(120.0);
    let width = ui.available_width().max(120.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, total_h), Sense::hover());
    let painter = ui.painter();

    painter.rect(
        rect,
        CornerRadius::same(8),
        BG_WELL,
        Stroke::new(1.0, BORDER_SUBTLE),
        egui::StrokeKind::Inside,
    );

    let max_val = items
        .iter()
        .map(|(_, v)| *v)
        .fold(1e-6_f64, f64::max);

    let label_w = (width * 0.38).clamp(80.0, 175.0);
    let val_w = 58.0;
    let bar_left = rect.left() + label_w + 8.0;
    let bar_max_w = (rect.right() - bar_left - val_w - 10.0).max(24.0);

    for (idx, (label, val)) in items.iter().enumerate() {
        let y = rect.top() + 8.0 + idx as f32 * row_h;
        let cy = y + row_h * 0.5;

        let display_label = truncate_chars(label, 24);
        painter.text(
            Pos2::new(bar_left - 8.0, cy),
            Align2::RIGHT_CENTER,
            display_label,
            FontId::proportional(11.5),
            TEXT_PRIMARY,
        );

        let frac = (*val / max_val).clamp(0.0, 1.0) as f32;
        let bar_w = (frac * bar_max_w).max(3.0);
        let alpha = (255.0 * (1.0 - idx as f32 * 0.06).clamp(0.45, 1.0)) as u8;
        let fill = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), alpha);
        let bar_rect = Rect::from_min_size(Pos2::new(bar_left, y + 5.0), Vec2::new(bar_w, 15.0));
        painter.rect_filled(bar_rect, CornerRadius::same(4), fill);

        let val_text = if *val >= 10.0 {
            format!("{:.1}{}", val, unit)
        } else {
            format!("{:.3}{}", val, unit)
        };
        painter.text(
            Pos2::new(bar_rect.right() + 7.0, cy),
            Align2::LEFT_CENTER,
            val_text,
            FontId::proportional(11.0),
            TEXT_SECONDARY,
        );
    }
}

// 10. Confusion Matrix Heatmap Grid
pub fn confusion_matrix_chart(ui: &mut Ui, classes: &[String], matrix: &[Vec<usize>]) {
    if classes.is_empty() || matrix.is_empty() {
        empty_chart_box(ui, 180.0, "No confusion matrix available.");
        return;
    }

    let n = classes.len();
    let max_val = matrix
        .iter()
        .flat_map(|r| r.iter())
        .copied()
        .max()
        .unwrap_or(1)
        .max(1) as f32;

    let avail_w = ui.available_width().max(180.0);
    let left_pad = 108.0_f32.min(avail_w * 0.34);
    let top_pad = 42.0;
    let max_cell = ((avail_w - left_pad - 20.0) / n as f32).max(36.0);
    let cell = (210.0 / n as f32).clamp(38.0, 68.0).min(max_cell);
    let content_w = left_pad + n as f32 * cell + 20.0;
    let total_w = content_w.max(avail_w);
    let total_h = top_pad + n as f32 * cell + 28.0;

    egui::ScrollArea::horizontal()
        .id_salt("confusion_matrix_hscroll")
        .show(ui, |ui| {
            let (rect, _) = ui.allocate_exact_size(Vec2::new(total_w, total_h), Sense::hover());
            let painter = ui.painter();

            painter.rect(
                rect,
                CornerRadius::same(8),
                BG_WELL,
                Stroke::new(1.0, BORDER_SUBTLE),
                egui::StrokeKind::Inside,
            );

            let grid_left = rect.left() + left_pad;
            let grid_top = rect.top() + top_pad;

            painter.text(
                Pos2::new(grid_left + (n as f32 * cell) * 0.5, rect.top() + 13.0),
                Align2::CENTER_CENTER,
                "Predicted class",
                FontId::proportional(11.0),
                TEXT_MUTED,
            );

            for (j, cls) in classes.iter().enumerate() {
                let short = truncate_chars(cls, 11);
                painter.text(
                    Pos2::new(grid_left + j as f32 * cell + cell * 0.5, rect.top() + 30.0),
                    Align2::CENTER_CENTER,
                    short,
                    FontId::proportional(10.5),
                    TEXT_PRIMARY,
                );
            }

            for (i, row) in matrix.iter().enumerate().take(n) {
                let short = truncate_chars(&classes[i], 14);
                painter.text(
                    Pos2::new(grid_left - 8.0, grid_top + i as f32 * cell + cell * 0.5),
                    Align2::RIGHT_CENTER,
                    short,
                    FontId::proportional(10.5),
                    TEXT_PRIMARY,
                );

                for (j, &val) in row.iter().enumerate().take(n) {
                    let frac = val as f32 / max_val;
                    let fill = if i == j {
                        let a = ((0.14 + 0.65 * frac) * 255.0) as u8;
                        Color32::from_rgba_unmultiplied(157, 232, 186, a)
                    } else {
                        let a = if val > 0 {
                            ((0.18 + 0.60 * frac) * 255.0) as u8
                        } else {
                            12
                        };
                        Color32::from_rgba_unmultiplied(255, 123, 123, a)
                    };
                    let cell_rect = Rect::from_min_size(
                        Pos2::new(
                            grid_left + j as f32 * cell + 2.5,
                            grid_top + i as f32 * cell + 2.5,
                        ),
                        Vec2::new(cell - 5.0, cell - 5.0),
                    );
                    painter.rect(
                        cell_rect,
                        CornerRadius::same(6),
                        fill,
                        Stroke::new(1.0, BORDER_SUBTLE),
                        egui::StrokeKind::Inside,
                    );
                    painter.text(
                        cell_rect.center(),
                        Align2::CENTER_CENTER,
                        val.to_string(),
                        FontId::proportional(13.5),
                        Color32::WHITE,
                    );
                }
            }

            painter.text(
                Pos2::new(grid_left - 8.0, grid_top + n as f32 * cell + 14.0),
                Align2::RIGHT_CENTER,
                "Rows = True",
                FontId::proportional(10.0),
                TEXT_MUTED,
            );
        });
}

// 11. Class Probability Timeline Chart
pub fn class_probability_chart(
    ui: &mut Ui,
    timeline: &[ClassTimelinePoint],
    classes: &[String],
) {
    if timeline.len() < 2 || classes.is_empty() {
        empty_chart_box(
            ui,
            210.0,
            "Select a target run to plot predicted class probabilities over time.",
        );
        return;
    }

    let resp = Plot::new("class_prob_timeline_plot")
        .height(215.0)
        .allow_drag(true)
        .allow_scroll(false)
        .allow_zoom(false)
        .allow_boxed_zoom(true)
        .include_y(0.0)
        .include_y(1.0)
        .legend(Legend::default())
        .x_axis_label("Time (s)")
        .y_axis_label("Probability")
        .show(ui, |plot_ui| {
            for (idx, cls) in classes.iter().enumerate() {
                let color = CHART_PALETTE[idx % CHART_PALETTE.len()];
                let pts: PlotPoints = timeline
                    .iter()
                    .map(|p| [p.time_s, p.probs.get(cls).copied().unwrap_or(0.0)])
                    .collect();
                plot_ui.line(Line::new(pts).name(cls).color(color).width(2.0));
            }
        });
    register_interactive_plot_rect(ui, resp.response.rect);
}

// 12. 2D STFT Spectrogram Heatmap + K-Means++ Regime Strip
pub fn spectrogram_chart(ui: &mut Ui, spec: &SpectrogramGrid, regimes: &RegimesInfo) {
    let nf = spec.freqs_hz.len();
    let nt = spec.times_s.len();
    if nf == 0 || nt == 0 || spec.matrix.is_empty() {
        empty_chart_box(
            ui,
            260.0,
            "Select a saved analysis run to compute its STFT spectrogram & K-Means regimes.",
        );
        return;
    }

    let max_amp = spec.max_amp_px.max(1e-6);
    let max_t = spec.times_s.last().copied().unwrap_or(1.0).max(0.5);
    let width = ui.available_width().max(180.0);
    let height = 285.0;

    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    let painter = ui.painter();

    painter.rect(
        rect,
        CornerRadius::same(8),
        BG_WELL,
        Stroke::new(1.0, BORDER_SUBTLE),
        egui::StrokeKind::Inside,
    );

    let pad_left = 52.0;
    let pad_right = 18.0;
    let pad_top = 14.0;
    let pad_bottom = 60.0;
    let plot_rect = Rect::from_min_max(
        Pos2::new(rect.left() + pad_left, rect.top() + pad_top),
        Pos2::new(rect.right() - pad_right, rect.bottom() - pad_bottom),
    );

    let cell_w = plot_rect.width() / nt as f32;
    let cell_h = plot_rect.height() / nf as f32;

    for (fi, row) in spec.matrix.iter().enumerate().take(nf) {
        let y = plot_rect.bottom() - (fi + 1) as f32 * cell_h;
        for (ti, &val) in row.iter().enumerate().take(nt) {
            let norm = (val / max_amp).clamp(0.0, 1.0).sqrt() as f32;
            let cell = Rect::from_min_size(
                Pos2::new(plot_rect.left() + ti as f32 * cell_w, y),
                Vec2::new(cell_w + 0.6, cell_h + 0.6),
            );
            painter.rect_filled(cell, CornerRadius::ZERO, heat_color(norm));
        }
    }

    painter.rect_stroke(
        plot_rect,
        CornerRadius::ZERO,
        Stroke::new(1.0, BORDER_SUBTLE),
        egui::StrokeKind::Outside,
    );

    // Frequency Y-axis ticks
    let f_min = spec.freqs_hz[0];
    let f_max = spec.freqs_hz[nf - 1];
    for frac in [0.0_f32, 0.5, 1.0] {
        let f_val = f_min + (f_max - f_min) * frac as f64;
        let y = plot_rect.bottom() - plot_rect.height() * frac;
        painter.text(
            Pos2::new(plot_rect.left() - 8.0, y),
            Align2::RIGHT_CENTER,
            format!("{:.1}", f_val),
            FontId::proportional(10.5),
            TEXT_SECONDARY,
        );
    }

    // K-Means Regime Strip directly aligned below plot_rect
    if !regimes.timeline.is_empty() {
        let strip_top = plot_rect.bottom() + 12.0;
        let strip_h = 16.0;
        painter.text(
            Pos2::new(plot_rect.left() - 8.0, strip_top + strip_h * 0.5),
            Align2::RIGHT_CENTER,
            "Regime",
            FontId::proportional(10.5),
            TEXT_SECONDARY,
        );
        let tl = &regimes.timeline;
        for (idx, item) in tl.iter().enumerate() {
            let raw_x0 = if idx == 0 {
                plot_rect.left()
            } else {
                plot_rect.left() + ((item.time_s / max_t) as f32).clamp(0.0, 1.0) * plot_rect.width()
            };
            let raw_x1 = if idx + 1 < tl.len() {
                plot_rect.left()
                    + ((tl[idx + 1].time_s / max_t) as f32).clamp(0.0, 1.0) * plot_rect.width()
            } else {
                plot_rect.right()
            };
            let min_x = raw_x0.clamp(plot_rect.left(), (plot_rect.right() - 1.0).max(plot_rect.left()));
            let max_x = raw_x1.max(min_x + 1.0).min(plot_rect.right());
            let seg = Rect::from_min_max(
                Pos2::new(min_x, strip_top),
                Pos2::new(max_x, strip_top + strip_h),
            );
            let col = CHART_PALETTE[item.regime % CHART_PALETTE.len()];
            painter.rect_filled(seg, CornerRadius::ZERO, col);
        }
    }

    // Bottom axis caption
    painter.text(
        Pos2::new(plot_rect.center().x, rect.bottom() - 12.0),
        Align2::CENTER_CENTER,
        format!(
            "Time (0 – {:.1} s) · Frequency ({:.1}–{:.1} Hz) · Max {:.4} px",
            max_t, f_min, f_max, max_amp
        ),
        FontId::proportional(10.5),
        TEXT_MUTED,
    );

    // Interactive hover tooltip showing exact (t, f, amp)
    if let Some(pointer) = response.hover_pos() {
        if plot_rect.contains(pointer) {
            let ti = (((pointer.x - plot_rect.left()) / cell_w).floor() as usize).min(nt - 1);
            let fi = (((plot_rect.bottom() - pointer.y) / cell_h).floor() as usize).min(nf - 1);
            let amp = spec
                .matrix
                .get(fi)
                .and_then(|r| r.get(ti))
                .copied()
                .unwrap_or(0.0);
            egui::show_tooltip_at_pointer(
                ui.ctx(),
                ui.layer_id(),
                egui::Id::new("spec_hover_tip"),
                |ui| {
                    ui.label(
                        RichText::new(format!(
                            "t = {:.2} s   f = {:.2} Hz   amp = {:.4} px",
                            spec.times_s[ti], spec.freqs_hz[fi], amp
                        ))
                        .size(11.5)
                        .monospace(),
                    );
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::apply_theme;

    #[test]
    fn check_ui_glyph_coverage_in_default_fonts() {
        let ctx = egui::Context::default();
        apply_theme(&ctx);
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            // Every non-ASCII glyph used across desktop/src/ plus backend arrow '→'
            let chars = [
                '·', '×', 'Δ', '–', '—', '…', '•', '→', '↻', '≈', '⏭', '⏮', '⏸', '■', '▶', '○',
                '◎', '●', '⚙', '⛶', '⬇', '🎞', '📂', '💾', '📊', '📹', '🔍',
            ];
            let mut missing = Vec::new();
            ctx.fonts(|fonts| {
                for (family_name, fid) in [
                    ("proportional", FontId::proportional(14.0)),
                    ("monospace", FontId::monospace(12.0)),
                ] {
                    for ch in chars {
                        let has = fonts.lock().fonts.font(&fid).has_glyph(ch);
                        if !has {
                            missing.push(format!("{family_name} U+{:04X} '{}'", ch as u32, ch));
                        }
                    }
                }
            });
            assert!(
                missing.is_empty(),
                "Missing glyphs in egui fonts: {:?}",
                missing
            );
        });
    }

    #[test]
    fn confusion_matrix_handles_utf8_class_names_without_panic() {
        let ctx = egui::Context::default();
        let classes = vec![
            "Motor · 1500 RPM".to_string(),
            "Bearing — Faulty".to_string(),
        ];
        let matrix = vec![vec![12, 1], vec![0, 14]];
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                confusion_matrix_chart(ui, &classes, &matrix);
            });
        });
    }

    #[test]
    fn horizontal_bar_handles_utf8_labels_without_panic() {
        let ctx = egui::Context::default();
        let items = vec![
            ("Spectral Peak 1× — Δf Harmonic".to_string(), 42.5),
            ("Normal ASCII Feature".to_string(), 10.0),
        ];
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                horizontal_bar_chart(ui, &items, "%", WARNING);
            });
        });
    }

    #[test]
    fn spectrogram_handles_regime_time_at_or_beyond_max_t_without_panic() {
        let ctx = egui::Context::default();
        let spec = SpectrogramGrid {
            freqs_hz: vec![1.0, 2.0, 3.0],
            times_s: vec![0.5, 1.0, 1.5],
            matrix: vec![
                vec![0.1, 0.2, 0.3],
                vec![0.4, 0.5, 0.6],
                vec![0.2, 0.1, 0.05],
            ],
            max_amp_px: 0.6,
        };
        let regimes = RegimesInfo {
            k: 2,
            silhouette: 0.5,
            timeline: vec![
                RegimeTimelinePoint { time_s: 0.5, regime: 0 },
                RegimeTimelinePoint { time_s: 1.49, regime: 1 },
                RegimeTimelinePoint { time_s: 1.55, regime: 0 },
            ],
            summary: vec![],
        };
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                spectrogram_chart(ui, &spec, &regimes);
            });
        });
    }

    #[test]
    fn plot_scroll_isolation_blocks_outer_scroll_only_when_pointer_inside_plot() {
        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 500.0));
        let traj: Vec<[f64; 2]> = (0..40)
            .map(|i| {
                let a = i as f64 * 0.2;
                [a.cos() * 0.5, a.sin() * 0.5]
            })
            .collect();

        let run_frame = |pointer: Pos2, wheel_y: f32| -> (f32, Option<Rect>, bool) {
            let mut events = vec![egui::Event::PointerMoved(pointer)];
            if wheel_y.abs() > 0.0 {
                events.push(egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: Vec2::new(0.0, wheel_y),
                    modifiers: egui::Modifiers::NONE,
                });
            }
            let raw = egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            };
            let mut scroll_y = 0.0_f32;
            let mut plot_rect = None;
            let mut over_plot = false;
            let _ = ctx.run(raw, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    over_plot = is_pointer_over_interactive_plot(ctx);
                    let out = egui::ScrollArea::vertical()
                        .id_salt("test_outer_scroll")
                        .auto_shrink([false, false])
                        .enable_scrolling(!over_plot)
                        .show(ui, |ui| {
                            ui.add_space(40.0);
                            trajectory_chart(ui, "test_traj_orbit", &traj);
                            ui.add_space(900.0); // Force tall scrollable content
                        });
                    scroll_y = out.state.offset.y;
                    ctx.data(|d| {
                        if let Some(zones) = d.get_temp::<PlotHitZones>(Id::new(PLOT_HIT_ZONES_ID))
                        {
                            plot_rect = zones.curr_frame.first().copied();
                        }
                    });
                });
            });
            (scroll_y, plot_rect, over_plot)
        };

        // Frame 1: Initial render to register the trajectory plot rect
        let (y1, rect, _) = run_frame(Pos2::new(10.0, 10.0), 0.0);
        let plot_rect = rect.expect("trajectory_chart should register its interactive rect");
        assert_eq!(y1, 0.0);

        // Frame 2: Hover INSIDE the trajectory plot and scroll mouse wheel -> outer ScrollArea must NOT move
        let inside = plot_rect.center();
        let (y2, _, over_inside) = run_frame(inside, -120.0);
        assert!(over_inside, "Pointer at {inside:?} should be detected inside {plot_rect:?}");
        assert!(
            y2.abs() < 1e-3,
            "Outer ScrollArea should NOT scroll when pointer is inside plot, got offset {y2}"
        );

        // Frame 3: Move pointer OUTSIDE the trajectory plot (above it) and scroll -> outer ScrollArea MUST move
        let outside = Pos2::new(plot_rect.center().x, 12.0);
        assert!(!plot_rect.contains(outside));
        let (y3, _, over_outside) = run_frame(outside, -120.0);
        assert!(!over_outside, "Pointer at {outside:?} should be outside {plot_rect:?}");
        assert!(
            y3 > 10.0,
            "Outer ScrollArea SHOULD scroll when pointer is outside plot, got offset {y3}"
        );
    }

    #[test]
    fn scrolled_offscreen_plot_does_not_block_outer_scroll() {
        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 500.0));
        let traj: Vec<[f64; 2]> = (0..40)
            .map(|i| {
                let a = i as f64 * 0.2;
                [a.cos() * 0.5, a.sin() * 0.5]
            })
            .collect();

        let run_frame = |pointer: Pos2, wheel_y: f32, scroll_to_bottom: bool| -> (f32, bool) {
            let mut events = vec![egui::Event::PointerMoved(pointer)];
            if wheel_y.abs() > 0.0 {
                events.push(egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: Vec2::new(0.0, wheel_y),
                    modifiers: egui::Modifiers::NONE,
                });
            }
            let raw = egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            };
            let mut scroll_y = 0.0_f32;
            let mut over_plot = false;
            let _ = ctx.run(raw, |ctx| {
                egui::TopBottomPanel::top("test_header")
                    .exact_height(60.0)
                    .show(ctx, |ui| {
                        ui.label("Header");
                    });
                egui::CentralPanel::default().show(ctx, |ui| {
                    over_plot = is_pointer_over_interactive_plot(ctx);
                    let mut sa = egui::ScrollArea::vertical()
                        .id_salt("test_offscreen_scroll")
                        .auto_shrink([false, false])
                        .enable_scrolling(!over_plot);
                    if scroll_to_bottom {
                        sa = sa.vertical_scroll_offset(400.0);
                    }
                    let out = sa.show(ui, |ui| {
                        trajectory_chart(ui, "test_offscreen_traj", &traj);
                        ui.add_space(1000.0);
                    });
                    scroll_y = out.state.offset.y;
                });
            });
            (scroll_y, over_plot)
        };

        // Scroll 400px down so the 225px-tall trajectory_chart is completely above the ScrollArea clip rect
        let _ = run_frame(Pos2::new(400.0, 30.0), 0.0, true);
        // Hover at y=30 (inside the top header, where the scrolled-off-screen plot would have been
        // if unclipped) and also at y=100 inside CentralPanel
        let (_, over_top) = run_frame(Pos2::new(400.0, 30.0), 0.0, false);
        assert!(
            !over_top,
            "Scrolled-off-screen plot must NOT register a hit zone over the top bar"
        );
        let (y_before, over_mid) = run_frame(Pos2::new(400.0, 100.0), 0.0, false);
        assert!(!over_mid, "Scrolled-off-screen plot must NOT block CentralPanel");
        let (y_after, _) = run_frame(Pos2::new(400.0, 100.0), 120.0, false);
        assert!(
            y_after < y_before,
            "Outer ScrollArea should still scroll back up (before={y_before}, after={y_after})"
        );
    }
}
