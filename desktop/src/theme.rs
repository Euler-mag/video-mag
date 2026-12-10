use egui::{
    epaint::Shadow, Color32, CornerRadius, FontFamily, FontId, Frame, Margin, Pos2, Rect,
    Response, RichText, Stroke, Style, TextStyle, Ui, Vec2, Visuals,
};

// Deep Obsidian Lab palette
pub const BG_APP: Color32 = Color32::from_rgb(11, 15, 23);
pub const BG_SIDEBAR: Color32 = Color32::from_rgb(15, 20, 30);
pub const BG_CARD: Color32 = Color32::from_rgb(20, 26, 38);
pub const BG_WELL: Color32 = Color32::from_rgb(13, 18, 27);
pub const BG_HOVER: Color32 = Color32::from_rgb(30, 39, 56);
pub const BG_SELECTED: Color32 = Color32::from_rgb(38, 56, 92);

pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(36, 46, 66);
pub const BORDER_STRONG: Color32 = Color32::from_rgb(56, 72, 102);

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(236, 241, 250);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(156, 170, 194);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(108, 122, 148);

pub const ACCENT: Color32 = Color32::from_rgb(134, 170, 255);
pub const ACCENT_SOLID: Color32 = Color32::from_rgb(165, 192, 255);
pub const ACCENT_TEXT_DARK: Color32 = Color32::from_rgb(16, 26, 48);

pub const SUCCESS: Color32 = Color32::from_rgb(122, 232, 176);
pub const SUCCESS_BG: Color32 = Color32::from_rgb(22, 54, 42);
pub const SUCCESS_BORDER: Color32 = Color32::from_rgb(52, 118, 88);

pub const WARNING: Color32 = Color32::from_rgb(245, 192, 132);
pub const WARNING_BG: Color32 = Color32::from_rgb(54, 38, 25);
pub const WARNING_BORDER: Color32 = Color32::from_rgb(126, 84, 52);

pub const DANGER: Color32 = Color32::from_rgb(255, 128, 128);
pub const DANGER_SOLID: Color32 = Color32::from_rgb(184, 48, 56);
pub const DANGER_BG: Color32 = Color32::from_rgb(60, 26, 30);
pub const DANGER_BORDER: Color32 = Color32::from_rgb(142, 62, 68);

pub const ROI_TARGET_COLOR: Color32 = Color32::from_rgb(120, 172, 255);
pub const ROI_REF_COLOR: Color32 = Color32::from_rgb(246, 184, 98);

pub const CHART_PALETTE: [Color32; 6] = [
    Color32::from_rgb(180, 199, 255),
    Color32::from_rgb(157, 232, 186),
    Color32::from_rgb(243, 196, 167),
    Color32::from_rgb(226, 180, 255),
    Color32::from_rgb(255, 217, 138),
    Color32::from_rgb(140, 224, 245),
];

pub fn apply_theme(ctx: &egui::Context) {
    install_fallback_fonts(ctx);
    let mut style = Style::default();
    let mut visuals = Visuals::dark();

    visuals.dark_mode = true;
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.panel_fill = BG_APP;
    visuals.window_fill = BG_CARD;
    visuals.extreme_bg_color = BG_WELL;
    visuals.faint_bg_color = Color32::from_rgb(17, 22, 32);
    visuals.code_bg_color = BG_WELL;
    visuals.warn_fg_color = WARNING;
    visuals.error_fg_color = DANGER;
    visuals.hyperlink_color = ACCENT;
    visuals.selection.bg_fill = BG_SELECTED;
    visuals.selection.stroke = Stroke::new(1.0, ACCENT);

    visuals.window_corner_radius = CornerRadius::same(10);
    visuals.window_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.window_shadow = Shadow {
        offset: [0, 8],
        blur: 20,
        spread: 0,
        color: Color32::from_black_alpha(110),
    };

    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.noninteractive.weak_bg_fill = BG_WELL;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_SECONDARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(7);

    visuals.widgets.inactive.bg_fill = Color32::from_rgb(28, 36, 52);
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(24, 31, 45);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(7);

    visuals.widgets.hovered.bg_fill = Color32::from_rgb(38, 49, 71);
    visuals.widgets.hovered.weak_bg_fill = BG_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(7);

    visuals.widgets.active.bg_fill = BG_SELECTED;
    visuals.widgets.active.weak_bg_fill = BG_SELECTED;
    visuals.widgets.active.bg_stroke = Stroke::new(1.2, ACCENT_SOLID);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    visuals.widgets.active.corner_radius = CornerRadius::same(7);

    visuals.widgets.open.bg_fill = BG_HOVER;
    visuals.widgets.open.weak_bg_fill = BG_HOVER;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, ACCENT);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.open.corner_radius = CornerRadius::same(7);

    style.visuals = visuals;

    style.spacing.item_spacing = Vec2::new(10.0, 8.0);
    style.spacing.window_margin = Margin::same(14);
    style.spacing.button_padding = Vec2::new(12.0, 7.0);
    style.spacing.interact_size = Vec2::new(40.0, 28.0);
    style.spacing.slider_width = 180.0;
    style.spacing.combo_width = 180.0;
    style.spacing.scroll.bar_width = 8.0;

    style.text_styles.insert(
        TextStyle::Heading,
        FontId::new(17.0, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Body,
        FontId::new(13.0, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Button,
        FontId::new(12.5, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Small,
        FontId::new(11.0, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Monospace,
        FontId::new(12.0, FontFamily::Monospace),
    );

    ctx.set_style(style);
}

/// Appends commonly available Linux system symbol/sans fonts as fallbacks so Unicode arrows
/// (such as backend model architecture strings `14 → 8 → 3`) never render as missing-glyph boxes.
fn install_fallback_fonts(ctx: &egui::Context) {
    const CANDIDATES: &[(&str, &str)] = &[
        ("sys-dejavu", "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf"),
        ("sys-dejavu-alt", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ("sys-noto-sym", "/usr/share/fonts/google-noto/NotoSansSymbols-Regular.ttf"),
        ("sys-noto-sym2", "/usr/share/fonts/google-noto/NotoSansSymbols2-Regular.ttf"),
        ("sys-noto-sans", "/usr/share/fonts/google-noto/NotoSans-Regular.ttf"),
        ("sys-liberation", "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf"),
    ];
    let mut defs = egui::FontDefinitions::default();
    let mut added_any = false;
    for &(name, path) in CANDIDATES {
        if let Ok(bytes) = std::fs::read(path) {
            defs.font_data.insert(
                name.to_owned(),
                std::sync::Arc::new(egui::FontData::from_owned(bytes)),
            );
            if let Some(fam) = defs.families.get_mut(&FontFamily::Proportional) {
                fam.push(name.to_owned());
            }
            if let Some(fam) = defs.families.get_mut(&FontFamily::Monospace) {
                fam.push(name.to_owned());
            }
            added_any = true;
            if defs.font_data.len() >= 8 {
                break;
            }
        }
    }
    if added_any {
        ctx.set_fonts(defs);
    }
}

pub fn color_dot(ui: &mut Ui, color: Color32, radius: f32) {
    let size = Vec2::splat(radius * 2.0 + 2.0);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    ui.painter().circle_filled(rect.center(), radius, color);
}

pub fn card_frame() -> Frame {
    Frame::new()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(11))
        .inner_margin(Margin::same(14))
}

pub fn well_frame() -> Frame {
    Frame::new()
        .fill(BG_WELL)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(10))
}

pub fn section_eyebrow(ui: &mut Ui, text: &str) {
    ui.label(
        RichText::new(text.to_uppercase())
            .size(10.5)
            .strong()
            .color(TEXT_MUTED),
    );
}

pub fn section_title(ui: &mut Ui, text: &str) {
    ui.label(
        RichText::new(text)
            .size(14.5)
            .strong()
            .color(TEXT_PRIMARY),
    );
}

pub fn field_label(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).size(12.0).color(TEXT_SECONDARY));
}

pub fn muted_note(ui: &mut Ui, text: &str) {
    ui.add(egui::Label::new(RichText::new(text).size(11.5).color(TEXT_MUTED)).wrap());
}

pub fn chart_hint(ui: &mut Ui) {
    ui.label(
        RichText::new("Scroll to pan/zoom · Drag · Double-click reset")
            .size(10.5)
            .color(TEXT_MUTED),
    );
}

/// Overflow-proof page header: eyebrow + title on the left, actions right-aligned on the top row,
/// and a cleanly wrapped full-width subtitle underneath.
pub fn page_header(
    ui: &mut Ui,
    eyebrow: &str,
    title: &str,
    subtitle: &str,
    actions: impl FnOnce(&mut Ui),
) {
    section_eyebrow(ui, eyebrow);
    ui.add_space(2.0);
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(title)
                .size(20.0)
                .strong()
                .color(TEXT_PRIMARY),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            actions(ui);
        });
    });
    if !subtitle.is_empty() {
        ui.add_space(3.0);
        muted_note(ui, subtitle);
    }
}

/// Overflow-proof card header: places right-side controls first so they are always anchored inside
/// the right edge, then renders the title in the remaining space (truncating if needed). On narrow
/// containers, stacks the right-side controls cleanly on a second row.
pub fn card_header(ui: &mut Ui, title: &str, right: impl FnOnce(&mut Ui)) {
    if ui.available_width() >= 520.0 {
        ui.horizontal(|ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                right(ui);
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new(title)
                                .size(14.5)
                                .strong()
                                .color(TEXT_PRIMARY),
                        )
                        .truncate(),
                    );
                });
            });
        });
    } else {
        section_title(ui, title);
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            right(ui);
        });
    }
}

pub fn primary_button(ui: &mut Ui, label: &str, enabled: bool) -> Response {
    ui.add_enabled(
        enabled,
        egui::Button::new(
            RichText::new(label)
                .size(13.0)
                .strong()
                .color(if enabled { ACCENT_TEXT_DARK } else { TEXT_MUTED }),
        )
        .fill(if enabled {
            ACCENT_SOLID
        } else {
            Color32::from_rgb(34, 42, 58)
        })
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(8))
        .min_size(Vec2::new(0.0, 34.0)),
    )
}

pub fn secondary_button(ui: &mut Ui, label: &str, enabled: bool) -> Response {
    ui.add_enabled(
        enabled,
        egui::Button::new(RichText::new(label).size(12.5).color(if enabled {
            TEXT_PRIMARY
        } else {
            TEXT_MUTED
        }))
        .fill(Color32::from_rgb(28, 37, 54))
        .stroke(Stroke::new(1.0, BORDER_STRONG))
        .corner_radius(CornerRadius::same(7))
        .min_size(Vec2::new(0.0, 30.0)),
    )
}

pub fn danger_button(ui: &mut Ui, label: &str, active: bool, enabled: bool) -> Response {
    let fill = if !enabled {
        Color32::from_rgb(44, 30, 34)
    } else if active {
        DANGER_SOLID
    } else {
        DANGER_BG
    };
    let text_color = if !enabled {
        TEXT_MUTED
    } else if active {
        Color32::WHITE
    } else {
        Color32::from_rgb(255, 208, 208)
    };
    ui.add_enabled(
        enabled,
        egui::Button::new(RichText::new(label).size(12.5).strong().color(text_color))
            .fill(fill)
            .stroke(Stroke::new(1.0, DANGER_BORDER))
            .corner_radius(CornerRadius::same(7))
            .min_size(Vec2::new(0.0, 30.0)),
    )
}

pub fn pill_badge(ui: &mut Ui, text: &str, fg: Color32, bg: Color32, border: Color32) {
    Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(20))
        .inner_margin(Margin::symmetric(10, 3))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(11.0).strong().color(fg));
        });
}

pub fn kpi_card(ui: &mut Ui, title: &str, value: &str, suffix: &str) {
    Frame::new()
        .fill(BG_WELL)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.set_min_height(46.0);
            ui.label(RichText::new(title).size(11.0).color(TEXT_MUTED));
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                ui.label(RichText::new(value).size(17.0).strong().color(TEXT_PRIMARY));
                if !suffix.is_empty() {
                    ui.label(RichText::new(suffix).size(11.5).color(TEXT_SECONDARY));
                }
            });
        });
}

pub fn banner_box(
    ui: &mut Ui,
    text: &str,
    fg: Color32,
    bg: Color32,
    border: Color32,
    dismissible: bool,
) -> bool {
    let mut dismissed = false;
    Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::symmetric(12, 9))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                let text_w = if dismissible {
                    (ui.available_width() - 28.0).max(100.0)
                } else {
                    ui.available_width()
                };
                ui.add_sized(
                    [text_w, 0.0],
                    egui::Label::new(RichText::new(text).size(12.5).color(fg)).wrap(),
                );
                if dismissible {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(RichText::new("×").size(15.0).strong().color(fg))
                                    .frame(false),
                            )
                            .on_hover_text("Dismiss")
                            .clicked()
                        {
                            dismissed = true;
                        }
                    });
                }
            });
        });
    dismissed
}

pub fn segmented_option(
    ui: &mut Ui,
    label: &str,
    selected: bool,
    enabled: bool,
    selected_fill: Option<Color32>,
) -> Response {
    let fill = if selected {
        selected_fill.unwrap_or(BG_SELECTED)
    } else {
        Color32::TRANSPARENT
    };
    let stroke = if selected {
        Stroke::new(1.0, ACCENT)
    } else {
        Stroke::NONE
    };
    let color = if !enabled {
        TEXT_MUTED
    } else if selected {
        Color32::WHITE
    } else {
        TEXT_SECONDARY
    };
    ui.add_enabled(
        enabled,
        egui::Button::new(RichText::new(label).size(12.0).strong().color(color))
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(6))
            .min_size(Vec2::new(0.0, 28.0)),
    )
}

/// Same as `segmented_option`, but expands to fill the full available width of its container
/// (ideal inside equal-width `ui.columns(...)` segmented bars).
pub fn segmented_option_fill(
    ui: &mut Ui,
    label: &str,
    selected: bool,
    enabled: bool,
    selected_fill: Option<Color32>,
) -> Response {
    let fill = if selected {
        selected_fill.unwrap_or(BG_SELECTED)
    } else {
        Color32::TRANSPARENT
    };
    let stroke = if selected {
        Stroke::new(1.0, ACCENT)
    } else {
        Stroke::NONE
    };
    let color = if !enabled {
        TEXT_MUTED
    } else if selected {
        Color32::WHITE
    } else {
        TEXT_SECONDARY
    };
    ui.add_enabled(
        enabled,
        egui::Button::new(RichText::new(label).size(12.0).strong().color(color))
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(6))
            .min_size(Vec2::new(ui.available_width(), 28.0)),
    )
}

/// Compute aspect-ratio-preserving inner rectangle centered inside `outer`.
pub fn fit_aspect_rect(outer: Rect, aspect: f32) -> Rect {
    let aspect = if aspect.is_finite() && aspect > 0.05 {
        aspect
    } else {
        16.0 / 9.0
    };
    let ow = outer.width().max(1.0);
    let oh = outer.height().max(1.0);
    let (w, h) = if ow / oh > aspect {
        (oh * aspect, oh)
    } else {
        (ow, ow / aspect)
    };
    let min = Pos2::new(outer.center().x - w * 0.5, outer.center().y - h * 0.5);
    Rect::from_min_size(min, Vec2::new(w, h))
}

/// Dark-lab plasma-inspired colormap matching the web UI's spectrogram ramp.
pub fn heat_color(t: f32) -> Color32 {
    let v = t.clamp(0.0, 1.0);
    const STOPS: [[f32; 3]; 5] = [
        [15.0, 21.0, 36.0],
        [59.0, 75.0, 155.0],
        [192.0, 86.0, 137.0],
        [244.0, 185.0, 107.0],
        [255.0, 242.0, 178.0],
    ];
    let scaled = v * (STOPS.len() - 1) as f32;
    let i = (scaled.floor() as usize).min(STOPS.len() - 2);
    let f = scaled - i as f32;
    let r = (STOPS[i][0] + (STOPS[i + 1][0] - STOPS[i][0]) * f).round() as u8;
    let g = (STOPS[i][1] + (STOPS[i + 1][1] - STOPS[i][1]) * f).round() as u8;
    let b = (STOPS[i][2] + (STOPS[i + 1][2] - STOPS[i][2]) * f).round() as u8;
    Color32::from_rgb(r, g, b)
}
