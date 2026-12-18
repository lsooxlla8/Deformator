use std::sync::Arc;

use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Stroke, TextStyle,
    Visuals,
};

const JB_MONO_MEDIUM: &[u8] = include_bytes!("../assets/fonts/JetBrainsMono-Medium.ttf");
const JB_MONO_BOLD: &[u8] = include_bytes!("../assets/fonts/JetBrainsMono-Bold.ttf");

/// High-contrast obsidian, stark silver-white, and surgical crimson FUI palette.
pub struct FuiColors;

impl FuiColors {
    pub const VOID: Color32 = Color32::from_rgb(6, 7, 9);
    pub const PANEL: Color32 = Color32::from_rgb(12, 14, 17);
    pub const SURFACE: Color32 = Color32::from_rgb(20, 23, 29);
    pub const SURFACE_HOVER: Color32 = Color32::from_rgb(33, 38, 47);
    pub const HEADER: Color32 = Color32::from_rgb(22, 26, 32);

    pub const GRID_MINOR: Color32 = Color32::from_rgb(22, 25, 31);
    pub const GRID_MAJOR: Color32 = Color32::from_rgb(44, 50, 60);
    pub const BORDER: Color32 = Color32::from_rgb(92, 102, 116);
    pub const BORDER_BRIGHT: Color32 = Color32::from_rgb(176, 186, 200);

    pub const CRIMSON: Color32 = Color32::from_rgb(236, 46, 46);
    pub const CRIMSON_DIM: Color32 = Color32::from_rgb(102, 22, 26);
    pub const CRIMSON_GLOW: Color32 = Color32::from_rgb(255, 76, 66);
    pub const AMBER: Color32 = Color32::from_rgb(232, 126, 44);
    pub const TRACE_CYAN: Color32 = Color32::from_rgb(138, 188, 224);
    pub const READY_GREEN: Color32 = Color32::from_rgb(86, 214, 134);

    pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(246, 248, 250);
    pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(208, 214, 224);
    pub const TEXT_MUTED: Color32 = Color32::from_rgb(156, 166, 180);

    pub const WAVE_RMS: Color32 = Color32::from_rgb(212, 220, 230);
    pub const WAVE_CONTOUR: Color32 = Color32::from_rgb(242, 246, 250);
}

pub fn font_bold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("jb_bold".into()))
}

pub fn font_regular(size: f32) -> FontId {
    FontId::new(size, FontFamily::Monospace)
}

/// Install embedded JetBrains Mono Medium/Bold fonts and high-contrast FUI styling.
pub fn apply_fui_theme(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert(
        "jb_medium".to_owned(),
        Arc::new(FontData::from_static(JB_MONO_MEDIUM)),
    );
    fonts.font_data.insert(
        "jb_bold".to_owned(),
        Arc::new(FontData::from_static(JB_MONO_BOLD)),
    );

    fonts
        .families
        .entry(FontFamily::Monospace)
        .or_default()
        .insert(0, "jb_medium".to_owned());
    fonts
        .families
        .entry(FontFamily::Proportional)
        .or_default()
        .insert(0, "jb_medium".to_owned());
    fonts
        .families
        .insert(FontFamily::Name("jb_bold".into()), vec!["jb_bold".to_owned()]);
    ctx.set_fonts(fonts);

    ctx.set_theme(egui::Theme::Dark);
    let mut style = (*ctx.style_of(egui::Theme::Dark)).clone();
    style.text_styles = [
        (TextStyle::Heading, font_bold(14.0)),
        (TextStyle::Body, font_regular(12.0)),
        (TextStyle::Monospace, font_regular(12.0)),
        (TextStyle::Button, font_regular(12.0)),
        (TextStyle::Small, font_regular(11.0)),
    ]
    .into();

    style.spacing.item_spacing = egui::vec2(6.0, 6.0);
    style.spacing.button_padding = egui::vec2(10.0, 6.0);
    style.spacing.interact_size = egui::vec2(28.0, 28.0);
    style.spacing.slider_width = 110.0;

    let mut v = Visuals::dark();
    v.window_fill = FuiColors::VOID;
    v.panel_fill = FuiColors::VOID;
    v.faint_bg_color = FuiColors::PANEL;
    v.extreme_bg_color = FuiColors::VOID;
    v.override_text_color = Some(FuiColors::TEXT_PRIMARY);
    v.window_corner_radius = CornerRadius::ZERO;
    v.menu_corner_radius = CornerRadius::ZERO;
    v.window_stroke = Stroke::new(1.0, FuiColors::BORDER);

    v.widgets.noninteractive.bg_fill = FuiColors::PANEL;
    v.widgets.noninteractive.weak_bg_fill = FuiColors::PANEL;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, FuiColors::BORDER);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, FuiColors::TEXT_SECONDARY);
    v.widgets.noninteractive.corner_radius = CornerRadius::ZERO;

    v.widgets.inactive.bg_fill = FuiColors::SURFACE;
    v.widgets.inactive.weak_bg_fill = FuiColors::SURFACE;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, FuiColors::BORDER);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, FuiColors::TEXT_PRIMARY);
    v.widgets.inactive.corner_radius = CornerRadius::ZERO;

    v.widgets.hovered.bg_fill = FuiColors::SURFACE_HOVER;
    v.widgets.hovered.weak_bg_fill = FuiColors::SURFACE_HOVER;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, FuiColors::CRIMSON);
    v.widgets.hovered.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    v.widgets.hovered.corner_radius = CornerRadius::ZERO;

    v.widgets.active.bg_fill = FuiColors::CRIMSON_DIM;
    v.widgets.active.weak_bg_fill = FuiColors::CRIMSON_DIM;
    v.widgets.active.bg_stroke = Stroke::new(1.0, FuiColors::CRIMSON_GLOW);
    v.widgets.active.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    v.widgets.active.corner_radius = CornerRadius::ZERO;

    v.widgets.open.bg_fill = FuiColors::SURFACE_HOVER;
    v.widgets.open.weak_bg_fill = FuiColors::SURFACE_HOVER;
    v.widgets.open.bg_stroke = Stroke::new(1.0, FuiColors::CRIMSON);
    v.widgets.open.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    v.widgets.open.corner_radius = CornerRadius::ZERO;

    v.selection.bg_fill = FuiColors::CRIMSON_DIM;
    v.selection.stroke = Stroke::new(1.0, FuiColors::CRIMSON);

    style.visuals = v;
    ctx.set_style_of(egui::Theme::Dark, style);
}
