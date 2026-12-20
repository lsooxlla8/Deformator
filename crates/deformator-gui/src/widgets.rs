use deformator_engine::RenderStage;
use eframe::egui::{self, Align2, Color32, Painter, Pos2, Rect, Stroke, Vec2, pos2, vec2};

use crate::theme::{FuiColors, font_bold, font_regular};

/// High-resolution stereo/asymmetric Peak + RMS + 3-band spectral envelope for GPU FUI rendering.
#[derive(Clone, Default)]
pub struct WaveformData {
    /// Max positive sample peak per bin in [0..1]
    pub pos_peaks: Vec<f32>,
    /// Max negative sample excursion magnitude per bin in [0..1]
    pub neg_peaks: Vec<f32>,
    /// Symmetric max(|pos|, |neg|) peak per bin (used by mini scopes)
    pub peaks: Vec<f32>,
    /// True RMS amplitude per bin in [0..1]
    pub rms: Vec<f32>,
    /// Per-bin normalized 3-band energy (Low <250Hz, Mid 250-3.5kHz, High >3.5kHz) in [0..1]
    pub band_low: Vec<f32>,
    pub band_mid: Vec<f32>,
    pub band_high: Vec<f32>,
}

/// 100% genuine DSP telemetry computed from the live PCM frame at the current playhead / render window.
#[derive(Clone, Default)]
pub struct LiveFrameAnalysis {
    /// Real zero-crossing triggered Left & Right PCM oscilloscope samples (in [-1..1])
    pub scope_l: Vec<f32>,
    pub scope_r: Vec<f32>,
    /// True peak amplitude of this live PCM window (for dBFS readout)
    pub window_peak: f32,
    /// Real calibrated 64-point log-frequency 4096-pt Hann FFT magnitude in [0..1] (-72..0 dBFS)
    pub spectrum64: Vec<f32>,
    /// Real Parseval RMS band levels mapped [-60..0 dBFS] -> [0..1] for DeFormer's exact 3 splits:
    /// [LOW 0..359 (0-3.9kHz), MID 359..1163 (3.9-12.5kHz), HI 1163..2049 (12.5-22kHz)]
    pub band_levels: [f32; 3],
    /// Exact dBFS for each of the 3 DeFormer bands
    pub band_db: [f32; 3],
    /// Real stereo M/S goniometer sample pairs `(side, mid)` in [-1..1]
    pub goniometer: Vec<(f32, f32)>,
    /// Real Pearson L/R stereo phase correlation in [-1.0..+1.0]
    pub correlation: f32,
    /// True if live frame contains non-silent signal
    pub has_signal: bool,
}

/// Draw crisp obsidian tactical grid whose cells divide `rect` evenly (multiples of 4)
/// so no partial cell is ever clipped at the bottom or right edge at any window size.
pub fn paint_tactical_grid(painter: &Painter, rect: Rect, target_cell: f32, show_rulers: bool) {
    painter.rect_filled(rect, 0.0, FuiColors::VOID);

    let cols = (((rect.width() / target_cell).round() as usize).max(4) / 4).max(1) * 4;
    let rows = (((rect.height() / target_cell).round() as usize).max(4) / 4).max(1) * 4;
    let step_x = rect.width() / cols as f32;
    let step_y = rect.height() / rows as f32;

    for col in 1..cols {
        let x = rect.left() + col as f32 * step_x;
        let is_major = col % 4 == 0;
        let color = if is_major {
            FuiColors::GRID_MAJOR
        } else {
            FuiColors::GRID_MINOR
        };
        painter.line_segment(
            [pos2(x, rect.top()), pos2(x, rect.bottom())],
            Stroke::new(1.0, color),
        );
        if show_rulers && is_major && x + 28.0 < rect.right() {
            painter.text(
                pos2(x + 5.0, rect.top() + 4.0),
                Align2::LEFT_TOP,
                format!("X{:02}", col / 4),
                font_regular(9.5),
                FuiColors::TEXT_MUTED,
            );
        }
    }

    for row in 1..rows {
        let y = rect.top() + row as f32 * step_y;
        let is_major = row % 4 == 0;
        let color = if is_major {
            FuiColors::GRID_MAJOR
        } else {
            FuiColors::GRID_MINOR
        };
        painter.line_segment(
            [pos2(rect.left(), y), pos2(rect.right(), y)],
            Stroke::new(1.0, color),
        );
    }
}

/// Draw unbroken 4-corner FUI reticles aligned precisely to the outer stroke of `rect`.
pub fn paint_corner_reticles(painter: &Painter, rect: Rect, len: f32, color: Color32) {
    let s = Stroke::new(1.5, color);
    let l = rect.left();
    let r = rect.right();
    let t = rect.top();
    let b = rect.bottom();
    painter.line_segment([pos2(l, t + len), pos2(l, t)], s);
    painter.line_segment([pos2(l, t), pos2(l + len, t)], s);

    painter.line_segment([pos2(r - len, t), pos2(r, t)], s);
    painter.line_segment([pos2(r, t), pos2(r, t + len)], s);

    painter.line_segment([pos2(l, b - len), pos2(l, b)], s);
    painter.line_segment([pos2(l, b), pos2(l + len, b)], s);

    painter.line_segment([pos2(r - len, b), pos2(r, b)], s);
    painter.line_segment([pos2(r, b), pos2(r, b - len)], s);
}

/// Fixed-size FUI module panel with exact dimensions, unbroken border, header bar, and reticles.
pub fn fui_panel_sized<R>(
    ui: &mut egui::Ui,
    size: Vec2,
    code: &str,
    title: &str,
    right_tag: &str,
    active: bool,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    let border = if active {
        FuiColors::CRIMSON
    } else {
        FuiColors::BORDER
    };

    let (outer_rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let p = ui.painter().clone();

    // Fill background & header first, THEN paint full unbroken border on top!
    p.rect_filled(outer_rect, 0.0, FuiColors::PANEL);
    let header_h = 26.0;
    let header_rect = Rect::from_min_size(outer_rect.min, vec2(outer_rect.width(), header_h));
    p.rect_filled(header_rect, 0.0, FuiColors::HEADER);
    p.line_segment(
        [
            pos2(outer_rect.left(), outer_rect.top() + header_h),
            pos2(outer_rect.right(), outer_rect.top() + header_h),
        ],
        Stroke::new(1.0, FuiColors::BORDER),
    );

    // Header text (uniform crisp 12px bold)
    p.text(
        pos2(header_rect.left() + 10.0, header_rect.center().y),
        Align2::LEFT_CENTER,
        code,
        font_bold(11.5),
        if active {
            FuiColors::CRIMSON_GLOW
        } else {
            FuiColors::TEXT_MUTED
        },
    );
    p.text(
        pos2(header_rect.left() + 34.0, header_rect.center().y),
        Align2::LEFT_CENTER,
        title,
        font_bold(12.0),
        FuiColors::TEXT_PRIMARY,
    );
    if !right_tag.is_empty() {
        p.text(
            pos2(header_rect.right() - 10.0, header_rect.center().y),
            Align2::RIGHT_CENTER,
            right_tag,
            font_regular(11.0),
            FuiColors::TEXT_SECONDARY,
        );
    }

    let inner_rect = Rect::from_min_max(
        pos2(outer_rect.left() + 10.0, outer_rect.top() + header_h + 8.0),
        pos2(outer_rect.right() - 10.0, outer_rect.bottom() - 10.0),
    );
    let mut child_ui = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(inner_rect)
            .layout(egui::Layout::top_down(egui::Align::Min)),
    );
    child_ui.set_clip_rect(inner_rect);
    child_ui.spacing_mut().item_spacing = vec2(6.0, 0.0);
    let res = add_contents(&mut child_ui);

    // Paint unbroken 4-sided frame + corner reticles on top so header never clips top stroke!
    p.rect_stroke(
        outer_rect,
        0.0,
        Stroke::new(1.0, border),
        egui::StrokeKind::Inside,
    );
    paint_corner_reticles(
        &p,
        outer_rect,
        7.0,
        if active {
            FuiColors::CRIMSON_GLOW
        } else {
            FuiColors::BORDER_BRIGHT
        },
    );

    res
}

/// Uniform crisp segmented LED bar.
pub fn paint_segmented_meter(
    painter: &Painter,
    rect: Rect,
    segments: usize,
    fraction: f32,
    active_color: Color32,
) {
    let gap = 2.0;
    let total_gap = gap * (segments.saturating_sub(1) as f32);
    let seg_w = ((rect.width() - total_gap) / segments as f32).max(2.0);
    let filled = (fraction.clamp(0.0, 1.0) * segments as f32).round() as usize;

    for i in 0..segments {
        let x0 = rect.left() + i as f32 * (seg_w + gap);
        let r = Rect::from_min_size(pos2(x0, rect.top()), vec2(seg_w, rect.height()));
        let col = if i < filled {
            active_color
        } else {
            Color32::from_rgb(32, 36, 44)
        };
        painter.rect_filled(r, 0.0, col);
    }
}

/// Uniform height FUI button with balanced vertical padding and high contrast.
pub fn fui_button(
    ui: &mut egui::Ui,
    label: &str,
    width: f32,
    height: f32,
    active: bool,
    accent: Color32,
) -> egui::Response {
    let fill = if active {
        accent
    } else {
        FuiColors::SURFACE
    };
    let stroke = if active {
        FuiColors::CRIMSON_GLOW
    } else {
        FuiColors::BORDER
    };
    let txt_col = if active {
        Color32::WHITE
    } else {
        FuiColors::TEXT_PRIMARY
    };
    let btn = egui::Button::new(egui::RichText::new(label).font(font_regular(12.0)).color(txt_col))
        .fill(fill)
        .stroke(Stroke::new(1.0, stroke));
    ui.add_sized(vec2(width, height), btn)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FuiIcon {
    LoadFile,
    Play,
    Pause,
    Stop,
    Loop,
    Settings,
}

/// Crisp vector FUI icon button drawn directly with `Painter` (razor-sharp on HiDPI).
pub fn fui_icon_button(
    ui: &mut egui::Ui,
    side: f32,
    icon: FuiIcon,
    active: bool,
    accent: Color32,
    tooltip: &str,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(side, side), egui::Sense::click());
    let hovered = resp.hovered();
    let p = ui.painter();

    let fill = if active {
        accent
    } else if hovered {
        FuiColors::SURFACE_HOVER
    } else {
        FuiColors::SURFACE
    };
    let stroke = if active {
        FuiColors::CRIMSON_GLOW
    } else if hovered {
        FuiColors::CRIMSON
    } else {
        FuiColors::BORDER
    };
    let fg = if active || hovered {
        Color32::WHITE
    } else {
        FuiColors::TEXT_PRIMARY
    };

    p.rect_filled(rect, 0.0, fill);
    p.rect_stroke(rect, 0.0, Stroke::new(1.0, stroke), egui::StrokeKind::Inside);

    let c = rect.center();
    let s = Stroke::new(1.6, fg);

    match icon {
        FuiIcon::LoadFile => {
            // Sharp folder outline with open tab
            let l = c.x - 7.0;
            let r = c.x + 7.0;
            let t = c.y - 5.0;
            let b = c.y + 5.5;
            let pts = vec![
                pos2(l, b),
                pos2(l, t),
                pos2(l + 5.0, t),
                pos2(l + 7.0, t + 2.2),
                pos2(r, t + 2.2),
                pos2(r, b),
                pos2(l, b),
            ];
            p.add(egui::Shape::line(pts, s));
        }
        FuiIcon::Play => {
            // Solid crisp right-pointing triangle
            let pts = vec![
                pos2(c.x - 4.5, c.y - 6.0),
                pos2(c.x + 6.0, c.y),
                pos2(c.x - 4.5, c.y + 6.0),
            ];
            p.add(egui::Shape::convex_polygon(pts, fg, Stroke::NONE));
        }
        FuiIcon::Pause => {
            // Two crisp vertical bars
            let r1 = Rect::from_center_size(pos2(c.x - 3.5, c.y), vec2(3.2, 11.5));
            let r2 = Rect::from_center_size(pos2(c.x + 3.5, c.y), vec2(3.2, 11.5));
            p.rect_filled(r1, 0.0, fg);
            p.rect_filled(r2, 0.0, fg);
        }
        FuiIcon::Stop => {
            // Solid crisp square
            p.rect_filled(Rect::from_center_size(c, vec2(10.5, 10.5)), 0.0, fg);
        }
        FuiIcon::Loop => {
            // Rectangular tech loop track with directional arrowheads
            let l = c.x - 6.5;
            let r = c.x + 6.5;
            let t = c.y - 4.0;
            let b = c.y + 4.0;
            // Top bar -> right arrowhead
            p.line_segment([pos2(l, c.y - 1.0), pos2(l, t)], s);
            p.line_segment([pos2(l, t), pos2(r - 1.5, t)], s);
            p.line_segment([pos2(r - 4.0, t - 2.6), pos2(r - 1.0, t)], s);
            p.line_segment([pos2(r - 4.0, t + 2.6), pos2(r - 1.0, t)], s);
            // Bottom bar -> left arrowhead
            p.line_segment([pos2(r, c.y + 1.0), pos2(r, b)], s);
            p.line_segment([pos2(r, b), pos2(l + 1.5, b)], s);
            p.line_segment([pos2(l + 4.0, b - 2.6), pos2(l + 1.0, b)], s);
            p.line_segment([pos2(l + 4.0, b + 2.6), pos2(l + 1.0, b)], s);
        }
        FuiIcon::Settings => {
            // Crisp 8-tooth vector gear icon
            let r_inner = 2.4;
            let r_ring = 5.0;
            let r_tooth = 7.4;
            p.circle_stroke(c, r_inner, Stroke::new(1.5, fg));
            p.circle_stroke(c, r_ring, Stroke::new(1.5, fg));
            for i in 0..8 {
                let ang = (i as f32) * std::f32::consts::FRAC_PI_4;
                let (sn, cs) = ang.sin_cos();
                p.line_segment(
                    [
                        pos2(c.x + cs * r_ring, c.y + sn * r_ring),
                        pos2(c.x + cs * r_tooth, c.y + sn * r_tooth),
                    ],
                    Stroke::new(2.0, fg),
                );
            }
        }
    }

    resp.on_hover_text(tooltip)
}

pub struct PipelineTelemetry<'a> {
    pub time_sec: f64,
    pub has_input: bool,
    pub input_name: &'a str,
    pub sample_rate: u32,
    pub num_channels: usize,
    pub model_name: &'a str,
    pub model_layers: usize,
    pub precision_tag: &'a str,
    pub output_fmt_tag: &'a str,
    pub active_slots: &'a [bool; 12],
    pub is_running: bool,
    pub is_playing: bool,
    pub has_stems: bool,
    pub window_idx: usize,
    pub total_windows: usize,
    pub stage: &'a RenderStage,
    pub analysis: &'a LiveFrameAnalysis,
    pub stem_peaks: &'a [f32; 12],
    pub stem_rms: &'a [f32; 12],
}

/// High-precision FUI neural & DSP pipeline schematic where EVERY visualizer displays
/// 100% genuine real-time audio/engine data (zero synthetic sine waves or fake animations):
/// - 00 AUDIO IN: real zero-crossing triggered stereo PCM oscilloscope
/// - 01 STFT 4096: real calibrated 4096-pt Hann FFT GPU-mesh spectrum (-72..0 dBFS)
/// - 02 BAND-SPLIT: real Parseval dBFS meters on DeFormer's exact [359, 804, 886] bin split
/// - 03 DE-MIX 12X: real model block stack (6/8/12 blocks) + live 12-slot target matrix
/// - 04 FUSION+UP: real L/R stereo M/S goniometer + Pearson phase correlation meter
/// - 05 STEM BUS: real 12-stem separated RMS / live peak meters & decode slot progress
pub fn paint_neural_pipeline(ui: &mut egui::Ui, size: Vec2, tel: &PipelineTelemetry<'_>) {
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let p = ui.painter_at(rect);

    paint_tactical_grid(&p, rect, 24.0, true);

    let pad_x = 14.0;
    let pad_top = 24.0;
    let pad_bot = 14.0;
    let gap_x = 26.0;
    let gap_y = 32.0;
    let col_w = ((rect.width() - pad_x * 2.0 - gap_x * 2.0) / 3.0).floor().max(120.0);
    let row_h = ((rect.height() - pad_top - pad_bot - gap_y) / 2.0).floor().max(96.0);

    let node_rect = |col: usize, row: usize| -> Rect {
        let x = rect.left() + pad_x + col as f32 * (col_w + gap_x);
        let y = rect.top() + pad_top + row as f32 * (row_h + gap_y);
        Rect::from_min_size(pos2(x, y), vec2(col_w, row_h))
    };

    let n0 = node_rect(0, 0); // 00 AUDIO IN
    let n1 = node_rect(1, 0); // 01 STFT 4096
    let n2 = node_rect(2, 0); // 02 BAND-SPLIT
    let n3 = node_rect(2, 1); // 03 DE-MIX 12X
    let n4 = node_rect(1, 1); // 04 FUSION+UP
    let n5 = node_rect(0, 1); // 05 STEM BUS

    let active_idx: Option<usize> = if !tel.is_running {
        None
    } else {
        match tel.stage {
            RenderStage::Idle => Some(0),
            RenderStage::Stft { .. } => Some(1),
            RenderStage::Encoder { .. } => Some(2),
            RenderStage::DeMix { .. } => Some(3),
            RenderStage::DecodeSlot { .. } => Some(4),
            RenderStage::Istft { .. } => Some(5),
        }
    };

    let anim_t = tel.time_sec;

    // Clean orthogonal multi-strand signal bus (packet pulse ONLY during live playback / separation)
    let draw_bus_cable = |from: Pos2, to: Pos2, live: bool, vertical: bool, strands: usize, phase: f64| {
        let col = if live { FuiColors::CRIMSON } else { FuiColors::BORDER_BRIGHT };
        let offsets: &[f32] = if strands == 1 {
            &[0.0]
        } else {
            &[-3.0, 0.0, 3.0]
        };
        for &offset in offsets {
            let d = if vertical { vec2(offset, 0.0) } else { vec2(0.0, offset) };
            let c = if offset == 0.0 {
                col
            } else if live {
                FuiColors::CRIMSON_DIM
            } else {
                FuiColors::BORDER
            };
            p.line_segment([from + d, to + d], Stroke::new(if offset == 0.0 { 1.5 } else { 1.0 }, c));
        }
        if live {
            let t = ((anim_t * 1.9 + phase) % 1.0) as f32;
            let pt = from.lerp(to, t);
            p.rect_filled(Rect::from_center_size(pt, vec2(5.0, 5.0)), 0.0, Color32::WHITE);
        }
        p.rect_filled(Rect::from_center_size(from, vec2(5.0, 5.0)), 0.0, FuiColors::TEXT_PRIMARY);
        p.rect_filled(Rect::from_center_size(to, vec2(5.0, 5.0)), 0.0, FuiColors::TEXT_PRIMARY);
    };

    // Connect 00 -> 01 (stereo PCM bus)
    draw_bus_cable(
        n0.right_center(),
        n1.left_center(),
        tel.is_playing || (tel.is_running && active_idx.unwrap_or(0) <= 1),
        false,
        1,
        0.0,
    );
    // Connect 01 -> 02 (3-band spectral bus)
    draw_bus_cable(
        n1.right_center(),
        n2.left_center(),
        tel.is_playing || (tel.is_running && active_idx.unwrap_or(0) >= 2),
        false,
        3,
        0.2,
    );
    // Connect 02 -> 03 (vertical latent tensor bus)
    draw_bus_cable(
        n2.center_bottom(),
        n3.center_top(),
        tel.is_running && active_idx.unwrap_or(0) >= 3,
        true,
        3,
        0.4,
    );

    // 12-lane multi-stem parallel bus: 03 DE-MIX -> 04 FUSION -> 05 STEM BUS
    let decoded_slot_cur = match tel.stage {
        RenderStage::DecodeSlot { slot_idx, .. } => Some(*slot_idx),
        _ => None,
    };
    let done_slots = match tel.stage {
        RenderStage::DecodeSlot { done_slots, .. } => *done_slots,
        RenderStage::Istft { n_stems } => *n_stems,
        _ => 0,
    };
    for lane in 0..12 {
        let frac = (lane as f32 + 0.5) / 12.0;
        let y = n3.top() + 26.0 + frac * (n3.height() - 34.0);
        let enabled = tel.active_slots[lane];
        let is_cur = decoded_slot_cur == Some(lane);
        let is_hot = tel.stem_peaks[lane] > 0.04;
        let lane_col = if is_cur {
            FuiColors::CRIMSON_GLOW
        } else if is_hot {
            FuiColors::CRIMSON
        } else if tel.is_running && enabled && active_idx == Some(3) {
            FuiColors::CRIMSON_DIM
        } else if enabled {
            FuiColors::BORDER
        } else {
            FuiColors::GRID_MAJOR
        };
        let lw = if is_cur || is_hot { 1.8 } else { 1.0 };
        p.line_segment([pos2(n3.left(), y), pos2(n4.right(), y)], Stroke::new(lw, lane_col));
        p.line_segment([pos2(n4.left(), y), pos2(n5.right(), y)], Stroke::new(lw, lane_col));
        if is_cur {
            let t = ((anim_t * 2.4) % 1.0) as f32;
            let pt = pos2(n3.left(), y).lerp(pos2(n4.right(), y), t);
            p.rect_filled(Rect::from_center_size(pt, vec2(4.0, 3.0)), 0.0, Color32::WHITE);
        }
    }

    // Encoder -> Fusion skip-residual trace with crisp obsidian label pill & terminal pins
    let skip_x0 = n2.left() + 26.0;
    let skip_x1 = n4.right() - 26.0;
    let skip_ym = ((n2.bottom() + n4.top()) * 0.5).round();
    let skip_col = if active_idx == Some(4) {
        FuiColors::TRACE_CYAN
    } else {
        Color32::from_rgb(104, 152, 190)
    };
    p.line_segment([pos2(skip_x0, n2.bottom()), pos2(skip_x0, skip_ym)], Stroke::new(1.3, skip_col));
    p.line_segment([pos2(skip_x0, skip_ym), pos2(skip_x1, skip_ym)], Stroke::new(1.3, skip_col));
    p.line_segment([pos2(skip_x1, skip_ym), pos2(skip_x1, n4.top())], Stroke::new(1.3, skip_col));
    p.rect_filled(Rect::from_center_size(pos2(skip_x0, n2.bottom()), vec2(5.0, 5.0)), 0.0, skip_col);
    p.rect_filled(Rect::from_center_size(pos2(skip_x1, n4.top()), vec2(5.0, 5.0)), 0.0, skip_col);
    let skip_center = pos2((skip_x0 + skip_x1) * 0.5, skip_ym);
    let skip_pill = Rect::from_center_size(skip_center, vec2(94.0, 16.0));
    p.rect_filled(skip_pill, 0.0, FuiColors::VOID);
    p.rect_stroke(skip_pill, 0.0, Stroke::new(1.0, skip_col), egui::StrokeKind::Inside);
    p.text(skip_center, Align2::CENTER_CENTER, "SKIP RESIDUAL", font_regular(10.0), skip_col);

    // Helper: draw node shell with uniform 8px inner padding and clipped body
    let draw_node_box = |r: Rect,
                         code: &str,
                         title: &str,
                         tag: &str,
                         is_active: bool,
                         draw_body: &dyn Fn(&Painter, Rect)| {
        p.rect_filled(r, 0.0, Color32::from_rgb(11, 13, 17));
        let hdr_h = 22.0;
        let hdr_inner = Rect::from_min_max(
            pos2(r.left() + 1.0, r.top() + 1.0),
            pos2(r.right() - 1.0, r.top() + hdr_h),
        );
        p.rect_filled(
            hdr_inner,
            0.0,
            if is_active {
                FuiColors::CRIMSON_DIM
            } else {
                FuiColors::HEADER
            },
        );
        p.line_segment(
            [pos2(r.left() + 1.0, r.top() + hdr_h), pos2(r.right() - 1.0, r.top() + hdr_h)],
            Stroke::new(1.0, if is_active { FuiColors::CRIMSON } else { FuiColors::BORDER }),
        );
        p.text(
            pos2(r.left() + 8.0, r.top() + hdr_h * 0.5),
            Align2::LEFT_CENTER,
            format!("{code} {title}"),
            font_bold(11.0),
            FuiColors::TEXT_PRIMARY,
        );
        if is_active {
            p.rect_filled(
                Rect::from_center_size(pos2(r.right() - 10.0, r.top() + hdr_h * 0.5), vec2(7.0, 7.0)),
                0.0,
                FuiColors::CRIMSON_GLOW,
            );
        } else if !tag.is_empty() {
            p.text(
                pos2(r.right() - 8.0, r.top() + hdr_h * 0.5),
                Align2::RIGHT_CENTER,
                tag,
                font_regular(10.0),
                FuiColors::TEXT_MUTED,
            );
        }

        let body = Rect::from_min_max(
            pos2(r.left() + 8.0, r.top() + hdr_h + 7.0),
            pos2(r.right() - 8.0, r.bottom() - 7.0),
        );
        let body_painter = p.with_clip_rect(r.shrink(1.0));
        draw_body(&body_painter, body);

        let stroke_col = if is_active { FuiColors::CRIMSON } else { FuiColors::BORDER };
        p.rect_stroke(r, 0.0, Stroke::new(1.0, stroke_col), egui::StrokeKind::Inside);
        paint_corner_reticles(
            &p,
            r,
            5.0,
            if is_active {
                FuiColors::CRIMSON_GLOW
            } else {
                FuiColors::BORDER_BRIGHT
            },
        );
    };

    // -------------------- NODE 00: AUDIO IN (REAL STEREO PCM OSCILLOSCOPE) --------------------
    let sr_tag = if tel.has_input {
        format!("{:.1}K", tel.sample_rate as f32 / 1000.0)
    } else {
        "IDLE".into()
    };
    draw_node_box(
        n0,
        "00",
        "AUDIO IN",
        &sr_tag,
        active_idx == Some(0),
        &|p, body| {
            let label = if tel.has_input {
                truncate_label(tel.input_name, 19)
            } else {
                "NO MEDIA LOADED".into()
            };
            p.text(body.min, Align2::LEFT_TOP, &label, font_regular(10.5), FuiColors::TEXT_PRIMARY);
            let scope = Rect::from_min_max(
                pos2(body.left(), body.top() + 18.0),
                pos2(body.right(), body.bottom() - 16.0),
            );
            p.rect_filled(scope, 0.0, FuiColors::VOID);
            p.rect_stroke(scope, 0.0, Stroke::new(1.0, FuiColors::GRID_MAJOR), egui::StrokeKind::Inside);

            let inner = scope.shrink(3.0);
            let mid = inner.center().y;
            let half = inner.height() * 0.46;
            // Subtle ±0.5 and 0.0 oscilloscope graticule rails
            for &lvl in &[-0.5f32, 0.5] {
                let y = mid - lvl * half;
                p.line_segment(
                    [pos2(scope.left() + 1.0, y), pos2(scope.right() - 1.0, y)],
                    Stroke::new(1.0, FuiColors::GRID_MINOR),
                );
            }
            p.line_segment(
                [pos2(scope.left() + 1.0, mid), pos2(scope.right() - 1.0, mid)],
                Stroke::new(1.0, FuiColors::GRID_MAJOR),
            );

            let sl = &tel.analysis.scope_l;
            let sr = &tel.analysis.scope_r;
            if sl.len() >= 2 && tel.has_input {
                let n = sl.len();
                let mut xs = Vec::with_capacity(n);
                let mut yl = Vec::with_capacity(n);
                let mut yr_pts = Vec::with_capacity(n);
                let mut yl_pts = Vec::with_capacity(n);
                let y_mid = vec![mid; n];
                let col_out = vec![Color32::from_rgba_unmultiplied(195, 212, 232, 48); n];
                let col_in = vec![Color32::from_rgba_unmultiplied(110, 128, 152, 8); n];

                for i in 0..n {
                    let x = inner.left() + (i as f32 / (n - 1) as f32) * inner.width();
                    let l_y = mid - sl[i].clamp(-1.0, 1.0) * half;
                    let r_v = sr.get(i).copied().unwrap_or(sl[i]).clamp(-1.0, 1.0);
                    let r_y = mid - r_v * half;
                    xs.push(x);
                    yl.push(l_y);
                    yl_pts.push(pos2(x, l_y));
                    yr_pts.push(pos2(x, r_y));
                }
                add_gradient_strip(p, &xs, &yl, &y_mid, &col_out, &col_in);
                if tel.num_channels >= 2 {
                    p.add(egui::Shape::line(
                        yr_pts,
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(104, 168, 218, 145)),
                    ));
                }
                p.add(egui::Shape::line(
                    yl_pts,
                    Stroke::new(
                        1.3,
                        if active_idx == Some(0) {
                            FuiColors::CRIMSON_GLOW
                        } else {
                            FuiColors::WAVE_CONTOUR
                        },
                    ),
                ));
            } else {
                p.line_segment(
                    [pos2(inner.left(), mid), pos2(inner.right(), mid)],
                    Stroke::new(1.0, FuiColors::BORDER),
                );
            }

            let sub = if tel.total_windows > 0 {
                format!(
                    "WIN {}/{} · {} HZ",
                    tel.window_idx.min(tel.total_windows),
                    tel.total_windows,
                    tel.sample_rate
                )
            } else if tel.has_input && tel.analysis.window_peak > 1e-4 {
                let db = 20.0 * tel.analysis.window_peak.log10();
                format!("PCM SCOPE · {db:>5.1} dBFS")
            } else {
                format!("{} HZ · {}CH PCM", tel.sample_rate, tel.num_channels.max(2))
            };
            p.text(
                pos2(body.left(), body.bottom()),
                Align2::LEFT_BOTTOM,
                sub,
                font_regular(10.0),
                FuiColors::TEXT_SECONDARY,
            );
        },
    );

    // -------------------- NODE 01: STFT 4096 (REAL CALIBRATED 4096-PT FFT CURVE) --------------------
    draw_node_box(
        n1,
        "01",
        "STFT 4096",
        "FP32",
        active_idx == Some(1),
        &|p, body| {
            let shape_txt = match tel.stage {
                RenderStage::Stft { n_freq, n_time, .. } => format!("[4, {n_freq}, {n_time}]"),
                _ => "[4, 2049, 174] · HOP 1024".into(),
            };
            p.text(body.min, Align2::LEFT_TOP, shape_txt, font_regular(10.5), FuiColors::TEXT_SECONDARY);

            let spec_r = Rect::from_min_max(
                pos2(body.left(), body.top() + 18.0),
                pos2(body.right(), body.bottom() - 16.0),
            );
            p.rect_filled(spec_r, 0.0, FuiColors::VOID);
            p.rect_stroke(spec_r, 0.0, Stroke::new(1.0, FuiColors::GRID_MAJOR), egui::StrokeKind::Inside);

            let inner = spec_r.shrink2(vec2(3.0, 3.0));
            // Horizontal dB lines (-24 dB, -48 dB)
            for &frac in &[0.33f32, 0.66] {
                let gy = inner.top() + frac * inner.height();
                p.line_segment(
                    [pos2(spec_r.left() + 1.0, gy), pos2(spec_r.right() - 1.0, gy)],
                    Stroke::new(1.0, FuiColors::GRID_MINOR),
                );
            }
            // Logarithmic frequency reference lines (100 Hz, 1 kHz, 10 kHz over 20 Hz..20 kHz)
            let log_min = 20.0f32.ln();
            let log_span = 20000.0f32.ln() - log_min;
            for &(hz, lbl, align_right) in &[
                (100.0f32, "100", false),
                (1000.0, "1K", false),
                (10000.0, "10K", true),
            ] {
                let u = ((hz.ln() - log_min) / log_span).clamp(0.0, 1.0);
                let gx = inner.left() + u * inner.width();
                p.line_segment(
                    [pos2(gx, spec_r.top() + 1.0), pos2(gx, spec_r.bottom() - 1.0)],
                    Stroke::new(1.0, FuiColors::GRID_MINOR),
                );
                let (tx, align) = if align_right {
                    (gx - 2.0, Align2::RIGHT_TOP)
                } else {
                    (gx + 2.0, Align2::LEFT_TOP)
                };
                p.text(
                    pos2(tx, spec_r.top() + 2.0),
                    align,
                    lbl,
                    font_regular(8.0),
                    FuiColors::TEXT_MUTED,
                );
            }

            let spec = &tel.analysis.spectrum64;
            if spec.len() >= 2 && tel.has_input {
                let n = spec.len();
                let mut xs = Vec::with_capacity(n);
                let mut ys = Vec::with_capacity(n);
                let mut y_bot = Vec::with_capacity(n);
                let mut col_top = Vec::with_capacity(n);
                let mut col_bot = Vec::with_capacity(n);
                let mut line_pts = Vec::with_capacity(n);
                let is_stft = active_idx == Some(1);

                for (i, &val) in spec.iter().enumerate() {
                    let x = inner.left() + (i as f32 / (n - 1) as f32) * inner.width();
                    let y = inner.bottom() - val.clamp(0.0, 1.0) * inner.height();
                    xs.push(x);
                    ys.push(y);
                    y_bot.push(inner.bottom());
                    if is_stft {
                        col_top.push(Color32::from_rgba_unmultiplied(235, 42, 60, 155));
                        col_bot.push(Color32::from_rgba_unmultiplied(120, 18, 28, 18));
                    } else {
                        col_top.push(Color32::from_rgba_unmultiplied(178, 198, 222, 130));
                        col_bot.push(Color32::from_rgba_unmultiplied(68, 84, 108, 14));
                    }
                    line_pts.push(pos2(x, y));
                }
                add_gradient_strip(p, &xs, &ys, &y_bot, &col_top, &col_bot);
                p.add(egui::Shape::line(
                    line_pts,
                    Stroke::new(
                        1.3,
                        if is_stft {
                            FuiColors::CRIMSON_GLOW
                        } else {
                            FuiColors::WAVE_CONTOUR
                        },
                    ),
                ));
            }
            p.text(
                pos2(body.left(), body.bottom()),
                Align2::LEFT_BOTTOM,
                "HANN 4096 · -72..0 dBFS",
                font_regular(10.0),
                FuiColors::TEXT_MUTED,
            );
        },
    );

    // -------------------- NODE 02: BAND-SPLIT (REAL DEFORMER 3-BAND PARSEVAL METERS) --------------------
    draw_node_box(
        n2,
        "02",
        "BAND-SPLIT",
        "3-BAND",
        active_idx == Some(2),
        &|p, body| {
            let top_txt = match tel.stage {
                RenderStage::Encoder { level, total_levels, channels, freq_bins } => {
                    format!("LVL {level}/{total_levels} · C={channels} F={freq_bins}")
                }
                _ => "LOW 359 · MID 201 · HI 56".into(),
            };
            p.text(body.min, Align2::LEFT_TOP, top_txt, font_regular(10.5), FuiColors::TEXT_SECONDARY);

            let box_r = Rect::from_min_max(
                pos2(body.left(), body.top() + 18.0),
                pos2(body.right(), body.bottom() - 16.0),
            );
            p.rect_filled(box_r, 0.0, FuiColors::VOID);
            p.rect_stroke(box_r, 0.0, Stroke::new(1.0, FuiColors::GRID_MAJOR), egui::StrokeKind::Inside);

            let inner = box_r.shrink2(vec2(6.0, 5.0));
            let row_h = (inner.height() / 3.0).max(12.0);
            let bands: [(&str, Color32, usize); 3] = [
                ("LO", FuiColors::CRIMSON_GLOW, 0),
                ("MD", FuiColors::TRACE_CYAN, 1),
                ("HI", FuiColors::WAVE_CONTOUR, 2),
            ];
            let lbl_w = 20.0;
            let db_w = 34.0;
            let bar_x0 = inner.left() + lbl_w;
            let bar_x1 = (inner.right() - db_w).max(bar_x0 + 24.0);

            for (ri, &(name, col, bi)) in bands.iter().enumerate() {
                let cy = inner.top() + (ri as f32 + 0.5) * row_h;
                p.text(
                    pos2(inner.left(), cy),
                    Align2::LEFT_CENTER,
                    name,
                    font_bold(9.5),
                    FuiColors::TEXT_SECONDARY,
                );
                let lvl = if tel.has_input {
                    tel.analysis.band_levels[bi].clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let bar_h = (row_h * 0.48).clamp(6.0, 11.0);
                let bar_r = Rect::from_min_max(
                    pos2(bar_x0, cy - bar_h * 0.5),
                    pos2(bar_x1, cy + bar_h * 0.5),
                );
                paint_segmented_meter(p, bar_r, 16, lvl, col);

                let db_txt = if tel.has_input && tel.analysis.band_db[bi] > -71.5 {
                    format!("{:>5.1}", tel.analysis.band_db[bi])
                } else {
                    " --.-".into()
                };
                p.text(
                    pos2(inner.right(), cy),
                    Align2::RIGHT_CENTER,
                    db_txt,
                    font_regular(9.5),
                    FuiColors::TEXT_SECONDARY,
                );
            }

            p.text(
                pos2(body.left(), body.bottom()),
                Align2::LEFT_BOTTOM,
                "0-3.9K · 3.9-12.5K · 22K",
                font_regular(10.0),
                FuiColors::TEXT_MUTED,
            );
        },
    );

    // -------------------- NODE 03: DE-MIX 12X (REAL BLOCK STACK + LIVE 12-SLOT MATRIX) --------------------
    draw_node_box(
        n3,
        "03",
        "DE-MIX 12X",
        tel.precision_tag,
        active_idx == Some(3),
        &|p, body| {
            let (l1, cur_layer, tot_layers) = match tel.stage {
                RenderStage::DeMix { layer, total_layers, fr, t, slot_width } => (
                    format!("BLK {layer:02}/{total_layers:02} · {fr}x{t}x{slot_width}"),
                    *layer,
                    *total_layers,
                ),
                _ => (
                    format!("{} · {} BLOCKS", tel.model_name, tel.model_layers),
                    0,
                    tel.model_layers.max(1),
                ),
            };
            p.text(body.min, Align2::LEFT_TOP, l1, font_regular(10.5), FuiColors::TEXT_SECONDARY);

            let vis_r = Rect::from_min_max(
                pos2(body.left(), body.top() + 18.0),
                pos2(body.right(), body.bottom() - 16.0),
            );
            p.rect_filled(vis_r, 0.0, FuiColors::VOID);
            p.rect_stroke(vis_r, 0.0, Stroke::new(1.0, FuiColors::GRID_MAJOR), egui::StrokeKind::Inside);
            let inner = vis_r.shrink(5.0);

            // Split cleanly: Left 38% = Real Transformer Block Stack, Right 62% = Real 3x4 12-Slot Mask
            let split_x = inner.left() + (inner.width() * 0.36).floor();
            let blk_r = Rect::from_min_max(inner.min, pos2(split_x - 4.0, inner.bottom()));
            let slot_r = Rect::from_min_max(pos2(split_x + 4.0, inner.top()), inner.max);
            p.line_segment(
                [pos2(split_x, vis_r.top() + 1.0), pos2(split_x, vis_r.bottom() - 1.0)],
                Stroke::new(1.0, FuiColors::GRID_MAJOR),
            );

            // Left: Actual N transformer layers (6 for S, 12 for M, 8 for Paper)
            let n_blk = tot_layers.clamp(1, 12);
            let bgap = 2.0;
            let bh = ((blk_r.height() - bgap * (n_blk - 1) as f32) / n_blk as f32).max(2.0);
            for b in 0..n_blk {
                let y = blk_r.top() + b as f32 * (bh + bgap);
                let r = Rect::from_min_size(pos2(blk_r.left(), y), vec2(blk_r.width(), bh));
                let idx1 = b + 1;
                let (fill, stroke) = if active_idx == Some(3) && idx1 == cur_layer {
                    (FuiColors::CRIMSON_GLOW, Color32::WHITE)
                } else if (active_idx == Some(3) && idx1 < cur_layer)
                    || active_idx.is_some_and(|a| a > 3)
                {
                    (FuiColors::CRIMSON_DIM, FuiColors::CRIMSON)
                } else {
                    (Color32::from_rgb(20, 23, 29), FuiColors::GRID_MAJOR)
                };
                p.rect_filled(r, 0.0, fill);
                p.rect_stroke(r, 0.0, Stroke::new(1.0, stroke), egui::StrokeKind::Inside);
            }

            // Right: Live 4x3 matrix of the 12 DeFormer stem slots synced to Panel 03 & active decode
            const SLOT_CODES: [&str; 12] = [
                "DRM", "BAS", "VOX", "PNO", "ACG", "EGT", "WND", "PRC", "KEY", "SIT", "SFX", "STR",
            ];
            let cols = 4usize;
            let rows = 3usize;
            let sgap = 2.0;
            let cw = ((slot_r.width() - sgap * (cols - 1) as f32) / cols as f32).floor().max(12.0);
            let ch = ((slot_r.height() - sgap * (rows - 1) as f32) / rows as f32).floor().max(10.0);
            let grid_w = cw * cols as f32 + sgap * (cols - 1) as f32;
            let grid_h = ch * rows as f32 + sgap * (rows - 1) as f32;
            let gx0 = slot_r.center().x - grid_w * 0.5;
            let gy0 = slot_r.center().y - grid_h * 0.5;

            for k in 0..12 {
                let c = k % cols;
                let r = k / cols;
                let cr = Rect::from_min_size(
                    pos2(gx0 + c as f32 * (cw + sgap), gy0 + r as f32 * (ch + sgap)),
                    vec2(cw, ch),
                );
                let enabled = tel.active_slots[k];
                let is_dec = decoded_slot_cur == Some(k);
                let is_hot = tel.stem_peaks[k] > 0.05;
                let (fill, stroke, fg) = if is_dec {
                    (FuiColors::CRIMSON, FuiColors::CRIMSON_GLOW, Color32::WHITE)
                } else if is_hot {
                    (FuiColors::CRIMSON_DIM, FuiColors::CRIMSON, Color32::WHITE)
                } else if enabled {
                    (Color32::from_rgb(24, 28, 36), FuiColors::BORDER, FuiColors::TEXT_PRIMARY)
                } else {
                    (Color32::from_rgb(11, 13, 17), FuiColors::GRID_MINOR, FuiColors::TEXT_MUTED)
                };
                p.rect_filled(cr, 0.0, fill);
                p.rect_stroke(cr, 0.0, Stroke::new(1.0, stroke), egui::StrokeKind::Inside);
                if cw >= 20.0 && ch >= 11.0 {
                    p.text(cr.center(), Align2::CENTER_CENTER, SLOT_CODES[k], font_regular(8.0), fg);
                }
            }

            let bot_txt = if active_idx == Some(3) {
                format!("AXIAL ROPE · LAYER {cur_layer}/{tot_layers}")
            } else {
                "AXIAL ROPE · Q-TILED <96MB".into()
            };
            p.text(pos2(body.left(), body.bottom()), Align2::LEFT_BOTTOM, bot_txt, font_regular(10.0), FuiColors::TEXT_MUTED);
        },
    );

    // -------------------- NODE 04: FUSION+UP (REAL STEREO GONIOMETER + PHASE CORRELATION) --------------------
    let node4_tag = match tel.stage {
        RenderStage::DecodeSlot { stage, total_stages, .. } => format!("STG {stage}/{total_stages}"),
        _ if tel.has_input && tel.analysis.has_signal => format!("{:+.2}", tel.analysis.correlation),
        _ => "M/S".into(),
    };
    draw_node_box(
        n4,
        "04",
        "FUSION+UP",
        &node4_tag,
        active_idx == Some(4),
        &|p, body| {
            let l1 = match tel.stage {
                RenderStage::DecodeSlot { slot_name, done_slots, total_slots, stage, total_stages, .. } => {
                    format!("{} {}/{total_slots} · STG {stage}/{total_stages}", slot_name.to_uppercase(), done_slots + 1)
                }
                _ => "STEREO PHASE · SKIP FUSION".into(),
            };
            p.text(body.min, Align2::LEFT_TOP, l1, font_regular(10.5), FuiColors::TEXT_SECONDARY);

            let scope = Rect::from_min_max(
                pos2(body.left(), body.top() + 18.0),
                pos2(body.right(), body.bottom() - 16.0),
            );
            p.rect_filled(scope, 0.0, FuiColors::VOID);
            p.rect_stroke(scope, 0.0, Stroke::new(1.0, FuiColors::GRID_MAJOR), egui::StrokeKind::Inside);

            let inner = scope.shrink(4.0);
            // Right strip: vertical phase correlation meter (+1 .. 0 .. -1)
            let corr_w = 22.0;
            let gonio_r = Rect::from_min_max(inner.min, pos2((inner.right() - corr_w - 4.0).max(inner.left() + 24.0), inner.bottom()));
            let corr_r = Rect::from_min_max(pos2(gonio_r.right() + 5.0, inner.top()), inner.max);

            // Real Polar Stereo Goniometer (M vertical, S horizontal, L/R ±45°)
            let center = gonio_r.center();
            let rad = (gonio_r.width().min(gonio_r.height()) * 0.46).max(10.0);
            p.circle_stroke(center, rad, Stroke::new(1.0, FuiColors::BORDER));
            p.circle_stroke(center, rad * 0.5, Stroke::new(1.0, FuiColors::GRID_MINOR));
            let diag = rad * 0.7071;
            p.line_segment(
                [center + vec2(-diag, -diag), center + vec2(diag, diag)],
                Stroke::new(1.0, FuiColors::GRID_MAJOR),
            );
            p.line_segment(
                [center + vec2(diag, -diag), center + vec2(-diag, diag)],
                Stroke::new(1.0, FuiColors::GRID_MAJOR),
            );
            p.line_segment(
                [center + vec2(0.0, -rad), center + vec2(0.0, rad)],
                Stroke::new(1.0, FuiColors::GRID_MINOR),
            );
            p.text(pos2(center.x - diag - 2.0, center.y - diag), Align2::RIGHT_CENTER, "L", font_regular(8.0), FuiColors::TEXT_MUTED);
            p.text(pos2(center.x + diag + 2.0, center.y - diag), Align2::LEFT_CENTER, "R", font_regular(8.0), FuiColors::TEXT_MUTED);

            if tel.has_input && tel.analysis.goniometer.len() >= 2 {
                let pts: Vec<Pos2> = tel
                    .analysis
                    .goniometer
                    .iter()
                    .map(|&(s, m)| {
                        pos2(
                            center.x + s.clamp(-1.0, 1.0) * rad,
                            center.y - m.clamp(-1.0, 1.0) * rad,
                        )
                    })
                    .collect();
                p.add(egui::Shape::line(
                    pts.clone(),
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(104, 168, 218, 125)),
                ));
                for pt in pts.iter().step_by(2) {
                    p.rect_filled(
                        Rect::from_center_size(*pt, vec2(1.8, 1.8)),
                        0.0,
                        Color32::from_rgba_unmultiplied(235, 242, 250, 200),
                    );
                }
            }

            // Right: Real Pearson Phase Correlation vertical gauge (+1 top, 0 mid, -1 bottom)
            let bar_x = corr_r.left() + 2.0;
            let bar_w = 7.0;
            let bar_rect = Rect::from_min_max(pos2(bar_x, corr_r.top() + 2.0), pos2(bar_x + bar_w, corr_r.bottom() - 2.0));
            p.rect_filled(bar_rect, 0.0, Color32::from_rgb(16, 18, 23));
            p.rect_stroke(bar_rect, 0.0, Stroke::new(1.0, FuiColors::GRID_MAJOR), egui::StrokeKind::Inside);
            let cy = bar_rect.center().y;
            p.line_segment([pos2(bar_rect.left(), cy), pos2(bar_rect.right(), cy)], Stroke::new(1.0, FuiColors::BORDER));
            if tel.has_input && tel.analysis.has_signal {
                let c = tel.analysis.correlation.clamp(-1.0, 1.0);
                let y_val = cy - c * (bar_rect.height() * 0.48);
                let fill_r = Rect::from_min_max(
                    pos2(bar_rect.left() + 1.0, y_val.min(cy)),
                    pos2(bar_rect.right() - 1.0, y_val.max(cy)),
                );
                let col = if c >= 0.0 { FuiColors::TRACE_CYAN } else { FuiColors::CRIMSON_GLOW };
                p.rect_filled(fill_r, 0.0, col);
            }
            p.text(pos2(corr_r.right(), bar_rect.top()), Align2::RIGHT_TOP, "+1", font_regular(8.0), FuiColors::TEXT_MUTED);
            p.text(pos2(corr_r.right(), cy), Align2::RIGHT_CENTER, "0", font_regular(8.0), FuiColors::TEXT_MUTED);
            p.text(pos2(corr_r.right(), bar_rect.bottom()), Align2::RIGHT_BOTTOM, "-1", font_regular(8.0), FuiColors::TEXT_MUTED);

            p.text(
                pos2(body.left(), body.bottom()),
                Align2::LEFT_BOTTOM,
                "TIME-ATTN · PER-SLOT UP",
                font_regular(10.0),
                FuiColors::TEXT_MUTED,
            );
        },
    );

    // -------------------- NODE 05: STEM BUS (REAL 12-STEM OUTPUT ENERGY & DECODE BUS) --------------------
    draw_node_box(
        n5,
        "05",
        "STEM BUS",
        &format!("{:02}/12", tel.active_slots.iter().filter(|&&b| b).count()),
        active_idx == Some(5),
        &|p, body| {
            let prog = if tel.total_windows > 0 {
                tel.window_idx as f32 / tel.total_windows as f32
            } else {
                0.0
            };
            let l1 = if tel.is_running {
                format!("OLA {:>3.0}% · WIN {}/{}", prog * 100.0, tel.window_idx, tel.total_windows)
            } else if tel.has_stems {
                format!("SEPARATED · {}", tel.output_fmt_tag)
            } else {
                format!(
                    "{:02}/12 ARMED · {}",
                    tel.active_slots.iter().filter(|&&b| b).count(),
                    tel.output_fmt_tag
                )
            };
            p.text(body.min, Align2::LEFT_TOP, l1, font_regular(10.5), FuiColors::TEXT_SECONDARY);

            let bus_r = Rect::from_min_max(
                pos2(body.left(), body.top() + 18.0),
                pos2(body.right(), body.bottom() - 16.0),
            );
            p.rect_filled(bus_r, 0.0, FuiColors::VOID);
            p.rect_stroke(bus_r, 0.0, Stroke::new(1.0, FuiColors::GRID_MAJOR), egui::StrokeKind::Inside);

            let inner = bus_r.shrink2(vec2(5.0, 4.0));
            let gap = 2.0;
            let bw = ((inner.width() - gap * 11.0) / 12.0).floor().max(4.0);
            let total_w = bw * 12.0 + gap * 11.0;
            let x_start = inner.center().x - total_w * 0.5;
            let label_h = 10.0;
            let meter_bot = inner.bottom() - label_h;
            let meter_h = (meter_bot - inner.top()).max(10.0);

            for k in 0..12 {
                let x = x_start + k as f32 * (bw + gap);
                let enabled = tel.active_slots[k];
                // Subtle channel track rail
                let track = Rect::from_min_max(pos2(x, inner.top()), pos2(x + bw, meter_bot));
                p.rect_filled(track, 0.0, Color32::from_rgb(14, 16, 21));

                // REAL level only: live stem peak when playing, real stem RMS when separated,
                // real decode completion while running, or honest 3px armed pin before separation!
                let (lvl, col) = if tel.stem_peaks[k] > 0.002 {
                    let db = 20.0 * tel.stem_peaks[k].log10();
                    let norm = ((db + 54.0) / 54.0).clamp(0.05, 1.0);
                    (norm, FuiColors::CRIMSON_GLOW)
                } else if tel.has_stems && tel.stem_rms[k] > 0.0005 {
                    let db = 20.0 * tel.stem_rms[k].log10();
                    let norm = ((db + 54.0) / 54.0).clamp(0.06, 1.0);
                    (norm, FuiColors::WAVE_RMS)
                } else if tel.is_running && enabled {
                    if decoded_slot_cur == Some(k) {
                        (1.0, FuiColors::CRIMSON_GLOW)
                    } else if k < done_slots {
                        (0.65, FuiColors::CRIMSON)
                    } else {
                        (0.0, FuiColors::GRID_MAJOR)
                    }
                } else {
                    (0.0, FuiColors::GRID_MAJOR)
                };

                if lvl > 0.0 {
                    let bh = (lvl * meter_h).max(2.0);
                    p.rect_filled(
                        Rect::from_min_max(pos2(x, meter_bot - bh), pos2(x + bw, meter_bot)),
                        0.0,
                        col,
                    );
                } else if enabled {
                    // Honest armed target pin (3px status LED at base — NOT a fake audio bar!)
                    p.rect_filled(
                        Rect::from_min_max(pos2(x, meter_bot - 3.0), pos2(x + bw, meter_bot)),
                        0.0,
                        FuiColors::BORDER_BRIGHT,
                    );
                }

                p.text(
                    pos2(x + bw * 0.5, inner.bottom()),
                    Align2::CENTER_BOTTOM,
                    format!("{:X}", k + 1),
                    font_regular(7.5),
                    if enabled {
                        FuiColors::TEXT_SECONDARY
                    } else {
                        FuiColors::GRID_MAJOR
                    },
                );
            }

            p.text(
                pos2(body.left(), body.bottom()),
                Align2::LEFT_BOTTOM,
                "ISTFT · HANN OVERLAP-ADD",
                font_regular(10.0),
                FuiColors::TEXT_MUTED,
            );
        },
    );
}

pub enum ScopeInteraction {
    None,
    Seek(f32),
}

/// Build a smooth GPU-interpolated vertical-gradient polygon mesh between two `y` curves.
fn add_gradient_strip(
    painter: &Painter,
    xs: &[f32],
    y_outer: &[f32],
    y_inner: &[f32],
    col_outer: &[Color32],
    col_inner: &[Color32],
) {
    let n = xs.len();
    if n < 2 {
        return;
    }
    let mut mesh = egui::Mesh::default();
    mesh.vertices.reserve(n * 2);
    mesh.indices.reserve((n - 1) * 6);
    for i in 0..n {
        mesh.colored_vertex(pos2(xs[i], y_outer[i]), col_outer[i]);
        mesh.colored_vertex(pos2(xs[i], y_inner[i]), col_inner[i]);
    }
    for i in 0..(n - 1) {
        let a = (i * 2) as u32;
        let b = a + 1;
        let c = a + 2;
        let d = a + 3;
        mesh.add_triangle(a, b, c);
        mesh.add_triangle(b, d, c);
    }
    painter.add(egui::Shape::mesh(mesh));
}

/// Draw a sleek GPU-shaded mini stem waveform inside a mixer row (no 1px comb artifacts).
pub fn paint_mini_stem_waveform(
    painter: &Painter,
    rect: Rect,
    peaks: &[f32],
    playhead: f32,
    mute: bool,
    solo: bool,
) {
    if peaks.len() < 2 {
        return;
    }
    let inner = rect.shrink2(vec2(1.0, 2.0));
    let mid = inner.center().y;
    let half = inner.height() * 0.46;
    let steps = ((inner.width() / 2.5).round() as usize).clamp(16, peaks.len());
    let n = peaks.len();

    let mut xs = Vec::with_capacity(steps);
    let mut y_top = Vec::with_capacity(steps);
    let mut y_bot = Vec::with_capacity(steps);
    let mut y_mid = Vec::with_capacity(steps);
    let mut col_out = Vec::with_capacity(steps);
    let mut col_in = Vec::with_capacity(steps);

    let (base_out, base_in, rim_col) = if mute {
        (
            Color32::from_rgba_unmultiplied(64, 72, 84, 85),
            Color32::from_rgba_unmultiplied(46, 52, 62, 55),
            Color32::from_rgba_unmultiplied(90, 98, 112, 110),
        )
    } else if solo {
        (
            Color32::from_rgba_unmultiplied(235, 42, 60, 175),
            Color32::from_rgba_unmultiplied(155, 22, 36, 95),
            Color32::from_rgba_unmultiplied(255, 110, 122, 220),
        )
    } else {
        (
            Color32::from_rgba_unmultiplied(195, 208, 224, 150),
            Color32::from_rgba_unmultiplied(125, 140, 160, 72),
            Color32::from_rgba_unmultiplied(228, 236, 246, 185),
        )
    };

    for s in 0..steps {
        let i0 = (s * n) / steps;
        let i1 = (((s + 1) * n) / steps).max(i0 + 1).min(n);
        let mut pk = 0.0f32;
        for &v in &peaks[i0..i1] {
            if v > pk {
                pk = v;
            }
        }
        let x = inner.left() + (s as f32 / (steps - 1) as f32) * inner.width();
        let h = (pk.clamp(0.0, 1.0) * half).max(0.5);
        xs.push(x);
        y_top.push(mid - h);
        y_bot.push(mid + h);
        y_mid.push(mid);
        col_out.push(base_out);
        col_in.push(base_in);
    }

    add_gradient_strip(painter, &xs, &y_top, &y_mid, &col_out, &col_in);
    add_gradient_strip(painter, &xs, &y_mid, &y_bot, &col_in, &col_out);

    let top_line: Vec<Pos2> = xs.iter().zip(&y_top).map(|(&x, &y)| pos2(x, y)).collect();
    let bot_line: Vec<Pos2> = xs.iter().zip(&y_bot).map(|(&x, &y)| pos2(x, y)).collect();
    painter.add(egui::Shape::line(top_line, Stroke::new(1.0, rim_col)));
    painter.add(egui::Shape::line(bot_line, Stroke::new(1.0, rim_col)));

    let px = inner.left() + playhead.clamp(0.0, 1.0) * inner.width();
    painter.line_segment(
        [pos2(px, rect.top() + 1.0), pos2(px, rect.bottom() - 1.0)],
        Stroke::new(1.5, FuiColors::CRIMSON_GLOW),
    );
}

/// Studio-grade GPU-shaded Peak + RMS + Crimson Ceiling + 3-Band Spectral FUI Waveform Scope:
/// - Smooth hardware-interpolated `egui::Mesh` polygon layers (zero 1px comb artifacts)
/// - Dedicated right dB ruler gutter (never collides with waveform peaks)
/// - Synchronized 3-band spectral energy strip (LO / MD / HI) underneath
/// - Hover crosshair with live timestamp & dBFS readout
/// - Click/drag to seek; drag top crimson IN/OUT flags to trim
pub fn paint_detailed_waveform(
    ui: &mut egui::Ui,
    size: Vec2,
    wave: &WaveformData,
    trim_start: &mut f32,
    trim_end: &mut f32,
    playhead_frac: f32,
    duration_secs: f64,
    drag_handle_id: egui::Id,
) -> ScopeInteraction {
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());
    let p = ui.painter_at(rect);

    let ruler_h = 21.0;
    let gutter_w = 38.0;
    let spec_strip_h = 20.0;

    let main_right = (rect.right() - gutter_w).max(rect.left() + 80.0);
    let wave_rect = Rect::from_min_max(
        pos2(rect.left(), rect.top() + ruler_h),
        pos2(main_right, (rect.bottom() - spec_strip_h).max(rect.top() + ruler_h + 40.0)),
    );
    let spec_rect = Rect::from_min_max(
        pos2(rect.left(), wave_rect.bottom()),
        pos2(main_right, rect.bottom()),
    );
    let gutter_rect = Rect::from_min_max(
        pos2(main_right, rect.top() + ruler_h),
        rect.max,
    );

    // 1. Deep obsidian tactical grid in main wave area
    paint_tactical_grid(&p, wave_rect, 24.0, false);
    p.rect_filled(spec_rect, 0.0, Color32::from_rgb(8, 9, 12));
    p.rect_filled(gutter_rect, 0.0, Color32::from_rgb(10, 11, 15));

    // Top time ruler strip across full width
    p.rect_filled(
        Rect::from_min_size(rect.min, vec2(rect.width(), ruler_h)),
        0.0,
        FuiColors::HEADER,
    );
    p.line_segment(
        [pos2(rect.left(), wave_rect.top()), pos2(rect.right(), wave_rect.top())],
        Stroke::new(1.0, FuiColors::BORDER),
    );
    p.line_segment(
        [pos2(rect.left(), spec_rect.top()), pos2(rect.right(), spec_rect.top())],
        Stroke::new(1.0, FuiColors::GRID_MAJOR),
    );
    p.line_segment(
        [pos2(main_right, rect.top()), pos2(main_right, rect.bottom())],
        Stroke::new(1.0, FuiColors::GRID_MAJOR),
    );
    // Ruler unit label in right gutter header
    p.text(
        pos2(main_right + gutter_w * 0.5, rect.top() + ruler_h * 0.5),
        Align2::CENTER_CENTER,
        "dBFS",
        font_bold(9.5),
        FuiColors::TEXT_MUTED,
    );

    // 2. Horizontal dB reference rails & clean right-gutter scale marks
    let mid_y = wave_rect.center().y;
    let half_h = wave_rect.height() * 0.45;
    p.line_segment(
        [pos2(wave_rect.left(), mid_y), pos2(wave_rect.right(), mid_y)],
        Stroke::new(1.0, FuiColors::GRID_MAJOR),
    );
    p.text(
        pos2(main_right + gutter_w - 5.0, mid_y),
        Align2::RIGHT_CENTER,
        "-∞",
        font_regular(9.5),
        FuiColors::TEXT_MUTED,
    );

    // -0.3 dBFS true-peak mastering ceiling rail (subtle crimson reference) + -6 dB + -12 dB rails
    let ceil_amp = 0.96605f32; // 10^(-0.3 / 20)
    let ceil_dy = ceil_amp * half_h;
    for y in [mid_y - ceil_dy, mid_y + ceil_dy] {
        p.line_segment(
            [pos2(wave_rect.left(), y), pos2(wave_rect.right(), y)],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(150, 28, 40, 85)),
        );
    }
    p.text(
        pos2(main_right + gutter_w - 5.0, mid_y - ceil_dy + 2.0),
        Align2::RIGHT_CENTER,
        "-0.3",
        font_regular(8.5),
        Color32::from_rgb(205, 76, 88),
    );

    for &(amp, lbl) in &[(0.50f32, "-6"), (0.25f32, "-12")] {
        let dy = amp * half_h;
        for y in [mid_y - dy, mid_y + dy] {
            p.line_segment(
                [pos2(wave_rect.left(), y), pos2(wave_rect.right(), y)],
                Stroke::new(1.0, FuiColors::GRID_MINOR),
            );
            p.line_segment(
                [pos2(main_right, y), pos2(main_right + 4.0, y)],
                Stroke::new(1.0, FuiColors::BORDER),
            );
        }
        p.text(
            pos2(main_right + gutter_w - 5.0, mid_y - dy),
            Align2::RIGHT_CENTER,
            lbl,
            font_regular(9.0),
            FuiColors::TEXT_MUTED,
        );
        p.text(
            pos2(main_right + gutter_w - 5.0, mid_y + dy),
            Align2::RIGHT_CENTER,
            lbl,
            font_regular(9.0),
            FuiColors::TEXT_MUTED,
        );
    }
    p.text(
        pos2(main_right + gutter_w * 0.5, spec_rect.center().y),
        Align2::CENTER_CENTER,
        "BAND",
        font_regular(8.5),
        FuiColors::TEXT_MUTED,
    );

    // 3. Time ruler ticks (major + minor sub-ticks)
    if duration_secs > 0.0 {
        let major_ticks = 6usize;
        let minor_per_major = 4usize;
        let total_minor = major_ticks * minor_per_major;
        for m in 1..total_minor {
            let frac = m as f32 / total_minor as f32;
            let x = wave_rect.left() + frac * wave_rect.width();
            let is_major = m % minor_per_major == 0;
            let tick_h = if is_major { 6.0 } else { 3.0 };
            p.line_segment(
                [pos2(x, rect.top() + ruler_h - tick_h), pos2(x, rect.top() + ruler_h)],
                Stroke::new(1.0, if is_major { FuiColors::BORDER_BRIGHT } else { FuiColors::GRID_MAJOR }),
            );
            if is_major {
                p.text(
                    pos2(x + 4.0, rect.top() + ruler_h * 0.48),
                    Align2::LEFT_CENTER,
                    format_time(frac as f64 * duration_secs),
                    font_regular(10.0),
                    FuiColors::TEXT_SECONDARY,
                );
            }
        }
    }

    let x_in = wave_rect.left() + (*trim_start) * wave_rect.width();
    let x_out = wave_rect.left() + (*trim_end) * wave_rect.width();
    let x_play = wave_rect.left() + playhead_frac.clamp(0.0, 1.0) * wave_rect.width();

    // 4. GPU-Shaded Layered Polygon Waveform + Crimson Peak-Ceiling Glow + 3-Band Spectral Ribbon
    let n = wave.peaks.len();
    if n >= 2 {
        let px_w = wave_rect.width().max(2.0);
        // Smooth ~2.0 logical px vertex stride eliminates 1px comb moiré while keeping every transient crisp
        let steps = ((px_w / 2.0).round() as usize).clamp(32, n);

        let mut xs = Vec::with_capacity(steps);
        let mut raw_pos = Vec::with_capacity(steps);
        let mut raw_neg = Vec::with_capacity(steps);
        let mut raw_rms = Vec::with_capacity(steps);
        let mut b_lo = Vec::with_capacity(steps);
        let mut b_md = Vec::with_capacity(steps);
        let mut b_hi = Vec::with_capacity(steps);

        for s in 0..steps {
            let i0 = (s * n) / steps;
            let i1 = (((s + 1) * n) / steps).max(i0 + 1).min(n);
            let mut p_pos = 0.0f32;
            let mut p_neg = 0.0f32;
            let mut r_sum = 0.0f32;
            let mut lo_max = 0.0f32;
            let mut md_max = 0.0f32;
            let mut hi_max = 0.0f32;
            let cnt = (i1 - i0).max(1) as f32;
            for i in i0..i1 {
                let pp = wave.pos_peaks.get(i).copied().unwrap_or(wave.peaks[i]);
                let pn = wave.neg_peaks.get(i).copied().unwrap_or(wave.peaks[i]);
                p_pos = p_pos.max(pp);
                p_neg = p_neg.max(pn);
                r_sum += wave.rms.get(i).copied().unwrap_or(0.0);
                lo_max = lo_max.max(wave.band_low.get(i).copied().unwrap_or(0.0));
                md_max = md_max.max(wave.band_mid.get(i).copied().unwrap_or(0.0));
                hi_max = hi_max.max(wave.band_high.get(i).copied().unwrap_or(0.0));
            }
            let x = wave_rect.left() + (s as f32 / (steps - 1) as f32) * px_w;
            xs.push(x);
            raw_pos.push(p_pos.clamp(0.0, 1.0));
            raw_neg.push(p_neg.clamp(0.0, 1.0));
            raw_rms.push((r_sum / cnt).clamp(0.0, 1.0));
            b_lo.push(lo_max.clamp(0.0, 1.0));
            b_md.push(md_max.clamp(0.0, 1.0));
            b_hi.push(hi_max.clamp(0.0, 1.0));
        }

        // Gentle 3-tap binomial smoothing ONLY on RMS inner core so loudness flows like liquid glass
        let mut smooth_rms = vec![0.0f32; steps];
        for i in 0..steps {
            let l = raw_rms[i.saturating_sub(1)];
            let c = raw_rms[i];
            let r = raw_rms[(i + 1).min(steps - 1)];
            smooth_rms[i] = (0.20 * l + 0.60 * c + 0.20 * r).min(raw_pos[i].max(raw_neg[i]));
        }

        let mut y_peak_top = Vec::with_capacity(steps);
        let mut y_peak_bot = Vec::with_capacity(steps);
        let mut y_rms_top = Vec::with_capacity(steps);
        let mut y_rms_bot = Vec::with_capacity(steps);
        let y_mid_vec = vec![mid_y; steps];

        let mut col_pk_out = Vec::with_capacity(steps);
        let mut col_pk_in = Vec::with_capacity(steps);
        let mut col_rms_out = Vec::with_capacity(steps);
        let mut col_rms_in = Vec::with_capacity(steps);

        // Hot ceiling crimson cap vectors (above -3 dBFS), independent for top & bottom
        let mut y_hot_top = Vec::with_capacity(steps);
        let mut y_hot_top_base = Vec::with_capacity(steps);
        let mut col_hot_top_tip = Vec::with_capacity(steps);
        let mut col_hot_top_base = Vec::with_capacity(steps);

        let mut y_hot_bot = Vec::with_capacity(steps);
        let mut y_hot_bot_base = Vec::with_capacity(steps);
        let mut col_hot_bot_tip = Vec::with_capacity(steps);
        let mut col_hot_bot_base = Vec::with_capacity(steps);

        for i in 0..steps {
            let x = xs[i];
            let in_sel = x >= x_in && x <= x_out;
            let played = duration_secs > 0.0 && playhead_frac > 0.001 && x <= x_play;

            let hp = (raw_pos[i] * half_h).max(0.8);
            let hn = (raw_neg[i] * half_h).max(0.8);
            let hr = (smooth_rms[i] * half_h).max(0.5);

            y_peak_top.push(mid_y - hp);
            y_peak_bot.push(mid_y + hn);
            y_rms_top.push(mid_y - hr);
            y_rms_bot.push(mid_y + hr);

            if in_sel {
                if played {
                    col_pk_out.push(Color32::from_rgba_unmultiplied(196, 212, 232, 128));
                    col_pk_in.push(Color32::from_rgba_unmultiplied(104, 122, 148, 44));
                    col_rms_out.push(Color32::from_rgba_unmultiplied(245, 250, 255, 205));
                    col_rms_in.push(Color32::from_rgba_unmultiplied(195, 212, 232, 152));
                } else {
                    col_pk_out.push(Color32::from_rgba_unmultiplied(166, 182, 204, 108));
                    col_pk_in.push(Color32::from_rgba_unmultiplied(78, 94, 118, 34));
                    col_rms_out.push(Color32::from_rgba_unmultiplied(226, 234, 245, 178));
                    col_rms_in.push(Color32::from_rgba_unmultiplied(168, 184, 206, 126));
                }
            } else {
                col_pk_out.push(Color32::from_rgba_unmultiplied(64, 72, 86, 52));
                col_pk_in.push(Color32::from_rgba_unmultiplied(36, 42, 52, 20));
                col_rms_out.push(Color32::from_rgba_unmultiplied(88, 98, 114, 72));
                col_rms_in.push(Color32::from_rgba_unmultiplied(56, 64, 76, 44));
            }

            // Crimson overshoot cap wherever peak crosses -0.3 dBFS
            let ceil_y_top = mid_y - ceil_dy;
            let ceil_y_bot = mid_y + ceil_dy;
            if in_sel && raw_pos[i] > ceil_amp {
                y_hot_top.push(mid_y - hp);
                y_hot_top_base.push(ceil_y_top);
                col_hot_top_tip.push(Color32::from_rgba_unmultiplied(245, 34, 52, 235));
                col_hot_top_base.push(Color32::from_rgba_unmultiplied(230, 30, 48, 150));
            } else {
                y_hot_top.push(ceil_y_top);
                y_hot_top_base.push(ceil_y_top);
                col_hot_top_tip.push(Color32::TRANSPARENT);
                col_hot_top_base.push(Color32::TRANSPARENT);
            }
            if in_sel && raw_neg[i] > ceil_amp {
                y_hot_bot.push(mid_y + hn);
                y_hot_bot_base.push(ceil_y_bot);
                col_hot_bot_tip.push(Color32::from_rgba_unmultiplied(245, 34, 52, 235));
                col_hot_bot_base.push(Color32::from_rgba_unmultiplied(230, 30, 48, 150));
            } else {
                y_hot_bot.push(ceil_y_bot);
                y_hot_bot_base.push(ceil_y_bot);
                col_hot_bot_tip.push(Color32::TRANSPARENT);
                col_hot_bot_base.push(Color32::TRANSPARENT);
            }
        }

        // Layer 1: Smooth translucent peak silhouette mesh
        add_gradient_strip(&p, &xs, &y_peak_top, &y_mid_vec, &col_pk_out, &col_pk_in);
        add_gradient_strip(&p, &xs, &y_mid_vec, &y_peak_bot, &col_pk_in, &col_pk_out);

        // Layer 2: Smooth luminous RMS energy core mesh
        add_gradient_strip(&p, &xs, &y_rms_top, &y_mid_vec, &col_rms_out, &col_rms_in);
        add_gradient_strip(&p, &xs, &y_mid_vec, &y_rms_bot, &col_rms_in, &col_rms_out);

        // Layer 3: Subtle crimson peak-ceiling highlight tips above -3 dBFS
        add_gradient_strip(
            &p,
            &xs,
            &y_hot_top,
            &y_hot_top_base,
            &col_hot_top_tip,
            &col_hot_top_base,
        );
        add_gradient_strip(
            &p,
            &xs,
            &y_hot_bot_base,
            &y_hot_bot,
            &col_hot_bot_base,
            &col_hot_bot_tip,
        );

        // Layer 4: Delicate anti-aliased outer contour rim + crisp zero-axis hairline
        let top_pts: Vec<Pos2> = xs.iter().zip(&y_peak_top).map(|(&x, &y)| pos2(x, y)).collect();
        let bot_pts: Vec<Pos2> = xs.iter().zip(&y_peak_bot).map(|(&x, &y)| pos2(x, y)).collect();
        p.add(egui::Shape::line(
            top_pts,
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(228, 236, 248, 165)),
        ));
        p.add(egui::Shape::line(
            bot_pts,
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(180, 194, 212, 130)),
        ));
        p.line_segment(
            [pos2(wave_rect.left(), mid_y), pos2(wave_rect.right(), mid_y)],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 42)),
        );

        // Layer 5: Synchronized 3-lane FUI Spectral Energy Ribbon (HI / MID / LOW)
        let inner_sp = spec_rect.shrink2(vec2(1.0, 2.0));
        let lane_h = ((inner_sp.height() - 2.0) / 3.0).max(3.0);
        let lanes: [(&[f32], (u8, u8, u8)); 3] = [
            (&b_hi, (226, 236, 248)), // Highs: crisp silver-white
            (&b_md, (104, 168, 218)), // Mids: technical ice-cyan
            (&b_lo, (224, 42, 58)),   // Lows: crimson sub energy
        ];
        let seg_w = (inner_sp.width() / steps as f32).max(1.5);
        for (li, (vals, (r_c, g_c, b_c))) in lanes.iter().enumerate() {
            let ly = inner_sp.top() + li as f32 * (lane_h + 1.0);
            for (s, &v) in vals.iter().enumerate() {
                if v < 0.04 {
                    continue;
                }
                let x0 = inner_sp.left() + (s as f32 / steps as f32) * inner_sp.width();
                let in_sel = x0 >= x_in && x0 <= x_out;
                let alpha = ((v.powf(0.85) * if in_sel { 215.0 } else { 70.0 }) as u8).max(10);
                p.rect_filled(
                    Rect::from_min_size(pos2(x0, ly), vec2(seg_w + 0.5, lane_h)),
                    0.0,
                    Color32::from_rgba_unmultiplied(*r_c, *g_c, *b_c, alpha),
                );
            }
        }
    } else {
        p.text(
            wave_rect.center(),
            Align2::CENTER_CENTER,
            "NO SIGNAL // DROP AUDIO OR VIDEO FILE",
            font_bold(12.0),
            FuiColors::TEXT_MUTED,
        );
    }

    // 5. Trim exclusion veils + crisp crimson IN/OUT brackets (only when media is loaded)
    if duration_secs > 0.0 {
        if x_in > wave_rect.left() + 1.0 {
            p.rect_filled(
                Rect::from_min_max(wave_rect.min, pos2(x_in, spec_rect.bottom())),
                0.0,
                Color32::from_rgba_unmultiplied(4, 5, 7, 130),
            );
        }
        if x_out < wave_rect.right() - 1.0 {
            p.rect_filled(
                Rect::from_min_max(pos2(x_out, wave_rect.top()), pos2(wave_rect.right(), spec_rect.bottom())),
                0.0,
                Color32::from_rgba_unmultiplied(4, 5, 7, 130),
            );
        }
        p.line_segment(
            [pos2(x_in, wave_rect.top()), pos2(x_in, spec_rect.bottom())],
            Stroke::new(1.5, FuiColors::CRIMSON),
        );
        p.line_segment(
            [pos2(x_out, wave_rect.top()), pos2(x_out, spec_rect.bottom())],
            Stroke::new(1.5, FuiColors::CRIMSON),
        );
        let in_tab = Rect::from_min_size(pos2(x_in, rect.top() + 1.0), vec2(26.0, ruler_h - 2.0));
        let out_tab = Rect::from_min_size(
            pos2((x_out - 30.0).max(rect.left()), rect.top() + 1.0),
            vec2(30.0, ruler_h - 2.0),
        );
        p.rect_filled(in_tab, 0.0, FuiColors::CRIMSON);
        p.text(in_tab.center(), Align2::CENTER_CENTER, "IN", font_bold(10.0), Color32::WHITE);
        p.rect_filled(out_tab, 0.0, FuiColors::CRIMSON);
        p.text(out_tab.center(), Align2::CENTER_CENTER, "OUT", font_bold(10.0), Color32::WHITE);
    }

    // 6. Interactive Hover Crosshair & Live Timestamp/dBFS HUD
    if duration_secs > 0.0 {
        if let Some(hp) = resp.hover_pos() {
            if hp.x >= wave_rect.left() && hp.x <= wave_rect.right() && hp.y >= wave_rect.top() {
                let h_frac = ((hp.x - wave_rect.left()) / wave_rect.width().max(1.0)).clamp(0.0, 1.0);
                p.line_segment(
                    [pos2(hp.x, wave_rect.top()), pos2(hp.x, spec_rect.bottom())],
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(220, 230, 245, 95)),
                );
                let bi = ((h_frac * (n.saturating_sub(1)) as f32) as usize).min(n.saturating_sub(1));
                let pk_v = wave.peaks.get(bi).copied().unwrap_or(0.0);
                let db_txt = if pk_v > 1e-4 {
                    format!("{:>5.1}dB", 20.0 * pk_v.log10())
                } else {
                    "  -INF".into()
                };
                let hud = format!("{} · {}", format_time(h_frac as f64 * duration_secs), db_txt);
                let pill_w = 114.0;
                let pill_x = (hp.x + 6.0).min(wave_rect.right() - pill_w - 4.0).max(wave_rect.left() + 4.0);
                let pill = Rect::from_min_size(pos2(pill_x, wave_rect.top() + 4.0), vec2(pill_w, 17.0));
                p.rect_filled(pill, 0.0, Color32::from_rgba_unmultiplied(9, 11, 15, 232));
                p.rect_stroke(pill, 0.0, Stroke::new(1.0, FuiColors::BORDER_BRIGHT), egui::StrokeKind::Inside);
                p.text(pill.center(), Align2::CENTER_CENTER, hud, font_regular(9.5), FuiColors::TEXT_PRIMARY);
            }
        }
    }

    // 7. Live Playhead Beam (soft crimson aura + razor-sharp white needle + ruler chevron)
    if duration_secs > 0.0 {
        p.rect_filled(
            Rect::from_min_max(
                pos2(x_play - 3.5, wave_rect.top()),
                pos2(x_play + 3.5, spec_rect.bottom()),
            ),
            0.0,
            Color32::from_rgba_unmultiplied(230, 32, 48, 34),
        );
        p.line_segment(
            [pos2(x_play, wave_rect.top()), pos2(x_play, spec_rect.bottom())],
            Stroke::new(1.5, Color32::WHITE),
        );
        let tri = vec![
            pos2(x_play - 5.0, wave_rect.top()),
            pos2(x_play + 5.0, wave_rect.top()),
            pos2(x_play, wave_rect.top() + 7.0),
        ];
        p.add(egui::Shape::convex_polygon(tri, FuiColors::CRIMSON_GLOW, Stroke::NONE));
    }

    // Complete unbroken border on top
    p.rect_stroke(rect, 0.0, Stroke::new(1.0, FuiColors::BORDER), egui::StrokeKind::Inside);

    // Interaction:
    // - Dragging near IN/OUT tabs on the top ruler adjusts trim handles.
    // - Clicking/dragging inside the waveform body seeks playback cleanly!
    let mut mode: u8 = ui.ctx().data_mut(|d| d.get_temp::<u8>(drag_handle_id).unwrap_or(0));
    let mut out_event = ScopeInteraction::None;

    if resp.drag_started() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let near_ruler = pos.y <= wave_rect.top() + 10.0;
            if near_ruler || (pos.x - x_in).abs() < 10.0 && pos.y < wave_rect.top() + 26.0 {
                if (pos.x - x_in).abs() <= (pos.x - x_out).abs() {
                    mode = 1; // dragging IN
                } else {
                    mode = 2; // dragging OUT
                }
            } else if (pos.x - x_out).abs() < 10.0 && pos.y < wave_rect.top() + 26.0 {
                mode = 2;
            } else {
                mode = 3; // scrubbing playhead
            }
            ui.ctx().data_mut(|d| d.insert_temp(drag_handle_id, mode));
        }
    }

    if let Some(pos) = resp.interact_pointer_pos() {
        let frac = ((pos.x - wave_rect.left()) / wave_rect.width().max(1.0)).clamp(0.0, 1.0);
        if resp.dragged() {
            match mode {
                1 => *trim_start = frac.min(*trim_end - 0.01).max(0.0),
                2 => *trim_end = frac.max(*trim_start + 0.01).min(1.0),
                3 => out_event = ScopeInteraction::Seek(frac),
                _ => {}
            }
        } else if resp.clicked() {
            out_event = ScopeInteraction::Seek(frac);
        }
    }

    if resp.drag_stopped() {
        ui.ctx().data_mut(|d| d.insert_temp(drag_handle_id, 0u8));
    }

    out_event
}

pub fn format_time(secs: f64) -> String {
    let s = secs.max(0.0);
    let mins = (s / 60.0).floor() as u32;
    let rem = s - mins as f64 * 60.0;
    format!("{mins:02}:{rem:05.2}")
}

pub fn truncate_label(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(2)).collect();
        out.push_str("..");
        out
    }
}
