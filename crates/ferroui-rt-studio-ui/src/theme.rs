//! Neutral dark 3D DCC studio design tokens and reusable UI primitives.

use ferroui_base::layout::{HorizontalAlignment, Orientation, VerticalAlignment};
use ferroui_base::media::immutable::ImmutableSolidColorBrush;
use ferroui_base::media::{Color, FontWeight, IBrush, TextWrapping};
use ferroui_base::{BoxedValue, CornerRadius, Ref, Thickness};
use ferroui_controls::{Border, Button, Control, Slider, StackPanel, TextBlock};
use progpu::ray_tracing::RayTracingTier;
use std::rc::Rc;

// Authentic neutral dark 3D studio palette (charcoal chrome + crisp cyan active selection)
pub const BG_FRAME: Color = Color::from_rgb(0x18, 0x18, 0x1B);
pub const BG_HEADER: Color = Color::from_rgb(0x20, 0x20, 0x24);
pub const BG_SHELF: Color = Color::from_rgb(0x25, 0x25, 0x2A);
pub const BG_PANEL: Color = Color::from_rgb(0x1F, 0x1F, 0x23);
pub const BG_CARD: Color = Color::from_rgb(0x27, 0x27, 0x2C);
pub const BG_VIEWPORT: Color = Color::from_rgb(0x0E, 0x0E, 0x11);
pub const BORDER_HAIRLINE: Color = Color::from_rgb(0x36, 0x36, 0x3D);
pub const BORDER_SUBTLE: Color = Color::from_rgb(0x2E, 0x2E, 0x34);

pub const BTN_IDLE: Color = Color::from_rgb(0x2F, 0x2F, 0x36);
pub const BTN_ACTIVE: Color = Color::from_rgb(0x06, 0x86, 0xC8);
pub const BTN_ACCENT_GREEN: Color = Color::from_rgb(0x0D, 0x8A, 0x5B);
pub const BTN_DANGER: Color = Color::from_rgb(0x99, 0x2B, 0x2B);
pub const BTN_DISABLED: Color = Color::from_rgb(0x1B, 0x1B, 0x1F);

pub const TEXT_PRIMARY: Color = Color::from_rgb(0xEC, 0xEE, 0xF2);
pub const TEXT_SECONDARY: Color = Color::from_rgb(0xA1, 0xA6, 0xB2);
pub const TEXT_MUTED: Color = Color::from_rgb(0x76, 0x7B, 0x87);
pub const ACCENT_CYAN: Color = Color::from_rgb(0x22, 0xB8, 0xF5);
pub const ACCENT_AMBER: Color = Color::from_rgb(0xF5, 0x9E, 0x0B);

pub fn brush(color: Color) -> Rc<dyn IBrush> {
    Rc::new(ImmutableSolidColorBrush::new(color))
}

pub fn boxed_text(s: &str) -> BoxedValue {
    Rc::new(s.to_owned()) as BoxedValue
}

pub fn text(s: &str, size: f64, weight: FontWeight, color: Color) -> Ref<TextBlock> {
    let tb = TextBlock::new();
    tb.set_text(Some(s));
    tb.set_font_size(size);
    tb.set_font_weight(weight);
    tb.set_foreground(Some(brush(color)));
    tb.set_text_wrapping(TextWrapping::Wrap);
    tb
}

pub fn mono(s: &str, size: f64, color: Color) -> Ref<TextBlock> {
    let tb = text(s, size, FontWeight::Normal, color);
    #[cfg(not(target_os = "emscripten"))]
    tb.set_font_family(ferroui_base::media::FontFamily::new("monospace"));
    tb
}

/// Compact studio toolbar / shelf button.
pub fn tool_button(label: &str) -> Ref<Button> {
    let btn = Button::new();
    btn.set_content(Some(boxed_text(label)));
    btn.set_padding(Thickness::new(8.0, 4.0, 8.0, 4.0));
    btn.set_corner_radius(CornerRadius::uniform(4.0));
    btn.set_font_size(11.5);
    btn.set_background(Some(brush(BTN_IDLE)));
    btn.set_foreground(Some(brush(TEXT_PRIMARY)));
    btn
}

/// Extra-compact modeling shelf button so every tool, primitive, and view fits cleanly at 1280px.
pub fn shelf_button(label: &str) -> Ref<Button> {
    let btn = Button::new();
    btn.set_content(Some(boxed_text(label)));
    btn.set_padding(Thickness::new(6.0, 3.0, 6.0, 3.0));
    btn.set_corner_radius(CornerRadius::uniform(4.0));
    btn.set_font_size(11.0);
    btn.set_background(Some(brush(BTN_IDLE)));
    btn.set_foreground(Some(brush(TEXT_PRIMARY)));
    btn
}

/// Segmented tab button for Workspace & Attribute Editor tabs.
pub fn tab_button(label: &str) -> Ref<Button> {
    let btn = Button::new();
    btn.set_content(Some(boxed_text(label)));
    btn.set_padding(Thickness::new(10.0, 5.0, 10.0, 5.0));
    btn.set_corner_radius(CornerRadius::uniform(4.0));
    btn.set_font_size(11.5);
    btn.set_font_weight(FontWeight::SemiBold);
    btn.set_background(Some(brush(BTN_IDLE)));
    btn.set_foreground(Some(brush(TEXT_PRIMARY)));
    btn
}

/// Vertical hairline separator between shelf tool groups.
pub fn shelf_divider() -> Ref<Border> {
    let sep = Border::new();
    sep.set_width(1.0);
    sep.set_height(20.0);
    sep.set_background(Some(brush(BORDER_HAIRLINE)));
    sep.set_margin(Thickness::new(4.0, 0.0, 4.0, 0.0));
    sep.set_vertical_alignment(VerticalAlignment::Center);
    sep
}

/// Docked inspector section card with uppercase header label and crisp hairline border.
pub fn studio_section(title: &str, body: &Control) -> Ref<Border> {
    let stack = StackPanel::new();
    stack.set_spacing(7.0);
    stack
        .children()
        .add(text(title, 10.5, FontWeight::SemiBold, TEXT_SECONDARY));
    stack.children().add(body.to_ref());

    let card = Border::new();
    card.set_background(Some(brush(BG_CARD)));
    card.set_border_brush(Some(brush(BORDER_SUBTLE)));
    card.set_border_thickness(Thickness::uniform(1.0));
    card.set_corner_radius(CornerRadius::uniform(6.0));
    card.set_padding(Thickness::new(10.0, 9.0, 10.0, 9.0));
    card.set_child(Some(stack.upcast::<Control>()));
    card
}

/// Reusable labeled slider row returning `(container, value_label, slider)`.
pub fn slider_row(
    title: &str,
    min: f64,
    max: f64,
    initial: f64,
) -> (Ref<StackPanel>, Ref<TextBlock>, Ref<Slider>) {
    let row = StackPanel::new();
    row.set_spacing(2.0);
    let lbl = text(title, 11.5, FontWeight::Medium, TEXT_PRIMARY);
    let slider = Slider::new();
    slider.set_minimum(min);
    slider.set_maximum(max);
    slider.set_range_value(initial);
    slider.set_horizontal_alignment(HorizontalAlignment::Stretch);
    row.children().add(lbl.clone());
    row.children().add(slider.clone());
    (row, lbl, slider)
}

/// Compact horizontal pill strip container.
pub fn h_strip(spacing: f64) -> Ref<StackPanel> {
    let p = StackPanel::new();
    p.set_orientation(Orientation::Horizontal);
    p.set_spacing(spacing);
    p.set_vertical_alignment(VerticalAlignment::Center);
    p
}

pub fn tier_badge_color(tier: RayTracingTier) -> Color {
    match tier {
        RayTracingTier::HardwarePipeline => Color::from_rgb(0x7C, 0x3A, 0xED),
        RayTracingTier::HardwareRayQuery => Color::from_rgb(0x05, 0x96, 0x69),
        RayTracingTier::ComputeBvh => Color::from_rgb(0x06, 0x86, 0xC8),
        RayTracingTier::CpuReference => Color::from_rgb(0xC2, 0x6D, 0x0A),
    }
}
