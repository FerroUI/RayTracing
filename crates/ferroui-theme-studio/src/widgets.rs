//! Reusable 3D DCC workstation widget helpers built on WinUI 3 controls.

use crate::icons::render_vector_icon;
use crate::tokens::{
    STUDIO_BORDER_STRONG, STUDIO_BORDER_SUBTLE, STUDIO_BTN_IDLE, STUDIO_HEADER_BG, STUDIO_INPUT_BG,
    STUDIO_PANEL_BG, STUDIO_TEXT_BRIGHT, STUDIO_TEXT_PRIMARY, STUDIO_TEXT_SECONDARY, brush,
};
use ferroui_base::layout::{HorizontalAlignment, Orientation, VerticalAlignment};
use ferroui_base::media::{Color, FontWeight, TextWrapping};
use ferroui_base::{BoxedValue, CornerRadius, Ref, Thickness};
use ferroui_controls::primitives::ToggleButton;
use ferroui_controls::{
    Border, Button, CheckBox, ComboBox, ComboBoxItem, Control, Slider, StackPanel, TextBlock,
    ToolTip,
};
use std::rc::Rc;

pub fn boxed_text(s: &str) -> BoxedValue {
    Rc::new(s.to_owned()) as BoxedValue
}

pub fn label(s: &str, size: f64, weight: FontWeight, color: Color) -> Ref<TextBlock> {
    let tb = TextBlock::new();
    tb.set_text(Some(s));
    tb.set_font_size(size);
    tb.set_font_weight(weight);
    tb.set_foreground(Some(brush(color)));
    tb.set_text_wrapping(TextWrapping::NoWrap);
    tb.set_vertical_alignment(VerticalAlignment::Center);
    tb
}

pub fn wrapped_label(s: &str, size: f64, weight: FontWeight, color: Color) -> Ref<TextBlock> {
    let tb = label(s, size, weight, color);
    tb.set_text_wrapping(TextWrapping::Wrap);
    tb
}

pub fn mono_label(s: &str, size: f64, color: Color) -> Ref<TextBlock> {
    let tb = label(s, size, FontWeight::Normal, color);
    #[cfg(not(target_os = "emscripten"))]
    tb.set_font_family(ferroui_base::media::FontFamily::new("monospace"));
    tb
}

/// Compact matte-slate workstation button (`2px` corner radius, crisp dark border).
pub fn studio_button(text: &str) -> Ref<Button> {
    let btn = Button::new();
    btn.set_content(Some(boxed_text(text)));
    btn.set_padding(Thickness::new(6.0, 2.5, 6.0, 2.5));
    btn.set_corner_radius(CornerRadius::uniform(2.0));
    btn.set_font_size(11.0);
    btn.set_background(Some(brush(STUDIO_BTN_IDLE)));
    btn.set_foreground(Some(brush(STUDIO_TEXT_BRIGHT)));
    btn.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
    btn.set_border_thickness(Thickness::uniform(1.0));
    btn
}

/// Compact DCC dark-slate `CheckBox` harmonized with `11.0px` property typography.
pub fn studio_checkbox(text: &str, checked: bool) -> Ref<CheckBox> {
    let cb = CheckBox::new();
    cb.set_content(Some(boxed_text(text)));
    cb.set_font_size(11.0);
    cb.set_min_height(20.0);
    cb.set_padding(Thickness::new(6.0, 0.0, 0.0, 0.0));
    cb.set_vertical_alignment(VerticalAlignment::Center);
    cb.set_is_checked(Some(checked));
    cb
}

/// Square left Tool Box icon button (30x28).
pub fn toolbox_button(glyph: &str) -> Ref<Button> {
    let btn = studio_button(glyph);
    btn.set_width(30.0);
    btn.set_height(28.0);
    btn.set_padding(Thickness::uniform(0.0));
    btn.set_font_size(12.0);
    btn.set_font_weight(FontWeight::Bold);
    btn
}

/// Square left Tool Box button with crisp multi-tone vector icon and tooltip.
pub fn toolbox_icon_button(icon_spec: &str, icon_size: f64, tooltip: &str) -> Ref<Button> {
    let btn = Button::new();
    btn.set_width(30.0);
    btn.set_height(28.0);
    btn.set_padding(Thickness::uniform(0.0));
    btn.set_corner_radius(CornerRadius::uniform(2.0));
    btn.set_background(Some(brush(STUDIO_BTN_IDLE)));
    btn.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
    btn.set_border_thickness(Thickness::uniform(1.0));
    btn.set_horizontal_content_alignment(HorizontalAlignment::Center);
    btn.set_vertical_content_alignment(VerticalAlignment::Center);
    btn.set_content(Some(Control::boxed(render_vector_icon(
        icon_spec, icon_size,
    ))));
    ToolTip::set_tip(&btn, Some(boxed_text(tooltip)));
    btn
}

/// Compact square Status Line / Viewport icon button with vector icon and tooltip.
pub fn icon_button(icon_spec: &str, icon_size: f64, btn_size: f64, tooltip: &str) -> Ref<Button> {
    let btn = Button::new();
    btn.set_width(btn_size);
    btn.set_height(btn_size);
    btn.set_padding(Thickness::uniform(0.0));
    btn.set_corner_radius(CornerRadius::uniform(2.0));
    btn.set_background(Some(brush(STUDIO_BTN_IDLE)));
    btn.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
    btn.set_border_thickness(Thickness::uniform(1.0));
    btn.set_horizontal_content_alignment(HorizontalAlignment::Center);
    btn.set_vertical_content_alignment(VerticalAlignment::Center);
    btn.set_content(Some(Control::boxed(render_vector_icon(
        icon_spec, icon_size,
    ))));
    ToolTip::set_tip(&btn, Some(boxed_text(tooltip)));
    btn
}

/// Compact built-in WinUI 3 `ToggleButton` with crisp multi-tone vector icon and tooltip.
pub fn icon_toggle_button(
    icon_spec: &str,
    icon_size: f64,
    btn_size: f64,
    checked: bool,
    tooltip: &str,
) -> Ref<ToggleButton> {
    let btn = ToggleButton::new();
    btn.set_width(btn_size);
    btn.set_height(btn_size);
    btn.set_padding(Thickness::uniform(0.0));
    btn.set_corner_radius(CornerRadius::uniform(2.0));
    btn.set_border_thickness(Thickness::uniform(1.0));
    btn.set_horizontal_content_alignment(HorizontalAlignment::Center);
    btn.set_vertical_content_alignment(VerticalAlignment::Center);
    btn.set_is_checked(Some(checked));
    btn.set_content(Some(Control::boxed(render_vector_icon(
        icon_spec, icon_size,
    ))));
    ToolTip::set_tip(&btn, Some(boxed_text(tooltip)));
    btn
}

/// Compact DCC dark-slate `ComboBox` (`22px` height) populated with `ComboBoxItem`s.
pub fn studio_combo_box(items: &[&str], selected_index: i32, width: f64) -> Ref<ComboBox> {
    let cb = ComboBox::new();
    cb.set_width(width);
    cb.set_height(22.0);
    cb.set_font_size(11.0);
    cb.set_padding(Thickness::new(7.0, 1.0, 6.0, 1.0));
    cb.set_vertical_alignment(VerticalAlignment::Center);
    cb.set_background(Some(brush(STUDIO_INPUT_BG)));
    cb.set_foreground(Some(brush(STUDIO_TEXT_BRIGHT)));
    cb.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
    cb.set_border_thickness(Thickness::uniform(1.0));
    for label_text in items {
        let item = ComboBoxItem::new();
        item.set_content(Some(boxed_text(label_text)));
        item.set_font_size(11.0);
        cb.items().add(Some(Control::boxed(item)));
    }
    cb.set_selected_index(selected_index);
    cb
}

/// Horizontal strip container with centered items.
pub fn h_strip(spacing: f64) -> Ref<StackPanel> {
    let p = StackPanel::new();
    p.set_orientation(Orientation::Horizontal);
    p.set_spacing(spacing);
    p.set_vertical_alignment(VerticalAlignment::Center);
    p
}

/// Vertical hairline separator.
pub fn v_divider(height: f64) -> Ref<Border> {
    let sep = Border::new();
    sep.set_width(1.0);
    sep.set_height(height);
    sep.set_background(Some(brush(STUDIO_BORDER_STRONG)));
    sep.set_margin(Thickness::new(3.0, 0.0, 3.0, 0.0));
    sep.set_vertical_alignment(VerticalAlignment::Center);
    sep
}

/// Horizontal hairline separator.
pub fn h_divider() -> Ref<Border> {
    let sep = Border::new();
    sep.set_height(1.0);
    sep.set_background(Some(brush(STUDIO_BORDER_STRONG)));
    sep.set_margin(Thickness::new(0.0, 3.0, 0.0, 3.0));
    sep
}

/// Classic collapsible-look DCC section box with `#4D4D4D` header bar.
pub fn studio_frame_layout(title: &str, body: &Control) -> Ref<Border> {
    let header = Border::new();
    header.set_background(Some(brush(STUDIO_HEADER_BG)));
    header.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
    header.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
    header.set_padding(Thickness::new(8.0, 3.0, 8.0, 3.0));
    header.set_child(Some(
        label(
            &format!("▾  {title}"),
            11.0,
            FontWeight::SemiBold,
            STUDIO_TEXT_BRIGHT,
        )
        .upcast::<Control>(),
    ));

    let body_wrap = Border::new();
    body_wrap.set_background(Some(brush(STUDIO_PANEL_BG)));
    body_wrap.set_padding(Thickness::new(8.0, 6.0, 8.0, 6.0));
    body_wrap.set_child(Some(body.to_ref()));

    let stack = StackPanel::new();
    stack.children().add(header);
    stack.children().add(body_wrap);

    let outer = Border::new();
    outer.set_border_brush(Some(brush(STUDIO_BORDER_SUBTLE)));
    outer.set_border_thickness(Thickness::uniform(1.0));
    outer.set_corner_radius(CornerRadius::uniform(2.0));
    outer.set_child(Some(stack.upcast::<Control>()));
    outer
}

/// Recessed `#292929` numeric channel pill readout.
pub fn numeric_well(initial: &str, width: f64) -> (Ref<Border>, Ref<TextBlock>) {
    let tb = mono_label(initial, 10.5, STUDIO_TEXT_PRIMARY);
    tb.set_horizontal_alignment(HorizontalAlignment::Right);
    let well = Border::new();
    well.set_width(width);
    well.set_min_height(20.0);
    well.set_background(Some(brush(STUDIO_INPUT_BG)));
    well.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
    well.set_border_thickness(Thickness::uniform(1.0));
    well.set_corner_radius(CornerRadius::uniform(2.0));
    well.set_padding(Thickness::new(5.0, 1.5, 5.0, 1.5));
    well.set_vertical_alignment(VerticalAlignment::Center);
    well.set_child(Some(tb.clone().upcast::<Control>()));
    (well, tb)
}

/// Compact inline Channel Box / Attribute Editor slider cell.
pub fn compact_slider(min: f64, max: f64, initial: f64) -> Ref<Slider> {
    let s = Slider::new();
    s.set_minimum(min);
    s.set_maximum(max);
    s.set_range_value(initial);
    s.set_horizontal_alignment(HorizontalAlignment::Stretch);
    s.set_vertical_alignment(VerticalAlignment::Center);
    s
}

/// Axis badge strip (3px colored vertical bar for X/Y/Z channel rows).
pub fn axis_indicator(color: Color) -> Ref<Border> {
    let bar = Border::new();
    bar.set_width(3.0);
    bar.set_height(14.0);
    bar.set_background(Some(brush(color)));
    bar.set_corner_radius(CornerRadius::uniform(1.0));
    bar.set_margin(Thickness::new(0.0, 0.0, 5.0, 0.0));
    bar.set_vertical_alignment(VerticalAlignment::Center);
    bar
}

/// Small muted hint badge.
pub fn dim_hint(s: &str) -> Ref<TextBlock> {
    label(s, 10.5, FontWeight::Normal, STUDIO_TEXT_SECONDARY)
}
