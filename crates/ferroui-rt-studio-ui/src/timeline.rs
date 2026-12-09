//! Classic 3D DCC **Time Slider** + **Range Slider** built with FerroUI `Canvas`, `Line`,
//! `Rectangle`, `ToggleButton`, and vector transport controls.
//!
//! - **Row 1 (Time Slider)**: Interactive `Canvas`-drawn numbered frame tick ruler (`1..120`,
//!   ticks every frame, major numbered ticks every 10 frames, red keyframe markers, steel-blue
//!   draggable playhead scrubber), current frame well (`1.00`), full vector transport buttons
//!   (`|<`, `<|`, `▶`/`■`, `|>`, `>|`, `Key`), and `24 fps` badge.
//! - **Row 2 (Range Slider)**: Start/Min (`1.00`) wells, active playback span track (`1..120`),
//!   Max/End (`120.00`) wells, plus `Loop` & `Auto Key` toggles.

use ferroui_base::input::{
    InputElement, Key, KeyEventArgs, PointerCaptureLostEventArgs, PointerEventArgs,
    PointerPressedEventArgs, PointerReleasedEventArgs,
};
use ferroui_base::layout::{HorizontalAlignment, VerticalAlignment};
use ferroui_base::media::{Color, FontWeight, TextAlignment};
use ferroui_base::{CornerRadius, Ref, Thickness};
use ferroui_controls::primitives::ToggleButton;
use ferroui_controls::shapes::Rectangle;
use ferroui_controls::{
    Border, Button, Canvas, ColumnDefinition, Control, Grid, GridLength, StackPanel, TextBlock,
    TextBox,
};
use ferroui_theme_studio::icons::{
    ICON_T_END, ICON_T_KEY, ICON_T_LOOP, ICON_T_PLAY, ICON_T_REWIND, ICON_T_STEP_BACK,
    ICON_T_STEP_FWD, ICON_T_STOP, render_vector_icon,
};
use ferroui_theme_studio::tokens::{
    STUDIO_ACCENT, STUDIO_ACCENT_BRIGHT, STUDIO_BORDER_CONTROL, STUDIO_BORDER_STRONG,
    STUDIO_BTN_IDLE, STUDIO_CHROME_BG, STUDIO_CHROME_DIM, STUDIO_INPUT_BG, STUDIO_KEYED,
    STUDIO_LIVE_GREEN, STUDIO_PANEL_ALT, STUDIO_TEXT_BRIGHT, STUDIO_TEXT_PRIMARY,
    STUDIO_TEXT_SECONDARY, brush,
};
use ferroui_theme_studio::widgets::{
    h_strip, icon_button, icon_toggle_button, label, mono_label, numeric_well,
};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// Callbacks emitted by the interactive Time Slider & Range Slider.
#[derive(Clone)]
pub struct TimelineCallbacks {
    pub on_scrub_frame: Rc<dyn Fn(f64)>,
    pub on_toggle_play: Rc<dyn Fn()>,
    pub on_step: Rc<dyn Fn(f64)>,
    pub on_jump_start: Rc<dyn Fn()>,
    pub on_jump_end: Rc<dyn Fn()>,
    pub on_set_key: Rc<dyn Fn(i32)>,
}

/// Complete 2-row 3D DCC Time Slider + Range Slider widget.
pub struct StudioTimelineBar {
    pub root: Ref<StackPanel>,
    ruler_host: Ref<Border>,
    ruler_canvas: Ref<Canvas>,
    playhead_box: Ref<Border>,
    playhead_lbl: Ref<TextBlock>,
    frame_input: Ref<TextBox>,
    play_btn: Ref<Button>,
    pub loop_toggle: Ref<ToggleButton>,
    pub autokey_toggle: Ref<ToggleButton>,
    keyframes: RefCell<Vec<i32>>,
    current_frame: Cell<f64>,
    dragging: Cell<bool>,
    last_width: Cell<f64>,
}

const MIN_FRAME: f64 = 1.0;
const MAX_FRAME: f64 = 120.0;

impl StudioTimelineBar {
    pub fn new(callbacks: TimelineCallbacks) -> Rc<Self> {
        // =====================================================================
        // ROW 1: TIME SLIDER (Interactive Canvas Frame Tick Ruler + Transport)
        // =====================================================================
        let time_grid = Grid::new();
        time_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::star()));
        time_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));
        time_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));

        let ruler_canvas = Canvas::new();
        ruler_canvas.set_height(26.0);
        ruler_canvas.set_horizontal_alignment(HorizontalAlignment::Stretch);
        ruler_canvas.set_vertical_alignment(VerticalAlignment::Stretch);
        ruler_canvas.set_is_hit_test_visible(false);

        let playhead_lbl = mono_label("1", 9.5, STUDIO_TEXT_BRIGHT);
        playhead_lbl.set_horizontal_alignment(HorizontalAlignment::Center);
        let playhead_box = Border::new();
        playhead_box.set_width(24.0);
        playhead_box.set_height(22.0);
        playhead_box.set_background(Some(brush(STUDIO_ACCENT)));
        playhead_box.set_border_brush(Some(brush(STUDIO_ACCENT_BRIGHT)));
        playhead_box.set_border_thickness(Thickness::uniform(1.0));
        playhead_box.set_corner_radius(CornerRadius::uniform(2.0));
        playhead_box.set_is_hit_test_visible(false);
        playhead_box.set_child(Some(playhead_lbl.clone().upcast::<Control>()));

        let ruler_layer = Grid::new();
        ruler_layer.children().add(ruler_canvas.clone());
        let playhead_canvas = Canvas::new();
        playhead_canvas.set_is_hit_test_visible(false);
        Canvas::set_left(&playhead_box, 2.0);
        Canvas::set_top(&playhead_box, 2.0);
        playhead_canvas.children().add(playhead_box.clone());
        ruler_layer.children().add(playhead_canvas);

        let ruler_host = Border::new();
        ruler_host.set_height(26.0);
        ruler_host.set_background(Some(brush(STUDIO_INPUT_BG)));
        ruler_host.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        ruler_host.set_border_thickness(Thickness::uniform(1.0));
        ruler_host.set_clip_to_bounds(true);
        ruler_host.set_child(Some(ruler_layer.upcast::<Control>()));
        Grid::set_column(&ruler_host, 0);
        time_grid.children().add(ruler_host.clone());

        // Interactive editable current-frame input well (type frame number + Enter to jump)
        let frame_input = TextBox::new();
        frame_input.set_text(Some("1"));
        frame_input.set_width(54.0);
        frame_input.set_height(22.0);
        frame_input.set_min_height(22.0);
        frame_input.set_font_size(10.5);
        frame_input.set_text_alignment(TextAlignment::Right);
        frame_input.set_padding(Thickness::new(4.0, 2.0, 5.0, 2.0));
        frame_input.set_margin(Thickness::new(6.0, 0.0, 6.0, 0.0));
        frame_input.set_vertical_alignment(VerticalAlignment::Center);
        frame_input.set_background(Some(brush(STUDIO_INPUT_BG)));
        frame_input.set_foreground(Some(brush(STUDIO_TEXT_BRIGHT)));
        frame_input.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        frame_input.set_border_thickness(Thickness::uniform(1.0));
        frame_input.set_corner_radius(CornerRadius::uniform(2.0));
        Grid::set_column(&frame_input, 1);
        time_grid.children().add(frame_input.clone());

        // Transport vector icon cluster (uniform 22x22 height across all transport keys)
        let transport = h_strip(2.0);
        let rewind_btn = icon_button(ICON_T_REWIND, 13.0, 22.0, "Jump to Start Frame (1)");
        let step_back_btn = icon_button(ICON_T_STEP_BACK, 13.0, 22.0, "Step Back 1 Frame");
        let play_btn = icon_button(ICON_T_PLAY, 13.0, 22.0, "Play / Stop Real-Time RT");
        let step_fwd_btn = icon_button(ICON_T_STEP_FWD, 13.0, 22.0, "Step Forward 1 Frame");
        let end_btn = icon_button(ICON_T_END, 13.0, 22.0, "Jump to End Frame (120)");
        let key_btn = icon_button(ICON_T_KEY, 13.0, 22.0, "Set Keyframe at Current Frame");
        for b in [
            rewind_btn.clone(),
            step_back_btn.clone(),
            play_btn.clone(),
            step_fwd_btn.clone(),
            end_btn.clone(),
            key_btn.clone(),
        ] {
            transport.children().add(b);
        }
        let fps_lbl = mono_label("24 fps", 10.0, STUDIO_TEXT_SECONDARY);
        fps_lbl.set_margin(Thickness::new(5.0, 0.0, 0.0, 0.0));
        transport.children().add(fps_lbl);
        Grid::set_column(&transport, 2);
        time_grid.children().add(transport);

        let time_bar = Border::new();
        time_bar.set_background(Some(brush(STUDIO_CHROME_BG)));
        time_bar.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        time_bar.set_border_thickness(Thickness::new(0.0, 1.0, 0.0, 1.0));
        time_bar.set_padding(Thickness::new(6.0, 3.0, 6.0, 3.0));
        time_bar.set_child(Some(time_grid.upcast::<Control>()));

        // =====================================================================
        // ROW 2: RANGE SLIDER (1.00 | 1.00 [=== 1 .. 120 ===] 120.00 | 120.00)
        // =====================================================================
        let range_grid = Grid::new();
        for w in [GridLength::auto(), GridLength::star(), GridLength::auto()] {
            range_grid
                .column_definitions()
                .add(ColumnDefinition::with_width(w));
        }

        let range_left = h_strip(3.0);
        let (min_start_well, _) = numeric_well("1.00", 42.0);
        let (range_start_well, _) = numeric_well("1.00", 42.0);
        range_left.children().add(min_start_well);
        range_left.children().add(range_start_well);
        Grid::set_column(&range_left, 0);
        range_grid.children().add(range_left);

        // Recessed range track bar with steel-blue active span pill
        let range_pill = Border::new();
        range_pill.set_height(14.0);
        range_pill.set_background(Some(brush(STUDIO_PANEL_ALT)));
        range_pill.set_border_brush(Some(brush(STUDIO_BORDER_CONTROL)));
        range_pill.set_border_thickness(Thickness::uniform(1.0));
        range_pill.set_corner_radius(CornerRadius::uniform(2.0));
        let pill_lbl = mono_label(
            "1.00  —  Playback Range (120 frames)  —  120.00",
            9.5,
            STUDIO_TEXT_SECONDARY,
        );
        pill_lbl.set_horizontal_alignment(HorizontalAlignment::Center);
        range_pill.set_child(Some(pill_lbl.upcast::<Control>()));

        let range_track = Border::new();
        range_track.set_height(18.0);
        range_track.set_margin(Thickness::new(6.0, 0.0, 6.0, 0.0));
        range_track.set_padding(Thickness::new(2.0, 1.0, 2.0, 1.0));
        range_track.set_background(Some(brush(STUDIO_INPUT_BG)));
        range_track.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        range_track.set_border_thickness(Thickness::uniform(1.0));
        range_track.set_corner_radius(CornerRadius::uniform(2.0));
        range_track.set_child(Some(range_pill.upcast::<Control>()));
        Grid::set_column(&range_track, 1);
        range_grid.children().add(range_track);

        let range_right = h_strip(3.0);
        let (range_end_well, _) = numeric_well("120.00", 52.0);
        let (max_end_well, _) = numeric_well("120.00", 52.0);
        let loop_toggle = icon_toggle_button(ICON_T_LOOP, 12.0, 19.0, true, "Loop Playback Range");
        let autokey_toggle =
            icon_toggle_button(ICON_T_KEY, 12.0, 19.0, false, "Auto Keyframe Toggle");
        range_right.children().add(range_end_well);
        range_right.children().add(max_end_well);
        range_right.children().add(loop_toggle.clone());
        range_right.children().add(autokey_toggle.clone());
        Grid::set_column(&range_right, 2);
        range_grid.children().add(range_right);

        let range_bar = Border::new();
        range_bar.set_background(Some(brush(STUDIO_CHROME_DIM)));
        range_bar.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        range_bar.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        range_bar.set_padding(Thickness::new(6.0, 2.0, 6.0, 2.0));
        range_bar.set_child(Some(range_grid.upcast::<Control>()));

        let root = StackPanel::new();
        root.children().add(time_bar);
        root.children().add(range_bar);

        let timeline = Rc::new(Self {
            root,
            ruler_host: ruler_host.clone(),
            ruler_canvas,
            playhead_box,
            playhead_lbl,
            frame_input: frame_input.clone(),
            play_btn: play_btn.clone(),
            loop_toggle,
            autokey_toggle,
            keyframes: RefCell::new(vec![1, 30, 60, 90, 120]),
            current_frame: Cell::new(1.0),
            dragging: Cell::new(false),
            last_width: Cell::new(0.0),
        });

        // Wire editable current-frame input (Enter commits typed frame number)
        {
            let tl = Rc::downgrade(&timeline);
            let cb = callbacks.on_scrub_frame.clone();
            let input = frame_input.clone();
            let _ = frame_input.add_handler(
                InputElement::key_down_event(),
                move |_, e: &KeyEventArgs| {
                    if e.key == Key::Return
                        && let Some(tl) = tl.upgrade()
                    {
                        let raw = input.text().unwrap_or_default();
                        if let Ok(parsed) = raw.trim().parse::<f64>() {
                            let f = parsed.clamp(MIN_FRAME, MAX_FRAME);
                            tl.set_frame(f);
                            cb(f);
                        } else {
                            let cur = tl.current_frame.get();
                            input.set_text(Some(&format!("{cur:.2}")));
                        }
                        e.set_handled(true);
                    }
                },
            );
        }

        // Wire transport buttons
        {
            let cb = callbacks.on_jump_start.clone();
            rewind_btn.click(move |_, _| cb());
        }
        {
            let cb = callbacks.on_step.clone();
            step_back_btn.click(move |_, _| cb(-1.0));
        }
        {
            let cb = callbacks.on_toggle_play.clone();
            play_btn.click(move |_, _| cb());
        }
        {
            let cb = callbacks.on_step.clone();
            step_fwd_btn.click(move |_, _| cb(1.0));
        }
        {
            let cb = callbacks.on_jump_end.clone();
            end_btn.click(move |_, _| cb());
        }
        {
            let tl = Rc::downgrade(&timeline);
            let cb = callbacks.on_set_key.clone();
            key_btn.click(move |_, _| {
                if let Some(tl) = tl.upgrade() {
                    let f = tl.current_frame.get().round() as i32;
                    {
                        let mut keys = tl.keyframes.borrow_mut();
                        if !keys.contains(&f) {
                            keys.push(f);
                            keys.sort_unstable();
                        }
                    }
                    tl.redraw_ruler(true);
                    cb(f);
                }
            });
        }

        // Wire direct pointer scrubbing on the Canvas Frame Tick Ruler
        {
            let tl = Rc::downgrade(&timeline);
            let cb = callbacks.on_scrub_frame.clone();
            let host = ruler_host.clone();
            let _ = host.add_handler(
                InputElement::pointer_pressed_event(),
                move |_, e: &PointerPressedEventArgs| {
                    if let Some(tl) = tl.upgrade() {
                        tl.dragging.set(true);
                        let pt = e.get_current_point(Some(&tl.ruler_host));
                        let f = tl.frame_from_x(pt.position.x);
                        tl.set_frame(f);
                        cb(f);
                        let target: Ref<InputElement> = tl.ruler_host.clone().upcast();
                        e.pointer().capture(Some(&target));
                        e.set_handled(true);
                    }
                },
            );
        }
        {
            let tl = Rc::downgrade(&timeline);
            let cb = callbacks.on_scrub_frame.clone();
            let host = ruler_host.clone();
            let _ = host.add_handler(
                InputElement::pointer_moved_event(),
                move |_, e: &PointerEventArgs| {
                    if let Some(tl) = tl.upgrade()
                        && tl.dragging.get()
                    {
                        let pt = e.get_current_point(Some(&tl.ruler_host));
                        let f = tl.frame_from_x(pt.position.x);
                        tl.set_frame(f);
                        cb(f);
                        e.set_handled(true);
                    }
                },
            );
        }
        {
            let tl = Rc::downgrade(&timeline);
            let host = ruler_host.clone();
            let _ = host.add_handler(
                InputElement::pointer_released_event(),
                move |_, e: &PointerReleasedEventArgs| {
                    if let Some(tl) = tl.upgrade()
                        && tl.dragging.replace(false)
                    {
                        e.pointer().capture(None);
                        e.set_handled(true);
                    }
                },
            );
        }
        {
            let tl = Rc::downgrade(&timeline);
            let host = ruler_host.clone();
            let _ = host.add_handler(
                InputElement::pointer_capture_lost_event(),
                move |_, _e: &PointerCaptureLostEventArgs| {
                    if let Some(tl) = tl.upgrade() {
                        tl.dragging.set(false);
                    }
                },
            );
        }

        timeline.redraw_ruler(true);
        timeline
    }

    fn ruler_width(&self) -> f64 {
        let w = self.ruler_host.bounds().width;
        if w > 40.0 { w } else { 880.0 }
    }

    fn frame_from_x(&self, x: f64) -> f64 {
        let w = (self.ruler_width() - 16.0).max(1.0);
        let t = ((x - 8.0) / w).clamp(0.0, 1.0);
        (MIN_FRAME + t * (MAX_FRAME - MIN_FRAME)).round()
    }

    fn x_from_frame(&self, frame: f64, width: f64) -> f64 {
        let usable = (width - 16.0).max(1.0);
        let t = ((frame - MIN_FRAME) / (MAX_FRAME - MIN_FRAME)).clamp(0.0, 1.0);
        8.0 + t * usable
    }

    /// Update current frame readout and playhead position, lazily redrawing tick marks if width changed.
    pub fn set_frame(&self, frame: f64) {
        let f = frame.clamp(MIN_FRAME, MAX_FRAME);
        self.current_frame.set(f);
        let text = format!("{:.0}", f.round());
        self.frame_input.set_text(Some(&text));
        self.frame_input.set_caret_index(text.len() as i32);
        self.playhead_lbl.set_text(Some(&text));
        let w = self.ruler_width();
        if (w - self.last_width.get()).abs() > 2.0 {
            self.redraw_ruler(true);
        }
        let x = self.x_from_frame(f, w);
        let ph_x = (x - 12.0).clamp(1.0, (w - 25.0).max(1.0));
        Canvas::set_left(&self.playhead_box, ph_x);
    }

    /// Update the Play / Stop transport button icon and active highlight.
    pub fn set_playing(&self, playing: bool) {
        self.play_btn
            .set_content(Some(Control::boxed(render_vector_icon(
                if playing { ICON_T_STOP } else { ICON_T_PLAY },
                14.0,
            ))));
        self.play_btn.set_background(Some(brush(if playing {
            STUDIO_LIVE_GREEN
        } else {
            STUDIO_BTN_IDLE
        })));
    }

    /// Draw numbered frame ticks and red keyframe markers across the Canvas ruler.
    pub fn redraw_ruler(&self, force: bool) {
        let w = self.ruler_width();
        if !force && (w - self.last_width.get()).abs() <= 2.0 {
            return;
        }
        self.last_width.set(w);
        self.ruler_canvas.children().clear();

        let minor_brush = brush(Color::from_rgb(0x46, 0x4A, 0x50));
        let major_brush = brush(Color::from_rgb(0x6E, 0x74, 0x7C));
        let key_brush = brush(STUDIO_KEYED);

        // Draw crisp 1px filled Rectangle ticks across frames 1..=120
        // (major ticks + labels every 10 frames, minor ticks every 2 frames)
        for frame in 1..=120 {
            let is_major = frame == 1 || frame % 10 == 0;
            if !is_major && frame % 2 != 0 {
                continue;
            }
            let x = self.x_from_frame(frame as f64, w);
            let tick = Rectangle::new();
            tick.set_width(1.0);
            tick.set_height(if is_major { 13.0 } else { 8.0 });
            tick.set_fill(Some(if is_major {
                major_brush.clone()
            } else {
                minor_brush.clone()
            }));
            Canvas::set_left(&tick, x.round());
            Canvas::set_top(&tick, if is_major { 12.0 } else { 17.0 });
            self.ruler_canvas.children().add(tick);

            if is_major {
                let lbl = label(
                    &format!("{frame}"),
                    8.5,
                    FontWeight::Normal,
                    STUDIO_TEXT_SECONDARY,
                );
                let x_off = if frame == 120 {
                    (x - 16.0).max(2.0)
                } else if frame >= 10 {
                    (x - 6.0).max(2.0)
                } else {
                    (x - 3.0).max(2.0)
                };
                Canvas::set_left(&lbl, x_off);
                Canvas::set_top(&lbl, 1.0);
                self.ruler_canvas.children().add(lbl);
            }
        }

        // Red keyframe markers (classic vertical red ticks)
        let keys = self.keyframes.borrow().clone();
        for kf in keys {
            if !(1..=120).contains(&kf) {
                continue;
            }
            let x = self.x_from_frame(kf as f64, w);
            let mark = Rectangle::new();
            mark.set_width(2.5);
            mark.set_height(15.0);
            mark.set_fill(Some(key_brush.clone()));
            Canvas::set_left(&mark, x - 1.25);
            Canvas::set_top(&mark, 10.0);
            self.ruler_canvas.children().add(mark);
        }

        // Refresh playhead position for the new width
        let x = self.x_from_frame(self.current_frame.get(), w);
        let ph_x = (x - 12.0).clamp(1.0, (w - 25.0).max(1.0));
        Canvas::set_left(&self.playhead_box, ph_x);
    }
}

/// Primary timeline text token re-export for studio chrome harmony.
pub fn timeline_text_primary() -> Color {
    STUDIO_TEXT_PRIMARY
}
