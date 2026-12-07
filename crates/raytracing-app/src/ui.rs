//! Interactive FerroUI dark-studio interface for ProGPU multi-tier ray tracing.

use crate::engine::{FrameReport, RayTracingEngine};
use ferroui_base::input::{
    InputElement, PointerCaptureLostEventArgs, PointerEventArgs, PointerPressedEventArgs,
    PointerReleasedEventArgs, PointerWheelEventArgs,
};
use ferroui_base::layout::{HorizontalAlignment, Orientation, VerticalAlignment};
#[cfg(not(target_os = "emscripten"))]
use ferroui_base::media::FontFamily;
use ferroui_base::media::imaging::WriteableBitmap;
use ferroui_base::media::immutable::ImmutableSolidColorBrush;
use ferroui_base::media::{Color, FontWeight, IBrush, IImage, Stretch, TextWrapping};
use ferroui_base::platform::{AlphaFormat, PixelFormat};
use ferroui_base::threading::DispatcherTimer;
use ferroui_base::{BoxedValue, CornerRadius, PixelSize, Ref, Thickness, Vector};
use ferroui_controls::{
    Border, Button, CheckBox, ColumnDefinition, Control, Grid, GridLength, Image, RowDefinition,
    ScrollViewer, Slider, StackPanel, TextBlock, WrapPanel,
};
use progpu::ray_tracing::{
    RayTracingBackendPreference, RayTracingPresetScene, RayTracingRenderSettings, RayTracingTier,
    RayTracingToneMapping,
};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;

const RESOLUTIONS: &[(u32, u32, &str)] = &[
    (320, 200, "320×200"),
    (480, 300, "480×300"),
    (640, 400, "640×400"),
    (800, 500, "800×500"),
];

const TIER_CHOICES: &[(RayTracingBackendPreference, &str)] = &[
    (RayTracingBackendPreference::Auto, "Auto"),
    (
        RayTracingBackendPreference::HardwarePipeline,
        "HW RT Pipeline",
    ),
    (
        RayTracingBackendPreference::HardwareRayQuery,
        "HW Ray Query",
    ),
    (RayTracingBackendPreference::ComputeBvh, "Compute BVH"),
    (RayTracingBackendPreference::CpuReference, "CPU Ref"),
];

const TONE_CHOICES: &[(RayTracingToneMapping, &str)] = &[
    (RayTracingToneMapping::AcesFilmic, "ACES"),
    (RayTracingToneMapping::Reinhard, "Reinhard"),
    (RayTracingToneMapping::Linear, "Linear"),
];

struct StudioState {
    engine: RayTracingEngine,
    settings: RayTracingRenderSettings,
    paused: bool,
    auto_orbit: bool,
    dragging: bool,
    last_pointer: Option<(f64, f64)>,
    last_report: Option<FrameReport>,
    max_accum_frames: u32,
}

/// Top-level FerroUI Ray Tracing Studio shell.
pub struct RayTracingStudio {
    root: Ref<Border>,
    state: Rc<RefCell<StudioState>>,
    viewport_image: Ref<Image>,
    tier_badge: Ref<Border>,
    tier_badge_text: Ref<TextBlock>,
    telemetry_text: Ref<TextBlock>,
    footer_text: Ref<TextBlock>,
    camera_text: Ref<TextBlock>,
    caps_text: Ref<TextBlock>,
    bounces_label: Ref<TextBlock>,
    spp_label: Ref<TextBlock>,
    exposure_label: Ref<TextBlock>,
    pause_btn: Ref<Button>,
    orbit_btn: Ref<Button>,
    scene_buttons: Vec<(RayTracingPresetScene, Ref<Button>)>,
    tier_buttons: Vec<(RayTracingBackendPreference, Ref<Button>)>,
    res_buttons: Vec<(u32, u32, Ref<Button>)>,
    tone_buttons: Vec<(RayTracingToneMapping, Ref<Button>)>,
    bitmap: RefCell<Option<WriteableBitmap>>,
    timer: RefCell<Option<Rc<DispatcherTimer>>>,
    tick_guard: Cell<bool>,
}

fn brush(color: Color) -> Rc<dyn IBrush> {
    Rc::new(ImmutableSolidColorBrush::new(color))
}

fn boxed_text(s: &str) -> BoxedValue {
    Rc::new(s.to_owned()) as BoxedValue
}

fn label(s: &str, size: f64, weight: FontWeight, color: Color) -> Ref<TextBlock> {
    let tb = TextBlock::new();
    tb.set_text(Some(s));
    tb.set_font_size(size);
    tb.set_font_weight(weight);
    tb.set_foreground(Some(brush(color)));
    tb.set_text_wrapping(TextWrapping::Wrap);
    tb
}

fn mono_label(s: &str, size: f64, color: Color) -> Ref<TextBlock> {
    let tb = label(s, size, FontWeight::Normal, color);
    #[cfg(not(target_os = "emscripten"))]
    tb.set_font_family(FontFamily::new("monospace"));
    tb
}

fn panel_card(title: &str, body: &Control) -> Ref<Border> {
    let stack = StackPanel::new();
    stack.set_spacing(8.0);
    stack.children().add(label(
        title,
        12.5,
        FontWeight::SemiBold,
        Color::from_rgb(0x94, 0xA3, 0xB8),
    ));
    stack.children().add(body.to_ref());

    let card = Border::new();
    card.set_background(Some(brush(Color::from_rgb(0x11, 0x18, 0x27))));
    card.set_border_brush(Some(brush(Color::from_rgb(0x1E, 0x29, 0x3B))));
    card.set_border_thickness(Thickness::uniform(1.0));
    card.set_corner_radius(CornerRadius::uniform(10.0));
    card.set_padding(Thickness::uniform(12.0));
    card.set_child(Some(stack.upcast::<Control>()));
    card
}

fn pill_button(text: &str) -> Ref<Button> {
    let btn = Button::new();
    btn.set_content(Some(boxed_text(text)));
    btn.set_padding(Thickness::new(10.0, 5.0, 10.0, 5.0));
    btn.set_corner_radius(CornerRadius::uniform(6.0));
    btn.set_font_size(12.0);
    btn
}

fn tier_color(tier: RayTracingTier) -> Color {
    match tier {
        RayTracingTier::HardwarePipeline => Color::from_rgb(0x7C, 0x3A, 0xED),
        RayTracingTier::HardwareRayQuery => Color::from_rgb(0x05, 0x96, 0x69),
        RayTracingTier::ComputeBvh => Color::from_rgb(0x02, 0x84, 0xC7),
        RayTracingTier::CpuReference => Color::from_rgb(0xD9, 0x77, 0x06),
    }
}

impl RayTracingStudio {
    /// Build the interactive FerroUI Ray Tracing Studio shell and start progressive rendering.
    pub fn new() -> Rc<Self> {
        let engine = RayTracingEngine::new();
        #[cfg(target_os = "emscripten")]
        let (default_w, default_h) = (480, 300);
        #[cfg(not(target_os = "emscripten"))]
        let (default_w, default_h) = (640, 400);

        let settings = RayTracingRenderSettings {
            width: default_w,
            height: default_h,
            samples_per_frame: 1,
            max_bounces: 5,
            exposure: 1.15,
            enable_accumulation: true,
            enable_shadows: true,
            enable_reflections: true,
            enable_ambient_occlusion: true,
            tone_mapping: RayTracingToneMapping::AcesFilmic,
            backend_preference: RayTracingBackendPreference::Auto,
            frame_index: 0,
        };

        let initial_tier = engine.capabilities().best_tier;
        let initial_caps_summary = engine.parity_summary();
        let initial_adapter = engine.capabilities().adapter_summary.clone();

        let state = Rc::new(RefCell::new(StudioState {
            engine,
            settings,
            paused: false,
            auto_orbit: false,
            dragging: false,
            last_pointer: None,
            last_report: None,
            max_accum_frames: 256,
        }));

        // --- Header bar ------------------------------------------------------
        let header_grid = Grid::new();
        header_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));
        header_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::star()));
        header_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));

        let title_stack = StackPanel::new();
        title_stack.set_orientation(Orientation::Horizontal);
        title_stack.set_spacing(10.0);
        title_stack.set_vertical_alignment(VerticalAlignment::Center);
        title_stack.children().add(label(
            "FerroUI Ray Tracing Studio",
            16.5,
            FontWeight::Bold,
            Color::from_rgb(0xF8, 0xFA, 0xFC),
        ));

        let tier_badge_text = label(
            initial_tier.display_name(),
            11.5,
            FontWeight::SemiBold,
            Color::from_rgb(0xFF, 0xFF, 0xFF),
        );
        let tier_badge = Border::new();
        tier_badge.set_background(Some(brush(tier_color(initial_tier))));
        tier_badge.set_corner_radius(CornerRadius::uniform(999.0));
        tier_badge.set_padding(Thickness::new(10.0, 3.0, 10.0, 3.0));
        tier_badge.set_vertical_alignment(VerticalAlignment::Center);
        tier_badge.set_child(Some(tier_badge_text.clone().upcast::<Control>()));
        title_stack.children().add(tier_badge.clone());
        Grid::set_column(&title_stack, 0);
        header_grid.children().add(title_stack);

        let telemetry_text = mono_label(
            "Initializing ProGPU ray tracer...",
            12.0,
            Color::from_rgb(0xCB, 0xD5, 0xE1),
        );
        telemetry_text.set_horizontal_alignment(HorizontalAlignment::Center);
        telemetry_text.set_vertical_alignment(VerticalAlignment::Center);
        telemetry_text.set_margin(Thickness::new(12.0, 0.0, 12.0, 0.0));
        Grid::set_column(&telemetry_text, 1);
        header_grid.children().add(telemetry_text.clone());

        let header_actions = StackPanel::new();
        header_actions.set_orientation(Orientation::Horizontal);
        header_actions.set_spacing(6.0);
        header_actions.set_vertical_alignment(VerticalAlignment::Center);
        let pause_btn = pill_button("Pause");
        let reset_accum_btn = pill_button("Reset Accum");
        let reset_cam_btn = pill_button("Reset Camera");
        let orbit_btn = pill_button("Auto-Orbit: Off");
        for btn in [
            pause_btn.clone(),
            reset_accum_btn.clone(),
            reset_cam_btn.clone(),
            orbit_btn.clone(),
        ] {
            header_actions.children().add(btn);
        }
        Grid::set_column(&header_actions, 2);
        header_grid.children().add(header_actions);

        let header_bar = Border::new();
        header_bar.set_background(Some(brush(Color::from_rgb(0x0D, 0x13, 0x22))));
        header_bar.set_border_brush(Some(brush(Color::from_rgb(0x1E, 0x29, 0x3B))));
        header_bar.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        header_bar.set_padding(Thickness::new(16.0, 10.0, 16.0, 10.0));
        header_bar.set_child(Some(header_grid.upcast::<Control>()));

        // --- Left sidebar: Scene gallery + camera HUD ------------------------
        let scenes_stack = StackPanel::new();
        scenes_stack.set_spacing(6.0);
        let mut scene_buttons = Vec::with_capacity(RayTracingPresetScene::ALL.len());
        for preset in RayTracingPresetScene::ALL {
            let btn = Button::new();
            btn.set_horizontal_alignment(HorizontalAlignment::Stretch);
            btn.set_horizontal_content_alignment(HorizontalAlignment::Left);
            btn.set_padding(Thickness::new(10.0, 8.0, 10.0, 8.0));
            btn.set_corner_radius(CornerRadius::uniform(8.0));

            let content = StackPanel::new();
            content.set_spacing(2.0);
            content.children().add(label(
                preset.title(),
                13.0,
                FontWeight::SemiBold,
                Color::from_rgb(0xF1, 0xF5, 0xF9),
            ));
            content.children().add(label(
                preset.subtitle(),
                11.0,
                FontWeight::Normal,
                Color::from_rgb(0x94, 0xA3, 0xB8),
            ));
            btn.set_content(Some(Control::boxed(content)));
            scenes_stack.children().add(btn.clone());
            scene_buttons.push((preset, btn));
        }

        let camera_text = mono_label(
            "Drag viewport to orbit\nScroll wheel to zoom",
            11.5,
            Color::from_rgb(0x94, 0xA3, 0xB8),
        );

        let left_stack = StackPanel::new();
        left_stack.set_spacing(12.0);
        left_stack.children().add(panel_card(
            "CURATED SCENES",
            &scenes_stack.upcast::<Control>(),
        ));
        left_stack.children().add(panel_card(
            "CAMERA & INTERACTION",
            &camera_text.clone().upcast::<Control>(),
        ));

        let left_scroll = ScrollViewer::new();
        left_scroll.set_padding(Thickness::uniform(12.0));
        left_scroll.set_content(Some(Control::boxed(left_stack)));

        // --- Center viewport -------------------------------------------------
        let viewport_image = Image::new();
        viewport_image.set_stretch(Stretch::Uniform);
        viewport_image.set_horizontal_alignment(HorizontalAlignment::Stretch);
        viewport_image.set_vertical_alignment(VerticalAlignment::Stretch);

        let viewport_stage = Border::new();
        viewport_stage.set_background(Some(brush(Color::from_rgb(0x05, 0x08, 0x11))));
        viewport_stage.set_border_brush(Some(brush(Color::from_rgb(0x1E, 0x29, 0x3B))));
        viewport_stage.set_border_thickness(Thickness::uniform(1.0));
        viewport_stage.set_corner_radius(CornerRadius::uniform(12.0));
        viewport_stage.set_padding(Thickness::uniform(6.0));
        viewport_stage.set_child(Some(viewport_image.clone().upcast::<Control>()));

        let footer_text = mono_label(
            &format!("Adapter: {initial_adapter}  ·  ProGPU wgpu 31 Ray Tracing"),
            11.5,
            Color::from_rgb(0x94, 0xA3, 0xB8),
        );
        footer_text.set_horizontal_alignment(HorizontalAlignment::Center);
        footer_text.set_margin(Thickness::new(0.0, 8.0, 0.0, 0.0));

        let center_grid = Grid::new();
        center_grid
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::star()));
        center_grid
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        center_grid.set_margin(Thickness::new(0.0, 12.0, 0.0, 12.0));
        Grid::set_row(&viewport_stage, 0);
        center_grid.children().add(viewport_stage.clone());
        Grid::set_row(&footer_text, 1);
        center_grid.children().add(footer_text.clone());

        // --- Right inspector: Tier, quality, toggles, capabilities -----------
        let tier_wrap = WrapPanel::new();
        tier_wrap.set_item_spacing(6.0);
        tier_wrap.set_line_spacing(6.0);
        let mut tier_buttons = Vec::with_capacity(TIER_CHOICES.len());
        for &(pref, name) in TIER_CHOICES {
            let btn = pill_button(name);
            tier_wrap.children().add(btn.clone());
            tier_buttons.push((pref, btn));
        }

        let res_wrap = WrapPanel::new();
        res_wrap.set_item_spacing(6.0);
        res_wrap.set_line_spacing(6.0);
        let mut res_buttons = Vec::with_capacity(RESOLUTIONS.len());
        for &(w, h, text) in RESOLUTIONS {
            let btn = pill_button(text);
            res_wrap.children().add(btn.clone());
            res_buttons.push((w, h, btn));
        }

        let bounces_label = label(
            "Max Bounces: 5",
            12.0,
            FontWeight::Medium,
            Color::from_rgb(0xE2, 0xE8, 0xF0),
        );
        let bounces_slider = Slider::new();
        bounces_slider.set_minimum(1.0);
        bounces_slider.set_maximum(10.0);
        bounces_slider.set_range_value(5.0);

        let spp_label = label(
            "Samples / Frame: 1",
            12.0,
            FontWeight::Medium,
            Color::from_rgb(0xE2, 0xE8, 0xF0),
        );
        let spp_slider = Slider::new();
        spp_slider.set_minimum(1.0);
        spp_slider.set_maximum(4.0);
        spp_slider.set_range_value(1.0);

        let exposure_label = label(
            "Exposure: 1.15",
            12.0,
            FontWeight::Medium,
            Color::from_rgb(0xE2, 0xE8, 0xF0),
        );
        let exposure_slider = Slider::new();
        exposure_slider.set_minimum(0.4);
        exposure_slider.set_maximum(2.4);
        exposure_slider.set_range_value(1.15);

        let tone_wrap = WrapPanel::new();
        tone_wrap.set_item_spacing(6.0);
        tone_wrap.set_line_spacing(6.0);
        let mut tone_buttons = Vec::with_capacity(TONE_CHOICES.len());
        for &(tm, name) in TONE_CHOICES {
            let btn = pill_button(name);
            tone_wrap.children().add(btn.clone());
            tone_buttons.push((tm, btn));
        }

        let accum_cb = CheckBox::new();
        accum_cb.set_content(Some(boxed_text("Progressive Accumulation")));
        accum_cb.set_is_checked(Some(true));

        let shadows_cb = CheckBox::new();
        shadows_cb.set_content(Some(boxed_text("Soft Shadows")));
        shadows_cb.set_is_checked(Some(true));

        let refl_cb = CheckBox::new();
        refl_cb.set_content(Some(boxed_text("Metallic Reflections")));
        refl_cb.set_is_checked(Some(true));

        let ao_cb = CheckBox::new();
        ao_cb.set_content(Some(boxed_text("Ambient Occlusion / GI")));
        ao_cb.set_is_checked(Some(true));

        let quality_stack = StackPanel::new();
        quality_stack.set_spacing(8.0);
        quality_stack.children().add(label(
            "Resolution",
            11.5,
            FontWeight::Medium,
            Color::from_rgb(0x94, 0xA3, 0xB8),
        ));
        quality_stack.children().add(res_wrap);
        quality_stack.children().add(bounces_label.clone());
        quality_stack.children().add(bounces_slider.clone());
        quality_stack.children().add(spp_label.clone());
        quality_stack.children().add(spp_slider.clone());
        quality_stack.children().add(exposure_label.clone());
        quality_stack.children().add(exposure_slider.clone());
        quality_stack.children().add(label(
            "Tone Mapping",
            11.5,
            FontWeight::Medium,
            Color::from_rgb(0x94, 0xA3, 0xB8),
        ));
        quality_stack.children().add(tone_wrap);
        quality_stack.children().add(accum_cb.clone());
        quality_stack.children().add(shadows_cb.clone());
        quality_stack.children().add(refl_cb.clone());
        quality_stack.children().add(ao_cb.clone());

        let caps_text = mono_label(
            &initial_caps_summary,
            11.0,
            Color::from_rgb(0xCB, 0xD5, 0xE1),
        );

        let right_stack = StackPanel::new();
        right_stack.set_spacing(12.0);
        right_stack.children().add(panel_card(
            "RAY TRACING TIER",
            &tier_wrap.upcast::<Control>(),
        ));
        right_stack.children().add(panel_card(
            "PATH TRACER CONTROLS",
            &quality_stack.upcast::<Control>(),
        ));
        right_stack.children().add(panel_card(
            "PROGPU CAPABILITIES & 3-WAY PARITY",
            &caps_text.clone().upcast::<Control>(),
        ));

        let right_scroll = ScrollViewer::new();
        right_scroll.set_padding(Thickness::uniform(12.0));
        right_scroll.set_content(Some(Control::boxed(right_stack)));

        // --- Main workspace grid ---------------------------------------------
        let workspace = Grid::new();
        workspace
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::from_pixels(250.0)));
        workspace
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::star()));
        workspace
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::from_pixels(300.0)));
        Grid::set_column(&left_scroll, 0);
        workspace.children().add(left_scroll);
        Grid::set_column(&center_grid, 1);
        workspace.children().add(center_grid);
        Grid::set_column(&right_scroll, 2);
        workspace.children().add(right_scroll);

        let root_grid = Grid::new();
        root_grid
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        root_grid
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::star()));
        Grid::set_row(&header_bar, 0);
        root_grid.children().add(header_bar);
        Grid::set_row(&workspace, 1);
        root_grid.children().add(workspace);

        let root = Border::new();
        root.set_background(Some(brush(Color::from_rgb(0x09, 0x0D, 0x16))));
        root.set_child(Some(root_grid.upcast::<Control>()));

        let studio = Rc::new(Self {
            root,
            state,
            viewport_image,
            tier_badge,
            tier_badge_text,
            telemetry_text,
            footer_text,
            camera_text,
            caps_text,
            bounces_label,
            spp_label,
            exposure_label,
            pause_btn,
            orbit_btn,
            scene_buttons,
            tier_buttons,
            res_buttons,
            tone_buttons,
            bitmap: RefCell::new(None),
            timer: RefCell::new(None),
            tick_guard: Cell::new(false),
        });

        studio.wire_events(
            &viewport_stage,
            &reset_accum_btn,
            &reset_cam_btn,
            &bounces_slider,
            &spp_slider,
            &exposure_slider,
            &accum_cb,
            &shadows_cb,
            &refl_cb,
            &ao_cb,
        );
        studio.refresh_button_states();
        studio.render_one_step();
        studio.start_render_loop();
        studio
    }

    /// Root FerroUI control to attach to a [`ferroui_controls::Window`] or single-view host.
    pub fn root(&self) -> Ref<Border> {
        self.root.clone()
    }

    #[allow(clippy::too_many_arguments)]
    fn wire_events(
        self: &Rc<Self>,
        viewport_stage: &Ref<Border>,
        reset_accum_btn: &Ref<Button>,
        reset_cam_btn: &Ref<Button>,
        bounces_slider: &Ref<Slider>,
        spp_slider: &Ref<Slider>,
        exposure_slider: &Ref<Slider>,
        accum_cb: &Ref<CheckBox>,
        shadows_cb: &Ref<CheckBox>,
        refl_cb: &Ref<CheckBox>,
        ao_cb: &Ref<CheckBox>,
    ) {
        // Scene buttons
        for (preset, btn) in &self.scene_buttons {
            let studio = Rc::downgrade(self);
            let preset = *preset;
            btn.click(move |_, _| {
                if let Some(s) = studio.upgrade() {
                    {
                        let mut st = s.state.borrow_mut();
                        st.engine.load_preset(preset);
                    }
                    s.refresh_button_states();
                    s.render_one_step();
                }
            });
        }

        // Tier buttons
        for (pref, btn) in &self.tier_buttons {
            let studio = Rc::downgrade(self);
            let pref = *pref;
            btn.click(move |_, _| {
                if let Some(s) = studio.upgrade() {
                    {
                        let mut st = s.state.borrow_mut();
                        if st.engine.supports_preference(pref) {
                            st.settings.backend_preference = pref;
                            st.engine.reset_accumulation();
                        }
                    }
                    s.refresh_button_states();
                    s.render_one_step();
                }
            });
        }

        // Resolution buttons
        for &(w, h, ref btn) in &self.res_buttons {
            let studio = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(s) = studio.upgrade() {
                    {
                        let mut st = s.state.borrow_mut();
                        st.settings.width = w;
                        st.settings.height = h;
                        st.engine.reset_accumulation();
                    }
                    s.refresh_button_states();
                    s.render_one_step();
                }
            });
        }

        // Tone-mapping buttons
        for &(tm, ref btn) in &self.tone_buttons {
            let studio = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(s) = studio.upgrade() {
                    {
                        let mut st = s.state.borrow_mut();
                        st.settings.tone_mapping = tm;
                        st.engine.reset_accumulation();
                    }
                    s.refresh_button_states();
                    s.render_one_step();
                }
            });
        }

        // Header action buttons
        {
            let studio = Rc::downgrade(self);
            self.pause_btn.click(move |_, _| {
                if let Some(s) = studio.upgrade() {
                    let paused = {
                        let mut st = s.state.borrow_mut();
                        st.paused = !st.paused;
                        st.paused
                    };
                    s.pause_btn.set_content(Some(boxed_text(if paused {
                        "Resume"
                    } else {
                        "Pause"
                    })));
                }
            });
        }
        {
            let studio = Rc::downgrade(self);
            reset_accum_btn.click(move |_, _| {
                if let Some(s) = studio.upgrade() {
                    s.state.borrow_mut().engine.reset_accumulation();
                    s.render_one_step();
                }
            });
        }
        {
            let studio = Rc::downgrade(self);
            reset_cam_btn.click(move |_, _| {
                if let Some(s) = studio.upgrade() {
                    s.state.borrow_mut().engine.reset_camera();
                    s.render_one_step();
                }
            });
        }
        {
            let studio = Rc::downgrade(self);
            self.orbit_btn.click(move |_, _| {
                if let Some(s) = studio.upgrade() {
                    let active = {
                        let mut st = s.state.borrow_mut();
                        st.auto_orbit = !st.auto_orbit;
                        st.auto_orbit
                    };
                    s.orbit_btn.set_content(Some(boxed_text(if active {
                        "Auto-Orbit: On"
                    } else {
                        "Auto-Orbit: Off"
                    })));
                }
            });
        }

        // Sliders
        {
            let studio = Rc::downgrade(self);
            bounces_slider.value_changed(move |_, e| {
                if let Some(s) = studio.upgrade() {
                    let val = e.new_value().round().clamp(1.0, 10.0) as u32;
                    {
                        let mut st = s.state.borrow_mut();
                        if st.settings.max_bounces != val {
                            st.settings.max_bounces = val;
                            st.engine.reset_accumulation();
                        }
                    }
                    s.bounces_label
                        .set_text(Some(&format!("Max Bounces: {val}")));
                }
            });
        }
        {
            let studio = Rc::downgrade(self);
            spp_slider.value_changed(move |_, e| {
                if let Some(s) = studio.upgrade() {
                    let val = e.new_value().round().clamp(1.0, 4.0) as u32;
                    {
                        let mut st = s.state.borrow_mut();
                        if st.settings.samples_per_frame != val {
                            st.settings.samples_per_frame = val;
                            st.engine.reset_accumulation();
                        }
                    }
                    s.spp_label
                        .set_text(Some(&format!("Samples / Frame: {val}")));
                }
            });
        }
        {
            let studio = Rc::downgrade(self);
            exposure_slider.value_changed(move |_, e| {
                if let Some(s) = studio.upgrade() {
                    let val = e.new_value().clamp(0.4, 2.4) as f32;
                    {
                        let mut st = s.state.borrow_mut();
                        st.settings.exposure = val;
                        st.engine.reset_accumulation();
                    }
                    s.exposure_label
                        .set_text(Some(&format!("Exposure: {val:.2}")));
                }
            });
        }

        // CheckBoxes
        {
            let studio = Rc::downgrade(self);
            let cb = accum_cb.clone();
            accum_cb.is_checked_changed(move |_, _| {
                if let Some(s) = studio.upgrade() {
                    let checked = cb.is_checked().unwrap_or(true);
                    let mut st = s.state.borrow_mut();
                    st.settings.enable_accumulation = checked;
                    st.engine.reset_accumulation();
                }
            });
        }
        {
            let studio = Rc::downgrade(self);
            let cb = shadows_cb.clone();
            shadows_cb.is_checked_changed(move |_, _| {
                if let Some(s) = studio.upgrade() {
                    let checked = cb.is_checked().unwrap_or(true);
                    let mut st = s.state.borrow_mut();
                    st.settings.enable_shadows = checked;
                    st.engine.reset_accumulation();
                }
            });
        }
        {
            let studio = Rc::downgrade(self);
            let cb = refl_cb.clone();
            refl_cb.is_checked_changed(move |_, _| {
                if let Some(s) = studio.upgrade() {
                    let checked = cb.is_checked().unwrap_or(true);
                    let mut st = s.state.borrow_mut();
                    st.settings.enable_reflections = checked;
                    st.engine.reset_accumulation();
                }
            });
        }
        {
            let studio = Rc::downgrade(self);
            let cb = ao_cb.clone();
            ao_cb.is_checked_changed(move |_, _| {
                if let Some(s) = studio.upgrade() {
                    let checked = cb.is_checked().unwrap_or(true);
                    let mut st = s.state.borrow_mut();
                    st.settings.enable_ambient_occlusion = checked;
                    st.engine.reset_accumulation();
                }
            });
        }

        // Interactive viewport pointer orbit + wheel zoom
        {
            let studio = Rc::downgrade(self);
            let stage_weak = viewport_stage.downgrade();
            viewport_stage.add_handler(
                InputElement::pointer_pressed_event(),
                move |_, e: &PointerPressedEventArgs| {
                    let (Some(s), Some(stage)) = (studio.upgrade(), stage_weak.upgrade()) else {
                        return;
                    };
                    let pt = e.get_current_point(Some(&stage));
                    let mut st = s.state.borrow_mut();
                    st.dragging = true;
                    st.last_pointer = Some((pt.position.x, pt.position.y));
                    let target: Ref<InputElement> = stage.upcast();
                    e.pointer().capture(Some(&target));
                },
            );
        }
        {
            let studio = Rc::downgrade(self);
            let stage_weak = viewport_stage.downgrade();
            viewport_stage.add_handler(
                InputElement::pointer_moved_event(),
                move |_, e: &PointerEventArgs| {
                    let (Some(s), Some(stage)) = (studio.upgrade(), stage_weak.upgrade()) else {
                        return;
                    };
                    let pt = e.get_current_point(Some(&stage));
                    let mut moved = false;
                    {
                        let mut st = s.state.borrow_mut();
                        if st.dragging
                            && let Some((lx, ly)) = st.last_pointer
                        {
                            let dx = (pt.position.x - lx) as f32;
                            let dy = (pt.position.y - ly) as f32;
                            if dx.abs() > 0.25 || dy.abs() > 0.25 {
                                st.engine.orbit_camera(dx, dy);
                                st.last_pointer = Some((pt.position.x, pt.position.y));
                                moved = true;
                            }
                        }
                    }
                    if moved {
                        s.render_one_step();
                    }
                },
            );
        }
        {
            let studio = Rc::downgrade(self);
            viewport_stage.add_handler(
                InputElement::pointer_released_event(),
                move |_, e: &PointerReleasedEventArgs| {
                    if let Some(s) = studio.upgrade() {
                        let mut st = s.state.borrow_mut();
                        st.dragging = false;
                        st.last_pointer = None;
                    }
                    if e.pointer().captured().is_some() {
                        e.pointer().capture(None);
                    }
                },
            );
        }
        {
            let studio = Rc::downgrade(self);
            viewport_stage.add_handler(
                InputElement::pointer_capture_lost_event(),
                move |_, _: &PointerCaptureLostEventArgs| {
                    if let Some(s) = studio.upgrade() {
                        let mut st = s.state.borrow_mut();
                        st.dragging = false;
                        st.last_pointer = None;
                    }
                },
            );
        }
        {
            let studio = Rc::downgrade(self);
            viewport_stage.add_handler(
                InputElement::pointer_wheel_changed_event(),
                move |_, e: &PointerWheelEventArgs| {
                    if let Some(s) = studio.upgrade() {
                        let dy = e.delta().y as f32;
                        if dy.abs() > 0.001 {
                            s.state.borrow_mut().engine.zoom_camera(dy);
                            e.set_handled(true);
                            s.render_one_step();
                        }
                    }
                },
            );
        }
    }

    fn start_render_loop(self: &Rc<Self>) {
        let timer = DispatcherTimer::new();
        timer.set_interval(Duration::from_millis(33));
        let weak = Rc::downgrade(self);
        timer.tick(move |_| {
            if let Some(studio) = weak.upgrade() {
                studio.on_timer_tick();
            }
        });
        timer.start();
        *self.timer.borrow_mut() = Some(timer);
    }

    fn on_timer_tick(&self) {
        if self.tick_guard.get() {
            return;
        }
        let should_step = {
            let mut st = self.state.borrow_mut();
            if st.paused {
                false
            } else if st.auto_orbit {
                st.engine.orbit_camera(2.4, 0.0);
                true
            } else if !st.settings.enable_accumulation {
                true
            } else {
                st.engine.accumulated_frames() < st.max_accum_frames
            }
        };
        if should_step {
            self.render_one_step();
        }
    }

    /// Render a single frame and push RGBA8 pixels into the viewport `WriteableBitmap`.
    pub fn render_one_step(&self) {
        if self.tick_guard.replace(true) {
            return;
        }

        let result = {
            let mut st = self.state.borrow_mut();
            let settings = st.settings;
            st.engine.render_frame(&settings)
        };

        if let Ok((rgba, report)) = result {
            let tier_changed = self
                .state
                .borrow()
                .last_report
                .as_ref()
                .is_none_or(|prev| prev.active_tier != report.active_tier);
            self.upload_pixels(report.width, report.height, &rgba);
            self.update_hud(&report);
            self.state.borrow_mut().last_report = Some(report);
            if tier_changed {
                self.refresh_button_states();
            }
        }

        self.tick_guard.set(false);
    }

    fn upload_pixels(&self, width: u32, height: u32, rgba: &[u8]) {
        if width == 0 || height == 0 || rgba.len() != (width as usize) * (height as usize) * 4 {
            return;
        }
        let bmp = WriteableBitmap::from_pixels(
            PixelFormat::RGBA8888,
            AlphaFormat::Unpremul,
            rgba,
            PixelSize::new(width as i32, height as i32),
            Vector::new(96.0, 96.0),
            (width * 4) as i32,
        );
        let source: Rc<dyn IImage> = Rc::new(bmp);
        self.viewport_image.set_source(Some(source));
        // Keep bitmap alive only through Image source (previous one dropped cleanly).
        *self.bitmap.borrow_mut() = None;
    }

    fn update_hud(&self, report: &FrameReport) {
        let tier = report.active_tier;
        self.tier_badge
            .set_background(Some(brush(tier_color(tier))));
        self.tier_badge_text.set_text(Some(tier.display_name()));

        let mrays = if report.render_ms > 0.01 {
            (report.estimated_total_rays as f64) / (report.render_ms * 1_000.0)
        } else {
            0.0
        };
        self.telemetry_text.set_text(Some(&format!(
            "{}×{}  ·  {:.1} ms  ·  {:.1} Mrays/s  ·  {} spp  ·  {} tris  ·  {} BVH",
            report.width,
            report.height,
            report.render_ms,
            mrays,
            report.total_samples_per_pixel,
            report.triangle_count,
            report.bvh_node_count
        )));
        self.footer_text.set_text(Some(&format!(
            "{}  ·  {}  ·  {}",
            report.adapter_name,
            report.webgpu_status,
            tier.display_name()
        )));

        let st = self.state.borrow();
        let orbit = st.engine.camera_orbit();
        self.camera_text.set_text(Some(&format!(
            "Yaw: {:+.1}°   Pitch: {:+.1}°\nDist: {:.2}   FOV: {:.0}°\nDrag viewport to orbit · Scroll to zoom",
            orbit.yaw.to_degrees(),
            orbit.pitch.to_degrees(),
            orbit.distance,
            orbit.fov_y_degrees
        )));
        self.caps_text.set_text(Some(&st.engine.parity_summary()));
    }

    fn refresh_button_states(&self) {
        let st = self.state.borrow();
        let active_preset = st.engine.current_preset();
        let active_pref = st.settings.backend_preference;
        let active_w = st.settings.width;
        let active_h = st.settings.height;
        let active_tm = st.settings.tone_mapping;

        let active_bg = brush(Color::from_rgb(0x1D, 0x4E, 0xD8));
        let idle_bg = brush(Color::from_rgb(0x1E, 0x29, 0x3B));
        let disabled_bg = brush(Color::from_rgb(0x0F, 0x17, 0x2A));

        for (preset, btn) in &self.scene_buttons {
            btn.set_background(Some(if *preset == active_preset {
                active_bg.clone()
            } else {
                idle_bg.clone()
            }));
        }
        for (pref, btn) in &self.tier_buttons {
            let supported = st.engine.supports_preference(*pref);
            btn.set_is_enabled(supported);
            btn.set_background(Some(if *pref == active_pref {
                active_bg.clone()
            } else if supported {
                idle_bg.clone()
            } else {
                disabled_bg.clone()
            }));
        }
        for &(w, h, ref btn) in &self.res_buttons {
            btn.set_background(Some(if w == active_w && h == active_h {
                active_bg.clone()
            } else {
                idle_bg.clone()
            }));
        }
        for &(tm, ref btn) in &self.tone_buttons {
            btn.set_background(Some(if tm == active_tm {
                active_bg.clone()
            } else {
                idle_bg.clone()
            }));
        }
    }
}
