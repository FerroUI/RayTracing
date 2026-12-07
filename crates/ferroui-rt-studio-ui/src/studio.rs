//! Complete modern dark-neutral 3D DCC Studio workspace shell for FerroUI + ProGPU ray tracing.

use crate::theme::{
    ACCENT_CYAN, BG_CARD, BG_FRAME, BG_HEADER, BG_PANEL, BG_SHELF, BG_VIEWPORT, BORDER_HAIRLINE,
    BORDER_SUBTLE, BTN_ACCENT_GREEN, BTN_ACTIVE, BTN_DANGER, BTN_DISABLED, BTN_IDLE, TEXT_MUTED,
    TEXT_PRIMARY, TEXT_SECONDARY, boxed_text, brush, h_strip, mono, shelf_button, shelf_divider,
    slider_row, studio_section, tab_button, text, tier_badge_color, tool_button,
};
use crate::viewport::ViewportPresenter;
use ferroui_base::input::{
    InputElement, Key, KeyEventArgs, KeyModifiers, PointerCaptureLostEventArgs, PointerEventArgs,
    PointerPressedEventArgs, PointerReleasedEventArgs, PointerWheelEventArgs,
};
use ferroui_base::layout::{HorizontalAlignment, VerticalAlignment};
use ferroui_base::media::{Color, FontWeight, Stretch, TextWrapping};
use ferroui_base::threading::DispatcherTimer;
use ferroui_base::{CornerRadius, Ref, Thickness};
use ferroui_controls::{
    Border, Button, CheckBox, ColumnDefinition, Control, Grid, GridLength, Image, RowDefinition,
    ScrollViewer, Slider, StackPanel, TextBlock, WrapPanel,
};
use ferroui_rt_core::materials::{
    material_albedo, material_emissive_intensity, material_ior, material_roughness,
    set_material_albedo, set_material_emissive_intensity, set_material_ior, set_material_roughness,
};
use ferroui_rt_core::{
    CameraPresetView, LightingPreset, MaterialKind, MaterialPreset, PrimitiveSpec,
    StudioPresetScene, TransformTool,
};
use ferroui_rt_engine::{FrameTelemetry, StudioRayTracingEngine, StudioRenderConfig};
use ferroui_rt_ui_effects::{UiEffectParams, UiRayTracingEffectMode, UiRayTracingEffectsEngine};
use progpu::ray_tracing::{RayTracingBackendPreference, RayTracingToneMapping};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;

const RESOLUTIONS: &[(u32, u32, &str)] = &[
    (320, 200, "320×200"),
    (480, 300, "480×300"),
    (640, 400, "640×400"),
    (800, 500, "800×500"),
    (960, 600, "960×600"),
    (1280, 720, "1280×720"),
];

const TIER_CHOICES: &[(RayTracingBackendPreference, &str)] = &[
    (RayTracingBackendPreference::Auto, "Auto"),
    (RayTracingBackendPreference::HardwarePipeline, "HW RT Pipe"),
    (RayTracingBackendPreference::HardwareRayQuery, "HW Query"),
    (RayTracingBackendPreference::ComputeBvh, "Compute BVH"),
    (RayTracingBackendPreference::CpuReference, "CPU Ref"),
];

const TONE_CHOICES: &[(RayTracingToneMapping, &str)] = &[
    (RayTracingToneMapping::AcesFilmic, "ACES"),
    (RayTracingToneMapping::Reinhard, "Reinhard"),
    (RayTracingToneMapping::Linear, "Linear"),
];

/// Top-level studio workspace modes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StudioWorkspaceMode {
    #[default]
    ModelingAndLookDev,
    RealtimeRayTracing,
    UiRayTracedEffects,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum LeftDockTab {
    #[default]
    Outliner,
    Scenes,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum RightDockTab {
    #[default]
    Object,
    Material,
    Lighting,
    Render,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DragAction {
    None,
    Orbit,
    Pan,
    Dolly,
    TransformObject,
}

struct StudioState {
    mode: StudioWorkspaceMode,
    left_tab: LeftDockTab,
    right_tab: RightDockTab,
    active_tool: TransformTool,

    engine: StudioRayTracingEngine,
    config: StudioRenderConfig,
    ui_fx_engine: UiRayTracingEffectsEngine,
    ui_fx_params: UiEffectParams,

    paused: bool,
    realtime_playing: bool,
    auto_orbit: bool,
    interactive_cooldown: u8,

    drag_action: DragAction,
    press_pos: Option<(f64, f64)>,
    last_pointer: Option<(f64, f64)>,
    drag_moved: bool,
    last_telemetry: Option<FrameTelemetry>,
}

/// Complete FerroUI 3D Ray Tracing Studio shell.
pub struct RayTracingStudio {
    root: Ref<Border>,
    state: Rc<RefCell<StudioState>>,
    presenter: RefCell<ViewportPresenter>,
    viewport_image: Ref<Image>,
    viewport_stage: Ref<Border>,

    // Top bar & telemetry
    mode_buttons: Vec<(StudioWorkspaceMode, Ref<Button>)>,
    tier_badge: Ref<Border>,
    tier_badge_text: Ref<TextBlock>,
    telemetry_text: Ref<TextBlock>,
    play_rt_btn: Ref<Button>,
    pause_btn: Ref<Button>,
    undo_btn: Ref<Button>,
    redo_btn: Ref<Button>,

    // Shelf bars (3D shelf vs UI FX mode bar)
    shelf_3d_host: Ref<Border>,
    shelf_uifx_host: Ref<Border>,
    tool_buttons: Vec<(TransformTool, Ref<Button>)>,
    view_buttons: Vec<(CameraPresetView, Ref<Button>)>,
    uifx_mode_buttons: Vec<(UiRayTracingEffectMode, Ref<Button>)>,

    // Viewport overlays & status bar
    viewport_hud_text: Ref<TextBlock>,
    status_selected_text: Ref<TextBlock>,
    status_camera_text: Ref<TextBlock>,
    status_adapter_text: Ref<TextBlock>,
    ipr_btn: Ref<Button>,
    turntable_btn: Ref<Button>,

    // Left dock (Outliner + Scenes)
    left_outliner_tab_btn: Ref<Button>,
    left_scenes_tab_btn: Ref<Button>,
    left_outliner_scroll: Ref<ScrollViewer>,
    left_scenes_scroll: Ref<ScrollViewer>,
    outliner_list: Ref<StackPanel>,
    scene_buttons: Vec<(StudioPresetScene, Ref<Button>)>,

    // Right dock (Tabbed 3D Attribute Editor vs UI Optics)
    right_3d_host: Ref<Grid>,
    right_uifx_host: Ref<ScrollViewer>,
    right_tab_buttons: Vec<(RightDockTab, Ref<Button>)>,
    panel_object: Ref<ScrollViewer>,
    panel_material: Ref<ScrollViewer>,
    panel_lighting: Ref<ScrollViewer>,
    panel_render: Ref<ScrollViewer>,

    // Object inspector widgets
    obj_name_text: Ref<TextBlock>,
    obj_vis_cb: Ref<CheckBox>,
    obj_smooth_cb: Ref<CheckBox>,
    pos_x_lbl: Ref<TextBlock>,
    pos_x_sl: Ref<Slider>,
    pos_y_lbl: Ref<TextBlock>,
    pos_y_sl: Ref<Slider>,
    pos_z_lbl: Ref<TextBlock>,
    pos_z_sl: Ref<Slider>,
    rot_x_lbl: Ref<TextBlock>,
    rot_x_sl: Ref<Slider>,
    rot_y_lbl: Ref<TextBlock>,
    rot_y_sl: Ref<Slider>,
    rot_z_lbl: Ref<TextBlock>,
    rot_z_sl: Ref<Slider>,
    scale_lbl: Ref<TextBlock>,
    scale_sl: Ref<Slider>,
    subdiv_lbl: Ref<TextBlock>,
    subdiv_sl: Ref<Slider>,
    twist_lbl: Ref<TextBlock>,
    twist_sl: Ref<Slider>,
    taper_lbl: Ref<TextBlock>,
    taper_sl: Ref<Slider>,
    extrude_lbl: Ref<TextBlock>,
    extrude_sl: Ref<Slider>,

    // Material inspector widgets
    mat_kind_buttons: Vec<(MaterialKind, Ref<Button>)>,
    mat_swatch: Ref<Border>,
    mat_r_lbl: Ref<TextBlock>,
    mat_r_sl: Ref<Slider>,
    mat_g_lbl: Ref<TextBlock>,
    mat_g_sl: Ref<Slider>,
    mat_b_lbl: Ref<TextBlock>,
    mat_b_sl: Ref<Slider>,
    mat_rough_lbl: Ref<TextBlock>,
    mat_rough_sl: Ref<Slider>,
    mat_ior_lbl: Ref<TextBlock>,
    mat_ior_sl: Ref<Slider>,
    mat_emissive_lbl: Ref<TextBlock>,
    mat_emissive_sl: Ref<Slider>,

    // Lighting inspector widgets
    sun_elev_lbl: Ref<TextBlock>,
    sun_elev_sl: Ref<Slider>,
    sun_azim_lbl: Ref<TextBlock>,
    sun_azim_sl: Ref<Slider>,
    sun_int_lbl: Ref<TextBlock>,
    sun_int_sl: Ref<Slider>,
    sun_rad_lbl: Ref<TextBlock>,
    sun_rad_sl: Ref<Slider>,
    amb_int_lbl: Ref<TextBlock>,
    amb_int_sl: Ref<Slider>,
    pt_int_lbl: Ref<TextBlock>,
    pt_int_sl: Ref<Slider>,
    pt_y_lbl: Ref<TextBlock>,
    pt_y_sl: Ref<Slider>,

    // Render inspector widgets
    tier_buttons: Vec<(RayTracingBackendPreference, Ref<Button>)>,
    res_buttons: Vec<(u32, u32, Ref<Button>)>,
    tone_buttons: Vec<(RayTracingToneMapping, Ref<Button>)>,
    bounces_lbl: Ref<TextBlock>,
    spp_lbl: Ref<TextBlock>,
    target_spp_lbl: Ref<TextBlock>,
    exposure_lbl: Ref<TextBlock>,
    fov_lbl: Ref<TextBlock>,
    aperture_lbl: Ref<TextBlock>,
    focus_lbl: Ref<TextBlock>,
    ipr_scale_lbl: Ref<TextBlock>,
    caps_text: Ref<TextBlock>,

    // UI RT Effects inspector widgets
    uifx_desc_text: Ref<TextBlock>,
    uifx_anim_cb: Ref<CheckBox>,
    uifx_ior_lbl: Ref<TextBlock>,
    uifx_disp_lbl: Ref<TextBlock>,
    uifx_rough_lbl: Ref<TextBlock>,
    uifx_lz_lbl: Ref<TextBlock>,
    uifx_lrad_lbl: Ref<TextBlock>,
    uifx_elev_lbl: Ref<TextBlock>,
    uifx_bevel_lbl: Ref<TextBlock>,
    uifx_gi_lbl: Ref<TextBlock>,

    timer: RefCell<Option<Rc<DispatcherTimer>>>,
    tick_guard: Cell<bool>,
    syncing_controls: Cell<bool>,
}

impl RayTracingStudio {
    /// Construct the interactive 3D Studio workspace and start the progressive / real-time loop.
    pub fn new() -> Rc<Self> {
        let engine = StudioRayTracingEngine::new();
        let config = StudioRenderConfig::default();
        let ui_fx_engine = UiRayTracingEffectsEngine::new();
        let ui_fx_params = UiEffectParams::default();

        let initial_tier = engine.capabilities().best_tier;
        let initial_caps = engine.parity_summary();
        let initial_adapter = engine.capabilities().adapter_summary.clone();

        let state = Rc::new(RefCell::new(StudioState {
            mode: StudioWorkspaceMode::ModelingAndLookDev,
            left_tab: LeftDockTab::Outliner,
            right_tab: RightDockTab::Object,
            active_tool: TransformTool::Select,
            engine,
            config,
            ui_fx_engine,
            ui_fx_params,
            paused: false,
            realtime_playing: false,
            auto_orbit: false,
            interactive_cooldown: 0,
            drag_action: DragAction::None,
            press_pos: None,
            last_pointer: None,
            drag_moved: false,
            last_telemetry: None,
        }));

        // =====================================================================
        // ROW 0: Top Studio Bar (Brand · Workspace Modes · Telemetry · Transport)
        // =====================================================================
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

        let left_brand = h_strip(8.0);
        let badge_mark = Border::new();
        badge_mark.set_background(Some(brush(BTN_ACTIVE)));
        badge_mark.set_corner_radius(CornerRadius::uniform(5.0));
        badge_mark.set_padding(Thickness::new(7.0, 2.0, 7.0, 2.0));
        badge_mark.set_child(Some(
            text(
                "3D",
                11.5,
                FontWeight::Bold,
                Color::from_rgb(0xFF, 0xFF, 0xFF),
            )
            .upcast::<Control>(),
        ));
        left_brand.children().add(badge_mark);
        left_brand.children().add(text(
            "FerroUI 3D Studio",
            14.5,
            FontWeight::Bold,
            TEXT_PRIMARY,
        ));
        left_brand.children().add(shelf_divider());

        let mut mode_buttons = Vec::new();
        for (m, title) in [
            (StudioWorkspaceMode::ModelingAndLookDev, "3D Studio"),
            (StudioWorkspaceMode::RealtimeRayTracing, "Real-Time RT"),
            (StudioWorkspaceMode::UiRayTracedEffects, "UI RT Effects"),
        ] {
            let b = tab_button(title);
            left_brand.children().add(b.clone());
            mode_buttons.push((m, b));
        }
        Grid::set_column(&left_brand, 0);
        header_grid.children().add(left_brand);

        let center_telemetry = h_strip(8.0);
        center_telemetry.set_horizontal_alignment(HorizontalAlignment::Center);
        let tier_badge_text = text(
            initial_tier.display_name(),
            10.5,
            FontWeight::SemiBold,
            Color::from_rgb(0xFF, 0xFF, 0xFF),
        );
        let tier_badge = Border::new();
        tier_badge.set_background(Some(brush(tier_badge_color(initial_tier))));
        tier_badge.set_corner_radius(CornerRadius::uniform(4.0));
        tier_badge.set_padding(Thickness::new(8.0, 2.0, 8.0, 2.0));
        tier_badge.set_child(Some(tier_badge_text.clone().upcast::<Control>()));
        center_telemetry.children().add(tier_badge.clone());

        let telemetry_text = mono("Initializing ProGPU ray tracer...", 11.5, TEXT_SECONDARY);
        telemetry_text.set_text_wrapping(TextWrapping::NoWrap);
        center_telemetry.children().add(telemetry_text.clone());
        Grid::set_column(&center_telemetry, 1);
        header_grid.children().add(center_telemetry);

        let right_transport = h_strip(5.0);
        let play_rt_btn = tool_button("Play RT");
        let pause_btn = tool_button("Hold");
        let reset_accum_btn = tool_button("Reset");
        let undo_btn = tool_button("Undo");
        let redo_btn = tool_button("Redo");
        for b in [
            play_rt_btn.clone(),
            pause_btn.clone(),
            reset_accum_btn.clone(),
            undo_btn.clone(),
            redo_btn.clone(),
        ] {
            right_transport.children().add(b);
        }
        Grid::set_column(&right_transport, 2);
        header_grid.children().add(right_transport);

        let header_bar = Border::new();
        header_bar.set_background(Some(brush(BG_HEADER)));
        header_bar.set_border_brush(Some(brush(BORDER_HAIRLINE)));
        header_bar.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        header_bar.set_padding(Thickness::new(10.0, 6.0, 10.0, 6.0));
        header_bar.set_child(Some(header_grid.upcast::<Control>()));

        // =====================================================================
        // ROW 1: Modeling, Creation & Camera Shelf (switches to UI FX bar in UI mode)
        // =====================================================================
        let shelf_3d_row = h_strip(3.0);
        let mut tool_buttons = Vec::new();
        for tool in TransformTool::ALL {
            let b = shelf_button(tool.label());
            shelf_3d_row.children().add(b.clone());
            tool_buttons.push((tool, b));
        }
        shelf_3d_row.children().add(shelf_divider());

        let mut create_buttons: Vec<(PrimitiveSpec, Ref<Button>)> = Vec::new();
        for (spec, lbl) in [
            (PrimitiveSpec::default_cube(), "+Box"),
            (PrimitiveSpec::default_sphere(), "+Sph"),
            (PrimitiveSpec::default_cylinder(), "+Cyl"),
            (PrimitiveSpec::default_cone(), "+Cone"),
            (PrimitiveSpec::default_torus(), "+Torus"),
            (PrimitiveSpec::default_prism(), "+Prism"),
            (PrimitiveSpec::default_capsule(), "+Cap"),
            (PrimitiveSpec::default_beveled_block(), "+Bevel"),
        ] {
            let b = shelf_button(lbl);
            shelf_3d_row.children().add(b.clone());
            create_buttons.push((spec, b));
        }
        let add_light_shelf_btn = shelf_button("+Light");
        shelf_3d_row.children().add(add_light_shelf_btn.clone());
        shelf_3d_row.children().add(shelf_divider());

        let shelf_subdiv_btn = shelf_button("Subd");
        let shelf_drop_btn = shelf_button("Y=0");
        let shelf_dup_btn = shelf_button("Dup");
        let shelf_del_btn = shelf_button("Del");
        shelf_del_btn.set_background(Some(brush(Color::from_rgb(0x4A, 0x24, 0x26))));
        for b in [
            shelf_subdiv_btn.clone(),
            shelf_drop_btn.clone(),
            shelf_dup_btn.clone(),
            shelf_del_btn.clone(),
        ] {
            shelf_3d_row.children().add(b);
        }
        shelf_3d_row.children().add(shelf_divider());

        let mut view_buttons = Vec::new();
        for v in CameraPresetView::ALL {
            let b = shelf_button(v.label());
            shelf_3d_row.children().add(b.clone());
            view_buttons.push((v, b));
        }
        let frame_sel_btn = shelf_button("F");
        let frame_all_btn = shelf_button("Fit");
        shelf_3d_row.children().add(frame_sel_btn.clone());
        shelf_3d_row.children().add(frame_all_btn.clone());

        let shelf_3d_host = Border::new();
        shelf_3d_host.set_background(Some(brush(BG_SHELF)));
        shelf_3d_host.set_border_brush(Some(brush(BORDER_HAIRLINE)));
        shelf_3d_host.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        shelf_3d_host.set_padding(Thickness::new(10.0, 5.0, 10.0, 5.0));
        shelf_3d_host.set_child(Some(shelf_3d_row.upcast::<Control>()));

        // Alternate shelf for UI Ray-Traced Effects Lab
        let shelf_uifx_row = h_strip(6.0);
        shelf_uifx_row.children().add(text(
            "UI RAY-TRACED EFFECTS LAB:",
            11.0,
            FontWeight::SemiBold,
            ACCENT_CYAN,
        ));
        let mut uifx_mode_buttons = Vec::new();
        for m in UiRayTracingEffectMode::ALL {
            let b = tool_button(m.title());
            shelf_uifx_row.children().add(b.clone());
            uifx_mode_buttons.push((m, b));
        }
        shelf_uifx_row.children().add(shelf_divider());
        shelf_uifx_row.children().add(text(
            "Move cursor across viewport to steer 3D optical lens & area light",
            11.0,
            FontWeight::Normal,
            TEXT_SECONDARY,
        ));

        let shelf_uifx_host = Border::new();
        shelf_uifx_host.set_background(Some(brush(BG_SHELF)));
        shelf_uifx_host.set_border_brush(Some(brush(BORDER_HAIRLINE)));
        shelf_uifx_host.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        shelf_uifx_host.set_padding(Thickness::new(10.0, 5.0, 10.0, 5.0));
        shelf_uifx_host.set_child(Some(shelf_uifx_row.upcast::<Control>()));
        shelf_uifx_host.set_is_visible(false);

        let shelf_stack = StackPanel::new();
        shelf_stack.children().add(shelf_3d_host.clone());
        shelf_stack.children().add(shelf_uifx_host.clone());

        // =====================================================================
        // LEFT DOCK: Tabbed Outliner (Scene Hierarchy) + Curated Scenes (8)
        // =====================================================================
        let left_tabs_bar = h_strip(4.0);
        let left_outliner_tab_btn = tab_button("Outliner");
        let left_scenes_tab_btn = tab_button("Scenes (8)");
        left_tabs_bar.children().add(left_outliner_tab_btn.clone());
        left_tabs_bar.children().add(left_scenes_tab_btn.clone());
        let left_tabs_border = Border::new();
        left_tabs_border.set_background(Some(brush(BG_HEADER)));
        left_tabs_border.set_border_brush(Some(brush(BORDER_SUBTLE)));
        left_tabs_border.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        left_tabs_border.set_padding(Thickness::new(8.0, 6.0, 8.0, 6.0));
        left_tabs_border.set_child(Some(left_tabs_bar.upcast::<Control>()));

        let outliner_list = StackPanel::new();
        outliner_list.set_spacing(4.0);
        let left_outliner_scroll = ScrollViewer::new();
        left_outliner_scroll.set_padding(Thickness::uniform(8.0));
        left_outliner_scroll.set_content(Some(Control::boxed(outliner_list.clone())));

        let scenes_list = StackPanel::new();
        scenes_list.set_spacing(6.0);
        let mut scene_buttons = Vec::with_capacity(StudioPresetScene::ALL.len());
        for preset in StudioPresetScene::ALL {
            let btn = Button::new();
            btn.set_horizontal_alignment(HorizontalAlignment::Stretch);
            btn.set_horizontal_content_alignment(HorizontalAlignment::Left);
            btn.set_padding(Thickness::new(9.0, 7.0, 9.0, 7.0));
            btn.set_corner_radius(CornerRadius::uniform(6.0));

            let content = StackPanel::new();
            content.set_spacing(2.0);
            content.children().add(text(
                preset.title(),
                12.0,
                FontWeight::SemiBold,
                TEXT_PRIMARY,
            ));
            content.children().add(text(
                preset.subtitle(),
                10.5,
                FontWeight::Normal,
                TEXT_SECONDARY,
            ));
            btn.set_content(Some(Control::boxed(content)));
            scenes_list.children().add(btn.clone());
            scene_buttons.push((preset, btn));
        }
        let left_scenes_scroll = ScrollViewer::new();
        left_scenes_scroll.set_padding(Thickness::uniform(8.0));
        left_scenes_scroll.set_content(Some(Control::boxed(scenes_list)));
        left_scenes_scroll.set_is_visible(false);

        let left_dock_grid = Grid::new();
        left_dock_grid
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        left_dock_grid
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::star()));
        Grid::set_row(&left_tabs_border, 0);
        left_dock_grid.children().add(left_tabs_border);
        Grid::set_row(&left_outliner_scroll, 1);
        left_dock_grid.children().add(left_outliner_scroll.clone());
        Grid::set_row(&left_scenes_scroll, 1);
        left_dock_grid.children().add(left_scenes_scroll.clone());

        let left_dock = Border::new();
        left_dock.set_background(Some(brush(BG_PANEL)));
        left_dock.set_border_brush(Some(brush(BORDER_HAIRLINE)));
        left_dock.set_border_thickness(Thickness::new(0.0, 0.0, 1.0, 0.0));
        left_dock.set_child(Some(left_dock_grid.upcast::<Control>()));

        // =====================================================================
        // CENTER VIEWPORT: Top HUD Strip · Interactive Viewport · Status Bar
        // =====================================================================
        let vp_top_grid = Grid::new();
        vp_top_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::star()));
        vp_top_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));

        let viewport_hud_text = mono(
            "Persp · LMB Orbit · Shift/MMB Pan · Wheel Zoom · Click Pick · Alt+Click Focus",
            10.5,
            TEXT_SECONDARY,
        );
        viewport_hud_text.set_text_wrapping(TextWrapping::NoWrap);
        viewport_hud_text.set_vertical_alignment(VerticalAlignment::Center);
        Grid::set_column(&viewport_hud_text, 0);
        vp_top_grid.children().add(viewport_hud_text.clone());

        let vp_top_actions = h_strip(5.0);
        let ipr_btn = tool_button("Fast IPR: On");
        let turntable_btn = tool_button("Turntable: Off");
        let reset_cam_btn = tool_button("Reset Cam");
        vp_top_actions.children().add(ipr_btn.clone());
        vp_top_actions.children().add(turntable_btn.clone());
        vp_top_actions.children().add(reset_cam_btn.clone());
        Grid::set_column(&vp_top_actions, 1);
        vp_top_grid.children().add(vp_top_actions);

        let vp_top_bar = Border::new();
        vp_top_bar.set_background(Some(brush(BG_HEADER)));
        vp_top_bar.set_border_brush(Some(brush(BORDER_SUBTLE)));
        vp_top_bar.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        vp_top_bar.set_padding(Thickness::new(10.0, 4.0, 10.0, 4.0));
        vp_top_bar.set_child(Some(vp_top_grid.upcast::<Control>()));

        let viewport_image = Image::new();
        viewport_image.set_stretch(Stretch::Uniform);
        viewport_image.set_horizontal_alignment(HorizontalAlignment::Stretch);
        viewport_image.set_vertical_alignment(VerticalAlignment::Stretch);

        let viewport_stage = Border::new();
        viewport_stage.set_background(Some(brush(BG_VIEWPORT)));
        viewport_stage.set_padding(Thickness::uniform(4.0));
        viewport_stage.set_child(Some(viewport_image.clone().upcast::<Control>()));

        let status_grid = Grid::new();
        status_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::star()));
        status_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));
        status_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));

        let status_selected_text = mono("Selected: None", 10.5, ACCENT_CYAN);
        status_selected_text.set_text_wrapping(TextWrapping::NoWrap);
        let status_camera_text = mono("Yaw 0.0° · Pitch 0.0° · Dist 6.2", 10.5, TEXT_SECONDARY);
        status_camera_text.set_text_wrapping(TextWrapping::NoWrap);
        status_camera_text.set_margin(Thickness::new(10.0, 0.0, 10.0, 0.0));
        let status_adapter_text = mono(&initial_adapter, 10.5, TEXT_MUTED);
        status_adapter_text.set_text_wrapping(TextWrapping::NoWrap);
        Grid::set_column(&status_selected_text, 0);
        Grid::set_column(&status_camera_text, 1);
        Grid::set_column(&status_adapter_text, 2);
        status_grid.children().add(status_selected_text.clone());
        status_grid.children().add(status_camera_text.clone());
        status_grid.children().add(status_adapter_text.clone());

        let status_bar = Border::new();
        status_bar.set_background(Some(brush(BG_HEADER)));
        status_bar.set_border_brush(Some(brush(BORDER_SUBTLE)));
        status_bar.set_border_thickness(Thickness::new(0.0, 1.0, 0.0, 0.0));
        status_bar.set_padding(Thickness::new(10.0, 4.0, 10.0, 4.0));
        status_bar.set_child(Some(status_grid.upcast::<Control>()));

        let center_grid = Grid::new();
        center_grid
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        center_grid
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::star()));
        center_grid
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        Grid::set_row(&vp_top_bar, 0);
        Grid::set_row(&viewport_stage, 1);
        Grid::set_row(&status_bar, 2);
        center_grid.children().add(vp_top_bar);
        center_grid.children().add(viewport_stage.clone());
        center_grid.children().add(status_bar);

        // =====================================================================
        // RIGHT DOCK: Tabbed Attribute Editor (Object · Material · Light · Render)
        // =====================================================================
        let right_tabs_row = h_strip(4.0);
        let mut right_tab_buttons = Vec::new();
        for (tab, title) in [
            (RightDockTab::Object, "Object"),
            (RightDockTab::Material, "Material"),
            (RightDockTab::Lighting, "Light"),
            (RightDockTab::Render, "Render"),
        ] {
            let b = tab_button(title);
            right_tabs_row.children().add(b.clone());
            right_tab_buttons.push((tab, b));
        }
        let right_tabs_bar = Border::new();
        right_tabs_bar.set_background(Some(brush(BG_HEADER)));
        right_tabs_bar.set_border_brush(Some(brush(BORDER_SUBTLE)));
        right_tabs_bar.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        right_tabs_bar.set_padding(Thickness::new(8.0, 6.0, 8.0, 6.0));
        right_tabs_bar.set_child(Some(right_tabs_row.upcast::<Control>()));

        // --- TAB 1: Object (Channel Box + Modifiers) -------------------------
        let obj_name_text = text(
            "Selected: ChromeHeroSphere",
            13.0,
            FontWeight::SemiBold,
            ACCENT_CYAN,
        );
        let obj_vis_cb = CheckBox::new();
        obj_vis_cb.set_content(Some(boxed_text("Visible in Render")));
        obj_vis_cb.set_is_checked(Some(true));
        let obj_smooth_cb = CheckBox::new();
        obj_smooth_cb.set_content(Some(boxed_text("Smooth Normals")));
        obj_smooth_cb.set_is_checked(Some(true));

        let (px_row, pos_x_lbl, pos_x_sl) = slider_row("Position X: 0.00", -6.0, 6.0, 0.0);
        let (py_row, pos_y_lbl, pos_y_sl) = slider_row("Position Y: 1.00", -1.0, 6.0, 1.0);
        let (pz_row, pos_z_lbl, pos_z_sl) = slider_row("Position Z: 0.00", -6.0, 6.0, 0.0);
        let (rx_row, rot_x_lbl, rot_x_sl) = slider_row("Rotation X: 0°", -180.0, 180.0, 0.0);
        let (ry_row, rot_y_lbl, rot_y_sl) = slider_row("Rotation Y: 0°", -180.0, 180.0, 0.0);
        let (rz_row, rot_z_lbl, rot_z_sl) = slider_row("Rotation Z: 0°", -180.0, 180.0, 0.0);
        let (sc_row, scale_lbl, scale_sl) = slider_row("Uniform Scale: 1.00", 0.2, 3.0, 1.0);

        let tr_actions = h_strip(5.0);
        let reset_tr_btn = tool_button("Reset TRS");
        let drop_floor_btn = tool_button("Drop Y=0");
        let obj_dup_btn = tool_button("Duplicate");
        let obj_del_btn = tool_button("Delete");
        obj_del_btn.set_background(Some(brush(BTN_DANGER)));
        for b in [
            reset_tr_btn.clone(),
            drop_floor_btn.clone(),
            obj_dup_btn.clone(),
            obj_del_btn.clone(),
        ] {
            tr_actions.children().add(b);
        }

        let tr_body = StackPanel::new();
        tr_body.set_spacing(6.0);
        tr_body.children().add(obj_name_text.clone());
        tr_body.children().add(obj_vis_cb.clone());
        tr_body.children().add(obj_smooth_cb.clone());
        tr_body.children().add(px_row);
        tr_body.children().add(py_row);
        tr_body.children().add(pz_row);
        tr_body.children().add(rx_row);
        tr_body.children().add(ry_row);
        tr_body.children().add(rz_row);
        tr_body.children().add(sc_row);
        tr_body.children().add(tr_actions);

        let (sub_row, subdiv_lbl, subdiv_sl) = slider_row("Subdivisions: 0", 0.0, 2.0, 0.0);
        let (tw_row, twist_lbl, twist_sl) = slider_row("Twist Modifier: 0°", -360.0, 360.0, 0.0);
        let (tp_row, taper_lbl, taper_sl) = slider_row("Taper Modifier: 0.00", -0.75, 0.75, 0.0);
        let (ex_row, extrude_lbl, extrude_sl) = slider_row("Extrude Height: 1.00", 0.25, 3.0, 1.0);
        let mod_body = StackPanel::new();
        mod_body.set_spacing(6.0);
        mod_body.children().add(sub_row);
        mod_body.children().add(tw_row);
        mod_body.children().add(tp_row);
        mod_body.children().add(ex_row);

        let obj_stack = StackPanel::new();
        obj_stack.set_spacing(10.0);
        obj_stack.children().add(studio_section(
            "CHANNEL BOX · TRANSFORM",
            &tr_body.upcast::<Control>(),
        ));
        obj_stack.children().add(studio_section(
            "NON-DESTRUCTIVE MODIFIERS",
            &mod_body.upcast::<Control>(),
        ));
        let panel_object = ScrollViewer::new();
        panel_object.set_padding(Thickness::uniform(8.0));
        panel_object.set_content(Some(Control::boxed(obj_stack)));

        // --- TAB 2: Material (Shader + 12 Swatch Presets + PBR Sliders) ------
        let mat_kind_wrap = WrapPanel::new();
        mat_kind_wrap.set_item_spacing(5.0);
        mat_kind_wrap.set_line_spacing(5.0);
        let mut mat_kind_buttons = Vec::new();
        for kind in MaterialKind::ALL {
            let b = tool_button(kind.label());
            mat_kind_wrap.children().add(b.clone());
            mat_kind_buttons.push((kind, b));
        }

        let mat_swatch = Border::new();
        mat_swatch.set_height(24.0);
        mat_swatch.set_corner_radius(CornerRadius::uniform(4.0));
        mat_swatch.set_border_brush(Some(brush(BORDER_HAIRLINE)));
        mat_swatch.set_border_thickness(Thickness::uniform(1.0));
        mat_swatch.set_background(Some(brush(Color::from_rgb(0xE0, 0xE4, 0xEC))));

        let (mr_row, mat_r_lbl, mat_r_sl) = slider_row("Albedo Red: 0.90", 0.0, 1.0, 0.90);
        let (mg_row, mat_g_lbl, mat_g_sl) = slider_row("Albedo Green: 0.92", 0.0, 1.0, 0.92);
        let (mb_row, mat_b_lbl, mat_b_sl) = slider_row("Albedo Blue: 0.95", 0.0, 1.0, 0.95);
        let (mro_row, mat_rough_lbl, mat_rough_sl) = slider_row("Roughness: 0.05", 0.0, 1.0, 0.05);
        let (mior_row, mat_ior_lbl, mat_ior_sl) = slider_row("Glass IOR: 1.52", 1.01, 2.60, 1.52);
        let (mem_row, mat_emissive_lbl, mat_emissive_sl) =
            slider_row("Emissive Radiance: 0.0", 0.1, 25.0, 8.0);

        let shader_body = StackPanel::new();
        shader_body.set_spacing(6.0);
        shader_body.children().add(mat_kind_wrap);
        shader_body.children().add(mat_swatch.clone());
        shader_body.children().add(mr_row);
        shader_body.children().add(mg_row);
        shader_body.children().add(mb_row);
        shader_body.children().add(mro_row);
        shader_body.children().add(mior_row);
        shader_body.children().add(mem_row);

        let preset_wrap = WrapPanel::new();
        preset_wrap.set_item_spacing(5.0);
        preset_wrap.set_line_spacing(5.0);
        let mut mat_preset_buttons = Vec::new();
        for p in MaterialPreset::ALL {
            let b = tool_button(p.label());
            preset_wrap.children().add(b.clone());
            mat_preset_buttons.push((p, b));
        }

        let mat_stack = StackPanel::new();
        mat_stack.set_spacing(10.0);
        mat_stack.children().add(studio_section(
            "SURFACE SHADER",
            &shader_body.upcast::<Control>(),
        ));
        mat_stack.children().add(studio_section(
            "STUDIO MATERIAL LIBRARY",
            &preset_wrap.upcast::<Control>(),
        ));
        let panel_material = ScrollViewer::new();
        panel_material.set_padding(Thickness::uniform(8.0));
        panel_material.set_content(Some(Control::boxed(mat_stack)));
        panel_material.set_is_visible(false);

        // --- TAB 3: Lighting & Environment Studio ----------------------------
        let light_preset_wrap = WrapPanel::new();
        light_preset_wrap.set_item_spacing(5.0);
        light_preset_wrap.set_line_spacing(5.0);
        let mut lighting_preset_buttons = Vec::new();
        for lp in LightingPreset::ALL {
            let b = tool_button(lp.label());
            light_preset_wrap.children().add(b.clone());
            lighting_preset_buttons.push((lp, b));
        }

        let (se_row, sun_elev_lbl, sun_elev_sl) = slider_row("Sun Elevation: 55°", 2.0, 88.0, 55.0);
        let (sa_row, sun_azim_lbl, sun_azim_sl) =
            slider_row("Sun Azimuth: 34°", -180.0, 180.0, 34.0);
        let (si_row, sun_int_lbl, sun_int_sl) = slider_row("Sun Intensity: 3.10", 0.0, 10.0, 3.1);
        let (sr_row, sun_rad_lbl, sun_rad_sl) =
            slider_row("Sun Softness (Radius): 0.03", 0.0, 0.30, 0.03);
        let (ai_row, amb_int_lbl, amb_int_sl) = slider_row("Sky Ambient: 0.95", 0.0, 2.5, 0.95);

        let sky_body = StackPanel::new();
        sky_body.set_spacing(6.0);
        sky_body.children().add(light_preset_wrap);
        sky_body.children().add(se_row);
        sky_body.children().add(sa_row);
        sky_body.children().add(si_row);
        sky_body.children().add(sr_row);
        sky_body.children().add(ai_row);

        let (pi_row, pt_int_lbl, pt_int_sl) =
            slider_row("Key Area Light Intensity: 18.0", 0.0, 45.0, 18.0);
        let (py2_row, pt_y_lbl, pt_y_sl) =
            slider_row("Key Area Light Height Y: 2.8", 0.4, 8.0, 2.8);
        let add_light_btn = tool_button("+ Add Area Light");
        let pt_body = StackPanel::new();
        pt_body.set_spacing(6.0);
        pt_body.children().add(pi_row);
        pt_body.children().add(py2_row);
        pt_body.children().add(add_light_btn.clone());

        let light_stack = StackPanel::new();
        light_stack.set_spacing(10.0);
        light_stack.children().add(studio_section(
            "ENVIRONMENT & SUN RIG",
            &sky_body.upcast::<Control>(),
        ));
        light_stack.children().add(studio_section(
            "POINT / AREA LIGHTS",
            &pt_body.upcast::<Control>(),
        ));
        let panel_lighting = ScrollViewer::new();
        panel_lighting.set_padding(Thickness::uniform(8.0));
        panel_lighting.set_content(Some(Control::boxed(light_stack)));
        panel_lighting.set_is_visible(false);

        // --- TAB 4: Full Render, Optics & Hardware Parity --------------------
        let tier_wrap = WrapPanel::new();
        tier_wrap.set_item_spacing(5.0);
        tier_wrap.set_line_spacing(5.0);
        let mut tier_buttons = Vec::new();
        for &(pref, name) in TIER_CHOICES {
            let b = tool_button(name);
            tier_wrap.children().add(b.clone());
            tier_buttons.push((pref, b));
        }

        let res_wrap = WrapPanel::new();
        res_wrap.set_item_spacing(5.0);
        res_wrap.set_line_spacing(5.0);
        let mut res_buttons = Vec::new();
        for &(w, h, lbl) in RESOLUTIONS {
            let b = tool_button(lbl);
            res_wrap.children().add(b.clone());
            res_buttons.push((w, h, b));
        }

        let (bn_row, bounces_lbl, bounces_sl) = slider_row("Max Bounces: 6", 1.0, 16.0, 6.0);
        let (sp_row, spp_lbl, spp_sl) = slider_row("Samples / Frame: 1", 1.0, 8.0, 1.0);
        let (ts_row, target_spp_lbl, target_spp_sl) =
            slider_row("Target Converge SPP: 256", 16.0, 1024.0, 256.0);
        let (ex2_row, exposure_lbl, exposure_sl) = slider_row("Exposure: 1.20", 0.2, 3.5, 1.20);
        let (ipr_row, ipr_scale_lbl, ipr_scale_sl) =
            slider_row("Interactive IPR Scale: 0.55×", 0.35, 1.0, 0.55);

        let tone_wrap = WrapPanel::new();
        tone_wrap.set_item_spacing(5.0);
        tone_wrap.set_line_spacing(5.0);
        let mut tone_buttons = Vec::new();
        for &(tm, name) in TONE_CHOICES {
            let b = tool_button(name);
            tone_wrap.children().add(b.clone());
            tone_buttons.push((tm, b));
        }

        let accum_cb = CheckBox::new();
        accum_cb.set_content(Some(boxed_text("Progressive Accumulation")));
        accum_cb.set_is_checked(Some(true));
        let shadows_cb = CheckBox::new();
        shadows_cb.set_content(Some(boxed_text("Soft Ray-Traced Shadows")));
        shadows_cb.set_is_checked(Some(true));
        let refl_cb = CheckBox::new();
        refl_cb.set_content(Some(boxed_text("Reflections & GI Bounces")));
        refl_cb.set_is_checked(Some(true));
        let ao_cb = CheckBox::new();
        ao_cb.set_content(Some(boxed_text("Ambient Occlusion / Sky GI")));
        ao_cb.set_is_checked(Some(true));

        let render_body = StackPanel::new();
        render_body.set_spacing(6.0);
        render_body
            .children()
            .add(text("Resolution", 11.0, FontWeight::Medium, TEXT_SECONDARY));
        render_body.children().add(res_wrap);
        render_body.children().add(bn_row);
        render_body.children().add(sp_row);
        render_body.children().add(ts_row);
        render_body.children().add(ex2_row);
        render_body.children().add(ipr_row);
        render_body.children().add(text(
            "Tone Mapping",
            11.0,
            FontWeight::Medium,
            TEXT_SECONDARY,
        ));
        render_body.children().add(tone_wrap);
        render_body.children().add(accum_cb.clone());
        render_body.children().add(shadows_cb.clone());
        render_body.children().add(refl_cb.clone());
        render_body.children().add(ao_cb.clone());

        let (fov_row, fov_lbl, fov_sl) = slider_row("Camera FOV: 44°", 15.0, 110.0, 44.0);
        let (ap_row, aperture_lbl, aperture_sl) =
            slider_row("Aperture (DoF): 0.000", 0.0, 0.25, 0.0);
        let (fd_row, focus_lbl, focus_sl) = slider_row("Focus Distance: 6.20", 0.5, 20.0, 6.2);
        let cam_body = StackPanel::new();
        cam_body.set_spacing(6.0);
        cam_body.children().add(fov_row);
        cam_body.children().add(ap_row);
        cam_body.children().add(fd_row);

        let caps_text = mono(&initial_caps, 10.5, TEXT_SECONDARY);

        let render_stack = StackPanel::new();
        render_stack.set_spacing(10.0);
        render_stack.children().add(studio_section(
            "PROGPU EXECUTION TIER",
            &tier_wrap.upcast::<Control>(),
        ));
        render_stack.children().add(studio_section(
            "INTEGRATOR & QUALITY",
            &render_body.upcast::<Control>(),
        ));
        render_stack.children().add(studio_section(
            "CAMERA LENS & DEPTH OF FIELD",
            &cam_body.upcast::<Control>(),
        ));
        render_stack.children().add(studio_section(
            "HARDWARE CAPABILITIES & 3-WAY PARITY",
            &caps_text.clone().upcast::<Control>(),
        ));
        let panel_render = ScrollViewer::new();
        panel_render.set_padding(Thickness::uniform(8.0));
        panel_render.set_content(Some(Control::boxed(render_stack)));
        panel_render.set_is_visible(false);

        let right_3d_host = Grid::new();
        right_3d_host
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        right_3d_host
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::star()));
        Grid::set_row(&right_tabs_bar, 0);
        right_3d_host.children().add(right_tabs_bar);
        for p in [
            panel_object.clone(),
            panel_material.clone(),
            panel_lighting.clone(),
            panel_render.clone(),
        ] {
            Grid::set_row(&p, 1);
            right_3d_host.children().add(p);
        }

        // --- RIGHT DOCK (UI RT Effects Mode): Optical UI Controls ------------
        let uifx_desc_text = text(
            UiRayTracingEffectMode::RefractiveGlassCards.description(),
            11.5,
            FontWeight::Normal,
            TEXT_SECONDARY,
        );
        let uifx_anim_cb = CheckBox::new();
        uifx_anim_cb.set_content(Some(boxed_text("Auto-Sweep 3D Cursor Light")));
        uifx_anim_cb.set_is_checked(Some(true));

        let (ui_ior_r, uifx_ior_lbl, uifx_ior_sl) = slider_row("Glass IOR: 1.52", 1.05, 2.30, 1.52);
        let (ui_disp_r, uifx_disp_lbl, uifx_disp_sl) =
            slider_row("RGB Chromatic Dispersion: 0.048", 0.0, 0.14, 0.048);
        let (ui_rgh_r, uifx_rough_lbl, uifx_rough_sl) =
            slider_row("Surface Roughness: 0.09", 0.0, 0.60, 0.09);
        let (ui_lz_r, uifx_lz_lbl, uifx_lz_sl) =
            slider_row("3D Light Height Z: 0.55", 0.15, 1.40, 0.55);
        let (ui_lr_r, uifx_lrad_lbl, uifx_lrad_sl) =
            slider_row("Area Light Softness: 0.13", 0.02, 0.35, 0.13);
        let (ui_el_r, uifx_elev_lbl, uifx_elev_sl) =
            slider_row("UI Card Elevation: 0.12", 0.02, 0.32, 0.12);
        let (ui_bv_r, uifx_bevel_lbl, uifx_bevel_sl) =
            slider_row("3D Edge Bevel: 0.045", 0.01, 0.11, 0.045);
        let (ui_gi_r, uifx_gi_lbl, uifx_gi_sl) =
            slider_row("GI & Radiance Gain: 1.25", 0.3, 2.5, 1.25);

        let uifx_body = StackPanel::new();
        uifx_body.set_spacing(6.0);
        uifx_body.children().add(uifx_desc_text.clone());
        uifx_body.children().add(uifx_anim_cb.clone());
        uifx_body.children().add(ui_ior_r);
        uifx_body.children().add(ui_disp_r);
        uifx_body.children().add(ui_rgh_r);
        uifx_body.children().add(ui_lz_r);
        uifx_body.children().add(ui_lr_r);
        uifx_body.children().add(ui_el_r);
        uifx_body.children().add(ui_bv_r);
        uifx_body.children().add(ui_gi_r);

        let uifx_stack = StackPanel::new();
        uifx_stack.set_spacing(10.0);
        uifx_stack.children().add(studio_section(
            "REAL-TIME RAY-TRACED UI OPTICS",
            &uifx_body.upcast::<Control>(),
        ));
        uifx_stack.children().add(studio_section(
            "REUSABLE CRATE: ferroui-rt-ui-effects",
            &text(
                "Runs a canonical WGSL ray-traced UI compute shader on Desktop wgpu 31 & Browser WebGPU (with CPU fallback), showcasing real Snell's law chromatic glass lenses, 12-sample soft area shadows, anisotropic chrome controls, and emissive GI glow directly inside FerroUI.",
                11.0,
                FontWeight::Normal,
                TEXT_SECONDARY,
            )
            .upcast::<Control>(),
        ));
        let right_uifx_host = ScrollViewer::new();
        right_uifx_host.set_padding(Thickness::uniform(8.0));
        right_uifx_host.set_content(Some(Control::boxed(uifx_stack)));
        right_uifx_host.set_is_visible(false);

        let right_dock_container = Grid::new();
        right_dock_container.children().add(right_3d_host.clone());
        right_dock_container.children().add(right_uifx_host.clone());

        let right_dock = Border::new();
        right_dock.set_background(Some(brush(BG_PANEL)));
        right_dock.set_border_brush(Some(brush(BORDER_HAIRLINE)));
        right_dock.set_border_thickness(Thickness::new(1.0, 0.0, 0.0, 0.0));
        right_dock.set_child(Some(right_dock_container.upcast::<Control>()));

        // =====================================================================
        // MASTER STUDIO GRID (Header · Shelf · 3-Column Dock)
        // =====================================================================
        let workspace = Grid::new();
        workspace
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::from_pixels(245.0)));
        workspace
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::star()));
        workspace
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::from_pixels(315.0)));
        Grid::set_column(&left_dock, 0);
        Grid::set_column(&center_grid, 1);
        Grid::set_column(&right_dock, 2);
        workspace.children().add(left_dock);
        workspace.children().add(center_grid);
        workspace.children().add(right_dock);

        let root_grid = Grid::new();
        root_grid
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        root_grid
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        root_grid
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::star()));
        Grid::set_row(&header_bar, 0);
        Grid::set_row(&shelf_stack, 1);
        Grid::set_row(&workspace, 2);
        root_grid.children().add(header_bar);
        root_grid.children().add(shelf_stack);
        root_grid.children().add(workspace);

        let root = Border::new();
        root.set_background(Some(brush(BG_FRAME)));
        root.set_focusable(true);
        root.set_child(Some(root_grid.upcast::<Control>()));

        let studio = Rc::new(Self {
            root,
            state,
            presenter: RefCell::new(ViewportPresenter::new()),
            viewport_image,
            viewport_stage,
            mode_buttons,
            tier_badge,
            tier_badge_text,
            telemetry_text,
            play_rt_btn,
            pause_btn,
            undo_btn,
            redo_btn,
            shelf_3d_host,
            shelf_uifx_host,
            tool_buttons,
            view_buttons,
            uifx_mode_buttons,
            viewport_hud_text,
            status_selected_text,
            status_camera_text,
            status_adapter_text,
            ipr_btn,
            turntable_btn,
            left_outliner_tab_btn,
            left_scenes_tab_btn,
            left_outliner_scroll,
            left_scenes_scroll,
            outliner_list,
            scene_buttons,
            right_3d_host,
            right_uifx_host,
            right_tab_buttons,
            panel_object,
            panel_material,
            panel_lighting,
            panel_render,
            obj_name_text,
            obj_vis_cb,
            obj_smooth_cb,
            pos_x_lbl,
            pos_x_sl,
            pos_y_lbl,
            pos_y_sl,
            pos_z_lbl,
            pos_z_sl,
            rot_x_lbl,
            rot_x_sl,
            rot_y_lbl,
            rot_y_sl,
            rot_z_lbl,
            rot_z_sl,
            scale_lbl,
            scale_sl,
            subdiv_lbl,
            subdiv_sl,
            twist_lbl,
            twist_sl,
            taper_lbl,
            taper_sl,
            extrude_lbl,
            extrude_sl,
            mat_kind_buttons,
            mat_swatch,
            mat_r_lbl,
            mat_r_sl,
            mat_g_lbl,
            mat_g_sl,
            mat_b_lbl,
            mat_b_sl,
            mat_rough_lbl,
            mat_rough_sl,
            mat_ior_lbl,
            mat_ior_sl,
            mat_emissive_lbl,
            mat_emissive_sl,
            sun_elev_lbl,
            sun_elev_sl,
            sun_azim_lbl,
            sun_azim_sl,
            sun_int_lbl,
            sun_int_sl,
            sun_rad_lbl,
            sun_rad_sl,
            amb_int_lbl,
            amb_int_sl,
            pt_int_lbl,
            pt_int_sl,
            pt_y_lbl,
            pt_y_sl,
            tier_buttons,
            res_buttons,
            tone_buttons,
            bounces_lbl,
            spp_lbl,
            target_spp_lbl,
            exposure_lbl,
            fov_lbl,
            aperture_lbl,
            focus_lbl,
            ipr_scale_lbl,
            caps_text,
            uifx_desc_text,
            uifx_anim_cb,
            uifx_ior_lbl,
            uifx_disp_lbl,
            uifx_rough_lbl,
            uifx_lz_lbl,
            uifx_lrad_lbl,
            uifx_elev_lbl,
            uifx_bevel_lbl,
            uifx_gi_lbl,
            timer: RefCell::new(None),
            tick_guard: Cell::new(false),
            syncing_controls: Cell::new(false),
        });

        studio.wire_all_events(
            &reset_accum_btn,
            &create_buttons,
            &add_light_shelf_btn,
            &shelf_subdiv_btn,
            &shelf_drop_btn,
            &shelf_dup_btn,
            &shelf_del_btn,
            &frame_sel_btn,
            &frame_all_btn,
            &reset_cam_btn,
            &reset_tr_btn,
            &drop_floor_btn,
            &obj_dup_btn,
            &obj_del_btn,
            &mat_preset_buttons,
            &lighting_preset_buttons,
            &add_light_btn,
            &bounces_sl,
            &spp_sl,
            &target_spp_sl,
            &exposure_sl,
            &ipr_scale_sl,
            &fov_sl,
            &aperture_sl,
            &focus_sl,
            &accum_cb,
            &shadows_cb,
            &refl_cb,
            &ao_cb,
            &uifx_ior_sl,
            &uifx_disp_sl,
            &uifx_rough_sl,
            &uifx_lz_sl,
            &uifx_lrad_sl,
            &uifx_elev_sl,
            &uifx_bevel_sl,
            &uifx_gi_sl,
        );

        studio.rebuild_outliner();
        studio.sync_inspectors_from_document();
        studio.refresh_chrome_states();
        studio.render_one_step(false);
        studio.start_render_loop();
        studio
    }

    pub fn root(&self) -> Ref<Border> {
        self.root.clone()
    }

    #[allow(clippy::too_many_arguments)]
    fn wire_all_events(
        self: &Rc<Self>,
        reset_accum_btn: &Ref<Button>,
        create_buttons: &[(PrimitiveSpec, Ref<Button>)],
        add_light_shelf_btn: &Ref<Button>,
        shelf_subdiv_btn: &Ref<Button>,
        shelf_drop_btn: &Ref<Button>,
        shelf_dup_btn: &Ref<Button>,
        shelf_del_btn: &Ref<Button>,
        frame_sel_btn: &Ref<Button>,
        frame_all_btn: &Ref<Button>,
        reset_cam_btn: &Ref<Button>,
        reset_tr_btn: &Ref<Button>,
        drop_floor_btn: &Ref<Button>,
        obj_dup_btn: &Ref<Button>,
        obj_del_btn: &Ref<Button>,
        mat_preset_buttons: &[(MaterialPreset, Ref<Button>)],
        lighting_preset_buttons: &[(LightingPreset, Ref<Button>)],
        add_light_btn: &Ref<Button>,
        bounces_sl: &Ref<Slider>,
        spp_sl: &Ref<Slider>,
        target_spp_sl: &Ref<Slider>,
        exposure_sl: &Ref<Slider>,
        ipr_scale_sl: &Ref<Slider>,
        fov_sl: &Ref<Slider>,
        aperture_sl: &Ref<Slider>,
        focus_sl: &Ref<Slider>,
        accum_cb: &Ref<CheckBox>,
        shadows_cb: &Ref<CheckBox>,
        refl_cb: &Ref<CheckBox>,
        ao_cb: &Ref<CheckBox>,
        uifx_ior_sl: &Ref<Slider>,
        uifx_disp_sl: &Ref<Slider>,
        uifx_rough_sl: &Ref<Slider>,
        uifx_lz_sl: &Ref<Slider>,
        uifx_lrad_sl: &Ref<Slider>,
        uifx_elev_sl: &Ref<Slider>,
        uifx_bevel_sl: &Ref<Slider>,
        uifx_gi_sl: &Ref<Slider>,
    ) {
        // --- Workspace Mode Tabs --------------------------------------------
        for &(m, ref btn) in &self.mode_buttons {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.set_workspace_mode(m);
                }
            });
        }

        // --- Transport & History --------------------------------------------
        {
            let s = Rc::downgrade(self);
            self.play_rt_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    {
                        let mut st = studio.state.borrow_mut();
                        st.realtime_playing = !st.realtime_playing;
                        if st.realtime_playing {
                            st.paused = false;
                        }
                    }
                    studio.refresh_chrome_states();
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            self.pause_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    {
                        let mut st = studio.state.borrow_mut();
                        st.paused = !st.paused;
                    }
                    studio.refresh_chrome_states();
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            reset_accum_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.state.borrow_mut().engine.reset_accumulation();
                    studio.render_one_step(false);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            self.undo_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.perform_undo();
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            self.redo_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.perform_redo();
                }
            });
        }

        // --- Modeling Shelf Tools & Primitive Creation ----------------------
        for &(tool, ref btn) in &self.tool_buttons {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.state.borrow_mut().active_tool = tool;
                    studio.refresh_chrome_states();
                }
            });
        }
        for &(spec, ref btn) in create_buttons {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    {
                        let mut st = studio.state.borrow_mut();
                        let preset = match spec {
                            PrimitiveSpec::Sphere { .. } => MaterialPreset::MirrorChrome,
                            PrimitiveSpec::Torus { .. } => MaterialPreset::ClearGlass,
                            PrimitiveSpec::Prism { .. } => MaterialPreset::Gold24K,
                            PrimitiveSpec::Cone { .. } => MaterialPreset::PolishedCopper,
                            _ => MaterialPreset::BrushedSteel,
                        };
                        st.engine.document.add_primitive(spec, preset);
                        st.engine.sync_full_scene();
                    }
                    studio.rebuild_outliner();
                    studio.sync_inspectors_from_document();
                    studio.refresh_chrome_states();
                    studio.render_one_step(false);
                }
            });
        }
        for btn in [add_light_shelf_btn, add_light_btn] {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    {
                        let mut st = studio.state.borrow_mut();
                        st.engine.document.add_light();
                        st.engine.sync_lookdev();
                    }
                    studio.rebuild_outliner();
                    studio.sync_inspectors_from_document();
                    studio.refresh_chrome_states();
                    studio.render_one_step(false);
                }
            });
        }

        {
            let s = Rc::downgrade(self);
            shelf_subdiv_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    let changed = {
                        let mut st = studio.state.borrow_mut();
                        if st.engine.document.selected_node().is_some() {
                            st.engine.document.push_undo();
                            if let Some(n) = st.engine.document.selected_node_mut() {
                                n.modifiers.subdivisions = (n.modifiers.subdivisions + 1) % 3;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    };
                    if changed {
                        studio.state.borrow_mut().engine.sync_full_scene();
                        studio.sync_inspectors_from_document();
                        studio.render_one_step(false);
                    }
                }
            });
        }
        for btn in [shelf_drop_btn, drop_floor_btn] {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    let ok = studio
                        .state
                        .borrow_mut()
                        .engine
                        .document
                        .drop_selected_to_ground();
                    if ok {
                        studio.state.borrow_mut().engine.sync_full_scene();
                        studio.sync_inspectors_from_document();
                        studio.render_one_step(false);
                    }
                }
            });
        }
        for btn in [shelf_dup_btn, obj_dup_btn] {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.duplicate_selected();
                }
            });
        }
        for btn in [shelf_del_btn, obj_del_btn] {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.delete_selected();
                }
            });
        }

        // --- Camera View Presets & Framing ----------------------------------
        for &(view, ref btn) in &self.view_buttons {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    {
                        let mut st = studio.state.borrow_mut();
                        st.engine.camera.apply_view_preset(view);
                        st.engine.sync_camera();
                    }
                    studio.refresh_chrome_states();
                    studio.render_one_step(false);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            frame_sel_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.frame_selected();
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            frame_all_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.frame_all();
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            reset_cam_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    {
                        let mut st = studio.state.borrow_mut();
                        let def = st.engine.document.default_camera;
                        st.engine.camera = def;
                        st.engine.sync_camera();
                    }
                    studio.sync_inspectors_from_document();
                    studio.render_one_step(false);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            self.ipr_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    {
                        let mut st = studio.state.borrow_mut();
                        st.config.interactive_ipr_scaling = !st.config.interactive_ipr_scaling;
                    }
                    studio.refresh_chrome_states();
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            self.turntable_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    {
                        let mut st = studio.state.borrow_mut();
                        st.auto_orbit = !st.auto_orbit;
                    }
                    studio.refresh_chrome_states();
                }
            });
        }

        // --- Left Dock Tabs & Scene Library ---------------------------------
        {
            let s = Rc::downgrade(self);
            self.left_outliner_tab_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.state.borrow_mut().left_tab = LeftDockTab::Outliner;
                    studio.refresh_chrome_states();
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            self.left_scenes_tab_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.state.borrow_mut().left_tab = LeftDockTab::Scenes;
                    studio.refresh_chrome_states();
                }
            });
        }
        for &(preset, ref btn) in &self.scene_buttons {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.load_preset(preset);
                }
            });
        }

        // --- Right Dock Tabs ------------------------------------------------
        for &(tab, ref btn) in &self.right_tab_buttons {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.state.borrow_mut().right_tab = tab;
                    studio.refresh_chrome_states();
                }
            });
        }

        // --- Object Channel Box & Modifiers ---------------------------------
        {
            let s = Rc::downgrade(self);
            let cb = self.obj_vis_cb.clone();
            self.obj_vis_cb.is_checked_changed(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    if studio.syncing_controls.get() {
                        return;
                    }
                    let vis = cb.is_checked().unwrap_or(true);
                    {
                        let mut st = studio.state.borrow_mut();
                        if let Some(n) = st.engine.document.selected_node_mut() {
                            n.visible = vis;
                        }
                        st.engine.sync_full_scene();
                    }
                    studio.rebuild_outliner();
                    studio.render_one_step(false);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            let cb = self.obj_smooth_cb.clone();
            self.obj_smooth_cb.is_checked_changed(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    if studio.syncing_controls.get() {
                        return;
                    }
                    let smooth = cb.is_checked().unwrap_or(true);
                    {
                        let mut st = studio.state.borrow_mut();
                        if let Some(n) = st.engine.document.selected_node_mut() {
                            n.modifiers.smooth_shading = smooth;
                        }
                        st.engine.sync_full_scene();
                    }
                    studio.render_one_step(false);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            reset_tr_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    {
                        let mut st = studio.state.borrow_mut();
                        st.engine.document.push_undo();
                        if let Some(n) = st.engine.document.selected_node_mut() {
                            n.transform.rotation_deg = [0.0, 0.0, 0.0];
                            n.transform.scale = [1.0, 1.0, 1.0];
                            n.modifiers = Default::default();
                        }
                        st.engine.sync_full_scene();
                    }
                    studio.sync_inspectors_from_document();
                    studio.render_one_step(false);
                }
            });
        }

        // Helper macro to wire transform/modifier sliders cleanly
        macro_rules! wire_obj_slider {
            ($slider:expr, $lbl:expr, $fmt:expr, $apply:expr) => {{
                let s = Rc::downgrade(self);
                let lbl = $lbl.clone();
                $slider.value_changed(move |_, e| {
                    if let Some(studio) = s.upgrade() {
                        if studio.syncing_controls.get() {
                            return;
                        }
                        let val = e.new_value() as f32;
                        lbl.set_text(Some(&($fmt)(val)));
                        {
                            let mut st = studio.state.borrow_mut();
                            if let Some(node) = st.engine.document.selected_node_mut() {
                                ($apply)(node, val);
                            }
                            st.engine.sync_full_scene();
                            st.interactive_cooldown = 4;
                        }
                    }
                });
            }};
        }
        wire_obj_slider!(
            self.pos_x_sl,
            self.pos_x_lbl,
            |v: f32| format!("Position X: {v:+.2}"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.transform.translation[0] = v
        );
        wire_obj_slider!(
            self.pos_y_sl,
            self.pos_y_lbl,
            |v: f32| format!("Position Y: {v:+.2}"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.transform.translation[1] = v
        );
        wire_obj_slider!(
            self.pos_z_sl,
            self.pos_z_lbl,
            |v: f32| format!("Position Z: {v:+.2}"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.transform.translation[2] = v
        );
        wire_obj_slider!(
            self.rot_x_sl,
            self.rot_x_lbl,
            |v: f32| format!("Rotation X: {v:+.0}°"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.transform.rotation_deg[0] = v
        );
        wire_obj_slider!(
            self.rot_y_sl,
            self.rot_y_lbl,
            |v: f32| format!("Rotation Y: {v:+.0}°"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.transform.rotation_deg[1] = v
        );
        wire_obj_slider!(
            self.rot_z_sl,
            self.rot_z_lbl,
            |v: f32| format!("Rotation Z: {v:+.0}°"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.transform.rotation_deg[2] = v
        );
        wire_obj_slider!(
            self.scale_sl,
            self.scale_lbl,
            |v: f32| format!("Uniform Scale: {v:.2}"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.transform.scale = [v, v, v]
        );
        wire_obj_slider!(
            self.subdiv_sl,
            self.subdiv_lbl,
            |v: f32| format!("Subdivisions: {}", v.round() as u8),
            |n: &mut ferroui_rt_core::SceneNode, v: f32| n.modifiers.subdivisions =
                v.round().clamp(0.0, 2.0) as u8
        );
        wire_obj_slider!(
            self.twist_sl,
            self.twist_lbl,
            |v: f32| format!("Twist Modifier: {v:+.0}°"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.modifiers.twist_deg = v
        );
        wire_obj_slider!(
            self.taper_sl,
            self.taper_lbl,
            |v: f32| format!("Taper Modifier: {v:+.2}"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.modifiers.taper = v
        );
        wire_obj_slider!(
            self.extrude_sl,
            self.extrude_lbl,
            |v: f32| format!("Extrude Height: {v:.2}"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.modifiers.extrude_y = v
        );

        // --- Material Editor ------------------------------------------------
        for &(kind, ref btn) in &self.mat_kind_buttons {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    {
                        let mut st = studio.state.borrow_mut();
                        st.engine.document.push_undo();
                        if let Some(node) = st.engine.document.selected_node_mut() {
                            node.material = kind.convert(&node.material);
                        }
                        st.engine.sync_lookdev();
                    }
                    studio.sync_inspectors_from_document();
                    studio.refresh_chrome_states();
                    studio.render_one_step(false);
                }
            });
        }
        for &(preset, ref btn) in mat_preset_buttons {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    {
                        let mut st = studio.state.borrow_mut();
                        st.engine.document.push_undo();
                        if let Some(node) = st.engine.document.selected_node_mut() {
                            node.material = preset.material();
                        }
                        st.engine.sync_lookdev();
                    }
                    studio.sync_inspectors_from_document();
                    studio.refresh_chrome_states();
                    studio.render_one_step(false);
                }
            });
        }
        macro_rules! wire_mat_slider {
            ($slider:expr, $lbl:expr, $fmt:expr, $apply:expr) => {{
                let s = Rc::downgrade(self);
                let lbl = $lbl.clone();
                $slider.value_changed(move |_, e| {
                    if let Some(studio) = s.upgrade() {
                        if studio.syncing_controls.get() {
                            return;
                        }
                        let val = e.new_value() as f32;
                        lbl.set_text(Some(&($fmt)(val)));
                        let new_rgb = {
                            let mut st = studio.state.borrow_mut();
                            let rgb = if let Some(node) = st.engine.document.selected_node_mut() {
                                ($apply)(&mut node.material, val);
                                Some(material_albedo(&node.material))
                            } else {
                                None
                            };
                            st.engine.sync_lookdev();
                            st.interactive_cooldown = 3;
                            rgb
                        };
                        if let Some(rgb) = new_rgb {
                            studio.update_swatch(rgb);
                        }
                    }
                });
            }};
        }
        wire_mat_slider!(
            self.mat_r_sl,
            self.mat_r_lbl,
            |v: f32| format!("Albedo Red: {v:.2}"),
            |m: &mut progpu::ray_tracing::RayTracingMaterial, v| {
                let mut c = material_albedo(m);
                c[0] = v;
                set_material_albedo(m, c);
            }
        );
        wire_mat_slider!(
            self.mat_g_sl,
            self.mat_g_lbl,
            |v: f32| format!("Albedo Green: {v:.2}"),
            |m: &mut progpu::ray_tracing::RayTracingMaterial, v| {
                let mut c = material_albedo(m);
                c[1] = v;
                set_material_albedo(m, c);
            }
        );
        wire_mat_slider!(
            self.mat_b_sl,
            self.mat_b_lbl,
            |v: f32| format!("Albedo Blue: {v:.2}"),
            |m: &mut progpu::ray_tracing::RayTracingMaterial, v| {
                let mut c = material_albedo(m);
                c[2] = v;
                set_material_albedo(m, c);
            }
        );
        wire_mat_slider!(
            self.mat_rough_sl,
            self.mat_rough_lbl,
            |v: f32| format!("Roughness: {v:.2}"),
            |m: &mut progpu::ray_tracing::RayTracingMaterial, v| set_material_roughness(m, v)
        );
        wire_mat_slider!(
            self.mat_ior_sl,
            self.mat_ior_lbl,
            |v: f32| format!("Glass IOR: {v:.2}"),
            |m: &mut progpu::ray_tracing::RayTracingMaterial, v| set_material_ior(m, v)
        );
        wire_mat_slider!(
            self.mat_emissive_sl,
            self.mat_emissive_lbl,
            |v: f32| format!("Emissive Radiance: {v:.1}"),
            |m: &mut progpu::ray_tracing::RayTracingMaterial, v| set_material_emissive_intensity(
                m, v
            )
        );

        // --- Lighting & Sky Studio ------------------------------------------
        for &(lp, ref btn) in lighting_preset_buttons {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    {
                        let mut st = studio.state.borrow_mut();
                        st.engine.document.push_undo();
                        st.engine.document.sky = lp.sky_rig();
                        st.engine.sync_lookdev();
                    }
                    studio.sync_inspectors_from_document();
                    studio.render_one_step(false);
                }
            });
        }
        macro_rules! wire_sky_slider {
            ($slider:expr, $lbl:expr, $fmt:expr, $apply:expr) => {{
                let s = Rc::downgrade(self);
                let lbl = $lbl.clone();
                $slider.value_changed(move |_, e| {
                    if let Some(studio) = s.upgrade() {
                        if studio.syncing_controls.get() {
                            return;
                        }
                        let val = e.new_value() as f32;
                        lbl.set_text(Some(&($fmt)(val)));
                        let mut st = studio.state.borrow_mut();
                        ($apply)(&mut st.engine.document, val);
                        st.engine.sync_lookdev();
                        st.interactive_cooldown = 3;
                    }
                });
            }};
        }
        wire_sky_slider!(
            self.sun_elev_sl,
            self.sun_elev_lbl,
            |v: f32| format!("Sun Elevation: {v:.0}°"),
            |d: &mut ferroui_rt_core::SceneDocument, v| d.sky.sun_elevation_deg = v
        );
        wire_sky_slider!(
            self.sun_azim_sl,
            self.sun_azim_lbl,
            |v: f32| format!("Sun Azimuth: {v:+.0}°"),
            |d: &mut ferroui_rt_core::SceneDocument, v| d.sky.sun_azimuth_deg = v
        );
        wire_sky_slider!(
            self.sun_int_sl,
            self.sun_int_lbl,
            |v: f32| format!("Sun Intensity: {v:.2}"),
            |d: &mut ferroui_rt_core::SceneDocument, v| d.sky.sun_intensity = v
        );
        wire_sky_slider!(
            self.sun_rad_sl,
            self.sun_rad_lbl,
            |v: f32| format!("Sun Softness (Radius): {v:.3}"),
            |d: &mut ferroui_rt_core::SceneDocument, v| d.sky.sun_angular_radius = v
        );
        wire_sky_slider!(
            self.amb_int_sl,
            self.amb_int_lbl,
            |v: f32| format!("Sky Ambient: {v:.2}"),
            |d: &mut ferroui_rt_core::SceneDocument, v| d.sky.ambient_intensity = v
        );
        wire_sky_slider!(
            self.pt_int_sl,
            self.pt_int_lbl,
            |v: f32| format!("Key Area Light Intensity: {v:.1}"),
            |d: &mut ferroui_rt_core::SceneDocument, v| {
                if let Some(l) = d.lights.first_mut() {
                    l.light.intensity = v;
                }
            }
        );
        wire_sky_slider!(
            self.pt_y_sl,
            self.pt_y_lbl,
            |v: f32| format!("Key Area Light Height Y: {v:.2}"),
            |d: &mut ferroui_rt_core::SceneDocument, v| {
                if let Some(l) = d.lights.first_mut() {
                    l.light.position[1] = v;
                    l.base_y = v;
                }
            }
        );

        // --- Render Settings & Camera Optics --------------------------------
        for &(pref, ref btn) in &self.tier_buttons {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    {
                        let mut st = studio.state.borrow_mut();
                        if st.engine.supports_preference(pref) {
                            st.config.backend_preference = pref;
                            st.engine.reset_accumulation();
                        }
                    }
                    studio.refresh_chrome_states();
                    studio.render_one_step(false);
                }
            });
        }
        for &(w, h, ref btn) in &self.res_buttons {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    {
                        let mut st = studio.state.borrow_mut();
                        st.config.width = w;
                        st.config.height = h;
                        st.ui_fx_params.width = w;
                        st.ui_fx_params.height = h;
                        st.engine.reset_accumulation();
                    }
                    studio.refresh_chrome_states();
                    studio.render_one_step(false);
                }
            });
        }
        for &(tm, ref btn) in &self.tone_buttons {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    {
                        let mut st = studio.state.borrow_mut();
                        st.config.tone_mapping = tm;
                        st.engine.reset_accumulation();
                    }
                    studio.refresh_chrome_states();
                    studio.render_one_step(false);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            bounces_sl.value_changed(move |_, e| {
                if let Some(studio) = s.upgrade() {
                    let val = e.new_value().round().clamp(1.0, 16.0) as u32;
                    studio
                        .bounces_lbl
                        .set_text(Some(&format!("Max Bounces: {val}")));
                    let mut st = studio.state.borrow_mut();
                    st.config.max_bounces = val;
                    st.engine.reset_accumulation();
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            spp_sl.value_changed(move |_, e| {
                if let Some(studio) = s.upgrade() {
                    let val = e.new_value().round().clamp(1.0, 8.0) as u32;
                    studio
                        .spp_lbl
                        .set_text(Some(&format!("Samples / Frame: {val}")));
                    let mut st = studio.state.borrow_mut();
                    st.config.samples_per_frame = val;
                    st.engine.reset_accumulation();
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            target_spp_sl.value_changed(move |_, e| {
                if let Some(studio) = s.upgrade() {
                    let val = ((e.new_value() / 16.0).round() as u32 * 16).clamp(16, 1024);
                    studio
                        .target_spp_lbl
                        .set_text(Some(&format!("Target Converge SPP: {val}")));
                    studio.state.borrow_mut().config.target_spp = val;
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            exposure_sl.value_changed(move |_, e| {
                if let Some(studio) = s.upgrade() {
                    let val = e.new_value().clamp(0.2, 3.5) as f32;
                    studio
                        .exposure_lbl
                        .set_text(Some(&format!("Exposure: {val:.2}")));
                    let mut st = studio.state.borrow_mut();
                    st.config.exposure = val;
                    st.engine.reset_accumulation();
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            ipr_scale_sl.value_changed(move |_, e| {
                if let Some(studio) = s.upgrade() {
                    let val = e.new_value().clamp(0.35, 1.0) as f32;
                    studio
                        .ipr_scale_lbl
                        .set_text(Some(&format!("Interactive IPR Scale: {val:.2}×")));
                    studio.state.borrow_mut().config.interactive_scale = val;
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            fov_sl.value_changed(move |_, e| {
                if let Some(studio) = s.upgrade() {
                    if studio.syncing_controls.get() {
                        return;
                    }
                    let val = e.new_value().clamp(15.0, 110.0) as f32;
                    studio
                        .fov_lbl
                        .set_text(Some(&format!("Camera FOV: {val:.0}°")));
                    let mut st = studio.state.borrow_mut();
                    st.engine.camera.fov_y_degrees = val;
                    st.engine.sync_camera();
                    st.interactive_cooldown = 3;
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            aperture_sl.value_changed(move |_, e| {
                if let Some(studio) = s.upgrade() {
                    if studio.syncing_controls.get() {
                        return;
                    }
                    let val = e.new_value().clamp(0.0, 0.25) as f32;
                    studio
                        .aperture_lbl
                        .set_text(Some(&format!("Aperture (DoF): {val:.3}")));
                    let mut st = studio.state.borrow_mut();
                    st.engine.camera.aperture = val;
                    st.engine.sync_camera();
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            focus_sl.value_changed(move |_, e| {
                if let Some(studio) = s.upgrade() {
                    if studio.syncing_controls.get() {
                        return;
                    }
                    let val = e.new_value().clamp(0.5, 20.0) as f32;
                    studio
                        .focus_lbl
                        .set_text(Some(&format!("Focus Distance: {val:.2}")));
                    let mut st = studio.state.borrow_mut();
                    st.engine.camera.auto_focus_on_target = false;
                    st.engine.camera.focus_distance = val;
                    st.engine.sync_camera();
                }
            });
        }

        macro_rules! wire_render_cb {
            ($cb:expr, $field:ident) => {{
                let s = Rc::downgrade(self);
                let cb = $cb.clone();
                $cb.is_checked_changed(move |_, _| {
                    if let Some(studio) = s.upgrade() {
                        let checked = cb.is_checked().unwrap_or(true);
                        let mut st = studio.state.borrow_mut();
                        st.config.$field = checked;
                        st.engine.reset_accumulation();
                    }
                });
            }};
        }
        wire_render_cb!(accum_cb, enable_accumulation);
        wire_render_cb!(shadows_cb, enable_shadows);
        wire_render_cb!(refl_cb, enable_reflections);
        wire_render_cb!(ao_cb, enable_ambient_occlusion);

        // --- UI Ray-Traced Effects Lab Controls -----------------------------
        for &(mode, ref btn) in &self.uifx_mode_buttons {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.state.borrow_mut().ui_fx_params.mode = mode;
                    studio.uifx_desc_text.set_text(Some(mode.description()));
                    studio.refresh_chrome_states();
                    studio.render_one_step(false);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            let cb = self.uifx_anim_cb.clone();
            self.uifx_anim_cb.is_checked_changed(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.state.borrow_mut().ui_fx_params.animate_light =
                        cb.is_checked().unwrap_or(false);
                }
            });
        }
        macro_rules! wire_uifx_slider {
            ($sl:expr, $lbl:expr, $fmt:expr, $field:ident) => {{
                let s = Rc::downgrade(self);
                let lbl = $lbl.clone();
                $sl.value_changed(move |_, e| {
                    if let Some(studio) = s.upgrade() {
                        let val = e.new_value() as f32;
                        lbl.set_text(Some(&($fmt)(val)));
                        studio.state.borrow_mut().ui_fx_params.$field = val;
                    }
                });
            }};
        }
        wire_uifx_slider!(
            uifx_ior_sl,
            self.uifx_ior_lbl,
            |v: f32| format!("Glass IOR: {v:.2}"),
            ior
        );
        wire_uifx_slider!(
            uifx_disp_sl,
            self.uifx_disp_lbl,
            |v: f32| format!("RGB Chromatic Dispersion: {v:.3}"),
            dispersion
        );
        wire_uifx_slider!(
            uifx_rough_sl,
            self.uifx_rough_lbl,
            |v: f32| format!("Surface Roughness: {v:.2}"),
            roughness
        );
        wire_uifx_slider!(
            uifx_lz_sl,
            self.uifx_lz_lbl,
            |v: f32| format!("3D Light Height Z: {v:.2}"),
            light_height
        );
        wire_uifx_slider!(
            uifx_lrad_sl,
            self.uifx_lrad_lbl,
            |v: f32| format!("Area Light Softness: {v:.2}"),
            light_radius
        );
        wire_uifx_slider!(
            uifx_elev_sl,
            self.uifx_elev_lbl,
            |v: f32| format!("UI Card Elevation: {v:.2}"),
            elevation
        );
        wire_uifx_slider!(
            uifx_bevel_sl,
            self.uifx_bevel_lbl,
            |v: f32| format!("3D Edge Bevel: {v:.3}"),
            bevel
        );
        wire_uifx_slider!(
            uifx_gi_sl,
            self.uifx_gi_lbl,
            |v: f32| format!("GI & Radiance Gain: {v:.2}"),
            gi_intensity
        );

        // --- Viewport Pointer & Keyboard Handling (DCC Camera + Picking) ----
        self.wire_viewport_interaction();
    }

    fn wire_viewport_interaction(self: &Rc<Self>) {
        let stage = &self.viewport_stage;

        {
            let s = Rc::downgrade(self);
            let stage_weak = stage.downgrade();
            stage.add_handler(
                InputElement::pointer_pressed_event(),
                move |_, e: &PointerPressedEventArgs| {
                    let (Some(studio), Some(stage)) = (s.upgrade(), stage_weak.upgrade()) else {
                        return;
                    };
                    let pt = e.get_current_point(Some(&stage));
                    let mods = e.key_modifiers();
                    let mut st = studio.state.borrow_mut();

                    if st.mode == StudioWorkspaceMode::UiRayTracedEffects {
                        let bounds = stage.bounds();
                        if bounds.width > 1.0 && bounds.height > 1.0 {
                            st.ui_fx_params.pointer_x = (pt.position.x / bounds.width) as f32;
                            st.ui_fx_params.pointer_y = (pt.position.y / bounds.height) as f32;
                            st.ui_fx_params.animate_light = false;
                        }
                        return;
                    }

                    let action = if pt.properties.is_middle_button_pressed
                        || (pt.properties.is_left_button_pressed
                            && mods.contains(KeyModifiers::SHIFT))
                    {
                        DragAction::Pan
                    } else if pt.properties.is_right_button_pressed {
                        DragAction::Dolly
                    } else if pt.properties.is_left_button_pressed
                        && mods.contains(KeyModifiers::CONTROL)
                        && st.active_tool != TransformTool::Select
                    {
                        st.engine.document.push_undo();
                        DragAction::TransformObject
                    } else {
                        DragAction::Orbit
                    };

                    st.drag_action = action;
                    st.press_pos = Some((pt.position.x, pt.position.y));
                    st.last_pointer = Some((pt.position.x, pt.position.y));
                    st.drag_moved = false;
                    let target: Ref<InputElement> = stage.upcast();
                    e.pointer().capture(Some(&target));
                },
            );
        }

        {
            let s = Rc::downgrade(self);
            let stage_weak = stage.downgrade();
            stage.add_handler(
                InputElement::pointer_moved_event(),
                move |_, e: &PointerEventArgs| {
                    let (Some(studio), Some(stage)) = (s.upgrade(), stage_weak.upgrade()) else {
                        return;
                    };
                    let pt = e.get_current_point(Some(&stage));
                    let bounds = stage.bounds();

                    let (mode, action) = {
                        let st = studio.state.borrow();
                        (st.mode, st.drag_action)
                    };

                    if mode == StudioWorkspaceMode::UiRayTracedEffects {
                        if bounds.width > 1.0 && bounds.height > 1.0 {
                            let mut st = studio.state.borrow_mut();
                            st.ui_fx_params.pointer_x =
                                (pt.position.x / bounds.width).clamp(0.02, 0.98) as f32;
                            st.ui_fx_params.pointer_y =
                                (pt.position.y / bounds.height).clamp(0.02, 0.98) as f32;
                            if st.ui_fx_params.animate_light {
                                st.ui_fx_params.animate_light = false;
                                studio.uifx_anim_cb.set_is_checked(Some(false));
                            }
                        }
                        return;
                    }

                    if action == DragAction::None {
                        return;
                    }

                    let mut did_move = false;
                    let mut obj_changed = false;
                    {
                        let mut st = studio.state.borrow_mut();
                        if let Some((lx, ly)) = st.last_pointer {
                            let dx = (pt.position.x - lx) as f32;
                            let dy = (pt.position.y - ly) as f32;
                            if let Some((px, py)) = st.press_pos
                                && ((pt.position.x - px).hypot(pt.position.y - py) > 3.5)
                            {
                                st.drag_moved = true;
                            }
                            if dx.abs() > 0.2 || dy.abs() > 0.2 {
                                match action {
                                    DragAction::Orbit => {
                                        st.engine.camera.orbit(dx, dy);
                                        st.engine.sync_camera();
                                        did_move = true;
                                    }
                                    DragAction::Pan => {
                                        st.engine.camera.pan(dx, dy, bounds.height as f32);
                                        st.engine.sync_camera();
                                        did_move = true;
                                    }
                                    DragAction::Dolly => {
                                        st.engine.camera.dolly_drag(dy);
                                        st.engine.sync_camera();
                                        did_move = true;
                                    }
                                    DragAction::TransformObject => {
                                        let tool = st.active_tool;
                                        let cam = st.engine.camera.to_camera();
                                        let (_fwd, right, up) = cam.basis();
                                        let scale_factor = st.engine.camera.distance * 0.0025;
                                        if let Some(node) = st.engine.document.selected_node_mut() {
                                            match tool {
                                                TransformTool::Translate => {
                                                    for i in 0..3 {
                                                        node.transform.translation[i] +=
                                                            right[i] * dx * scale_factor
                                                                - up[i] * dy * scale_factor;
                                                    }
                                                }
                                                TransformTool::Rotate => {
                                                    node.transform.rotation_deg[1] += dx * 0.65;
                                                    node.transform.rotation_deg[0] += dy * 0.65;
                                                }
                                                TransformTool::Scale => {
                                                    let f =
                                                        (1.0 + (dx - dy) * 0.005).clamp(0.5, 2.0);
                                                    for sc in &mut node.transform.scale {
                                                        *sc = (*sc * f).clamp(0.15, 5.0);
                                                    }
                                                }
                                                TransformTool::Select => {}
                                            }
                                            obj_changed = true;
                                        }
                                        if obj_changed {
                                            st.engine.sync_full_scene();
                                            did_move = true;
                                        }
                                    }
                                    DragAction::None => {}
                                }
                                st.last_pointer = Some((pt.position.x, pt.position.y));
                                st.interactive_cooldown = 4;
                            }
                        }
                    }

                    if obj_changed {
                        studio.sync_inspectors_from_document();
                    }
                    if did_move {
                        studio.render_one_step(true);
                    }
                },
            );
        }

        {
            let s = Rc::downgrade(self);
            let stage_weak = stage.downgrade();
            stage.add_handler(
                InputElement::pointer_released_event(),
                move |_, e: &PointerReleasedEventArgs| {
                    let (Some(studio), Some(stage)) = (s.upgrade(), stage_weak.upgrade()) else {
                        return;
                    };
                    if e.pointer().captured().is_some() {
                        e.pointer().capture(None);
                    }
                    let mods = e.key_modifiers();
                    let pt = e.get_current_point(Some(&stage));
                    let bounds = stage.bounds();

                    let (was_short_click, mode) = {
                        let mut st = studio.state.borrow_mut();
                        let short = st.drag_action != DragAction::None && !st.drag_moved;
                        st.drag_action = DragAction::None;
                        st.press_pos = None;
                        st.last_pointer = None;
                        st.drag_moved = false;
                        (short, st.mode)
                    };

                    if was_short_click
                        && mode != StudioWorkspaceMode::UiRayTracedEffects
                        && bounds.width > 10.0
                        && bounds.height > 10.0
                    {
                        studio.handle_viewport_click(
                            pt.position.x as f32,
                            pt.position.y as f32,
                            bounds.width as f32,
                            bounds.height as f32,
                            mods.contains(KeyModifiers::ALT),
                        );
                    }
                },
            );
        }

        {
            let s = Rc::downgrade(self);
            stage.add_handler(
                InputElement::pointer_capture_lost_event(),
                move |_, _: &PointerCaptureLostEventArgs| {
                    if let Some(studio) = s.upgrade() {
                        let mut st = studio.state.borrow_mut();
                        st.drag_action = DragAction::None;
                        st.press_pos = None;
                        st.last_pointer = None;
                    }
                },
            );
        }

        {
            let s = Rc::downgrade(self);
            stage.add_handler(
                InputElement::pointer_wheel_changed_event(),
                move |_, e: &PointerWheelEventArgs| {
                    if let Some(studio) = s.upgrade() {
                        let dy = e.delta().y as f32;
                        if dy.abs() > 0.001 {
                            let is_3d = {
                                let mut st = studio.state.borrow_mut();
                                if st.mode != StudioWorkspaceMode::UiRayTracedEffects {
                                    st.engine.camera.dolly_wheel(dy);
                                    st.engine.sync_camera();
                                    st.interactive_cooldown = 4;
                                    true
                                } else {
                                    false
                                }
                            };
                            if is_3d {
                                e.set_handled(true);
                                studio.render_one_step(true);
                            }
                        }
                    }
                },
            );
        }

        // Keyboard shortcuts on studio root (Q/W/E/R/F/A/Delete/Space/Ctrl+D/Ctrl+Z/Ctrl+Y)
        {
            let s = Rc::downgrade(self);
            self.root.add_handler(
                InputElement::key_down_event(),
                move |_, e: &KeyEventArgs| {
                    let Some(studio) = s.upgrade() else { return };
                    let ctrl = e.key_modifiers.contains(KeyModifiers::CONTROL)
                        || e.key_modifiers.contains(KeyModifiers::META);
                    match e.key {
                        Key::Q => {
                            studio.state.borrow_mut().active_tool = TransformTool::Select;
                            studio.refresh_chrome_states();
                        }
                        Key::W => {
                            studio.state.borrow_mut().active_tool = TransformTool::Translate;
                            studio.refresh_chrome_states();
                        }
                        Key::E => {
                            studio.state.borrow_mut().active_tool = TransformTool::Rotate;
                            studio.refresh_chrome_states();
                        }
                        Key::R => {
                            studio.state.borrow_mut().active_tool = TransformTool::Scale;
                            studio.refresh_chrome_states();
                        }
                        Key::F => studio.frame_selected(),
                        Key::A => studio.frame_all(),
                        Key::Delete | Key::Back => studio.delete_selected(),
                        Key::D if ctrl => studio.duplicate_selected(),
                        Key::Z if ctrl => studio.perform_undo(),
                        Key::Y if ctrl => studio.perform_redo(),
                        Key::Space => {
                            {
                                let mut st = studio.state.borrow_mut();
                                st.realtime_playing = !st.realtime_playing;
                            }
                            studio.refresh_chrome_states();
                        }
                        _ => {}
                    }
                },
            );
        }
    }

    /// Map a viewport click accurately into the `Stretch::Uniform` letterboxed image rect and
    /// ray-cast against the scene document for object picking or Alt+Click DoF focus.
    fn handle_viewport_click(
        self: &Rc<Self>,
        click_x: f32,
        click_y: f32,
        stage_w: f32,
        stage_h: f32,
        alt_focus: bool,
    ) {
        let (img_w, img_h) = {
            let p = self.presenter.borrow();
            let (w, h) = p.current_dimensions();
            if w > 0 && h > 0 {
                (w as f32, h as f32)
            } else {
                let st = self.state.borrow();
                (st.config.width as f32, st.config.height as f32)
            }
        };
        let img_aspect = img_w / img_h.max(1.0);
        let stage_aspect = stage_w / stage_h.max(1.0);
        let (draw_w, draw_h, off_x, off_y) = if stage_aspect > img_aspect {
            let dh = stage_h;
            let dw = dh * img_aspect;
            (dw, dh, (stage_w - dw) * 0.5, 0.0)
        } else {
            let dw = stage_w;
            let dh = dw / img_aspect;
            (dw, dh, 0.0, (stage_h - dh) * 0.5)
        };
        let u = ((click_x - off_x) / draw_w.max(1.0)).clamp(0.0, 1.0);
        let v = ((click_y - off_y) / draw_h.max(1.0)).clamp(0.0, 1.0);

        let hit = {
            let st = self.state.borrow();
            let (orig, dir) = st.engine.camera.screen_ray(u, v, img_aspect);
            st.engine.document.pick_ray(orig, dir)
        };

        if let Some(hit) = hit {
            if alt_focus {
                {
                    let mut st = self.state.borrow_mut();
                    st.engine.camera.auto_focus_on_target = false;
                    st.engine.camera.focus_distance = hit.distance.clamp(0.5, 25.0);
                    if st.engine.camera.aperture < 0.005 {
                        st.engine.camera.aperture = 0.06;
                    }
                    st.engine.sync_camera();
                }
                self.sync_inspectors_from_document();
                self.render_one_step(false);
            } else {
                self.state.borrow_mut().engine.document.selected_node = Some(hit.node_id);
                self.rebuild_outliner();
                self.sync_inspectors_from_document();
                self.refresh_status_bar();
            }
        }
    }

    fn set_workspace_mode(self: &Rc<Self>, mode: StudioWorkspaceMode) {
        let need_load_rt = {
            let mut st = self.state.borrow_mut();
            st.mode = mode;
            match mode {
                StudioWorkspaceMode::RealtimeRayTracing => {
                    st.realtime_playing = true;
                    st.paused = false;
                    st.engine.current_preset() != StudioPresetScene::RealtimeOrbitLights
                }
                StudioWorkspaceMode::ModelingAndLookDev => {
                    st.realtime_playing = false;
                    false
                }
                StudioWorkspaceMode::UiRayTracedEffects => {
                    st.paused = false;
                    false
                }
            }
        };
        if need_load_rt {
            self.load_preset(StudioPresetScene::RealtimeOrbitLights);
            self.state.borrow_mut().realtime_playing = true;
        }
        self.refresh_chrome_states();
        self.render_one_step(false);
    }

    fn load_preset(self: &Rc<Self>, preset: StudioPresetScene) {
        {
            let mut st = self.state.borrow_mut();
            st.engine.load_preset(preset);
            st.realtime_playing = preset.defaults_to_realtime_animation();
            if st.mode == StudioWorkspaceMode::UiRayTracedEffects {
                st.mode = StudioWorkspaceMode::ModelingAndLookDev;
            }
        }
        self.rebuild_outliner();
        self.sync_inspectors_from_document();
        self.refresh_chrome_states();
        self.render_one_step(false);
    }

    fn frame_selected(self: &Rc<Self>) {
        {
            let mut st = self.state.borrow_mut();
            if let Some(node) = st.engine.document.selected_node() {
                let (c, r) = node.world_bounding_sphere();
                st.engine.camera.frame_sphere(c, r);
                st.engine.sync_camera();
            }
        }
        self.sync_inspectors_from_document();
        self.render_one_step(false);
    }

    fn frame_all(self: &Rc<Self>) {
        {
            let mut st = self.state.borrow_mut();
            let (c, r) = st.engine.document.scene_bounding_sphere();
            st.engine.camera.frame_sphere(c, r);
            st.engine.sync_camera();
        }
        self.sync_inspectors_from_document();
        self.render_one_step(false);
    }

    fn duplicate_selected(self: &Rc<Self>) {
        let ok = self
            .state
            .borrow_mut()
            .engine
            .document
            .duplicate_selected()
            .is_some();
        if ok {
            self.state.borrow_mut().engine.sync_full_scene();
            self.rebuild_outliner();
            self.sync_inspectors_from_document();
            self.refresh_chrome_states();
            self.render_one_step(false);
        }
    }

    fn delete_selected(self: &Rc<Self>) {
        let ok = self.state.borrow_mut().engine.document.delete_selected();
        if ok {
            self.state.borrow_mut().engine.sync_full_scene();
            self.rebuild_outliner();
            self.sync_inspectors_from_document();
            self.refresh_chrome_states();
            self.render_one_step(false);
        }
    }

    fn perform_undo(self: &Rc<Self>) {
        if self.state.borrow_mut().engine.document.undo() {
            self.state.borrow_mut().engine.sync_full_scene();
            self.rebuild_outliner();
            self.sync_inspectors_from_document();
            self.refresh_chrome_states();
            self.render_one_step(false);
        }
    }

    fn perform_redo(self: &Rc<Self>) {
        if self.state.borrow_mut().engine.document.redo() {
            self.state.borrow_mut().engine.sync_full_scene();
            self.rebuild_outliner();
            self.sync_inspectors_from_document();
            self.refresh_chrome_states();
            self.render_one_step(false);
        }
    }

    fn rebuild_outliner(self: &Rc<Self>) {
        self.outliner_list.children().clear();
        let (nodes_info, lights_info, selected_id) = {
            let st = self.state.borrow();
            let nodes: Vec<(u32, String, &'static str, bool, bool)> = st
                .engine
                .document
                .nodes
                .iter()
                .map(|n| {
                    (
                        n.id,
                        n.name.clone(),
                        n.primitive.kind_name(),
                        n.visible,
                        n.locked,
                    )
                })
                .collect();
            let lights: Vec<(u32, String, bool)> = st
                .engine
                .document
                .lights
                .iter()
                .map(|l| (l.id, l.name.clone(), l.visible))
                .collect();
            (nodes, lights, st.engine.document.selected_node)
        };

        self.outliner_list.children().add(text(
            &format!("SCENE OBJECTS ({})", nodes_info.len()),
            10.0,
            FontWeight::SemiBold,
            TEXT_MUTED,
        ));

        for (id, name, kind, visible, locked) in nodes_info {
            let is_sel = selected_id == Some(id);
            let row = Grid::new();
            row.column_definitions()
                .add(ColumnDefinition::with_width(GridLength::star()));
            row.column_definitions()
                .add(ColumnDefinition::with_width(GridLength::auto()));

            let sel_btn = Button::new();
            sel_btn.set_horizontal_alignment(HorizontalAlignment::Stretch);
            sel_btn.set_horizontal_content_alignment(HorizontalAlignment::Left);
            sel_btn.set_padding(Thickness::new(8.0, 5.0, 8.0, 5.0));
            sel_btn.set_corner_radius(CornerRadius::uniform(4.0));
            sel_btn.set_background(Some(brush(if is_sel { BTN_ACTIVE } else { BG_CARD })));
            let tag = if locked { " [Lock]" } else { "" };
            sel_btn.set_content(Some(boxed_text(&format!("{name}  ·  {kind}{tag}"))));
            sel_btn.set_font_size(11.5);
            {
                let s = Rc::downgrade(self);
                sel_btn.click(move |_, _| {
                    if let Some(studio) = s.upgrade() {
                        studio.state.borrow_mut().engine.document.selected_node = Some(id);
                        studio.rebuild_outliner();
                        studio.sync_inspectors_from_document();
                        studio.refresh_status_bar();
                    }
                });
            }

            let vis_btn = tool_button(if visible { "On" } else { "Off" });
            vis_btn.set_margin(Thickness::new(4.0, 0.0, 0.0, 0.0));
            vis_btn.set_background(Some(brush(if visible { BTN_IDLE } else { BTN_DISABLED })));
            {
                let s = Rc::downgrade(self);
                vis_btn.click(move |_, _| {
                    if let Some(studio) = s.upgrade() {
                        {
                            let mut st = studio.state.borrow_mut();
                            if let Some(n) =
                                st.engine.document.nodes.iter_mut().find(|n| n.id == id)
                            {
                                n.visible = !n.visible;
                            }
                            st.engine.sync_full_scene();
                        }
                        studio.rebuild_outliner();
                        studio.render_one_step(false);
                    }
                });
            }

            Grid::set_column(&sel_btn, 0);
            Grid::set_column(&vis_btn, 1);
            row.children().add(sel_btn);
            row.children().add(vis_btn);
            self.outliner_list.children().add(row);
        }

        if !lights_info.is_empty() {
            self.outliner_list.children().add(text(
                &format!("LIGHTS ({})", lights_info.len()),
                10.0,
                FontWeight::SemiBold,
                TEXT_MUTED,
            ));
            for (id, name, visible) in lights_info {
                let b = tool_button(&format!(
                    "☀ {name} ({})",
                    if visible { "On" } else { "Off" }
                ));
                b.set_horizontal_alignment(HorizontalAlignment::Stretch);
                b.set_horizontal_content_alignment(HorizontalAlignment::Left);
                let s = Rc::downgrade(self);
                b.click(move |_, _| {
                    if let Some(studio) = s.upgrade() {
                        {
                            let mut st = studio.state.borrow_mut();
                            if let Some(l) =
                                st.engine.document.lights.iter_mut().find(|l| l.id == id)
                            {
                                l.visible = !l.visible;
                            }
                            st.engine.sync_lookdev();
                        }
                        studio.rebuild_outliner();
                        studio.render_one_step(false);
                    }
                });
                self.outliner_list.children().add(b);
            }
        }
    }

    fn sync_inspectors_from_document(&self) {
        self.syncing_controls.set(true);
        let st = self.state.borrow();
        if let Some(n) = st.engine.document.selected_node() {
            self.obj_name_text
                .set_text(Some(&format!("{} ({})", n.name, n.primitive.kind_name())));
            self.obj_vis_cb.set_is_checked(Some(n.visible));
            self.obj_smooth_cb
                .set_is_checked(Some(n.modifiers.smooth_shading));

            self.pos_x_sl
                .set_range_value(n.transform.translation[0] as f64);
            self.pos_x_lbl.set_text(Some(&format!(
                "Position X: {:+.2}",
                n.transform.translation[0]
            )));
            self.pos_y_sl
                .set_range_value(n.transform.translation[1] as f64);
            self.pos_y_lbl.set_text(Some(&format!(
                "Position Y: {:+.2}",
                n.transform.translation[1]
            )));
            self.pos_z_sl
                .set_range_value(n.transform.translation[2] as f64);
            self.pos_z_lbl.set_text(Some(&format!(
                "Position Z: {:+.2}",
                n.transform.translation[2]
            )));

            self.rot_x_sl
                .set_range_value(n.transform.rotation_deg[0] as f64);
            self.rot_x_lbl.set_text(Some(&format!(
                "Rotation X: {:+.0}°",
                n.transform.rotation_deg[0]
            )));
            self.rot_y_sl
                .set_range_value(n.transform.rotation_deg[1] as f64);
            self.rot_y_lbl.set_text(Some(&format!(
                "Rotation Y: {:+.0}°",
                n.transform.rotation_deg[1]
            )));
            self.rot_z_sl
                .set_range_value(n.transform.rotation_deg[2] as f64);
            self.rot_z_lbl.set_text(Some(&format!(
                "Rotation Z: {:+.0}°",
                n.transform.rotation_deg[2]
            )));

            self.scale_sl.set_range_value(n.transform.scale[0] as f64);
            self.scale_lbl
                .set_text(Some(&format!("Uniform Scale: {:.2}", n.transform.scale[0])));

            self.subdiv_sl
                .set_range_value(n.modifiers.subdivisions as f64);
            self.subdiv_lbl
                .set_text(Some(&format!("Subdivisions: {}", n.modifiers.subdivisions)));
            self.twist_sl.set_range_value(n.modifiers.twist_deg as f64);
            self.twist_lbl.set_text(Some(&format!(
                "Twist Modifier: {:+.0}°",
                n.modifiers.twist_deg
            )));
            self.taper_sl.set_range_value(n.modifiers.taper as f64);
            self.taper_lbl
                .set_text(Some(&format!("Taper Modifier: {:+.2}", n.modifiers.taper)));
            self.extrude_sl
                .set_range_value(n.modifiers.extrude_y as f64);
            self.extrude_lbl.set_text(Some(&format!(
                "Extrude Height: {:.2}",
                n.modifiers.extrude_y
            )));

            let rgb = material_albedo(&n.material);
            self.update_swatch(rgb);
            self.mat_r_sl.set_range_value(rgb[0] as f64);
            self.mat_r_lbl
                .set_text(Some(&format!("Albedo Red: {:.2}", rgb[0])));
            self.mat_g_sl.set_range_value(rgb[1] as f64);
            self.mat_g_lbl
                .set_text(Some(&format!("Albedo Green: {:.2}", rgb[1])));
            self.mat_b_sl.set_range_value(rgb[2] as f64);
            self.mat_b_lbl
                .set_text(Some(&format!("Albedo Blue: {:.2}", rgb[2])));
            let rough = material_roughness(&n.material);
            self.mat_rough_sl.set_range_value(rough as f64);
            self.mat_rough_lbl
                .set_text(Some(&format!("Roughness: {rough:.2}")));
            let ior = material_ior(&n.material);
            self.mat_ior_sl.set_range_value(ior as f64);
            self.mat_ior_lbl
                .set_text(Some(&format!("Glass IOR: {ior:.2}")));
            let em = material_emissive_intensity(&n.material);
            self.mat_emissive_sl.set_range_value(em.max(0.1) as f64);
            self.mat_emissive_lbl
                .set_text(Some(&format!("Emissive Radiance: {em:.1}")));
        }

        let sky = st.engine.document.sky;
        self.sun_elev_sl
            .set_range_value(sky.sun_elevation_deg as f64);
        self.sun_elev_lbl.set_text(Some(&format!(
            "Sun Elevation: {:.0}°",
            sky.sun_elevation_deg
        )));
        self.sun_azim_sl.set_range_value(sky.sun_azimuth_deg as f64);
        self.sun_azim_lbl
            .set_text(Some(&format!("Sun Azimuth: {:+.0}°", sky.sun_azimuth_deg)));
        self.sun_int_sl.set_range_value(sky.sun_intensity as f64);
        self.sun_int_lbl
            .set_text(Some(&format!("Sun Intensity: {:.2}", sky.sun_intensity)));
        self.sun_rad_sl
            .set_range_value(sky.sun_angular_radius as f64);
        self.sun_rad_lbl.set_text(Some(&format!(
            "Sun Softness (Radius): {:.3}",
            sky.sun_angular_radius
        )));
        self.amb_int_sl
            .set_range_value(sky.ambient_intensity as f64);
        self.amb_int_lbl
            .set_text(Some(&format!("Sky Ambient: {:.2}", sky.ambient_intensity)));

        if let Some(l) = st.engine.document.lights.first() {
            self.pt_int_sl.set_range_value(l.light.intensity as f64);
            self.pt_int_lbl.set_text(Some(&format!(
                "Key Area Light Intensity: {:.1}",
                l.light.intensity
            )));
            self.pt_y_sl.set_range_value(l.light.position[1] as f64);
            self.pt_y_lbl.set_text(Some(&format!(
                "Key Area Light Height Y: {:.2}",
                l.light.position[1]
            )));
        }

        self.fov_lbl.set_text(Some(&format!(
            "Camera FOV: {:.0}°",
            st.engine.camera.fov_y_degrees
        )));
        self.aperture_lbl.set_text(Some(&format!(
            "Aperture (DoF): {:.3}",
            st.engine.camera.aperture
        )));
        self.focus_lbl.set_text(Some(&format!(
            "Focus Distance: {:.2}",
            st.engine.camera.focus_distance
        )));
        self.syncing_controls.set(false);
    }

    fn update_swatch(&self, rgb: [f32; 3]) {
        let to_u8 = |v: f32| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
        self.mat_swatch.set_background(Some(brush(Color::from_rgb(
            to_u8(rgb[0]),
            to_u8(rgb[1]),
            to_u8(rgb[2]),
        ))));
    }

    fn refresh_chrome_states(&self) {
        let st = self.state.borrow();
        let active_bg = brush(BTN_ACTIVE);
        let idle_bg = brush(BTN_IDLE);
        let disabled_bg = brush(BTN_DISABLED);
        let green_bg = brush(BTN_ACCENT_GREEN);

        let is_uifx = st.mode == StudioWorkspaceMode::UiRayTracedEffects;
        self.shelf_3d_host.set_is_visible(!is_uifx);
        self.shelf_uifx_host.set_is_visible(is_uifx);
        self.right_3d_host.set_is_visible(!is_uifx);
        self.right_uifx_host.set_is_visible(is_uifx);

        for &(m, ref b) in &self.mode_buttons {
            b.set_background(Some(if m == st.mode {
                active_bg.clone()
            } else {
                idle_bg.clone()
            }));
        }

        self.play_rt_btn
            .set_content(Some(boxed_text(if st.realtime_playing {
                "Stop RT"
            } else {
                "Play RT"
            })));
        self.play_rt_btn
            .set_background(Some(if st.realtime_playing {
                green_bg.clone()
            } else {
                idle_bg.clone()
            }));
        self.pause_btn
            .set_content(Some(boxed_text(if st.paused { "Resume" } else { "Hold" })));
        self.undo_btn.set_is_enabled(st.engine.document.can_undo());
        self.redo_btn.set_is_enabled(st.engine.document.can_redo());

        self.ipr_btn
            .set_content(Some(boxed_text(if st.config.interactive_ipr_scaling {
                "Fast IPR: On"
            } else {
                "Fast IPR: Off"
            })));
        self.turntable_btn
            .set_content(Some(boxed_text(if st.auto_orbit {
                "Turntable: On"
            } else {
                "Turntable: Off"
            })));

        // Left dock tabs
        self.left_outliner_scroll
            .set_is_visible(st.left_tab == LeftDockTab::Outliner);
        self.left_scenes_scroll
            .set_is_visible(st.left_tab == LeftDockTab::Scenes);
        self.left_outliner_tab_btn
            .set_background(Some(if st.left_tab == LeftDockTab::Outliner {
                active_bg.clone()
            } else {
                idle_bg.clone()
            }));
        self.left_scenes_tab_btn
            .set_background(Some(if st.left_tab == LeftDockTab::Scenes {
                active_bg.clone()
            } else {
                idle_bg.clone()
            }));

        // Right dock tabs
        self.panel_object
            .set_is_visible(st.right_tab == RightDockTab::Object);
        self.panel_material
            .set_is_visible(st.right_tab == RightDockTab::Material);
        self.panel_lighting
            .set_is_visible(st.right_tab == RightDockTab::Lighting);
        self.panel_render
            .set_is_visible(st.right_tab == RightDockTab::Render);
        for &(t, ref b) in &self.right_tab_buttons {
            b.set_background(Some(if t == st.right_tab {
                active_bg.clone()
            } else {
                idle_bg.clone()
            }));
        }

        // Tools & views
        for &(t, ref b) in &self.tool_buttons {
            b.set_background(Some(if t == st.active_tool {
                active_bg.clone()
            } else {
                idle_bg.clone()
            }));
        }
        for &(v, ref b) in &self.view_buttons {
            b.set_background(Some(if v == st.engine.camera.view_label {
                active_bg.clone()
            } else {
                idle_bg.clone()
            }));
        }
        for &(m, ref b) in &self.uifx_mode_buttons {
            b.set_background(Some(if m == st.ui_fx_params.mode {
                active_bg.clone()
            } else {
                idle_bg.clone()
            }));
        }

        // Scenes
        let cur_preset = st.engine.current_preset();
        for &(p, ref b) in &self.scene_buttons {
            b.set_background(Some(if p == cur_preset {
                active_bg.clone()
            } else {
                brush(BG_CARD)
            }));
        }

        // Material kinds
        let active_mat_kind = st
            .engine
            .document
            .selected_node()
            .map(|n| MaterialKind::of(&n.material));
        for &(k, ref b) in &self.mat_kind_buttons {
            b.set_background(Some(if active_mat_kind == Some(k) {
                active_bg.clone()
            } else {
                idle_bg.clone()
            }));
        }

        // Render tiers, resolutions, tone mapping
        for &(pref, ref b) in &self.tier_buttons {
            let sup = st.engine.supports_preference(pref);
            b.set_is_enabled(sup);
            b.set_background(Some(if pref == st.config.backend_preference {
                active_bg.clone()
            } else if sup {
                idle_bg.clone()
            } else {
                disabled_bg.clone()
            }));
        }
        for &(w, h, ref b) in &self.res_buttons {
            b.set_background(Some(if w == st.config.width && h == st.config.height {
                active_bg.clone()
            } else {
                idle_bg.clone()
            }));
        }
        for &(tm, ref b) in &self.tone_buttons {
            b.set_background(Some(if tm == st.config.tone_mapping {
                active_bg.clone()
            } else {
                idle_bg.clone()
            }));
        }

        if is_uifx {
            self.viewport_hud_text.set_text(Some(
                "UI RT Effects · Move cursor to steer 3D optical lens & area light",
            ));
        } else {
            self.viewport_hud_text.set_text(Some(&format!(
                "{} · {} · LMB Orbit · Shift/MMB Pan · Wheel Zoom · Click Pick",
                st.engine.camera.view_label.label(),
                st.active_tool.label()
            )));
        }

        drop(st);
        self.refresh_status_bar();
    }

    fn refresh_status_bar(&self) {
        let st = self.state.borrow();
        if let Some(n) = st.engine.document.selected_node() {
            self.status_selected_text.set_text(Some(&format!(
                "{} ({:+.1}, {:+.1}, {:+.1})",
                n.name,
                n.transform.translation[0],
                n.transform.translation[1],
                n.transform.translation[2],
            )));
        } else {
            self.status_selected_text.set_text(Some("Selected: None"));
        }
        let c = st.engine.camera;
        self.status_camera_text.set_text(Some(&format!(
            "Yaw {:+.0}° · Pitch {:+.0}° · D {:.1} · FOV {:.0}°",
            c.yaw.to_degrees(),
            c.pitch.to_degrees(),
            c.distance,
            c.fov_y_degrees,
        )));
    }

    fn start_render_loop(self: &Rc<Self>) {
        let timer = DispatcherTimer::new();
        timer.set_interval(Duration::from_millis(24));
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
        let (should_step, interactive) = {
            let mut st = self.state.borrow_mut();
            if st.paused {
                (false, false)
            } else if st.mode == StudioWorkspaceMode::UiRayTracedEffects {
                st.ui_fx_params.time += 0.024;
                (true, false)
            } else {
                let dragging = st.drag_action != DragAction::None;
                if st.interactive_cooldown > 0 {
                    st.interactive_cooldown -= 1;
                }
                let mut moved = false;
                if st.auto_orbit {
                    st.engine.camera.orbit(2.6, 0.0);
                    st.engine.sync_camera();
                    moved = true;
                }
                if st.realtime_playing && st.engine.step_realtime_animation(0.024) {
                    moved = true;
                }
                let interactive = dragging || st.interactive_cooldown > 0 || moved;
                let cfg = st.config;
                let converged = st.engine.is_converged(&cfg, interactive);
                (!converged || interactive, interactive)
            }
        };

        if should_step {
            self.render_one_step(interactive);
        }
    }

    pub fn render_one_step(&self, interactive: bool) {
        if self.tick_guard.replace(true) {
            return;
        }

        let mode = self.state.borrow().mode;
        if mode == StudioWorkspaceMode::UiRayTracedEffects {
            let res = {
                let mut st = self.state.borrow_mut();
                let params = st.ui_fx_params;
                st.ui_fx_engine.render(&params)
            };
            if let Ok((rgba, report)) = res {
                self.presenter.borrow_mut().present(
                    &self.viewport_image,
                    report.width,
                    report.height,
                    &rgba,
                );
                self.tier_badge
                    .set_background(Some(brush(Color::from_rgb(0x7C, 0x3A, 0xED))));
                self.tier_badge_text.set_text(Some("UI Ray Tracing"));
                let fps = (1000.0 / report.render_ms.max(0.5)).min(999.0);
                self.telemetry_text.set_text(Some(&format!(
                    "{}×{}  ·  {:.0} FPS ({:.1} ms)  ·  {}",
                    report.width, report.height, fps, report.render_ms, report.backend_label
                )));
                self.status_adapter_text
                    .set_text(Some(&report.backend_label));
            }
            self.tick_guard.set(false);
            return;
        }

        let res = {
            let mut st = self.state.borrow_mut();
            let cfg = st.config;
            st.engine.render_frame(&cfg, interactive)
        };

        if let Ok((rgba, report)) = res {
            let tier_changed = self
                .state
                .borrow()
                .last_telemetry
                .as_ref()
                .is_none_or(|prev| prev.active_tier != report.active_tier);
            self.presenter.borrow_mut().present(
                &self.viewport_image,
                report.width,
                report.height,
                &rgba,
            );
            self.update_3d_hud(&report);
            self.state.borrow_mut().last_telemetry = Some(report);
            if tier_changed {
                self.refresh_chrome_states();
            }
        }

        self.tick_guard.set(false);
    }

    fn update_3d_hud(&self, report: &FrameTelemetry) {
        self.tier_badge
            .set_background(Some(brush(tier_badge_color(report.active_tier))));
        self.tier_badge_text
            .set_text(Some(report.active_tier.display_name()));

        let target_spp = self.state.borrow().config.target_spp;
        let tag = if report.interactive_preview {
            " · IPR"
        } else if report.converged {
            " · Converged"
        } else {
            ""
        };
        self.telemetry_text.set_text(Some(&format!(
            "{}×{}  ·  {:.0} FPS ({:.1} ms)  ·  {:.1} Mrays/s  ·  {}/{} spp  ·  {} tris{}",
            report.width,
            report.height,
            report.smoothed_fps,
            report.render_ms,
            report.mrays_per_sec,
            report.total_samples_per_pixel,
            target_spp,
            report.triangle_count,
            tag
        )));
        self.status_adapter_text.set_text(Some(&format!(
            "{} · {}",
            report.adapter_name, report.backend_label
        )));
        let st = self.state.borrow();
        self.caps_text.set_text(Some(&st.engine.parity_summary()));
        drop(st);
        self.refresh_status_bar();
    }
}
