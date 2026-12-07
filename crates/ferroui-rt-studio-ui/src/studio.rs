//! Complete 3D DCC Workstation built on:
//! - Custom **WinUI 3** dark slate theme (`ferroui-theme-studio`)
//! - **`FerroRibbon`** (File menu, Quick Access Toolbar & 5 Studio Shelf Ribbon Tabs)
//! - **`FerroDock`** (dockable, resizable, pinnable Outliner / Viewport / Channel Box / Attribute Editor / Render Settings)
//! - **`TreeDataGrid`** (hierarchical DAG Outliner + Channel Box / Attribute Editor / Render Settings property panels)
//! - Authentic Studio Left Tool Box, Viewport Panel Menu Bar, Time Slider, Script Command Line, and Help/Status Line.

use crate::dock_layout::{
    DOCK_ID_ATTRIBUTE_EDITOR, DOCK_ID_CHANNEL_BOX, DOCK_ID_CONTENT_BROWSER, DOCK_ID_OUTLINER,
    DOCK_ID_RENDER_SETTINGS, DOCK_ID_VIEWPORT_3D, DOCK_ID_VIEWPORT_UIFX, StudioDockWorkspace,
    StudioWorkspacePreset,
};
use crate::outliner::{OutlinerCallbacks, OutlinerPanel};
use crate::property_grid::{PropertyRow, build_property_tree_grid, slider_editor_cell};
use crate::ribbon::{StudioRibbonBar, StudioRibbonCommand};
use crate::viewport::ViewportPresenter;
use ferroui_base::input::{
    InputElement, Key, KeyEventArgs, KeyModifiers, PointerCaptureLostEventArgs, PointerEventArgs,
    PointerPressedEventArgs, PointerReleasedEventArgs, PointerWheelEventArgs,
};
use ferroui_base::layout::{HorizontalAlignment, VerticalAlignment};
use ferroui_base::media::{Color, FontWeight, Stretch};
use ferroui_base::threading::DispatcherTimer;
use ferroui_base::{CornerRadius, Ref, Thickness};
use ferroui_controls::{
    Border, Button, CheckBox, ColumnDefinition, Control, Grid, GridLength, Image, RowDefinition,
    ScrollViewer, Slider, StackPanel, TextBlock, TextBox, WrapPanel,
};
use ferroui_rt_core::materials::{
    material_albedo, material_emissive_intensity, material_ior, material_roughness,
    set_material_albedo, set_material_emissive_intensity, set_material_ior, set_material_roughness,
};
use ferroui_rt_core::{
    CameraPresetView, LightingPreset, MaterialKind, MaterialPreset, StudioPresetScene,
    TransformTool,
};
use ferroui_rt_engine::{FrameTelemetry, StudioRayTracingEngine, StudioRenderConfig};
use ferroui_rt_ui_effects::{UiEffectParams, UiRayTracingEffectMode, UiRayTracingEffectsEngine};
use ferroui_theme_studio::tokens::{
    STUDIO_ACCENT, STUDIO_AXIS_X, STUDIO_AXIS_Y, STUDIO_AXIS_Z, STUDIO_BADGE_AMBER,
    STUDIO_BADGE_PURPLE, STUDIO_BORDER_STRONG, STUDIO_BTN_DISABLED, STUDIO_BTN_IDLE,
    STUDIO_CHROME_BG, STUDIO_CHROME_DIM, STUDIO_DANGER, STUDIO_HEADER_BG, STUDIO_INPUT_BG,
    STUDIO_LIVE_GREEN, STUDIO_PANEL_ALT, STUDIO_PANEL_BG, STUDIO_TEXT_BRIGHT, STUDIO_TEXT_MUTED,
    STUDIO_TEXT_PRIMARY, STUDIO_TEXT_SECONDARY, STUDIO_VIEWPORT_BG, brush,
};
use ferroui_theme_studio::widgets::{
    boxed_text, compact_slider, h_divider, h_strip, label, mono_label, numeric_well, studio_button,
    studio_frame_layout, toolbox_button, v_divider, wrapped_label,
};
use progpu::ray_tracing::{RayTracingBackendPreference, RayTracingTier, RayTracingToneMapping};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::{Rc, Weak};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DragAction {
    None,
    Orbit,
    Pan,
    Dolly,
    TransformNode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StudioDisplayQuality {
    Draft4,
    Shaded5,
    Pbr6,
    FullGi7,
}

struct StudioState {
    active_tool: TransformTool,
    display_quality: StudioDisplayQuality,
    engine: StudioRayTracingEngine,
    config: StudioRenderConfig,
    ui_fx_engine: UiRayTracingEffectsEngine,
    ui_fx_params: UiEffectParams,
    paused: bool,
    realtime_playing: bool,
    auto_orbit: bool,
    timeline_frame: f64,
    interactive_cooldown: u32,
    drag_action: DragAction,
    press_pos: Option<(f64, f64)>,
    last_pointer: Option<(f64, f64)>,
    drag_moved: bool,
    last_telemetry: Option<FrameTelemetry>,
}

/// RAII re-entrancy / programmatic-sync guard for `Cell<bool>` flags.
struct CellBoolGuard<'a> {
    flag: &'a Cell<bool>,
    prev: bool,
}

impl<'a> CellBoolGuard<'a> {
    fn enter(flag: &'a Cell<bool>) -> Self {
        let prev = flag.replace(true);
        Self { flag, prev }
    }

    fn try_enter(flag: &'a Cell<bool>) -> Option<Self> {
        if flag.replace(true) {
            None
        } else {
            Some(Self { flag, prev: false })
        }
    }
}

impl Drop for CellBoolGuard<'_> {
    fn drop(&mut self) {
        self.flag.set(self.prev);
    }
}

/// Complete 3D DCC 3D Ray Tracing Studio shell.
pub struct RayTracingStudio {
    root: Ref<Border>,
    state: Rc<RefCell<StudioState>>,
    presenter_3d: RefCell<ViewportPresenter>,
    presenter_uifx: RefCell<ViewportPresenter>,
    ribbon_bar: StudioRibbonBar,
    dock: Rc<StudioDockWorkspace>,
    outliner: Rc<OutlinerPanel>,

    // Viewports
    viewport_3d_stage: Ref<Border>,
    viewport_3d_image: Ref<Image>,
    viewport_uifx_stage: Ref<Border>,
    viewport_uifx_image: Ref<Image>,
    vp_hud_top_text: Ref<TextBlock>,
    vp_hud_cam_text: Ref<TextBlock>,
    quality_buttons: Vec<(StudioDisplayQuality, Ref<Button>)>,
    vp_ipr_btn: Ref<Button>,
    vp_turntable_btn: Ref<Button>,

    // Left Studio Tool Box
    toolbox_buttons: Vec<(TransformTool, Ref<Button>)>,
    scene_browser_buttons: Vec<(StudioPresetScene, Ref<Button>)>,

    // Channel Box controls (inside TreeDataGrid)
    cb_node_header: Ref<TextBlock>,
    cb_visible_cb: Ref<CheckBox>,
    cb_smooth_cb: Ref<CheckBox>,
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

    // Attribute Editor controls (inside TreeDataGrid)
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

    uifx_mode_buttons: Vec<(UiRayTracingEffectMode, Ref<Button>)>,
    uifx_anim_cb: Ref<CheckBox>,
    uifx_ior_lbl: Ref<TextBlock>,
    uifx_disp_lbl: Ref<TextBlock>,
    uifx_rough_lbl: Ref<TextBlock>,
    uifx_lz_lbl: Ref<TextBlock>,
    uifx_lrad_lbl: Ref<TextBlock>,
    uifx_elev_lbl: Ref<TextBlock>,
    uifx_bevel_lbl: Ref<TextBlock>,
    uifx_gi_lbl: Ref<TextBlock>,

    // Render Settings controls (inside TreeDataGrid)
    tier_buttons: Vec<(RayTracingBackendPreference, Ref<Button>)>,
    res_buttons: Vec<(u32, u32, Ref<Button>)>,
    tone_buttons: Vec<(RayTracingToneMapping, Ref<Button>)>,
    bounces_lbl: Ref<TextBlock>,
    bounces_sl: Ref<Slider>,
    spp_lbl: Ref<TextBlock>,
    spp_sl: Ref<Slider>,
    target_spp_lbl: Ref<TextBlock>,
    target_spp_sl: Ref<Slider>,
    exposure_lbl: Ref<TextBlock>,
    exposure_sl: Ref<Slider>,
    fov_lbl: Ref<TextBlock>,
    fov_sl: Ref<Slider>,
    aperture_lbl: Ref<TextBlock>,
    aperture_sl: Ref<Slider>,
    focus_lbl: Ref<TextBlock>,
    focus_sl: Ref<Slider>,
    ipr_scale_lbl: Ref<TextBlock>,
    ipr_scale_sl: Ref<Slider>,
    accum_cb: Ref<CheckBox>,
    shadows_cb: Ref<CheckBox>,
    reflections_cb: Ref<CheckBox>,
    ao_cb: Ref<CheckBox>,
    caps_text: Ref<TextBlock>,

    // Studio Time Slider + Script Command Line + Status Line
    timeline_slider: Ref<Slider>,
    timeline_frame_lbl: Ref<TextBlock>,
    timeline_play_btn: Ref<Button>,
    cmd_input: Ref<TextBox>,
    cmd_result_lbl: Ref<TextBlock>,
    tier_badge: Ref<Border>,
    tier_badge_text: Ref<TextBlock>,
    telemetry_text: Ref<TextBlock>,
    status_selected_text: Ref<TextBlock>,
    status_camera_text: Ref<TextBlock>,
    status_adapter_text: Ref<TextBlock>,

    timer: RefCell<Option<Rc<DispatcherTimer>>>,
    tick_guard: Cell<bool>,
    syncing_controls: Cell<bool>,
}

fn tier_badge_color(tier: RayTracingTier) -> Color {
    match tier {
        RayTracingTier::HardwarePipeline => STUDIO_BADGE_PURPLE,
        RayTracingTier::HardwareRayQuery => STUDIO_LIVE_GREEN,
        RayTracingTier::ComputeBvh => STUDIO_ACCENT,
        RayTracingTier::CpuReference => STUDIO_BADGE_AMBER,
    }
}

impl RayTracingStudio {
    /// Construct the interactive 3D Workstation shell and start the progressive / real-time render loop.
    pub fn new() -> Rc<Self> {
        let engine = StudioRayTracingEngine::new();
        let config = StudioRenderConfig::default();
        let ui_fx_engine = UiRayTracingEffectsEngine::new();
        let ui_fx_params = UiEffectParams::default();

        let initial_tier = engine.capabilities().best_tier;
        let initial_caps = engine.parity_summary();
        let initial_adapter = engine.capabilities().adapter_summary.clone();

        let state = Rc::new(RefCell::new(StudioState {
            active_tool: TransformTool::Select,
            display_quality: StudioDisplayQuality::Pbr6,
            engine,
            config,
            ui_fx_engine,
            ui_fx_params,
            paused: false,
            realtime_playing: false,
            auto_orbit: false,
            timeline_frame: 1.0,
            interactive_cooldown: 0,
            drag_action: DragAction::None,
            press_pos: None,
            last_pointer: None,
            drag_moved: false,
            last_telemetry: None,
        }));

        // Late-bound weak reference cell so Ribbon & Outliner callbacks dispatch straight into `RayTracingStudio`
        let studio_ref: Rc<RefCell<Weak<RayTracingStudio>>> = Rc::new(RefCell::new(Weak::new()));

        // =====================================================================
        // 1. FERRO RIBBON (Studio Menu Bar + Quick Access Toolbar + 5 Shelf Tabs)
        // =====================================================================
        let ribbon_dispatch: Rc<dyn Fn(StudioRibbonCommand)> = {
            let sr = studio_ref.clone();
            Rc::new(move |cmd| {
                if let Some(studio) = sr.borrow().upgrade() {
                    studio.handle_ribbon_command(cmd);
                }
            })
        };
        let ribbon_bar = StudioRibbonBar::new(ribbon_dispatch);

        // =====================================================================
        // 2. OUTLINER (Hierarchical TreeDataGrid) + CONTENT BROWSER
        // =====================================================================
        let outliner = OutlinerPanel::new(OutlinerCallbacks {
            on_select_node: {
                let sr = studio_ref.clone();
                Rc::new(move |id| {
                    if let Some(studio) = sr.borrow().upgrade() {
                        if let Ok(mut st) = studio.state.try_borrow_mut() {
                            st.engine.document.select_node(id);
                        }
                        studio.sync_inspector_from_document();
                        studio.refresh_status_bar();
                    }
                })
            },
            on_select_camera: {
                let sr = studio_ref.clone();
                Rc::new(move |view| {
                    if let Some(studio) = sr.borrow().upgrade() {
                        studio.apply_camera_preset(view);
                    }
                })
            },
            on_toggle_node_visibility: {
                let sr = studio_ref.clone();
                Rc::new(move |id| {
                    if let Some(studio) = sr.borrow().upgrade() {
                        {
                            let mut st = studio.state.borrow_mut();
                            st.engine.document.toggle_visibility(id);
                            st.engine.sync_full_scene();
                        }
                        studio.rebuild_outliner();
                        studio.sync_inspector_from_document();
                        studio.render_one_step(false);
                    }
                })
            },
            on_toggle_light_visibility: {
                let sr = studio_ref.clone();
                Rc::new(move |id| {
                    if let Some(studio) = sr.borrow().upgrade() {
                        {
                            let mut st = studio.state.borrow_mut();
                            st.engine.document.toggle_light_visibility(id);
                            st.engine.sync_lookdev();
                        }
                        studio.rebuild_outliner();
                        studio.render_one_step(false);
                    }
                })
            },
        });

        // Content Browser (8 Curated Studio Scenes + Material / Lighting quick cards)
        let scenes_stack = StackPanel::new();
        scenes_stack.set_spacing(5.0);
        scenes_stack.children().add(label(
            "CURATED 3D STUDIO SCENES",
            10.5,
            FontWeight::SemiBold,
            STUDIO_TEXT_SECONDARY,
        ));
        let mut scene_browser_buttons = Vec::with_capacity(StudioPresetScene::ALL.len());
        for preset in StudioPresetScene::ALL {
            let btn = Button::new();
            btn.set_horizontal_alignment(HorizontalAlignment::Stretch);
            btn.set_horizontal_content_alignment(HorizontalAlignment::Left);
            btn.set_padding(Thickness::new(8.0, 5.0, 8.0, 5.0));
            btn.set_corner_radius(CornerRadius::uniform(2.0));
            btn.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
            btn.set_border_thickness(Thickness::uniform(1.0));
            let body = StackPanel::new();
            body.set_spacing(1.0);
            body.children().add(label(
                preset.title(),
                11.5,
                FontWeight::SemiBold,
                STUDIO_TEXT_BRIGHT,
            ));
            body.children().add(wrapped_label(
                preset.subtitle(),
                10.0,
                FontWeight::Normal,
                STUDIO_TEXT_SECONDARY,
            ));
            btn.set_content(Some(Control::boxed(body)));
            scenes_stack.children().add(btn.clone());
            scene_browser_buttons.push((preset, btn));
        }
        let content_browser_scroll = ScrollViewer::new();
        content_browser_scroll.set_padding(Thickness::uniform(7.0));
        content_browser_scroll.set_background(Some(brush(STUDIO_PANEL_BG)));
        content_browser_scroll.set_content(Some(Control::boxed(scenes_stack)));

        // =====================================================================
        // 3. CENTER VIEWPORTS (`persp` 3D Studio Panel + `UI RT Effects` GPU Panel)
        // =====================================================================
        let vp_bar_grid = Grid::new();
        vp_bar_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::star()));
        vp_bar_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));

        let vp_left = h_strip(4.0);
        let vp_hud_cam_text = label("persp", 11.0, FontWeight::Bold, STUDIO_TEXT_BRIGHT);
        let vp_cam_badge = Border::new();
        vp_cam_badge.set_background(Some(brush(STUDIO_ACCENT)));
        vp_cam_badge.set_corner_radius(CornerRadius::uniform(2.0));
        vp_cam_badge.set_padding(Thickness::new(6.0, 1.0, 6.0, 1.0));
        vp_cam_badge.set_child(Some(vp_hud_cam_text.clone().upcast::<Control>()));
        vp_left.children().add(vp_cam_badge);
        vp_left.children().add(v_divider(16.0));

        let mut quality_buttons = Vec::new();
        for (q, title) in [
            (StudioDisplayQuality::Draft4, "4 Draft"),
            (StudioDisplayQuality::Shaded5, "5 Shaded"),
            (StudioDisplayQuality::Pbr6, "6 PBR"),
            (StudioDisplayQuality::FullGi7, "7 Full GI"),
        ] {
            let b = studio_button(title);
            b.set_padding(Thickness::new(5.0, 2.0, 5.0, 2.0));
            b.set_font_size(10.5);
            vp_left.children().add(b.clone());
            quality_buttons.push((q, b));
        }
        vp_left.children().add(v_divider(16.0));
        let vp_hud_top_text = mono_label(
            "Alt+LMB Tumble · MMB Track · RMB Dolly",
            10.5,
            STUDIO_TEXT_SECONDARY,
        );
        vp_left.children().add(vp_hud_top_text.clone());
        Grid::set_column(&vp_left, 0);
        vp_bar_grid.children().add(vp_left);

        let vp_right = h_strip(4.0);
        let vp_ipr_btn = studio_button("IPR: On");
        vp_ipr_btn.set_padding(Thickness::new(6.0, 2.0, 6.0, 2.0));
        vp_ipr_btn.set_font_size(10.5);
        let vp_turntable_btn = studio_button("Turntable");
        vp_turntable_btn.set_padding(Thickness::new(6.0, 2.0, 6.0, 2.0));
        vp_turntable_btn.set_font_size(10.5);
        let vp_reset_cam_btn = studio_button("Reset Cam");
        vp_reset_cam_btn.set_padding(Thickness::new(6.0, 2.0, 6.0, 2.0));
        vp_reset_cam_btn.set_font_size(10.5);
        vp_right.children().add(vp_ipr_btn.clone());
        vp_right.children().add(vp_turntable_btn.clone());
        vp_right.children().add(vp_reset_cam_btn.clone());
        Grid::set_column(&vp_right, 1);
        vp_bar_grid.children().add(vp_right);

        let vp_panel_bar = Border::new();
        vp_panel_bar.set_background(Some(brush(STUDIO_CHROME_BG)));
        vp_panel_bar.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        vp_panel_bar.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        vp_panel_bar.set_padding(Thickness::new(6.0, 3.0, 6.0, 3.0));
        vp_panel_bar.set_child(Some(vp_bar_grid.upcast::<Control>()));

        let viewport_3d_image = Image::new();
        viewport_3d_image.set_stretch(Stretch::Uniform);
        viewport_3d_image.set_horizontal_alignment(HorizontalAlignment::Stretch);
        viewport_3d_image.set_vertical_alignment(VerticalAlignment::Stretch);

        let viewport_3d_stage = Border::new();
        viewport_3d_stage.set_background(Some(brush(STUDIO_VIEWPORT_BG)));
        viewport_3d_stage.set_padding(Thickness::uniform(2.0));
        viewport_3d_stage.set_child(Some(viewport_3d_image.clone().upcast::<Control>()));

        let viewport_3d_pane = Grid::new();
        viewport_3d_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        viewport_3d_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::star()));
        Grid::set_row(&vp_panel_bar, 0);
        Grid::set_row(&viewport_3d_stage, 1);
        viewport_3d_pane.children().add(vp_panel_bar);
        viewport_3d_pane.children().add(viewport_3d_stage.clone());

        // UI RT Effects Document Pane
        let uifx_bar = Border::new();
        uifx_bar.set_background(Some(brush(STUDIO_CHROME_BG)));
        uifx_bar.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        uifx_bar.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        uifx_bar.set_padding(Thickness::new(8.0, 4.0, 8.0, 4.0));
        uifx_bar.set_child(Some(
            mono_label(
                "UI RT Effects  ·  Move cursor over canvas to steer 3D optical glass lens & area light  ·  Select modes in UI RT Effects ribbon tab or Attribute Editor",
                10.5,
                STUDIO_TEXT_PRIMARY,
            )
            .upcast::<Control>(),
        ));

        let viewport_uifx_image = Image::new();
        viewport_uifx_image.set_stretch(Stretch::Uniform);
        viewport_uifx_image.set_horizontal_alignment(HorizontalAlignment::Stretch);
        viewport_uifx_image.set_vertical_alignment(VerticalAlignment::Stretch);

        let viewport_uifx_stage = Border::new();
        viewport_uifx_stage.set_background(Some(brush(STUDIO_VIEWPORT_BG)));
        viewport_uifx_stage.set_padding(Thickness::uniform(2.0));
        viewport_uifx_stage.set_child(Some(viewport_uifx_image.clone().upcast::<Control>()));

        let viewport_uifx_pane = Grid::new();
        viewport_uifx_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        viewport_uifx_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::star()));
        Grid::set_row(&uifx_bar, 0);
        Grid::set_row(&viewport_uifx_stage, 1);
        viewport_uifx_pane.children().add(uifx_bar);
        viewport_uifx_pane
            .children()
            .add(viewport_uifx_stage.clone());

        // =====================================================================
        // 4. RIGHT DOCK — CHANNEL BOX (TreeDataGrid Property Panel)
        // =====================================================================
        let cb_node_header = label("pSphere1", 11.5, FontWeight::Bold, STUDIO_TEXT_BRIGHT);
        let cb_reset_btn = studio_button("Zero");
        let cb_drop_btn = studio_button("Y=0");
        let cb_dup_btn = studio_button("Dup");
        let cb_del_btn = studio_button("Del");
        cb_del_btn.set_background(Some(brush(STUDIO_DANGER)));

        let cb_top_grid = Grid::new();
        cb_top_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::star()));
        cb_top_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));
        Grid::set_column(&cb_node_header, 0);
        let cb_actions = h_strip(3.0);
        cb_actions.children().add(cb_reset_btn.clone());
        cb_actions.children().add(cb_drop_btn.clone());
        cb_actions.children().add(cb_dup_btn.clone());
        cb_actions.children().add(cb_del_btn.clone());
        Grid::set_column(&cb_actions, 1);
        cb_top_grid.children().add(cb_node_header.clone());
        cb_top_grid.children().add(cb_actions);

        let cb_header_bar = Border::new();
        cb_header_bar.set_background(Some(brush(STUDIO_HEADER_BG)));
        cb_header_bar.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        cb_header_bar.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        cb_header_bar.set_padding(Thickness::new(6.0, 4.0, 6.0, 4.0));
        cb_header_bar.set_child(Some(cb_top_grid.upcast::<Control>()));

        let pos_x_sl = compact_slider(-6.0, 6.0, 0.0);
        let (pos_x_cell, pos_x_lbl) = slider_editor_cell(pos_x_sl.clone(), "0.00", 48.0);
        let pos_y_sl = compact_slider(-2.0, 6.0, 1.0);
        let (pos_y_cell, pos_y_lbl) = slider_editor_cell(pos_y_sl.clone(), "1.00", 48.0);
        let pos_z_sl = compact_slider(-6.0, 6.0, 0.0);
        let (pos_z_cell, pos_z_lbl) = slider_editor_cell(pos_z_sl.clone(), "0.00", 48.0);

        let rot_x_sl = compact_slider(-180.0, 180.0, 0.0);
        let (rot_x_cell, rot_x_lbl) = slider_editor_cell(rot_x_sl.clone(), "0°", 48.0);
        let rot_y_sl = compact_slider(-180.0, 180.0, 0.0);
        let (rot_y_cell, rot_y_lbl) = slider_editor_cell(rot_y_sl.clone(), "0°", 48.0);
        let rot_z_sl = compact_slider(-180.0, 180.0, 0.0);
        let (rot_z_cell, rot_z_lbl) = slider_editor_cell(rot_z_sl.clone(), "0°", 48.0);

        let scale_sl = compact_slider(0.2, 3.0, 1.0);
        let (scale_cell, scale_lbl) = slider_editor_cell(scale_sl.clone(), "1.00", 48.0);

        let subdiv_sl = compact_slider(0.0, 2.0, 0.0);
        let (subdiv_cell, subdiv_lbl) = slider_editor_cell(subdiv_sl.clone(), "0", 48.0);
        let twist_sl = compact_slider(-180.0, 180.0, 0.0);
        let (twist_cell, twist_lbl) = slider_editor_cell(twist_sl.clone(), "0°", 48.0);
        let taper_sl = compact_slider(-0.8, 0.8, 0.0);
        let (taper_cell, taper_lbl) = slider_editor_cell(taper_sl.clone(), "0.00", 48.0);
        let extrude_sl = compact_slider(0.3, 3.0, 1.0);
        let (extrude_cell, extrude_lbl) = slider_editor_cell(extrude_sl.clone(), "1.00", 48.0);

        let cb_visible_cb = CheckBox::new();
        cb_visible_cb.set_content(Some(boxed_text("Visible")));
        cb_visible_cb.set_is_checked(Some(true));
        let cb_smooth_cb = CheckBox::new();
        cb_smooth_cb.set_content(Some(boxed_text("Smooth Normals")));
        cb_smooth_cb.set_is_checked(Some(true));

        let channel_box_grid = build_property_tree_grid(
            "Channel",
            "Value",
            vec![
                PropertyRow::section(
                    "TRANSFORM",
                    "TRS",
                    vec![
                        PropertyRow::item("Translate X", Some(STUDIO_AXIS_X), pos_x_cell),
                        PropertyRow::item("Translate Y", Some(STUDIO_AXIS_Y), pos_y_cell),
                        PropertyRow::item("Translate Z", Some(STUDIO_AXIS_Z), pos_z_cell),
                        PropertyRow::item("Rotate X", Some(STUDIO_AXIS_X), rot_x_cell),
                        PropertyRow::item("Rotate Y", Some(STUDIO_AXIS_Y), rot_y_cell),
                        PropertyRow::item("Rotate Z", Some(STUDIO_AXIS_Z), rot_z_cell),
                        PropertyRow::item("Scale XYZ", None, scale_cell),
                    ],
                ),
                PropertyRow::section(
                    "INPUTS / MODIFIERS",
                    "Poly",
                    vec![
                        PropertyRow::item("Subdivisions", None, subdiv_cell),
                        PropertyRow::item("Twist Angle", None, twist_cell),
                        PropertyRow::item("Taper Factor", None, taper_cell),
                        PropertyRow::item("Extrude Height", None, extrude_cell),
                    ],
                ),
                PropertyRow::section(
                    "DISPLAY",
                    "DAG",
                    vec![
                        PropertyRow::item("Visibility", None, cb_visible_cb.clone().upcast()),
                        PropertyRow::item("Normals", None, cb_smooth_cb.clone().upcast()),
                    ],
                ),
            ],
            true,
        );

        let channel_box_pane = Grid::new();
        channel_box_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        channel_box_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::star()));
        Grid::set_row(&cb_header_bar, 0);
        Grid::set_row(&channel_box_grid, 1);
        channel_box_pane.children().add(cb_header_bar);
        channel_box_pane.children().add(channel_box_grid);

        // =====================================================================
        // 5. RIGHT DOCK — ATTRIBUTE EDITOR (TreeDataGrid Property Panel)
        // =====================================================================
        let mat_kind_wrap = WrapPanel::new();
        let mut mat_kind_buttons = Vec::new();
        for kind in MaterialKind::ALL {
            let b = studio_button(kind.label());
            b.set_margin(Thickness::new(0.0, 0.0, 3.0, 3.0));
            b.set_padding(Thickness::new(5.0, 2.0, 5.0, 2.0));
            b.set_font_size(10.5);
            mat_kind_wrap.children().add(b.clone());
            mat_kind_buttons.push((kind, b));
        }

        let mat_swatch = Border::new();
        mat_swatch.set_height(18.0);
        mat_swatch.set_corner_radius(CornerRadius::uniform(2.0));
        mat_swatch.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        mat_swatch.set_border_thickness(Thickness::uniform(1.0));
        mat_swatch.set_background(Some(brush(Color::from_rgb(0xD0, 0xD0, 0xD0))));

        let mat_r_sl = compact_slider(0.0, 1.0, 0.85);
        let (mat_r_cell, mat_r_lbl) = slider_editor_cell(mat_r_sl.clone(), "0.85", 44.0);
        let mat_g_sl = compact_slider(0.0, 1.0, 0.85);
        let (mat_g_cell, mat_g_lbl) = slider_editor_cell(mat_g_sl.clone(), "0.85", 44.0);
        let mat_b_sl = compact_slider(0.0, 1.0, 0.85);
        let (mat_b_cell, mat_b_lbl) = slider_editor_cell(mat_b_sl.clone(), "0.85", 44.0);
        let mat_rough_sl = compact_slider(0.0, 1.0, 0.12);
        let (mat_rough_cell, mat_rough_lbl) =
            slider_editor_cell(mat_rough_sl.clone(), "0.12", 44.0);
        let mat_ior_sl = compact_slider(1.0, 2.6, 1.50);
        let (mat_ior_cell, mat_ior_lbl) = slider_editor_cell(mat_ior_sl.clone(), "1.50", 44.0);
        let mat_emissive_sl = compact_slider(0.0, 16.0, 0.0);
        let (mat_emissive_cell, mat_emissive_lbl) =
            slider_editor_cell(mat_emissive_sl.clone(), "0.0", 44.0);

        let mat_presets_wrap = WrapPanel::new();
        let mut mat_preset_buttons = Vec::new();
        for preset in MaterialPreset::ALL {
            let b = studio_button(preset.label());
            b.set_margin(Thickness::new(0.0, 0.0, 3.0, 3.0));
            b.set_padding(Thickness::new(5.0, 2.0, 5.0, 2.0));
            b.set_font_size(10.0);
            mat_presets_wrap.children().add(b.clone());
            mat_preset_buttons.push((preset, b));
        }

        // Lighting controls
        let light_rigs_wrap = WrapPanel::new();
        let mut light_rig_buttons = Vec::new();
        for rig in LightingPreset::ALL {
            let b = studio_button(rig.label());
            b.set_margin(Thickness::new(0.0, 0.0, 3.0, 3.0));
            b.set_padding(Thickness::new(5.0, 2.0, 5.0, 2.0));
            b.set_font_size(10.0);
            light_rigs_wrap.children().add(b.clone());
            light_rig_buttons.push((rig, b));
        }
        let sun_elev_sl = compact_slider(4.0, 86.0, 42.0);
        let (sun_elev_cell, sun_elev_lbl) = slider_editor_cell(sun_elev_sl.clone(), "42°", 44.0);
        let sun_azim_sl = compact_slider(-180.0, 180.0, 36.0);
        let (sun_azim_cell, sun_azim_lbl) = slider_editor_cell(sun_azim_sl.clone(), "36°", 44.0);
        let sun_int_sl = compact_slider(0.0, 8.0, 2.6);
        let (sun_int_cell, sun_int_lbl) = slider_editor_cell(sun_int_sl.clone(), "2.60", 44.0);
        let sun_rad_sl = compact_slider(0.0, 0.25, 0.045);
        let (sun_rad_cell, sun_rad_lbl) = slider_editor_cell(sun_rad_sl.clone(), "0.045", 44.0);
        let amb_int_sl = compact_slider(0.0, 2.5, 0.95);
        let (amb_int_cell, amb_int_lbl) = slider_editor_cell(amb_int_sl.clone(), "0.95", 44.0);
        let pt_int_sl = compact_slider(0.0, 24.0, 6.0);
        let (pt_int_cell, pt_int_lbl) = slider_editor_cell(pt_int_sl.clone(), "6.0", 44.0);
        let pt_y_sl = compact_slider(0.5, 10.0, 5.0);
        let (pt_y_cell, pt_y_lbl) = slider_editor_cell(pt_y_sl.clone(), "5.0", 44.0);

        // UI RT Effects controls
        let uifx_modes_wrap = WrapPanel::new();
        let mut uifx_mode_buttons = Vec::new();
        for m in UiRayTracingEffectMode::ALL {
            let b = studio_button(m.title());
            b.set_margin(Thickness::new(0.0, 0.0, 3.0, 3.0));
            b.set_padding(Thickness::new(5.0, 2.0, 5.0, 2.0));
            b.set_font_size(10.0);
            uifx_modes_wrap.children().add(b.clone());
            uifx_mode_buttons.push((m, b));
        }
        let uifx_anim_cb = CheckBox::new();
        uifx_anim_cb.set_content(Some(boxed_text("Animate Backdrop")));
        uifx_anim_cb.set_is_checked(Some(true));
        let uifx_ior_sl = compact_slider(1.05, 2.40, ui_fx_params.ior as f64);
        let (uifx_ior_cell, uifx_ior_lbl) = slider_editor_cell(
            uifx_ior_sl.clone(),
            &format!("{:.2}", ui_fx_params.ior),
            44.0,
        );
        let uifx_disp_sl = compact_slider(0.0, 1.0, ui_fx_params.dispersion as f64);
        let (uifx_disp_cell, uifx_disp_lbl) = slider_editor_cell(
            uifx_disp_sl.clone(),
            &format!("{:.2}", ui_fx_params.dispersion),
            44.0,
        );
        let uifx_rough_sl = compact_slider(0.0, 0.9, ui_fx_params.roughness as f64);
        let (uifx_rough_cell, uifx_rough_lbl) = slider_editor_cell(
            uifx_rough_sl.clone(),
            &format!("{:.2}", ui_fx_params.roughness),
            44.0,
        );
        let uifx_lz_sl = compact_slider(0.10, 0.90, ui_fx_params.light_height as f64);
        let (uifx_lz_cell, uifx_lz_lbl) = slider_editor_cell(
            uifx_lz_sl.clone(),
            &format!("{:.2}", ui_fx_params.light_height),
            44.0,
        );
        let uifx_lrad_sl = compact_slider(0.01, 0.25, ui_fx_params.light_radius as f64);
        let (uifx_lrad_cell, uifx_lrad_lbl) = slider_editor_cell(
            uifx_lrad_sl.clone(),
            &format!("{:.2}", ui_fx_params.light_radius),
            44.0,
        );
        let uifx_elev_sl = compact_slider(0.02, 0.30, ui_fx_params.elevation as f64);
        let (uifx_elev_cell, uifx_elev_lbl) = slider_editor_cell(
            uifx_elev_sl.clone(),
            &format!("{:.2}", ui_fx_params.elevation),
            44.0,
        );
        let uifx_bevel_sl = compact_slider(0.01, 0.16, ui_fx_params.bevel as f64);
        let (uifx_bevel_cell, uifx_bevel_lbl) = slider_editor_cell(
            uifx_bevel_sl.clone(),
            &format!("{:.2}", ui_fx_params.bevel),
            44.0,
        );
        let uifx_gi_sl = compact_slider(0.1, 2.5, ui_fx_params.gi_intensity as f64);
        let (uifx_gi_cell, uifx_gi_lbl) = slider_editor_cell(
            uifx_gi_sl.clone(),
            &format!("{:.2}", ui_fx_params.gi_intensity),
            44.0,
        );

        let attribute_editor_grid = build_property_tree_grid(
            "Attribute",
            "Control",
            vec![
                PropertyRow::section(
                    "SURFACE SHADER",
                    "PBR",
                    vec![
                        PropertyRow::item("Shader Type", None, mat_kind_wrap.upcast()),
                        PropertyRow::item("Base Swatch", None, mat_swatch.clone().upcast()),
                        PropertyRow::item("Color R", Some(STUDIO_AXIS_X), mat_r_cell),
                        PropertyRow::item("Color G", Some(STUDIO_AXIS_Y), mat_g_cell),
                        PropertyRow::item("Color B", Some(STUDIO_AXIS_Z), mat_b_cell),
                        PropertyRow::item("Roughness", None, mat_rough_cell),
                        PropertyRow::item("IOR", None, mat_ior_cell),
                        PropertyRow::item("Emission", None, mat_emissive_cell),
                        PropertyRow::item("Presets", None, mat_presets_wrap.upcast()),
                    ],
                ),
                PropertyRow::section(
                    "LIGHTING & SKY",
                    "Rig",
                    vec![
                        PropertyRow::item("Light Rigs", None, light_rigs_wrap.upcast()),
                        PropertyRow::item("Sun Elevation", None, sun_elev_cell),
                        PropertyRow::item("Sun Azimuth", None, sun_azim_cell),
                        PropertyRow::item("Sun Intensity", None, sun_int_cell),
                        PropertyRow::item("Sun Softness", None, sun_rad_cell),
                        PropertyRow::item("Sky Ambient", None, amb_int_cell),
                        PropertyRow::item("Key Light Int", None, pt_int_cell),
                        PropertyRow::item("Key Light Y", None, pt_y_cell),
                    ],
                ),
                PropertyRow::section(
                    "UI RT OPTICS",
                    "WGSL",
                    vec![
                        PropertyRow::item("Shader Mode", None, uifx_modes_wrap.upcast()),
                        PropertyRow::item("Animation", None, uifx_anim_cb.clone().upcast()),
                        PropertyRow::item("Glass IOR", None, uifx_ior_cell),
                        PropertyRow::item("Dispersion", None, uifx_disp_cell),
                        PropertyRow::item("Roughness", None, uifx_rough_cell),
                        PropertyRow::item("Light Height", None, uifx_lz_cell),
                        PropertyRow::item("Light Radius", None, uifx_lrad_cell),
                        PropertyRow::item("Elevation", None, uifx_elev_cell),
                        PropertyRow::item("Bevel Width", None, uifx_bevel_cell),
                        PropertyRow::item("Neon GI", None, uifx_gi_cell),
                    ],
                ),
            ],
            true,
        );

        // =====================================================================
        // 6. RIGHT DOCK — RENDER SETTINGS (TreeDataGrid Property Panel)
        // =====================================================================
        let tier_wrap = WrapPanel::new();
        let mut tier_buttons = Vec::new();
        for (pref, lbl) in [
            (RayTracingBackendPreference::Auto, "Auto"),
            (RayTracingBackendPreference::HardwarePipeline, "HW Pipe"),
            (RayTracingBackendPreference::HardwareRayQuery, "RayQuery"),
            (RayTracingBackendPreference::ComputeBvh, "Compute"),
            (RayTracingBackendPreference::CpuReference, "CPU"),
        ] {
            let b = studio_button(lbl);
            b.set_margin(Thickness::new(0.0, 0.0, 3.0, 3.0));
            b.set_padding(Thickness::new(5.0, 2.0, 5.0, 2.0));
            b.set_font_size(10.0);
            tier_wrap.children().add(b.clone());
            tier_buttons.push((pref, b));
        }

        let res_wrap = WrapPanel::new();
        let mut res_buttons = Vec::new();
        for (w, h) in [(480, 300), (640, 400), (800, 500), (1024, 640), (1280, 720)] {
            let b = studio_button(&format!("{w}×{h}"));
            b.set_margin(Thickness::new(0.0, 0.0, 3.0, 3.0));
            b.set_padding(Thickness::new(5.0, 2.0, 5.0, 2.0));
            b.set_font_size(10.0);
            res_wrap.children().add(b.clone());
            res_buttons.push((w, h, b));
        }

        let tone_wrap = WrapPanel::new();
        let mut tone_buttons = Vec::new();
        for (tm, lbl) in [
            (RayTracingToneMapping::AcesFilmic, "ACES"),
            (RayTracingToneMapping::Reinhard, "Reinhard"),
            (RayTracingToneMapping::Linear, "Linear"),
        ] {
            let b = studio_button(lbl);
            b.set_margin(Thickness::new(0.0, 0.0, 3.0, 3.0));
            b.set_padding(Thickness::new(6.0, 2.0, 6.0, 2.0));
            b.set_font_size(10.5);
            tone_wrap.children().add(b.clone());
            tone_buttons.push((tm, b));
        }

        let bounces_sl = compact_slider(1.0, 16.0, config.max_bounces as f64);
        let (bounces_cell, bounces_lbl) =
            slider_editor_cell(bounces_sl.clone(), &format!("{}", config.max_bounces), 42.0);
        let spp_sl = compact_slider(1.0, 8.0, config.samples_per_frame as f64);
        let (spp_cell, spp_lbl) = slider_editor_cell(
            spp_sl.clone(),
            &format!("{}", config.samples_per_frame),
            42.0,
        );
        let target_spp_sl = compact_slider(16.0, 1024.0, config.target_spp as f64);
        let (target_spp_cell, target_spp_lbl) = slider_editor_cell(
            target_spp_sl.clone(),
            &format!("{}", config.target_spp),
            42.0,
        );
        let ipr_scale_sl = compact_slider(0.25, 1.0, config.interactive_scale as f64);
        let (ipr_scale_cell, ipr_scale_lbl) = slider_editor_cell(
            ipr_scale_sl.clone(),
            &format!("{:.0}%", config.interactive_scale * 100.0),
            42.0,
        );
        let exposure_sl = compact_slider(0.3, 4.0, config.exposure as f64);
        let (exposure_cell, exposure_lbl) = slider_editor_cell(
            exposure_sl.clone(),
            &format!("{:.2}", config.exposure),
            42.0,
        );
        let fov_sl = compact_slider(18.0, 95.0, 44.0);
        let (fov_cell, fov_lbl) = slider_editor_cell(fov_sl.clone(), "44°", 42.0);
        let aperture_sl = compact_slider(0.0, 0.25, 0.0);
        let (aperture_cell, aperture_lbl) = slider_editor_cell(aperture_sl.clone(), "0.000", 42.0);
        let focus_sl = compact_slider(0.8, 20.0, 6.2);
        let (focus_cell, focus_lbl) = slider_editor_cell(focus_sl.clone(), "6.2", 42.0);

        let accum_cb = CheckBox::new();
        accum_cb.set_content(Some(boxed_text("Progressive Accum")));
        accum_cb.set_is_checked(Some(config.enable_accumulation));
        let shadows_cb = CheckBox::new();
        shadows_cb.set_content(Some(boxed_text("Soft Shadows")));
        shadows_cb.set_is_checked(Some(config.enable_shadows));
        let reflections_cb = CheckBox::new();
        reflections_cb.set_content(Some(boxed_text("Reflections / Refract")));
        reflections_cb.set_is_checked(Some(config.enable_reflections));
        let ao_cb = CheckBox::new();
        ao_cb.set_content(Some(boxed_text("Ambient Occlusion / GI")));
        ao_cb.set_is_checked(Some(config.enable_ambient_occlusion));

        let caps_text = wrapped_label(
            &initial_caps,
            10.0,
            FontWeight::Normal,
            STUDIO_TEXT_SECONDARY,
        );
        let caps_card = studio_frame_layout("PROGPU 3-WAY PARITY", &caps_text);

        let render_settings_grid = build_property_tree_grid(
            "Setting",
            "Value",
            vec![
                PropertyRow::section(
                    "PROGPU ENGINE",
                    "wgpu 31",
                    vec![
                        PropertyRow::item("RT Tier", None, tier_wrap.upcast()),
                        PropertyRow::item("Resolution", None, res_wrap.upcast()),
                        PropertyRow::item("Max Bounces", None, bounces_cell),
                        PropertyRow::item("SPP / Frame", None, spp_cell),
                        PropertyRow::item("Target SPP", None, target_spp_cell),
                        PropertyRow::item("IPR Scale", None, ipr_scale_cell),
                    ],
                ),
                PropertyRow::section(
                    "COLOR & CAMERA",
                    "Lens",
                    vec![
                        PropertyRow::item("Exposure", None, exposure_cell),
                        PropertyRow::item("Tone Map", None, tone_wrap.upcast()),
                        PropertyRow::item("Camera FOV", None, fov_cell),
                        PropertyRow::item("DoF Aperture", None, aperture_cell),
                        PropertyRow::item("Focus Dist", None, focus_cell),
                    ],
                ),
                PropertyRow::section(
                    "RAY FEATURES",
                    "Flags",
                    vec![
                        PropertyRow::item("Accumulation", None, accum_cb.clone().upcast()),
                        PropertyRow::item("Shadows", None, shadows_cb.clone().upcast()),
                        PropertyRow::item("Specular", None, reflections_cb.clone().upcast()),
                        PropertyRow::item("Global Illum", None, ao_cb.clone().upcast()),
                    ],
                ),
            ],
            true,
        );

        let render_settings_pane = Grid::new();
        render_settings_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::star()));
        render_settings_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        Grid::set_row(&render_settings_grid, 0);
        Grid::set_row(&caps_card, 1);
        caps_card.set_margin(Thickness::new(4.0, 4.0, 4.0, 4.0));
        render_settings_pane.children().add(render_settings_grid);
        render_settings_pane.children().add(caps_card);

        // =====================================================================
        // 7. FERRODOCK WORKSPACE (DockControl hosting all 7 dockable Studio panes)
        // =====================================================================
        let mut dock_views: HashMap<String, Ref<Control>> = HashMap::new();
        dock_views.insert(DOCK_ID_OUTLINER.to_owned(), outliner.root().upcast());
        dock_views.insert(
            DOCK_ID_CONTENT_BROWSER.to_owned(),
            content_browser_scroll.upcast(),
        );
        dock_views.insert(DOCK_ID_VIEWPORT_3D.to_owned(), viewport_3d_pane.upcast());
        dock_views.insert(
            DOCK_ID_VIEWPORT_UIFX.to_owned(),
            viewport_uifx_pane.upcast(),
        );
        dock_views.insert(DOCK_ID_CHANNEL_BOX.to_owned(), channel_box_pane.upcast());
        dock_views.insert(
            DOCK_ID_ATTRIBUTE_EDITOR.to_owned(),
            attribute_editor_grid.upcast(),
        );
        dock_views.insert(
            DOCK_ID_RENDER_SETTINGS.to_owned(),
            render_settings_pane.upcast(),
        );
        let dock = StudioDockWorkspace::new(dock_views);

        // =====================================================================
        // 8. LEFT TOOL BOX (36px vertical rail: Q/W/E/R + Layout Switchers)
        // =====================================================================
        let toolbox_stack = StackPanel::new();
        toolbox_stack.set_spacing(4.0);
        toolbox_stack.set_horizontal_alignment(HorizontalAlignment::Center);

        let mut toolbox_buttons = Vec::new();
        for (tool, glyph) in [
            (TransformTool::Select, "Q"),
            (TransformTool::Translate, "W"),
            (TransformTool::Rotate, "E"),
            (TransformTool::Scale, "R"),
        ] {
            let b = toolbox_button(glyph);
            toolbox_stack.children().add(b.clone());
            toolbox_buttons.push((tool, b));
        }
        toolbox_stack.children().add(h_divider());

        let tb_ws_classic = toolbox_button("3D");
        let tb_ws_render = toolbox_button("RT");
        let tb_ws_uifx = toolbox_button("FX");
        let tb_frame_btn = toolbox_button("F");
        let tb_fit_btn = toolbox_button("A");
        for b in [
            tb_ws_classic.clone(),
            tb_ws_render.clone(),
            tb_ws_uifx.clone(),
            tb_frame_btn.clone(),
            tb_fit_btn.clone(),
        ] {
            toolbox_stack.children().add(b);
        }

        let left_toolbox = Border::new();
        left_toolbox.set_width(38.0);
        left_toolbox.set_background(Some(brush(STUDIO_CHROME_BG)));
        left_toolbox.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        left_toolbox.set_border_thickness(Thickness::new(0.0, 0.0, 1.0, 0.0));
        left_toolbox.set_padding(Thickness::new(3.0, 6.0, 3.0, 6.0));
        left_toolbox.set_child(Some(toolbox_stack.upcast::<Control>()));

        let workspace_grid = Grid::new();
        workspace_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));
        workspace_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::star()));
        Grid::set_column(&left_toolbox, 0);
        Grid::set_column(&dock.dock_control, 1);
        workspace_grid.children().add(left_toolbox);
        workspace_grid.children().add(dock.dock_control.clone());

        // =====================================================================
        // 9. BOTTOM TIME SLIDER + SCRIPT COMMAND LINE + HELP / STATUS LINE
        // =====================================================================
        let time_grid = Grid::new();
        time_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));
        time_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::star()));
        time_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));

        let time_left = h_strip(4.0);
        let (frame_well, timeline_frame_lbl) = numeric_well("1.00", 48.0);
        time_left.children().add(label(
            "Frame",
            10.5,
            FontWeight::SemiBold,
            STUDIO_TEXT_SECONDARY,
        ));
        time_left.children().add(frame_well);
        time_left
            .children()
            .add(mono_label("1..120", 10.0, STUDIO_TEXT_MUTED));
        Grid::set_column(&time_left, 0);
        time_grid.children().add(time_left);

        let timeline_slider = compact_slider(1.0, 120.0, 1.0);
        timeline_slider.set_margin(Thickness::new(8.0, 0.0, 8.0, 0.0));
        Grid::set_column(&timeline_slider, 1);
        time_grid.children().add(timeline_slider.clone());

        let time_right = h_strip(3.0);
        let timeline_rewind_btn = studio_button("|◀");
        let timeline_prev_btn = studio_button("◀");
        let timeline_play_btn = studio_button("▶ Play");
        let timeline_next_btn = studio_button("▶|");
        for b in [
            timeline_rewind_btn.clone(),
            timeline_prev_btn.clone(),
            timeline_play_btn.clone(),
            timeline_next_btn.clone(),
        ] {
            b.set_padding(Thickness::new(6.0, 2.0, 6.0, 2.0));
            b.set_font_size(10.5);
            time_right.children().add(b);
        }
        time_right
            .children()
            .add(mono_label("24 fps", 10.5, STUDIO_TEXT_SECONDARY));
        Grid::set_column(&time_right, 2);
        time_grid.children().add(time_right);

        let time_slider_bar = Border::new();
        time_slider_bar.set_background(Some(brush(STUDIO_CHROME_BG)));
        time_slider_bar.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        time_slider_bar.set_border_thickness(Thickness::new(0.0, 1.0, 0.0, 1.0));
        time_slider_bar.set_padding(Thickness::new(8.0, 3.0, 8.0, 3.0));
        time_slider_bar.set_child(Some(time_grid.upcast::<Control>()));

        // Script Command Line
        let cmd_grid = Grid::new();
        cmd_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));
        cmd_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::new(
                2.0,
                ferroui_controls::GridUnitType::Star,
            )));
        cmd_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));
        cmd_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::new(
                1.6,
                ferroui_controls::GridUnitType::Star,
            )));

        let cmd_badge = Border::new();
        cmd_badge.set_background(Some(brush(STUDIO_PANEL_ALT)));
        cmd_badge.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        cmd_badge.set_border_thickness(Thickness::uniform(1.0));
        cmd_badge.set_padding(Thickness::new(6.0, 2.0, 6.0, 2.0));
        cmd_badge.set_margin(Thickness::new(0.0, 0.0, 6.0, 0.0));
        cmd_badge.set_child(Some(
            label("CMD", 10.0, FontWeight::Bold, STUDIO_TEXT_BRIGHT).upcast::<Control>(),
        ));
        Grid::set_column(&cmd_badge, 0);
        cmd_grid.children().add(cmd_badge);

        let cmd_input = TextBox::new();
        cmd_input.set_placeholder_text(Some(
            "Type scene command (e.g. polyTorus; move 0 2 0; subdiv; help)...",
        ));
        cmd_input.set_font_size(11.0);
        cmd_input.set_padding(Thickness::new(6.0, 2.0, 6.0, 2.0));
        cmd_input.set_background(Some(brush(STUDIO_INPUT_BG)));
        cmd_input.set_foreground(Some(brush(STUDIO_TEXT_BRIGHT)));
        cmd_input.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        Grid::set_column(&cmd_input, 1);
        cmd_grid.children().add(cmd_input.clone());

        let cmd_run_btn = studio_button("Run");
        cmd_run_btn.set_margin(Thickness::new(4.0, 0.0, 6.0, 0.0));
        cmd_run_btn.set_padding(Thickness::new(8.0, 2.0, 8.0, 2.0));
        Grid::set_column(&cmd_run_btn, 2);
        cmd_grid.children().add(cmd_run_btn.clone());

        let cmd_result_lbl = mono_label(
            "// Ready — ProGPU wgpu 31 Ray Tracing Workstation",
            10.5,
            STUDIO_TEXT_SECONDARY,
        );
        let cmd_result_well = Border::new();
        cmd_result_well.set_background(Some(brush(STUDIO_INPUT_BG)));
        cmd_result_well.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        cmd_result_well.set_border_thickness(Thickness::uniform(1.0));
        cmd_result_well.set_padding(Thickness::new(6.0, 2.0, 6.0, 2.0));
        cmd_result_well.set_child(Some(cmd_result_lbl.clone().upcast::<Control>()));
        Grid::set_column(&cmd_result_well, 3);
        cmd_grid.children().add(cmd_result_well);

        let cmd_bar = Border::new();
        cmd_bar.set_background(Some(brush(STUDIO_CHROME_DIM)));
        cmd_bar.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        cmd_bar.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        cmd_bar.set_padding(Thickness::new(8.0, 3.0, 8.0, 3.0));
        cmd_bar.set_child(Some(cmd_grid.upcast::<Control>()));

        // Help / Telemetry Status Line
        let status_grid = Grid::new();
        status_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));
        status_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::star()));
        status_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));
        status_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));

        let status_left = h_strip(6.0);
        let tier_badge_text = label(
            initial_tier.display_name(),
            10.0,
            FontWeight::SemiBold,
            STUDIO_TEXT_BRIGHT,
        );
        let tier_badge = Border::new();
        tier_badge.set_background(Some(brush(tier_badge_color(initial_tier))));
        tier_badge.set_corner_radius(CornerRadius::uniform(2.0));
        tier_badge.set_padding(Thickness::new(6.0, 1.0, 6.0, 1.0));
        tier_badge.set_child(Some(tier_badge_text.clone().upcast::<Control>()));
        status_left.children().add(tier_badge.clone());
        let telemetry_text = mono_label("Initializing ProGPU...", 10.5, STUDIO_TEXT_PRIMARY);
        status_left.children().add(telemetry_text.clone());
        Grid::set_column(&status_left, 0);
        status_grid.children().add(status_left);

        let status_selected_text = mono_label("Selected: None", 10.5, STUDIO_TEXT_BRIGHT);
        status_selected_text.set_margin(Thickness::new(12.0, 0.0, 8.0, 0.0));
        Grid::set_column(&status_selected_text, 1);
        status_grid.children().add(status_selected_text.clone());

        let status_camera_text =
            mono_label("Yaw 0° · Pitch 10° · D 6.2", 10.5, STUDIO_TEXT_SECONDARY);
        status_camera_text.set_margin(Thickness::new(8.0, 0.0, 10.0, 0.0));
        Grid::set_column(&status_camera_text, 2);
        status_grid.children().add(status_camera_text.clone());

        let status_adapter_text = mono_label(&initial_adapter, 10.5, STUDIO_TEXT_MUTED);
        Grid::set_column(&status_adapter_text, 3);
        status_grid.children().add(status_adapter_text.clone());

        let status_bar = Border::new();
        status_bar.set_background(Some(brush(STUDIO_CHROME_BG)));
        status_bar.set_padding(Thickness::new(8.0, 3.0, 8.0, 3.0));
        status_bar.set_child(Some(status_grid.upcast::<Control>()));

        // =====================================================================
        // ROOT SHELL GRID (Ribbon -> [Tool Box | FerroDock] -> Time -> CMD -> Status)
        // =====================================================================
        let root_grid = Grid::new();
        for h in [
            GridLength::auto(),
            GridLength::star(),
            GridLength::auto(),
            GridLength::auto(),
            GridLength::auto(),
        ] {
            root_grid
                .row_definitions()
                .add(RowDefinition::with_height(h));
        }

        let ribbon_host = Border::new();
        ribbon_host.set_background(Some(brush(STUDIO_CHROME_BG)));
        ribbon_host.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        ribbon_host.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        ribbon_host.set_child(Some(ribbon_bar.ribbon.clone().upcast::<Control>()));

        Grid::set_row(&ribbon_host, 0);
        Grid::set_row(&workspace_grid, 1);
        Grid::set_row(&time_slider_bar, 2);
        Grid::set_row(&cmd_bar, 3);
        Grid::set_row(&status_bar, 4);
        root_grid.children().add(ribbon_host);
        root_grid.children().add(workspace_grid);
        root_grid.children().add(time_slider_bar);
        root_grid.children().add(cmd_bar);
        root_grid.children().add(status_bar);

        let root = Border::new();
        root.set_background(Some(brush(STUDIO_CHROME_BG)));
        root.set_child(Some(root_grid.upcast::<Control>()));

        let studio = Rc::new(Self {
            root,
            state,
            presenter_3d: RefCell::new(ViewportPresenter::new()),
            presenter_uifx: RefCell::new(ViewportPresenter::new()),
            ribbon_bar,
            dock,
            outliner,
            viewport_3d_stage,
            viewport_3d_image,
            viewport_uifx_stage,
            viewport_uifx_image,
            vp_hud_top_text,
            vp_hud_cam_text,
            quality_buttons,
            vp_ipr_btn,
            vp_turntable_btn,
            toolbox_buttons,
            scene_browser_buttons,
            cb_node_header,
            cb_visible_cb,
            cb_smooth_cb,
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
            uifx_mode_buttons,
            uifx_anim_cb,
            uifx_ior_lbl,
            uifx_disp_lbl,
            uifx_rough_lbl,
            uifx_lz_lbl,
            uifx_lrad_lbl,
            uifx_elev_lbl,
            uifx_bevel_lbl,
            uifx_gi_lbl,
            tier_buttons,
            res_buttons,
            tone_buttons,
            bounces_lbl,
            bounces_sl,
            spp_lbl,
            spp_sl,
            target_spp_lbl,
            target_spp_sl,
            exposure_lbl,
            exposure_sl,
            fov_lbl,
            fov_sl,
            aperture_lbl,
            aperture_sl,
            focus_lbl,
            focus_sl,
            ipr_scale_lbl,
            ipr_scale_sl,
            accum_cb,
            shadows_cb,
            reflections_cb,
            ao_cb,
            caps_text,
            timeline_slider,
            timeline_frame_lbl,
            timeline_play_btn,
            cmd_input,
            cmd_result_lbl,
            tier_badge,
            tier_badge_text,
            telemetry_text,
            status_selected_text,
            status_camera_text,
            status_adapter_text,
            timer: RefCell::new(None),
            tick_guard: Cell::new(false),
            syncing_controls: Cell::new(false),
        });

        *studio_ref.borrow_mut() = Rc::downgrade(&studio);

        // Wire all interactive widgets, Studio Tool Box, Viewport pointer/keyboard handlers,
        // Time Slider, Script Command Line, and TreeDataGrid property editors.
        studio.wire_all_controls(
            vp_reset_cam_btn,
            cb_reset_btn,
            cb_drop_btn,
            cb_dup_btn,
            cb_del_btn,
            mat_preset_buttons,
            light_rig_buttons,
            tb_ws_classic,
            tb_ws_render,
            tb_ws_uifx,
            tb_frame_btn,
            tb_fit_btn,
            timeline_rewind_btn,
            timeline_prev_btn,
            timeline_next_btn,
            cmd_run_btn,
            uifx_ior_sl,
            uifx_disp_sl,
            uifx_rough_sl,
            uifx_lz_sl,
            uifx_lrad_sl,
            uifx_elev_sl,
            uifx_bevel_sl,
            uifx_gi_sl,
        );

        studio.rebuild_outliner();
        studio.sync_inspector_from_document();
        studio.refresh_chrome_states();
        studio.render_one_step(false);
        studio.start_render_loop();

        studio
    }

    pub fn root(&self) -> Ref<Border> {
        self.root.clone()
    }

    /// Dispatch a command originating from `FerroRibbon` (File menu, QAT, or any Shelf tab).
    fn handle_ribbon_command(self: &Rc<Self>, cmd: StudioRibbonCommand) {
        match cmd {
            StudioRibbonCommand::SelectTool(tool) => {
                self.state.borrow_mut().active_tool = tool;
                self.refresh_chrome_states();
            }
            StudioRibbonCommand::ResetTransform => {
                {
                    let mut st = self.state.borrow_mut();
                    st.engine.document.push_undo();
                    if let Some(n) = st.engine.document.selected_node_mut() {
                        n.transform = ferroui_rt_core::Transform3D::default();
                    }
                    st.engine.sync_full_scene();
                }
                self.sync_inspector_from_document();
                self.render_one_step(false);
            }
            StudioRibbonCommand::AddPrimitive(spec) => {
                let id = {
                    let mut st = self.state.borrow_mut();
                    let id = st
                        .engine
                        .document
                        .add_primitive(spec, MaterialPreset::StudioClay);
                    st.engine.sync_full_scene();
                    id
                };
                self.cmd_result_lbl.set_text(Some(&format!(
                    "// Result: Created {} #{id}",
                    spec.kind_name()
                )));
                self.dock.focus_document(DOCK_ID_VIEWPORT_3D);
                self.rebuild_outliner();
                self.sync_inspector_from_document();
                self.render_one_step(false);
            }
            StudioRibbonCommand::AddLight => {
                let id = {
                    let mut st = self.state.borrow_mut();
                    let id = st.engine.document.add_light();
                    st.engine.sync_lookdev();
                    id
                };
                self.cmd_result_lbl
                    .set_text(Some(&format!("// Result: Created pointLight{id}")));
                self.rebuild_outliner();
                self.sync_inspector_from_document();
                self.render_one_step(false);
            }
            StudioRibbonCommand::Subdivide => {
                {
                    let mut st = self.state.borrow_mut();
                    st.engine.document.push_undo();
                    if let Some(n) = st.engine.document.selected_node_mut() {
                        n.modifiers.subdivisions = (n.modifiers.subdivisions + 1).min(2);
                    }
                    st.engine.sync_full_scene();
                }
                self.rebuild_outliner();
                self.sync_inspector_from_document();
                self.render_one_step(false);
            }
            StudioRibbonCommand::DropToGround => {
                {
                    let mut st = self.state.borrow_mut();
                    st.engine.document.drop_selected_to_ground();
                    st.engine.sync_full_scene();
                }
                self.sync_inspector_from_document();
                self.render_one_step(false);
            }
            StudioRibbonCommand::Duplicate => {
                {
                    let mut st = self.state.borrow_mut();
                    if st.engine.document.duplicate_selected().is_some() {
                        st.engine.sync_full_scene();
                    }
                }
                self.rebuild_outliner();
                self.sync_inspector_from_document();
                self.render_one_step(false);
            }
            StudioRibbonCommand::Delete => {
                {
                    let mut st = self.state.borrow_mut();
                    if st.engine.document.delete_selected() {
                        st.engine.sync_full_scene();
                    }
                }
                self.rebuild_outliner();
                self.sync_inspector_from_document();
                self.render_one_step(false);
            }
            StudioRibbonCommand::Undo => {
                let changed = {
                    let mut st = self.state.borrow_mut();
                    if st.engine.document.undo() {
                        st.engine.sync_full_scene();
                        true
                    } else {
                        false
                    }
                };
                if changed {
                    self.rebuild_outliner();
                    self.sync_inspector_from_document();
                    self.render_one_step(false);
                }
            }
            StudioRibbonCommand::Redo => {
                let changed = {
                    let mut st = self.state.borrow_mut();
                    if st.engine.document.redo() {
                        st.engine.sync_full_scene();
                        true
                    } else {
                        false
                    }
                };
                if changed {
                    self.rebuild_outliner();
                    self.sync_inspector_from_document();
                    self.render_one_step(false);
                }
            }
            StudioRibbonCommand::ApplyCameraView(view) => self.apply_camera_preset(view),
            StudioRibbonCommand::FrameSelected => {
                {
                    let mut st = self.state.borrow_mut();
                    let (c, r) = st
                        .engine
                        .document
                        .selected_node()
                        .map(|n| n.world_bounding_sphere())
                        .unwrap_or_else(|| st.engine.document.scene_bounding_sphere());
                    st.engine.camera.frame_sphere(c, r);
                    st.engine.sync_camera();
                }
                self.refresh_status_bar();
                self.render_one_step(false);
            }
            StudioRibbonCommand::FrameAll => {
                {
                    let mut st = self.state.borrow_mut();
                    let (c, r) = st.engine.document.scene_bounding_sphere();
                    st.engine.camera.frame_sphere(c, r);
                    st.engine.sync_camera();
                }
                self.refresh_status_bar();
                self.render_one_step(false);
            }
            StudioRibbonCommand::ResetCamera => {
                {
                    let mut st = self.state.borrow_mut();
                    st.engine.camera = st.engine.document.default_camera;
                    st.engine.sync_camera();
                }
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::ApplyMaterial(preset) => {
                {
                    let mut st = self.state.borrow_mut();
                    st.engine.document.push_undo();
                    if let Some(n) = st.engine.document.selected_node_mut() {
                        n.material = preset.material();
                    }
                    st.engine.sync_lookdev();
                }
                self.sync_inspector_from_document();
                self.render_one_step(false);
            }
            StudioRibbonCommand::ApplyLighting(rig) => {
                {
                    let mut st = self.state.borrow_mut();
                    st.engine.document.sky = rig.sky_rig();
                    st.engine.sync_lookdev();
                }
                self.sync_inspector_from_document();
                self.render_one_step(false);
            }
            StudioRibbonCommand::SetTier(pref) => {
                {
                    let mut st = self.state.borrow_mut();
                    if st.engine.supports_preference(pref) {
                        st.config.backend_preference = pref;
                        st.engine.reset_accumulation();
                    }
                }
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::SetResolution(w, h) => {
                {
                    let mut st = self.state.borrow_mut();
                    st.config.width = w;
                    st.config.height = h;
                    st.engine.reset_accumulation();
                }
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::SetToneMapping(tm) => {
                {
                    let mut st = self.state.borrow_mut();
                    st.config.tone_mapping = tm;
                }
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::ToggleFastIpr => {
                {
                    let mut st = self.state.borrow_mut();
                    st.config.interactive_ipr_scaling = !st.config.interactive_ipr_scaling;
                }
                self.refresh_chrome_states();
            }
            StudioRibbonCommand::ToggleTurntable => {
                {
                    let mut st = self.state.borrow_mut();
                    st.auto_orbit = !st.auto_orbit;
                }
                self.refresh_chrome_states();
            }
            StudioRibbonCommand::ToggleRealtimePlay => {
                {
                    let mut st = self.state.borrow_mut();
                    st.realtime_playing = !st.realtime_playing;
                    if st.realtime_playing {
                        st.paused = false;
                    }
                }
                self.refresh_chrome_states();
            }
            StudioRibbonCommand::TogglePause => {
                {
                    let mut st = self.state.borrow_mut();
                    st.paused = !st.paused;
                }
                self.refresh_chrome_states();
            }
            StudioRibbonCommand::ResetAccumulation => {
                self.state.borrow_mut().engine.reset_accumulation();
                self.render_one_step(false);
            }
            StudioRibbonCommand::LoadScene(preset) => {
                self.load_preset_scene(preset);
            }
            StudioRibbonCommand::SelectUiFxMode(mode) => {
                self.state.borrow_mut().ui_fx_params.mode = mode;
                self.dock.focus_document(DOCK_ID_VIEWPORT_UIFX);
                self.dock.focus_right_tab(DOCK_ID_ATTRIBUTE_EDITOR);
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::ApplyWorkspace(ws) => {
                self.dock.apply_workspace(ws);
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::TabSelected(tab_id) => {
                match tab_id.as_str() {
                    "ui_rt_effects" => {
                        self.dock.focus_document(DOCK_ID_VIEWPORT_UIFX);
                        self.dock.focus_right_tab(DOCK_ID_ATTRIBUTE_EDITOR);
                    }
                    "rendering" => {
                        self.dock.focus_document(DOCK_ID_VIEWPORT_3D);
                        self.dock.focus_right_tab(DOCK_ID_RENDER_SETTINGS);
                    }
                    "shading" => {
                        self.dock.focus_document(DOCK_ID_VIEWPORT_3D);
                        self.dock.focus_right_tab(DOCK_ID_ATTRIBUTE_EDITOR);
                    }
                    "realtime_rt" => {
                        self.dock.focus_document(DOCK_ID_VIEWPORT_3D);
                        self.dock.focus_left_tab(DOCK_ID_CONTENT_BROWSER);
                    }
                    _ => {
                        self.dock.focus_document(DOCK_ID_VIEWPORT_3D);
                    }
                }
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
        }
    }

    fn apply_camera_preset(&self, view: CameraPresetView) {
        {
            let mut st = self.state.borrow_mut();
            st.engine.camera.apply_view_preset(view);
            st.engine.sync_camera();
        }
        self.dock.focus_document(DOCK_ID_VIEWPORT_3D);
        self.refresh_chrome_states();
        self.render_one_step(false);
    }

    fn load_preset_scene(&self, preset: StudioPresetScene) {
        {
            let mut st = self.state.borrow_mut();
            st.engine.load_preset(preset);
            st.realtime_playing = preset == StudioPresetScene::RealtimeOrbitLights;
            st.timeline_frame = 1.0;
        }
        self.dock.focus_document(DOCK_ID_VIEWPORT_3D);
        self.cmd_result_lbl.set_text(Some(&format!(
            "// Result: Loaded scene '{}'",
            preset.title()
        )));
        self.rebuild_outliner();
        self.sync_inspector_from_document();
        self.refresh_chrome_states();
        self.render_one_step(false);
    }

    fn apply_display_quality(&self, q: StudioDisplayQuality) {
        {
            let mut st = self.state.borrow_mut();
            st.display_quality = q;
            match q {
                StudioDisplayQuality::Draft4 => {
                    st.config.max_bounces = 2;
                    st.config.enable_shadows = false;
                    st.config.enable_reflections = false;
                    st.config.enable_ambient_occlusion = false;
                }
                StudioDisplayQuality::Shaded5 => {
                    st.config.max_bounces = 4;
                    st.config.enable_shadows = true;
                    st.config.enable_reflections = false;
                    st.config.enable_ambient_occlusion = true;
                }
                StudioDisplayQuality::Pbr6 => {
                    st.config.max_bounces = 8;
                    st.config.enable_shadows = true;
                    st.config.enable_reflections = true;
                    st.config.enable_ambient_occlusion = true;
                }
                StudioDisplayQuality::FullGi7 => {
                    st.config.max_bounces = 14;
                    st.config.enable_shadows = true;
                    st.config.enable_reflections = true;
                    st.config.enable_ambient_occlusion = true;
                }
            }
            st.engine.reset_accumulation();
        }
        self.sync_inspector_from_document();
        self.refresh_chrome_states();
        self.render_one_step(false);
    }

    fn execute_script_from_input(&self) {
        let cmd_text = self.cmd_input.text().unwrap_or_default();
        if cmd_text.trim().is_empty() {
            return;
        }
        let outcome = {
            let mut st = self.state.borrow_mut();
            let res = st.engine.document.execute_script_command(&cmd_text);
            if res.is_ok() {
                st.engine.sync_full_scene();
            }
            res
        };
        match outcome {
            Ok(msg) => {
                self.cmd_result_lbl
                    .set_foreground(Some(brush(STUDIO_LIVE_GREEN)));
                self.cmd_result_lbl.set_text(Some(&msg));
                self.cmd_input.set_text(Some(""));
                self.rebuild_outliner();
                self.sync_inspector_from_document();
                self.render_one_step(false);
            }
            Err(err) => {
                self.cmd_result_lbl
                    .set_foreground(Some(brush(STUDIO_AXIS_X)));
                self.cmd_result_lbl.set_text(Some(&err));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn wire_all_controls(
        self: &Rc<Self>,
        vp_reset_cam_btn: Ref<Button>,
        cb_reset_btn: Ref<Button>,
        cb_drop_btn: Ref<Button>,
        cb_dup_btn: Ref<Button>,
        cb_del_btn: Ref<Button>,
        mat_preset_buttons: Vec<(MaterialPreset, Ref<Button>)>,
        light_rig_buttons: Vec<(LightingPreset, Ref<Button>)>,
        tb_ws_classic: Ref<Button>,
        tb_ws_render: Ref<Button>,
        tb_ws_uifx: Ref<Button>,
        tb_frame_btn: Ref<Button>,
        tb_fit_btn: Ref<Button>,
        timeline_rewind_btn: Ref<Button>,
        timeline_prev_btn: Ref<Button>,
        timeline_next_btn: Ref<Button>,
        cmd_run_btn: Ref<Button>,
        uifx_ior_sl: Ref<Slider>,
        uifx_disp_sl: Ref<Slider>,
        uifx_rough_sl: Ref<Slider>,
        uifx_lz_sl: Ref<Slider>,
        uifx_lrad_sl: Ref<Slider>,
        uifx_elev_sl: Ref<Slider>,
        uifx_bevel_sl: Ref<Slider>,
        uifx_gi_sl: Ref<Slider>,
    ) {
        // Outliner search filter live rebuild
        {
            let s = Rc::downgrade(self);
            self.outliner.filter_box().text_changed(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.rebuild_outliner();
                }
            });
        }

        // Left Studio Tool Box buttons
        for (tool, btn) in &self.toolbox_buttons {
            let s = Rc::downgrade(self);
            let t = *tool;
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::SelectTool(t));
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            tb_ws_classic.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::ApplyWorkspace(
                        StudioWorkspacePreset::Classic3D,
                    ));
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            tb_ws_render.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::ApplyWorkspace(
                        StudioWorkspacePreset::RenderingLookDev,
                    ));
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            tb_ws_uifx.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::ApplyWorkspace(
                        StudioWorkspacePreset::UiRayTracedEffects,
                    ));
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            tb_frame_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::FrameSelected);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            tb_fit_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::FrameAll);
                }
            });
        }

        // Content Browser scene cards
        for (preset, btn) in &self.scene_browser_buttons {
            let s = Rc::downgrade(self);
            let p = *preset;
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.load_preset_scene(p);
                }
            });
        }

        // Viewport Studio Panel Menu Bar buttons
        for (q, btn) in &self.quality_buttons {
            let s = Rc::downgrade(self);
            let qual = *q;
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.apply_display_quality(qual);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            self.vp_ipr_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::ToggleFastIpr);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            self.vp_turntable_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::ToggleTurntable);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            vp_reset_cam_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::ResetCamera);
                }
            });
        }

        // Channel Box top quick actions
        {
            let s = Rc::downgrade(self);
            cb_reset_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::ResetTransform);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            cb_drop_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::DropToGround);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            cb_dup_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::Duplicate);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            cb_del_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::Delete);
                }
            });
        }

        // Channel Box checkboxes
        {
            let s = Rc::downgrade(self);
            let cb = self.cb_visible_cb.clone();
            cb.click(move |_, _| {
                if let Some(studio) = s.upgrade()
                    && !studio.syncing_controls.get()
                {
                    let val = studio.cb_visible_cb.is_checked().unwrap_or(true);
                    {
                        let mut st = studio.state.borrow_mut();
                        if let Some(n) = st.engine.document.selected_node_mut() {
                            n.visible = val;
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
            let cb = self.cb_smooth_cb.clone();
            cb.click(move |_, _| {
                if let Some(studio) = s.upgrade()
                    && !studio.syncing_controls.get()
                {
                    let val = studio.cb_smooth_cb.is_checked().unwrap_or(true);
                    {
                        let mut st = studio.state.borrow_mut();
                        if let Some(n) = st.engine.document.selected_node_mut() {
                            n.modifiers.smooth_shading = val;
                        }
                        st.engine.sync_full_scene();
                    }
                    studio.render_one_step(false);
                }
            });
        }

        // Helper macro for Channel Box sliders (interactive Fast-IPR while dragging!)
        macro_rules! wire_cb_slider {
            ($slider:expr, $lbl:expr, $fmt:expr, $apply:expr) => {{
                let s = Rc::downgrade(self);
                let sl = $slider.clone();
                let lb = $lbl.clone();
                sl.value_changed(move |_, e| {
                    if let Some(studio) = s.upgrade()
                        && !studio.syncing_controls.get()
                    {
                        let v = e.new_value() as f32;
                        lb.set_text(Some(&($fmt)(v)));
                        {
                            let mut st = studio.state.borrow_mut();
                            if let Some(n) = st.engine.document.selected_node_mut() {
                                ($apply)(n, v);
                            }
                            st.engine.sync_full_scene();
                            st.interactive_cooldown = 3;
                        }
                        studio.refresh_status_bar();
                        studio.render_one_step(true);
                    }
                });
            }};
        }

        wire_cb_slider!(
            self.pos_x_sl,
            self.pos_x_lbl,
            |v: f32| format!("{v:+.2}"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.transform.translation[0] = v
        );
        wire_cb_slider!(
            self.pos_y_sl,
            self.pos_y_lbl,
            |v: f32| format!("{v:+.2}"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.transform.translation[1] = v
        );
        wire_cb_slider!(
            self.pos_z_sl,
            self.pos_z_lbl,
            |v: f32| format!("{v:+.2}"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.transform.translation[2] = v
        );
        wire_cb_slider!(
            self.rot_x_sl,
            self.rot_x_lbl,
            |v: f32| format!("{v:+.0}°"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.transform.rotation_deg[0] = v
        );
        wire_cb_slider!(
            self.rot_y_sl,
            self.rot_y_lbl,
            |v: f32| format!("{v:+.0}°"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.transform.rotation_deg[1] = v
        );
        wire_cb_slider!(
            self.rot_z_sl,
            self.rot_z_lbl,
            |v: f32| format!("{v:+.0}°"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.transform.rotation_deg[2] = v
        );
        wire_cb_slider!(
            self.scale_sl,
            self.scale_lbl,
            |v: f32| format!("{v:.2}"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.transform.scale = [v, v, v]
        );
        wire_cb_slider!(
            self.subdiv_sl,
            self.subdiv_lbl,
            |v: f32| format!("{}", v.round() as u8),
            |n: &mut ferroui_rt_core::SceneNode, v: f32| n.modifiers.subdivisions = v.round() as u8
        );
        wire_cb_slider!(
            self.twist_sl,
            self.twist_lbl,
            |v: f32| format!("{v:+.0}°"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.modifiers.twist_deg = v
        );
        wire_cb_slider!(
            self.taper_sl,
            self.taper_lbl,
            |v: f32| format!("{v:+.2}"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.modifiers.taper = v
        );
        wire_cb_slider!(
            self.extrude_sl,
            self.extrude_lbl,
            |v: f32| format!("{v:.2}"),
            |n: &mut ferroui_rt_core::SceneNode, v| n.modifiers.extrude_y = v
        );

        // Attribute Editor: Material Kind + Presets + Sliders
        for (kind, btn) in &self.mat_kind_buttons {
            let s = Rc::downgrade(self);
            let k = *kind;
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    {
                        let mut st = studio.state.borrow_mut();
                        if let Some(n) = st.engine.document.selected_node_mut() {
                            n.material = k.convert(&n.material);
                        }
                        st.engine.sync_lookdev();
                    }
                    studio.sync_inspector_from_document();
                    studio.render_one_step(false);
                }
            });
        }
        for (preset, btn) in mat_preset_buttons {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::ApplyMaterial(preset));
                }
            });
        }

        macro_rules! wire_mat_slider {
            ($slider:expr, $lbl:expr, $fmt:expr, $apply:expr) => {{
                let s = Rc::downgrade(self);
                let sl = $slider.clone();
                let lb = $lbl.clone();
                sl.value_changed(move |_, e| {
                    if let Some(studio) = s.upgrade()
                        && !studio.syncing_controls.get()
                    {
                        let v = e.new_value() as f32;
                        lb.set_text(Some(&($fmt)(v)));
                        let new_rgb = {
                            let mut st = studio.state.borrow_mut();
                            let mut rgb = [0.8, 0.8, 0.8];
                            if let Some(n) = st.engine.document.selected_node_mut() {
                                ($apply)(&mut n.material, v);
                                rgb = material_albedo(&n.material);
                            }
                            st.engine.sync_lookdev();
                            st.interactive_cooldown = 2;
                            rgb
                        };
                        studio.mat_swatch.set_background(Some(brush(Color::from_rgb(
                            (new_rgb[0].clamp(0.0, 1.0) * 255.0) as u8,
                            (new_rgb[1].clamp(0.0, 1.0) * 255.0) as u8,
                            (new_rgb[2].clamp(0.0, 1.0) * 255.0) as u8,
                        ))));
                        studio.render_one_step(true);
                    }
                });
            }};
        }

        wire_mat_slider!(
            self.mat_r_sl,
            self.mat_r_lbl,
            |v: f32| format!("{v:.2}"),
            |m: &mut progpu::ray_tracing::RayTracingMaterial, v| {
                let mut rgb = material_albedo(m);
                rgb[0] = v;
                set_material_albedo(m, rgb);
            }
        );
        wire_mat_slider!(
            self.mat_g_sl,
            self.mat_g_lbl,
            |v: f32| format!("{v:.2}"),
            |m: &mut progpu::ray_tracing::RayTracingMaterial, v| {
                let mut rgb = material_albedo(m);
                rgb[1] = v;
                set_material_albedo(m, rgb);
            }
        );
        wire_mat_slider!(
            self.mat_b_sl,
            self.mat_b_lbl,
            |v: f32| format!("{v:.2}"),
            |m: &mut progpu::ray_tracing::RayTracingMaterial, v| {
                let mut rgb = material_albedo(m);
                rgb[2] = v;
                set_material_albedo(m, rgb);
            }
        );
        wire_mat_slider!(
            self.mat_rough_sl,
            self.mat_rough_lbl,
            |v: f32| format!("{v:.2}"),
            |m: &mut progpu::ray_tracing::RayTracingMaterial, v| set_material_roughness(m, v)
        );
        wire_mat_slider!(
            self.mat_ior_sl,
            self.mat_ior_lbl,
            |v: f32| format!("{v:.2}"),
            |m: &mut progpu::ray_tracing::RayTracingMaterial, v| set_material_ior(m, v)
        );
        wire_mat_slider!(
            self.mat_emissive_sl,
            self.mat_emissive_lbl,
            |v: f32| format!("{v:.1}"),
            |m: &mut progpu::ray_tracing::RayTracingMaterial, v| set_material_emissive_intensity(
                m, v
            )
        );

        // Lighting Rigs & Sliders
        for (rig, btn) in light_rig_buttons {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::ApplyLighting(rig));
                }
            });
        }

        macro_rules! wire_light_slider {
            ($slider:expr, $lbl:expr, $fmt:expr, $apply:expr) => {{
                let s = Rc::downgrade(self);
                let sl = $slider.clone();
                let lb = $lbl.clone();
                sl.value_changed(move |_, e| {
                    if let Some(studio) = s.upgrade()
                        && !studio.syncing_controls.get()
                    {
                        let v = e.new_value() as f32;
                        lb.set_text(Some(&($fmt)(v)));
                        {
                            let mut st = studio.state.borrow_mut();
                            ($apply)(&mut st.engine.document, v);
                            st.engine.sync_lookdev();
                            st.interactive_cooldown = 2;
                        }
                        studio.render_one_step(true);
                    }
                });
            }};
        }

        wire_light_slider!(
            self.sun_elev_sl,
            self.sun_elev_lbl,
            |v: f32| format!("{v:.0}°"),
            |d: &mut ferroui_rt_core::SceneDocument, v| d.sky.sun_elevation_deg = v
        );
        wire_light_slider!(
            self.sun_azim_sl,
            self.sun_azim_lbl,
            |v: f32| format!("{v:.0}°"),
            |d: &mut ferroui_rt_core::SceneDocument, v| d.sky.sun_azimuth_deg = v
        );
        wire_light_slider!(
            self.sun_int_sl,
            self.sun_int_lbl,
            |v: f32| format!("{v:.2}"),
            |d: &mut ferroui_rt_core::SceneDocument, v| d.sky.sun_intensity = v
        );
        wire_light_slider!(
            self.sun_rad_sl,
            self.sun_rad_lbl,
            |v: f32| format!("{v:.3}"),
            |d: &mut ferroui_rt_core::SceneDocument, v| d.sky.sun_angular_radius = v
        );
        wire_light_slider!(
            self.amb_int_sl,
            self.amb_int_lbl,
            |v: f32| format!("{v:.2}"),
            |d: &mut ferroui_rt_core::SceneDocument, v| d.sky.ambient_intensity = v
        );
        wire_light_slider!(
            self.pt_int_sl,
            self.pt_int_lbl,
            |v: f32| format!("{v:.1}"),
            |d: &mut ferroui_rt_core::SceneDocument, v| {
                if let Some(l) = d.lights.first_mut() {
                    l.light.intensity = v;
                }
            }
        );
        wire_light_slider!(
            self.pt_y_sl,
            self.pt_y_lbl,
            |v: f32| format!("{v:.1}"),
            |d: &mut ferroui_rt_core::SceneDocument, v| {
                if let Some(l) = d.lights.first_mut() {
                    l.light.position[1] = v;
                    l.base_y = v;
                }
            }
        );

        // UI RT Effects Mode Buttons + Optics Sliders
        for (m, btn) in &self.uifx_mode_buttons {
            let s = Rc::downgrade(self);
            let mode = *m;
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::SelectUiFxMode(mode));
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            let cb = self.uifx_anim_cb.clone();
            cb.click(move |_, _| {
                if let Some(studio) = s.upgrade()
                    && !studio.syncing_controls.get()
                {
                    let v = studio.uifx_anim_cb.is_checked().unwrap_or(true);
                    if let Ok(mut st) = studio.state.try_borrow_mut() {
                        st.ui_fx_params.animate_light = v;
                    }
                }
            });
        }
        macro_rules! wire_uifx_slider {
            ($slider:expr, $lbl:expr, $field:ident) => {{
                let s = Rc::downgrade(self);
                let sl = $slider.clone();
                let lb = $lbl.clone();
                sl.value_changed(move |_, e| {
                    if let Some(studio) = s.upgrade()
                        && !studio.syncing_controls.get()
                    {
                        let v = e.new_value() as f32;
                        lb.set_text(Some(&format!("{v:.2}")));
                        if let Ok(mut st) = studio.state.try_borrow_mut() {
                            st.ui_fx_params.$field = v;
                        }
                        if studio.dock.is_uifx_document_active() {
                            studio.render_one_step(false);
                        }
                    }
                });
            }};
        }
        wire_uifx_slider!(uifx_ior_sl, self.uifx_ior_lbl, ior);
        wire_uifx_slider!(uifx_disp_sl, self.uifx_disp_lbl, dispersion);
        wire_uifx_slider!(uifx_rough_sl, self.uifx_rough_lbl, roughness);
        wire_uifx_slider!(uifx_lz_sl, self.uifx_lz_lbl, light_height);
        wire_uifx_slider!(uifx_lrad_sl, self.uifx_lrad_lbl, light_radius);
        wire_uifx_slider!(uifx_elev_sl, self.uifx_elev_lbl, elevation);
        wire_uifx_slider!(uifx_bevel_sl, self.uifx_bevel_lbl, bevel);
        wire_uifx_slider!(uifx_gi_sl, self.uifx_gi_lbl, gi_intensity);

        // Render Settings buttons, sliders, and checkboxes
        for (pref, btn) in &self.tier_buttons {
            let s = Rc::downgrade(self);
            let p = *pref;
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::SetTier(p));
                }
            });
        }
        for (w, h, btn) in &self.res_buttons {
            let s = Rc::downgrade(self);
            let dims = (*w, *h);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio
                        .handle_ribbon_command(StudioRibbonCommand::SetResolution(dims.0, dims.1));
                }
            });
        }
        for (tm, btn) in &self.tone_buttons {
            let s = Rc::downgrade(self);
            let t = *tm;
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::SetToneMapping(t));
                }
            });
        }

        macro_rules! wire_render_slider {
            ($slider:expr, $lbl:expr, $fmt:expr, $apply:expr) => {{
                let s = Rc::downgrade(self);
                let sl = $slider.clone();
                let lb = $lbl.clone();
                sl.value_changed(move |_, e| {
                    if let Some(studio) = s.upgrade()
                        && !studio.syncing_controls.get()
                    {
                        let v = e.new_value() as f32;
                        lb.set_text(Some(&($fmt)(v)));
                        {
                            let mut st = studio.state.borrow_mut();
                            ($apply)(&mut st, v);
                        }
                        studio.refresh_status_bar();
                        studio.render_one_step(false);
                    }
                });
            }};
        }
        wire_render_slider!(
            self.bounces_sl,
            self.bounces_lbl,
            |v: f32| format!("{}", v.round() as u32),
            |st: &mut StudioState, v: f32| {
                st.config.max_bounces = v.round() as u32;
                st.engine.reset_accumulation();
            }
        );
        wire_render_slider!(
            self.spp_sl,
            self.spp_lbl,
            |v: f32| format!("{}", v.round() as u32),
            |st: &mut StudioState, v: f32| {
                st.config.samples_per_frame = v.round() as u32;
            }
        );
        wire_render_slider!(
            self.target_spp_sl,
            self.target_spp_lbl,
            |v: f32| format!("{}", v.round() as u32),
            |st: &mut StudioState, v: f32| {
                st.config.target_spp = v.round() as u32;
            }
        );
        wire_render_slider!(
            self.ipr_scale_sl,
            self.ipr_scale_lbl,
            |v: f32| format!("{:.0}%", v * 100.0),
            |st: &mut StudioState, v: f32| {
                st.config.interactive_scale = v;
            }
        );
        wire_render_slider!(
            self.exposure_sl,
            self.exposure_lbl,
            |v: f32| format!("{v:.2}"),
            |st: &mut StudioState, v: f32| {
                st.config.exposure = v;
            }
        );
        wire_render_slider!(
            self.fov_sl,
            self.fov_lbl,
            |v: f32| format!("{v:.0}°"),
            |st: &mut StudioState, v: f32| {
                st.engine.camera.fov_y_degrees = v;
                st.engine.sync_camera();
            }
        );
        wire_render_slider!(
            self.aperture_sl,
            self.aperture_lbl,
            |v: f32| format!("{v:.3}"),
            |st: &mut StudioState, v: f32| {
                st.engine.camera.aperture = v;
                st.engine.sync_camera();
            }
        );
        wire_render_slider!(
            self.focus_sl,
            self.focus_lbl,
            |v: f32| format!("{v:.1}"),
            |st: &mut StudioState, v: f32| {
                st.engine.camera.focus_distance = v;
                st.engine.sync_camera();
            }
        );

        macro_rules! wire_render_cb {
            ($cb:expr, $field:ident) => {{
                let s = Rc::downgrade(self);
                let cb_in = $cb.clone();
                $cb.click(move |_, _| {
                    if let Some(studio) = s.upgrade()
                        && !studio.syncing_controls.get()
                    {
                        let v = cb_in.is_checked().unwrap_or(true);
                        {
                            let mut st = studio.state.borrow_mut();
                            st.config.$field = v;
                            st.engine.reset_accumulation();
                        }
                        studio.render_one_step(false);
                    }
                });
            }};
        }
        wire_render_cb!(self.accum_cb, enable_accumulation);
        wire_render_cb!(self.shadows_cb, enable_shadows);
        wire_render_cb!(self.reflections_cb, enable_reflections);
        wire_render_cb!(self.ao_cb, enable_ambient_occlusion);

        // Studio Time Slider controls
        {
            let s = Rc::downgrade(self);
            let sl = self.timeline_slider.clone();
            sl.value_changed(move |_, e| {
                if let Some(studio) = s.upgrade()
                    && !studio.syncing_controls.get()
                {
                    let frame = e.new_value();
                    studio
                        .timeline_frame_lbl
                        .set_text(Some(&format!("{frame:.2}")));
                    let moved = {
                        let mut st = studio.state.borrow_mut();
                        st.timeline_frame = frame;
                        st.interactive_cooldown = 3;
                        st.engine.set_realtime_time(((frame - 1.0) / 24.0) as f32)
                    };
                    if moved {
                        studio.render_one_step(true);
                    }
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            self.timeline_play_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::ToggleRealtimePlay);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            timeline_rewind_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.scrub_timeline_to(1.0);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            timeline_prev_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    let f = (studio.state.borrow().timeline_frame - 1.0).max(1.0);
                    studio.scrub_timeline_to(f);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            timeline_next_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    let f = (studio.state.borrow().timeline_frame + 1.0).min(120.0);
                    studio.scrub_timeline_to(f);
                }
            });
        }

        // Script Command Line
        {
            let s = Rc::downgrade(self);
            cmd_run_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.execute_script_from_input();
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            self.cmd_input.add_handler(
                InputElement::key_down_event(),
                move |_, e: &KeyEventArgs| {
                    if e.key == Key::Return
                        && let Some(studio) = s.upgrade()
                    {
                        studio.execute_script_from_input();
                        e.set_handled(true);
                    }
                },
            );
        }

        // =====================================================================
        // VIEWPORT INTERACTION: 100% 3D DCC Camera & Gizmo Manipulation
        // =====================================================================
        self.wire_viewport_3d_interaction();
        self.wire_viewport_uifx_interaction();
        self.wire_studio_hotkeys();
    }

    fn scrub_timeline_to(&self, frame: f64) {
        {
            let _sync = CellBoolGuard::enter(&self.syncing_controls);
            self.timeline_slider.set_range_value(frame);
            self.timeline_frame_lbl
                .set_text(Some(&format!("{frame:.2}")));
        }
        let moved = {
            let Ok(mut st) = self.state.try_borrow_mut() else {
                return;
            };
            st.timeline_frame = frame;
            st.engine.set_realtime_time(((frame - 1.0) / 24.0) as f32)
        };
        if moved {
            self.render_one_step(false);
        }
    }

    fn wire_viewport_3d_interaction(self: &Rc<Self>) {
        let stage = self.viewport_3d_stage.clone();
        {
            let s = Rc::downgrade(self);
            stage.add_handler(
                InputElement::pointer_pressed_event(),
                move |_, e: &PointerPressedEventArgs| {
                    let Some(studio) = s.upgrade() else { return };
                    let pt = e.get_current_point(Some(&studio.viewport_3d_stage));
                    let mods = e.key_modifiers();
                    let alt = mods.contains(KeyModifiers::ALT);
                    let shift = mods.contains(KeyModifiers::SHIFT);
                    let ctrl =
                        mods.contains(KeyModifiers::CONTROL) || mods.contains(KeyModifiers::META);

                    // Release mutable borrow BEFORE calling `e.pointer().capture(...)`,
                    // which can synchronously fire `pointer_capture_lost_event`.
                    {
                        let Ok(mut st) = studio.state.try_borrow_mut() else {
                            return;
                        };
                        // Authentic 3D DCC controls:
                        //   Alt + LMB -> Tumble (Orbit)
                        //   Alt + MMB / Shift + LMB / MMB -> Track (Pan)
                        //   Alt + RMB / RMB -> Dolly (Zoom)
                        //   Ctrl + LMB OR bare LMB with W/E/R tool -> Transform Manipulator
                        //   Bare LMB in Select mode -> Orbit (convenient on trackpads) & Click to Pick
                        let action = if pt.properties.is_middle_button_pressed
                            || (shift && pt.properties.is_left_button_pressed)
                        {
                            DragAction::Pan
                        } else if pt.properties.is_right_button_pressed {
                            DragAction::Dolly
                        } else if alt && pt.properties.is_left_button_pressed {
                            DragAction::Orbit
                        } else if ctrl
                            || (st.active_tool != TransformTool::Select
                                && pt.properties.is_left_button_pressed)
                        {
                            st.engine.document.push_undo();
                            DragAction::TransformNode
                        } else {
                            DragAction::Orbit
                        };

                        st.drag_action = action;
                        st.press_pos = Some((pt.position.x, pt.position.y));
                        st.last_pointer = Some((pt.position.x, pt.position.y));
                        st.drag_moved = false;
                    }
                    let target: Ref<InputElement> = studio.viewport_3d_stage.clone().upcast();
                    e.pointer().capture(Some(&target));
                    e.set_handled(true);
                },
            );
        }

        {
            let s = Rc::downgrade(self);
            stage.add_handler(
                InputElement::pointer_moved_event(),
                move |_, e: &PointerEventArgs| {
                    let Some(studio) = s.upgrade() else { return };
                    let pt = e.get_current_point(Some(&studio.viewport_3d_stage));
                    let bounds = studio.viewport_3d_stage.bounds();

                    let (need_render, need_sync_inspector) = {
                        let Ok(mut st) = studio.state.try_borrow_mut() else {
                            return;
                        };
                        if st.drag_action == DragAction::None {
                            return;
                        }
                        let Some((lx, ly)) = st.last_pointer else {
                            return;
                        };
                        let dx = (pt.position.x - lx) as f32;
                        let dy = (pt.position.y - ly) as f32;
                        if dx.abs() < 0.1 && dy.abs() < 0.1 {
                            return;
                        }
                        if let Some((px, py)) = st.press_pos
                            && ((pt.position.x - px).hypot(pt.position.y - py) > 4.0)
                        {
                            st.drag_moved = true;
                        }
                        st.last_pointer = Some((pt.position.x, pt.position.y));

                        match st.drag_action {
                            DragAction::Orbit => {
                                st.engine.camera.orbit(-dx * 0.45, -dy * 0.40);
                                st.engine.sync_camera();
                                st.interactive_cooldown = 4;
                                (true, false)
                            }
                            DragAction::Pan => {
                                let h = bounds.height.max(100.0) as f32;
                                st.engine.camera.pan(dx, dy, h);
                                st.engine.sync_camera();
                                st.interactive_cooldown = 4;
                                (true, false)
                            }
                            DragAction::Dolly => {
                                st.engine.camera.dolly_drag(dy - dx * 0.5);
                                st.engine.sync_camera();
                                st.interactive_cooldown = 4;
                                (true, false)
                            }
                            DragAction::TransformNode => {
                                let tool = st.active_tool;
                                let (right, up) = st.engine.camera.screen_basis();
                                let dist = st.engine.camera.distance;
                                if let Some(n) = st.engine.document.selected_node_mut() {
                                    match tool {
                                        TransformTool::Translate | TransformTool::Select => {
                                            let s_fac = dist * 0.003;
                                            for i in 0..3 {
                                                n.transform.translation[i] +=
                                                    (right[i] * dx - up[i] * dy) * s_fac;
                                            }
                                        }
                                        TransformTool::Rotate => {
                                            n.transform.rotation_deg[1] += dx * 0.7;
                                            n.transform.rotation_deg[0] += dy * 0.7;
                                        }
                                        TransformTool::Scale => {
                                            let f = (1.0 + (dx - dy) * 0.005).clamp(0.5, 2.0);
                                            for i in 0..3 {
                                                n.transform.scale[i] =
                                                    (n.transform.scale[i] * f).clamp(0.15, 5.0);
                                            }
                                        }
                                    }
                                    st.engine.sync_full_scene();
                                    st.interactive_cooldown = 4;
                                    (true, true)
                                } else {
                                    (false, false)
                                }
                            }
                            DragAction::None => (false, false),
                        }
                    };

                    if need_sync_inspector {
                        studio.sync_inspector_from_document();
                    }
                    if need_render {
                        studio.refresh_status_bar();
                        studio.render_one_step(true);
                    }
                },
            );
        }

        {
            let s = Rc::downgrade(self);
            stage.add_handler(
                InputElement::pointer_released_event(),
                move |_, e: &PointerReleasedEventArgs| {
                    let Some(studio) = s.upgrade() else { return };
                    let pt = e.get_current_point(Some(&studio.viewport_3d_stage));
                    let bounds = studio.viewport_3d_stage.bounds();
                    let mods = e.key_modifiers();

                    let was_click = {
                        let Ok(mut st) = studio.state.try_borrow_mut() else {
                            e.pointer().capture(None);
                            return;
                        };
                        let click = st.drag_action != DragAction::None && !st.drag_moved;
                        st.drag_action = DragAction::None;
                        st.press_pos = None;
                        st.last_pointer = None;
                        click
                    };
                    e.pointer().capture(None);

                    if was_click && bounds.width > 10.0 && bounds.height > 10.0 {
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
                    if let Some(studio) = s.upgrade()
                        && let Ok(mut st) = studio.state.try_borrow_mut()
                    {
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
                            {
                                let Ok(mut st) = studio.state.try_borrow_mut() else {
                                    return;
                                };
                                st.engine.camera.dolly_wheel(dy);
                                st.engine.sync_camera();
                                st.interactive_cooldown = 4;
                            }
                            e.set_handled(true);
                            studio.refresh_status_bar();
                            studio.render_one_step(true);
                        }
                    }
                },
            );
        }
    }

    fn wire_viewport_uifx_interaction(self: &Rc<Self>) {
        let stage = self.viewport_uifx_stage.clone();
        let s = Rc::downgrade(self);
        stage.add_handler(
            InputElement::pointer_moved_event(),
            move |_, e: &PointerEventArgs| {
                let Some(studio) = s.upgrade() else { return };
                let pt = e.get_current_point(Some(&studio.viewport_uifx_stage));
                let bounds = studio.viewport_uifx_stage.bounds();
                if bounds.width > 10.0 && bounds.height > 10.0 {
                    let u = (pt.position.x / bounds.width).clamp(0.0, 1.0) as f32;
                    let v = (pt.position.y / bounds.height).clamp(0.0, 1.0) as f32;
                    // Drop the mutable borrow BEFORE updating the checkbox so synchronous
                    // UI events can never re-enter `studio.state`.
                    let turned_off_anim = {
                        let Ok(mut st) = studio.state.try_borrow_mut() else {
                            return;
                        };
                        st.ui_fx_params.pointer_x = u;
                        st.ui_fx_params.pointer_y = v;
                        let was_anim = st.ui_fx_params.animate_light;
                        st.ui_fx_params.animate_light = false;
                        was_anim
                    };
                    if turned_off_anim {
                        let _sync = CellBoolGuard::enter(&studio.syncing_controls);
                        studio.uifx_anim_cb.set_is_checked(Some(false));
                    }
                    studio.render_one_step(false);
                }
            },
        );
    }

    fn wire_studio_hotkeys(self: &Rc<Self>) {
        let s = Rc::downgrade(self);
        self.root.add_handler(
            InputElement::key_down_event(),
            move |_, e: &KeyEventArgs| {
                let Some(studio) = s.upgrade() else { return };
                // Don't hijack typing when Script Command Line or Outliner filter is focused!
                if studio.cmd_input.is_focused() || studio.outliner.filter_box().is_focused() {
                    return;
                }
                let ctrl = e.key_modifiers.contains(KeyModifiers::CONTROL)
                    || e.key_modifiers.contains(KeyModifiers::META);
                match e.key {
                    Key::Q => studio.handle_ribbon_command(StudioRibbonCommand::SelectTool(
                        TransformTool::Select,
                    )),
                    Key::W => studio.handle_ribbon_command(StudioRibbonCommand::SelectTool(
                        TransformTool::Translate,
                    )),
                    Key::E => studio.handle_ribbon_command(StudioRibbonCommand::SelectTool(
                        TransformTool::Rotate,
                    )),
                    Key::R => studio.handle_ribbon_command(StudioRibbonCommand::SelectTool(
                        TransformTool::Scale,
                    )),
                    Key::F => studio.handle_ribbon_command(StudioRibbonCommand::FrameSelected),
                    Key::A => studio.handle_ribbon_command(StudioRibbonCommand::FrameAll),
                    Key::D4 => studio.apply_display_quality(StudioDisplayQuality::Draft4),
                    Key::D5 => studio.apply_display_quality(StudioDisplayQuality::Shaded5),
                    Key::D6 => studio.apply_display_quality(StudioDisplayQuality::Pbr6),
                    Key::D7 => studio.apply_display_quality(StudioDisplayQuality::FullGi7),
                    Key::D if ctrl => studio.handle_ribbon_command(StudioRibbonCommand::Duplicate),
                    Key::Z if ctrl => studio.handle_ribbon_command(StudioRibbonCommand::Undo),
                    Key::Y if ctrl => studio.handle_ribbon_command(StudioRibbonCommand::Redo),
                    Key::Delete | Key::Back => {
                        studio.handle_ribbon_command(StudioRibbonCommand::Delete);
                    }
                    Key::Space => {
                        studio.handle_ribbon_command(StudioRibbonCommand::ToggleRealtimePlay);
                    }
                    _ => return,
                }
                e.set_handled(true);
            },
        );
    }

    fn handle_viewport_click(&self, x: f32, y: f32, w: f32, h: f32, alt_dof_focus: bool) {
        let hit = {
            let st = self.state.borrow();
            let img_aspect = st.config.width as f32 / st.config.height.max(1) as f32;
            let stage_aspect = w / h.max(1.0);
            let (draw_w, draw_h) = if stage_aspect > img_aspect {
                (h * img_aspect, h)
            } else {
                (w, w / img_aspect)
            };
            let ox = (w - draw_w) * 0.5;
            let oy = (h - draw_h) * 0.5;
            let u = ((x - ox) / draw_w.max(1.0)).clamp(0.0, 1.0);
            let v = ((y - oy) / draw_h.max(1.0)).clamp(0.0, 1.0);
            let (orig, dir) = st.engine.camera.screen_ray(u, v, img_aspect);
            st.engine.document.pick_ray(orig, dir)
        };

        if let Some(pick) = hit {
            if alt_dof_focus {
                {
                    let mut st = self.state.borrow_mut();
                    st.engine.camera.focus_distance = pick.distance.clamp(0.8, 25.0);
                    if st.engine.camera.aperture < 0.01 {
                        st.engine.camera.aperture = 0.045;
                    }
                    st.engine.sync_camera();
                }
                self.cmd_result_lbl.set_text(Some(&format!(
                    "// Result: Focus Distance = {:.2}m (DoF enabled)",
                    pick.distance
                )));
                self.sync_inspector_from_document();
                self.render_one_step(false);
            } else {
                let selected_name = {
                    let Ok(mut st) = self.state.try_borrow_mut() else {
                        return;
                    };
                    st.engine.document.select_node(pick.node_id);
                    st.engine.document.selected_node().map(|n| n.name.clone())
                };
                if let Some(name) = selected_name {
                    self.cmd_result_lbl
                        .set_text(Some(&format!("// Result: select -r {name}")));
                }
                self.rebuild_outliner();
                self.sync_inspector_from_document();
                self.refresh_status_bar();
            }
        }
    }

    fn rebuild_outliner(&self) {
        // Clone the document and drop `self.state` borrow BEFORE mutating `TreeDataGrid`,
        // preventing any synchronous `selection_changed` callback from re-entering `self.state`.
        let Ok(doc) = self.state.try_borrow().map(|st| st.engine.document.clone()) else {
            return;
        };
        self.outliner.rebuild(&doc);
    }

    fn sync_inspector_from_document(&self) {
        // Snapshot all values and release `self.state` BEFORE updating any sliders/checkboxes.
        let (selected_node, sky, first_light, cfg, fov, aperture, focus, ui_fx_anim) = {
            let Ok(st) = self.state.try_borrow() else {
                return;
            };
            (
                st.engine.document.selected_node().cloned(),
                st.engine.document.sky,
                st.engine
                    .document
                    .lights
                    .first()
                    .map(|l| (l.light.intensity, l.light.position[1])),
                st.config,
                st.engine.camera.fov_y_degrees,
                st.engine.camera.aperture,
                st.engine.camera.focus_distance,
                st.ui_fx_params.animate_light,
            )
        };

        let _sync = CellBoolGuard::enter(&self.syncing_controls);

        if let Some(n) = &selected_node {
            self.cb_node_header.set_text(Some(&n.name));
            self.cb_visible_cb.set_is_checked(Some(n.visible));
            self.cb_smooth_cb
                .set_is_checked(Some(n.modifiers.smooth_shading));
            self.pos_x_sl
                .set_range_value(n.transform.translation[0] as f64);
            self.pos_x_lbl
                .set_text(Some(&format!("{:+.2}", n.transform.translation[0])));
            self.pos_y_sl
                .set_range_value(n.transform.translation[1] as f64);
            self.pos_y_lbl
                .set_text(Some(&format!("{:+.2}", n.transform.translation[1])));
            self.pos_z_sl
                .set_range_value(n.transform.translation[2] as f64);
            self.pos_z_lbl
                .set_text(Some(&format!("{:+.2}", n.transform.translation[2])));
            self.rot_x_sl
                .set_range_value(n.transform.rotation_deg[0] as f64);
            self.rot_x_lbl
                .set_text(Some(&format!("{:+.0}°", n.transform.rotation_deg[0])));
            self.rot_y_sl
                .set_range_value(n.transform.rotation_deg[1] as f64);
            self.rot_y_lbl
                .set_text(Some(&format!("{:+.0}°", n.transform.rotation_deg[1])));
            self.rot_z_sl
                .set_range_value(n.transform.rotation_deg[2] as f64);
            self.rot_z_lbl
                .set_text(Some(&format!("{:+.0}°", n.transform.rotation_deg[2])));
            let s = n.transform.scale[0];
            self.scale_sl.set_range_value(s as f64);
            self.scale_lbl.set_text(Some(&format!("{s:.2}")));

            self.subdiv_sl
                .set_range_value(n.modifiers.subdivisions as f64);
            self.subdiv_lbl
                .set_text(Some(&format!("{}", n.modifiers.subdivisions)));
            self.twist_sl.set_range_value(n.modifiers.twist_deg as f64);
            self.twist_lbl
                .set_text(Some(&format!("{:+.0}°", n.modifiers.twist_deg)));
            self.taper_sl.set_range_value(n.modifiers.taper as f64);
            self.taper_lbl
                .set_text(Some(&format!("{:+.2}", n.modifiers.taper)));
            self.extrude_sl
                .set_range_value(n.modifiers.extrude_y as f64);
            self.extrude_lbl
                .set_text(Some(&format!("{:.2}", n.modifiers.extrude_y)));

            let kind = MaterialKind::of(&n.material);
            for (k, btn) in &self.mat_kind_buttons {
                btn.set_background(Some(brush(if *k == kind {
                    STUDIO_ACCENT
                } else {
                    STUDIO_BTN_IDLE
                })));
            }
            let rgb = material_albedo(&n.material);
            self.mat_swatch.set_background(Some(brush(Color::from_rgb(
                (rgb[0].clamp(0.0, 1.0) * 255.0) as u8,
                (rgb[1].clamp(0.0, 1.0) * 255.0) as u8,
                (rgb[2].clamp(0.0, 1.0) * 255.0) as u8,
            ))));
            self.mat_r_sl.set_range_value(rgb[0] as f64);
            self.mat_r_lbl.set_text(Some(&format!("{:.2}", rgb[0])));
            self.mat_g_sl.set_range_value(rgb[1] as f64);
            self.mat_g_lbl.set_text(Some(&format!("{:.2}", rgb[1])));
            self.mat_b_sl.set_range_value(rgb[2] as f64);
            self.mat_b_lbl.set_text(Some(&format!("{:.2}", rgb[2])));
            let rough = material_roughness(&n.material);
            self.mat_rough_sl.set_range_value(rough as f64);
            self.mat_rough_lbl.set_text(Some(&format!("{rough:.2}")));
            let ior = material_ior(&n.material);
            self.mat_ior_sl.set_range_value(ior as f64);
            self.mat_ior_lbl.set_text(Some(&format!("{ior:.2}")));
            let em = material_emissive_intensity(&n.material);
            self.mat_emissive_sl.set_range_value(em as f64);
            self.mat_emissive_lbl.set_text(Some(&format!("{em:.1}")));
        }

        // Sky & Light controls
        self.sun_elev_sl
            .set_range_value(sky.sun_elevation_deg as f64);
        self.sun_elev_lbl
            .set_text(Some(&format!("{:.0}°", sky.sun_elevation_deg)));
        self.sun_azim_sl.set_range_value(sky.sun_azimuth_deg as f64);
        self.sun_azim_lbl
            .set_text(Some(&format!("{:.0}°", sky.sun_azimuth_deg)));
        self.sun_int_sl.set_range_value(sky.sun_intensity as f64);
        self.sun_int_lbl
            .set_text(Some(&format!("{:.2}", sky.sun_intensity)));
        self.sun_rad_sl
            .set_range_value(sky.sun_angular_radius as f64);
        self.sun_rad_lbl
            .set_text(Some(&format!("{:.3}", sky.sun_angular_radius)));
        self.amb_int_sl
            .set_range_value(sky.ambient_intensity as f64);
        self.amb_int_lbl
            .set_text(Some(&format!("{:.2}", sky.ambient_intensity)));
        if let Some((intensity, pos_y)) = first_light {
            self.pt_int_sl.set_range_value(intensity as f64);
            self.pt_int_lbl.set_text(Some(&format!("{intensity:.1}")));
            self.pt_y_sl.set_range_value(pos_y as f64);
            self.pt_y_lbl.set_text(Some(&format!("{pos_y:.1}")));
        }
        self.uifx_anim_cb.set_is_checked(Some(ui_fx_anim));

        // Render Settings sync
        self.bounces_sl.set_range_value(cfg.max_bounces as f64);
        self.bounces_lbl
            .set_text(Some(&format!("{}", cfg.max_bounces)));
        self.spp_sl.set_range_value(cfg.samples_per_frame as f64);
        self.spp_lbl
            .set_text(Some(&format!("{}", cfg.samples_per_frame)));
        self.target_spp_sl.set_range_value(cfg.target_spp as f64);
        self.target_spp_lbl
            .set_text(Some(&format!("{}", cfg.target_spp)));
        self.exposure_sl.set_range_value(cfg.exposure as f64);
        self.exposure_lbl
            .set_text(Some(&format!("{:.2}", cfg.exposure)));
        self.fov_sl.set_range_value(fov as f64);
        self.fov_lbl.set_text(Some(&format!("{fov:.0}°")));
        self.aperture_sl.set_range_value(aperture as f64);
        self.aperture_lbl.set_text(Some(&format!("{aperture:.3}")));
        self.focus_sl.set_range_value(focus as f64);
        self.focus_lbl.set_text(Some(&format!("{focus:.1}")));
        self.ipr_scale_sl
            .set_range_value(cfg.interactive_scale as f64);
        self.ipr_scale_lbl
            .set_text(Some(&format!("{:.0}%", cfg.interactive_scale * 100.0)));
        self.accum_cb.set_is_checked(Some(cfg.enable_accumulation));
        self.shadows_cb.set_is_checked(Some(cfg.enable_shadows));
        self.reflections_cb
            .set_is_checked(Some(cfg.enable_reflections));
        self.ao_cb
            .set_is_checked(Some(cfg.enable_ambient_occlusion));
    }

    fn refresh_chrome_states(&self) {
        // Snapshot chrome state and drop `self.state` BEFORE touching any Ribbon/Button widgets.
        let (
            active_tool,
            view_label,
            display_quality,
            ipr_scaling,
            auto_orbit,
            realtime_playing,
            paused,
            cur_preset,
            tier_support,
            backend_preference,
            width,
            height,
            tone_mapping,
            cur_fx,
        ) = {
            let Ok(st) = self.state.try_borrow() else {
                return;
            };
            let tier_support: Vec<(RayTracingBackendPreference, bool)> = self
                .tier_buttons
                .iter()
                .map(|(pref, _)| (*pref, st.engine.supports_preference(*pref)))
                .collect();
            (
                st.active_tool,
                st.engine.camera.view_label,
                st.display_quality,
                st.config.interactive_ipr_scaling,
                st.auto_orbit,
                st.realtime_playing,
                st.paused,
                st.engine.current_preset(),
                tier_support,
                st.config.backend_preference,
                st.config.width,
                st.config.height,
                st.config.tone_mapping,
                st.ui_fx_params.mode,
            )
        };

        {
            let _sync = CellBoolGuard::enter(&self.syncing_controls);

            // Sync Left Tool Box & Ribbon Tool Toggles
            for (tool, btn) in &self.toolbox_buttons {
                btn.set_background(Some(brush(if *tool == active_tool {
                    STUDIO_ACCENT
                } else {
                    STUDIO_BTN_IDLE
                })));
            }
            for (tool, t) in &self.ribbon_bar.tool_toggles {
                t.set_is_checked(Some(*tool == active_tool));
            }

            // Sync Camera Preset toggles & Viewport camera pill
            self.vp_hud_cam_text.set_text(Some(view_label.label()));
            for (v, t) in &self.ribbon_bar.view_toggles {
                t.set_is_checked(Some(*v == view_label));
            }

            // Sync Viewport Shading Quality buttons
            for (q, btn) in &self.quality_buttons {
                btn.set_background(Some(brush(if *q == display_quality {
                    STUDIO_ACCENT
                } else {
                    STUDIO_BTN_IDLE
                })));
            }

            // Sync IPR / Turntable / Playback toggles
            self.vp_ipr_btn.set_content(Some(boxed_text(if ipr_scaling {
                "IPR: On"
            } else {
                "IPR: Off"
            })));
            self.vp_ipr_btn.set_background(Some(brush(if ipr_scaling {
                STUDIO_ACCENT
            } else {
                STUDIO_BTN_IDLE
            })));
            self.vp_turntable_btn
                .set_background(Some(brush(if auto_orbit {
                    STUDIO_ACCENT
                } else {
                    STUDIO_BTN_IDLE
                })));
            self.ribbon_bar.ipr_toggle.set_is_checked(Some(ipr_scaling));
            self.ribbon_bar
                .turntable_toggle
                .set_is_checked(Some(auto_orbit));
            self.ribbon_bar
                .play_toggle
                .set_is_checked(Some(realtime_playing));
            self.ribbon_bar.pause_toggle.set_is_checked(Some(paused));
            self.timeline_play_btn
                .set_content(Some(boxed_text(if realtime_playing {
                    "■ Stop"
                } else {
                    "▶ Play"
                })));
            self.timeline_play_btn
                .set_background(Some(brush(if realtime_playing {
                    STUDIO_LIVE_GREEN
                } else {
                    STUDIO_BTN_IDLE
                })));

            // Sync Content Browser scene highlight
            for (preset, btn) in &self.scene_browser_buttons {
                btn.set_background(Some(brush(if *preset == cur_preset {
                    STUDIO_ACCENT
                } else {
                    STUDIO_PANEL_ALT
                })));
            }

            // Sync Render Settings tier / resolution / tone buttons & Ribbon toggles
            let is_supported = |p: RayTracingBackendPreference| {
                tier_support
                    .iter()
                    .find(|(k, _)| *k == p)
                    .map(|(_, s)| *s)
                    .unwrap_or(true)
            };
            for (pref, btn) in &self.tier_buttons {
                let sup = is_supported(*pref);
                let active = backend_preference == *pref;
                btn.set_is_enabled(sup);
                btn.set_background(Some(brush(if active {
                    STUDIO_ACCENT
                } else if sup {
                    STUDIO_BTN_IDLE
                } else {
                    STUDIO_BTN_DISABLED
                })));
            }
            for (pref, t) in &self.ribbon_bar.tier_toggles {
                t.set_is_enabled(is_supported(*pref));
                t.set_is_checked(Some(backend_preference == *pref));
            }
            for (w, h, btn) in &self.res_buttons {
                let active = width == *w && height == *h;
                btn.set_background(Some(brush(if active {
                    STUDIO_ACCENT
                } else {
                    STUDIO_BTN_IDLE
                })));
            }
            for (w, h, t) in &self.ribbon_bar.res_toggles {
                t.set_is_checked(Some(width == *w && height == *h));
            }
            for (tm, btn) in &self.tone_buttons {
                btn.set_background(Some(brush(if tone_mapping == *tm {
                    STUDIO_ACCENT
                } else {
                    STUDIO_BTN_IDLE
                })));
            }
            for (tm, t) in &self.ribbon_bar.tone_toggles {
                t.set_is_checked(Some(tone_mapping == *tm));
            }

            // Sync UI RT Effects mode highlights
            for (m, btn) in &self.uifx_mode_buttons {
                btn.set_background(Some(brush(if *m == cur_fx {
                    STUDIO_ACCENT
                } else {
                    STUDIO_BTN_IDLE
                })));
            }
            for (m, t) in &self.ribbon_bar.uifx_toggles {
                t.set_is_checked(Some(*m == cur_fx));
            }

            self.vp_hud_top_text.set_text(Some(&format!(
                "{} · Alt+LMB Tumble · MMB Track · RMB Dolly",
                active_tool.label()
            )));
        }

        self.refresh_status_bar();
    }

    fn refresh_status_bar(&self) {
        let (sel_txt, cam_txt) = {
            let Ok(st) = self.state.try_borrow() else {
                return;
            };
            let sel = if let Some(n) = st.engine.document.selected_node() {
                format!(
                    "{} ({:+.1}, {:+.1}, {:+.1})",
                    n.name,
                    n.transform.translation[0],
                    n.transform.translation[1],
                    n.transform.translation[2],
                )
            } else {
                "Selected: None".to_owned()
            };
            let c = st.engine.camera;
            let cam = format!(
                "Yaw {:+.0}° · Pitch {:+.0}° · D {:.1} · FOV {:.0}°",
                c.yaw.to_degrees(),
                c.pitch.to_degrees(),
                c.distance,
                c.fov_y_degrees,
            );
            (sel, cam)
        };
        self.status_selected_text.set_text(Some(&sel_txt));
        self.status_camera_text.set_text(Some(&cam_txt));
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
        let is_uifx = self.dock.is_uifx_document_active();
        let (should_step, interactive, new_frame) = {
            let Ok(mut st) = self.state.try_borrow_mut() else {
                return;
            };
            if st.paused {
                (false, false, None)
            } else if is_uifx {
                st.ui_fx_params.time += 0.024;
                (true, false, None)
            } else {
                let dragging = st.drag_action != DragAction::None;
                if st.interactive_cooldown > 0 {
                    st.interactive_cooldown -= 1;
                }
                let mut moved = false;
                let mut frame_update = None;
                if st.auto_orbit {
                    st.engine.camera.orbit(2.6, 0.0);
                    st.engine.sync_camera();
                    moved = true;
                }
                if st.realtime_playing {
                    if st.engine.step_realtime_animation(0.024) {
                        moved = true;
                    }
                    st.timeline_frame += 24.0 * 0.024;
                    if st.timeline_frame > 120.0 {
                        st.timeline_frame = 1.0;
                    }
                    frame_update = Some(st.timeline_frame);
                }
                let interactive = dragging || st.interactive_cooldown > 0 || moved;
                let cfg = st.config;
                let converged = st.engine.is_converged(&cfg, interactive);
                (!converged || interactive, interactive, frame_update)
            }
        };

        if let Some(f) = new_frame {
            let _sync = CellBoolGuard::enter(&self.syncing_controls);
            self.timeline_slider.set_range_value(f);
            self.timeline_frame_lbl.set_text(Some(&format!("{f:.2}")));
        }

        if should_step {
            self.render_one_step(interactive);
        }
    }

    pub fn render_one_step(&self, interactive: bool) {
        let Some(_guard) = CellBoolGuard::try_enter(&self.tick_guard) else {
            return;
        };

        if self.dock.is_uifx_document_active() {
            let res = {
                let Ok(mut st) = self.state.try_borrow_mut() else {
                    return;
                };
                let params = st.ui_fx_params;
                st.ui_fx_engine.render(&params)
            };
            if let Ok((rgba, report)) = res {
                if let Ok(mut presenter) = self.presenter_uifx.try_borrow_mut() {
                    presenter.present(
                        &self.viewport_uifx_image,
                        report.width,
                        report.height,
                        &rgba,
                    );
                }
                self.tier_badge
                    .set_background(Some(brush(STUDIO_BADGE_PURPLE)));
                self.tier_badge_text.set_text(Some("UI Ray Tracing"));
                let fps = (1000.0 / report.render_ms.max(0.5)).min(999.0);
                self.telemetry_text.set_text(Some(&format!(
                    "{}×{} · {:.0} FPS ({:.1} ms)",
                    report.width, report.height, fps, report.render_ms
                )));
                self.status_adapter_text
                    .set_text(Some(&report.backend_label));
            }
            return;
        }

        let res = {
            let Ok(mut st) = self.state.try_borrow_mut() else {
                return;
            };
            let cfg = st.config;
            st.engine.render_frame(&cfg, interactive)
        };

        if let Ok((rgba, report)) = res {
            let tier_changed = self
                .state
                .try_borrow()
                .ok()
                .map(|st| {
                    st.last_telemetry
                        .as_ref()
                        .is_none_or(|prev| prev.active_tier != report.active_tier)
                })
                .unwrap_or(false);
            if let Ok(mut presenter) = self.presenter_3d.try_borrow_mut() {
                presenter.present(&self.viewport_3d_image, report.width, report.height, &rgba);
            }
            self.update_3d_hud(&report);
            if let Ok(mut st) = self.state.try_borrow_mut() {
                st.last_telemetry = Some(report);
            }
            if tier_changed {
                self.refresh_chrome_states();
            }
        }
    }

    fn update_3d_hud(&self, report: &FrameTelemetry) {
        let (target_spp, caps) = {
            let Ok(st) = self.state.try_borrow() else {
                return;
            };
            (st.config.target_spp, st.engine.parity_summary())
        };
        self.tier_badge
            .set_background(Some(brush(tier_badge_color(report.active_tier))));
        self.tier_badge_text
            .set_text(Some(report.active_tier.display_name()));

        let tag = if report.interactive_preview {
            " · IPR"
        } else if report.converged {
            " · Done"
        } else {
            ""
        };
        self.telemetry_text.set_text(Some(&format!(
            "{}×{} · {:.0} FPS ({:.1} ms) · {:.1} Mrays/s · {}/{} spp · {} tris{}",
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
        let mut hw_tags = String::new();
        if report.blas_compacted {
            hw_tags.push_str(" · CompactBLAS");
        }
        if report.using_vertex_return {
            hw_tags.push_str(" · VertexReturn");
        }
        if report.using_invocation_reorder {
            hw_tags.push_str(" · SER");
        }
        if report.using_indirect_dispatch {
            hw_tags.push_str(" · IndirectRT");
        }
        if report.tlas_update_count > 0 {
            hw_tags.push_str(&format!(
                " · BLAS:{} TLAS:{}",
                report.blas_build_count, report.tlas_update_count
            ));
        }
        self.status_adapter_text.set_text(Some(&format!(
            "{} · {}{}",
            report.adapter_name, report.backend_label, hw_tags
        )));
        self.caps_text.set_text(Some(&caps));
        self.refresh_status_bar();
    }
}
