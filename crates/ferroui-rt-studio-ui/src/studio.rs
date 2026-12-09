//! Complete 3D DCC Workstation built on:
//! - Custom **WinUI 3** dark slate theme (`ferroui-theme-studio`)
//! - **`FerroRibbon`** (4 Production DCC Shelf Ribbon Tabs)
//! - **`FerroDock`** (dockable, resizable, pinnable Outliner / Modeling Toolkit / Viewport / Channel Box / Attribute Editor / Render Settings)
//! - **`TreeDataGrid`** (hierarchical DAG Outliner + Channel Box / Context-Aware Attribute Editor / Render Settings property panels)
//! - Authentic Studio Left Tool Box, Viewport Panel Menu Bar, Time Slider, Script Command Line, and Help/Status Line.

use crate::dock_layout::{
    DOCK_ID_ATTRIBUTE_EDITOR, DOCK_ID_CHANNEL_BOX, DOCK_ID_MODELING_TOOLKIT, DOCK_ID_OUTLINER,
    DOCK_ID_RENDER_SETTINGS, DOCK_ID_VIEWPORT_3D, DOCK_ID_VIEWPORT_NANITE, DOCK_ID_VIEWPORT_OBJ,
    DOCK_ID_VIEWPORT_UIFX, StudioDockWorkspace, StudioWorkspacePreset,
};
use crate::menu_status::{StudioHeaderBars, build_viewport_context_menu};
use crate::outliner::{OutlinerCallbacks, OutlinerPanel};
use crate::property_grid::{
    PropertyRow, build_property_tree_grid, build_property_tree_grid_with_source,
    set_property_grid_sections, slider_editor_cell,
};
use crate::ribbon::{StudioRibbonBar, StudioRibbonCommand};
use crate::timeline::{StudioTimelineBar, TimelineCallbacks};
use crate::viewport::ViewportPresenter;
use crate::viewport_overlay::StudioViewportChrome;
use ferroui_base::input::{
    InputElement, Key, KeyEventArgs, KeyModifiers, MouseButton, PointerCaptureLostEventArgs,
    PointerEventArgs, PointerPressedEventArgs, PointerReleasedEventArgs, PointerWheelEventArgs,
};
use ferroui_base::layout::{HorizontalAlignment, VerticalAlignment};
use ferroui_base::media::{Color, FontWeight, Stretch};
use ferroui_base::threading::DispatcherTimer;
use ferroui_base::{CornerRadius, Rect, Ref, Thickness};
use ferroui_controls::{
    Border, Button, CheckBox, ColumnDefinition, Control, Grid, GridLength, Image, MenuFlyout,
    RowDefinition, ScrollViewer, Slider, StackPanel, TextBlock, TextBox, ToolTip, WrapPanel,
};
use ferroui_nanite::{
    NaniteCamera, NaniteEngine, NanitePresetScene, NaniteRenderConfig, NaniteTelemetry,
    NaniteVisualizationMode,
};
use ferroui_obj::{
    ObjCamera, ObjLoadOptions, ObjRenderConfig, ObjRenderMode, ObjRenderTelemetry, ObjSamplePreset,
    ObjScene, ObjWgpuRenderer, build_sample_obj_scene,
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
use ferroui_theme_studio::icons::{
    ICON_DAG_MESH, ICON_FRAME_ALL, ICON_FRAME_SELECTED, ICON_LAYOUT_CLASSIC, ICON_LAYOUT_LOOKDEV,
    ICON_LAYOUT_MODELING, ICON_LAYOUT_SINGLE, ICON_MOVE, ICON_ROTATE, ICON_SCALE, ICON_SELECT,
    render_vector_icon,
};
use ferroui_theme_studio::tokens::{
    STUDIO_ACCENT, STUDIO_AXIS_X, STUDIO_AXIS_Y, STUDIO_AXIS_Z, STUDIO_BADGE_AMBER,
    STUDIO_BADGE_PURPLE, STUDIO_BORDER_STRONG, STUDIO_BORDER_SUBTLE, STUDIO_BTN_DISABLED,
    STUDIO_BTN_IDLE, STUDIO_CHROME_BG, STUDIO_CHROME_DIM, STUDIO_DANGER, STUDIO_HEADER_BG,
    STUDIO_INPUT_BG, STUDIO_LIVE_GREEN, STUDIO_PANEL_ALT, STUDIO_PANEL_BG, STUDIO_TEXT_BRIGHT,
    STUDIO_TEXT_PRIMARY, STUDIO_TEXT_SECONDARY, STUDIO_VIEWPORT_BG, STUDIO_VIS_OFF, STUDIO_VIS_ON,
    brush,
};
use ferroui_theme_studio::widgets::{
    boxed_text, compact_slider, h_divider, h_strip, label, mono_label, studio_button,
    studio_checkbox, studio_frame_layout, toolbox_icon_button, wrapped_label,
};
use ferroui_treedatagrid_core::{HierarchicalTreeDataGridSource, IndexPath};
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

impl StudioDisplayQuality {
    fn hotkey_num(self) -> u8 {
        match self {
            Self::Draft4 => 4,
            Self::Shaded5 => 5,
            Self::Pbr6 => 6,
            Self::FullGi7 => 7,
        }
    }

    fn from_hotkey(n: u8) -> Self {
        match n {
            4 => Self::Draft4,
            5 => Self::Shaded5,
            7 => Self::FullGi7,
            _ => Self::Pbr6,
        }
    }
}

struct StudioState {
    active_tool: TransformTool,
    display_quality: StudioDisplayQuality,
    active_menu_set: usize,
    active_workspace: StudioWorkspacePreset,
    snap_to_grid: bool,
    show_viewport_hud: bool,
    show_viewport_gizmo: bool,
    show_viewport_axes: bool,
    layer_geom_visible: bool,
    layer_lights_visible: bool,
    engine: StudioRayTracingEngine,
    config: StudioRenderConfig,
    ui_fx_engine: UiRayTracingEffectsEngine,
    ui_fx_params: UiEffectParams,
    nanite_engine: Option<NaniteEngine>,
    nanite_preset: NanitePresetScene,
    nanite_camera: NaniteCamera,
    nanite_config: NaniteRenderConfig,
    nanite_auto_orbit: bool,
    nanite_drag_action: DragAction,
    nanite_last_pointer: Option<(f64, f64)>,
    nanite_last_telemetry: Option<NaniteTelemetry>,
    obj_renderer: Option<ObjWgpuRenderer>,
    obj_preset: ObjSamplePreset,
    obj_camera: ObjCamera,
    obj_config: ObjRenderConfig,
    obj_auto_orbit: bool,
    obj_drag_action: DragAction,
    obj_last_pointer: Option<(f64, f64)>,
    obj_last_telemetry: Option<ObjRenderTelemetry>,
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
    presenter_nanite: RefCell<ViewportPresenter>,
    presenter_obj: RefCell<ViewportPresenter>,
    frame_scratch: RefCell<Vec<u8>>,
    last_badge_text: RefCell<String>,
    last_adapter_text: RefCell<String>,
    last_caps_text: RefCell<String>,
    last_sel_text: RefCell<String>,
    last_cam_text: RefCell<String>,
    header_bars: StudioHeaderBars,
    ribbon_bar: StudioRibbonBar,
    dock: Rc<StudioDockWorkspace>,
    outliner: Rc<OutlinerPanel>,
    viewport_chrome: StudioViewportChrome,
    timeline: Rc<StudioTimelineBar>,

    // Viewports
    viewport_3d_stage: Ref<Border>,
    viewport_3d_image: Ref<Image>,
    viewport_context_menu: Ref<MenuFlyout>,
    viewport_uifx_stage: Ref<Border>,
    viewport_uifx_image: Ref<Image>,
    uifx_bar_lbl: Ref<TextBlock>,
    viewport_nanite_stage: Ref<Border>,
    viewport_nanite_image: Ref<Image>,
    nanite_hud_line1: Ref<TextBlock>,
    nanite_hud_line2: Ref<TextBlock>,
    viewport_obj_stage: Ref<Border>,
    viewport_obj_image: Ref<Image>,
    obj_hud_line1: Ref<TextBlock>,
    obj_hud_line2: Ref<TextBlock>,

    // Left Studio Tool Box & Modeling Toolkit
    toolbox_buttons: Vec<(TransformTool, Ref<Button>)>,
    tb_workspace_buttons: Vec<(StudioWorkspacePreset, Ref<Button>)>,
    mtk_tool_buttons: Vec<(TransformTool, Ref<Button>)>,
    mtk_snap_cb: Ref<CheckBox>,

    // Channel Box & Display Layers controls
    cb_node_header: Ref<TextBlock>,
    cb_visible_cb: Ref<CheckBox>,
    cb_smooth_cb: Ref<CheckBox>,
    layer_geom_vis_btn: Ref<Button>,
    layer_lights_vis_btn: Ref<Button>,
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

    // Attribute Editor Node History Tabs & Context-Aware TreeDataGrid controls
    ae_node_tab_btn: Ref<Button>,
    ae_node_tab_lbl: Ref<TextBlock>,
    ae_section_buttons: Vec<(usize, Ref<Button>)>,
    ae_grid_source: Rc<HierarchicalTreeDataGridSource<PropertyRow>>,
    ae_sec_surface: Rc<PropertyRow>,
    ae_sec_lighting: Rc<PropertyRow>,
    ae_sec_optics: Rc<PropertyRow>,
    ae_sec_virtual_geo: Rc<PropertyRow>,
    ae_sec_mesh: Rc<PropertyRow>,
    ae_last_doc_id: RefCell<String>,
    ae_visible_section_ids: RefCell<Vec<usize>>,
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
    uifx_ior_sl: Ref<Slider>,
    uifx_disp_lbl: Ref<TextBlock>,
    uifx_disp_sl: Ref<Slider>,
    uifx_rough_lbl: Ref<TextBlock>,
    uifx_rough_sl: Ref<Slider>,
    uifx_lz_lbl: Ref<TextBlock>,
    uifx_lz_sl: Ref<Slider>,
    uifx_lrad_lbl: Ref<TextBlock>,
    uifx_lrad_sl: Ref<Slider>,
    uifx_elev_lbl: Ref<TextBlock>,
    uifx_elev_sl: Ref<Slider>,
    uifx_bevel_lbl: Ref<TextBlock>,
    uifx_bevel_sl: Ref<Slider>,
    uifx_gi_lbl: Ref<TextBlock>,
    uifx_gi_sl: Ref<Slider>,

    nanite_vis_buttons: Vec<(NaniteVisualizationMode, Ref<Button>)>,
    nanite_err_lbl: Ref<TextBlock>,
    nanite_swhw_lbl: Ref<TextBlock>,
    nanite_freeze_cb: Ref<CheckBox>,
    nanite_hiz_cb: Ref<CheckBox>,
    nanite_cone_cb: Ref<CheckBox>,
    nanite_orbit_cb: Ref<CheckBox>,

    obj_stats_lbl: Ref<TextBlock>,
    obj_mode_buttons: Vec<(ObjRenderMode, Ref<Button>)>,
    obj_curves_cb: Ref<CheckBox>,
    obj_points_cb: Ref<CheckBox>,
    obj_floor_cb: Ref<CheckBox>,
    obj_orbit_cb: Ref<CheckBox>,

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

    // Script Command Line + Help / Status Line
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
        let nanite_preset = NanitePresetScene::AncientColumnValley;
        let nanite_camera = NaniteCamera::default();
        let nanite_config = NaniteRenderConfig::default();
        let obj_preset = ObjSamplePreset::PbrMaterialShowcase;
        let obj_camera = ObjCamera::default();
        let obj_config = ObjRenderConfig::default();

        let initial_tier = engine.capabilities().best_tier;
        let initial_caps = engine.parity_summary();
        let initial_adapter = engine.capabilities().adapter_summary.clone();

        let state = Rc::new(RefCell::new(StudioState {
            active_tool: TransformTool::Select,
            display_quality: StudioDisplayQuality::Pbr6,
            active_menu_set: 0,
            active_workspace: StudioWorkspacePreset::Classic3D,
            snap_to_grid: false,
            show_viewport_hud: true,
            show_viewport_gizmo: true,
            show_viewport_axes: true,
            layer_geom_visible: true,
            layer_lights_visible: true,
            engine,
            config,
            ui_fx_engine,
            ui_fx_params,
            nanite_engine: None,
            nanite_preset,
            nanite_camera,
            nanite_config,
            nanite_auto_orbit: false,
            nanite_drag_action: DragAction::None,
            nanite_last_pointer: None,
            nanite_last_telemetry: None,
            obj_renderer: None,
            obj_preset,
            obj_camera,
            obj_config,
            obj_auto_orbit: false,
            obj_drag_action: DragAction::None,
            obj_last_pointer: None,
            obj_last_telemetry: None,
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

        // Late-bound weak reference cell so Menu, Status Line, Ribbon, Viewport & Outliner callbacks dispatch straight into `RayTracingStudio`
        let studio_ref: Rc<RefCell<Weak<RayTracingStudio>>> = Rc::new(RefCell::new(Weak::new()));

        // =====================================================================
        // 1. 3-TIER DCC HEADER (Main Menu Bar -> Status Line -> Studio Shelf Ribbon)
        // =====================================================================
        let ribbon_dispatch: Rc<dyn Fn(StudioRibbonCommand)> = {
            let sr = studio_ref.clone();
            Rc::new(move |cmd| {
                if let Some(studio) = sr.borrow().upgrade() {
                    studio.handle_ribbon_command(cmd);
                }
            })
        };
        let header_bars = StudioHeaderBars::new(ribbon_dispatch.clone());
        let ribbon_bar = StudioRibbonBar::new(ribbon_dispatch.clone());
        let viewport_chrome = StudioViewportChrome::new(ribbon_dispatch.clone());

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

        // Modeling Toolkit (classic 3D DCC production toolkit: Transform, Mesh Ops, Primitives, Shaders, OBJ)
        let mtk_stack = StackPanel::new();
        mtk_stack.set_spacing(4.0);

        let make_mtk_btn = |text: &str, cmd: StudioRibbonCommand| -> Ref<Button> {
            let b = studio_button(text);
            b.set_margin(Thickness::new(0.0, 0.0, 3.0, 2.0));
            b.set_padding(Thickness::new(5.0, 2.0, 5.0, 2.0));
            b.set_font_size(10.5);
            let cb = ribbon_dispatch.clone();
            b.click(move |_, _| cb(cmd.clone()));
            b
        };

        // 1. Transform Tools section
        let mtk_transform_body = StackPanel::new();
        mtk_transform_body.set_spacing(3.0);
        let mtk_tools_wrap = WrapPanel::new();
        let mut mtk_tool_buttons = Vec::new();
        for (tool, lbl) in [
            (TransformTool::Select, "Select (Q)"),
            (TransformTool::Translate, "Move (W)"),
            (TransformTool::Rotate, "Rotate (E)"),
            (TransformTool::Scale, "Scale (R)"),
        ] {
            let b = make_mtk_btn(lbl, StudioRibbonCommand::SelectTool(tool));
            mtk_tools_wrap.children().add(b.clone());
            mtk_tool_buttons.push((tool, b));
        }
        mtk_transform_body.children().add(mtk_tools_wrap);

        let mtk_snap_cb = studio_checkbox("Snap to Grid (X)", false);
        mtk_transform_body.children().add(mtk_snap_cb.clone());

        let mtk_xform_ops = WrapPanel::new();
        mtk_xform_ops.children().add(make_mtk_btn(
            "Zero Transform",
            StudioRibbonCommand::ResetTransform,
        ));
        mtk_xform_ops.children().add(make_mtk_btn(
            "Drop to Y=0",
            StudioRibbonCommand::DropToGround,
        ));
        mtk_transform_body.children().add(mtk_xform_ops);
        mtk_stack.children().add(studio_frame_layout(
            "Transform Tools",
            &mtk_transform_body.upcast::<Control>(),
        ));

        // 2. Mesh Operations section
        let mtk_mesh_wrap = WrapPanel::new();
        for (lbl, cmd) in [
            ("Smooth (+1)", StudioRibbonCommand::Subdivide),
            ("Smooth Normals", StudioRibbonCommand::ToggleSmoothNormals),
            ("Duplicate", StudioRibbonCommand::Duplicate),
            ("Delete", StudioRibbonCommand::Delete),
            ("Import Mesh...", StudioRibbonCommand::ImportObjFileDialog),
        ] {
            mtk_mesh_wrap.children().add(make_mtk_btn(lbl, cmd));
        }
        mtk_stack.children().add(studio_frame_layout(
            "Mesh Operations",
            &mtk_mesh_wrap.upcast::<Control>(),
        ));

        // 3. Polygon Primitives section
        let mtk_prim_wrap = WrapPanel::new();
        for (lbl, spec) in [
            ("Cube", PrimitiveSpec::default_cube()),
            ("Sphere", PrimitiveSpec::default_sphere()),
            ("Cylinder", PrimitiveSpec::default_cylinder()),
            ("Cone", PrimitiveSpec::default_cone()),
            ("Torus", PrimitiveSpec::default_torus()),
            ("Prism", PrimitiveSpec::default_prism()),
            ("Capsule", PrimitiveSpec::default_capsule()),
            ("Beveled", PrimitiveSpec::default_beveled_block()),
        ] {
            mtk_prim_wrap
                .children()
                .add(make_mtk_btn(lbl, StudioRibbonCommand::AddPrimitive(spec)));
        }
        mtk_prim_wrap
            .children()
            .add(make_mtk_btn("Point Light", StudioRibbonCommand::AddLight));
        mtk_stack.children().add(studio_frame_layout(
            "Polygon Primitives",
            &mtk_prim_wrap.upcast::<Control>(),
        ));

        // 4. Surface Shaders section
        let mtk_mat_wrap = WrapPanel::new();
        for preset in MaterialPreset::ALL {
            mtk_mat_wrap.children().add(make_mtk_btn(
                preset.label(),
                StudioRibbonCommand::ApplyMaterial(preset),
            ));
        }
        mtk_stack.children().add(studio_frame_layout(
            "Surface Shaders",
            &mtk_mat_wrap.upcast::<Control>(),
        ));

        let modeling_toolkit_scroll = ScrollViewer::new();
        modeling_toolkit_scroll.set_padding(Thickness::uniform(5.0));
        modeling_toolkit_scroll.set_background(Some(brush(STUDIO_PANEL_BG)));
        modeling_toolkit_scroll.set_content(Some(Control::boxed(mtk_stack)));

        // =====================================================================
        // 3. CENTER VIEWPORTS (`persp` 3D Studio Panel + `UI Optics` GPU Panel)
        // =====================================================================
        let viewport_3d_image = Image::new();
        viewport_3d_image.set_stretch(Stretch::Uniform);
        viewport_3d_image.set_horizontal_alignment(HorizontalAlignment::Stretch);
        viewport_3d_image.set_vertical_alignment(VerticalAlignment::Stretch);

        // Layer rendered 3D path-traced Image underneath the hit-test-transparent 3D Canvas overlays
        let vp_stage_layers = Grid::new();
        vp_stage_layers.children().add(viewport_3d_image.clone());
        vp_stage_layers
            .children()
            .add(viewport_chrome.overlay_root.clone());

        let viewport_context_menu = build_viewport_context_menu(ribbon_dispatch.clone());

        let viewport_3d_stage = Border::new();
        viewport_3d_stage.set_background(Some(brush(STUDIO_VIEWPORT_BG)));
        viewport_3d_stage.set_border_brush(Some(brush(Color::from_rgb(0x16, 0x19, 0x1E))));
        viewport_3d_stage.set_border_thickness(Thickness::uniform(1.0));
        viewport_3d_stage.set_clip_to_bounds(true);
        viewport_3d_stage.set_child(Some(vp_stage_layers.upcast::<Control>()));

        let viewport_3d_pane = Grid::new();
        viewport_3d_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        viewport_3d_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        viewport_3d_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::star()));
        Grid::set_row(&viewport_chrome.panel_menu_bar, 0);
        Grid::set_row(&viewport_chrome.icon_toolbar, 1);
        Grid::set_row(&viewport_3d_stage, 2);
        viewport_3d_pane
            .children()
            .add(viewport_chrome.panel_menu_bar.clone());
        viewport_3d_pane
            .children()
            .add(viewport_chrome.icon_toolbar.clone());
        viewport_3d_pane.children().add(viewport_3d_stage.clone());

        // Optical Preview Document Pane
        let uifx_bar_lbl = mono_label(
            "Optical Preview  ·  Move cursor to steer lens & light  ·  Adjust parameters in Attribute Editor",
            10.5,
            STUDIO_TEXT_PRIMARY,
        );
        let uifx_bar = Border::new();
        uifx_bar.set_background(Some(brush(STUDIO_CHROME_BG)));
        uifx_bar.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        uifx_bar.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        uifx_bar.set_padding(Thickness::new(8.0, 3.0, 8.0, 3.0));
        uifx_bar.set_child(Some(uifx_bar_lbl.clone().upcast::<Control>()));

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

        // Virtual Geometry Document Pane
        let nanite_bar = Border::new();
        nanite_bar.set_background(Some(brush(STUDIO_CHROME_BG)));
        nanite_bar.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        nanite_bar.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        nanite_bar.set_padding(Thickness::new(8.0, 3.0, 8.0, 3.0));
        nanite_bar.set_child(Some(
            mono_label(
                "Virtual Geometry  ·  LMB Orbit · Shift+LMB Pan · Wheel Zoom",
                10.5,
                STUDIO_TEXT_PRIMARY,
            )
            .upcast::<Control>(),
        ));

        let viewport_nanite_image = Image::new();
        viewport_nanite_image.set_stretch(Stretch::Uniform);
        viewport_nanite_image.set_horizontal_alignment(HorizontalAlignment::Stretch);
        viewport_nanite_image.set_vertical_alignment(VerticalAlignment::Stretch);

        let nanite_hud_line1 = mono_label(
            "Virtual: --  ·  Rendered: --  ·  SW: -- / HW: -- clusters",
            10.5,
            Color::from_rgb(0xE8, 0xF4, 0xFF),
        );
        let nanite_hud_line2 = mono_label(
            "GPU Indirect · Ready",
            10.0,
            Color::from_rgb(0x8E, 0xD2, 0xF8),
        );
        let nanite_hud_stack = StackPanel::new();
        nanite_hud_stack.set_spacing(2.0);
        nanite_hud_stack.children().add(nanite_hud_line1.clone());
        nanite_hud_stack.children().add(nanite_hud_line2.clone());

        let nanite_hud_pill = Border::new();
        nanite_hud_pill.set_background(Some(brush(Color::from_argb(0xCC, 0x16, 0x1A, 0x22))));
        nanite_hud_pill.set_border_brush(Some(brush(Color::from_argb(0x99, 0x52, 0x85, 0xA6))));
        nanite_hud_pill.set_border_thickness(Thickness::uniform(1.0));
        nanite_hud_pill.set_corner_radius(CornerRadius::uniform(4.0));
        nanite_hud_pill.set_padding(Thickness::new(8.0, 5.0, 8.0, 5.0));
        nanite_hud_pill.set_margin(Thickness::new(10.0, 8.0, 10.0, 8.0));
        nanite_hud_pill.set_horizontal_alignment(HorizontalAlignment::Left);
        nanite_hud_pill.set_vertical_alignment(VerticalAlignment::Top);
        nanite_hud_pill.set_is_hit_test_visible(false);
        nanite_hud_pill.set_child(Some(nanite_hud_stack.upcast::<Control>()));

        let viewport_nanite_overlay_grid = Grid::new();
        viewport_nanite_overlay_grid
            .children()
            .add(viewport_nanite_image.clone());
        viewport_nanite_overlay_grid.children().add(nanite_hud_pill);

        let viewport_nanite_stage = Border::new();
        viewport_nanite_stage.set_background(Some(brush(STUDIO_VIEWPORT_BG)));
        viewport_nanite_stage.set_padding(Thickness::uniform(2.0));
        viewport_nanite_stage.set_child(Some(viewport_nanite_overlay_grid.upcast::<Control>()));

        let viewport_nanite_pane = Grid::new();
        viewport_nanite_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        viewport_nanite_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::star()));
        Grid::set_row(&nanite_bar, 0);
        Grid::set_row(&viewport_nanite_stage, 1);
        viewport_nanite_pane.children().add(nanite_bar);
        viewport_nanite_pane
            .children()
            .add(viewport_nanite_stage.clone());

        // Mesh Viewer Viewport Pane
        let obj_bar = Border::new();
        obj_bar.set_background(Some(brush(STUDIO_CHROME_BG)));
        obj_bar.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        obj_bar.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        obj_bar.set_padding(Thickness::new(8.0, 3.0, 8.0, 3.0));
        obj_bar.set_child(Some(
            mono_label(
                "Mesh Viewer  ·  LMB Orbit · Shift+LMB Pan · Wheel Zoom  ·  Drop .obj/.mtl",
                10.5,
                STUDIO_TEXT_PRIMARY,
            )
            .upcast::<Control>(),
        ));

        let viewport_obj_image = Image::new();
        viewport_obj_image.set_stretch(Stretch::Uniform);
        viewport_obj_image.set_horizontal_alignment(HorizontalAlignment::Stretch);
        viewport_obj_image.set_vertical_alignment(VerticalAlignment::Stretch);

        let obj_hud_line1 = mono_label("Mesh: Ready", 10.5, Color::from_rgb(0xE8, 0xF4, 0xFF));
        let obj_hud_line2 = mono_label(
            "PBR Shaded · Ready",
            10.0,
            Color::from_rgb(0x8E, 0xD2, 0xF8),
        );
        let obj_hud_stack = StackPanel::new();
        obj_hud_stack.set_spacing(2.0);
        obj_hud_stack.children().add(obj_hud_line1.clone());
        obj_hud_stack.children().add(obj_hud_line2.clone());

        let obj_hud_pill = Border::new();
        obj_hud_pill.set_background(Some(brush(Color::from_argb(0xCC, 0x16, 0x1A, 0x22))));
        obj_hud_pill.set_border_brush(Some(brush(Color::from_argb(0x99, 0x52, 0x85, 0xA6))));
        obj_hud_pill.set_border_thickness(Thickness::uniform(1.0));
        obj_hud_pill.set_corner_radius(CornerRadius::uniform(4.0));
        obj_hud_pill.set_padding(Thickness::new(8.0, 5.0, 8.0, 5.0));
        obj_hud_pill.set_margin(Thickness::new(10.0, 8.0, 10.0, 8.0));
        obj_hud_pill.set_horizontal_alignment(HorizontalAlignment::Left);
        obj_hud_pill.set_vertical_alignment(VerticalAlignment::Top);
        obj_hud_pill.set_is_hit_test_visible(false);
        obj_hud_pill.set_child(Some(obj_hud_stack.upcast::<Control>()));

        let viewport_obj_overlay_grid = Grid::new();
        viewport_obj_overlay_grid
            .children()
            .add(viewport_obj_image.clone());
        viewport_obj_overlay_grid.children().add(obj_hud_pill);

        let viewport_obj_stage = Border::new();
        viewport_obj_stage.set_background(Some(brush(STUDIO_VIEWPORT_BG)));
        viewport_obj_stage.set_padding(Thickness::uniform(2.0));
        viewport_obj_stage.set_child(Some(viewport_obj_overlay_grid.upcast::<Control>()));

        let viewport_obj_pane = Grid::new();
        viewport_obj_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        viewport_obj_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::star()));
        Grid::set_row(&obj_bar, 0);
        Grid::set_row(&viewport_obj_stage, 1);
        viewport_obj_pane.children().add(obj_bar);
        viewport_obj_pane.children().add(viewport_obj_stage.clone());

        // =====================================================================
        // 4. RIGHT DOCK — CHANNEL BOX / LAYER EDITOR (TreeDataGrid + Display Layers)
        // =====================================================================
        let cb_node_header = label("pSphere1", 11.0, FontWeight::Bold, STUDIO_TEXT_BRIGHT);
        let cb_title_row = h_strip(5.0);
        cb_title_row
            .children()
            .add(render_vector_icon(ICON_DAG_MESH, 14.0));
        cb_title_row.children().add(cb_node_header.clone());

        let cb_reset_btn = studio_button("Zero");
        let cb_drop_btn = studio_button("Y=0");
        let cb_dup_btn = studio_button("Dup");
        let cb_del_btn = studio_button("Del");
        for b in [
            cb_reset_btn.clone(),
            cb_drop_btn.clone(),
            cb_dup_btn.clone(),
            cb_del_btn.clone(),
        ] {
            b.set_padding(Thickness::new(5.0, 2.0, 5.0, 2.0));
            b.set_font_size(10.0);
        }
        cb_del_btn.set_background(Some(brush(STUDIO_DANGER)));

        let cb_top_grid = Grid::new();
        cb_top_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::star()));
        cb_top_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));
        Grid::set_column(&cb_title_row, 0);
        let cb_actions = h_strip(2.0);
        cb_actions.children().add(cb_reset_btn.clone());
        cb_actions.children().add(cb_drop_btn.clone());
        cb_actions.children().add(cb_dup_btn.clone());
        cb_actions.children().add(cb_del_btn.clone());
        Grid::set_column(&cb_actions, 1);
        cb_top_grid.children().add(cb_title_row);
        cb_top_grid.children().add(cb_actions);

        let cb_header_bar = Border::new();
        cb_header_bar.set_background(Some(brush(STUDIO_HEADER_BG)));
        cb_header_bar.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        cb_header_bar.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        cb_header_bar.set_padding(Thickness::new(6.0, 3.0, 6.0, 3.0));
        cb_header_bar.set_child(Some(cb_top_grid.upcast::<Control>()));

        let pos_x_sl = compact_slider(-6.0, 6.0, 0.0);
        let (pos_x_cell, pos_x_lbl) = slider_editor_cell(pos_x_sl.clone(), "0.00", 46.0);
        let pos_y_sl = compact_slider(-2.0, 6.0, 1.0);
        let (pos_y_cell, pos_y_lbl) = slider_editor_cell(pos_y_sl.clone(), "1.00", 46.0);
        let pos_z_sl = compact_slider(-6.0, 6.0, 0.0);
        let (pos_z_cell, pos_z_lbl) = slider_editor_cell(pos_z_sl.clone(), "0.00", 46.0);

        let rot_x_sl = compact_slider(-180.0, 180.0, 0.0);
        let (rot_x_cell, rot_x_lbl) = slider_editor_cell(rot_x_sl.clone(), "0°", 46.0);
        let rot_y_sl = compact_slider(-180.0, 180.0, 0.0);
        let (rot_y_cell, rot_y_lbl) = slider_editor_cell(rot_y_sl.clone(), "0°", 46.0);
        let rot_z_sl = compact_slider(-180.0, 180.0, 0.0);
        let (rot_z_cell, rot_z_lbl) = slider_editor_cell(rot_z_sl.clone(), "0°", 46.0);

        let scale_sl = compact_slider(0.2, 3.0, 1.0);
        let (scale_cell, scale_lbl) = slider_editor_cell(scale_sl.clone(), "1.00", 46.0);

        let subdiv_sl = compact_slider(0.0, 2.0, 0.0);
        let (subdiv_cell, subdiv_lbl) = slider_editor_cell(subdiv_sl.clone(), "0", 46.0);
        let twist_sl = compact_slider(-180.0, 180.0, 0.0);
        let (twist_cell, twist_lbl) = slider_editor_cell(twist_sl.clone(), "0°", 46.0);
        let taper_sl = compact_slider(-0.8, 0.8, 0.0);
        let (taper_cell, taper_lbl) = slider_editor_cell(taper_sl.clone(), "0.00", 46.0);
        let extrude_sl = compact_slider(0.3, 3.0, 1.0);
        let (extrude_cell, extrude_lbl) = slider_editor_cell(extrude_sl.clone(), "1.00", 46.0);

        let cb_visible_cb = studio_checkbox("Visible", true);
        let cb_smooth_cb = studio_checkbox("Smooth", true);

        let channel_box_grid = build_property_tree_grid(
            "Channel",
            "Value",
            vec![
                PropertyRow::section(
                    "Transform",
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
                    "Inputs",
                    "Poly",
                    vec![
                        PropertyRow::item("Subdivisions", None, subdiv_cell),
                        PropertyRow::item("Twist Angle", None, twist_cell),
                        PropertyRow::item("Taper", None, taper_cell),
                        PropertyRow::item("Extrude Y", None, extrude_cell),
                    ],
                ),
                PropertyRow::section(
                    "Shapes",
                    "DAG",
                    vec![
                        PropertyRow::item("Visibility", None, cb_visible_cb.clone().upcast()),
                        PropertyRow::item("Normals", None, cb_smooth_cb.clone().upcast()),
                    ],
                ),
            ],
            true,
        );

        // Classic 3D DCC Display Layers mini-panel at bottom of Channel Box
        let make_layer_row =
            |name: &str, swatch_color: Color, is_on: bool| -> (Ref<Border>, Ref<Button>) {
                let row = Grid::new();
                row.column_definitions()
                    .add(ColumnDefinition::with_width(GridLength::auto()));
                row.column_definitions()
                    .add(ColumnDefinition::with_width(GridLength::auto()));
                row.column_definitions()
                    .add(ColumnDefinition::with_width(GridLength::auto()));
                row.column_definitions()
                    .add(ColumnDefinition::with_width(GridLength::star()));

                let v_btn = studio_button("V");
                v_btn.set_width(18.0);
                v_btn.set_height(16.0);
                v_btn.set_padding(Thickness::uniform(0.0));
                v_btn.set_font_size(9.0);
                v_btn.set_font_weight(FontWeight::SemiBold);
                v_btn.set_background(Some(brush(if is_on {
                    STUDIO_VIS_ON
                } else {
                    STUDIO_VIS_OFF
                })));

                let r_badge = Border::new();
                r_badge.set_width(16.0);
                r_badge.set_height(16.0);
                r_badge.set_margin(Thickness::new(2.0, 0.0, 5.0, 0.0));
                r_badge.set_background(Some(brush(STUDIO_INPUT_BG)));
                r_badge.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
                r_badge.set_border_thickness(Thickness::uniform(1.0));
                r_badge.set_corner_radius(CornerRadius::uniform(2.0));
                let r_txt = label("P", 9.0, FontWeight::Normal, STUDIO_TEXT_SECONDARY);
                r_txt.set_horizontal_alignment(HorizontalAlignment::Center);
                r_badge.set_child(Some(r_txt.upcast::<Control>()));

                let swatch = Border::new();
                swatch.set_width(10.0);
                swatch.set_height(10.0);
                swatch.set_margin(Thickness::new(0.0, 0.0, 6.0, 0.0));
                swatch.set_background(Some(brush(swatch_color)));
                swatch.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
                swatch.set_border_thickness(Thickness::uniform(1.0));
                swatch.set_corner_radius(CornerRadius::uniform(1.0));
                swatch.set_vertical_alignment(VerticalAlignment::Center);

                let name_lbl = label(name, 10.5, FontWeight::Normal, STUDIO_TEXT_PRIMARY);
                Grid::set_column(&v_btn, 0);
                Grid::set_column(&r_badge, 1);
                Grid::set_column(&swatch, 2);
                Grid::set_column(&name_lbl, 3);
                row.children().add(v_btn.clone());
                row.children().add(r_badge);
                row.children().add(swatch);
                row.children().add(name_lbl);

                let b = Border::new();
                b.set_padding(Thickness::new(6.0, 3.0, 6.0, 3.0));
                b.set_border_brush(Some(brush(STUDIO_BORDER_SUBTLE)));
                b.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
                b.set_background(Some(brush(STUDIO_PANEL_BG)));
                b.set_child(Some(row.upcast::<Control>()));
                (b, v_btn)
            };

        let layers_header = Border::new();
        layers_header.set_background(Some(brush(STUDIO_HEADER_BG)));
        layers_header.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        layers_header.set_border_thickness(Thickness::new(0.0, 1.0, 0.0, 1.0));
        layers_header.set_padding(Thickness::new(6.0, 3.0, 6.0, 3.0));
        layers_header.set_child(Some(
            label(
                "Display Layers",
                10.5,
                FontWeight::SemiBold,
                STUDIO_TEXT_BRIGHT,
            )
            .upcast::<Control>(),
        ));

        let (layer_geom_row, layer_geom_vis_btn) =
            make_layer_row("geometry_Lyr", Color::from_rgb(0x52, 0x85, 0xA6), true);
        let (layer_lights_row, layer_lights_vis_btn) =
            make_layer_row("lighting_Lyr", Color::from_rgb(0xE6, 0xB8, 0x4C), true);

        let layers_stack = StackPanel::new();
        layers_stack.children().add(layers_header);
        layers_stack.children().add(layer_geom_row);
        layers_stack.children().add(layer_lights_row);

        let channel_box_pane = Grid::new();
        channel_box_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        channel_box_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::star()));
        channel_box_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        Grid::set_row(&cb_header_bar, 0);
        Grid::set_row(&channel_box_grid, 1);
        Grid::set_row(&layers_stack, 2);
        channel_box_pane.children().add(cb_header_bar);
        channel_box_pane.children().add(channel_box_grid);
        channel_box_pane.children().add(layers_stack);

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
        let uifx_anim_cb = studio_checkbox("Animate Backdrop", true);
        let uifx_ior_sl = compact_slider(1.05, 2.40, ui_fx_params.ior as f64);
        let (uifx_ior_cell, uifx_ior_lbl) = slider_editor_cell(
            uifx_ior_sl.clone(),
            &format!("{:.2}", ui_fx_params.ior),
            44.0,
        );
        let uifx_disp_sl = compact_slider(0.0, 0.16, ui_fx_params.dispersion as f64);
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

        let nanite_vis_wrap = WrapPanel::new();
        let mut nanite_vis_buttons = Vec::new();
        for mode in NaniteVisualizationMode::ALL {
            let b = studio_button(mode.label());
            b.set_margin(Thickness::new(0.0, 0.0, 3.0, 3.0));
            b.set_padding(Thickness::new(5.0, 2.0, 5.0, 2.0));
            b.set_font_size(10.0);
            nanite_vis_wrap.children().add(b.clone());
            nanite_vis_buttons.push((mode, b));
        }

        let nanite_err_sl = compact_slider(0.25, 6.0, nanite_config.pixel_error_threshold as f64);
        let (nanite_err_cell, nanite_err_lbl) = slider_editor_cell(
            nanite_err_sl.clone(),
            &format!("{:.2}px", nanite_config.pixel_error_threshold),
            44.0,
        );
        let nanite_swhw_sl = compact_slider(4.0, 64.0, nanite_config.sw_hw_threshold_px as f64);
        let (nanite_swhw_cell, nanite_swhw_lbl) = slider_editor_cell(
            nanite_swhw_sl.clone(),
            &format!("{:.0}px", nanite_config.sw_hw_threshold_px),
            44.0,
        );

        let nanite_freeze_cb =
            studio_checkbox("Freeze Culling Camera", nanite_config.freeze_culling_camera);
        let nanite_hiz_cb = studio_checkbox(
            "Temporal Hi-Z Occlusion",
            nanite_config.enable_hiz_occlusion,
        );
        let nanite_cone_cb = studio_checkbox(
            "Cluster Normal-Cone Cull",
            nanite_config.enable_cone_culling,
        );
        let nanite_orbit_cb = studio_checkbox("Auto Orbit Camera", false);

        // Mesh Asset Attribute Editor controls
        let obj_stats_lbl = wrapped_label(
            "No mesh loaded",
            10.5,
            FontWeight::Normal,
            STUDIO_TEXT_PRIMARY,
        );
        let obj_import_btn = studio_button("Import Mesh (.obj)...");
        obj_import_btn.set_padding(Thickness::new(7.0, 3.0, 7.0, 3.0));
        obj_import_btn.set_font_size(10.5);
        obj_import_btn.set_background(Some(brush(STUDIO_ACCENT)));

        let obj_modes_wrap = WrapPanel::new();
        let mut obj_mode_buttons = Vec::new();
        for mode in ObjRenderMode::ALL {
            let b = studio_button(mode.label());
            b.set_margin(Thickness::new(0.0, 0.0, 3.0, 3.0));
            b.set_padding(Thickness::new(5.0, 2.0, 5.0, 2.0));
            b.set_font_size(10.0);
            obj_modes_wrap.children().add(b.clone());
            obj_mode_buttons.push((mode, b));
        }

        let obj_curves_cb =
            studio_checkbox("Polylines & NURBS Curves", obj_config.show_curves_and_lines);
        let obj_points_cb = studio_checkbox("Point Clouds (p)", obj_config.show_points);
        let obj_floor_cb = studio_checkbox("Studio Grid Floor", obj_config.show_studio_floor);
        let obj_orbit_cb = studio_checkbox("Auto Orbit Turntable", false);

        let obj_pipe_wrap = WrapPanel::new();
        let obj_send_rt_btn = studio_button("Send to Scene");
        obj_send_rt_btn.set_margin(Thickness::new(0.0, 0.0, 3.0, 3.0));
        obj_send_rt_btn.set_padding(Thickness::new(6.0, 2.0, 6.0, 2.0));
        obj_send_rt_btn.set_font_size(10.0);
        let obj_send_nanite1_btn = studio_button("Virtual 1x");
        obj_send_nanite1_btn.set_margin(Thickness::new(0.0, 0.0, 3.0, 3.0));
        obj_send_nanite1_btn.set_padding(Thickness::new(6.0, 2.0, 6.0, 2.0));
        obj_send_nanite1_btn.set_font_size(10.0);
        let obj_send_nanite64_btn = studio_button("Virtual 64x");
        obj_send_nanite64_btn.set_margin(Thickness::new(0.0, 0.0, 3.0, 3.0));
        obj_send_nanite64_btn.set_padding(Thickness::new(6.0, 2.0, 6.0, 2.0));
        obj_send_nanite64_btn.set_font_size(10.0);
        let obj_send_nanite256_btn = studio_button("Virtual 256x");
        obj_send_nanite256_btn.set_margin(Thickness::new(0.0, 0.0, 3.0, 3.0));
        obj_send_nanite256_btn.set_padding(Thickness::new(6.0, 2.0, 6.0, 2.0));
        obj_send_nanite256_btn.set_font_size(10.0);
        obj_pipe_wrap.children().add(obj_send_rt_btn.clone());
        obj_pipe_wrap.children().add(obj_send_nanite1_btn.clone());
        obj_pipe_wrap.children().add(obj_send_nanite64_btn.clone());
        obj_pipe_wrap.children().add(obj_send_nanite256_btn.clone());

        let ae_sec_surface = PropertyRow::section(
            "Surface Shader",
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
        );
        let ae_sec_lighting = PropertyRow::section(
            "Lighting & Sky",
            "Env",
            vec![
                PropertyRow::item("Light Rigs", None, light_rigs_wrap.upcast()),
                PropertyRow::item("Sun Elevation", None, sun_elev_cell),
                PropertyRow::item("Sun Azimuth", None, sun_azim_cell),
                PropertyRow::item("Sun Intensity", None, sun_int_cell),
                PropertyRow::item("Sun Softness", None, sun_rad_cell),
                PropertyRow::item("Sky Ambient", None, amb_int_cell),
                PropertyRow::item("Key Light", None, pt_int_cell),
                PropertyRow::item("Key Height Y", None, pt_y_cell),
            ],
        );
        let ae_sec_optics = PropertyRow::section(
            "Optical Shader",
            "FX",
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
        );
        let ae_sec_virtual_geo = PropertyRow::section(
            "Virtual Geometry",
            "LOD",
            vec![
                PropertyRow::item("View Mode", None, nanite_vis_wrap.upcast()),
                PropertyRow::item("LOD Error", None, nanite_err_cell),
                PropertyRow::item("SW/HW Split", None, nanite_swhw_cell),
                PropertyRow::item("Freeze Cull", None, nanite_freeze_cb.clone().upcast()),
                PropertyRow::item("Hi-Z Occl", None, nanite_hiz_cb.clone().upcast()),
                PropertyRow::item("Cone Cull", None, nanite_cone_cb.clone().upcast()),
                PropertyRow::item("Turntable", None, nanite_orbit_cb.clone().upcast()),
            ],
        );
        let ae_sec_mesh = PropertyRow::section(
            "Mesh Asset",
            "I/O",
            vec![
                PropertyRow::item("Active Asset", None, obj_stats_lbl.clone().upcast()),
                PropertyRow::item("Load File", None, obj_import_btn.clone().upcast()),
                PropertyRow::item("Shading Mode", None, obj_modes_wrap.upcast()),
                PropertyRow::item("Curves / l", None, obj_curves_cb.clone().upcast()),
                PropertyRow::item("Points / p", None, obj_points_cb.clone().upcast()),
                PropertyRow::item("Studio Floor", None, obj_floor_cb.clone().upcast()),
                PropertyRow::item("Turntable", None, obj_orbit_cb.clone().upcast()),
                PropertyRow::item("Pipeline", None, obj_pipe_wrap.upcast()),
            ],
        );

        // Start Attribute Editor cleanly scoped to the default `persp` viewport (Surface + Lighting only!)
        let (attribute_editor_grid, ae_grid_source) = build_property_tree_grid_with_source(
            "Attribute",
            "Control",
            vec![ae_sec_surface.clone(), ae_sec_lighting.clone()],
            true,
        );

        // Classic Attribute Editor Node-History Tab Strip (dynamically scoped to the active viewport)
        let ae_tab_strip = h_strip(2.0);
        let ae_node_tab_lbl = label("pSphere1", 10.0, FontWeight::SemiBold, STUDIO_TEXT_BRIGHT);
        let ae_node_tab_btn = studio_button("");
        ae_node_tab_btn.set_content(Some(Control::boxed(ae_node_tab_lbl.clone())));
        ae_node_tab_btn.set_padding(Thickness::new(6.0, 2.0, 6.0, 2.0));
        ae_node_tab_btn.set_background(Some(brush(STUDIO_ACCENT)));
        ae_tab_strip.children().add(ae_node_tab_btn.clone());

        let mut ae_section_buttons = Vec::new();
        for (sec_idx, title) in [
            (0usize, "Surface"),
            (1usize, "Lighting"),
            (2usize, "Optical"),
            (3usize, "Virtual Geo"),
            (4usize, "Mesh"),
        ] {
            let b = studio_button(title);
            b.set_padding(Thickness::new(5.0, 2.0, 5.0, 2.0));
            b.set_font_size(10.0);
            if sec_idx >= 2 {
                b.set_is_visible(false);
            }
            ae_tab_strip.children().add(b.clone());
            ae_section_buttons.push((sec_idx, b));
        }

        let ae_tabs_bar = Border::new();
        ae_tabs_bar.set_background(Some(brush(STUDIO_CHROME_DIM)));
        ae_tabs_bar.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        ae_tabs_bar.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        ae_tabs_bar.set_padding(Thickness::new(4.0, 3.0, 4.0, 3.0));
        ae_tabs_bar.set_child(Some(ae_tab_strip.upcast::<Control>()));

        let attribute_editor_pane = Grid::new();
        attribute_editor_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        attribute_editor_pane
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::star()));
        Grid::set_row(&ae_tabs_bar, 0);
        Grid::set_row(&attribute_editor_grid, 1);
        attribute_editor_pane.children().add(ae_tabs_bar);
        attribute_editor_pane.children().add(attribute_editor_grid);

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
            b.set_margin(Thickness::new(0.0, 0.0, 2.0, 2.0));
            b.set_padding(Thickness::new(4.5, 2.0, 4.5, 2.0));
            b.set_font_size(10.0);
            tier_wrap.children().add(b.clone());
            tier_buttons.push((pref, b));
        }

        let res_wrap = WrapPanel::new();
        let mut res_buttons = Vec::new();
        for (w, h) in [(480, 300), (640, 400), (800, 500), (1024, 640), (1280, 720)] {
            let b = studio_button(&format!("{w}×{h}"));
            b.set_margin(Thickness::new(0.0, 0.0, 2.0, 2.0));
            b.set_padding(Thickness::new(4.5, 2.0, 4.5, 2.0));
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

        let accum_cb = studio_checkbox("Progressive Accum", config.enable_accumulation);
        let shadows_cb = studio_checkbox("Soft Shadows", config.enable_shadows);
        let reflections_cb = studio_checkbox("Reflections / Refract", config.enable_reflections);
        let ao_cb = studio_checkbox("Ambient Occlusion / GI", config.enable_ambient_occlusion);

        let caps_text = wrapped_label(
            &initial_caps,
            10.0,
            FontWeight::Normal,
            STUDIO_TEXT_SECONDARY,
        );
        let caps_card = studio_frame_layout("Hardware Capabilities", &caps_text);

        let render_settings_grid = build_property_tree_grid(
            "Setting",
            "Value",
            vec![
                PropertyRow::section(
                    "Render Engine",
                    "Ray",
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
                    "Color & Camera",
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
                    "Ray Features",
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
        caps_card.set_margin(Thickness::new(6.0, 4.0, 6.0, 6.0));
        render_settings_pane.children().add(render_settings_grid);
        render_settings_pane.children().add(caps_card);

        // =====================================================================
        // 7. FERRODOCK WORKSPACE (DockControl hosting all 7 dockable Studio panes)
        // =====================================================================
        let mut dock_views: HashMap<String, Ref<Control>> = HashMap::new();
        dock_views.insert(DOCK_ID_OUTLINER.to_owned(), outliner.root().upcast());
        dock_views.insert(
            DOCK_ID_MODELING_TOOLKIT.to_owned(),
            modeling_toolkit_scroll.upcast(),
        );
        dock_views.insert(DOCK_ID_VIEWPORT_3D.to_owned(), viewport_3d_pane.upcast());
        dock_views.insert(
            DOCK_ID_VIEWPORT_UIFX.to_owned(),
            viewport_uifx_pane.upcast(),
        );
        dock_views.insert(
            DOCK_ID_VIEWPORT_NANITE.to_owned(),
            viewport_nanite_pane.upcast(),
        );
        dock_views.insert(DOCK_ID_VIEWPORT_OBJ.to_owned(), viewport_obj_pane.upcast());
        dock_views.insert(DOCK_ID_CHANNEL_BOX.to_owned(), channel_box_pane.upcast());
        dock_views.insert(
            DOCK_ID_ATTRIBUTE_EDITOR.to_owned(),
            attribute_editor_pane.upcast(),
        );
        dock_views.insert(
            DOCK_ID_RENDER_SETTINGS.to_owned(),
            render_settings_pane.upcast(),
        );
        let dock = StudioDockWorkspace::new(dock_views);

        // =====================================================================
        // 8. LEFT TOOL BOX (38px vertical rail: Vector Q/W/E/R + Quick Layouts + Frame)
        // =====================================================================
        let toolbox_stack = StackPanel::new();
        toolbox_stack.set_spacing(4.0);
        toolbox_stack.set_horizontal_alignment(HorizontalAlignment::Center);

        let mut toolbox_buttons = Vec::new();
        for (tool, icon_spec, tip) in [
            (TransformTool::Select, ICON_SELECT, "Select Tool (Q)"),
            (TransformTool::Translate, ICON_MOVE, "Move Tool (W)"),
            (TransformTool::Rotate, ICON_ROTATE, "Rotate Tool (E)"),
            (TransformTool::Scale, ICON_SCALE, "Scale Tool (R)"),
        ] {
            let b = toolbox_icon_button(icon_spec, 17.0, tip);
            toolbox_stack.children().add(b.clone());
            toolbox_buttons.push((tool, b));
        }
        toolbox_stack.children().add(h_divider());

        let tb_ws_classic = toolbox_icon_button(ICON_LAYOUT_CLASSIC, 17.0, "Workspace: Classic");
        let tb_ws_modeling = toolbox_icon_button(ICON_LAYOUT_MODELING, 17.0, "Workspace: Modeling");
        let tb_ws_render = toolbox_icon_button(ICON_LAYOUT_LOOKDEV, 17.0, "Workspace: Rendering");
        let tb_ws_expert = toolbox_icon_button(ICON_LAYOUT_SINGLE, 17.0, "Workspace: Expert");
        let tb_workspace_buttons = vec![
            (StudioWorkspacePreset::Classic3D, tb_ws_classic.clone()),
            (
                StudioWorkspacePreset::ModelingStandard,
                tb_ws_modeling.clone(),
            ),
            (
                StudioWorkspacePreset::RenderingLookDev,
                tb_ws_render.clone(),
            ),
            (StudioWorkspacePreset::ExpertViewport, tb_ws_expert.clone()),
        ];
        toolbox_stack.children().add(tb_ws_classic.clone());
        toolbox_stack.children().add(tb_ws_modeling.clone());
        toolbox_stack.children().add(tb_ws_render.clone());
        toolbox_stack.children().add(tb_ws_expert.clone());
        toolbox_stack.children().add(h_divider());

        let tb_frame_btn = toolbox_icon_button(ICON_FRAME_SELECTED, 16.0, "Frame Selected (F)");
        let tb_fit_btn = toolbox_icon_button(ICON_FRAME_ALL, 16.0, "Frame All (A)");
        toolbox_stack.children().add(tb_frame_btn.clone());
        toolbox_stack.children().add(tb_fit_btn.clone());

        let left_toolbox = Border::new();
        left_toolbox.set_width(36.0);
        left_toolbox.set_background(Some(brush(STUDIO_CHROME_BG)));
        left_toolbox.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        left_toolbox.set_border_thickness(Thickness::new(0.0, 0.0, 1.0, 0.0));
        left_toolbox.set_padding(Thickness::new(2.0, 5.0, 2.0, 5.0));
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
        // 9. BOTTOM TIME SLIDER + RANGE SLIDER + SCRIPT COMMAND LINE + HELP / STATUS LINE
        // =====================================================================
        let timeline = StudioTimelineBar::new(TimelineCallbacks {
            on_scrub_frame: {
                let sr = studio_ref.clone();
                Rc::new(move |frame| {
                    if let Some(studio) = sr.borrow().upgrade() {
                        studio.scrub_timeline_to(frame);
                    }
                })
            },
            on_toggle_play: {
                let sr = studio_ref.clone();
                Rc::new(move || {
                    if let Some(studio) = sr.borrow().upgrade() {
                        studio.handle_ribbon_command(StudioRibbonCommand::ToggleRealtimePlay);
                    }
                })
            },
            on_step: {
                let sr = studio_ref.clone();
                Rc::new(move |delta| {
                    if let Some(studio) = sr.borrow().upgrade() {
                        let cur = studio
                            .state
                            .try_borrow()
                            .map(|st| st.timeline_frame)
                            .unwrap_or(1.0);
                        studio.scrub_timeline_to((cur + delta).clamp(1.0, 120.0));
                    }
                })
            },
            on_jump_start: {
                let sr = studio_ref.clone();
                Rc::new(move || {
                    if let Some(studio) = sr.borrow().upgrade() {
                        studio.scrub_timeline_to(1.0);
                    }
                })
            },
            on_jump_end: {
                let sr = studio_ref.clone();
                Rc::new(move || {
                    if let Some(studio) = sr.borrow().upgrade() {
                        studio.scrub_timeline_to(120.0);
                    }
                })
            },
            on_set_key: {
                let sr = studio_ref.clone();
                Rc::new(move |frame| {
                    if let Some(studio) = sr.borrow().upgrade() {
                        studio.cmd_result_lbl.set_text(Some(&format!(
                            "// Result: setKeyframe -t {frame} (active transform)"
                        )));
                    }
                })
            },
        });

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
        cmd_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));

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

        let cmd_result_lbl = mono_label("// Ready", 10.5, STUDIO_TEXT_SECONDARY);
        let cmd_result_well = Border::new();
        cmd_result_well.set_background(Some(brush(STUDIO_INPUT_BG)));
        cmd_result_well.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        cmd_result_well.set_border_thickness(Thickness::uniform(1.0));
        cmd_result_well.set_padding(Thickness::new(6.0, 2.0, 6.0, 2.0));
        cmd_result_well.set_child(Some(cmd_result_lbl.clone().upcast::<Control>()));
        Grid::set_column(&cmd_result_well, 3);
        cmd_grid.children().add(cmd_result_well);

        let cmd_help_btn = studio_button("?");
        cmd_help_btn.set_width(22.0);
        cmd_help_btn.set_height(22.0);
        cmd_help_btn.set_margin(Thickness::new(6.0, 0.0, 0.0, 0.0));
        cmd_help_btn.set_padding(Thickness::uniform(0.0));
        cmd_help_btn.set_font_size(11.0);
        ToolTip::set_tip(&cmd_help_btn, Some(boxed_text("Script Command Reference")));
        Grid::set_column(&cmd_help_btn, 4);
        cmd_grid.children().add(cmd_help_btn.clone());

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
        let telemetry_text = mono_label("Initializing renderer...", 10.5, STUDIO_TEXT_PRIMARY);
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

        let status_adapter_text = mono_label(&initial_adapter, 10.5, STUDIO_TEXT_SECONDARY);
        Grid::set_column(&status_adapter_text, 3);
        status_grid.children().add(status_adapter_text.clone());

        let status_bar = Border::new();
        status_bar.set_background(Some(brush(STUDIO_CHROME_BG)));
        status_bar.set_padding(Thickness::new(8.0, 2.5, 8.0, 2.5));
        status_bar.set_child(Some(status_grid.upcast::<Control>()));

        // =====================================================================
        // ROOT SHELL GRID:
        //   0: Main Menu Bar
        //   1: Status Line
        //   2: Studio Shelf Ribbon
        //   3: [Left Tool Box | FerroDock Workspace]
        //   4: Time Slider + Range Slider
        //   5: Script Command Line
        //   6: Help & Telemetry Status Bar
        // =====================================================================
        let root_grid = Grid::new();
        for h in [
            GridLength::auto(),
            GridLength::auto(),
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

        Grid::set_row(&header_bars.menu_bar_host, 0);
        Grid::set_row(&header_bars.status_line_host, 1);
        Grid::set_row(&ribbon_host, 2);
        Grid::set_row(&workspace_grid, 3);
        Grid::set_row(&timeline.root, 4);
        Grid::set_row(&cmd_bar, 5);
        Grid::set_row(&status_bar, 6);
        root_grid.children().add(header_bars.menu_bar_host.clone());
        root_grid
            .children()
            .add(header_bars.status_line_host.clone());
        root_grid.children().add(ribbon_host);
        root_grid.children().add(workspace_grid);
        root_grid.children().add(timeline.root.clone());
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
            presenter_nanite: RefCell::new(ViewportPresenter::new()),
            presenter_obj: RefCell::new(ViewportPresenter::new()),
            frame_scratch: RefCell::new(Vec::new()),
            last_badge_text: RefCell::new(initial_tier.display_name().to_owned()),
            last_adapter_text: RefCell::new(initial_adapter),
            last_caps_text: RefCell::new(initial_caps),
            last_sel_text: RefCell::new("Selected: None".to_owned()),
            last_cam_text: RefCell::new(String::new()),
            header_bars,
            ribbon_bar,
            dock,
            outliner,
            viewport_chrome,
            timeline,
            viewport_3d_stage,
            viewport_3d_image,
            viewport_context_menu,
            viewport_uifx_stage,
            viewport_uifx_image,
            uifx_bar_lbl,
            viewport_nanite_stage,
            viewport_nanite_image,
            nanite_hud_line1,
            nanite_hud_line2,
            viewport_obj_stage,
            viewport_obj_image,
            obj_hud_line1,
            obj_hud_line2,
            toolbox_buttons,
            tb_workspace_buttons,
            mtk_tool_buttons,
            mtk_snap_cb,
            cb_node_header,
            cb_visible_cb,
            cb_smooth_cb,
            layer_geom_vis_btn,
            layer_lights_vis_btn,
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
            ae_node_tab_btn,
            ae_node_tab_lbl,
            ae_section_buttons,
            ae_grid_source,
            ae_sec_surface,
            ae_sec_lighting,
            ae_sec_optics,
            ae_sec_virtual_geo,
            ae_sec_mesh,
            ae_last_doc_id: RefCell::new(DOCK_ID_VIEWPORT_3D.to_owned()),
            ae_visible_section_ids: RefCell::new(vec![0, 1]),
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
            uifx_ior_sl: uifx_ior_sl.clone(),
            uifx_disp_lbl,
            uifx_disp_sl: uifx_disp_sl.clone(),
            uifx_rough_lbl,
            uifx_rough_sl: uifx_rough_sl.clone(),
            uifx_lz_lbl,
            uifx_lz_sl: uifx_lz_sl.clone(),
            uifx_lrad_lbl,
            uifx_lrad_sl: uifx_lrad_sl.clone(),
            uifx_elev_lbl,
            uifx_elev_sl: uifx_elev_sl.clone(),
            uifx_bevel_lbl,
            uifx_bevel_sl: uifx_bevel_sl.clone(),
            uifx_gi_lbl,
            uifx_gi_sl: uifx_gi_sl.clone(),
            nanite_vis_buttons,
            nanite_err_lbl,
            nanite_swhw_lbl,
            nanite_freeze_cb,
            nanite_hiz_cb,
            nanite_cone_cb,
            nanite_orbit_cb,
            obj_stats_lbl,
            obj_mode_buttons,
            obj_curves_cb,
            obj_points_cb,
            obj_floor_cb,
            obj_orbit_cb,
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
        // Display Layers, Attribute Editor Tabs, Script Command Line, and TreeDataGrid property editors.
        studio.wire_all_controls(
            cb_reset_btn,
            cb_drop_btn,
            cb_dup_btn,
            cb_del_btn,
            mat_preset_buttons,
            light_rig_buttons,
            tb_ws_classic,
            tb_ws_modeling,
            tb_ws_render,
            tb_ws_expert,
            tb_frame_btn,
            tb_fit_btn,
            cmd_run_btn,
            cmd_help_btn,
            uifx_ior_sl,
            uifx_disp_sl,
            uifx_rough_sl,
            uifx_lz_sl,
            uifx_lrad_sl,
            uifx_elev_sl,
            uifx_bevel_sl,
            uifx_gi_sl,
            nanite_err_sl,
            nanite_swhw_sl,
            obj_import_btn,
            obj_send_rt_btn,
            obj_send_nanite1_btn,
            obj_send_nanite64_btn,
            obj_send_nanite256_btn,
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

    /// Focus the Virtual Geometry workspace, optionally switching preset and view mode.
    pub fn focus_nanite_workspace(
        self: &Rc<Self>,
        preset: Option<NanitePresetScene>,
        vis_mode: Option<NaniteVisualizationMode>,
    ) {
        if let Some(p) = preset {
            self.handle_ribbon_command(StudioRibbonCommand::LoadNaniteScene(p));
        } else {
            self.handle_ribbon_command(StudioRibbonCommand::ApplyWorkspace(
                StudioWorkspacePreset::NaniteVirtualGeo,
            ));
        }
        if let Some(m) = vis_mode {
            self.handle_ribbon_command(StudioRibbonCommand::SetNaniteVisMode(m));
        }
        self.ribbon_bar.select_tab_index(3);
        self.refresh_chrome_states();
    }

    /// Focus the Mesh Viewer workspace, optionally loading a built-in sample.
    pub fn focus_obj_workspace(self: &Rc<Self>, preset: Option<ObjSamplePreset>) {
        if let Some(p) = preset {
            self.handle_ribbon_command(StudioRibbonCommand::LoadObjSample(p));
        } else {
            self.handle_ribbon_command(StudioRibbonCommand::ApplyWorkspace(
                StudioWorkspacePreset::WavefrontObjStudio,
            ));
        }
        self.ribbon_bar.select_tab_index(3);
        self.refresh_chrome_states();
    }

    /// Load an arbitrary parsed Wavefront [`ObjScene`] into the Mesh Viewer viewport and focus it.
    pub fn load_obj_scene_into_studio(self: &Rc<Self>, scene: ObjScene) {
        let (name, tris, subs, mats, texs, curves, pts) = (
            scene.name.clone(),
            scene.stats.triangle_count,
            scene.submeshes.len(),
            scene.materials.len(),
            scene.textures.len(),
            scene.polylines.len(),
            scene.stats.point_count,
        );
        let cam = ObjCamera::frame_bounds(scene.bounds_min, scene.bounds_max);
        {
            let mut st = self.state.borrow_mut();
            if let Some(r) = st.obj_renderer.as_mut() {
                r.set_scene(scene);
            } else {
                st.obj_renderer = Some(ObjWgpuRenderer::new(scene));
            }
            st.obj_camera = cam;
            st.active_menu_set = 3;
            st.active_workspace = StudioWorkspacePreset::WavefrontObjStudio;
        }
        self.dock.focus_document(DOCK_ID_VIEWPORT_OBJ);
        self.dock.focus_right_tab(DOCK_ID_ATTRIBUTE_EDITOR);
        self.ribbon_bar.select_tab_index(3);
        self.obj_stats_lbl.set_text(Some(&format!(
            "{name} ({tris} tris, {subs} sub, {mats} mtl, {texs} tex)"
        )));
        self.cmd_result_lbl
            .set_foreground(Some(brush(STUDIO_LIVE_GREEN)));
        self.cmd_result_lbl.set_text(Some(&format!(
            "// Result: Loaded mesh '{name}' ({tris} tris, {subs} submeshes, {mats} mtls, {texs} tex, {curves} curves, {pts} pts)"
        )));
        self.refresh_chrome_states();
        self.render_one_step(false);
    }

    /// Open a native OS file picker on Desktop or HTML5 `<input type="file">` picker in Browser.
    fn trigger_obj_file_import(self: &Rc<Self>) {
        #[cfg(target_os = "emscripten")]
        {
            let opened = browser_obj_bridge::open_file_picker();
            self.cmd_result_lbl
                .set_foreground(Some(brush(STUDIO_LIVE_GREEN)));
            self.cmd_result_lbl.set_text(Some(if opened {
                "// Select .obj (plus optional .mtl & texture images) or drag-and-drop files onto the window"
            } else {
                "// Drop .obj + .mtl + texture files directly onto the browser viewport"
            }));
        }

        #[cfg(not(target_os = "emscripten"))]
        {
            match pick_desktop_obj_file() {
                Ok(Some(path)) => {
                    match ferroui_obj::load_obj_file(&path, ObjLoadOptions::default()) {
                        Ok(scene) => self.load_obj_scene_into_studio(scene),
                        Err(err) => {
                            self.cmd_result_lbl
                                .set_foreground(Some(brush(STUDIO_AXIS_X)));
                            self.cmd_result_lbl
                                .set_text(Some(&format!("// Error loading OBJ: {err}")));
                        }
                    }
                }
                Ok(None) => {
                    self.cmd_result_lbl
                        .set_foreground(Some(brush(STUDIO_TEXT_SECONDARY)));
                    self.cmd_result_lbl.set_text(Some(
                        "// OBJ import cancelled (tip: run 'loadobj <path>' in Command Line)",
                    ));
                }
                Err(err) => {
                    self.cmd_result_lbl
                        .set_foreground(Some(brush(STUDIO_AXIS_X)));
                    self.cmd_result_lbl.set_text(Some(&format!(
                        "// File picker unavailable ({err}); use 'loadobj /path/to/model.obj' below"
                    )));
                }
            }
        }
    }

    /// Poll pending Browser drag-and-drop / `<input type="file">` OBJ uploads on `emscripten`.
    #[cfg(target_os = "emscripten")]
    fn poll_browser_obj_import(&self) {
        if !browser_obj_bridge::has_pending_import() {
            return;
        }
        let name = browser_obj_bridge::pending_name();
        let obj_val = browser_obj_bridge::pending_obj_bytes();
        let mut obj_bytes = Vec::new();
        if !obj_val.is_null() && !obj_val.is_undefined() {
            let arr = js_sys::Uint8Array::new(&obj_val);
            obj_bytes.resize(arr.length() as usize, 0);
            arr.copy_to(&mut obj_bytes);
        }
        let mut resolver = ferroui_obj::MemoryAssetResolver::new();
        let mtl_count = browser_obj_bridge::pending_mtl_count();
        for i in 0..mtl_count {
            let mname = browser_obj_bridge::pending_mtl_name(i);
            let mtext = browser_obj_bridge::pending_mtl_text(i);
            if !mname.is_empty() {
                resolver.insert_text(mname, mtext);
            }
        }
        let tex_count = browser_obj_bridge::pending_tex_count();
        for i in 0..tex_count {
            let tname = browser_obj_bridge::pending_tex_name(i);
            let w = browser_obj_bridge::pending_tex_width(i);
            let h = browser_obj_bridge::pending_tex_height(i);
            let val = browser_obj_bridge::pending_tex_rgba(i);
            if !tname.is_empty() && w > 0 && h > 0 && !val.is_null() && !val.is_undefined() {
                let arr = js_sys::Uint8Array::new(&val);
                let mut rgba8 = vec![0u8; arr.length() as usize];
                arr.copy_to(&mut rgba8);
                if rgba8.len() == (w as usize) * (h as usize) * 4 {
                    resolver.insert_texture(
                        tname.clone(),
                        ferroui_obj::ObjTexture {
                            name: tname,
                            width: w,
                            height: h,
                            rgba8,
                            srgb: true,
                        },
                    );
                }
            }
        }
        browser_obj_bridge::clear_pending();

        if obj_bytes.is_empty() {
            return;
        }
        let scene = match ferroui_obj::parse_obj_bytes(
            &name,
            &obj_bytes,
            Some(&resolver),
            ObjLoadOptions::default(),
        ) {
            Ok(s) => s,
            Err(err) => {
                self.cmd_result_lbl
                    .set_foreground(Some(brush(STUDIO_AXIS_X)));
                self.cmd_result_lbl.set_text(Some(&format!(
                    "// Error parsing browser OBJ '{name}': {err}"
                )));
                return;
            }
        };
        let (tris, subs, mats, texs) = (
            scene.stats.triangle_count,
            scene.submeshes.len(),
            scene.materials.len(),
            scene.textures.len(),
        );
        let cam = ObjCamera::frame_bounds(scene.bounds_min, scene.bounds_max);
        if let Ok(mut st) = self.state.try_borrow_mut() {
            if let Some(r) = st.obj_renderer.as_mut() {
                r.set_scene(scene);
            } else {
                st.obj_renderer = Some(ObjWgpuRenderer::new(scene));
            }
            st.obj_camera = cam;
            st.active_menu_set = 3;
            st.active_workspace = StudioWorkspacePreset::WavefrontObjStudio;
        }
        self.dock.focus_document(DOCK_ID_VIEWPORT_OBJ);
        self.dock.focus_right_tab(DOCK_ID_ATTRIBUTE_EDITOR);
        self.ribbon_bar.select_tab_index(3);
        self.obj_stats_lbl.set_text(Some(&format!(
            "{name} ({tris} tris, {subs} sub, {mats} mtl, {texs} tex)"
        )));
        self.cmd_result_lbl
            .set_foreground(Some(brush(STUDIO_LIVE_GREEN)));
        self.cmd_result_lbl.set_text(Some(&format!(
            "// Result: Imported mesh '{name}' ({tris} tris, {mats} mtls, {texs} tex)"
        )));
        self.refresh_chrome_states();
        self.render_one_step(false);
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
            StudioRibbonCommand::SetDisplayQuality(q) => {
                self.apply_display_quality(StudioDisplayQuality::from_hotkey(q));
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
            StudioRibbonCommand::ToggleShadows => {
                {
                    let mut st = self.state.borrow_mut();
                    st.config.enable_shadows = !st.config.enable_shadows;
                    st.engine.reset_accumulation();
                }
                self.sync_inspector_from_document();
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::ToggleReflections => {
                {
                    let mut st = self.state.borrow_mut();
                    st.config.enable_reflections = !st.config.enable_reflections;
                    st.engine.reset_accumulation();
                }
                self.sync_inspector_from_document();
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::ToggleAo => {
                {
                    let mut st = self.state.borrow_mut();
                    st.config.enable_ambient_occlusion = !st.config.enable_ambient_occlusion;
                    st.engine.reset_accumulation();
                }
                self.sync_inspector_from_document();
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::ToggleSnapGrid => {
                let enabled = {
                    let mut st = self.state.borrow_mut();
                    st.snap_to_grid = !st.snap_to_grid;
                    st.snap_to_grid
                };
                self.cmd_result_lbl.set_text(Some(if enabled {
                    "// Result: Grid Snap Enabled (0.25 unit increment)"
                } else {
                    "// Result: Grid Snap Disabled"
                }));
                self.refresh_chrome_states();
            }
            StudioRibbonCommand::ToggleSmoothNormals => {
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(n) = st.engine.document.selected_node_mut() {
                        n.modifiers.smooth_shading = !n.modifiers.smooth_shading;
                    }
                    st.engine.sync_full_scene();
                }
                self.sync_inspector_from_document();
                self.render_one_step(false);
            }
            StudioRibbonCommand::ToggleViewportHud => {
                self.state.borrow_mut().show_viewport_hud = !self.state.borrow().show_viewport_hud;
                self.refresh_viewport_overlays();
            }
            StudioRibbonCommand::ToggleViewportGizmo => {
                self.state.borrow_mut().show_viewport_gizmo =
                    !self.state.borrow().show_viewport_gizmo;
                self.refresh_viewport_overlays();
            }
            StudioRibbonCommand::ToggleViewportAxes => {
                self.state.borrow_mut().show_viewport_axes =
                    !self.state.borrow().show_viewport_axes;
                self.refresh_viewport_overlays();
            }
            StudioRibbonCommand::ResetAccumulation => {
                self.state.borrow_mut().engine.reset_accumulation();
                self.render_one_step(false);
            }
            StudioRibbonCommand::LoadScene(preset) => {
                self.load_preset_scene(preset);
            }
            StudioRibbonCommand::SelectUiFxMode(mode) => {
                let p = UiEffectParams::for_mode(mode);
                {
                    let mut st = self.state.borrow_mut();
                    st.ui_fx_params = p;
                    st.active_menu_set = 1;
                    st.active_workspace = StudioWorkspacePreset::UiRayTracedEffects;
                }
                {
                    let _sync = CellBoolGuard::enter(&self.syncing_controls);
                    self.uifx_anim_cb.set_is_checked(Some(p.animate_light));
                    self.uifx_ior_sl.set_range_value(p.ior as f64);
                    self.uifx_ior_lbl.set_text(Some(&format!("{:.2}", p.ior)));
                    self.uifx_disp_sl.set_range_value(p.dispersion as f64);
                    self.uifx_disp_lbl
                        .set_text(Some(&format!("{:.2}", p.dispersion)));
                    self.uifx_rough_sl.set_range_value(p.roughness as f64);
                    self.uifx_rough_lbl
                        .set_text(Some(&format!("{:.2}", p.roughness)));
                    self.uifx_lz_sl.set_range_value(p.light_height as f64);
                    self.uifx_lz_lbl
                        .set_text(Some(&format!("{:.2}", p.light_height)));
                    self.uifx_lrad_sl.set_range_value(p.light_radius as f64);
                    self.uifx_lrad_lbl
                        .set_text(Some(&format!("{:.2}", p.light_radius)));
                    self.uifx_elev_sl.set_range_value(p.elevation as f64);
                    self.uifx_elev_lbl
                        .set_text(Some(&format!("{:.2}", p.elevation)));
                    self.uifx_bevel_sl.set_range_value(p.bevel as f64);
                    self.uifx_bevel_lbl
                        .set_text(Some(&format!("{:.2}", p.bevel)));
                    self.uifx_gi_sl.set_range_value(p.gi_intensity as f64);
                    self.uifx_gi_lbl
                        .set_text(Some(&format!("{:.2}", p.gi_intensity)));
                }
                let (bar_hint, stage_bg) = if mode == UiRayTracingEffectMode::FerrofluidGlassTablet
                {
                    (
                        "Optical Preview  ·  Ferrofluid Glass Bento (ProGPU Spectral RT)  ·  Drag to orbit light & parallax  ·  Click mode to reset",
                        Color::from_rgb(0, 0, 0),
                    )
                } else {
                    (
                        "Optical Preview  ·  Move cursor to steer lens & light  ·  Adjust parameters in Attribute Editor",
                        STUDIO_VIEWPORT_BG,
                    )
                };
                self.uifx_bar_lbl.set_text(Some(bar_hint));
                self.viewport_uifx_stage
                    .set_background(Some(brush(stage_bg)));
                self.cmd_result_lbl.set_text(Some(&format!(
                    "// Result: Optical Shader -> '{}' ({}×{})",
                    mode.title(),
                    p.width,
                    p.height
                )));
                self.dock.focus_document(DOCK_ID_VIEWPORT_UIFX);
                self.dock.focus_right_tab(DOCK_ID_ATTRIBUTE_EDITOR);
                self.ribbon_bar.select_tab_index(1);
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::LoadNaniteScene(preset) => {
                let total_tris = {
                    let mut st = self.state.borrow_mut();
                    st.nanite_preset = preset;
                    let cam = if let Some(eng) = st.nanite_engine.as_mut() {
                        eng.load_preset(preset)
                    } else {
                        let eng = NaniteEngine::new(preset);
                        let c = eng.default_camera();
                        st.nanite_engine = Some(eng);
                        c
                    };
                    st.nanite_camera = cam;
                    st.active_menu_set = 3;
                    st.active_workspace = StudioWorkspacePreset::NaniteVirtualGeo;
                    st.nanite_engine
                        .as_ref()
                        .map(|e| e.scene().total_virtual_triangles)
                        .unwrap_or(0)
                };
                self.dock.focus_document(DOCK_ID_VIEWPORT_NANITE);
                self.dock.focus_right_tab(DOCK_ID_ATTRIBUTE_EDITOR);
                self.ribbon_bar.select_tab_index(3);
                self.cmd_result_lbl.set_text(Some(&format!(
                    "// Result: Loaded '{}' ({:.1}M virtual tris)",
                    preset.title(),
                    total_tris as f64 / 1.0e6
                )));
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::SetNaniteVisMode(mode) => {
                {
                    let mut st = self.state.borrow_mut();
                    st.nanite_config.vis_mode = mode;
                    st.active_menu_set = 3;
                    st.active_workspace = StudioWorkspacePreset::NaniteVirtualGeo;
                }
                self.dock.focus_document(DOCK_ID_VIEWPORT_NANITE);
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::ToggleNaniteFreezeCull => {
                {
                    let mut st = self.state.borrow_mut();
                    st.nanite_config.freeze_culling_camera =
                        !st.nanite_config.freeze_culling_camera;
                }
                self.dock.focus_document(DOCK_ID_VIEWPORT_NANITE);
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::ToggleNaniteHiz => {
                {
                    let mut st = self.state.borrow_mut();
                    st.nanite_config.enable_hiz_occlusion = !st.nanite_config.enable_hiz_occlusion;
                }
                self.dock.focus_document(DOCK_ID_VIEWPORT_NANITE);
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::ToggleNaniteConeCull => {
                {
                    let mut st = self.state.borrow_mut();
                    st.nanite_config.enable_cone_culling = !st.nanite_config.enable_cone_culling;
                }
                self.dock.focus_document(DOCK_ID_VIEWPORT_NANITE);
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::ToggleNaniteAutoOrbit => {
                {
                    let mut st = self.state.borrow_mut();
                    st.nanite_auto_orbit = !st.nanite_auto_orbit;
                }
                self.dock.focus_document(DOCK_ID_VIEWPORT_NANITE);
                self.refresh_chrome_states();
            }
            StudioRibbonCommand::ResetNaniteCamera => {
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(eng) = st.nanite_engine.as_ref() {
                        st.nanite_camera = eng.default_camera();
                    } else {
                        st.nanite_camera = NaniteCamera::default();
                    }
                    st.nanite_config.freeze_culling_camera = false;
                }
                self.dock.focus_document(DOCK_ID_VIEWPORT_NANITE);
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::ImportObjFileDialog => {
                self.trigger_obj_file_import();
            }
            StudioRibbonCommand::LoadObjSample(preset) => {
                let scene = build_sample_obj_scene(preset);
                self.state.borrow_mut().obj_preset = preset;
                self.load_obj_scene_into_studio(scene);
            }
            StudioRibbonCommand::SetObjRenderMode(mode) => {
                {
                    let mut st = self.state.borrow_mut();
                    st.obj_config.mode = mode;
                    st.active_menu_set = 3;
                    st.active_workspace = StudioWorkspacePreset::WavefrontObjStudio;
                }
                self.dock.focus_document(DOCK_ID_VIEWPORT_OBJ);
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::ToggleObjCurves => {
                {
                    let mut st = self.state.borrow_mut();
                    st.obj_config.show_curves_and_lines = !st.obj_config.show_curves_and_lines;
                }
                self.dock.focus_document(DOCK_ID_VIEWPORT_OBJ);
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::ToggleObjPoints => {
                {
                    let mut st = self.state.borrow_mut();
                    st.obj_config.show_points = !st.obj_config.show_points;
                }
                self.dock.focus_document(DOCK_ID_VIEWPORT_OBJ);
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::ToggleObjAutoOrbit => {
                {
                    let mut st = self.state.borrow_mut();
                    st.obj_auto_orbit = !st.obj_auto_orbit;
                }
                self.dock.focus_document(DOCK_ID_VIEWPORT_OBJ);
                self.refresh_chrome_states();
            }
            StudioRibbonCommand::ResetObjCamera => {
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(r) = st.obj_renderer.as_ref() {
                        let sc = r.scene();
                        st.obj_camera = ObjCamera::frame_bounds(sc.bounds_min, sc.bounds_max);
                    } else {
                        st.obj_camera = ObjCamera::default();
                    }
                }
                self.dock.focus_document(DOCK_ID_VIEWPORT_OBJ);
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::SendObjToRayTracer => {
                let (obj_name, imported, tris) = {
                    let mut st = self.state.borrow_mut();
                    if st.obj_renderer.is_none() {
                        let sc = build_sample_obj_scene(st.obj_preset);
                        st.obj_camera = ObjCamera::frame_bounds(sc.bounds_min, sc.bounds_max);
                        st.obj_renderer = Some(ObjWgpuRenderer::new(sc));
                    }
                    let obj_clone = st
                        .obj_renderer
                        .as_ref()
                        .expect("obj renderer")
                        .scene()
                        .clone();
                    let name = obj_clone.name.clone();
                    let imported = st.engine.import_obj_scene(&obj_clone, true);
                    let tris = st.engine.triangle_count();
                    st.realtime_playing = false;
                    st.active_menu_set = 2;
                    st.active_workspace = StudioWorkspacePreset::RenderingLookDev;
                    (name, imported, tris)
                };
                self.dock.focus_document(DOCK_ID_VIEWPORT_3D);
                self.dock.focus_left_tab(DOCK_ID_OUTLINER);
                self.dock.focus_right_tab(DOCK_ID_ATTRIBUTE_EDITOR);
                self.ribbon_bar.select_tab_index(2);
                self.cmd_result_lbl
                    .set_foreground(Some(brush(STUDIO_LIVE_GREEN)));
                self.cmd_result_lbl.set_text(Some(&format!(
                    "// Result: Sent '{obj_name}' to Scene ({imported} meshes, {tris} tris)"
                )));
                self.rebuild_outliner();
                self.sync_inspector_from_document();
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::SendObjToNanite(grid_dim) => {
                let (obj_name, vtris, insts) = {
                    let mut st = self.state.borrow_mut();
                    if st.obj_renderer.is_none() {
                        let sc = build_sample_obj_scene(st.obj_preset);
                        st.obj_camera = ObjCamera::frame_bounds(sc.bounds_min, sc.bounds_max);
                        st.obj_renderer = Some(ObjWgpuRenderer::new(sc));
                    }
                    let obj_clone = st
                        .obj_renderer
                        .as_ref()
                        .expect("obj renderer")
                        .scene()
                        .clone();
                    let name = obj_clone.name.clone();
                    let cam = if let Some(eng) = st.nanite_engine.as_mut() {
                        eng.load_obj_scene(&obj_clone, grid_dim)
                    } else {
                        let mut eng = NaniteEngine::new(st.nanite_preset);
                        let c = eng.load_obj_scene(&obj_clone, grid_dim);
                        st.nanite_engine = Some(eng);
                        c
                    };
                    st.nanite_camera = cam;
                    st.active_menu_set = 3;
                    st.active_workspace = StudioWorkspacePreset::NaniteVirtualGeo;
                    let (vt, ic) = st
                        .nanite_engine
                        .as_ref()
                        .map(|e| (e.scene().total_virtual_triangles, e.scene().instances.len()))
                        .unwrap_or((0, 0));
                    (name, vt, ic)
                };
                self.dock.focus_document(DOCK_ID_VIEWPORT_NANITE);
                self.dock.focus_right_tab(DOCK_ID_ATTRIBUTE_EDITOR);
                self.ribbon_bar.select_tab_index(3);
                self.cmd_result_lbl
                    .set_foreground(Some(brush(STUDIO_LIVE_GREEN)));
                self.cmd_result_lbl.set_text(Some(&format!(
                    "// Result: Built virtual geometry from '{obj_name}' ({:.2}M virtual tris, {insts} instances)",
                    vtris as f64 / 1.0e6
                )));
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::ApplyWorkspace(ws) => {
                let target_tab = match ws {
                    StudioWorkspacePreset::Classic3D
                    | StudioWorkspacePreset::ModelingStandard
                    | StudioWorkspacePreset::ExpertViewport => 0,
                    StudioWorkspacePreset::UiRayTracedEffects => 1,
                    StudioWorkspacePreset::RenderingLookDev => 2,
                    StudioWorkspacePreset::NaniteVirtualGeo
                    | StudioWorkspacePreset::WavefrontObjStudio => 3,
                };
                {
                    let mut st = self.state.borrow_mut();
                    st.active_workspace = ws;
                    st.active_menu_set = target_tab;
                }
                self.dock.apply_workspace(ws);
                self.ribbon_bar.select_tab_index(target_tab);
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::FocusRightDock(id) => {
                self.dock.focus_right_tab(&id);
                self.refresh_chrome_states();
            }
            StudioRibbonCommand::FocusLeftDock(id) => {
                self.dock.focus_left_tab(&id);
                self.refresh_chrome_states();
            }
            StudioRibbonCommand::FocusViewportDoc(id) => {
                self.dock.focus_document(&id);
                if id == DOCK_ID_VIEWPORT_NANITE || id == DOCK_ID_VIEWPORT_OBJ {
                    self.state.borrow_mut().active_menu_set = 3;
                    self.ribbon_bar.select_tab_index(3);
                } else if id == DOCK_ID_VIEWPORT_UIFX {
                    self.state.borrow_mut().active_menu_set = 1;
                    self.ribbon_bar.select_tab_index(1);
                }
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::SelectMenuSet(idx) => {
                let clamped = idx.min(3);
                self.state.borrow_mut().active_menu_set = clamped;
                self.ribbon_bar.select_tab_index(clamped);
                self.refresh_chrome_states();
            }
            StudioRibbonCommand::TabSelected(tab_id) => {
                let menu_set_idx = match tab_id.as_str() {
                    "shading" => {
                        self.dock.focus_document(DOCK_ID_VIEWPORT_3D);
                        self.dock.focus_right_tab(DOCK_ID_ATTRIBUTE_EDITOR);
                        1
                    }
                    "rendering" => {
                        self.dock.focus_document(DOCK_ID_VIEWPORT_3D);
                        self.dock.focus_right_tab(DOCK_ID_RENDER_SETTINGS);
                        2
                    }
                    "geometry" => 3,
                    _ => {
                        self.dock.focus_document(DOCK_ID_VIEWPORT_3D);
                        0
                    }
                };
                self.state.borrow_mut().active_menu_set = menu_set_idx;
                self.refresh_chrome_states();
                self.render_one_step(false);
            }
            StudioRibbonCommand::ShowHelp => {
                self.cmd_result_lbl.set_text(Some(
                    "// Commands: loadobj <file.obj> | polyCube | polySphere | polyTorus | move X Y Z | rot X Y Z | scale S | subdiv | dup | del | undo | redo",
                ));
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

    fn execute_script_from_input(self: &Rc<Self>) {
        let cmd_text = self.cmd_input.text().unwrap_or_default();
        let trimmed = cmd_text.trim();
        if trimmed.is_empty() {
            return;
        }
        // Handle `loadobj <path>` / `obj_import <path>` directly in the Studio Command Line!
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("loadobj ") || lower.starts_with("obj_import ") {
            let path = trimmed
                .split_once(char::is_whitespace)
                .map(|(_, p)| p.trim().trim_matches('"').trim_matches('\''))
                .unwrap_or("");
            if !path.is_empty() {
                match ferroui_obj::load_obj_file(path, ObjLoadOptions::default()) {
                    Ok(scene) => {
                        self.cmd_input.set_text(Some(""));
                        self.load_obj_scene_into_studio(scene);
                    }
                    Err(err) => {
                        self.cmd_result_lbl
                            .set_foreground(Some(brush(STUDIO_AXIS_X)));
                        self.cmd_result_lbl
                            .set_text(Some(&format!("// Error: {err}")));
                    }
                }
                return;
            }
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
        cb_reset_btn: Ref<Button>,
        cb_drop_btn: Ref<Button>,
        cb_dup_btn: Ref<Button>,
        cb_del_btn: Ref<Button>,
        mat_preset_buttons: Vec<(MaterialPreset, Ref<Button>)>,
        light_rig_buttons: Vec<(LightingPreset, Ref<Button>)>,
        tb_ws_classic: Ref<Button>,
        tb_ws_modeling: Ref<Button>,
        tb_ws_render: Ref<Button>,
        tb_ws_expert: Ref<Button>,
        tb_frame_btn: Ref<Button>,
        tb_fit_btn: Ref<Button>,
        cmd_run_btn: Ref<Button>,
        cmd_help_btn: Ref<Button>,
        uifx_ior_sl: Ref<Slider>,
        uifx_disp_sl: Ref<Slider>,
        uifx_rough_sl: Ref<Slider>,
        uifx_lz_sl: Ref<Slider>,
        uifx_lrad_sl: Ref<Slider>,
        uifx_elev_sl: Ref<Slider>,
        uifx_bevel_sl: Ref<Slider>,
        uifx_gi_sl: Ref<Slider>,
        nanite_err_sl: Ref<Slider>,
        nanite_swhw_sl: Ref<Slider>,
        obj_import_btn: Ref<Button>,
        obj_send_rt_btn: Ref<Button>,
        obj_send_nanite1_btn: Ref<Button>,
        obj_send_nanite64_btn: Ref<Button>,
        obj_send_nanite256_btn: Ref<Button>,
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
            tb_ws_modeling.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::ApplyWorkspace(
                        StudioWorkspacePreset::ModelingStandard,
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
            tb_ws_expert.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::ApplyWorkspace(
                        StudioWorkspacePreset::ExpertViewport,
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

        // Modeling Toolkit Snap to Grid checkbox
        {
            let s = Rc::downgrade(self);
            self.mtk_snap_cb.click(move |_, _| {
                if let Some(studio) = s.upgrade()
                    && !studio.syncing_controls.get()
                {
                    studio.handle_ribbon_command(StudioRibbonCommand::ToggleSnapGrid);
                }
            });
        }

        // Channel Box Display Layers visibility toggles (`geometry_Lyr` & `lighting_Lyr`)
        {
            let s = Rc::downgrade(self);
            self.layer_geom_vis_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    let vis = {
                        let mut st = studio.state.borrow_mut();
                        st.layer_geom_visible = !st.layer_geom_visible;
                        let v = st.layer_geom_visible;
                        for n in &mut st.engine.document.nodes {
                            if !n.locked {
                                n.visible = v;
                            }
                        }
                        st.engine.sync_full_scene();
                        v
                    };
                    studio.layer_geom_vis_btn.set_background(Some(brush(if vis {
                        STUDIO_VIS_ON
                    } else {
                        STUDIO_VIS_OFF
                    })));
                    studio.rebuild_outliner();
                    studio.sync_inspector_from_document();
                    studio.render_one_step(false);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            self.layer_lights_vis_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    let vis = {
                        let mut st = studio.state.borrow_mut();
                        st.layer_lights_visible = !st.layer_lights_visible;
                        let v = st.layer_lights_visible;
                        for l in &mut st.engine.document.lights {
                            l.visible = v;
                        }
                        st.engine.sync_lookdev();
                        v
                    };
                    studio
                        .layer_lights_vis_btn
                        .set_background(Some(brush(if vis {
                            STUDIO_VIS_ON
                        } else {
                            STUDIO_VIS_OFF
                        })));
                    studio.rebuild_outliner();
                    studio.render_one_step(false);
                }
            });
        }

        // Attribute Editor Node-History Tabs (`[ Node ]` switches to Channel Box; others focus section)
        {
            let s = Rc::downgrade(self);
            self.ae_node_tab_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.dock.focus_right_tab(DOCK_ID_CHANNEL_BOX);
                    studio.refresh_chrome_states();
                }
            });
        }
        for (sec_idx, btn) in &self.ae_section_buttons {
            let s = Rc::downgrade(self);
            let idx = *sec_idx;
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    let row_idx = studio
                        .ae_visible_section_ids
                        .borrow()
                        .iter()
                        .position(|id| *id == idx)
                        .unwrap_or(0);
                    studio.ae_grid_source.collapse_all();
                    studio
                        .ae_grid_source
                        .expand(&IndexPath::from_indexes(&[row_idx as i32]));
                    for (other_idx, other_btn) in &studio.ae_section_buttons {
                        other_btn.set_background(Some(brush(if *other_idx == idx {
                            STUDIO_ACCENT
                        } else {
                            STUDIO_BTN_IDLE
                        })));
                    }
                    studio
                        .ae_node_tab_btn
                        .set_background(Some(brush(STUDIO_BTN_IDLE)));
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

        // Nanite Virtualized Geometry View Mode, Thresholds & Culling Toggles
        for (m, btn) in &self.nanite_vis_buttons {
            let s = Rc::downgrade(self);
            let mode = *m;
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::SetNaniteVisMode(mode));
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            let lb = self.nanite_err_lbl.clone();
            nanite_err_sl.value_changed(move |_, e| {
                if let Some(studio) = s.upgrade()
                    && !studio.syncing_controls.get()
                {
                    let v = e.new_value() as f32;
                    lb.set_text(Some(&format!("{v:.2}px")));
                    if let Ok(mut st) = studio.state.try_borrow_mut() {
                        st.nanite_config.pixel_error_threshold = v;
                    }
                    if studio.dock.is_nanite_document_active() {
                        studio.render_one_step(false);
                    }
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            let lb = self.nanite_swhw_lbl.clone();
            nanite_swhw_sl.value_changed(move |_, e| {
                if let Some(studio) = s.upgrade()
                    && !studio.syncing_controls.get()
                {
                    let v = e.new_value() as f32;
                    lb.set_text(Some(&format!("{v:.0}px")));
                    if let Ok(mut st) = studio.state.try_borrow_mut() {
                        st.nanite_config.sw_hw_threshold_px = v;
                    }
                    if studio.dock.is_nanite_document_active() {
                        studio.render_one_step(false);
                    }
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            self.nanite_freeze_cb.click(move |_, _| {
                if let Some(studio) = s.upgrade()
                    && !studio.syncing_controls.get()
                {
                    studio.handle_ribbon_command(StudioRibbonCommand::ToggleNaniteFreezeCull);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            self.nanite_hiz_cb.click(move |_, _| {
                if let Some(studio) = s.upgrade()
                    && !studio.syncing_controls.get()
                {
                    studio.handle_ribbon_command(StudioRibbonCommand::ToggleNaniteHiz);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            self.nanite_cone_cb.click(move |_, _| {
                if let Some(studio) = s.upgrade()
                    && !studio.syncing_controls.get()
                {
                    studio.handle_ribbon_command(StudioRibbonCommand::ToggleNaniteConeCull);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            self.nanite_orbit_cb.click(move |_, _| {
                if let Some(studio) = s.upgrade()
                    && !studio.syncing_controls.get()
                {
                    studio.handle_ribbon_command(StudioRibbonCommand::ToggleNaniteAutoOrbit);
                }
            });
        }

        // Wavefront OBJ / MTL Import, Shading Modes, Overlays & Cross-Engine Pipeline
        {
            let s = Rc::downgrade(self);
            obj_import_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::ImportObjFileDialog);
                }
            });
        }
        for (m, btn) in &self.obj_mode_buttons {
            let s = Rc::downgrade(self);
            let mode = *m;
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::SetObjRenderMode(mode));
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            self.obj_curves_cb.click(move |_, _| {
                if let Some(studio) = s.upgrade()
                    && !studio.syncing_controls.get()
                {
                    studio.handle_ribbon_command(StudioRibbonCommand::ToggleObjCurves);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            self.obj_points_cb.click(move |_, _| {
                if let Some(studio) = s.upgrade()
                    && !studio.syncing_controls.get()
                {
                    studio.handle_ribbon_command(StudioRibbonCommand::ToggleObjPoints);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            self.obj_floor_cb.click(move |_, _| {
                if let Some(studio) = s.upgrade()
                    && !studio.syncing_controls.get()
                {
                    if let Ok(mut st) = studio.state.try_borrow_mut() {
                        st.obj_config.show_studio_floor = !st.obj_config.show_studio_floor;
                    }
                    if studio.dock.is_obj_document_active() {
                        studio.render_one_step(false);
                    }
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            self.obj_orbit_cb.click(move |_, _| {
                if let Some(studio) = s.upgrade()
                    && !studio.syncing_controls.get()
                {
                    studio.handle_ribbon_command(StudioRibbonCommand::ToggleObjAutoOrbit);
                }
            });
        }
        {
            let s = Rc::downgrade(self);
            obj_send_rt_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::SendObjToRayTracer);
                }
            });
        }
        for (btn, grid) in [
            (obj_send_nanite1_btn, 1u32),
            (obj_send_nanite64_btn, 8u32),
            (obj_send_nanite256_btn, 16u32),
        ] {
            let s = Rc::downgrade(self);
            btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::SendObjToNanite(grid));
                }
            });
        }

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
            cmd_help_btn.click(move |_, _| {
                if let Some(studio) = s.upgrade() {
                    studio.handle_ribbon_command(StudioRibbonCommand::ShowHelp);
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
        self.wire_viewport_nanite_interaction();
        self.wire_viewport_obj_interaction();
        self.wire_studio_hotkeys();
    }

    fn scrub_timeline_to(&self, frame: f64) {
        self.timeline.set_frame(frame);
        let moved = {
            let Ok(mut st) = self.state.try_borrow_mut() else {
                return;
            };
            st.timeline_frame = frame;
            st.interactive_cooldown = 3;
            st.engine.set_realtime_time(((frame - 1.0) / 24.0) as f32)
        };
        if moved {
            self.render_one_step(true);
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
                                let snap = st.snap_to_grid;
                                let (right, up) = st.engine.camera.screen_basis();
                                let dist = st.engine.camera.distance;
                                if let Some(n) = st.engine.document.selected_node_mut() {
                                    match tool {
                                        TransformTool::Translate | TransformTool::Select => {
                                            let s_fac = dist * 0.003;
                                            for i in 0..3 {
                                                n.transform.translation[i] +=
                                                    (right[i] * dx - up[i] * dy) * s_fac;
                                                if snap {
                                                    n.transform.translation[i] =
                                                        (n.transform.translation[i] * 4.0).round()
                                                            * 0.25;
                                                }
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

                    let is_rmb_release = e.initial_press_mouse_button() == MouseButton::Right;
                    let (was_left_click, was_right_click) = {
                        let Ok(mut st) = studio.state.try_borrow_mut() else {
                            e.pointer().capture(None);
                            return;
                        };
                        let right_click = (st.drag_action == DragAction::Dolly || is_rmb_release)
                            && !st.drag_moved;
                        let left_click = st.drag_action != DragAction::None
                            && st.drag_action != DragAction::Dolly
                            && !is_rmb_release
                            && !st.drag_moved;
                        st.drag_action = DragAction::None;
                        st.press_pos = None;
                        st.last_pointer = None;
                        (left_click, right_click)
                    };
                    e.pointer().capture(None);

                    if was_right_click {
                        let stage_ctrl: Ref<Control> = studio.viewport_3d_stage.clone().upcast();
                        let anchor = Rect::new(pt.position.x, pt.position.y, 1.0, 1.0);
                        let _ = studio
                            .viewport_context_menu
                            .show_at_rect_core(&stage_ctrl, anchor);
                        e.set_handled(true);
                    } else if was_left_click && bounds.width > 10.0 && bounds.height > 10.0 {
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
        {
            let s = Rc::downgrade(self);
            stage.add_handler(
                InputElement::pointer_pressed_event(),
                move |_, e: &PointerPressedEventArgs| {
                    let Some(studio) = s.upgrade() else { return };
                    let pt = e.get_current_point(Some(&studio.viewport_uifx_stage));
                    if !pt.properties.is_left_button_pressed {
                        return;
                    }
                    let bounds = studio.viewport_uifx_stage.bounds();
                    if bounds.width > 10.0 && bounds.height > 10.0 {
                        let u = (pt.position.x / bounds.width).clamp(0.0, 1.0) as f32;
                        let v = (pt.position.y / bounds.height).clamp(0.0, 1.0) as f32;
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
        let s = Rc::downgrade(self);
        stage.add_handler(
            InputElement::pointer_moved_event(),
            move |_, e: &PointerEventArgs| {
                let Some(studio) = s.upgrade() else { return };
                let pt = e.get_current_point(Some(&studio.viewport_uifx_stage));
                let bounds = studio.viewport_uifx_stage.bounds();
                if bounds.width > 10.0 && bounds.height > 10.0 {
                    let is_ferro = studio
                        .state
                        .try_borrow()
                        .map(|st| {
                            st.ui_fx_params.mode == UiRayTracingEffectMode::FerrofluidGlassTablet
                        })
                        .unwrap_or(false);
                    if is_ferro && !pt.properties.is_left_button_pressed {
                        return;
                    }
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

    fn wire_viewport_nanite_interaction(self: &Rc<Self>) {
        let stage = self.viewport_nanite_stage.clone();
        {
            let s = Rc::downgrade(self);
            stage.add_handler(
                InputElement::pointer_pressed_event(),
                move |_, e: &PointerPressedEventArgs| {
                    let Some(studio) = s.upgrade() else { return };
                    let pt = e.get_current_point(Some(&studio.viewport_nanite_stage));
                    let shift = e.key_modifiers().contains(KeyModifiers::SHIFT);
                    {
                        let Ok(mut st) = studio.state.try_borrow_mut() else {
                            return;
                        };
                        let action = if pt.properties.is_middle_button_pressed
                            || (shift && pt.properties.is_left_button_pressed)
                        {
                            DragAction::Pan
                        } else if pt.properties.is_right_button_pressed {
                            DragAction::Dolly
                        } else {
                            DragAction::Orbit
                        };
                        st.nanite_drag_action = action;
                        st.nanite_last_pointer = Some((pt.position.x, pt.position.y));
                    }
                    let target: Ref<InputElement> = studio.viewport_nanite_stage.clone().upcast();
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
                    let pt = e.get_current_point(Some(&studio.viewport_nanite_stage));
                    let moved = {
                        let Ok(mut st) = studio.state.try_borrow_mut() else {
                            return;
                        };
                        if st.nanite_drag_action == DragAction::None {
                            return;
                        }
                        let Some((lx, ly)) = st.nanite_last_pointer else {
                            return;
                        };
                        let dx = (pt.position.x - lx) as f32;
                        let dy = (pt.position.y - ly) as f32;
                        if dx.abs() < 0.1 && dy.abs() < 0.1 {
                            return;
                        }
                        st.nanite_last_pointer = Some((pt.position.x, pt.position.y));
                        match st.nanite_drag_action {
                            DragAction::Orbit => st.nanite_camera.orbit(dx, dy),
                            DragAction::Pan => st.nanite_camera.pan(dx, dy),
                            DragAction::Dolly => {
                                st.nanite_camera.dolly((1.0 + dy * 0.006).clamp(0.7, 1.35));
                            }
                            _ => {}
                        }
                        true
                    };
                    if moved {
                        studio.render_one_step(false);
                    }
                },
            );
        }
        {
            let s = Rc::downgrade(self);
            stage.add_handler(
                InputElement::pointer_released_event(),
                move |_, e: &PointerReleasedEventArgs| {
                    if let Some(studio) = s.upgrade()
                        && let Ok(mut st) = studio.state.try_borrow_mut()
                    {
                        st.nanite_drag_action = DragAction::None;
                        st.nanite_last_pointer = None;
                    }
                    e.pointer().capture(None);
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
                        st.nanite_drag_action = DragAction::None;
                        st.nanite_last_pointer = None;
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
                                let factor = if dy > 0.0 { 0.88 } else { 1.13 };
                                st.nanite_camera.dolly(factor);
                            }
                            e.set_handled(true);
                            studio.render_one_step(false);
                        }
                    }
                },
            );
        }
    }

    fn wire_viewport_obj_interaction(self: &Rc<Self>) {
        let stage = self.viewport_obj_stage.clone();
        {
            let s = Rc::downgrade(self);
            stage.add_handler(
                InputElement::pointer_pressed_event(),
                move |_, e: &PointerPressedEventArgs| {
                    let Some(studio) = s.upgrade() else { return };
                    let pt = e.get_current_point(Some(&studio.viewport_obj_stage));
                    let shift = e.key_modifiers().contains(KeyModifiers::SHIFT);
                    {
                        let Ok(mut st) = studio.state.try_borrow_mut() else {
                            return;
                        };
                        let action = if pt.properties.is_middle_button_pressed
                            || (shift && pt.properties.is_left_button_pressed)
                        {
                            DragAction::Pan
                        } else if pt.properties.is_right_button_pressed {
                            DragAction::Dolly
                        } else {
                            DragAction::Orbit
                        };
                        st.obj_drag_action = action;
                        st.obj_last_pointer = Some((pt.position.x, pt.position.y));
                    }
                    let target: Ref<InputElement> = studio.viewport_obj_stage.clone().upcast();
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
                    let pt = e.get_current_point(Some(&studio.viewport_obj_stage));
                    let moved = {
                        let Ok(mut st) = studio.state.try_borrow_mut() else {
                            return;
                        };
                        if st.obj_drag_action == DragAction::None {
                            return;
                        }
                        let Some((lx, ly)) = st.obj_last_pointer else {
                            return;
                        };
                        let dx = (pt.position.x - lx) as f32;
                        let dy = (pt.position.y - ly) as f32;
                        if dx.abs() < 0.1 && dy.abs() < 0.1 {
                            return;
                        }
                        st.obj_last_pointer = Some((pt.position.x, pt.position.y));
                        match st.obj_drag_action {
                            DragAction::Orbit => st.obj_camera.orbit(dx, dy),
                            DragAction::Pan => st.obj_camera.pan(dx, dy),
                            DragAction::Dolly => {
                                st.obj_camera.dolly((1.0 + dy * 0.006).clamp(0.7, 1.35));
                            }
                            _ => {}
                        }
                        true
                    };
                    if moved {
                        studio.render_one_step(false);
                    }
                },
            );
        }
        {
            let s = Rc::downgrade(self);
            stage.add_handler(
                InputElement::pointer_released_event(),
                move |_, e: &PointerReleasedEventArgs| {
                    if let Some(studio) = s.upgrade()
                        && let Ok(mut st) = studio.state.try_borrow_mut()
                    {
                        st.obj_drag_action = DragAction::None;
                        st.obj_last_pointer = None;
                    }
                    e.pointer().capture(None);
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
                        st.obj_drag_action = DragAction::None;
                        st.obj_last_pointer = None;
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
                                let factor = if dy > 0.0 { 0.88 } else { 1.13 };
                                st.obj_camera.dolly(factor);
                            }
                            e.set_handled(true);
                            studio.render_one_step(false);
                        }
                    }
                },
            );
        }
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
            self.ae_node_tab_lbl.set_text(Some(&n.name));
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

    /// Dynamically scope Attribute Editor sections and history tabs to the active viewport so
    /// the default `persp` scene stays clean (Surface + Lighting only) while secondary viewports
    /// expose their dedicated inspector sections on demand.
    fn sync_attribute_editor_context(&self) {
        let doc_id = self.dock.active_document_id();
        if *self.ae_last_doc_id.borrow() == doc_id {
            return;
        }
        *self.ae_last_doc_id.borrow_mut() = doc_id.clone();

        let (sections, visible_ids, show_node_tab): (Vec<Rc<PropertyRow>>, Vec<usize>, bool) =
            match doc_id.as_str() {
                DOCK_ID_VIEWPORT_OBJ => (vec![self.ae_sec_mesh.clone()], vec![4], false),
                DOCK_ID_VIEWPORT_NANITE => (vec![self.ae_sec_virtual_geo.clone()], vec![3], false),
                DOCK_ID_VIEWPORT_UIFX => (vec![self.ae_sec_optics.clone()], vec![2], false),
                _ => (
                    vec![self.ae_sec_surface.clone(), self.ae_sec_lighting.clone()],
                    vec![0, 1],
                    true,
                ),
            };

        set_property_grid_sections(&self.ae_grid_source, sections, true);
        *self.ae_visible_section_ids.borrow_mut() = visible_ids.clone();
        self.ae_node_tab_btn.set_is_visible(show_node_tab);
        self.ae_node_tab_btn
            .set_background(Some(brush(if show_node_tab {
                STUDIO_ACCENT
            } else {
                STUDIO_BTN_IDLE
            })));
        for (sec_idx, btn) in &self.ae_section_buttons {
            let vis = visible_ids.contains(sec_idx);
            btn.set_is_visible(vis);
            let highlight = !show_node_tab && visible_ids.first() == Some(sec_idx);
            btn.set_background(Some(brush(if highlight {
                STUDIO_ACCENT
            } else {
                STUDIO_BTN_IDLE
            })));
        }
    }

    fn refresh_chrome_states(&self) {
        self.sync_attribute_editor_context();
        // Snapshot chrome state and drop `self.state` BEFORE touching any Ribbon/Button/ComboBox widgets.
        let (
            active_tool,
            view_label,
            fov_deg,
            display_quality,
            active_menu_set,
            active_workspace,
            snap_to_grid,
            show_hud,
            show_gizmo,
            show_axes,
            enable_shadows,
            enable_reflections,
            enable_ao,
            ipr_scaling,
            auto_orbit,
            realtime_playing,
            paused,
            cur_preset,
            cur_obj_preset,
            cur_nanite_preset,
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
                st.engine.camera.fov_y_degrees,
                st.display_quality,
                st.active_menu_set,
                st.active_workspace,
                st.snap_to_grid,
                st.show_viewport_hud,
                st.show_viewport_gizmo,
                st.show_viewport_axes,
                st.config.enable_shadows,
                st.config.enable_reflections,
                st.config.enable_ambient_occlusion,
                st.config.interactive_ipr_scaling,
                st.auto_orbit,
                st.realtime_playing,
                st.paused,
                st.engine.current_preset(),
                st.obj_preset,
                st.nanite_preset,
                tier_support,
                st.config.backend_preference,
                st.config.width,
                st.config.height,
                st.config.tone_mapping,
                st.ui_fx_params.mode,
            )
        };

        let active_left_dock = self.dock.active_left_dock_id();
        let active_right_dock = self.dock.active_right_dock_id();

        {
            let _sync = CellBoolGuard::enter(&self.syncing_controls);

            // Sync Top Status Line, right-edge panel toggles, and Main/`Samples` Menu check/radio states
            self.header_bars.sync_state(
                active_menu_set as i32,
                active_workspace,
                active_tool,
                display_quality.hotkey_num(),
                show_hud,
                show_gizmo,
                show_axes,
                backend_preference,
                snap_to_grid,
                enable_shadows,
                enable_reflections,
                enable_ao,
                ipr_scaling,
                paused,
                &active_left_dock,
                &active_right_dock,
                cur_preset,
                cur_obj_preset,
                cur_nanite_preset,
                cur_fx,
            );

            // Sync Viewport Icon Toolbar, Panel Menu checkmarks & Camera Orientation Pill
            self.viewport_chrome.sync_toolbar(
                display_quality.hotkey_num(),
                enable_shadows,
                enable_reflections,
                enable_ao,
                ipr_scaling,
                auto_orbit,
                show_hud,
                show_gizmo,
                show_axes,
                backend_preference,
                view_label,
                fov_deg,
            );

            // Sync Left Tool Box active tool & active workspace highlights
            for (tool, btn) in &self.toolbox_buttons {
                btn.set_background(Some(brush(if *tool == active_tool {
                    STUDIO_ACCENT
                } else {
                    STUDIO_BTN_IDLE
                })));
            }
            for (ws, btn) in &self.tb_workspace_buttons {
                btn.set_background(Some(brush(if *ws == active_workspace {
                    STUDIO_ACCENT
                } else {
                    STUDIO_BTN_IDLE
                })));
            }

            // Sync Modeling Toolkit active tool & snap checkbox
            for (tool, btn) in &self.mtk_tool_buttons {
                btn.set_background(Some(brush(if *tool == active_tool {
                    STUDIO_ACCENT
                } else {
                    STUDIO_BTN_IDLE
                })));
            }
            self.mtk_snap_cb.set_is_checked(Some(snap_to_grid));

            // Sync IPR / Turntable / Playback toggles
            self.ribbon_bar.ipr_toggle.set_is_checked(Some(ipr_scaling));
            self.ribbon_bar
                .turntable_toggle
                .set_is_checked(Some(auto_orbit));
            self.ribbon_bar
                .play_toggle
                .set_is_checked(Some(realtime_playing));
            self.ribbon_bar.pause_toggle.set_is_checked(Some(paused));
            self.timeline.set_playing(realtime_playing);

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

            // Sync Optical Shader mode highlights
            for (m, btn) in &self.uifx_mode_buttons {
                btn.set_background(Some(brush(if *m == cur_fx {
                    STUDIO_ACCENT
                } else {
                    STUDIO_BTN_IDLE
                })));
            }

            // Sync Virtual Geometry view mode / culling toggles
            if let Ok(st) = self.state.try_borrow() {
                let nv = st.nanite_config.vis_mode;
                let n_freeze = st.nanite_config.freeze_culling_camera;
                let n_hiz = st.nanite_config.enable_hiz_occlusion;
                let n_cone = st.nanite_config.enable_cone_culling;
                let n_orbit = st.nanite_auto_orbit;
                drop(st);

                for (m, btn) in &self.nanite_vis_buttons {
                    btn.set_background(Some(brush(if *m == nv {
                        STUDIO_ACCENT
                    } else {
                        STUDIO_BTN_IDLE
                    })));
                }
                for (m, t) in &self.ribbon_bar.nanite_vis_toggles {
                    t.set_is_checked(Some(*m == nv));
                }
                self.ribbon_bar
                    .nanite_freeze_toggle
                    .set_is_checked(Some(n_freeze));
                self.ribbon_bar
                    .nanite_hiz_toggle
                    .set_is_checked(Some(n_hiz));
                self.nanite_freeze_cb.set_is_checked(Some(n_freeze));
                self.nanite_hiz_cb.set_is_checked(Some(n_hiz));
                self.nanite_cone_cb.set_is_checked(Some(n_cone));
                self.nanite_orbit_cb.set_is_checked(Some(n_orbit));
            }

            // Sync Mesh Viewer shading mode and overlay toggles
            if let Ok(st) = self.state.try_borrow() {
                let om = st.obj_config.mode;
                let o_curves = st.obj_config.show_curves_and_lines;
                let o_points = st.obj_config.show_points;
                let o_floor = st.obj_config.show_studio_floor;
                let o_orbit = st.obj_auto_orbit;
                drop(st);

                for (m, btn) in &self.obj_mode_buttons {
                    btn.set_background(Some(brush(if *m == om {
                        STUDIO_ACCENT
                    } else {
                        STUDIO_BTN_IDLE
                    })));
                }
                for (m, t) in &self.ribbon_bar.obj_mode_toggles {
                    t.set_is_checked(Some(*m == om));
                }
                self.ribbon_bar
                    .obj_curves_toggle
                    .set_is_checked(Some(o_curves));
                self.ribbon_bar
                    .obj_points_toggle
                    .set_is_checked(Some(o_points));
                self.obj_curves_cb.set_is_checked(Some(o_curves));
                self.obj_points_cb.set_is_checked(Some(o_points));
                self.obj_floor_cb.set_is_checked(Some(o_floor));
                self.obj_orbit_cb.set_is_checked(Some(o_orbit));
            }
        }

        self.refresh_status_bar();
        self.refresh_viewport_overlays();
    }

    fn refresh_viewport_overlays(&self) {
        let snap = {
            let Ok(st) = self.state.try_borrow() else {
                return;
            };
            (
                st.show_viewport_hud,
                st.show_viewport_axes,
                st.show_viewport_gizmo,
                st.active_tool,
                st.engine.camera,
                st.engine
                    .document
                    .selected_node()
                    .map(|n| n.world_bounding_sphere().0),
                st.config.width,
                st.config.height,
                st.engine.document.nodes.len(),
                st.engine.document.lights.len(),
                st.last_telemetry.clone(),
                st.config.target_spp,
            )
        };
        let (
            show_hud,
            show_axes,
            show_gizmo,
            tool,
            camera,
            sel_pos,
            rw,
            rh,
            node_count,
            light_count,
            last_tel,
            target_spp,
        ) = snap;

        let bounds = self.viewport_3d_stage.bounds();
        self.timeline.redraw_ruler(false);
        self.viewport_chrome.update_axis_triad(show_axes, &camera);
        self.viewport_chrome.update_transform_gizmo(
            show_gizmo,
            tool,
            sel_pos,
            &camera,
            bounds.width,
            bounds.height,
            rw,
            rh,
        );

        if let Some(report) = last_tel {
            let line1 = format!(
                "Tris: {}   Nodes: {}   Lights: {}",
                report.triangle_count, node_count, light_count
            );
            let mut flags = String::new();
            if report.blas_compacted {
                flags.push_str(" · CompactBLAS");
            }
            if report.tlas_update_count > 0 {
                flags.push_str(&format!(
                    " · BLAS:{} TLAS:{}",
                    report.blas_build_count, report.tlas_update_count
                ));
            }
            let line2 = format!(
                "{} · {:.0} FPS · {}/{} spp{}",
                report.active_tier.display_name(),
                report.smoothed_fps,
                report.total_samples_per_pixel,
                target_spp,
                flags
            );
            self.viewport_chrome.update_hud(show_hud, &line1, &line2);
        } else {
            self.viewport_chrome.update_hud(
                show_hud,
                &format!("Nodes: {node_count}   Lights: {light_count}"),
                "Ray Tracer · Ready",
            );
        }
    }

    fn set_tier_badge(&self, label: &str, color: Color) {
        if let Ok(mut prev) = self.last_badge_text.try_borrow_mut() {
            if prev.as_str() == label {
                return;
            }
            prev.clear();
            prev.push_str(label);
        }
        self.tier_badge.set_background(Some(brush(color)));
        self.tier_badge_text.set_text(Some(label));
    }

    fn set_adapter_status(&self, text: &str) {
        if let Ok(mut prev) = self.last_adapter_text.try_borrow_mut() {
            if prev.as_str() == text {
                return;
            }
            prev.clear();
            prev.push_str(text);
        }
        self.status_adapter_text.set_text(Some(text));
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
        if let Ok(mut prev) = self.last_sel_text.try_borrow_mut() {
            if *prev != sel_txt {
                self.status_selected_text.set_text(Some(&sel_txt));
                *prev = sel_txt;
            }
        }
        if let Ok(mut prev) = self.last_cam_text.try_borrow_mut() {
            if *prev != cam_txt {
                self.status_camera_text.set_text(Some(&cam_txt));
                *prev = cam_txt;
            }
        }
        self.refresh_viewport_overlays();
    }

    fn start_render_loop(self: &Rc<Self>) {
        let timer = DispatcherTimer::new();
        timer.set_interval(Duration::from_millis(16));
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
        #[cfg(target_os = "emscripten")]
        self.poll_browser_obj_import();

        self.sync_attribute_editor_context();

        let is_uifx = self.dock.is_uifx_document_active();
        let is_nanite = self.dock.is_nanite_document_active();
        let is_obj = self.dock.is_obj_document_active();
        let (should_step, interactive, new_frame) = {
            let Ok(mut st) = self.state.try_borrow_mut() else {
                return;
            };
            if st.paused {
                (false, false, None)
            } else if is_uifx {
                if st.ui_fx_params.animate_light
                    || st.ui_fx_params.mode != UiRayTracingEffectMode::FerrofluidGlassTablet
                {
                    st.ui_fx_params.time += 0.016;
                }
                let p = st.ui_fx_params;
                let keep_alive = st.ui_fx_engine.needs_tick(&p);
                (keep_alive, false, None)
            } else if is_nanite {
                let need_init = st.nanite_engine.is_none();
                if st.nanite_auto_orbit {
                    st.nanite_camera.orbit(1.2, 0.0);
                }
                let cam = st.nanite_camera;
                let cfg = st.nanite_config;
                let browser_pending = st
                    .nanite_engine
                    .as_ref()
                    .is_some_and(|eng| eng.needs_tick(&cam, &cfg));
                let keep_alive = st.nanite_auto_orbit
                    || st.nanite_drag_action != DragAction::None
                    || need_init
                    || browser_pending
                    || st.nanite_last_telemetry.is_none();
                (keep_alive, false, None)
            } else if is_obj {
                let need_init = st.obj_renderer.is_none();
                if st.obj_auto_orbit {
                    st.obj_camera.orbit(1.1, 0.0);
                }
                let browser_pending = st
                    .obj_renderer
                    .as_ref()
                    .is_some_and(ObjWgpuRenderer::needs_tick);
                let moving = st.obj_auto_orbit
                    || st.obj_drag_action != DragAction::None
                    || need_init
                    || browser_pending
                    || st.obj_last_telemetry.is_none();
                (moving, false, None)
            } else {
                let dragging = st.drag_action != DragAction::None;
                if st.interactive_cooldown > 0 {
                    st.interactive_cooldown -= 1;
                }
                let mut moved = false;
                let mut frame_update = None;
                if st.auto_orbit {
                    st.engine.camera.orbit(1.75, 0.0);
                    st.engine.sync_camera();
                    moved = true;
                }
                if st.realtime_playing {
                    if st.engine.step_realtime_animation(0.016) {
                        moved = true;
                    }
                    st.timeline_frame += 24.0 * 0.016;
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
            self.timeline.set_frame(f);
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
            let Ok(mut scratch) = self.frame_scratch.try_borrow_mut() else {
                return;
            };
            let res = {
                let Ok(mut st) = self.state.try_borrow_mut() else {
                    return;
                };
                let params = st.ui_fx_params;
                st.ui_fx_engine.render_into(&params, &mut scratch)
            };
            if let Ok(report) = res {
                if let Ok(mut presenter) = self.presenter_uifx.try_borrow_mut() {
                    presenter.present(
                        &self.viewport_uifx_image,
                        report.width,
                        report.height,
                        &scratch,
                    );
                }
                drop(scratch);
                self.set_tier_badge("Optical Shader", STUDIO_BADGE_PURPLE);
                let fps = (1000.0 / report.render_ms.max(0.5)).min(999.0);
                self.telemetry_text.set_text(Some(&format!(
                    "{}×{} · {:.0} FPS ({:.1} ms)",
                    report.width, report.height, fps, report.render_ms
                )));
                self.set_adapter_status(&report.backend_label);
            }
            return;
        }

        if self.dock.is_nanite_document_active() {
            let Ok(mut scratch) = self.frame_scratch.try_borrow_mut() else {
                return;
            };
            let res = {
                let Ok(mut st) = self.state.try_borrow_mut() else {
                    return;
                };
                if st.nanite_engine.is_none() {
                    let eng = NaniteEngine::new(st.nanite_preset);
                    st.nanite_camera = eng.default_camera();
                    st.nanite_engine = Some(eng);
                }
                let cam = st.nanite_camera;
                let cfg = st.nanite_config;
                st.nanite_engine
                    .as_mut()
                    .expect("nanite engine")
                    .render_into(&cam, &cfg, &mut scratch)
            };
            if let Ok(report) = res {
                if let Ok(mut presenter) = self.presenter_nanite.try_borrow_mut() {
                    presenter.present(
                        &self.viewport_nanite_image,
                        report.width,
                        report.height,
                        &scratch,
                    );
                }
                drop(scratch);
                let vis_label = self
                    .state
                    .try_borrow()
                    .map(|st| st.nanite_config.vis_mode.label())
                    .unwrap_or("Lit PBR");
                if let Ok(mut st) = self.state.try_borrow_mut() {
                    st.nanite_last_telemetry = Some(report.clone());
                }
                let vtris_m = report.total_virtual_triangles as f64 / 1.0e6;
                let rtris_k = report.rendered_triangles as f64 / 1.0e3;
                self.nanite_hud_line1.set_text(Some(&format!(
                    "Virtual: {:.1}M tris  ·  Rendered: {:.1}K tris  ·  SW: {} / HW: {} clusters  ·  {}",
                    vtris_m,
                    rtris_k,
                    report.visible_sw_clusters,
                    report.visible_hw_clusters,
                    vis_label,
                )));
                self.nanite_hud_line2.set_text(Some(&format!(
                    "{:.0} FPS ({:.2} ms)  ·  {:.1} Virtual GTris/s  ·  Culled: Frust {} / Hi-Z {} / Cone {} / LOD {}",
                    report.smoothed_fps.min(9999.0),
                    report.render_ms,
                    report.virtual_gtris_per_sec,
                    report.culled_frustum,
                    report.culled_hiz,
                    report.culled_backface,
                    report.culled_lod,
                )));
                self.set_tier_badge("Virtual Geometry", STUDIO_LIVE_GREEN);
                self.telemetry_text.set_text(Some(&format!(
                    "{:.1}M vTris · {:.1}K drawn · {:.0} FPS ({:.2} ms) · {:.1} GTris/s",
                    vtris_m,
                    rtris_k,
                    report.smoothed_fps.min(9999.0),
                    report.render_ms,
                    report.virtual_gtris_per_sec,
                )));
                self.set_adapter_status(&report.backend_label);
            }
            return;
        }

        if self.dock.is_obj_document_active() {
            let Ok(mut scratch) = self.frame_scratch.try_borrow_mut() else {
                return;
            };
            let res = {
                let Ok(mut st) = self.state.try_borrow_mut() else {
                    return;
                };
                if st.obj_renderer.is_none() {
                    let scene = build_sample_obj_scene(st.obj_preset);
                    st.obj_camera = ObjCamera::frame_bounds(scene.bounds_min, scene.bounds_max);
                    st.obj_renderer = Some(ObjWgpuRenderer::new(scene));
                }
                let cam = st.obj_camera;
                let cfg = st.obj_config;
                let name = st
                    .obj_renderer
                    .as_ref()
                    .expect("obj renderer")
                    .scene()
                    .name
                    .clone();
                let rendered = st.obj_renderer.as_mut().expect("obj renderer").render_into(
                    &cam,
                    &cfg,
                    &mut scratch,
                );
                (name, cfg.mode.label(), rendered)
            };
            let (scene_name, mode_label, rendered) = res;
            if let Ok(report) = rendered {
                if let Ok(mut presenter) = self.presenter_obj.try_borrow_mut() {
                    presenter.present(
                        &self.viewport_obj_image,
                        report.width,
                        report.height,
                        &scratch,
                    );
                }
                drop(scratch);
                if let Ok(mut st) = self.state.try_borrow_mut() {
                    st.obj_last_telemetry = Some(report.clone());
                }
                self.obj_stats_lbl.set_text(Some(&format!(
                    "{scene_name} ({} tris, {} sub, {} mtl, {} tex)",
                    report.triangle_count,
                    report.submesh_count,
                    report.material_count,
                    report.texture_count
                )));
                self.obj_hud_line1.set_text(Some(&format!(
                    "OBJ: {scene_name}  ·  {} tris  ·  {} submeshes  ·  {} mtls  ·  {} tex  ·  {}",
                    report.triangle_count,
                    report.submesh_count,
                    report.material_count,
                    report.texture_count,
                    mode_label,
                )));
                self.obj_hud_line2.set_text(Some(&format!(
                    "{}×{}  ·  {:.0} FPS ({:.2} ms)  ·  {} curves/lines  ·  {} pts  ·  {}",
                    report.width,
                    report.height,
                    report.smoothed_fps.min(9999.0),
                    report.render_ms,
                    report.polyline_count,
                    report.point_count,
                    report.backend_label,
                )));
                self.set_tier_badge("Mesh PBR", STUDIO_ACCENT);
                self.telemetry_text.set_text(Some(&format!(
                    "{} tris · {} mtl · {} tex · {:.0} FPS ({:.2} ms)",
                    report.triangle_count,
                    report.material_count,
                    report.texture_count,
                    report.smoothed_fps.min(9999.0),
                    report.render_ms,
                )));
                self.set_adapter_status(&report.backend_label);
            }
            return;
        }

        let Ok(mut scratch) = self.frame_scratch.try_borrow_mut() else {
            return;
        };
        let res = {
            let Ok(mut st) = self.state.try_borrow_mut() else {
                return;
            };
            let cfg = st.config;
            st.engine.render_frame_into(&cfg, interactive, &mut scratch)
        };

        if let Ok(report) = res {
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
                presenter.present(
                    &self.viewport_3d_image,
                    report.width,
                    report.height,
                    &scratch,
                );
            }
            drop(scratch);
            if let Ok(mut st) = self.state.try_borrow_mut() {
                st.last_telemetry = Some(report.clone());
            }
            self.update_3d_hud(&report);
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
        self.set_tier_badge(
            report.active_tier.display_name(),
            tier_badge_color(report.active_tier),
        );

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
        let adapter_line = format!(
            "{} · {}{}",
            report.adapter_name, report.backend_label, hw_tags
        );
        self.set_adapter_status(&adapter_line);
        if let Ok(mut prev) = self.last_caps_text.try_borrow_mut() {
            if *prev != caps {
                self.caps_text.set_text(Some(&caps));
                *prev = caps;
            }
        }
        self.refresh_status_bar();
    }
}

/// Zero-dependency native OS file-open dialog for `.obj` files on macOS, Linux, and Windows.
#[cfg(not(target_os = "emscripten"))]
fn pick_desktop_obj_file() -> Result<Option<std::path::PathBuf>, String> {
    use std::process::Command;

    #[cfg(target_os = "macos")]
    {
        let out = Command::new("osascript")
            .args([
                "-e",
                r#"POSIX path of (choose file with prompt "Import Wavefront OBJ (.obj)" of type {"obj", "OBJ", "public.geometry-definition-format"})"#,
            ])
            .output()
            .map_err(|e| format!("osascript failed: {e}"))?;
        if !out.status.success() {
            return Ok(None);
        }
        let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if s.is_empty() {
            Ok(None)
        } else {
            Ok(Some(std::path::PathBuf::from(s)))
        }
    }

    #[cfg(target_os = "linux")]
    {
        let out = Command::new("zenity")
            .args([
                "--file-selection",
                "--title=Import Wavefront OBJ (.obj)",
                "--file-filter=Wavefront OBJ (*.obj) | *.obj *.OBJ",
            ])
            .output()
            .or_else(|_| {
                Command::new("kdialog")
                    .args(["--getopenfilename", ".", "*.obj|Wavefront OBJ"])
                    .output()
            })
            .map_err(|e| format!("zenity/kdialog unavailable: {e}"))?;
        if !out.status.success() {
            return Ok(None);
        }
        let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if s.is_empty() {
            Ok(None)
        } else {
            Ok(Some(std::path::PathBuf::from(s)))
        }
    }

    #[cfg(windows)]
    {
        let script = r#"Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.OpenFileDialog; $d.Filter = 'Wavefront OBJ (*.obj)|*.obj|All files (*.*)|*.*'; if ($d.ShowDialog() -eq 'OK') { Write-Output $d.FileName }"#;
        let out = Command::new("powershell")
            .args(["-NoProfile", "-Command", script])
            .output()
            .map_err(|e| format!("powershell dialog failed: {e}"))?;
        if !out.status.success() {
            return Ok(None);
        }
        let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if s.is_empty() {
            Ok(None)
        } else {
            Ok(Some(std::path::PathBuf::from(s)))
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        Err("No native file picker on this platform".to_owned())
    }
}

#[cfg(target_os = "emscripten")]
mod browser_obj_bridge {
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    extern "C" {
        #[wasm_bindgen(js_name = progpuObjOpenFilePicker)]
        pub fn open_file_picker() -> bool;

        #[wasm_bindgen(js_name = progpuObjHasPendingImport)]
        pub fn has_pending_import() -> bool;

        #[wasm_bindgen(js_name = progpuObjPendingName)]
        pub fn pending_name() -> String;

        #[wasm_bindgen(js_name = progpuObjPendingObjBytes)]
        pub fn pending_obj_bytes() -> JsValue;

        #[wasm_bindgen(js_name = progpuObjPendingMtlCount)]
        pub fn pending_mtl_count() -> u32;

        #[wasm_bindgen(js_name = progpuObjPendingMtlName)]
        pub fn pending_mtl_name(index: u32) -> String;

        #[wasm_bindgen(js_name = progpuObjPendingMtlText)]
        pub fn pending_mtl_text(index: u32) -> String;

        #[wasm_bindgen(js_name = progpuObjPendingTexCount)]
        pub fn pending_tex_count() -> u32;

        #[wasm_bindgen(js_name = progpuObjPendingTexName)]
        pub fn pending_tex_name(index: u32) -> String;

        #[wasm_bindgen(js_name = progpuObjPendingTexWidth)]
        pub fn pending_tex_width(index: u32) -> u32;

        #[wasm_bindgen(js_name = progpuObjPendingTexHeight)]
        pub fn pending_tex_height(index: u32) -> u32;

        #[wasm_bindgen(js_name = progpuObjPendingTexRgba)]
        pub fn pending_tex_rgba(index: u32) -> JsValue;

        #[wasm_bindgen(js_name = progpuObjClearPending)]
        pub fn clear_pending();
    }
}
