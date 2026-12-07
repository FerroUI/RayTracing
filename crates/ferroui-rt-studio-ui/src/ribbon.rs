//! Studio Menu Bar, Quick Access Toolbar & Shelf Ribbon built on `FerroRibbon`.
//!
//! Uses verified Fluent Symbol PUA glyphs from `FerroRibbon`'s bundled icon font alongside
//! explicit readable labels (`RibbonSimplifiedLabel::Show`) so every menu, QAT, and shelf
//! command renders crisply on both Desktop and WebAssembly.

use crate::dock_layout::StudioWorkspacePreset;
use ferroribbon::controls::{
    Ribbon, RibbonButton, RibbonGroup, RibbonSeparator, RibbonSimplifiedLabel, RibbonTab,
    RibbonToggleButton,
};
use ferroribbon_core::{RibbonDensity, RibbonDisplayMode, RibbonItemSize};
use ferroui_base::metadata::MarkupDelegate;
use ferroui_base::{BoxedValue, Ref};
use ferroui_controls::{Control, MenuFlyout, MenuItem};
use ferroui_rt_core::{
    CameraPresetView, LightingPreset, MaterialPreset, PrimitiveSpec, StudioPresetScene,
    TransformTool,
};
use ferroui_rt_ui_effects::UiRayTracingEffectMode;
use progpu::ray_tracing::{RayTracingBackendPreference, RayTracingToneMapping};
use std::rc::Rc;

// Verified Fluent Symbol PUA glyphs present in `uno-fluentui-assets.ttf#Symbols`
const ICON_UNDO: &str = "\u{E7A7}";
const ICON_REDO: &str = "\u{E7A6}";
const ICON_REFRESH: &str = "\u{E72C}";
const ICON_SELECT: &str = "\u{E8B0}";
const ICON_MOVE: &str = "\u{E7C2}";
const ICON_ROTATE: &str = "\u{E7AD}";
const ICON_SCALE: &str = "\u{E740}";
const ICON_RESET: &str = "\u{E777}";
const ICON_CUBE: &str = "\u{F158}";
const ICON_SPHERE: &str = "\u{E774}";
const ICON_SHAPE: &str = "\u{E7EF}";
const ICON_GRID: &str = "\u{E80A}";
const ICON_SUN: &str = "\u{E706}";
const ICON_PALETTE: &str = "\u{E771}";
const ICON_DELETE: &str = "\u{E74D}";
const ICON_COPY: &str = "\u{E8C8}";
const ICON_ADD: &str = "\u{E710}";
const ICON_CAMERA: &str = "\u{E722}";
const ICON_PLAY: &str = "\u{E768}";
const ICON_PAUSE: &str = "\u{E769}";
const ICON_LIGHTNING: &str = "\u{E945}";
const ICON_ZOOM: &str = "\u{E8A3}";
const ICON_COLOR: &str = "\u{E790}";
const ICON_DISPLAY: &str = "\u{E7F4}";
const ICON_STAR: &str = "\u{E734}";
const ICON_SPARKLE: &str = "\u{E735}";
const ICON_LAYERS: &str = "\u{E81E}";

/// Unified command enum dispatched by `FerroRibbon` menus, QAT, and shelf buttons.
#[derive(Clone, Debug)]
pub enum StudioRibbonCommand {
    SelectTool(TransformTool),
    ResetTransform,
    AddPrimitive(PrimitiveSpec),
    AddLight,
    Subdivide,
    DropToGround,
    Duplicate,
    Delete,
    Undo,
    Redo,
    ApplyCameraView(CameraPresetView),
    FrameSelected,
    FrameAll,
    ResetCamera,
    ApplyMaterial(MaterialPreset),
    ApplyLighting(LightingPreset),
    SetTier(RayTracingBackendPreference),
    SetResolution(u32, u32),
    SetToneMapping(RayTracingToneMapping),
    ToggleFastIpr,
    ToggleTurntable,
    ToggleRealtimePlay,
    TogglePause,
    ResetAccumulation,
    LoadScene(StudioPresetScene),
    SelectUiFxMode(UiRayTracingEffectMode),
    ApplyWorkspace(StudioWorkspacePreset),
    TabSelected(String),
}

/// Live handles to `FerroRibbon` and toggle buttons whose checked state mirrors studio state.
pub struct StudioRibbonBar {
    pub ribbon: Ref<Ribbon>,
    pub tool_toggles: Vec<(TransformTool, Ref<RibbonToggleButton>)>,
    pub view_toggles: Vec<(CameraPresetView, Ref<RibbonToggleButton>)>,
    pub tier_toggles: Vec<(RayTracingBackendPreference, Ref<RibbonToggleButton>)>,
    pub res_toggles: Vec<(u32, u32, Ref<RibbonToggleButton>)>,
    pub tone_toggles: Vec<(RayTracingToneMapping, Ref<RibbonToggleButton>)>,
    pub uifx_toggles: Vec<(UiRayTracingEffectMode, Ref<RibbonToggleButton>)>,
    pub play_toggle: Ref<RibbonToggleButton>,
    pub pause_toggle: Ref<RibbonToggleButton>,
    pub ipr_toggle: Ref<RibbonToggleButton>,
    pub turntable_toggle: Ref<RibbonToggleButton>,
}

fn boxed_str(s: &str) -> BoxedValue {
    Rc::new(s.to_owned()) as BoxedValue
}

fn make_button(
    id: &str,
    label: &str,
    glyph: &str,
    size: RibbonItemSize,
    show_label: bool,
    cmd: StudioRibbonCommand,
    dispatch: &Rc<dyn Fn(StudioRibbonCommand)>,
) -> Ref<RibbonButton> {
    let b = RibbonButton::new();
    b.set_id(Some(id.to_owned()));
    b.set_label(Some(label.to_owned()));
    b.set_icon(Some(boxed_str(glyph)));
    b.set_size(size);
    b.set_show_label(show_label);
    b.set_simplified_label(if show_label {
        RibbonSimplifiedLabel::Show
    } else {
        RibbonSimplifiedLabel::Hide
    });
    let cb = dispatch.clone();
    b.click(move |_, _| cb(cmd.clone()));
    b
}

fn make_toggle(
    id: &str,
    label: &str,
    glyph: &str,
    size: RibbonItemSize,
    cmd: StudioRibbonCommand,
    dispatch: &Rc<dyn Fn(StudioRibbonCommand)>,
) -> Ref<RibbonToggleButton> {
    let b = RibbonToggleButton::new();
    b.set_id(Some(id.to_owned()));
    b.set_label(Some(label.to_owned()));
    b.set_icon(Some(boxed_str(glyph)));
    b.set_size(size);
    b.set_show_label(true);
    b.set_simplified_label(RibbonSimplifiedLabel::Show);
    let cb = dispatch.clone();
    b.click(move |_, _| cb(cmd.clone()));
    b
}

fn make_group(header: &str, order: i32) -> Ref<RibbonGroup> {
    let g = RibbonGroup::new();
    g.set_header(Some(header.to_owned()));
    g.set_reduction_order(order);
    g
}

fn make_menu_item(
    header: &str,
    cmd: StudioRibbonCommand,
    dispatch: &Rc<dyn Fn(StudioRibbonCommand)>,
) -> Ref<MenuItem> {
    let item = MenuItem::new();
    item.set_header(Some(boxed_str(header)));
    let cb = dispatch.clone();
    item.click(move |_, _| cb(cmd.clone()));
    item
}

impl StudioRibbonBar {
    /// Construct the complete 3D Workstation `FerroRibbon` with File menu, Quick Access Toolbar,
    /// and 5 studio shelf tabs.
    pub fn new(dispatch: Rc<dyn Fn(StudioRibbonCommand)>) -> Self {
        let ribbon = Ribbon::new();
        ribbon.set_density(RibbonDensity::Compact);
        ribbon.set_display_mode(RibbonDisplayMode::Simplified);
        ribbon.set_is_application_button_visible(true);
        ribbon.set_application_button_label(Some("File".to_owned()));
        ribbon.set_is_display_options_button_visible(true);

        // --- Application Menu ("File") ---
        let file_menu = MenuFlyout::new();
        for preset in StudioPresetScene::ALL {
            file_menu.items().add(Some(Control::boxed(make_menu_item(
                &format!("Open Scene: {}", preset.title()),
                StudioRibbonCommand::LoadScene(preset),
                &dispatch,
            ))));
        }
        file_menu.items().add(Some(Control::boxed(make_menu_item(
            "Workspace: Classic 3D",
            StudioRibbonCommand::ApplyWorkspace(StudioWorkspacePreset::Classic3D),
            &dispatch,
        ))));
        file_menu.items().add(Some(Control::boxed(make_menu_item(
            "Workspace: Rendering / LookDev",
            StudioRibbonCommand::ApplyWorkspace(StudioWorkspacePreset::RenderingLookDev),
            &dispatch,
        ))));
        file_menu.items().add(Some(Control::boxed(make_menu_item(
            "Workspace: UI RT Effects Lab",
            StudioRibbonCommand::ApplyWorkspace(StudioWorkspacePreset::UiRayTracedEffects),
            &dispatch,
        ))));
        ribbon.set_application_menu(Some(file_menu.upcast()));

        // --- Quick Access Toolbar (Undo / Redo / Reset SPP) ---
        if let Some(qat) = ribbon.quick_access_tool_bar() {
            qat.items().add(Some(
                make_button(
                    "qat_undo",
                    "Undo",
                    ICON_UNDO,
                    RibbonItemSize::Small,
                    false,
                    StudioRibbonCommand::Undo,
                    &dispatch,
                )
                .upcast::<Control>(),
            ));
            qat.items().add(Some(
                make_button(
                    "qat_redo",
                    "Redo",
                    ICON_REDO,
                    RibbonItemSize::Small,
                    false,
                    StudioRibbonCommand::Redo,
                    &dispatch,
                )
                .upcast::<Control>(),
            ));
            qat.items().add(Some(
                make_button(
                    "qat_reset",
                    "Reset",
                    ICON_REFRESH,
                    RibbonItemSize::Small,
                    false,
                    StudioRibbonCommand::ResetAccumulation,
                    &dispatch,
                )
                .upcast::<Control>(),
            ));
        }

        // =====================================================================
        // TAB 1: Poly Modeling
        // =====================================================================
        let tab_poly = RibbonTab::new();
        tab_poly.set_id(Some("poly_modeling".to_owned()));
        tab_poly.set_header(Some("Poly Modeling".to_owned()));

        let g_tools = make_group("Transform", 0);
        let mut tool_toggles = Vec::new();
        for (tool, lbl, glyph) in [
            (TransformTool::Select, "Select", ICON_SELECT),
            (TransformTool::Translate, "Move", ICON_MOVE),
            (TransformTool::Rotate, "Rotate", ICON_ROTATE),
            (TransformTool::Scale, "Scale", ICON_SCALE),
        ] {
            let t = make_toggle(
                &format!("tool_{:?}", tool),
                lbl,
                glyph,
                RibbonItemSize::Medium,
                StudioRibbonCommand::SelectTool(tool),
                &dispatch,
            );
            g_tools.items().add(Some(t.clone().upcast::<Control>()));
            tool_toggles.push((tool, t));
        }
        tab_poly.groups().add(Some(g_tools));

        let g_prims = make_group("Create", 1);
        for (id, lbl, glyph, spec) in [
            (
                "prim_cube",
                "Cube",
                ICON_CUBE,
                PrimitiveSpec::default_cube(),
            ),
            (
                "prim_sphere",
                "Sphere",
                ICON_SPHERE,
                PrimitiveSpec::default_sphere(),
            ),
            (
                "prim_cyl",
                "Cyl",
                ICON_SHAPE,
                PrimitiveSpec::default_cylinder(),
            ),
            (
                "prim_cone",
                "Cone",
                ICON_SHAPE,
                PrimitiveSpec::default_cone(),
            ),
            (
                "prim_torus",
                "Torus",
                ICON_SPHERE,
                PrimitiveSpec::default_torus(),
            ),
            (
                "prim_prism",
                "Prism",
                ICON_CUBE,
                PrimitiveSpec::default_prism(),
            ),
            (
                "prim_cap",
                "Cap",
                ICON_SHAPE,
                PrimitiveSpec::default_capsule(),
            ),
            (
                "prim_bevel",
                "Bevel",
                ICON_GRID,
                PrimitiveSpec::default_beveled_block(),
            ),
        ] {
            g_prims.items().add(Some(
                make_button(
                    id,
                    lbl,
                    glyph,
                    RibbonItemSize::Medium,
                    true,
                    StudioRibbonCommand::AddPrimitive(spec),
                    &dispatch,
                )
                .upcast::<Control>(),
            ));
        }
        g_prims.items().add(Some(
            make_button(
                "add_light",
                "Light",
                ICON_SUN,
                RibbonItemSize::Medium,
                true,
                StudioRibbonCommand::AddLight,
                &dispatch,
            )
            .upcast::<Control>(),
        ));
        tab_poly.groups().add(Some(g_prims));

        let g_edit = make_group("Mesh", 2);
        for (id, lbl, glyph, cmd) in [
            (
                "mesh_subdiv",
                "Smooth",
                ICON_LAYERS,
                StudioRibbonCommand::Subdivide,
            ),
            (
                "mesh_drop",
                "Y=0",
                ICON_RESET,
                StudioRibbonCommand::DropToGround,
            ),
            ("mesh_dup", "Dup", ICON_COPY, StudioRibbonCommand::Duplicate),
            ("mesh_del", "Del", ICON_DELETE, StudioRibbonCommand::Delete),
        ] {
            g_edit.items().add(Some(
                make_button(id, lbl, glyph, RibbonItemSize::Medium, true, cmd, &dispatch)
                    .upcast::<Control>(),
            ));
        }
        tab_poly.groups().add(Some(g_edit));

        let g_cam = make_group("View", 3);
        let mut view_toggles = Vec::new();
        for v in CameraPresetView::ALL {
            let t = make_toggle(
                &format!("cam_{:?}", v),
                v.label(),
                ICON_CAMERA,
                RibbonItemSize::Medium,
                StudioRibbonCommand::ApplyCameraView(v),
                &dispatch,
            );
            g_cam.items().add(Some(t.clone().upcast::<Control>()));
            view_toggles.push((v, t));
        }
        g_cam
            .items()
            .add(Some(RibbonSeparator::new().upcast::<Control>()));
        g_cam.items().add(Some(
            make_button(
                "cam_frame",
                "Frame",
                ICON_ZOOM,
                RibbonItemSize::Medium,
                true,
                StudioRibbonCommand::FrameSelected,
                &dispatch,
            )
            .upcast::<Control>(),
        ));
        g_cam.items().add(Some(
            make_button(
                "cam_fit",
                "Fit",
                ICON_SCALE,
                RibbonItemSize::Medium,
                true,
                StudioRibbonCommand::FrameAll,
                &dispatch,
            )
            .upcast::<Control>(),
        ));
        tab_poly.groups().add(Some(g_cam));
        ribbon.tabs().add(Some(tab_poly));

        // =====================================================================
        // TAB 2: Shading & Lighting
        // =====================================================================
        let tab_shade = RibbonTab::new();
        tab_shade.set_id(Some("shading".to_owned()));
        tab_shade.set_header(Some("Shading & Lighting".to_owned()));

        let g_mats = make_group("Surface Shaders", 0);
        for preset in MaterialPreset::ALL {
            g_mats.items().add(Some(
                make_button(
                    &format!("mat_{:?}", preset),
                    preset.label(),
                    ICON_PALETTE,
                    RibbonItemSize::Medium,
                    true,
                    StudioRibbonCommand::ApplyMaterial(preset),
                    &dispatch,
                )
                .upcast::<Control>(),
            ));
        }
        tab_shade.groups().add(Some(g_mats));

        let g_lights = make_group("Lighting Rigs", 1);
        g_lights.items().add(Some(
            make_button(
                "shade_add_light",
                "+Light",
                ICON_ADD,
                RibbonItemSize::Medium,
                true,
                StudioRibbonCommand::AddLight,
                &dispatch,
            )
            .upcast::<Control>(),
        ));
        for rig in LightingPreset::ALL {
            g_lights.items().add(Some(
                make_button(
                    &format!("rig_{:?}", rig),
                    rig.label(),
                    ICON_SUN,
                    RibbonItemSize::Medium,
                    true,
                    StudioRibbonCommand::ApplyLighting(rig),
                    &dispatch,
                )
                .upcast::<Control>(),
            ));
        }
        tab_shade.groups().add(Some(g_lights));
        ribbon.tabs().add(Some(tab_shade));

        // =====================================================================
        // TAB 3: Rendering
        // =====================================================================
        let tab_render = RibbonTab::new();
        tab_render.set_id(Some("rendering".to_owned()));
        tab_render.set_header(Some("Rendering".to_owned()));

        let g_tier = make_group("ProGPU Tier", 0);
        let mut tier_toggles = Vec::new();
        for (pref, lbl) in [
            (RayTracingBackendPreference::Auto, "Auto"),
            (RayTracingBackendPreference::HardwarePipeline, "HW Pipe"),
            (RayTracingBackendPreference::HardwareRayQuery, "RayQuery"),
            (RayTracingBackendPreference::ComputeBvh, "Compute"),
            (RayTracingBackendPreference::CpuReference, "CPU"),
        ] {
            let t = make_toggle(
                &format!("tier_{:?}", pref),
                lbl,
                ICON_LIGHTNING,
                RibbonItemSize::Medium,
                StudioRibbonCommand::SetTier(pref),
                &dispatch,
            );
            g_tier.items().add(Some(t.clone().upcast::<Control>()));
            tier_toggles.push((pref, t));
        }
        tab_render.groups().add(Some(g_tier));

        let g_res = make_group("Resolution", 1);
        let mut res_toggles = Vec::new();
        for (w, h) in [(480, 300), (640, 400), (800, 500), (1024, 640), (1280, 720)] {
            let t = make_toggle(
                &format!("res_{w}x{h}"),
                &format!("{w}×{h}"),
                ICON_DISPLAY,
                RibbonItemSize::Medium,
                StudioRibbonCommand::SetResolution(w, h),
                &dispatch,
            );
            g_res.items().add(Some(t.clone().upcast::<Control>()));
            res_toggles.push((w, h, t));
        }
        tab_render.groups().add(Some(g_res));

        let g_tone = make_group("Tone & IPR", 2);
        let mut tone_toggles = Vec::new();
        for (tm, lbl) in [
            (RayTracingToneMapping::AcesFilmic, "ACES"),
            (RayTracingToneMapping::Reinhard, "Reinhard"),
            (RayTracingToneMapping::Linear, "Linear"),
        ] {
            let t = make_toggle(
                &format!("tm_{:?}", tm),
                lbl,
                ICON_COLOR,
                RibbonItemSize::Medium,
                StudioRibbonCommand::SetToneMapping(tm),
                &dispatch,
            );
            g_tone.items().add(Some(t.clone().upcast::<Control>()));
            tone_toggles.push((tm, t));
        }
        let ipr_toggle = make_toggle(
            "render_ipr",
            "Fast IPR",
            ICON_LIGHTNING,
            RibbonItemSize::Medium,
            StudioRibbonCommand::ToggleFastIpr,
            &dispatch,
        );
        let turntable_toggle = make_toggle(
            "render_turntable",
            "Turntable",
            ICON_ROTATE,
            RibbonItemSize::Medium,
            StudioRibbonCommand::ToggleTurntable,
            &dispatch,
        );
        g_tone
            .items()
            .add(Some(ipr_toggle.clone().upcast::<Control>()));
        g_tone
            .items()
            .add(Some(turntable_toggle.clone().upcast::<Control>()));
        tab_render.groups().add(Some(g_tone));

        let g_ctrl = make_group("Transport", 3);
        let play_toggle = make_toggle(
            "rt_play",
            "Play RT",
            ICON_PLAY,
            RibbonItemSize::Medium,
            StudioRibbonCommand::ToggleRealtimePlay,
            &dispatch,
        );
        let pause_toggle = make_toggle(
            "rt_pause",
            "Hold",
            ICON_PAUSE,
            RibbonItemSize::Medium,
            StudioRibbonCommand::TogglePause,
            &dispatch,
        );
        g_ctrl
            .items()
            .add(Some(play_toggle.clone().upcast::<Control>()));
        g_ctrl
            .items()
            .add(Some(pause_toggle.clone().upcast::<Control>()));
        g_ctrl.items().add(Some(
            make_button(
                "rt_reset_acc",
                "Reset SPP",
                ICON_REFRESH,
                RibbonItemSize::Medium,
                true,
                StudioRibbonCommand::ResetAccumulation,
                &dispatch,
            )
            .upcast::<Control>(),
        ));
        g_ctrl.items().add(Some(
            make_button(
                "rt_reset_cam",
                "Reset Cam",
                ICON_RESET,
                RibbonItemSize::Medium,
                true,
                StudioRibbonCommand::ResetCamera,
                &dispatch,
            )
            .upcast::<Control>(),
        ));
        tab_render.groups().add(Some(g_ctrl));
        ribbon.tabs().add(Some(tab_render));

        // =====================================================================
        // TAB 4: Real-Time RT
        // =====================================================================
        let tab_rt = RibbonTab::new();
        tab_rt.set_id(Some("realtime_rt".to_owned()));
        tab_rt.set_header(Some("Real-Time RT".to_owned()));

        let g_scenes = make_group("Curated 3D Studio Scenes", 0);
        for preset in StudioPresetScene::ALL {
            g_scenes.items().add(Some(
                make_button(
                    &format!("scene_{:?}", preset),
                    preset.title(),
                    ICON_STAR,
                    RibbonItemSize::Medium,
                    true,
                    StudioRibbonCommand::LoadScene(preset),
                    &dispatch,
                )
                .upcast::<Control>(),
            ));
        }
        tab_rt.groups().add(Some(g_scenes));
        ribbon.tabs().add(Some(tab_rt));

        // =====================================================================
        // TAB 5: UI RT Effects
        // =====================================================================
        let tab_uifx = RibbonTab::new();
        tab_uifx.set_id(Some("ui_rt_effects".to_owned()));
        tab_uifx.set_header(Some("UI RT Effects".to_owned()));

        let g_fx = make_group("Real-Time GPU Ray-Traced UI Shaders", 0);
        let mut uifx_toggles = Vec::new();
        for mode in UiRayTracingEffectMode::ALL {
            let t = make_toggle(
                &format!("uifx_{:?}", mode),
                mode.title(),
                ICON_SPARKLE,
                RibbonItemSize::Medium,
                StudioRibbonCommand::SelectUiFxMode(mode),
                &dispatch,
            );
            g_fx.items().add(Some(t.clone().upcast::<Control>()));
            uifx_toggles.push((mode, t));
        }
        tab_uifx.groups().add(Some(g_fx));
        ribbon.tabs().add(Some(tab_uifx));

        // Sync active workspace/dock when switching Ribbon tabs
        {
            let cb = dispatch.clone();
            let handler = MarkupDelegate::new(move |args| {
                if let Some(ev) = args.get(1).and_then(|v| v.as_ref()).and_then(|v| {
                    v.downcast_ref::<Rc<ferroribbon::controls::RibbonTabChangedEventArgs>>()
                }) && let Some(new_tab) = &ev.new_tab
                    && let Some(id) = new_tab.id()
                {
                    cb(StudioRibbonCommand::TabSelected(id));
                }
                None
            });
            ribbon.add_selected_tab_changed(Some(handler));
        }

        Self {
            ribbon,
            tool_toggles,
            view_toggles,
            tier_toggles,
            res_toggles,
            tone_toggles,
            uifx_toggles,
            play_toggle,
            pause_toggle,
            ipr_toggle,
            turntable_toggle,
        }
    }
}
