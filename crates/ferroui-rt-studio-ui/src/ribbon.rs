//! Studio Shelf Ribbon built on `FerroRibbon`.
//!
//! Uses crisp multi-tone layered vector 3D icons from `ferroui_theme_studio::icons`
//! (rendered natively by `FerroRibbon`'s `RibbonIconPresenter` as scaled vector `Path`
//! geometry) so every shelf tool, 3D primitive, shader, lighting rig, render tier, and
//! UI RT effect renders identically with zero clipping on Desktop and WebAssembly.

use crate::dock_layout::StudioWorkspacePreset;
use ferroribbon::controls::{
    Ribbon, RibbonButton, RibbonGroup, RibbonSeparator, RibbonSimplifiedLabel, RibbonTab,
    RibbonToggleButton,
};
use ferroribbon_core::{RibbonDensity, RibbonDisplayMode, RibbonItemSize};
use ferroui_base::Ref;
use ferroui_base::metadata::MarkupDelegate;
use ferroui_controls::Control;
use ferroui_nanite::{NanitePresetScene, NaniteVisualizationMode};
use ferroui_obj::{ObjRenderMode, ObjSamplePreset};
use ferroui_rt_core::{
    CameraPresetView, LightingPreset, MaterialPreset, PrimitiveSpec, StudioPresetScene,
    TransformTool,
};
use ferroui_rt_ui_effects::UiRayTracingEffectMode;
use ferroui_theme_studio::icons::{
    ICON_CAMERA, ICON_DELETE, ICON_DROP_GROUND, ICON_DUPLICATE, ICON_FRAME_ALL,
    ICON_FRAME_SELECTED, ICON_NANITE_CLUSTER, ICON_NANITE_FREEZE, ICON_NANITE_HIZ, ICON_NANITE_LOD,
    ICON_NANITE_SCENE, ICON_OBJ_CURVES, ICON_OBJ_IMPORT, ICON_OBJ_MESH, ICON_OBJ_SEND_NANITE,
    ICON_OBJ_SEND_RT, ICON_OBJ_WIREFRAME, ICON_PAUSE, ICON_POINT_LIGHT, ICON_PRIM_BEVEL,
    ICON_PRIM_CAPSULE, ICON_PRIM_CONE, ICON_PRIM_CUBE, ICON_PRIM_CYLINDER, ICON_PRIM_PRISM,
    ICON_PRIM_SPHERE, ICON_PRIM_TORUS, ICON_RENDER_IPR, ICON_RESET, ICON_RESOLUTION, ICON_RT_TIER,
    ICON_SCENE_STAGE, ICON_SHADER_BALL, ICON_SMOOTH, ICON_SUN_RIG, ICON_T_PLAY, ICON_TONE_MAP,
    ICON_TURNTABLE, ICON_UI_RT_FX, ribbon_vector_icon,
};
use progpu::ray_tracing::{RayTracingBackendPreference, RayTracingToneMapping};
use std::rc::Rc;

/// Unified command enum dispatched by Main Menu Bar, Status Line, Shelf Ribbon, and Viewport menus.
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
    SetDisplayQuality(u8),
    ToggleFastIpr,
    ToggleTurntable,
    ToggleRealtimePlay,
    TogglePause,
    ToggleShadows,
    ToggleReflections,
    ToggleAo,
    ToggleSnapGrid,
    ToggleSmoothNormals,
    ToggleViewportHud,
    ToggleViewportGizmo,
    ToggleViewportAxes,
    ResetAccumulation,
    LoadScene(StudioPresetScene),
    SelectUiFxMode(UiRayTracingEffectMode),
    LoadNaniteScene(NanitePresetScene),
    SetNaniteVisMode(NaniteVisualizationMode),
    ToggleNaniteFreezeCull,
    ToggleNaniteHiz,
    ToggleNaniteConeCull,
    ToggleNaniteAutoOrbit,
    ResetNaniteCamera,
    ImportObjFileDialog,
    LoadObjSample(ObjSamplePreset),
    SetObjRenderMode(ObjRenderMode),
    ToggleObjCurves,
    ToggleObjPoints,
    ToggleObjAutoOrbit,
    ResetObjCamera,
    SendObjToRayTracer,
    SendObjToNanite(u32),
    ApplyWorkspace(StudioWorkspacePreset),
    FocusRightDock(String),
    FocusLeftDock(String),
    FocusViewportDoc(String),
    SelectMenuSet(usize),
    TabSelected(String),
    ShowHelp,
}

/// Live handles to `FerroRibbon` shelf and toggle buttons whose checked state mirrors studio state.
pub struct StudioRibbonBar {
    pub ribbon: Ref<Ribbon>,
    pub view_toggles: Vec<(CameraPresetView, Ref<RibbonToggleButton>)>,
    pub tier_toggles: Vec<(RayTracingBackendPreference, Ref<RibbonToggleButton>)>,
    pub res_toggles: Vec<(u32, u32, Ref<RibbonToggleButton>)>,
    pub tone_toggles: Vec<(RayTracingToneMapping, Ref<RibbonToggleButton>)>,
    pub uifx_toggles: Vec<(UiRayTracingEffectMode, Ref<RibbonToggleButton>)>,
    pub nanite_scene_toggles: Vec<(NanitePresetScene, Ref<RibbonToggleButton>)>,
    pub nanite_vis_toggles: Vec<(NaniteVisualizationMode, Ref<RibbonToggleButton>)>,
    pub nanite_freeze_toggle: Ref<RibbonToggleButton>,
    pub nanite_hiz_toggle: Ref<RibbonToggleButton>,
    pub nanite_orbit_toggle: Ref<RibbonToggleButton>,
    pub obj_sample_toggles: Vec<(ObjSamplePreset, Ref<RibbonToggleButton>)>,
    pub obj_mode_toggles: Vec<(ObjRenderMode, Ref<RibbonToggleButton>)>,
    pub obj_curves_toggle: Ref<RibbonToggleButton>,
    pub obj_points_toggle: Ref<RibbonToggleButton>,
    pub obj_orbit_toggle: Ref<RibbonToggleButton>,
    pub play_toggle: Ref<RibbonToggleButton>,
    pub pause_toggle: Ref<RibbonToggleButton>,
    pub ipr_toggle: Ref<RibbonToggleButton>,
    pub turntable_toggle: Ref<RibbonToggleButton>,
}

fn make_button(
    id: &str,
    label: &str,
    icon_spec: &str,
    size: RibbonItemSize,
    show_label: bool,
    cmd: StudioRibbonCommand,
    dispatch: &Rc<dyn Fn(StudioRibbonCommand)>,
) -> Ref<RibbonButton> {
    let b = RibbonButton::new();
    b.set_id(Some(id.to_owned()));
    b.set_label(Some(label.to_owned()));
    b.set_icon(Some(ribbon_vector_icon(icon_spec)));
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
    icon_spec: &str,
    size: RibbonItemSize,
    cmd: StudioRibbonCommand,
    dispatch: &Rc<dyn Fn(StudioRibbonCommand)>,
) -> Ref<RibbonToggleButton> {
    let b = RibbonToggleButton::new();
    b.set_id(Some(id.to_owned()));
    b.set_label(Some(label.to_owned()));
    b.set_icon(Some(ribbon_vector_icon(icon_spec)));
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

impl StudioRibbonBar {
    /// Construct the 5-tab Studio Shelf `FerroRibbon` with multi-tone 3D vector icons.
    /// The top-level Menu Bar and Status Line sit directly above this shelf in the 3-tier DCC header.
    pub fn new(dispatch: Rc<dyn Fn(StudioRibbonCommand)>) -> Self {
        let ribbon = Ribbon::new();
        ribbon.set_density(RibbonDensity::Compact);
        ribbon.set_display_mode(RibbonDisplayMode::Simplified);
        ribbon.set_is_quick_access_visible(false);
        ribbon.set_is_application_button_visible(false);
        ribbon.set_is_display_options_button_visible(false);

        // =====================================================================
        // TAB 1: Poly Modeling (cleanly fits 1280px+ with crisp 3D vector icons)
        // =====================================================================
        let tab_poly = RibbonTab::new();
        tab_poly.set_id(Some("poly_modeling".to_owned()));
        tab_poly.set_header(Some("Poly Modeling".to_owned()));

        let g_prims = make_group("Create Primitives", 0);
        for (id, lbl, icon, spec) in [
            (
                "prim_cube",
                "Cube",
                ICON_PRIM_CUBE,
                PrimitiveSpec::default_cube(),
            ),
            (
                "prim_sphere",
                "Sphere",
                ICON_PRIM_SPHERE,
                PrimitiveSpec::default_sphere(),
            ),
            (
                "prim_cyl",
                "Cyl",
                ICON_PRIM_CYLINDER,
                PrimitiveSpec::default_cylinder(),
            ),
            (
                "prim_cone",
                "Cone",
                ICON_PRIM_CONE,
                PrimitiveSpec::default_cone(),
            ),
            (
                "prim_torus",
                "Torus",
                ICON_PRIM_TORUS,
                PrimitiveSpec::default_torus(),
            ),
            (
                "prim_prism",
                "Prism",
                ICON_PRIM_PRISM,
                PrimitiveSpec::default_prism(),
            ),
            (
                "prim_cap",
                "Capsule",
                ICON_PRIM_CAPSULE,
                PrimitiveSpec::default_capsule(),
            ),
            (
                "prim_bevel",
                "Bevel",
                ICON_PRIM_BEVEL,
                PrimitiveSpec::default_beveled_block(),
            ),
        ] {
            g_prims.items().add(Some(
                make_button(
                    id,
                    lbl,
                    icon,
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
                ICON_POINT_LIGHT,
                RibbonItemSize::Medium,
                true,
                StudioRibbonCommand::AddLight,
                &dispatch,
            )
            .upcast::<Control>(),
        ));
        tab_poly.groups().add(Some(g_prims));

        let g_edit = make_group("Edit Mesh", 1);
        for (id, lbl, icon, cmd) in [
            (
                "mesh_subdiv",
                "Smooth",
                ICON_SMOOTH,
                StudioRibbonCommand::Subdivide,
            ),
            (
                "mesh_drop",
                "Y=0",
                ICON_DROP_GROUND,
                StudioRibbonCommand::DropToGround,
            ),
            (
                "mesh_dup",
                "Dup",
                ICON_DUPLICATE,
                StudioRibbonCommand::Duplicate,
            ),
            ("mesh_del", "Del", ICON_DELETE, StudioRibbonCommand::Delete),
        ] {
            g_edit.items().add(Some(
                make_button(id, lbl, icon, RibbonItemSize::Medium, true, cmd, &dispatch)
                    .upcast::<Control>(),
            ));
        }
        tab_poly.groups().add(Some(g_edit));

        let g_cam = make_group("Camera", 2);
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
                ICON_FRAME_SELECTED,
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
                "All",
                ICON_FRAME_ALL,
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
                    ICON_SHADER_BALL,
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
                ICON_POINT_LIGHT,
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
                    ICON_SUN_RIG,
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
                ICON_RT_TIER,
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
        for (w, h) in [(480, 300), (640, 400), (800, 500), (1024, 640)] {
            let t = make_toggle(
                &format!("res_{w}x{h}"),
                &format!("{w}×{h}"),
                ICON_RESOLUTION,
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
                ICON_TONE_MAP,
                RibbonItemSize::Medium,
                StudioRibbonCommand::SetToneMapping(tm),
                &dispatch,
            );
            g_tone.items().add(Some(t.clone().upcast::<Control>()));
            tone_toggles.push((tm, t));
        }
        let ipr_toggle = make_toggle(
            "render_ipr",
            "IPR",
            ICON_RENDER_IPR,
            RibbonItemSize::Medium,
            StudioRibbonCommand::ToggleFastIpr,
            &dispatch,
        );
        let turntable_toggle = make_toggle(
            "render_turntable",
            "Orbit",
            ICON_TURNTABLE,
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
            "Play",
            ICON_T_PLAY,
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
                "SPP",
                ICON_RESET,
                RibbonItemSize::Medium,
                true,
                StudioRibbonCommand::ResetAccumulation,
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
                    ICON_SCENE_STAGE,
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
                ICON_UI_RT_FX,
                RibbonItemSize::Medium,
                StudioRibbonCommand::SelectUiFxMode(mode),
                &dispatch,
            );
            g_fx.items().add(Some(t.clone().upcast::<Control>()));
            uifx_toggles.push((mode, t));
        }
        tab_uifx.groups().add(Some(g_fx));
        ribbon.tabs().add(Some(tab_uifx));

        // =====================================================================
        // TAB 6: Nanite Virtual Geo (100M+ Micropolygon Virtualized Geometry)
        // =====================================================================
        let tab_nanite = RibbonTab::new();
        tab_nanite.set_id(Some("nanite_geo".to_owned()));
        tab_nanite.set_header(Some("Nanite 100M+".to_owned()));

        let g_n_scenes = make_group("Virtualized Scenes", 0);
        let mut nanite_scene_toggles = Vec::new();
        for preset in NanitePresetScene::ALL {
            let t = make_toggle(
                &format!("nanite_scene_{:?}", preset),
                preset.title(),
                ICON_NANITE_SCENE,
                RibbonItemSize::Medium,
                StudioRibbonCommand::LoadNaniteScene(preset),
                &dispatch,
            );
            g_n_scenes.items().add(Some(t.clone().upcast::<Control>()));
            nanite_scene_toggles.push((preset, t));
        }
        tab_nanite.groups().add(Some(g_n_scenes));

        let g_n_vis = make_group("Nanite View Mode", 1);
        let mut nanite_vis_toggles = Vec::new();
        for mode in [
            NaniteVisualizationMode::LitPbr,
            NaniteVisualizationMode::Clusters,
            NaniteVisualizationMode::Triangles,
            NaniteVisualizationMode::LodLevel,
            NaniteVisualizationMode::RasterizerPath,
            NaniteVisualizationMode::Overdraw,
            NaniteVisualizationMode::WorldNormals,
        ] {
            let icon = match mode {
                NaniteVisualizationMode::LodLevel => ICON_NANITE_LOD,
                NaniteVisualizationMode::HiZDepth => ICON_NANITE_HIZ,
                _ => ICON_NANITE_CLUSTER,
            };
            let t = make_toggle(
                &format!("nanite_vis_{:?}", mode),
                mode.label(),
                icon,
                RibbonItemSize::Medium,
                StudioRibbonCommand::SetNaniteVisMode(mode),
                &dispatch,
            );
            g_n_vis.items().add(Some(t.clone().upcast::<Control>()));
            nanite_vis_toggles.push((mode, t));
        }
        tab_nanite.groups().add(Some(g_n_vis));

        let g_n_cull = make_group("GPU Culling", 2);
        let nanite_freeze_toggle = make_toggle(
            "nanite_freeze",
            "Freeze",
            ICON_NANITE_FREEZE,
            RibbonItemSize::Medium,
            StudioRibbonCommand::ToggleNaniteFreezeCull,
            &dispatch,
        );
        let nanite_hiz_toggle = make_toggle(
            "nanite_hiz",
            "Hi-Z",
            ICON_NANITE_HIZ,
            RibbonItemSize::Medium,
            StudioRibbonCommand::ToggleNaniteHiz,
            &dispatch,
        );
        let nanite_orbit_toggle = make_toggle(
            "nanite_orbit",
            "Orbit",
            ICON_TURNTABLE,
            RibbonItemSize::Medium,
            StudioRibbonCommand::ToggleNaniteAutoOrbit,
            &dispatch,
        );
        g_n_cull
            .items()
            .add(Some(nanite_freeze_toggle.clone().upcast::<Control>()));
        g_n_cull
            .items()
            .add(Some(nanite_hiz_toggle.clone().upcast::<Control>()));
        g_n_cull
            .items()
            .add(Some(nanite_orbit_toggle.clone().upcast::<Control>()));
        g_n_cull.items().add(Some(
            make_button(
                "nanite_reset_cam",
                "Reset",
                ICON_RESET,
                RibbonItemSize::Medium,
                true,
                StudioRibbonCommand::ResetNaniteCamera,
                &dispatch,
            )
            .upcast::<Control>(),
        ));
        tab_nanite.groups().add(Some(g_n_cull));
        ribbon.tabs().add(Some(tab_nanite));

        // =====================================================================
        // TAB 7: Wavefront OBJ (Full OBJ/MTL + NURBS + wgpu PBR -> RT & Nanite)
        // =====================================================================
        let tab_obj = RibbonTab::new();
        tab_obj.set_id(Some("wavefront_obj".to_owned()));
        tab_obj.set_header(Some("Wavefront OBJ".to_owned()));

        let g_obj_src = make_group("Import & Samples", 0);
        g_obj_src.items().add(Some(
            make_button(
                "obj_import_file",
                "Import .OBJ",
                ICON_OBJ_IMPORT,
                RibbonItemSize::Medium,
                true,
                StudioRibbonCommand::ImportObjFileDialog,
                &dispatch,
            )
            .upcast::<Control>(),
        ));
        let mut obj_sample_toggles = Vec::new();
        for (preset, short_lbl) in [
            (ObjSamplePreset::PbrMaterialShowcase, "PBR"),
            (ObjSamplePreset::NurbsVaseAndCurves, "NURBS"),
            (ObjSamplePreset::ArchitecturalPavilion, "Arch"),
            (ObjSamplePreset::SculptedHighPolyNanite, "32K"),
        ] {
            let icon = match preset {
                ObjSamplePreset::NurbsVaseAndCurves => ICON_OBJ_CURVES,
                _ => ICON_OBJ_MESH,
            };
            let t = make_toggle(
                &format!("obj_sample_{:?}", preset),
                short_lbl,
                icon,
                RibbonItemSize::Medium,
                StudioRibbonCommand::LoadObjSample(preset),
                &dispatch,
            );
            g_obj_src.items().add(Some(t.clone().upcast::<Control>()));
            obj_sample_toggles.push((preset, t));
        }
        tab_obj.groups().add(Some(g_obj_src));

        let g_obj_view = make_group("wgpu PBR & Overlays", 1);
        let mut obj_mode_toggles = Vec::new();
        for (mode, short_lbl) in [
            (ObjRenderMode::ShadedPbr, "PBR"),
            (ObjRenderMode::WireframeOverlay, "Wire"),
            (ObjRenderMode::WorldNormals, "Norm"),
            (ObjRenderMode::UvChecker, "UV"),
            (ObjRenderMode::VertexColors, "Vtx"),
        ] {
            let icon = match mode {
                ObjRenderMode::WireframeOverlay => ICON_OBJ_WIREFRAME,
                _ => ICON_OBJ_MESH,
            };
            let t = make_toggle(
                &format!("obj_mode_{:?}", mode),
                short_lbl,
                icon,
                RibbonItemSize::Medium,
                StudioRibbonCommand::SetObjRenderMode(mode),
                &dispatch,
            );
            g_obj_view.items().add(Some(t.clone().upcast::<Control>()));
            obj_mode_toggles.push((mode, t));
        }
        let obj_curves_toggle = make_toggle(
            "obj_curves",
            "Curves",
            ICON_OBJ_CURVES,
            RibbonItemSize::Medium,
            StudioRibbonCommand::ToggleObjCurves,
            &dispatch,
        );
        let obj_points_toggle = make_toggle(
            "obj_points",
            "Points",
            ICON_OBJ_WIREFRAME,
            RibbonItemSize::Medium,
            StudioRibbonCommand::ToggleObjPoints,
            &dispatch,
        );
        let obj_orbit_toggle = make_toggle(
            "obj_orbit",
            "Orbit",
            ICON_TURNTABLE,
            RibbonItemSize::Medium,
            StudioRibbonCommand::ToggleObjAutoOrbit,
            &dispatch,
        );
        g_obj_view
            .items()
            .add(Some(obj_curves_toggle.clone().upcast::<Control>()));
        g_obj_view
            .items()
            .add(Some(obj_points_toggle.clone().upcast::<Control>()));
        g_obj_view
            .items()
            .add(Some(obj_orbit_toggle.clone().upcast::<Control>()));
        tab_obj.groups().add(Some(g_obj_view));

        let g_obj_pipe = make_group("Send to Pipeline", 2);
        g_obj_pipe.items().add(Some(
            make_button(
                "obj_send_rt",
                "Ray Trace",
                ICON_OBJ_SEND_RT,
                RibbonItemSize::Medium,
                true,
                StudioRibbonCommand::SendObjToRayTracer,
                &dispatch,
            )
            .upcast::<Control>(),
        ));
        for (id, lbl, grid) in [
            ("obj_nanite_1x", "Nanite 1x", 1u32),
            ("obj_nanite_64x", "Nanite 64x", 8u32),
            ("obj_nanite_256x", "Nanite 256x", 16u32),
        ] {
            g_obj_pipe.items().add(Some(
                make_button(
                    id,
                    lbl,
                    ICON_OBJ_SEND_NANITE,
                    RibbonItemSize::Medium,
                    true,
                    StudioRibbonCommand::SendObjToNanite(grid),
                    &dispatch,
                )
                .upcast::<Control>(),
            ));
        }
        g_obj_pipe.items().add(Some(
            make_button(
                "obj_reset_cam",
                "Reset",
                ICON_RESET,
                RibbonItemSize::Medium,
                true,
                StudioRibbonCommand::ResetObjCamera,
                &dispatch,
            )
            .upcast::<Control>(),
        ));
        tab_obj.groups().add(Some(g_obj_pipe));
        ribbon.tabs().add(Some(tab_obj));

        // Sync active workspace/menu-set when switching Ribbon tabs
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
            view_toggles,
            tier_toggles,
            res_toggles,
            tone_toggles,
            uifx_toggles,
            nanite_scene_toggles,
            nanite_vis_toggles,
            nanite_freeze_toggle,
            nanite_hiz_toggle,
            nanite_orbit_toggle,
            obj_sample_toggles,
            obj_mode_toggles,
            obj_curves_toggle,
            obj_points_toggle,
            obj_orbit_toggle,
            play_toggle,
            pause_toggle,
            ipr_toggle,
            turntable_toggle,
        }
    }

    /// Programmatically select a shelf tab by index (`0..7`).
    pub fn select_tab_index(&self, idx: usize) {
        let id = match idx {
            1 => "shading",
            2 => "rendering",
            3 => "realtime_rt",
            4 => "ui_rt_effects",
            5 => "nanite_geo",
            6 => "wavefront_obj",
            _ => "poly_modeling",
        };
        self.ribbon.set_selected_tab_id(Some(id.to_owned()));
    }
}
