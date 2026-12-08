//! Classic 3D DCC Top Chrome:
//! - **Row 1**: Native FerroUI `Menu` Main Menu Bar (`File | Edit | Create | Select | Modify |
//!   Display | Windows | Mesh | Lighting | Render | Help`) with full working submenus.
//! - **Row 2**: Compact 3D Workstation Status Line (`Menu Set ComboBox`, File/History vector
//!   buttons, Snap & Ray-Feature `ToggleButton`s, Render Quick Cluster, Workspace `ComboBox`,
//!   and Right-Edge Sidebar Panel Quick Toggles).

use crate::dock_layout::{
    DOCK_ID_ATTRIBUTE_EDITOR, DOCK_ID_CHANNEL_BOX, DOCK_ID_CONTENT_BROWSER, DOCK_ID_OUTLINER,
    DOCK_ID_RENDER_SETTINGS, DOCK_ID_VIEWPORT_3D, DOCK_ID_VIEWPORT_NANITE, DOCK_ID_VIEWPORT_OBJ,
    DOCK_ID_VIEWPORT_UIFX, StudioWorkspacePreset,
};
use crate::ribbon::StudioRibbonCommand;
use ferroui_base::layout::VerticalAlignment;
use ferroui_base::media::FontWeight;
use ferroui_base::{Ref, Thickness};
use ferroui_controls::primitives::ToggleButton;
use ferroui_controls::{
    Border, ColumnDefinition, ComboBox, Control, Grid, GridLength, Menu, MenuItem, Separator,
};
use ferroui_nanite::{NanitePresetScene, NaniteVisualizationMode};
use ferroui_obj::{ObjRenderMode, ObjSamplePreset};
use ferroui_rt_core::{
    CameraPresetView, LightingPreset, MaterialPreset, PrimitiveSpec, StudioPresetScene,
    TransformTool,
};
use ferroui_rt_ui_effects::UiRayTracingEffectMode;
use ferroui_theme_studio::icons::{
    ICON_AO_GI, ICON_NEW_SCENE, ICON_PANEL_ATTR, ICON_PANEL_CHANNEL, ICON_PANEL_OUTLINER,
    ICON_PAUSE, ICON_REDO, ICON_REFLECTIONS, ICON_RENDER_CLAP, ICON_RENDER_IPR,
    ICON_RENDER_SETTINGS, ICON_RESET, ICON_SHADOWS, ICON_SNAP_GRID, ICON_UNDO,
};
use ferroui_theme_studio::tokens::{
    STUDIO_BORDER_STRONG, STUDIO_CHROME_BG, STUDIO_CHROME_DIM, STUDIO_PANEL_ALT,
    STUDIO_TEXT_SECONDARY, brush,
};
use ferroui_theme_studio::widgets::{
    boxed_text, h_strip, icon_button, icon_toggle_button, label, studio_combo_box, v_divider,
};
use progpu::ray_tracing::RayTracingBackendPreference;
use std::cell::Cell;
use std::rc::Rc;

fn menu_action(
    header: &str,
    cmd: StudioRibbonCommand,
    dispatch: &Rc<dyn Fn(StudioRibbonCommand)>,
) -> Ref<MenuItem> {
    let item = MenuItem::new();
    item.set_header(Some(boxed_text(header)));
    item.set_font_size(11.5);
    let cb = dispatch.clone();
    item.click(move |_, _| cb(cmd.clone()));
    item
}

fn menu_root(title: &str) -> Ref<MenuItem> {
    let item = MenuItem::new();
    item.set_header(Some(boxed_text(title)));
    item.set_font_size(11.5);
    item.set_margin(Thickness::new(1.0, 0.0, 1.0, 0.0));
    item.set_padding(Thickness::new(5.0, 1.0, 5.0, 1.0));
    item
}

fn add_item(parent: &Ref<MenuItem>, child: Ref<MenuItem>) {
    parent.items().add(Some(Control::boxed(child)));
}

fn add_sep(parent: &Ref<MenuItem>) {
    parent.items().add(Some(Control::boxed(Separator::new())));
}

/// Live handles to the Main Menu Bar and Status Line controls.
pub struct StudioHeaderBars {
    pub menu_bar_host: Ref<Border>,
    pub status_line_host: Ref<Border>,
    pub menu_set_combo: Ref<ComboBox>,
    pub workspace_combo: Ref<ComboBox>,
    pub snap_toggle: Ref<ToggleButton>,
    pub shadows_toggle: Ref<ToggleButton>,
    pub refl_toggle: Ref<ToggleButton>,
    pub ao_toggle: Ref<ToggleButton>,
    pub ipr_toggle: Ref<ToggleButton>,
    pub pause_toggle: Ref<ToggleButton>,
    syncing: Rc<Cell<bool>>,
}

impl StudioHeaderBars {
    /// Construct Row 1 (Main Menu Bar) and Row 2 (DCC Status Line) using native FerroUI controls.
    pub fn new(dispatch: Rc<dyn Fn(StudioRibbonCommand)>) -> Self {
        let syncing = Rc::new(Cell::new(false));

        // =====================================================================
        // ROW 1: NATIVE FERROUI MAIN MENU BAR
        // =====================================================================
        let menu = Menu::new();
        menu.set_background(Some(brush(STUDIO_CHROME_DIM)));
        menu.set_font_size(11.5);
        menu.set_min_height(26.0);
        menu.set_vertical_alignment(VerticalAlignment::Center);

        // File
        let m_file = menu_root("File");
        add_item(
            &m_file,
            menu_action(
                "New / Reset Scene",
                StudioRibbonCommand::LoadScene(StudioPresetScene::ReflectiveSpheres),
                &dispatch,
            ),
        );
        add_sep(&m_file);
        let m_open = menu_root("Open Curated Scene");
        for preset in StudioPresetScene::ALL {
            add_item(
                &m_open,
                menu_action(
                    preset.title(),
                    StudioRibbonCommand::LoadScene(preset),
                    &dispatch,
                ),
            );
        }
        add_item(&m_file, m_open);
        add_item(
            &m_file,
            menu_action(
                "Import Wavefront OBJ (.obj)...",
                StudioRibbonCommand::ImportObjFileDialog,
                &dispatch,
            ),
        );
        add_sep(&m_file);
        add_item(
            &m_file,
            menu_action(
                "Reset Progressive Accumulation",
                StudioRibbonCommand::ResetAccumulation,
                &dispatch,
            ),
        );
        add_item(
            &m_file,
            menu_action("Reset Camera", StudioRibbonCommand::ResetCamera, &dispatch),
        );

        // Edit
        let m_edit = menu_root("Edit");
        add_item(
            &m_edit,
            menu_action("Undo  (Ctrl+Z)", StudioRibbonCommand::Undo, &dispatch),
        );
        add_item(
            &m_edit,
            menu_action("Redo  (Ctrl+Y)", StudioRibbonCommand::Redo, &dispatch),
        );
        add_sep(&m_edit);
        add_item(
            &m_edit,
            menu_action(
                "Duplicate Selected  (Ctrl+D)",
                StudioRibbonCommand::Duplicate,
                &dispatch,
            ),
        );
        add_item(
            &m_edit,
            menu_action(
                "Delete Selected  (Del)",
                StudioRibbonCommand::Delete,
                &dispatch,
            ),
        );
        add_sep(&m_edit);
        add_item(
            &m_edit,
            menu_action(
                "Zero Transform Channels",
                StudioRibbonCommand::ResetTransform,
                &dispatch,
            ),
        );

        // Create
        let m_create = menu_root("Create");
        let m_poly = menu_root("Polygon Primitives");
        for (lbl, spec) in [
            ("Cube", PrimitiveSpec::default_cube()),
            ("Sphere", PrimitiveSpec::default_sphere()),
            ("Cylinder", PrimitiveSpec::default_cylinder()),
            ("Cone", PrimitiveSpec::default_cone()),
            ("Torus", PrimitiveSpec::default_torus()),
            ("Prism", PrimitiveSpec::default_prism()),
            ("Capsule", PrimitiveSpec::default_capsule()),
            ("Beveled Block", PrimitiveSpec::default_beveled_block()),
        ] {
            add_item(
                &m_poly,
                menu_action(lbl, StudioRibbonCommand::AddPrimitive(spec), &dispatch),
            );
        }
        add_item(&m_create, m_poly);
        add_sep(&m_create);
        add_item(
            &m_create,
            menu_action("Point Light", StudioRibbonCommand::AddLight, &dispatch),
        );
        let m_cams = menu_root("Camera Views");
        for v in CameraPresetView::ALL {
            add_item(
                &m_cams,
                menu_action(
                    v.label(),
                    StudioRibbonCommand::ApplyCameraView(v),
                    &dispatch,
                ),
            );
        }
        add_item(&m_create, m_cams);

        // Select
        let m_select = menu_root("Select");
        for (lbl, tool) in [
            ("Select Tool  (Q)", TransformTool::Select),
            ("Move Tool  (W)", TransformTool::Translate),
            ("Rotate Tool  (E)", TransformTool::Rotate),
            ("Scale Tool  (R)", TransformTool::Scale),
        ] {
            add_item(
                &m_select,
                menu_action(lbl, StudioRibbonCommand::SelectTool(tool), &dispatch),
            );
        }
        add_sep(&m_select);
        add_item(
            &m_select,
            menu_action(
                "Frame Selected  (F)",
                StudioRibbonCommand::FrameSelected,
                &dispatch,
            ),
        );
        add_item(
            &m_select,
            menu_action("Frame All  (A)", StudioRibbonCommand::FrameAll, &dispatch),
        );

        // Modify
        let m_modify = menu_root("Modify");
        add_item(
            &m_modify,
            menu_action(
                "Reset Transform",
                StudioRibbonCommand::ResetTransform,
                &dispatch,
            ),
        );
        add_item(
            &m_modify,
            menu_action(
                "Drop to Ground Plane (Y=0)",
                StudioRibbonCommand::DropToGround,
                &dispatch,
            ),
        );
        add_item(
            &m_modify,
            menu_action(
                "Toggle Grid Snap",
                StudioRibbonCommand::ToggleSnapGrid,
                &dispatch,
            ),
        );

        // Display
        let m_display = menu_root("Display");
        for (lbl, q) in [
            ("4 — Draft Path Trace", 4),
            ("5 — Smooth Shaded", 5),
            ("6 — PBR Reflections", 6),
            ("7 — Full Global Illumination", 7),
        ] {
            add_item(
                &m_display,
                menu_action(lbl, StudioRibbonCommand::SetDisplayQuality(q), &dispatch),
            );
        }
        add_sep(&m_display);
        add_item(
            &m_display,
            menu_action(
                "Toggle Viewport Poly / RT HUD",
                StudioRibbonCommand::ToggleViewportHud,
                &dispatch,
            ),
        );
        add_item(
            &m_display,
            menu_action(
                "Toggle 3D Transform Gizmo",
                StudioRibbonCommand::ToggleViewportGizmo,
                &dispatch,
            ),
        );
        add_item(
            &m_display,
            menu_action(
                "Toggle 3D Axis Triad",
                StudioRibbonCommand::ToggleViewportAxes,
                &dispatch,
            ),
        );

        // Windows
        let m_windows = menu_root("Windows");
        add_item(
            &m_windows,
            menu_action(
                "Outliner",
                StudioRibbonCommand::FocusLeftDock(DOCK_ID_OUTLINER.to_owned()),
                &dispatch,
            ),
        );
        add_item(
            &m_windows,
            menu_action(
                "Content Browser",
                StudioRibbonCommand::FocusLeftDock(DOCK_ID_CONTENT_BROWSER.to_owned()),
                &dispatch,
            ),
        );
        add_sep(&m_windows);
        add_item(
            &m_windows,
            menu_action(
                "Channel Box / Layer Editor",
                StudioRibbonCommand::FocusRightDock(DOCK_ID_CHANNEL_BOX.to_owned()),
                &dispatch,
            ),
        );
        add_item(
            &m_windows,
            menu_action(
                "Attribute Editor",
                StudioRibbonCommand::FocusRightDock(DOCK_ID_ATTRIBUTE_EDITOR.to_owned()),
                &dispatch,
            ),
        );
        add_item(
            &m_windows,
            menu_action(
                "Render Settings",
                StudioRibbonCommand::FocusRightDock(DOCK_ID_RENDER_SETTINGS.to_owned()),
                &dispatch,
            ),
        );
        add_sep(&m_windows);
        add_item(
            &m_windows,
            menu_action(
                "3D Viewport (persp)",
                StudioRibbonCommand::FocusViewportDoc(DOCK_ID_VIEWPORT_3D.to_owned()),
                &dispatch,
            ),
        );
        add_item(
            &m_windows,
            menu_action(
                "Wavefront OBJ (wgpu PBR)",
                StudioRibbonCommand::FocusViewportDoc(DOCK_ID_VIEWPORT_OBJ.to_owned()),
                &dispatch,
            ),
        );
        add_item(
            &m_windows,
            menu_action(
                "Nanite 100M+ Virtual Geometry",
                StudioRibbonCommand::FocusViewportDoc(DOCK_ID_VIEWPORT_NANITE.to_owned()),
                &dispatch,
            ),
        );
        add_item(
            &m_windows,
            menu_action(
                "UI RT Effects Viewport",
                StudioRibbonCommand::FocusViewportDoc(DOCK_ID_VIEWPORT_UIFX.to_owned()),
                &dispatch,
            ),
        );
        add_sep(&m_windows);
        for ws in StudioWorkspacePreset::ALL_DROPDOWN {
            add_item(
                &m_windows,
                menu_action(
                    &format!("Workspace: {}", ws.label()),
                    StudioRibbonCommand::ApplyWorkspace(ws),
                    &dispatch,
                ),
            );
        }

        // Mesh
        let m_mesh = menu_root("Mesh");
        add_item(
            &m_mesh,
            menu_action(
                "Smooth / Subdivide (+1)",
                StudioRibbonCommand::Subdivide,
                &dispatch,
            ),
        );
        add_item(
            &m_mesh,
            menu_action(
                "Toggle Smooth / Flat Normals",
                StudioRibbonCommand::ToggleSmoothNormals,
                &dispatch,
            ),
        );
        add_item(
            &m_mesh,
            menu_action(
                "Drop to Ground (Y=0)",
                StudioRibbonCommand::DropToGround,
                &dispatch,
            ),
        );
        add_sep(&m_mesh);
        let m_shaders = menu_root("Assign Surface Shader");
        for preset in MaterialPreset::ALL {
            add_item(
                &m_shaders,
                menu_action(
                    preset.label(),
                    StudioRibbonCommand::ApplyMaterial(preset),
                    &dispatch,
                ),
            );
        }
        add_item(&m_mesh, m_shaders);

        // Lighting
        let m_lighting = menu_root("Lighting");
        add_item(
            &m_lighting,
            menu_action(
                "Create Point Light",
                StudioRibbonCommand::AddLight,
                &dispatch,
            ),
        );
        add_sep(&m_lighting);
        for rig in LightingPreset::ALL {
            add_item(
                &m_lighting,
                menu_action(
                    rig.label(),
                    StudioRibbonCommand::ApplyLighting(rig),
                    &dispatch,
                ),
            );
        }

        // Render
        let m_render = menu_root("Render");
        add_item(
            &m_render,
            menu_action(
                "Render Current Frame (Reset SPP)",
                StudioRibbonCommand::ResetAccumulation,
                &dispatch,
            ),
        );
        add_item(
            &m_render,
            menu_action(
                "Toggle Fast IPR",
                StudioRibbonCommand::ToggleFastIpr,
                &dispatch,
            ),
        );
        add_item(
            &m_render,
            menu_action(
                "Toggle Pause / Hold",
                StudioRibbonCommand::TogglePause,
                &dispatch,
            ),
        );
        add_sep(&m_render);
        for (lbl, pref) in [
            ("Tier: Auto Best", RayTracingBackendPreference::Auto),
            (
                "Tier: Hardware RT Pipeline",
                RayTracingBackendPreference::HardwarePipeline,
            ),
            (
                "Tier: Hardware Ray Query",
                RayTracingBackendPreference::HardwareRayQuery,
            ),
            (
                "Tier: GPU Compute BVH",
                RayTracingBackendPreference::ComputeBvh,
            ),
            (
                "Tier: CPU Reference",
                RayTracingBackendPreference::CpuReference,
            ),
        ] {
            add_item(
                &m_render,
                menu_action(lbl, StudioRibbonCommand::SetTier(pref), &dispatch),
            );
        }
        add_sep(&m_render);
        let m_uifx = menu_root("UI Ray-Traced Effects");
        for mode in UiRayTracingEffectMode::ALL {
            add_item(
                &m_uifx,
                menu_action(
                    mode.title(),
                    StudioRibbonCommand::SelectUiFxMode(mode),
                    &dispatch,
                ),
            );
        }
        add_item(&m_render, m_uifx);
        let m_nanite = menu_root("Nanite Virtualized Geometry");
        for preset in NanitePresetScene::ALL {
            add_item(
                &m_nanite,
                menu_action(
                    preset.full_title(),
                    StudioRibbonCommand::LoadNaniteScene(preset),
                    &dispatch,
                ),
            );
        }
        add_sep(&m_nanite);
        for mode in NaniteVisualizationMode::ALL {
            add_item(
                &m_nanite,
                menu_action(
                    &format!("View: {}", mode.label()),
                    StudioRibbonCommand::SetNaniteVisMode(mode),
                    &dispatch,
                ),
            );
        }
        add_item(&m_render, m_nanite);
        let m_obj = menu_root("Wavefront OBJ / MTL");
        add_item(
            &m_obj,
            menu_action(
                "Import .OBJ / .MTL File...",
                StudioRibbonCommand::ImportObjFileDialog,
                &dispatch,
            ),
        );
        add_sep(&m_obj);
        for preset in ObjSamplePreset::ALL {
            add_item(
                &m_obj,
                menu_action(
                    preset.title(),
                    StudioRibbonCommand::LoadObjSample(preset),
                    &dispatch,
                ),
            );
        }
        add_sep(&m_obj);
        for mode in ObjRenderMode::ALL {
            add_item(
                &m_obj,
                menu_action(
                    &format!("Shading: {}", mode.label()),
                    StudioRibbonCommand::SetObjRenderMode(mode),
                    &dispatch,
                ),
            );
        }
        add_sep(&m_obj);
        add_item(
            &m_obj,
            menu_action(
                "Send Active OBJ to Ray Tracer",
                StudioRibbonCommand::SendObjToRayTracer,
                &dispatch,
            ),
        );
        add_item(
            &m_obj,
            menu_action(
                "Send Active OBJ to Nanite (64x)",
                StudioRibbonCommand::SendObjToNanite(8),
                &dispatch,
            ),
        );
        add_item(&m_render, m_obj);
        add_item(
            &m_render,
            menu_action(
                "Open Render Settings",
                StudioRibbonCommand::FocusRightDock(DOCK_ID_RENDER_SETTINGS.to_owned()),
                &dispatch,
            ),
        );

        // Help
        let m_help = menu_root("Help");
        add_item(
            &m_help,
            menu_action(
                "Script Command Line Reference",
                StudioRibbonCommand::ShowHelp,
                &dispatch,
            ),
        );
        add_item(
            &m_help,
            menu_action(
                "ProGPU 3-Way RT Capabilities",
                StudioRibbonCommand::FocusRightDock(DOCK_ID_RENDER_SETTINGS.to_owned()),
                &dispatch,
            ),
        );

        for top in [
            m_file, m_edit, m_create, m_select, m_modify, m_display, m_windows, m_mesh, m_lighting,
            m_render, m_help,
        ] {
            menu.items().add(Some(Control::boxed(top)));
        }

        let menu_bar_host = Border::new();
        menu_bar_host.set_background(Some(brush(STUDIO_CHROME_DIM)));
        menu_bar_host.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        menu_bar_host.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        menu_bar_host.set_padding(Thickness::new(4.0, 0.0, 4.0, 0.0));
        menu_bar_host.set_child(Some(menu.upcast::<Control>()));

        // =====================================================================
        // ROW 2: CLASSIC 3D WORKSTATION STATUS LINE
        // =====================================================================
        let status_grid = Grid::new();
        status_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::star()));
        status_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));

        let left_strip = h_strip(3.0);

        // Menu Set Selector ComboBox
        let menu_set_combo = studio_combo_box(
            &[
                "Modeling",
                "Shading",
                "Rendering",
                "Real-Time RT",
                "UI RT Effects",
                "Nanite 100M+",
                "Wavefront OBJ",
            ],
            0,
            132.0,
        );
        {
            let cb = dispatch.clone();
            let sync = syncing.clone();
            let combo = menu_set_combo.clone();
            let _ = menu_set_combo.selection_changed(move |_, _| {
                if sync.get() {
                    return;
                }
                let idx = combo.selected_index();
                if idx >= 0 {
                    cb(StudioRibbonCommand::SelectMenuSet(idx as usize));
                }
            });
        }
        left_strip.children().add(menu_set_combo.clone());
        left_strip.children().add(v_divider(18.0));

        // File / History icon buttons
        let new_btn = icon_button(ICON_NEW_SCENE, 14.0, 22.0, "New / Reset Scene");
        {
            let cb = dispatch.clone();
            new_btn.click(move |_, _| {
                cb(StudioRibbonCommand::LoadScene(
                    StudioPresetScene::ReflectiveSpheres,
                ));
            });
        }
        let undo_btn = icon_button(ICON_UNDO, 14.0, 22.0, "Undo (Ctrl+Z)");
        {
            let cb = dispatch.clone();
            undo_btn.click(move |_, _| cb(StudioRibbonCommand::Undo));
        }
        let redo_btn = icon_button(ICON_REDO, 14.0, 22.0, "Redo (Ctrl+Y)");
        {
            let cb = dispatch.clone();
            redo_btn.click(move |_, _| cb(StudioRibbonCommand::Redo));
        }
        left_strip.children().add(new_btn);
        left_strip.children().add(undo_btn);
        left_strip.children().add(redo_btn);
        left_strip.children().add(v_divider(18.0));

        // Snap & Ray-Tracing Feature ToggleButtons
        let snap_toggle = icon_toggle_button(ICON_SNAP_GRID, 14.0, 22.0, false, "Snap to Grid");
        {
            let cb = dispatch.clone();
            let sync = syncing.clone();
            snap_toggle.click(move |_, _| {
                if !sync.get() {
                    cb(StudioRibbonCommand::ToggleSnapGrid);
                }
            });
        }
        let shadows_toggle =
            icon_toggle_button(ICON_SHADOWS, 14.0, 22.0, true, "Toggle Soft Shadows");
        {
            let cb = dispatch.clone();
            let sync = syncing.clone();
            shadows_toggle.click(move |_, _| {
                if !sync.get() {
                    cb(StudioRibbonCommand::ToggleShadows);
                }
            });
        }
        let refl_toggle = icon_toggle_button(
            ICON_REFLECTIONS,
            14.0,
            22.0,
            true,
            "Toggle Specular Reflections & Refraction",
        );
        {
            let cb = dispatch.clone();
            let sync = syncing.clone();
            refl_toggle.click(move |_, _| {
                if !sync.get() {
                    cb(StudioRibbonCommand::ToggleReflections);
                }
            });
        }
        let ao_toggle = icon_toggle_button(
            ICON_AO_GI,
            14.0,
            22.0,
            true,
            "Toggle Ambient Occlusion & Global Illumination",
        );
        {
            let cb = dispatch.clone();
            let sync = syncing.clone();
            ao_toggle.click(move |_, _| {
                if !sync.get() {
                    cb(StudioRibbonCommand::ToggleAo);
                }
            });
        }
        left_strip.children().add(snap_toggle.clone());
        left_strip.children().add(shadows_toggle.clone());
        left_strip.children().add(refl_toggle.clone());
        left_strip.children().add(ao_toggle.clone());
        left_strip.children().add(v_divider(18.0));

        // Render Quick Cluster (Render Clapboard, Fast IPR, Render Settings, Pause, Reset SPP)
        let render_clap_btn = icon_button(
            ICON_RENDER_CLAP,
            15.0,
            22.0,
            "Render Current Frame (Reset Progressive Accumulation)",
        );
        {
            let cb = dispatch.clone();
            render_clap_btn.click(move |_, _| cb(StudioRibbonCommand::ResetAccumulation));
        }
        let ipr_toggle = icon_toggle_button(
            ICON_RENDER_IPR,
            15.0,
            22.0,
            true,
            "Interactive Progressive Render (Fast IPR)",
        );
        {
            let cb = dispatch.clone();
            let sync = syncing.clone();
            ipr_toggle.click(move |_, _| {
                if !sync.get() {
                    cb(StudioRibbonCommand::ToggleFastIpr);
                }
            });
        }
        let render_settings_btn =
            icon_button(ICON_RENDER_SETTINGS, 15.0, 22.0, "Display Render Settings");
        {
            let cb = dispatch.clone();
            render_settings_btn.click(move |_, _| {
                cb(StudioRibbonCommand::FocusRightDock(
                    DOCK_ID_RENDER_SETTINGS.to_owned(),
                ));
            });
        }
        let pause_toggle =
            icon_toggle_button(ICON_PAUSE, 13.0, 22.0, false, "Hold / Pause Path Tracer");
        {
            let cb = dispatch.clone();
            let sync = syncing.clone();
            pause_toggle.click(move |_, _| {
                if !sync.get() {
                    cb(StudioRibbonCommand::TogglePause);
                }
            });
        }
        let reset_spp_btn = icon_button(ICON_RESET, 14.0, 22.0, "Reset SPP");
        {
            let cb = dispatch.clone();
            reset_spp_btn.click(move |_, _| cb(StudioRibbonCommand::ResetAccumulation));
        }
        left_strip.children().add(render_clap_btn);
        left_strip.children().add(ipr_toggle.clone());
        left_strip.children().add(render_settings_btn);
        left_strip.children().add(pause_toggle.clone());
        left_strip.children().add(reset_spp_btn);

        Grid::set_column(&left_strip, 0);
        status_grid.children().add(left_strip);

        // Right side: Workspace ComboBox + Sidebar Panel Quick Toggles
        let right_strip = h_strip(4.0);
        right_strip.children().add(label(
            "Workspace:",
            10.5,
            FontWeight::Normal,
            STUDIO_TEXT_SECONDARY,
        ));
        let workspace_combo = studio_combo_box(
            &[
                "Studio Classic",
                "Rendering / LookDev",
                "UI RT Effects Lab",
                "Nanite 100M+ Geo",
                "Wavefront OBJ Studio",
                "Expert Viewport",
            ],
            0,
            182.0,
        );
        {
            let cb = dispatch.clone();
            let sync = syncing.clone();
            let combo = workspace_combo.clone();
            let _ = workspace_combo.selection_changed(move |_, _| {
                if sync.get() {
                    return;
                }
                let preset = StudioWorkspacePreset::from_dropdown_index(combo.selected_index());
                cb(StudioRibbonCommand::ApplyWorkspace(preset));
            });
        }
        right_strip.children().add(workspace_combo.clone());
        right_strip.children().add(v_divider(18.0));

        for (icon_spec, tip, dock_id, is_left) in [
            (ICON_PANEL_OUTLINER, "Show Outliner", DOCK_ID_OUTLINER, true),
            (
                ICON_PANEL_CHANNEL,
                "Show Channel Box / Layer Editor",
                DOCK_ID_CHANNEL_BOX,
                false,
            ),
            (
                ICON_PANEL_ATTR,
                "Show Attribute Editor",
                DOCK_ID_ATTRIBUTE_EDITOR,
                false,
            ),
            (
                ICON_RENDER_SETTINGS,
                "Show Render Settings",
                DOCK_ID_RENDER_SETTINGS,
                false,
            ),
        ] {
            let b = icon_button(icon_spec, 14.0, 22.0, tip);
            let cb = dispatch.clone();
            let id = dock_id.to_owned();
            b.click(move |_, _| {
                if is_left {
                    cb(StudioRibbonCommand::FocusLeftDock(id.clone()));
                } else {
                    cb(StudioRibbonCommand::FocusRightDock(id.clone()));
                }
            });
            right_strip.children().add(b);
        }

        Grid::set_column(&right_strip, 1);
        status_grid.children().add(right_strip);

        let status_line_host = Border::new();
        status_line_host.set_background(Some(brush(STUDIO_PANEL_ALT)));
        status_line_host.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        status_line_host.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        status_line_host.set_padding(Thickness::new(6.0, 3.0, 6.0, 3.0));
        status_line_host.set_child(Some(status_grid.upcast::<Control>()));

        Self {
            menu_bar_host,
            status_line_host,
            menu_set_combo,
            workspace_combo,
            snap_toggle,
            shadows_toggle,
            refl_toggle,
            ao_toggle,
            ipr_toggle,
            pause_toggle,
            syncing,
        }
    }

    /// Synchronize Status Line toggles and combo boxes without firing feedback loops.
    #[allow(clippy::too_many_arguments)]
    pub fn sync_state(
        &self,
        menu_set_idx: i32,
        workspace: StudioWorkspacePreset,
        snap_grid: bool,
        shadows: bool,
        reflections: bool,
        ao: bool,
        fast_ipr: bool,
        paused: bool,
    ) {
        self.syncing.set(true);
        if self.menu_set_combo.selected_index() != menu_set_idx {
            self.menu_set_combo.set_selected_index(menu_set_idx);
        }
        let ws_idx = workspace.dropdown_index();
        if self.workspace_combo.selected_index() != ws_idx {
            self.workspace_combo.set_selected_index(ws_idx);
        }
        self.snap_toggle.set_is_checked(Some(snap_grid));
        self.shadows_toggle.set_is_checked(Some(shadows));
        self.refl_toggle.set_is_checked(Some(reflections));
        self.ao_toggle.set_is_checked(Some(ao));
        self.ipr_toggle.set_is_checked(Some(fast_ipr));
        self.pause_toggle.set_is_checked(Some(paused));
        self.syncing.set(false);
    }
}

/// Helper bar color exported for visual harmony across header chrome.
pub fn studio_header_chrome_bg() -> ferroui_base::media::Color {
    STUDIO_CHROME_BG
}
