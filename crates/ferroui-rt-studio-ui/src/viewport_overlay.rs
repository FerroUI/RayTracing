//! Classic 3D DCC Viewport Panel Chrome & Hit-Test-Transparent 3D Canvas Overlays:
//! - Built-in `Menu` Viewport Panel Menu Bar (`View | Shading | Lighting | Show | Renderer | Panels`)
//! - Compact Vector-Icon Viewport Toolbar (`4/5/6/7` shading, shadows, reflections, AO/GI, IPR, turntable)
//! - Top-left translucent Poly/RT HUD (`Verts / Tris / Instances`, `FPS / SPP / Tier`)
//! - Top-right clickable Camera Orientation Pill (`persp | top | front | side`)
//! - Bottom-left live 3D Orientation Axis Triad (`X/Y/Z` dynamically projected from camera basis)
//! - Bottom-center Camera Name Overlay (`persp`)
//! - Live 3D Selected-Object Transform Gizmo (`Q/W/E/R` projected from world space onto the viewport)

use crate::dock_layout::{
    DOCK_ID_VIEWPORT_3D, DOCK_ID_VIEWPORT_NANITE, DOCK_ID_VIEWPORT_OBJ, DOCK_ID_VIEWPORT_UIFX,
};
use crate::menu_status::{
    add_menu_item, add_menu_sep, create_studio_menu, menu_bar_item, menu_check_item,
    menu_leaf_item, menu_radio_item,
};
use crate::ribbon::StudioRibbonCommand;
use ferroui_base::input::{Key, KeyGesture};
use ferroui_base::layout::{HorizontalAlignment, VerticalAlignment};
use ferroui_base::media::{Color, FontWeight, Points};
use ferroui_base::{CornerRadius, Point, Ref, Thickness};
use ferroui_controls::primitives::ToggleButton;
use ferroui_controls::shapes::{Ellipse, Line, Polygon, Rectangle};
use ferroui_controls::{
    Border, Button, Canvas, ColumnDefinition, Control, Grid, GridLength, MenuItem, StackPanel,
    TextBlock,
};
use ferroui_rt_core::{CameraPresetView, LightingPreset, StudioCameraRig, TransformTool};
use ferroui_theme_studio::icons::{
    ICON_AO_GI, ICON_CAMERA, ICON_FRAME_SELECTED, ICON_REFLECTIONS, ICON_RENDER_IPR, ICON_RESET,
    ICON_SHADE_GI, ICON_SHADE_PBR, ICON_SHADE_SOLID, ICON_SHADE_WIRE, ICON_SHADOWS, ICON_TURNTABLE,
};
use ferroui_theme_studio::tokens::{
    STUDIO_ACCENT, STUDIO_AXIS_X, STUDIO_AXIS_Y, STUDIO_AXIS_Z, STUDIO_BORDER_STRONG,
    STUDIO_CHROME_BG, STUDIO_CHROME_DIM, STUDIO_PANEL_ALT, STUDIO_TEXT_BRIGHT, STUDIO_TEXT_PRIMARY,
    STUDIO_TEXT_SECONDARY, brush,
};
use ferroui_theme_studio::widgets::{
    h_strip, icon_button, icon_toggle_button, label, mono_label, studio_button, v_divider,
};
use progpu::ray_tracing::RayTracingBackendPreference;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

#[derive(Clone, Copy, PartialEq, Eq)]
struct GizmoCacheKey {
    visible: bool,
    tool: TransformTool,
    origin_bits: Option<[u32; 3]>,
    cam_bits: [u32; 7],
    stage_bits: [u64; 2],
    render_dims: (u32, u32),
}

/// Complete Viewport header (Panel Menu Bar + Icon Toolbar) and live 3D Canvas overlay layer.
pub struct StudioViewportChrome {
    pub panel_menu_bar: Ref<Border>,
    pub icon_toolbar: Ref<Border>,
    pub overlay_root: Ref<Grid>,
    pub quality_toggles: Vec<(u8, Ref<ToggleButton>)>,
    pub shadows_toggle: Ref<ToggleButton>,
    pub refl_toggle: Ref<ToggleButton>,
    pub ao_toggle: Ref<ToggleButton>,
    pub ipr_toggle: Ref<ToggleButton>,
    pub turntable_toggle: Ref<ToggleButton>,
    pub cam_lens_badge: Ref<TextBlock>,
    pub cam_pill_buttons: Vec<(CameraPresetView, Ref<Button>)>,

    // Synced Viewport panel menu items
    mi_qualities: Vec<(u8, Ref<MenuItem>)>,
    mi_shadows: Ref<MenuItem>,
    mi_refl: Ref<MenuItem>,
    mi_ao: Ref<MenuItem>,
    mi_hud: Ref<MenuItem>,
    mi_gizmo: Ref<MenuItem>,
    mi_axes: Ref<MenuItem>,
    mi_tiers: Vec<(RayTracingBackendPreference, Ref<MenuItem>)>,

    // HUD & Overlays
    hud_box: Ref<Border>,
    hud_line1: Ref<TextBlock>,
    hud_line2: Ref<TextBlock>,
    cam_bottom_lbl: Ref<TextBlock>,
    axis_canvas: Ref<Canvas>,
    axis_lines: [(Ref<Line>, Ref<TextBlock>); 3],
    gizmo_canvas: Ref<Canvas>,

    last_axis_key: RefCell<Option<(bool, u32, u32)>>,
    last_gizmo_key: RefCell<Option<GizmoCacheKey>>,
    syncing: Rc<Cell<bool>>,
}

impl StudioViewportChrome {
    pub fn new(dispatch: Rc<dyn Fn(StudioRibbonCommand)>) -> Self {
        let syncing = Rc::new(Cell::new(false));
        let fs = 11.0;

        // =====================================================================
        // 1. VIEWPORT PANEL MENU BAR (`View | Shading | Lighting | Show | Renderer | Panels`)
        // =====================================================================
        let vp_menu = create_studio_menu(22.0, fs);

        let m_view = menu_bar_item("View", fs);
        for v in CameraPresetView::ALL {
            add_menu_item(
                &m_view,
                menu_leaf_item(
                    &format!("Camera: {}", v.label()),
                    None,
                    fs,
                    StudioRibbonCommand::ApplyCameraView(v),
                    &dispatch,
                ),
            );
        }
        add_menu_sep(&m_view);
        add_menu_item(
            &m_view,
            menu_leaf_item(
                "Frame Selected",
                Some(KeyGesture::from_key(Key::F)),
                fs,
                StudioRibbonCommand::FrameSelected,
                &dispatch,
            ),
        );
        add_menu_item(
            &m_view,
            menu_leaf_item(
                "Frame All",
                Some(KeyGesture::from_key(Key::A)),
                fs,
                StudioRibbonCommand::FrameAll,
                &dispatch,
            ),
        );
        add_menu_item(
            &m_view,
            menu_leaf_item(
                "Default Home View",
                None,
                fs,
                StudioRibbonCommand::ResetCamera,
                &dispatch,
            ),
        );

        let m_shading = menu_bar_item("Shading", fs);
        let mut mi_qualities = Vec::new();
        for (lbl, key, q) in [
            ("Draft Path Trace", Key::D4, 4u8),
            ("Smooth Shaded", Key::D5, 5u8),
            ("PBR Reflections", Key::D6, 6u8),
            ("Full Global Illumination", Key::D7, 7u8),
        ] {
            let mi = menu_radio_item(
                lbl,
                "vp_display_quality",
                q == 6,
                Some(KeyGesture::from_key(key)),
                fs,
                StudioRibbonCommand::SetDisplayQuality(q),
                &dispatch,
            );
            add_menu_item(&m_shading, mi.clone());
            mi_qualities.push((q, mi));
        }

        let m_lighting = menu_bar_item("Lighting", fs);
        let mi_shadows = menu_check_item(
            "Soft Shadows",
            true,
            None,
            fs,
            StudioRibbonCommand::ToggleShadows,
            &dispatch,
        );
        let mi_refl = menu_check_item(
            "Specular Reflections",
            true,
            None,
            fs,
            StudioRibbonCommand::ToggleReflections,
            &dispatch,
        );
        let mi_ao = menu_check_item(
            "Ambient Occlusion / GI",
            true,
            None,
            fs,
            StudioRibbonCommand::ToggleAo,
            &dispatch,
        );
        add_menu_item(&m_lighting, mi_shadows.clone());
        add_menu_item(&m_lighting, mi_refl.clone());
        add_menu_item(&m_lighting, mi_ao.clone());
        add_menu_sep(&m_lighting);
        for rig in LightingPreset::ALL {
            add_menu_item(
                &m_lighting,
                menu_leaf_item(
                    rig.label(),
                    None,
                    fs,
                    StudioRibbonCommand::ApplyLighting(rig),
                    &dispatch,
                ),
            );
        }

        let m_show = menu_bar_item("Show", fs);
        let mi_hud = menu_check_item(
            "Poly / RT Heads-Up Display",
            true,
            None,
            fs,
            StudioRibbonCommand::ToggleViewportHud,
            &dispatch,
        );
        let mi_gizmo = menu_check_item(
            "3D Transform Manipulator Gizmo",
            true,
            None,
            fs,
            StudioRibbonCommand::ToggleViewportGizmo,
            &dispatch,
        );
        let mi_axes = menu_check_item(
            "3D Orientation Axis Triad",
            true,
            None,
            fs,
            StudioRibbonCommand::ToggleViewportAxes,
            &dispatch,
        );
        add_menu_item(&m_show, mi_hud.clone());
        add_menu_item(&m_show, mi_gizmo.clone());
        add_menu_item(&m_show, mi_axes.clone());

        let m_renderer = menu_bar_item("Renderer", fs);
        let mut mi_tiers = Vec::new();
        for (lbl, pref) in [
            ("Auto (Best)", RayTracingBackendPreference::Auto),
            (
                "Hardware RT Pipeline",
                RayTracingBackendPreference::HardwarePipeline,
            ),
            (
                "Hardware Ray Query",
                RayTracingBackendPreference::HardwareRayQuery,
            ),
            ("GPU Compute BVH", RayTracingBackendPreference::ComputeBvh),
            ("CPU Reference", RayTracingBackendPreference::CpuReference),
        ] {
            let mi = menu_radio_item(
                lbl,
                "vp_rt_tier",
                pref == RayTracingBackendPreference::Auto,
                None,
                fs,
                StudioRibbonCommand::SetTier(pref),
                &dispatch,
            );
            add_menu_item(&m_renderer, mi.clone());
            mi_tiers.push((pref, mi));
        }

        let m_panels = menu_bar_item("Panels", fs);
        add_menu_item(
            &m_panels,
            menu_leaf_item(
                "Perspective (persp)",
                None,
                fs,
                StudioRibbonCommand::FocusViewportDoc(DOCK_ID_VIEWPORT_3D.to_owned()),
                &dispatch,
            ),
        );
        add_menu_item(
            &m_panels,
            menu_leaf_item(
                "Mesh Viewer",
                None,
                fs,
                StudioRibbonCommand::FocusViewportDoc(DOCK_ID_VIEWPORT_OBJ.to_owned()),
                &dispatch,
            ),
        );
        add_menu_item(
            &m_panels,
            menu_leaf_item(
                "Virtual Geometry",
                None,
                fs,
                StudioRibbonCommand::FocusViewportDoc(DOCK_ID_VIEWPORT_NANITE.to_owned()),
                &dispatch,
            ),
        );
        add_menu_item(
            &m_panels,
            menu_leaf_item(
                "Optical Preview",
                None,
                fs,
                StudioRibbonCommand::FocusViewportDoc(DOCK_ID_VIEWPORT_UIFX.to_owned()),
                &dispatch,
            ),
        );

        for top in [m_view, m_shading, m_lighting, m_show, m_renderer, m_panels] {
            vp_menu.items().add(Some(Control::boxed(top)));
        }

        let panel_menu_bar = Border::new();
        panel_menu_bar.set_background(Some(brush(STUDIO_CHROME_DIM)));
        panel_menu_bar.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        panel_menu_bar.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        panel_menu_bar.set_padding(Thickness::new(4.0, 0.0, 4.0, 0.0));
        panel_menu_bar.set_child(Some(vp_menu.upcast::<Control>()));

        // =====================================================================
        // 2. VIEWPORT ICON TOOLBAR (zero clipped text, crisp vector icons)
        // =====================================================================
        let tb_grid = Grid::new();
        tb_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::star()));
        tb_grid
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));

        let tb_left = h_strip(2.0);
        let cam_btn = icon_button(ICON_CAMERA, 14.0, 21.0, "Frame Selected Camera (F)");
        {
            let cb = dispatch.clone();
            cam_btn.click(move |_, _| cb(StudioRibbonCommand::FrameSelected));
        }
        tb_left.children().add(cam_btn);
        tb_left.children().add(v_divider(15.0));

        let mut quality_toggles = Vec::new();
        for (q, icon_spec, tip) in [
            (4u8, ICON_SHADE_WIRE, "4 — Draft Path Trace (Fast)"),
            (5u8, ICON_SHADE_SOLID, "5 — Smooth Shaded"),
            (6u8, ICON_SHADE_PBR, "6 — PBR Reflections & Refraction"),
            (7u8, ICON_SHADE_GI, "7 — Full Global Illumination & GI"),
        ] {
            let t = icon_toggle_button(icon_spec, 14.0, 21.0, q == 6, tip);
            let cb = dispatch.clone();
            let sync = syncing.clone();
            t.click(move |_, _| {
                if !sync.get() {
                    cb(StudioRibbonCommand::SetDisplayQuality(q));
                }
            });
            tb_left.children().add(t.clone());
            quality_toggles.push((q, t));
        }

        tb_left.children().add(v_divider(15.0));

        let shadows_toggle = icon_toggle_button(ICON_SHADOWS, 14.0, 21.0, true, "Soft Shadows");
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
            21.0,
            true,
            "Specular Reflections / Glass",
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
        let ao_toggle = icon_toggle_button(ICON_AO_GI, 14.0, 21.0, true, "Ambient Occlusion / GI");
        {
            let cb = dispatch.clone();
            let sync = syncing.clone();
            ao_toggle.click(move |_, _| {
                if !sync.get() {
                    cb(StudioRibbonCommand::ToggleAo);
                }
            });
        }
        tb_left.children().add(shadows_toggle.clone());
        tb_left.children().add(refl_toggle.clone());
        tb_left.children().add(ao_toggle.clone());
        tb_left.children().add(v_divider(15.0));

        let ipr_toggle = icon_toggle_button(
            ICON_RENDER_IPR,
            14.0,
            21.0,
            true,
            "Fast Interactive IPR Scaling",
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
        let turntable_toggle =
            icon_toggle_button(ICON_TURNTABLE, 14.0, 21.0, false, "Turntable Auto-Orbit");
        {
            let cb = dispatch.clone();
            let sync = syncing.clone();
            turntable_toggle.click(move |_, _| {
                if !sync.get() {
                    cb(StudioRibbonCommand::ToggleTurntable);
                }
            });
        }
        let frame_btn = icon_button(ICON_FRAME_SELECTED, 14.0, 21.0, "Frame Selected (F)");
        {
            let cb = dispatch.clone();
            frame_btn.click(move |_, _| cb(StudioRibbonCommand::FrameSelected));
        }
        let reset_cam_btn = icon_button(ICON_RESET, 13.0, 21.0, "Reset Camera");
        {
            let cb = dispatch.clone();
            reset_cam_btn.click(move |_, _| cb(StudioRibbonCommand::ResetCamera));
        }
        tb_left.children().add(ipr_toggle.clone());
        tb_left.children().add(turntable_toggle.clone());
        tb_left.children().add(frame_btn);
        tb_left.children().add(reset_cam_btn);

        Grid::set_column(&tb_left, 0);
        tb_grid.children().add(tb_left);

        let cam_lens_badge = mono_label("persp · 44°", 10.5, STUDIO_TEXT_SECONDARY);
        cam_lens_badge.set_margin(Thickness::new(6.0, 0.0, 2.0, 0.0));
        Grid::set_column(&cam_lens_badge, 1);
        tb_grid.children().add(cam_lens_badge.clone());

        let icon_toolbar = Border::new();
        icon_toolbar.set_background(Some(brush(STUDIO_CHROME_BG)));
        icon_toolbar.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        icon_toolbar.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        icon_toolbar.set_padding(Thickness::new(5.0, 2.0, 6.0, 2.0));
        icon_toolbar.set_child(Some(tb_grid.upcast::<Control>()));

        // =====================================================================
        // 3. VIEWPORT OVERLAY LAYER (Poly/RT HUD, Camera Pill, Axis Triad, 3D Gizmo)
        // =====================================================================
        let overlay_root = Grid::new();
        overlay_root.set_horizontal_alignment(HorizontalAlignment::Stretch);
        overlay_root.set_vertical_alignment(VerticalAlignment::Stretch);

        // Full-stage 3D Selected-Object Transform Gizmo Canvas (hit-test-transparent!)
        let gizmo_canvas = Canvas::new();
        gizmo_canvas.set_horizontal_alignment(HorizontalAlignment::Stretch);
        gizmo_canvas.set_vertical_alignment(VerticalAlignment::Stretch);
        gizmo_canvas.set_is_hit_test_visible(false);
        overlay_root.children().add(gizmo_canvas.clone());

        // Top-left Translucent Poly / RT Stats HUD
        let hud_line1 = mono_label("Tris: 0   Nodes: 0   Lights: 0", 10.0, STUDIO_TEXT_BRIGHT);
        let hud_line2 = mono_label(
            "Initializing renderer...",
            10.0,
            Color::from_rgb(0x88, 0xC4, 0xEC),
        );
        let hud_stack = StackPanel::new();
        hud_stack.set_spacing(1.0);
        hud_stack.children().add(hud_line1.clone());
        hud_stack.children().add(hud_line2.clone());

        let hud_box = Border::new();
        hud_box.set_horizontal_alignment(HorizontalAlignment::Left);
        hud_box.set_vertical_alignment(VerticalAlignment::Top);
        hud_box.set_margin(Thickness::new(8.0, 7.0, 0.0, 0.0));
        hud_box.set_padding(Thickness::new(7.0, 4.0, 7.0, 4.0));
        hud_box.set_corner_radius(CornerRadius::uniform(2.0));
        hud_box.set_background(Some(brush(Color::from_argb(0xB0, 0x18, 0x1B, 0x20))));
        hud_box.set_border_brush(Some(brush(Color::from_argb(0x66, 0x52, 0x85, 0xA6))));
        hud_box.set_border_thickness(Thickness::uniform(1.0));
        hud_box.set_is_hit_test_visible(false);
        hud_box.set_child(Some(hud_stack.upcast::<Control>()));
        overlay_root.children().add(hud_box.clone());

        // Top-right Clickable Camera Orientation Pill (`Persp | Front | Right | Top | Back | Iso`)
        let cam_pill_strip = h_strip(2.0);
        let mut cam_pill_buttons = Vec::new();
        for v in CameraPresetView::ALL {
            let b = studio_button(v.label());
            b.set_padding(Thickness::new(5.0, 1.0, 5.0, 1.0));
            b.set_font_size(9.5);
            b.set_border_thickness(Thickness::uniform(0.0));
            b.set_background(Some(brush(Color::from_argb(0x00, 0x00, 0x00, 0x00))));
            let cb = dispatch.clone();
            b.click(move |_, _| cb(StudioRibbonCommand::ApplyCameraView(v)));
            cam_pill_strip.children().add(b.clone());
            cam_pill_buttons.push((v, b));
        }
        let cam_pill_box = Border::new();
        cam_pill_box.set_horizontal_alignment(HorizontalAlignment::Right);
        cam_pill_box.set_vertical_alignment(VerticalAlignment::Top);
        cam_pill_box.set_margin(Thickness::new(0.0, 7.0, 8.0, 0.0));
        cam_pill_box.set_padding(Thickness::new(2.0, 2.0, 2.0, 2.0));
        cam_pill_box.set_corner_radius(CornerRadius::uniform(2.0));
        cam_pill_box.set_background(Some(brush(Color::from_argb(0xB4, 0x1A, 0x1D, 0x22))));
        cam_pill_box.set_border_brush(Some(brush(Color::from_argb(0x88, 0x38, 0x3C, 0x44))));
        cam_pill_box.set_border_thickness(Thickness::uniform(1.0));
        cam_pill_box.set_child(Some(cam_pill_strip.upcast::<Control>()));
        overlay_root.children().add(cam_pill_box);

        // Bottom-left Live 3D Orientation Axis Triad (`Canvas` 64x64)
        let axis_canvas = Canvas::new();
        axis_canvas.set_width(64.0);
        axis_canvas.set_height(64.0);
        axis_canvas.set_horizontal_alignment(HorizontalAlignment::Left);
        axis_canvas.set_vertical_alignment(VerticalAlignment::Bottom);
        axis_canvas.set_margin(Thickness::new(10.0, 0.0, 0.0, 10.0));
        axis_canvas.set_is_hit_test_visible(false);

        let make_axis = |name: &str, color: Color| {
            let line = Line::new();
            line.set_stroke(Some(brush(color)));
            line.set_stroke_thickness(2.0);
            line.set_start_point(Point::new(32.0, 32.0));
            line.set_end_point(Point::new(54.0, 32.0));
            let txt = label(name, 9.5, FontWeight::Bold, color);
            axis_canvas.children().add(line.clone());
            axis_canvas.children().add(txt.clone());
            (line, txt)
        };
        let axis_x = make_axis("X", STUDIO_AXIS_X);
        let axis_y = make_axis("Y", STUDIO_AXIS_Y);
        let axis_z = make_axis("Z", STUDIO_AXIS_Z);
        let origin_dot = Ellipse::new();
        origin_dot.set_width(5.0);
        origin_dot.set_height(5.0);
        origin_dot.set_fill(Some(brush(STUDIO_TEXT_BRIGHT)));
        Canvas::set_left(&origin_dot, 29.5);
        Canvas::set_top(&origin_dot, 29.5);
        axis_canvas.children().add(origin_dot);
        overlay_root.children().add(axis_canvas.clone());

        // Bottom-center Camera Name Overlay (`persp`)
        let cam_bottom_lbl = label(
            "persp",
            11.5,
            FontWeight::SemiBold,
            Color::from_argb(0xCC, 0xE6, 0xEC, 0xF2),
        );
        cam_bottom_lbl.set_horizontal_alignment(HorizontalAlignment::Center);
        cam_bottom_lbl.set_vertical_alignment(VerticalAlignment::Bottom);
        cam_bottom_lbl.set_margin(Thickness::new(0.0, 0.0, 0.0, 8.0));
        cam_bottom_lbl.set_is_hit_test_visible(false);
        overlay_root.children().add(cam_bottom_lbl.clone());

        Self {
            panel_menu_bar,
            icon_toolbar,
            overlay_root,
            quality_toggles,
            shadows_toggle,
            refl_toggle,
            ao_toggle,
            ipr_toggle,
            turntable_toggle,
            cam_lens_badge,
            cam_pill_buttons,
            mi_qualities,
            mi_shadows,
            mi_refl,
            mi_ao,
            mi_hud,
            mi_gizmo,
            mi_axes,
            mi_tiers,
            hud_box,
            hud_line1,
            hud_line2,
            cam_bottom_lbl,
            axis_canvas,
            axis_lines: [axis_x, axis_y, axis_z],
            gizmo_canvas,
            last_axis_key: RefCell::new(None),
            last_gizmo_key: RefCell::new(None),
            syncing,
        }
    }

    /// Sync viewport toolbar toggles, panel menu checkmarks, and camera pill without feedback loops.
    #[allow(clippy::too_many_arguments)]
    pub fn sync_toolbar(
        &self,
        quality: u8,
        shadows: bool,
        reflections: bool,
        ao: bool,
        fast_ipr: bool,
        turntable: bool,
        show_hud: bool,
        show_gizmo: bool,
        show_axes: bool,
        tier_pref: RayTracingBackendPreference,
        view: CameraPresetView,
        fov_deg: f32,
    ) {
        self.syncing.set(true);
        for (q, t) in &self.quality_toggles {
            t.set_is_checked(Some(*q == quality));
        }
        self.shadows_toggle.set_is_checked(Some(shadows));
        self.refl_toggle.set_is_checked(Some(reflections));
        self.ao_toggle.set_is_checked(Some(ao));
        self.ipr_toggle.set_is_checked(Some(fast_ipr));
        self.turntable_toggle.set_is_checked(Some(turntable));
        self.cam_lens_badge
            .set_text(Some(&format!("{} · {:.0}°", view.label(), fov_deg)));
        self.cam_bottom_lbl.set_text(Some(view.label()));
        for (v, btn) in &self.cam_pill_buttons {
            btn.set_background(Some(brush(if *v == view {
                STUDIO_ACCENT
            } else {
                Color::from_argb(0x00, 0x00, 0x00, 0x00)
            })));
            btn.set_foreground(Some(brush(if *v == view {
                STUDIO_TEXT_BRIGHT
            } else {
                STUDIO_TEXT_SECONDARY
            })));
        }
        for (q, mi) in &self.mi_qualities {
            mi.set_is_checked(*q == quality);
        }
        self.mi_shadows.set_is_checked(shadows);
        self.mi_refl.set_is_checked(reflections);
        self.mi_ao.set_is_checked(ao);
        self.mi_hud.set_is_checked(show_hud);
        self.mi_gizmo.set_is_checked(show_gizmo);
        self.mi_axes.set_is_checked(show_axes);
        for (pref, mi) in &self.mi_tiers {
            mi.set_is_checked(*pref == tier_pref);
        }
        self.syncing.set(false);
    }

    /// Update the translucent top-left Poly / RT stats HUD.
    pub fn update_hud(&self, visible: bool, line1: &str, line2: &str) {
        self.hud_box.set_is_visible(visible);
        if visible {
            self.hud_line1.set_text(Some(line1));
            self.hud_line2.set_text(Some(line2));
        }
    }

    /// Update the bottom-left live 3D Orientation Axis Triad from the active camera basis.
    pub fn update_axis_triad(&self, visible: bool, camera: &StudioCameraRig) {
        let key = (visible, camera.yaw.to_bits(), camera.pitch.to_bits());
        if *self.last_axis_key.borrow() == Some(key) {
            return;
        }
        *self.last_axis_key.borrow_mut() = Some(key);

        self.axis_canvas.set_is_visible(visible);
        if !visible {
            return;
        }
        let (_, right, up) = camera.to_camera().basis();
        let axes = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let cx = 32.0_f64;
        let cy = 32.0_f64;
        let len = 21.0_f64;
        for (i, axis) in axes.iter().enumerate() {
            let sx = (axis[0] * right[0] + axis[1] * right[1] + axis[2] * right[2]) as f64;
            let sy = (axis[0] * up[0] + axis[1] * up[1] + axis[2] * up[2]) as f64;
            let ex = cx + sx * len;
            let ey = cy - sy * len;
            let (line, txt) = &self.axis_lines[i];
            line.set_start_point(Point::new(cx, cy));
            line.set_end_point(Point::new(ex, ey));
            Canvas::set_left(txt, cx + sx * (len + 7.0) - 4.0);
            Canvas::set_top(txt, cy - sy * (len + 7.0) - 6.0);
        }
    }

    /// Project the selected node's world origin & axes into the viewport stage and draw the
    /// active 3D Transform Manipulator (`Q` Select reticle, `W` Move arrows, `E` Rotate rings,
    /// `R` Scale handles).
    #[allow(clippy::too_many_arguments)]
    pub fn update_transform_gizmo(
        &self,
        visible: bool,
        tool: TransformTool,
        selected_world_pos: Option<[f32; 3]>,
        camera: &StudioCameraRig,
        stage_w: f64,
        stage_h: f64,
        render_w: u32,
        render_h: u32,
    ) {
        let key = GizmoCacheKey {
            visible,
            tool,
            origin_bits: selected_world_pos
                .map(|p| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]),
            cam_bits: [
                camera.target[0].to_bits(),
                camera.target[1].to_bits(),
                camera.target[2].to_bits(),
                camera.yaw.to_bits(),
                camera.pitch.to_bits(),
                camera.distance.to_bits(),
                camera.fov_y_degrees.to_bits(),
            ],
            stage_bits: [stage_w.round().to_bits(), stage_h.round().to_bits()],
            render_dims: (render_w, render_h),
        };
        if *self.last_gizmo_key.borrow() == Some(key) {
            return;
        }
        *self.last_gizmo_key.borrow_mut() = Some(key);

        self.gizmo_canvas.children().clear();
        if !visible || stage_w < 32.0 || stage_h < 32.0 || render_w == 0 || render_h == 0 {
            return;
        }
        let Some(origin) = selected_world_pos else {
            return;
        };

        let aspect = render_w as f32 / render_h as f32;
        let Some((u0, v0, depth)) = camera.project_world_point(origin, aspect) else {
            return;
        };
        if !(-0.1..=1.1).contains(&u0) || !(-0.1..=1.1).contains(&v0) {
            return;
        }

        // Compute the exact Stretch::Uniform fitted image rect inside the viewport stage
        let stage_aspect = stage_w / stage_h;
        let img_aspect = aspect as f64;
        let (img_w, img_h, off_x, off_y) = if stage_aspect > img_aspect {
            let h = stage_h;
            let w = h * img_aspect;
            (w, h, (stage_w - w) * 0.5, 0.0)
        } else {
            let w = stage_w;
            let h = w / img_aspect;
            (w, h, 0.0, (stage_h - h) * 0.5)
        };

        let to_stage = |u: f32, v: f32| -> (f64, f64) {
            (off_x + (u as f64) * img_w, off_y + (v as f64) * img_h)
        };
        let (ox, oy) = to_stage(u0, v0);

        match tool {
            TransformTool::Select => {
                // Crisp cyan/steel-blue selection corner reticle built from filled Rectangles
                let r = 18.0;
                let arm = 6.0;
                let t = 1.6;
                let c_br = brush(Color::from_argb(0xDD, 0x78, 0xC8, 0xF0));
                for (dx, dy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                    let h = Rectangle::new();
                    h.set_width(arm);
                    h.set_height(t);
                    h.set_fill(Some(c_br.clone()));
                    let hx = if dx < 0.0 { ox - r } else { ox + r - arm };
                    let hy = if dy < 0.0 { oy - r } else { oy + r - t };
                    Canvas::set_left(&h, hx);
                    Canvas::set_top(&h, hy);

                    let v = Rectangle::new();
                    v.set_width(t);
                    v.set_height(arm);
                    v.set_fill(Some(c_br.clone()));
                    let vx = if dx < 0.0 { ox - r } else { ox + r - t };
                    let vy = if dy < 0.0 { oy - r } else { oy + r - arm };
                    Canvas::set_left(&v, vx);
                    Canvas::set_top(&v, vy);

                    self.gizmo_canvas.children().add(h);
                    self.gizmo_canvas.children().add(v);
                }
                let center = Ellipse::new();
                center.set_width(5.0);
                center.set_height(5.0);
                center.set_fill(Some(brush(STUDIO_TEXT_BRIGHT)));
                Canvas::set_left(&center, ox - 2.5);
                Canvas::set_top(&center, oy - 2.5);
                self.gizmo_canvas.children().add(center);
            }
            TransformTool::Rotate => {
                // Crisp RGB 3D rotation gimbal rings centered on the selected object
                let outer = Ellipse::new();
                outer.set_width(72.0);
                outer.set_height(72.0);
                outer.set_stroke(Some(brush(STUDIO_AXIS_Z)));
                outer.set_stroke_thickness(1.8);
                Canvas::set_left(&outer, ox - 36.0);
                Canvas::set_top(&outer, oy - 36.0);
                self.gizmo_canvas.children().add(outer);

                let horiz = Ellipse::new();
                horiz.set_width(72.0);
                horiz.set_height(26.0);
                horiz.set_stroke(Some(brush(STUDIO_AXIS_Y)));
                horiz.set_stroke_thickness(1.8);
                Canvas::set_left(&horiz, ox - 36.0);
                Canvas::set_top(&horiz, oy - 13.0);
                self.gizmo_canvas.children().add(horiz);

                let vert = Ellipse::new();
                vert.set_width(26.0);
                vert.set_height(72.0);
                vert.set_stroke(Some(brush(STUDIO_AXIS_X)));
                vert.set_stroke_thickness(1.8);
                Canvas::set_left(&vert, ox - 13.0);
                Canvas::set_top(&vert, oy - 36.0);
                self.gizmo_canvas.children().add(vert);
            }
            TransformTool::Translate | TransformTool::Scale => {
                // Scale world axis length proportionally to camera depth so gizmo stays ~52px
                let world_len = (depth * 0.14).clamp(0.35, 3.0);
                let axis_defs = [
                    ([world_len, 0.0, 0.0], STUDIO_AXIS_X),
                    ([0.0, world_len, 0.0], STUDIO_AXIS_Y),
                    ([0.0, 0.0, world_len], STUDIO_AXIS_Z),
                ];

                for (delta, color) in axis_defs {
                    let tip = [
                        origin[0] + delta[0],
                        origin[1] + delta[1],
                        origin[2] + delta[2],
                    ];
                    let Some((ut, vt, _)) = camera.project_world_point(tip, aspect) else {
                        continue;
                    };
                    let (mut tx, mut ty) = to_stage(ut, vt);
                    let dx = tx - ox;
                    let dy = ty - oy;
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist < 4.0 {
                        continue;
                    }
                    // Clamp projected handle length to 46..58px for crisp readability
                    let clamped = dist.clamp(38.0, 56.0);
                    let ux = dx / dist;
                    let uy = dy / dist;
                    tx = ox + ux * clamped;
                    ty = oy + uy * clamped;

                    let shaft = Line::new();
                    shaft.set_stroke(Some(brush(color)));
                    shaft.set_stroke_thickness(2.2);
                    shaft.set_start_point(Point::new(ox, oy));
                    shaft.set_end_point(Point::new(tx, ty));
                    self.gizmo_canvas.children().add(shaft);

                    if tool == TransformTool::Translate {
                        // Solid arrowhead triangle at tip
                        let px = -uy;
                        let py = ux;
                        let arrow = Polygon::new();
                        arrow.set_fill(Some(brush(color)));
                        arrow.set_points(Some(Points::from_items([
                            Point::new(tx + ux * 8.0, ty + uy * 8.0),
                            Point::new(tx - ux * 2.0 + px * 4.5, ty - uy * 2.0 + py * 4.5),
                            Point::new(tx - ux * 2.0 - px * 4.5, ty - uy * 2.0 - py * 4.5),
                        ])));
                        self.gizmo_canvas.children().add(arrow);
                    } else {
                        // Solid cube handle at tip
                        let cube = Rectangle::new();
                        cube.set_width(8.0);
                        cube.set_height(8.0);
                        cube.set_fill(Some(brush(color)));
                        Canvas::set_left(&cube, tx - 4.0);
                        Canvas::set_top(&cube, ty - 4.0);
                        self.gizmo_canvas.children().add(cube);
                    }
                }

                // Origin center box
                let hub = Rectangle::new();
                hub.set_width(7.0);
                hub.set_height(7.0);
                hub.set_fill(Some(brush(if tool == TransformTool::Scale {
                    Color::from_rgb(0xF2, 0xC9, 0x4C)
                } else {
                    STUDIO_TEXT_BRIGHT
                })));
                hub.set_stroke(Some(brush(STUDIO_BORDER_STRONG)));
                hub.set_stroke_thickness(1.0);
                Canvas::set_left(&hub, ox - 3.5);
                Canvas::set_top(&hub, oy - 3.5);
                self.gizmo_canvas.children().add(hub);
            }
        }
    }
}

/// Subtle surface helper exported for viewport panel chrome consistency.
pub fn viewport_panel_alt_bg() -> Color {
    STUDIO_PANEL_ALT
}

/// Primary HUD text color helper.
pub fn viewport_hud_primary() -> Color {
    STUDIO_TEXT_PRIMARY
}
