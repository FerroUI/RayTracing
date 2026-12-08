//! Classic 3D DCC Top Chrome & Viewport Context Menu:
//! - **Row 1**: Native FerroUI `Menu` Main Menu Bar (`File | Edit | Create | Select | Modify |
//!   Display | Windows | Mesh | Lighting | Render | Samples | Help`) with snappy cascading
//!   submenus, right-aligned keyboard shortcuts (`InputGesture`), live checkmarks/radio
//!   indicators, dedicated `Samples` menu for all curated showcase assets, and click-through-free
//!   outside dismissal.
//! - **Row 2**: Compact 3D Workstation Status Line (`Menu Set ComboBox`, File/History vector
//!   buttons, Snap & Ray-Feature `ToggleButton`s, Render Quick Cluster, Workspace `ComboBox`,
//!   and live-synced Right-Edge Sidebar Panel `ToggleButton`s).
//! - **Viewport Context Menu**: Native FerroUI `ContextMenu` opened on clean viewport right-click.

use crate::dock_layout::{
    DOCK_ID_ATTRIBUTE_EDITOR, DOCK_ID_CHANNEL_BOX, DOCK_ID_MODELING_TOOLKIT, DOCK_ID_OUTLINER,
    DOCK_ID_RENDER_SETTINGS, DOCK_ID_VIEWPORT_3D, DOCK_ID_VIEWPORT_NANITE, DOCK_ID_VIEWPORT_OBJ,
    DOCK_ID_VIEWPORT_UIFX, StudioWorkspacePreset,
};
use crate::ribbon::StudioRibbonCommand;
use ferroui_base::input::{InputManager, Key, KeyGesture, KeyModifiers, PointerPressedEventArgs};
use ferroui_base::interactivity::RoutedEventArgs;
use ferroui_base::layout::VerticalAlignment;
use ferroui_base::media::FontWeight;
use ferroui_base::threading::{DispatcherPriority, DispatcherTimer};
use ferroui_base::{Ref, StyledElement, Thickness, Visual, WeakRef};
use ferroui_controls::platform::{
    DefaultMenuInteractionHandler, DefaultMenuInteractionHandlerOverrides,
};
use ferroui_controls::primitives::ToggleButton;
use ferroui_controls::{
    Border, ColumnDefinition, ComboBox, ContextMenu, Control, Grid, GridLength, Menu, MenuItem,
    MenuItemToggleType, PlacementMode,
};
use ferroui_nanite::{NanitePresetScene, NaniteVisualizationMode};
use ferroui_obj::{ObjRenderMode, ObjSamplePreset};
use ferroui_rt_core::{
    CameraPresetView, LightingPreset, MaterialPreset, PrimitiveSpec, StudioPresetScene,
    TransformTool,
};
use ferroui_rt_ui_effects::UiRayTracingEffectMode;
use ferroui_theme_studio::icons::{
    ICON_AO_GI, ICON_MOVE, ICON_NEW_SCENE, ICON_PANEL_ATTR, ICON_PANEL_CHANNEL,
    ICON_PANEL_OUTLINER, ICON_PAUSE, ICON_REDO, ICON_REFLECTIONS, ICON_RENDER_CLAP,
    ICON_RENDER_IPR, ICON_RENDER_SETTINGS, ICON_RESET, ICON_SHADOWS, ICON_SNAP_GRID, ICON_UNDO,
};
use ferroui_theme_studio::tokens::{
    STUDIO_BORDER_STRONG, STUDIO_CHROME_BG, STUDIO_CHROME_DIM, STUDIO_PANEL_ALT,
    STUDIO_TEXT_SECONDARY, brush,
};
use ferroui_theme_studio::widgets::{
    boxed_text, h_strip, icon_button, icon_toggle_button, label, studio_combo_box, v_divider,
};
use progpu::ray_tracing::RayTracingBackendPreference;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::{Duration, Instant};

// =============================================================================
// Shared Snappy DCC Menu Interaction Engine & Helpers
// =============================================================================

/// Custom [`DefaultMenuInteractionHandlerOverrides`] fixing desktop/browser menu clunkiness:
/// 1. **Zero viewport click-through**: Clicking outside an open menu dismisses the menu and
///    swallows the click so it never accidentally selects 3D objects or resets path tracing.
///    (Clicks targeting a different `Menu` bar still pass through to open it in one click.)
/// 2. **No hover-switch toggle-shut flicker**: Moving across top-level headers while a menu is
///    open switches smoothly; clicking that just-opened header within 350 ms keeps it open
///    instead of immediately flashing it closed.
/// 3. **Instant cascading submenus on hover**: Submenu parents open immediately on pointer enter
///    (eliminating the sluggish 400 ms wait), while sibling close keeps a 140 ms diagonal-travel
///    grace period.
struct StudioMenuInteractionOverrides {
    menu: RefCell<Option<WeakRef<Menu>>>,
    last_hover_switched: Cell<Option<(usize, Instant)>>,
}

impl StudioMenuInteractionOverrides {
    fn new() -> Rc<Self> {
        Rc::new(Self {
            menu: RefCell::new(None),
            last_hover_switched: Cell::new(None),
        })
    }

    fn bind_menu(&self, menu: &Ref<Menu>) {
        *self.menu.borrow_mut() = Some(menu.downgrade());
    }

    fn find_menu_item(e: &RoutedEventArgs) -> Option<Ref<MenuItem>> {
        let mut current = e
            .source()
            .and_then(|src| src.cast::<Control>())
            .map(|c| c.upcast::<StyledElement>());
        while let Some(el) = current {
            if let Some(mi) = el.clone().cast::<MenuItem>() {
                return Some(mi);
            }
            current = el.parent();
        }
        None
    }

    fn item_id(item: &Ref<MenuItem>) -> usize {
        (&**item as *const MenuItem) as usize
    }
}

impl DefaultMenuInteractionHandlerOverrides for StudioMenuInteractionOverrides {
    fn pointer_entered(&self, handler: &DefaultMenuInteractionHandler, e: &RoutedEventArgs) {
        if let Some(item) = Self::find_menu_item(e) {
            if item.is_top_level() {
                let menu_open = self
                    .menu
                    .borrow()
                    .as_ref()
                    .and_then(|w| w.upgrade())
                    .is_some_and(|m| m.is_open());
                let was_open = item.is_sub_menu_open();
                handler.base_pointer_entered(e);
                if menu_open && !was_open && item.is_sub_menu_open() {
                    self.last_hover_switched
                        .set(Some((Self::item_id(&item), Instant::now())));
                }
                return;
            }
            if item.has_sub_menu() {
                handler.base_pointer_entered(e);
                if !item.is_sub_menu_open() {
                    item.open();
                }
                return;
            }
        }
        handler.base_pointer_entered(e);
    }

    fn pointer_pressed(
        &self,
        handler: &DefaultMenuInteractionHandler,
        sender: Option<&Visual>,
        e: &PointerPressedEventArgs,
    ) {
        if let Some(item) = Self::find_menu_item(e)
            && item.is_top_level()
            && item.is_sub_menu_open()
            && let Some((id, when)) = self.last_hover_switched.get()
            && id == Self::item_id(&item)
            && when.elapsed() <= Duration::from_millis(350)
        {
            self.last_hover_switched.set(None);
            e.set_handled(true);
            return;
        }
        self.last_hover_switched.set(None);
        handler.base_pointer_pressed(sender, e);
    }

    fn root_pointer_pressed(
        &self,
        handler: &DefaultMenuInteractionHandler,
        e: &PointerPressedEventArgs,
    ) {
        if let Some(menu) = self.menu.borrow().as_ref().and_then(|w| w.upgrade())
            && menu.is_open()
        {
            let source_el = e.source().and_then(|src| src.cast::<StyledElement>());
            let inside_this_menu = source_el
                .as_ref()
                .is_some_and(|ctrl| menu.is_logical_ancestor_of(Some(ctrl)));
            if !inside_this_menu {
                self.last_hover_switched.set(None);
                menu.close();
                // Allow a click directly on another Menu bar to open that menu in one click,
                // while swallowing clicks on viewports/panels so dismissal never triggers picking.
                let clicked_other_menu = source_el
                    .as_ref()
                    .and_then(|ctrl| ctrl.find_logical_ancestor_of_type::<Menu>(true))
                    .is_some();
                if !clicked_other_menu {
                    e.set_handled(true);
                }
                return;
            }
        }
        handler.base_root_pointer_pressed(e);
    }
}

/// Construct a compact, responsive DCC [`Menu`] wired with [`StudioMenuInteractionOverrides`].
pub(crate) fn create_studio_menu(height: f64, font_size: f64) -> Ref<Menu> {
    let overrides = StudioMenuInteractionOverrides::new();
    let delay_run: ferroui_controls::platform::MenuDelayRun = Rc::new(|action, delay| {
        let clamped = delay.min(Duration::from_millis(140));
        DispatcherTimer::run_once(action, clamped, DispatcherPriority::default()).detach();
    });
    let interaction = DefaultMenuInteractionHandler::with_overrides(
        false,
        InputManager::instance(),
        delay_run,
        overrides.clone(),
    );
    let menu = Menu::with_interaction_handler(interaction);
    overrides.bind_menu(&menu);
    menu.set_background(Some(brush(STUDIO_CHROME_DIM)));
    menu.set_font_size(font_size);
    menu.set_min_height(height);
    menu.set_height(height);
    menu.set_vertical_alignment(VerticalAlignment::Center);
    menu
}

/// Top-level Menu Bar header (`File`, `Edit`, `View`, etc.).
pub(crate) fn menu_bar_item(title: &str, font_size: f64) -> Ref<MenuItem> {
    let item = MenuItem::new();
    item.set_header(Some(boxed_text(title)));
    item.set_font_size(font_size);
    item.set_margin(Thickness::new(1.0, 0.0, 1.0, 0.0));
    item.set_padding(Thickness::new(6.0, 1.0, 6.0, 1.0));
    item
}

/// Nested cascading submenu header inside a dropdown menu (matching sibling leaf row spacing).
pub(crate) fn menu_submenu(title: &str, font_size: f64) -> Ref<MenuItem> {
    let item = MenuItem::new();
    item.set_header(Some(boxed_text(title)));
    item.set_font_size(font_size);
    item.set_padding(Thickness::new(10.0, 3.0, 10.0, 3.0));
    item
}

/// Native WinUI `:separator` hairline inside a dropdown menu.
pub(crate) fn add_menu_sep(parent: &Ref<MenuItem>) {
    let sep = MenuItem::new();
    sep.set_header(Some(boxed_text("-")));
    parent.items().add(Some(Control::boxed(sep)));
}

pub(crate) fn add_menu_item(parent: &Ref<MenuItem>, child: Ref<MenuItem>) {
    parent.items().add(Some(Control::boxed(child)));
}

/// Leaf action menu item with optional right-aligned [`KeyGesture`] shortcut.
pub(crate) fn menu_leaf_item(
    header: &str,
    gesture: Option<KeyGesture>,
    font_size: f64,
    cmd: StudioRibbonCommand,
    dispatch: &Rc<dyn Fn(StudioRibbonCommand)>,
) -> Ref<MenuItem> {
    let item = MenuItem::new();
    item.set_header(Some(boxed_text(header)));
    item.set_font_size(font_size);
    item.set_padding(Thickness::new(10.0, 3.0, 10.0, 3.0));
    if let Some(g) = gesture {
        item.set_input_gesture(Some(g));
    }
    let cb = dispatch.clone();
    item.click(move |_, _| cb(cmd.clone()));
    item
}

/// CheckBox toggle menu item with live checkmark and optional right-aligned shortcut.
pub(crate) fn menu_check_item(
    header: &str,
    checked: bool,
    gesture: Option<KeyGesture>,
    font_size: f64,
    cmd: StudioRibbonCommand,
    dispatch: &Rc<dyn Fn(StudioRibbonCommand)>,
) -> Ref<MenuItem> {
    let item = menu_leaf_item(header, gesture, font_size, cmd, dispatch);
    item.set_toggle_type(MenuItemToggleType::CheckBox);
    item.set_is_checked(checked);
    item
}

/// Radio selection menu item with live radio dot and optional right-aligned shortcut.
pub(crate) fn menu_radio_item(
    header: &str,
    group: &str,
    checked: bool,
    gesture: Option<KeyGesture>,
    font_size: f64,
    cmd: StudioRibbonCommand,
    dispatch: &Rc<dyn Fn(StudioRibbonCommand)>,
) -> Ref<MenuItem> {
    let item = menu_leaf_item(header, gesture, font_size, cmd, dispatch);
    item.set_toggle_type(MenuItemToggleType::Radio);
    item.set_group_name(Some(group.to_owned()));
    item.set_is_checked(checked);
    item
}

/// Build the classic 3D DCC viewport right-click `ContextMenu` (snappy cascading submenus,
/// right-aligned shortcuts, modeling/shading/camera actions).
pub(crate) fn build_viewport_context_menu(
    dispatch: Rc<dyn Fn(StudioRibbonCommand)>,
) -> Ref<ContextMenu> {
    let fs = 11.5;
    let overrides = StudioMenuInteractionOverrides::new();
    let delay_run: ferroui_controls::platform::MenuDelayRun = Rc::new(|action, delay| {
        let clamped = delay.min(Duration::from_millis(120));
        DispatcherTimer::run_once(action, clamped, DispatcherPriority::default()).detach();
    });
    let interaction = DefaultMenuInteractionHandler::with_overrides(
        true,
        InputManager::instance(),
        delay_run,
        overrides,
    );
    let cm = ContextMenu::with_interaction_handler(interaction);
    cm.set_placement(PlacementMode::Pointer);
    cm.set_font_size(fs);

    let add_cm_item = |mi: Ref<MenuItem>| {
        cm.items().add(Some(Control::boxed(mi)));
    };
    let add_cm_sep = || {
        let sep = MenuItem::new();
        sep.set_header(Some(boxed_text("-")));
        cm.items().add(Some(Control::boxed(sep)));
    };

    // Quick Transform Tools
    for (lbl, key, tool) in [
        ("Select Tool", Key::Q, TransformTool::Select),
        ("Move Tool", Key::W, TransformTool::Translate),
        ("Rotate Tool", Key::E, TransformTool::Rotate),
        ("Scale Tool", Key::R, TransformTool::Scale),
    ] {
        add_cm_item(menu_leaf_item(
            lbl,
            Some(KeyGesture::from_key(key)),
            fs,
            StudioRibbonCommand::SelectTool(tool),
            &dispatch,
        ));
    }
    add_cm_sep();

    // Assign Surface Material submenu
    let m_mat = menu_submenu("Assign Material", fs);
    for preset in MaterialPreset::ALL {
        add_menu_item(
            &m_mat,
            menu_leaf_item(
                preset.label(),
                None,
                fs,
                StudioRibbonCommand::ApplyMaterial(preset),
                &dispatch,
            ),
        );
    }
    add_cm_item(m_mat);

    // Create Primitive submenu
    let m_prim = menu_submenu("Create Primitive", fs);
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
        add_menu_item(
            &m_prim,
            menu_leaf_item(
                lbl,
                None,
                fs,
                StudioRibbonCommand::AddPrimitive(spec),
                &dispatch,
            ),
        );
    }
    add_cm_item(m_prim);
    add_cm_sep();

    // Selected Object Operations
    add_cm_item(menu_leaf_item(
        "Smooth / Subdivide (+1)",
        None,
        fs,
        StudioRibbonCommand::Subdivide,
        &dispatch,
    ));
    add_cm_item(menu_leaf_item(
        "Duplicate Selected",
        Some(KeyGesture::new(Key::D, KeyModifiers::CONTROL)),
        fs,
        StudioRibbonCommand::Duplicate,
        &dispatch,
    ));
    add_cm_item(menu_leaf_item(
        "Drop to Ground (Y=0)",
        None,
        fs,
        StudioRibbonCommand::DropToGround,
        &dispatch,
    ));
    add_cm_item(menu_leaf_item(
        "Delete Selected",
        Some(KeyGesture::from_key(Key::Delete)),
        fs,
        StudioRibbonCommand::Delete,
        &dispatch,
    ));
    add_cm_sep();

    // Camera & Render
    add_cm_item(menu_leaf_item(
        "Frame Selected",
        Some(KeyGesture::from_key(Key::F)),
        fs,
        StudioRibbonCommand::FrameSelected,
        &dispatch,
    ));
    add_cm_item(menu_leaf_item(
        "Frame All",
        Some(KeyGesture::from_key(Key::A)),
        fs,
        StudioRibbonCommand::FrameAll,
        &dispatch,
    ));
    add_cm_item(menu_leaf_item(
        "Reset Camera",
        None,
        fs,
        StudioRibbonCommand::ResetCamera,
        &dispatch,
    ));
    add_cm_sep();
    add_cm_item(menu_leaf_item(
        "Render Current Frame (Reset SPP)",
        None,
        fs,
        StudioRibbonCommand::ResetAccumulation,
        &dispatch,
    ));

    cm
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
    // Right-edge Status Line sidebar panel quick toggles (synced with active dock tabs)
    panel_outliner_toggle: Ref<ToggleButton>,
    panel_toolkit_toggle: Ref<ToggleButton>,
    panel_channel_toggle: Ref<ToggleButton>,
    panel_attr_toggle: Ref<ToggleButton>,
    panel_render_toggle: Ref<ToggleButton>,
    // Synced menu check/radio items
    mi_tools: Vec<(TransformTool, Ref<MenuItem>)>,
    mi_snap: Ref<MenuItem>,
    mi_qualities: Vec<(u8, Ref<MenuItem>)>,
    mi_hud: Ref<MenuItem>,
    mi_gizmo: Ref<MenuItem>,
    mi_axes: Ref<MenuItem>,
    mi_ipr: Ref<MenuItem>,
    mi_pause: Ref<MenuItem>,
    mi_tiers: Vec<(RayTracingBackendPreference, Ref<MenuItem>)>,
    // Dedicated `Samples` menu live radio indicators
    mi_rt_scenes: Vec<(StudioPresetScene, Ref<MenuItem>)>,
    mi_obj_samples: Vec<(ObjSamplePreset, Ref<MenuItem>)>,
    mi_nanite_scenes: Vec<(NanitePresetScene, Ref<MenuItem>)>,
    mi_uifx_modes: Vec<(UiRayTracingEffectMode, Ref<MenuItem>)>,
    syncing: Rc<Cell<bool>>,
}

impl StudioHeaderBars {
    /// Construct Row 1 (Main Menu Bar) and Row 2 (DCC Status Line) using native FerroUI controls.
    pub fn new(dispatch: Rc<dyn Fn(StudioRibbonCommand)>) -> Self {
        let syncing = Rc::new(Cell::new(false));
        let fs = 11.5;

        // =====================================================================
        // ROW 1: NATIVE FERROUI MAIN MENU BAR (24px tight DCC chrome)
        // =====================================================================
        let menu = create_studio_menu(24.0, fs);

        // File (clean production scene & import operations)
        let m_file = menu_bar_item("File", fs);
        add_menu_item(
            &m_file,
            menu_leaf_item(
                "New Scene",
                None,
                fs,
                StudioRibbonCommand::LoadScene(StudioPresetScene::ReflectiveSpheres),
                &dispatch,
            ),
        );
        add_menu_item(
            &m_file,
            menu_leaf_item(
                "Import Wavefront OBJ (.obj)...",
                None,
                fs,
                StudioRibbonCommand::ImportObjFileDialog,
                &dispatch,
            ),
        );
        add_menu_sep(&m_file);
        add_menu_item(
            &m_file,
            menu_leaf_item(
                "Reset Progressive Accumulation",
                None,
                fs,
                StudioRibbonCommand::ResetAccumulation,
                &dispatch,
            ),
        );
        add_menu_item(
            &m_file,
            menu_leaf_item(
                "Reset Camera",
                None,
                fs,
                StudioRibbonCommand::ResetCamera,
                &dispatch,
            ),
        );

        // Edit
        let m_edit = menu_bar_item("Edit", fs);
        add_menu_item(
            &m_edit,
            menu_leaf_item(
                "Undo",
                Some(KeyGesture::new(Key::Z, KeyModifiers::CONTROL)),
                fs,
                StudioRibbonCommand::Undo,
                &dispatch,
            ),
        );
        add_menu_item(
            &m_edit,
            menu_leaf_item(
                "Redo",
                Some(KeyGesture::new(Key::Y, KeyModifiers::CONTROL)),
                fs,
                StudioRibbonCommand::Redo,
                &dispatch,
            ),
        );
        add_menu_sep(&m_edit);
        add_menu_item(
            &m_edit,
            menu_leaf_item(
                "Duplicate Selected",
                Some(KeyGesture::new(Key::D, KeyModifiers::CONTROL)),
                fs,
                StudioRibbonCommand::Duplicate,
                &dispatch,
            ),
        );
        add_menu_item(
            &m_edit,
            menu_leaf_item(
                "Delete Selected",
                Some(KeyGesture::from_key(Key::Delete)),
                fs,
                StudioRibbonCommand::Delete,
                &dispatch,
            ),
        );
        add_menu_sep(&m_edit);
        add_menu_item(
            &m_edit,
            menu_leaf_item(
                "Zero Transform Channels",
                None,
                fs,
                StudioRibbonCommand::ResetTransform,
                &dispatch,
            ),
        );

        // Create
        let m_create = menu_bar_item("Create", fs);
        let m_poly = menu_submenu("Polygon Primitives", fs);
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
            add_menu_item(
                &m_poly,
                menu_leaf_item(
                    lbl,
                    None,
                    fs,
                    StudioRibbonCommand::AddPrimitive(spec),
                    &dispatch,
                ),
            );
        }
        add_menu_item(&m_create, m_poly);
        add_menu_sep(&m_create);
        add_menu_item(
            &m_create,
            menu_leaf_item(
                "Point Light",
                None,
                fs,
                StudioRibbonCommand::AddLight,
                &dispatch,
            ),
        );
        let m_cams = menu_submenu("Camera Views", fs);
        for v in CameraPresetView::ALL {
            add_menu_item(
                &m_cams,
                menu_leaf_item(
                    v.label(),
                    None,
                    fs,
                    StudioRibbonCommand::ApplyCameraView(v),
                    &dispatch,
                ),
            );
        }
        add_menu_item(&m_create, m_cams);

        // Select
        let m_select = menu_bar_item("Select", fs);
        let mut mi_tools = Vec::new();
        for (lbl, key, tool) in [
            ("Select Tool", Key::Q, TransformTool::Select),
            ("Move Tool", Key::W, TransformTool::Translate),
            ("Rotate Tool", Key::E, TransformTool::Rotate),
            ("Scale Tool", Key::R, TransformTool::Scale),
        ] {
            let mi = menu_radio_item(
                lbl,
                "main_transform_tool",
                tool == TransformTool::Select,
                Some(KeyGesture::from_key(key)),
                fs,
                StudioRibbonCommand::SelectTool(tool),
                &dispatch,
            );
            add_menu_item(&m_select, mi.clone());
            mi_tools.push((tool, mi));
        }
        add_menu_sep(&m_select);
        add_menu_item(
            &m_select,
            menu_leaf_item(
                "Frame Selected",
                Some(KeyGesture::from_key(Key::F)),
                fs,
                StudioRibbonCommand::FrameSelected,
                &dispatch,
            ),
        );
        add_menu_item(
            &m_select,
            menu_leaf_item(
                "Frame All",
                Some(KeyGesture::from_key(Key::A)),
                fs,
                StudioRibbonCommand::FrameAll,
                &dispatch,
            ),
        );

        // Modify
        let m_modify = menu_bar_item("Modify", fs);
        add_menu_item(
            &m_modify,
            menu_leaf_item(
                "Reset Transform",
                None,
                fs,
                StudioRibbonCommand::ResetTransform,
                &dispatch,
            ),
        );
        add_menu_item(
            &m_modify,
            menu_leaf_item(
                "Drop to Ground Plane (Y=0)",
                None,
                fs,
                StudioRibbonCommand::DropToGround,
                &dispatch,
            ),
        );
        add_menu_sep(&m_modify);
        let mi_snap = menu_check_item(
            "Snap to Grid",
            false,
            None,
            fs,
            StudioRibbonCommand::ToggleSnapGrid,
            &dispatch,
        );
        add_menu_item(&m_modify, mi_snap.clone());

        // Display
        let m_display = menu_bar_item("Display", fs);
        let mut mi_qualities = Vec::new();
        for (lbl, key, q) in [
            ("Draft Path Trace", Key::D4, 4u8),
            ("Smooth Shaded", Key::D5, 5u8),
            ("PBR Reflections", Key::D6, 6u8),
            ("Full Global Illumination", Key::D7, 7u8),
        ] {
            let mi = menu_radio_item(
                lbl,
                "main_display_quality",
                q == 6,
                Some(KeyGesture::from_key(key)),
                fs,
                StudioRibbonCommand::SetDisplayQuality(q),
                &dispatch,
            );
            add_menu_item(&m_display, mi.clone());
            mi_qualities.push((q, mi));
        }
        add_menu_sep(&m_display);
        let mi_hud = menu_check_item(
            "Viewport Poly / RT HUD",
            true,
            None,
            fs,
            StudioRibbonCommand::ToggleViewportHud,
            &dispatch,
        );
        let mi_gizmo = menu_check_item(
            "3D Transform Gizmo",
            true,
            None,
            fs,
            StudioRibbonCommand::ToggleViewportGizmo,
            &dispatch,
        );
        let mi_axes = menu_check_item(
            "3D Axis Triad",
            true,
            None,
            fs,
            StudioRibbonCommand::ToggleViewportAxes,
            &dispatch,
        );
        add_menu_item(&m_display, mi_hud.clone());
        add_menu_item(&m_display, mi_gizmo.clone());
        add_menu_item(&m_display, mi_axes.clone());

        // Windows
        let m_windows = menu_bar_item("Windows", fs);
        add_menu_item(
            &m_windows,
            menu_leaf_item(
                "Outliner",
                None,
                fs,
                StudioRibbonCommand::FocusLeftDock(DOCK_ID_OUTLINER.to_owned()),
                &dispatch,
            ),
        );
        add_menu_item(
            &m_windows,
            menu_leaf_item(
                "Modeling Toolkit",
                None,
                fs,
                StudioRibbonCommand::FocusLeftDock(DOCK_ID_MODELING_TOOLKIT.to_owned()),
                &dispatch,
            ),
        );
        add_menu_sep(&m_windows);
        add_menu_item(
            &m_windows,
            menu_leaf_item(
                "Channel Box / Layer Editor",
                None,
                fs,
                StudioRibbonCommand::FocusRightDock(DOCK_ID_CHANNEL_BOX.to_owned()),
                &dispatch,
            ),
        );
        add_menu_item(
            &m_windows,
            menu_leaf_item(
                "Attribute Editor",
                None,
                fs,
                StudioRibbonCommand::FocusRightDock(DOCK_ID_ATTRIBUTE_EDITOR.to_owned()),
                &dispatch,
            ),
        );
        add_menu_item(
            &m_windows,
            menu_leaf_item(
                "Render Settings",
                None,
                fs,
                StudioRibbonCommand::FocusRightDock(DOCK_ID_RENDER_SETTINGS.to_owned()),
                &dispatch,
            ),
        );
        add_menu_sep(&m_windows);
        add_menu_item(
            &m_windows,
            menu_leaf_item(
                "3D Viewport (persp)",
                None,
                fs,
                StudioRibbonCommand::FocusViewportDoc(DOCK_ID_VIEWPORT_3D.to_owned()),
                &dispatch,
            ),
        );
        add_menu_item(
            &m_windows,
            menu_leaf_item(
                "Wavefront OBJ (wgpu PBR)",
                None,
                fs,
                StudioRibbonCommand::FocusViewportDoc(DOCK_ID_VIEWPORT_OBJ.to_owned()),
                &dispatch,
            ),
        );
        add_menu_item(
            &m_windows,
            menu_leaf_item(
                "Nanite 100M+ Virtual Geometry",
                None,
                fs,
                StudioRibbonCommand::FocusViewportDoc(DOCK_ID_VIEWPORT_NANITE.to_owned()),
                &dispatch,
            ),
        );
        add_menu_item(
            &m_windows,
            menu_leaf_item(
                "UI Optics Viewport",
                None,
                fs,
                StudioRibbonCommand::FocusViewportDoc(DOCK_ID_VIEWPORT_UIFX.to_owned()),
                &dispatch,
            ),
        );
        add_menu_sep(&m_windows);
        let m_workspaces = menu_submenu("Workspaces", fs);
        for ws in StudioWorkspacePreset::ALL_DROPDOWN {
            add_menu_item(
                &m_workspaces,
                menu_leaf_item(
                    ws.label(),
                    None,
                    fs,
                    StudioRibbonCommand::ApplyWorkspace(ws),
                    &dispatch,
                ),
            );
        }
        add_menu_item(&m_windows, m_workspaces);

        // Mesh
        let m_mesh = menu_bar_item("Mesh", fs);
        add_menu_item(
            &m_mesh,
            menu_leaf_item(
                "Smooth / Subdivide (+1)",
                None,
                fs,
                StudioRibbonCommand::Subdivide,
                &dispatch,
            ),
        );
        add_menu_item(
            &m_mesh,
            menu_leaf_item(
                "Toggle Smooth / Flat Normals",
                None,
                fs,
                StudioRibbonCommand::ToggleSmoothNormals,
                &dispatch,
            ),
        );
        add_menu_item(
            &m_mesh,
            menu_leaf_item(
                "Drop to Ground (Y=0)",
                None,
                fs,
                StudioRibbonCommand::DropToGround,
                &dispatch,
            ),
        );
        add_menu_sep(&m_mesh);
        let m_shaders = menu_submenu("Assign Surface Shader", fs);
        for preset in MaterialPreset::ALL {
            add_menu_item(
                &m_shaders,
                menu_leaf_item(
                    preset.label(),
                    None,
                    fs,
                    StudioRibbonCommand::ApplyMaterial(preset),
                    &dispatch,
                ),
            );
        }
        add_menu_item(&m_mesh, m_shaders);

        // Lighting
        let m_lighting = menu_bar_item("Lighting", fs);
        add_menu_item(
            &m_lighting,
            menu_leaf_item(
                "Create Point Light",
                None,
                fs,
                StudioRibbonCommand::AddLight,
                &dispatch,
            ),
        );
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

        // Render (pure production rendering & pipeline tools — all showcase scenes live in `Samples`)
        let m_render = menu_bar_item("Render", fs);
        add_menu_item(
            &m_render,
            menu_leaf_item(
                "Render Current Frame (Reset SPP)",
                None,
                fs,
                StudioRibbonCommand::ResetAccumulation,
                &dispatch,
            ),
        );
        let mi_ipr = menu_check_item(
            "Fast Interactive IPR",
            true,
            None,
            fs,
            StudioRibbonCommand::ToggleFastIpr,
            &dispatch,
        );
        let mi_pause = menu_check_item(
            "Pause / Hold Accumulation",
            false,
            None,
            fs,
            StudioRibbonCommand::TogglePause,
            &dispatch,
        );
        add_menu_item(&m_render, mi_ipr.clone());
        add_menu_item(&m_render, mi_pause.clone());
        add_menu_sep(&m_render);
        let m_tier = menu_submenu("Ray Tracing Tier", fs);
        let mut mi_tiers = Vec::new();
        for (lbl, pref) in [
            ("Auto Best", RayTracingBackendPreference::Auto),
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
                "main_rt_tier",
                pref == RayTracingBackendPreference::Auto,
                None,
                fs,
                StudioRibbonCommand::SetTier(pref),
                &dispatch,
            );
            add_menu_item(&m_tier, mi.clone());
            mi_tiers.push((pref, mi));
        }
        add_menu_item(&m_render, m_tier);
        add_menu_sep(&m_render);
        let m_nanite_vis = menu_submenu("Nanite View Mode", fs);
        for mode in NaniteVisualizationMode::ALL {
            add_menu_item(
                &m_nanite_vis,
                menu_leaf_item(
                    mode.label(),
                    None,
                    fs,
                    StudioRibbonCommand::SetNaniteVisMode(mode),
                    &dispatch,
                ),
            );
        }
        add_menu_item(&m_render, m_nanite_vis);
        let m_obj_pipe = menu_submenu("Wavefront OBJ Pipeline", fs);
        add_menu_item(
            &m_obj_pipe,
            menu_leaf_item(
                "Import .OBJ / .MTL File...",
                None,
                fs,
                StudioRibbonCommand::ImportObjFileDialog,
                &dispatch,
            ),
        );
        add_menu_sep(&m_obj_pipe);
        for mode in ObjRenderMode::ALL {
            add_menu_item(
                &m_obj_pipe,
                menu_leaf_item(
                    &format!("Shading: {}", mode.label()),
                    None,
                    fs,
                    StudioRibbonCommand::SetObjRenderMode(mode),
                    &dispatch,
                ),
            );
        }
        add_menu_sep(&m_obj_pipe);
        add_menu_item(
            &m_obj_pipe,
            menu_leaf_item(
                "Send Active OBJ to Ray Tracer",
                None,
                fs,
                StudioRibbonCommand::SendObjToRayTracer,
                &dispatch,
            ),
        );
        add_menu_item(
            &m_obj_pipe,
            menu_leaf_item(
                "Send Active OBJ to Nanite (64x)",
                None,
                fs,
                StudioRibbonCommand::SendObjToNanite(8),
                &dispatch,
            ),
        );
        add_menu_item(&m_render, m_obj_pipe);
        add_menu_sep(&m_render);
        add_menu_item(
            &m_render,
            menu_leaf_item(
                "Render Settings",
                None,
                fs,
                StudioRibbonCommand::FocusRightDock(DOCK_ID_RENDER_SETTINGS.to_owned()),
                &dispatch,
            ),
        );

        // =====================================================================
        // SAMPLES (Dedicated unified top-level menu for all built-in showcase scenes)
        // =====================================================================
        let m_samples = menu_bar_item("Samples", fs);

        let m_rt_scenes = menu_submenu("3D Ray-Traced Scenes", fs);
        let mut mi_rt_scenes = Vec::new();
        for preset in StudioPresetScene::ALL {
            let mi = menu_radio_item(
                preset.title(),
                "samples_rt_scene",
                preset == StudioPresetScene::ReflectiveSpheres,
                None,
                fs,
                StudioRibbonCommand::LoadScene(preset),
                &dispatch,
            );
            add_menu_item(&m_rt_scenes, mi.clone());
            mi_rt_scenes.push((preset, mi));
        }
        add_menu_item(&m_samples, m_rt_scenes);

        let m_obj_samples = menu_submenu("Wavefront OBJ / MTL Assets", fs);
        let mut mi_obj_samples = Vec::new();
        for preset in ObjSamplePreset::ALL {
            let mi = menu_radio_item(
                preset.full_title(),
                "samples_obj_asset",
                preset == ObjSamplePreset::PbrMaterialShowcase,
                None,
                fs,
                StudioRibbonCommand::LoadObjSample(preset),
                &dispatch,
            );
            add_menu_item(&m_obj_samples, mi.clone());
            mi_obj_samples.push((preset, mi));
        }
        add_menu_item(&m_samples, m_obj_samples);

        let m_nanite_samples = menu_submenu("Nanite 100M+ Virtual Geometry", fs);
        let mut mi_nanite_scenes = Vec::new();
        for preset in NanitePresetScene::ALL {
            let mi = menu_radio_item(
                preset.full_title(),
                "samples_nanite_scene",
                preset == NanitePresetScene::default(),
                None,
                fs,
                StudioRibbonCommand::LoadNaniteScene(preset),
                &dispatch,
            );
            add_menu_item(&m_nanite_samples, mi.clone());
            mi_nanite_scenes.push((preset, mi));
        }
        add_menu_item(&m_samples, m_nanite_samples);

        let m_uifx_samples = menu_submenu("UI Ray-Traced Effects", fs);
        let mut mi_uifx_modes = Vec::new();
        for mode in UiRayTracingEffectMode::ALL {
            let mi = menu_radio_item(
                mode.title(),
                "samples_uifx_mode",
                mode == UiRayTracingEffectMode::RefractiveGlassCards,
                None,
                fs,
                StudioRibbonCommand::SelectUiFxMode(mode),
                &dispatch,
            );
            add_menu_item(&m_uifx_samples, mi.clone());
            mi_uifx_modes.push((mode, mi));
        }
        add_menu_item(&m_samples, m_uifx_samples);

        add_menu_sep(&m_samples);
        add_menu_item(
            &m_samples,
            menu_leaf_item(
                "Import Custom .OBJ / .MTL...",
                None,
                fs,
                StudioRibbonCommand::ImportObjFileDialog,
                &dispatch,
            ),
        );

        // Help
        let m_help = menu_bar_item("Help", fs);
        add_menu_item(
            &m_help,
            menu_leaf_item(
                "Script Command Line Reference",
                None,
                fs,
                StudioRibbonCommand::ShowHelp,
                &dispatch,
            ),
        );
        add_menu_item(
            &m_help,
            menu_leaf_item(
                "ProGPU 3-Way RT Capabilities",
                None,
                fs,
                StudioRibbonCommand::FocusRightDock(DOCK_ID_RENDER_SETTINGS.to_owned()),
                &dispatch,
            ),
        );

        for top in [
            m_file, m_edit, m_create, m_select, m_modify, m_display, m_windows, m_mesh, m_lighting,
            m_render, m_samples, m_help,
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

        // Menu Set Selector ComboBox (matches the 6 streamlined DCC shelves 1:1)
        let menu_set_combo = studio_combo_box(
            &[
                "Modeling",
                "Shading",
                "Rendering",
                "Nanite 100M+",
                "Wavefront OBJ",
                "UI Optics",
            ],
            0,
            160.0,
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
        left_strip.children().add(v_divider(16.0));

        // File / History icon buttons
        let new_btn = icon_button(ICON_NEW_SCENE, 14.0, 22.0, "New Scene");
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
        left_strip.children().add(v_divider(16.0));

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
        left_strip.children().add(v_divider(16.0));

        // Render Quick Cluster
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

        // Right side: Workspace ComboBox + Live-Synced Sidebar Panel Quick Toggles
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
                "UI Optics Lab",
                "Nanite 100M+ Geo",
                "Wavefront OBJ Studio",
                "Expert Viewport",
            ],
            0,
            196.0,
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
        right_strip.children().add(v_divider(16.0));

        let make_panel_toggle = |icon_spec: &str,
                                 tip: &str,
                                 dock_id: &str,
                                 is_left: bool,
                                 checked: bool|
         -> Ref<ToggleButton> {
            let b = icon_toggle_button(icon_spec, 14.0, 22.0, checked, tip);
            let cb = dispatch.clone();
            let sync = syncing.clone();
            let id = dock_id.to_owned();
            b.click(move |_, _| {
                if sync.get() {
                    return;
                }
                if is_left {
                    cb(StudioRibbonCommand::FocusLeftDock(id.clone()));
                } else {
                    cb(StudioRibbonCommand::FocusRightDock(id.clone()));
                }
            });
            b
        };

        let panel_outliner_toggle = make_panel_toggle(
            ICON_PANEL_OUTLINER,
            "Outliner",
            DOCK_ID_OUTLINER,
            true,
            true,
        );
        let panel_toolkit_toggle = make_panel_toggle(
            ICON_MOVE,
            "Modeling Toolkit",
            DOCK_ID_MODELING_TOOLKIT,
            true,
            false,
        );
        let panel_channel_toggle = make_panel_toggle(
            ICON_PANEL_CHANNEL,
            "Channel Box / Layer Editor",
            DOCK_ID_CHANNEL_BOX,
            false,
            true,
        );
        let panel_attr_toggle = make_panel_toggle(
            ICON_PANEL_ATTR,
            "Attribute Editor",
            DOCK_ID_ATTRIBUTE_EDITOR,
            false,
            false,
        );
        let panel_render_toggle = make_panel_toggle(
            ICON_RENDER_SETTINGS,
            "Render Settings",
            DOCK_ID_RENDER_SETTINGS,
            false,
            false,
        );
        for t in [
            panel_outliner_toggle.clone(),
            panel_toolkit_toggle.clone(),
            panel_channel_toggle.clone(),
            panel_attr_toggle.clone(),
            panel_render_toggle.clone(),
        ] {
            right_strip.children().add(t);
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
            panel_outliner_toggle,
            panel_toolkit_toggle,
            panel_channel_toggle,
            panel_attr_toggle,
            panel_render_toggle,
            mi_tools,
            mi_snap,
            mi_qualities,
            mi_hud,
            mi_gizmo,
            mi_axes,
            mi_ipr,
            mi_pause,
            mi_tiers,
            mi_rt_scenes,
            mi_obj_samples,
            mi_nanite_scenes,
            mi_uifx_modes,
            syncing,
        }
    }

    /// Synchronize Status Line toggles, combo boxes, right-edge panel buttons, and Main/`Samples`
    /// menu check/radio states without firing feedback loops.
    #[allow(clippy::too_many_arguments)]
    pub fn sync_state(
        &self,
        menu_set_idx: i32,
        workspace: StudioWorkspacePreset,
        active_tool: TransformTool,
        display_quality: u8,
        show_hud: bool,
        show_gizmo: bool,
        show_axes: bool,
        tier_pref: RayTracingBackendPreference,
        snap_grid: bool,
        shadows: bool,
        reflections: bool,
        ao: bool,
        fast_ipr: bool,
        paused: bool,
        active_left_dock_id: &str,
        active_right_dock_id: &str,
        cur_rt_scene: StudioPresetScene,
        cur_obj_sample: ObjSamplePreset,
        cur_nanite_scene: NanitePresetScene,
        cur_uifx_mode: UiRayTracingEffectMode,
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

        // Sync right-edge sidebar panel quick-toggles
        self.panel_outliner_toggle
            .set_is_checked(Some(active_left_dock_id == DOCK_ID_OUTLINER));
        self.panel_toolkit_toggle
            .set_is_checked(Some(active_left_dock_id == DOCK_ID_MODELING_TOOLKIT));
        self.panel_channel_toggle
            .set_is_checked(Some(active_right_dock_id == DOCK_ID_CHANNEL_BOX));
        self.panel_attr_toggle
            .set_is_checked(Some(active_right_dock_id == DOCK_ID_ATTRIBUTE_EDITOR));
        self.panel_render_toggle
            .set_is_checked(Some(active_right_dock_id == DOCK_ID_RENDER_SETTINGS));

        // Sync Main Menu checkmarks & radio indicators
        for (tool, mi) in &self.mi_tools {
            mi.set_is_checked(*tool == active_tool);
        }
        self.mi_snap.set_is_checked(snap_grid);
        for (q, mi) in &self.mi_qualities {
            mi.set_is_checked(*q == display_quality);
        }
        self.mi_hud.set_is_checked(show_hud);
        self.mi_gizmo.set_is_checked(show_gizmo);
        self.mi_axes.set_is_checked(show_axes);
        self.mi_ipr.set_is_checked(fast_ipr);
        self.mi_pause.set_is_checked(paused);
        for (pref, mi) in &self.mi_tiers {
            mi.set_is_checked(*pref == tier_pref);
        }

        // Sync `Samples` menu active showcase radio indicators
        for (preset, mi) in &self.mi_rt_scenes {
            mi.set_is_checked(*preset == cur_rt_scene);
        }
        for (preset, mi) in &self.mi_obj_samples {
            mi.set_is_checked(*preset == cur_obj_sample);
        }
        for (preset, mi) in &self.mi_nanite_scenes {
            mi.set_is_checked(*preset == cur_nanite_scene);
        }
        for (mode, mi) in &self.mi_uifx_modes {
            mi.set_is_checked(*mode == cur_uifx_mode);
        }
        self.syncing.set(false);
    }
}

/// Helper bar color exported for visual harmony across header chrome.
pub fn studio_header_chrome_bg() -> ferroui_base::media::Color {
    STUDIO_CHROME_BG
}
