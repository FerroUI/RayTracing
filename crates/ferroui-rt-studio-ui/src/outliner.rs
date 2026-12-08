//! Studio Outliner built on `TreeDataGrid` (`HierarchicalTreeDataGridSource`).
//!
//! Features:
//! - Compact built-in `Menu` Outliner panel menu (`Display | Show`)
//! - Live DAG search filter bar
//! - Color-coded multi-tone vector DAG node icons next to every node name (`TreeDataGridTemplateColumn`)
//! - Two-way viewport selection sync and compact interactive visibility toggles

use crate::menu_status::{add_menu_sep, create_studio_menu, menu_bar_item};
use ferroui_base::collections::FerroList;
use ferroui_base::layout::{HorizontalAlignment, Orientation, VerticalAlignment};
use ferroui_base::media::{FontWeight, TextAlignment};
use ferroui_base::{CornerRadius, Ref, Thickness};
use ferroui_controls::templates::{FuncDataTemplate, IDataTemplate};
use ferroui_controls::{
    Border, Button, ColumnDefinition, Control, Grid, GridLength, GridUnitType, MenuItem,
    MenuItemToggleType, RowDefinition, StackPanel, TextBox,
};
use ferroui_controls_treedatagrid::{
    HierarchicalTreeDataGridSourceExtensions, TreeDataGrid, TreeDataGridSourceExtensions,
    TreeDataGridSourceRef, TreeDataGridTemplateColumn,
};
use ferroui_rt_core::{CameraPresetView, SceneDocument};
use ferroui_theme_studio::icons::{
    ICON_DAG_CAMERA, ICON_DAG_GROUP, ICON_DAG_LIGHT, ICON_DAG_MESH, ICON_DAG_SHADER,
    ICON_DAG_SHAPE, ICON_DAG_WORLD, render_vector_icon,
};
use ferroui_theme_studio::tokens::{
    STUDIO_ACCENT, STUDIO_BORDER_STRONG, STUDIO_CHROME_BG, STUDIO_CHROME_DIM, STUDIO_INPUT_BG,
    STUDIO_PANEL_BG, STUDIO_TEXT_BRIGHT, STUDIO_TEXT_MUTED, STUDIO_TEXT_PRIMARY,
    STUDIO_TEXT_SECONDARY, STUDIO_VIS_OFF, STUDIO_VIS_ON, brush,
};
use ferroui_theme_studio::widgets::{boxed_text, label, studio_button};
use ferroui_treedatagrid_core::{
    Accessor, HierarchicalTreeDataGridSource, ITreeDataGridSource, IndexPath, Models,
};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// What a row in the Studio Outliner represents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutlinerTarget {
    Group,
    Camera(CameraPresetView),
    SceneNode(u32),
    NodeChild(u32),
    Light(u32),
}

/// Visual icon category for a DAG Outliner row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutlinerIconKind {
    World,
    Camera,
    Group,
    Mesh,
    Shape,
    Shader,
    Light,
}

impl OutlinerIconKind {
    fn spec(self) -> &'static str {
        match self {
            Self::World => ICON_DAG_WORLD,
            Self::Camera => ICON_DAG_CAMERA,
            Self::Group => ICON_DAG_GROUP,
            Self::Mesh => ICON_DAG_MESH,
            Self::Shape => ICON_DAG_SHAPE,
            Self::Shader => ICON_DAG_SHADER,
            Self::Light => ICON_DAG_LIGHT,
        }
    }
}

/// One hierarchical row model inside the Outliner `TreeDataGrid`.
pub struct OutlinerItem {
    pub name: String,
    pub kind: String,
    pub icon_kind: OutlinerIconKind,
    pub tris_text: String,
    pub visible: Option<bool>,
    pub locked: bool,
    pub target: OutlinerTarget,
    pub children: Vec<Rc<OutlinerItem>>,
}

impl PartialEq for OutlinerItem {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl OutlinerItem {
    fn group(
        name: &str,
        kind: &str,
        icon_kind: OutlinerIconKind,
        children: Vec<Rc<OutlinerItem>>,
    ) -> Rc<Self> {
        Rc::new(Self {
            name: name.to_owned(),
            kind: kind.to_owned(),
            icon_kind,
            tris_text: String::new(),
            visible: None,
            locked: false,
            target: OutlinerTarget::Group,
            children,
        })
    }

    fn children_models(&self) -> Option<Models<Self>> {
        if self.children.is_empty() {
            None
        } else {
            Some(Rc::new(FerroList::from_items(self.children.clone())) as Models<Self>)
        }
    }
}

/// Callbacks emitted by the Studio Outliner `TreeDataGrid`.
#[derive(Clone)]
pub struct OutlinerCallbacks {
    pub on_select_node: Rc<dyn Fn(u32)>,
    pub on_select_camera: Rc<dyn Fn(CameraPresetView)>,
    pub on_toggle_node_visibility: Rc<dyn Fn(u32)>,
    pub on_toggle_light_visibility: Rc<dyn Fn(u32)>,
}

/// Complete Studio Outliner panel hosting panel menu + filter bar + hierarchical `TreeDataGrid`.
pub struct OutlinerPanel {
    root: Ref<Border>,
    filter_box: Ref<TextBox>,
    grid: Ref<TreeDataGrid>,
    source: RefCell<Option<Rc<HierarchicalTreeDataGridSource<OutlinerItem>>>>,
    callbacks: OutlinerCallbacks,
    suppress_selection: Cell<bool>,
    show_shapes: Cell<bool>,
    show_cameras: Cell<bool>,
    show_lights: Cell<bool>,
    last_doc_snapshot: RefCell<Option<SceneDocument>>,
}

impl OutlinerPanel {
    pub fn new(callbacks: OutlinerCallbacks) -> Rc<Self> {
        // 1. Outliner Panel Menu Bar (`Display | Show`) — snappy 22px DCC menu bar
        let fs = 11.0;
        let out_menu = create_studio_menu(22.0, fs);

        let m_display = menu_bar_item("Display", fs);
        let mi_expand = MenuItem::new();
        mi_expand.set_header(Some(boxed_text("Expand All DAG Nodes")));
        mi_expand.set_font_size(fs);
        mi_expand.set_padding(Thickness::new(10.0, 3.0, 10.0, 3.0));
        let mi_collapse = MenuItem::new();
        mi_collapse.set_header(Some(boxed_text("Collapse to Root")));
        mi_collapse.set_font_size(fs);
        mi_collapse.set_padding(Thickness::new(10.0, 3.0, 10.0, 3.0));
        let mi_shapes = MenuItem::new();
        mi_shapes.set_header(Some(boxed_text("Shape & Shader Children")));
        mi_shapes.set_font_size(fs);
        mi_shapes.set_padding(Thickness::new(10.0, 3.0, 10.0, 3.0));
        mi_shapes.set_toggle_type(MenuItemToggleType::CheckBox);
        mi_shapes.set_is_checked(true);
        m_display
            .items()
            .add(Some(Control::boxed(mi_expand.clone())));
        m_display
            .items()
            .add(Some(Control::boxed(mi_collapse.clone())));
        add_menu_sep(&m_display);
        m_display
            .items()
            .add(Some(Control::boxed(mi_shapes.clone())));

        let m_show = menu_bar_item("Show", fs);
        let mi_cams = MenuItem::new();
        mi_cams.set_header(Some(boxed_text("Cameras Group")));
        mi_cams.set_font_size(fs);
        mi_cams.set_padding(Thickness::new(10.0, 3.0, 10.0, 3.0));
        mi_cams.set_toggle_type(MenuItemToggleType::CheckBox);
        mi_cams.set_is_checked(true);
        let mi_lights = MenuItem::new();
        mi_lights.set_header(Some(boxed_text("Lights Group")));
        mi_lights.set_font_size(fs);
        mi_lights.set_padding(Thickness::new(10.0, 3.0, 10.0, 3.0));
        mi_lights.set_toggle_type(MenuItemToggleType::CheckBox);
        mi_lights.set_is_checked(true);
        m_show.items().add(Some(Control::boxed(mi_cams.clone())));
        m_show.items().add(Some(Control::boxed(mi_lights.clone())));

        out_menu.items().add(Some(Control::boxed(m_display)));
        out_menu.items().add(Some(Control::boxed(m_show)));

        let menu_bar = Border::new();
        menu_bar.set_background(Some(brush(STUDIO_CHROME_DIM)));
        menu_bar.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        menu_bar.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        menu_bar.set_padding(Thickness::new(3.0, 0.0, 3.0, 0.0));
        menu_bar.set_child(Some(out_menu.upcast::<Control>()));

        // 2. Search filter bar
        let filter_box = TextBox::new();
        filter_box.set_placeholder_text(Some("Filter DAG nodes..."));
        filter_box.set_font_size(10.5);
        filter_box.set_min_height(22.0);
        filter_box.set_height(22.0);
        filter_box.set_padding(Thickness::new(6.0, 2.0, 6.0, 2.0));
        filter_box.set_background(Some(brush(STUDIO_INPUT_BG)));
        filter_box.set_foreground(Some(brush(STUDIO_TEXT_BRIGHT)));
        filter_box.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));

        let clear_btn = studio_button("×");
        clear_btn.set_width(22.0);
        clear_btn.set_height(22.0);
        clear_btn.set_padding(Thickness::uniform(0.0));

        let filter_row = Grid::new();
        filter_row
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::star()));
        filter_row
            .column_definitions()
            .add(ColumnDefinition::with_width(GridLength::auto()));
        Grid::set_column(&filter_box, 0);
        Grid::set_column(&clear_btn, 1);
        clear_btn.set_margin(Thickness::new(3.0, 0.0, 0.0, 0.0));
        filter_row.children().add(filter_box.clone());
        filter_row.children().add(clear_btn.clone());

        let filter_bar = Border::new();
        filter_bar.set_background(Some(brush(STUDIO_CHROME_BG)));
        filter_bar.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
        filter_bar.set_border_thickness(Thickness::new(0.0, 0.0, 0.0, 1.0));
        filter_bar.set_padding(Thickness::new(4.0, 3.0, 4.0, 3.0));
        filter_bar.set_child(Some(filter_row.upcast::<Control>()));

        // 3. TreeDataGrid
        let grid = TreeDataGrid::new();
        grid.set_background(Some(brush(STUDIO_PANEL_BG)));
        grid.set_foreground(Some(brush(STUDIO_TEXT_BRIGHT)));
        grid.set_font_size(11.0);
        grid.set_can_user_resize_columns(true);
        grid.set_can_user_sort_columns(false);

        let layout = Grid::new();
        layout
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        layout
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::auto()));
        layout
            .row_definitions()
            .add(RowDefinition::with_height(GridLength::star()));
        Grid::set_row(&menu_bar, 0);
        Grid::set_row(&filter_bar, 1);
        Grid::set_row(&grid, 2);
        layout.children().add(menu_bar);
        layout.children().add(filter_bar);
        layout.children().add(grid.clone());

        let root = Border::new();
        root.set_background(Some(brush(STUDIO_PANEL_BG)));
        root.set_child(Some(layout.upcast::<Control>()));

        let panel = Rc::new(Self {
            root,
            filter_box: filter_box.clone(),
            grid: grid.clone(),
            source: RefCell::new(None),
            callbacks,
            suppress_selection: Cell::new(false),
            show_shapes: Cell::new(true),
            show_cameras: Cell::new(true),
            show_lights: Cell::new(true),
            last_doc_snapshot: RefCell::new(None),
        });

        // Menu actions
        {
            let weak = Rc::downgrade(&panel);
            mi_expand.click(move |_, _| {
                if let Some(p) = weak.upgrade()
                    && let Some(src) = p.source.borrow().clone()
                {
                    src.expand_all();
                }
            });
        }
        {
            let weak = Rc::downgrade(&panel);
            mi_collapse.click(move |_, _| {
                if let Some(p) = weak.upgrade()
                    && let Some(src) = p.source.borrow().clone()
                {
                    src.collapse_all();
                    src.expand(&IndexPath::from_indexes(&[0]));
                }
            });
        }
        {
            let weak = Rc::downgrade(&panel);
            mi_shapes.click(move |_, _| {
                if let Some(p) = weak.upgrade() {
                    p.show_shapes.set(!p.show_shapes.get());
                    let snap = p.last_doc_snapshot.borrow().clone();
                    if let Some(doc) = snap {
                        p.rebuild(&doc);
                    }
                }
            });
        }
        {
            let weak = Rc::downgrade(&panel);
            mi_cams.click(move |_, _| {
                if let Some(p) = weak.upgrade() {
                    p.show_cameras.set(!p.show_cameras.get());
                    let snap = p.last_doc_snapshot.borrow().clone();
                    if let Some(doc) = snap {
                        p.rebuild(&doc);
                    }
                }
            });
        }
        {
            let weak = Rc::downgrade(&panel);
            mi_lights.click(move |_, _| {
                if let Some(p) = weak.upgrade() {
                    p.show_lights.set(!p.show_lights.get());
                    let snap = p.last_doc_snapshot.borrow().clone();
                    if let Some(doc) = snap {
                        p.rebuild(&doc);
                    }
                }
            });
        }

        // Clear filter button
        {
            let fb = filter_box.clone();
            clear_btn.click(move |_, _| {
                fb.set_text(Some(""));
            });
        }

        // Selection changed -> propagate to 3D viewport / Channel Box
        {
            let weak = Rc::downgrade(&panel);
            let _sub = grid.selection_changed(move |_| {
                let Some(panel) = weak.upgrade() else {
                    return;
                };
                if panel.suppress_selection.get() {
                    return;
                }
                let selected = panel
                    .source
                    .borrow()
                    .as_ref()
                    .and_then(|src| src.row_selection())
                    .and_then(|sel| sel.base().selected_item());
                if let Some(item) = selected {
                    match item.target {
                        OutlinerTarget::SceneNode(id) | OutlinerTarget::NodeChild(id) => {
                            (panel.callbacks.on_select_node)(id);
                        }
                        OutlinerTarget::Camera(cam) => {
                            (panel.callbacks.on_select_camera)(cam);
                        }
                        OutlinerTarget::Light(_) | OutlinerTarget::Group => {}
                    }
                }
            });
            std::mem::forget(_sub);
        }

        panel
    }

    pub fn root(&self) -> Ref<Border> {
        self.root.clone()
    }

    pub fn filter_box(&self) -> Ref<TextBox> {
        self.filter_box.clone()
    }

    /// Rebuild the hierarchical Studio DAG tree in `TreeDataGrid` from `doc`.
    pub fn rebuild(&self, doc: &SceneDocument) {
        *self.last_doc_snapshot.borrow_mut() = Some(doc.clone());

        let query = self
            .filter_box
            .text()
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();

        let matches = |name: &str, kind: &str| {
            query.is_empty()
                || name.to_ascii_lowercase().contains(&query)
                || kind.to_ascii_lowercase().contains(&query)
        };

        // 1. Default Studio cameras group
        let cam_items: Vec<Rc<OutlinerItem>> = if self.show_cameras.get() {
            [
                ("persp", CameraPresetView::Perspective),
                ("top", CameraPresetView::Top),
                ("front", CameraPresetView::Front),
                ("side", CameraPresetView::Right),
            ]
            .into_iter()
            .filter(|(n, _)| matches(n, "camera"))
            .map(|(n, view)| {
                Rc::new(OutlinerItem {
                    name: n.to_owned(),
                    kind: "camera".to_owned(),
                    icon_kind: OutlinerIconKind::Camera,
                    tris_text: String::new(),
                    visible: None,
                    locked: true,
                    target: OutlinerTarget::Camera(view),
                    children: Vec::new(),
                })
            })
            .collect()
        } else {
            Vec::new()
        };

        // 2. Geometry DAG nodes (each with optional Shape + Shader children)
        let include_shapes = self.show_shapes.get();
        let mut geom_items = Vec::new();
        let mut selected_geom_idx: Option<usize> = None;
        for node in &doc.nodes {
            let kind = node.primitive.kind_name();
            if !matches(&node.name, kind) {
                continue;
            }
            if doc.selected_node == Some(node.id) {
                selected_geom_idx = Some(geom_items.len());
            }
            let children = if include_shapes {
                vec![
                    Rc::new(OutlinerItem {
                        name: format!("{}Shape", node.name),
                        kind: format!("{kind}Mesh"),
                        icon_kind: OutlinerIconKind::Shape,
                        tris_text: format!("{}", node.triangle_count()),
                        visible: None,
                        locked: node.locked,
                        target: OutlinerTarget::NodeChild(node.id),
                        children: Vec::new(),
                    }),
                    Rc::new(OutlinerItem {
                        name: format!("{}SG", node.name),
                        kind: "StandardSurface".to_owned(),
                        icon_kind: OutlinerIconKind::Shader,
                        tris_text: String::new(),
                        visible: None,
                        locked: false,
                        target: OutlinerTarget::NodeChild(node.id),
                        children: Vec::new(),
                    }),
                ]
            } else {
                Vec::new()
            };
            let display_name = if node.locked {
                format!("{} [R]", node.name)
            } else {
                node.name.clone()
            };
            geom_items.push(Rc::new(OutlinerItem {
                name: display_name,
                kind: kind.to_owned(),
                icon_kind: OutlinerIconKind::Mesh,
                tris_text: format!("{}", node.triangle_count()),
                visible: Some(node.visible),
                locked: node.locked,
                target: OutlinerTarget::SceneNode(node.id),
                children,
            }));
        }

        // 3. Lights DAG group
        let light_items: Vec<Rc<OutlinerItem>> = if self.show_lights.get() {
            doc.lights
                .iter()
                .filter(|l| matches(&l.name, "pointLight"))
                .map(|l| {
                    Rc::new(OutlinerItem {
                        name: l.name.clone(),
                        kind: "pointLight".to_owned(),
                        icon_kind: OutlinerIconKind::Light,
                        tris_text: String::new(),
                        visible: Some(l.visible),
                        locked: false,
                        target: OutlinerTarget::Light(l.id),
                        children: Vec::new(),
                    })
                })
                .collect()
        } else {
            Vec::new()
        };

        let mut world_children = Vec::new();
        if !cam_items.is_empty() {
            world_children.push(OutlinerItem::group(
                "cameras",
                "group",
                OutlinerIconKind::Camera,
                cam_items,
            ));
        }
        let geom_group_pos = world_children.len();
        world_children.push(OutlinerItem::group(
            &format!("geometry ({})", geom_items.len()),
            "transform",
            OutlinerIconKind::Group,
            geom_items,
        ));
        if !light_items.is_empty() {
            world_children.push(OutlinerItem::group(
                &format!("lights ({})", light_items.len()),
                "group",
                OutlinerIconKind::Light,
                light_items,
            ));
        }

        let world =
            OutlinerItem::group("world", "dagRoot", OutlinerIconKind::World, world_children);
        let root_items = Rc::new(FerroList::from_items(vec![world])) as Models<OutlinerItem>;

        // Column 0 Template: [Color-coded 13x13 Vector DAG Icon] + Node Name
        let node_template: Rc<dyn IDataTemplate> = FuncDataTemplate::new(
            |data| data.is_some_and(|v| v.is::<OutlinerItem>() || v.is::<Rc<OutlinerItem>>()),
            |data, _| {
                let boxed = data.as_ref()?;
                let item: &OutlinerItem = boxed
                    .downcast_ref::<OutlinerItem>()
                    .or_else(|| boxed.downcast_ref::<Rc<OutlinerItem>>().map(|r| r.as_ref()))?;
                let row = StackPanel::new();
                row.set_orientation(Orientation::Horizontal);
                row.set_spacing(5.0);
                row.set_vertical_alignment(VerticalAlignment::Center);
                let icon = render_vector_icon(item.icon_kind.spec(), 13.0);
                let text_color = if item.visible == Some(false) {
                    STUDIO_TEXT_MUTED
                } else if matches!(item.target, OutlinerTarget::Group) {
                    STUDIO_TEXT_BRIGHT
                } else {
                    STUDIO_TEXT_PRIMARY
                };
                let weight = if matches!(item.target, OutlinerTarget::Group) {
                    FontWeight::SemiBold
                } else {
                    FontWeight::Normal
                };
                let name_lbl = label(&item.name, 11.0, weight, text_color);
                row.children().add(icon);
                row.children().add(name_lbl);
                Some(row.upcast::<Control>())
            },
            false,
        );
        let node_col = TreeDataGridTemplateColumn::new();
        node_col.set_header(Some(boxed_text("Outliner")));
        node_col.set_cell_template(Some(node_template));

        // Column 1 Template: compact Visibility toggle dot/pill (`V` / `·`)
        let toggle_node = self.callbacks.on_toggle_node_visibility.clone();
        let toggle_light = self.callbacks.on_toggle_light_visibility.clone();
        let vis_template: Rc<dyn IDataTemplate> = FuncDataTemplate::new(
            |data| data.is_some_and(|v| v.is::<OutlinerItem>() || v.is::<Rc<OutlinerItem>>()),
            move |data, _| {
                let boxed = data.as_ref()?;
                let item: &OutlinerItem = boxed
                    .downcast_ref::<OutlinerItem>()
                    .or_else(|| boxed.downcast_ref::<Rc<OutlinerItem>>().map(|r| r.as_ref()))?;
                let Some(is_vis) = item.visible else {
                    let dash = label("·", 10.0, FontWeight::Normal, STUDIO_TEXT_MUTED);
                    dash.set_horizontal_alignment(HorizontalAlignment::Center);
                    return Some(dash.upcast::<Control>());
                };
                let btn = Button::new();
                btn.set_content(Some(boxed_text(if is_vis { "V" } else { "–" })));
                btn.set_width(18.0);
                btn.set_height(16.0);
                btn.set_padding(Thickness::uniform(0.0));
                btn.set_corner_radius(CornerRadius::uniform(2.0));
                btn.set_font_size(9.0);
                btn.set_font_weight(FontWeight::SemiBold);
                btn.set_horizontal_alignment(HorizontalAlignment::Center);
                btn.set_vertical_alignment(VerticalAlignment::Center);
                btn.set_border_brush(Some(brush(STUDIO_BORDER_STRONG)));
                btn.set_border_thickness(Thickness::uniform(1.0));
                btn.set_background(Some(brush(if is_vis {
                    STUDIO_VIS_ON
                } else {
                    STUDIO_VIS_OFF
                })));
                btn.set_foreground(Some(brush(if is_vis {
                    STUDIO_TEXT_BRIGHT
                } else {
                    STUDIO_TEXT_SECONDARY
                })));
                let target = item.target;
                let tn = toggle_node.clone();
                let tl = toggle_light.clone();
                btn.click(move |_, _| match target {
                    OutlinerTarget::SceneNode(id) => tn(id),
                    OutlinerTarget::Light(id) => tl(id),
                    _ => {}
                });
                Some(btn.upcast::<Control>())
            },
            false,
        );

        let source = HierarchicalTreeDataGridSource::new(root_items)
            .with_hierarchical_expander_column(
                Some(boxed_text("Outliner")),
                &node_col,
                |x: &Rc<OutlinerItem>| x.children_models(),
                |o| {
                    o.width = GridLength::new(1.0, GridUnitType::Star);
                },
            )
            .with_template_column(Some(boxed_text("V")), vis_template, None, |o| {
                o.width = GridLength::new(28.0, GridUnitType::Pixel);
            })
            .with_text_column(
                Some(boxed_text("Tris")),
                Accessor::member("Tris", |x: &Rc<OutlinerItem>| x.tris_text.clone()),
                |o| {
                    o.width = GridLength::new(48.0, GridUnitType::Pixel);
                    o.text_alignment = TextAlignment::Right;
                },
            );

        // Expand `world`, `geometry`, and `lights` by default so DAG nodes are immediately visible
        let geom_i = geom_group_pos as i32;
        source.expand(&IndexPath::from_indexes(&[0]));
        source.expand(&IndexPath::from_indexes(&[0, geom_i]));
        if !doc.lights.is_empty() && self.show_lights.get() {
            source.expand(&IndexPath::from_indexes(&[0, geom_i + 1]));
        }

        self.suppress_selection.set(true);
        if let Some(sel_idx) = selected_geom_idx
            && let Some(sel) = source.row_selection()
        {
            sel.base()
                .set_selected_index(IndexPath::from_indexes(&[0, geom_i, sel_idx as i32]));
        }
        let grid_source = source.clone() as Rc<dyn ITreeDataGridSource>;
        *self.source.borrow_mut() = Some(source);
        self.grid
            .set_source(Some(TreeDataGridSourceRef::new(grid_source)));
        self.suppress_selection.set(false);
    }
}

/// Helper badge used on selected Outliner headers.
pub fn studio_selected_accent() -> ferroui_base::media::Color {
    STUDIO_ACCENT
}
