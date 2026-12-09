//! 3D Workstation Docking System built on `FerroDock` (`DockControl`, `RootDock`,
//! `ProportionalDock`, `ProportionalDockSplitter`, `ToolDock`, `DocumentDock`).
//!
//! All panels (`Outliner`, `Content Browser`, `persp` 3D Viewport, `UI RT Effects`,
//! `Channel Box`, `Attribute Editor`, `Render Settings`) are real dockable, resizable,
//! reorderable, and pinnable FerroDock panes styled with Studio design tokens.

use ferrodock_ferro::controls::DockControl;
use ferrodock_model::controls::IRootDock;
use ferrodock_model::core::{Alignment, GripMode, IDock, IDockable, IFactory, Orientation};
use ferrodock_model_reactiveui::Factory;
use ferrodock_model_reactiveui::controls::{
    Document, DocumentDock, ProportionalDock, ProportionalDockSplitter, RootDock, Tool, ToolDock,
};
use ferroui_base::data::core::{ValueType, ValueTypes};
use ferroui_base::{BoxedValue, Ref};
use ferroui_controls::templates::{IDataTemplate, ITemplateWithParam};
use ferroui_controls::{Border, Control, TextBlock};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

/// Canonical dockable pane IDs in the 3D Workstation layout.
pub const DOCK_ID_OUTLINER: &str = "outliner";
pub const DOCK_ID_MODELING_TOOLKIT: &str = "modeling_toolkit";
pub const DOCK_ID_VIEWPORT_3D: &str = "viewport_persp";
pub const DOCK_ID_VIEWPORT_UIFX: &str = "viewport_uifx";
pub const DOCK_ID_VIEWPORT_NANITE: &str = "viewport_nanite";
pub const DOCK_ID_VIEWPORT_OBJ: &str = "viewport_obj";
pub const DOCK_ID_CHANNEL_BOX: &str = "channel_box";
pub const DOCK_ID_ATTRIBUTE_EDITOR: &str = "attribute_editor";
pub const DOCK_ID_RENDER_SETTINGS: &str = "render_settings";

/// Named Studio Workspace layout presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StudioWorkspacePreset {
    Classic3D,
    ModelingStandard,
    RenderingLookDev,
    UiRayTracedEffects,
    NaniteVirtualGeo,
    WavefrontObjStudio,
    ExpertViewport,
}

impl StudioWorkspacePreset {
    /// Production workspaces exposed in the primary Workspace dropdown & Left Tool Box.
    pub const ALL_DROPDOWN: [Self; 4] = [
        Self::Classic3D,
        Self::ModelingStandard,
        Self::RenderingLookDev,
        Self::ExpertViewport,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Classic3D => "Classic",
            Self::ModelingStandard => "Modeling",
            Self::RenderingLookDev => "Rendering",
            Self::ExpertViewport => "Expert",
            Self::UiRayTracedEffects => "Optical Preview",
            Self::NaniteVirtualGeo => "Virtual Geometry",
            Self::WavefrontObjStudio => "Mesh Viewer",
        }
    }

    pub fn dropdown_index(self) -> i32 {
        match self {
            Self::Classic3D => 0,
            Self::ModelingStandard => 1,
            Self::RenderingLookDev => 2,
            Self::ExpertViewport => 3,
            _ => 0,
        }
    }

    pub fn from_dropdown_index(idx: i32) -> Self {
        match idx {
            1 => Self::ModelingStandard,
            2 => Self::RenderingLookDev,
            3 => Self::ExpertViewport,
            _ => Self::Classic3D,
        }
    }
}

/// Maps FerroDock `Tool` / `Document` models by `IDockable::id()` directly to live FerroUI
/// controls, safely detaching from any previous host border on re-dock / tab switch.
pub struct StudioDockViewLocator {
    views: HashMap<String, Ref<Control>>,
    hosts: RefCell<HashMap<String, Ref<Border>>>,
}

impl PartialEq for StudioDockViewLocator {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl StudioDockViewLocator {
    pub fn new(views: HashMap<String, Ref<Control>>) -> Rc<Self> {
        Rc::new(Self {
            views,
            hosts: RefCell::new(HashMap::new()),
        })
    }

    fn resolve_id(data: &BoxedValue) -> Option<String> {
        let dockable = ValueTypes::try_cast(data, ValueType::of::<Rc<dyn IDockable>>())?;
        let d = dockable.downcast_ref::<Rc<dyn IDockable>>()?;
        let id = d.id();
        if id.is_empty() { None } else { Some(id) }
    }
}

impl ITemplateWithParam<Option<BoxedValue>, Option<Ref<Control>>> for StudioDockViewLocator {
    fn build(&self, data: &Option<BoxedValue>) -> Option<Ref<Control>> {
        let id = Self::resolve_id(data.as_ref()?)?;
        if let Some(ctrl) = self.views.get(&id) {
            let prev = self.hosts.borrow_mut().remove(&id);
            if let Some(prev) = prev {
                prev.set_child(None);
            }
            let host = Border::new();
            host.set_child(Some(ctrl.clone()));
            self.hosts.borrow_mut().insert(id, host.clone());
            return Some(host.upcast::<Control>());
        }
        let fallback = TextBlock::new();
        fallback.set_text(Some(&format!("Dock Pane: {id}")));
        Some(fallback.upcast::<Control>())
    }
}

impl IDataTemplate for StudioDockViewLocator {
    fn match_(&self, data: Option<&BoxedValue>) -> bool {
        data.and_then(Self::resolve_id)
            .is_some_and(|id| self.views.contains_key(&id))
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }
}

/// Live handles to the 3D Workstation `DockControl` and its dock groups.
pub struct StudioDockWorkspace {
    pub dock_control: Ref<DockControl>,
    pub factory: Rc<Factory>,
    pub left_dock: Rc<ToolDock>,
    pub document_dock: Rc<DocumentDock>,
    pub right_dock: Rc<ToolDock>,
    pub tool_outliner: Rc<Tool>,
    pub tool_modeling_toolkit: Rc<Tool>,
    pub doc_persp: Rc<Document>,
    pub doc_uifx: Rc<Document>,
    pub doc_nanite: Rc<Document>,
    pub doc_obj: Rc<Document>,
    pub tool_channel_box: Rc<Tool>,
    pub tool_attr_editor: Rc<Tool>,
    pub tool_render_settings: Rc<Tool>,
    root_dock: RefCell<Rc<RootDock>>,
}

impl StudioDockWorkspace {
    /// Construct the authentic Studio 3-pane `DockControl` workspace (`Outliner` | `persp` | `Channel Box / Attribute Editor / Render Settings`).
    pub fn new(views: HashMap<String, Ref<Control>>) -> Rc<Self> {
        ferrodock_model_reactiveui_ferro::register_types();

        let factory = Factory::new();

        let make_tool = |id: &str, title: &str| {
            let t = Tool::new();
            t.set_id(id.to_owned());
            t.set_title(title.to_owned());
            t.set_can_close(false);
            t.set_can_pin(true);
            t.set_can_float(false);
            t
        };

        let make_doc = |id: &str, title: &str, can_close: bool| {
            let d = Document::new();
            d.set_id(id.to_owned());
            d.set_title(title.to_owned());
            d.set_can_close(can_close);
            d.set_can_float(false);
            d
        };

        let tool_outliner = make_tool(DOCK_ID_OUTLINER, "Outliner");
        let tool_modeling_toolkit = make_tool(DOCK_ID_MODELING_TOOLKIT, "Modeling Toolkit");
        let doc_persp = make_doc(DOCK_ID_VIEWPORT_3D, "persp", false);
        let doc_uifx = make_doc(DOCK_ID_VIEWPORT_UIFX, "Optical Preview", true);
        let doc_nanite = make_doc(DOCK_ID_VIEWPORT_NANITE, "Virtual Geometry", true);
        let doc_obj = make_doc(DOCK_ID_VIEWPORT_OBJ, "Mesh Viewer", true);
        let tool_channel_box = make_tool(DOCK_ID_CHANNEL_BOX, "Channel Box");
        let tool_attr_editor = make_tool(DOCK_ID_ATTRIBUTE_EDITOR, "Attribute Editor");
        let tool_render_settings = make_tool(DOCK_ID_RENDER_SETTINGS, "Render Settings");

        // Left ToolDock: Outliner + Modeling Toolkit (20.5% width -> full DAG names with crisp fit)
        let left_dock = ToolDock::new();
        left_dock.set_id("LeftDock".to_owned());
        left_dock.set_proportion(0.205);
        left_dock.set_alignment(Alignment::Left);
        left_dock.set_grip_mode(GripMode::Visible);
        left_dock.set_is_collapsable(false);
        left_dock.set_active_dockable(Some(tool_outliner.clone()));
        left_dock.set_visible_dockables(Some(factory.create_list::<Option<Rc<dyn IDockable>>>(
            vec![
                Some(tool_outliner.clone()),
                Some(tool_modeling_toolkit.clone()),
            ],
        )));

        // Center DocumentDock: Clean single `persp` viewport on startup.
        // Secondary viewports (`Mesh Viewer`, `Virtual Geometry`, `Optical Preview`) open on demand
        // when importing a mesh or selecting from `Samples` / `Windows > Viewports`.
        let document_dock = DocumentDock::new();
        document_dock.set_id("ViewportDock".to_owned());
        document_dock.set_proportion(0.505);
        document_dock.set_is_collapsable(false);
        document_dock.set_can_create_document(false);
        document_dock.set_active_dockable(Some(doc_persp.clone()));
        document_dock.set_visible_dockables(Some(
            factory.create_list::<Option<Rc<dyn IDockable>>>(vec![Some(doc_persp.clone())]),
        ));

        // Right ToolDock: Channel Box + Attribute Editor + Render Settings (29.0% width -> zero label truncation)
        let right_dock = ToolDock::new();
        right_dock.set_id("RightDock".to_owned());
        right_dock.set_proportion(0.29);
        right_dock.set_alignment(Alignment::Right);
        right_dock.set_grip_mode(GripMode::Visible);
        right_dock.set_is_collapsable(false);
        right_dock.set_active_dockable(Some(tool_channel_box.clone()));
        right_dock.set_visible_dockables(Some(factory.create_list::<Option<Rc<dyn IDockable>>>(
            vec![
                Some(tool_channel_box.clone()),
                Some(tool_attr_editor.clone()),
                Some(tool_render_settings.clone()),
            ],
        )));

        let split_left = ProportionalDockSplitter::new();
        split_left.set_can_resize(true);
        let split_right = ProportionalDockSplitter::new();
        split_right.set_can_resize(true);

        let main_layout = ProportionalDock::new();
        main_layout.set_id("MainProportional".to_owned());
        main_layout.set_orientation(Orientation::Horizontal);
        main_layout.set_is_collapsable(false);
        main_layout.set_visible_dockables(Some(factory.create_list::<Option<Rc<dyn IDockable>>>(
            vec![
                Some(left_dock.clone()),
                Some(split_left),
                Some(document_dock.clone()),
                Some(split_right),
                Some(right_dock.clone()),
            ],
        )));

        let root_dock = RootDock::new();
        root_dock.set_id("Root".to_owned());
        root_dock.set_is_collapsable(false);
        root_dock.set_active_dockable(Some(main_layout.clone()));
        root_dock.set_default_dockable(Some(main_layout.clone()));
        root_dock.set_visible_dockables(Some(
            factory.create_list::<Option<Rc<dyn IDockable>>>(vec![Some(main_layout)]),
        ));

        factory.init_layout(root_dock.clone());

        let dock_control = DockControl::new();
        dock_control
            .data_templates()
            .add(StudioDockViewLocator::new(views) as Rc<dyn IDataTemplate>);
        dock_control.set_factory(Some(factory.clone() as Rc<dyn IFactory>));
        dock_control.set_layout(Some(root_dock.clone() as Rc<dyn IDock>));

        Rc::new(Self {
            dock_control,
            factory,
            left_dock,
            document_dock,
            right_dock,
            tool_outliner,
            tool_modeling_toolkit,
            doc_persp,
            doc_uifx,
            doc_nanite,
            doc_obj,
            tool_channel_box,
            tool_attr_editor,
            tool_render_settings,
            root_dock: RefCell::new(root_dock),
        })
    }

    /// Focus a Studio Workspace preset (activating the matching left/center/right dock tabs).
    pub fn apply_workspace(&self, preset: StudioWorkspacePreset) {
        match preset {
            StudioWorkspacePreset::Classic3D => {
                self.left_dock.set_proportion(0.205);
                self.document_dock.set_proportion(0.505);
                self.right_dock.set_proportion(0.29);
                self.left_dock
                    .set_active_dockable(Some(self.tool_outliner.clone()));
                self.focus_document(DOCK_ID_VIEWPORT_3D);
                self.right_dock
                    .set_active_dockable(Some(self.tool_channel_box.clone()));
            }
            StudioWorkspacePreset::ModelingStandard => {
                self.left_dock.set_proportion(0.205);
                self.document_dock.set_proportion(0.505);
                self.right_dock.set_proportion(0.29);
                self.left_dock
                    .set_active_dockable(Some(self.tool_modeling_toolkit.clone()));
                self.focus_document(DOCK_ID_VIEWPORT_3D);
                self.right_dock
                    .set_active_dockable(Some(self.tool_channel_box.clone()));
            }
            StudioWorkspacePreset::RenderingLookDev => {
                self.left_dock.set_proportion(0.205);
                self.document_dock.set_proportion(0.505);
                self.right_dock.set_proportion(0.29);
                self.left_dock
                    .set_active_dockable(Some(self.tool_outliner.clone()));
                self.focus_document(DOCK_ID_VIEWPORT_3D);
                self.right_dock
                    .set_active_dockable(Some(self.tool_render_settings.clone()));
            }
            StudioWorkspacePreset::UiRayTracedEffects => {
                self.left_dock.set_proportion(0.205);
                self.document_dock.set_proportion(0.505);
                self.right_dock.set_proportion(0.29);
                self.left_dock
                    .set_active_dockable(Some(self.tool_outliner.clone()));
                self.focus_document(DOCK_ID_VIEWPORT_UIFX);
                self.right_dock
                    .set_active_dockable(Some(self.tool_attr_editor.clone()));
            }
            StudioWorkspacePreset::NaniteVirtualGeo => {
                self.left_dock.set_proportion(0.18);
                self.document_dock.set_proportion(0.54);
                self.right_dock.set_proportion(0.28);
                self.left_dock
                    .set_active_dockable(Some(self.tool_outliner.clone()));
                self.focus_document(DOCK_ID_VIEWPORT_NANITE);
                self.right_dock
                    .set_active_dockable(Some(self.tool_attr_editor.clone()));
            }
            StudioWorkspacePreset::WavefrontObjStudio => {
                self.left_dock.set_proportion(0.19);
                self.document_dock.set_proportion(0.52);
                self.right_dock.set_proportion(0.29);
                self.left_dock
                    .set_active_dockable(Some(self.tool_outliner.clone()));
                self.focus_document(DOCK_ID_VIEWPORT_OBJ);
                self.right_dock
                    .set_active_dockable(Some(self.tool_attr_editor.clone()));
            }
            StudioWorkspacePreset::ExpertViewport => {
                self.left_dock.set_proportion(0.14);
                self.document_dock.set_proportion(0.68);
                self.right_dock.set_proportion(0.18);
                self.focus_document(DOCK_ID_VIEWPORT_3D);
            }
        }
    }

    pub fn focus_right_tab(&self, id: &str) {
        let target: Rc<dyn IDockable> = match id {
            DOCK_ID_ATTRIBUTE_EDITOR => self.tool_attr_editor.clone(),
            DOCK_ID_RENDER_SETTINGS => self.tool_render_settings.clone(),
            _ => self.tool_channel_box.clone(),
        };
        self.right_dock.set_active_dockable(Some(target));
    }

    pub fn focus_left_tab(&self, id: &str) {
        let target: Rc<dyn IDockable> = match id {
            DOCK_ID_MODELING_TOOLKIT => self.tool_modeling_toolkit.clone(),
            _ => self.tool_outliner.clone(),
        };
        self.left_dock.set_active_dockable(Some(target));
    }

    pub fn active_left_dock_id(&self) -> String {
        self.left_dock
            .active_dockable()
            .map(|d| d.id())
            .unwrap_or_else(|| DOCK_ID_OUTLINER.to_owned())
    }

    pub fn active_right_dock_id(&self) -> String {
        self.right_dock
            .active_dockable()
            .map(|d| d.id())
            .unwrap_or_else(|| DOCK_ID_CHANNEL_BOX.to_owned())
    }

    pub fn active_document_id(&self) -> String {
        self.document_dock
            .active_dockable()
            .map(|d| d.id())
            .unwrap_or_else(|| DOCK_ID_VIEWPORT_3D.to_owned())
    }

    pub fn focus_document(&self, id: &str) {
        let target: Rc<dyn IDockable> = match id {
            DOCK_ID_VIEWPORT_UIFX => self.doc_uifx.clone(),
            DOCK_ID_VIEWPORT_NANITE => self.doc_nanite.clone(),
            DOCK_ID_VIEWPORT_OBJ => self.doc_obj.clone(),
            _ => self.doc_persp.clone(),
        };
        let target_id = target.id();
        let already_open = self
            .document_dock
            .visible_dockables()
            .is_some_and(|list| list.to_vec().iter().flatten().any(|d| d.id() == target_id));
        if !already_open {
            self.factory.add_dockable(
                Some(self.document_dock.clone() as Rc<dyn IDock>),
                Some(target.clone()),
            );
        }
        self.document_dock.set_active_dockable(Some(target.clone()));
        self.factory.set_active_dockable(Some(target));
    }

    pub fn is_uifx_document_active(&self) -> bool {
        self.document_dock
            .active_dockable()
            .is_some_and(|d| d.id() == DOCK_ID_VIEWPORT_UIFX)
    }

    pub fn is_nanite_document_active(&self) -> bool {
        self.document_dock
            .active_dockable()
            .is_some_and(|d| d.id() == DOCK_ID_VIEWPORT_NANITE)
    }

    pub fn is_obj_document_active(&self) -> bool {
        self.document_dock
            .active_dockable()
            .is_some_and(|d| d.id() == DOCK_ID_VIEWPORT_OBJ)
    }

    pub fn root_dock(&self) -> Rc<dyn IRootDock> {
        self.root_dock.borrow().clone()
    }
}
