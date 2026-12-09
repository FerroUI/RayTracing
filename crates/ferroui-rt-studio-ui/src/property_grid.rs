//! Reusable Studio Property Panel built on `TreeDataGrid` (`HierarchicalTreeDataGridSource`).
//!
//! Powers the **Channel Box**, **Attribute Editor**, and **Render Settings** docked panels with
//! collapsible Studio attribute sections in Column 0 (`Attribute`) and live WinUI 3 controls
//! (sliders + recessed `#2B2B2B` numeric wells, checkboxes, swatches, segmented toggles) in
//! Column 1 (`Value`).

use ferroui_base::collections::FerroList;
use ferroui_base::layout::{HorizontalAlignment, VerticalAlignment};
use ferroui_base::media::{Color, FontWeight};
use ferroui_base::{Ref, Thickness};
use ferroui_controls::templates::{FuncDataTemplate, IDataTemplate};
use ferroui_controls::{Border, ColumnDefinition, Control, Grid, GridLength, GridUnitType};
use ferroui_controls_treedatagrid::{
    HierarchicalTreeDataGridSourceExtensions, TreeDataGrid, TreeDataGridSourceExtensions,
    TreeDataGridSourceRef,
};
use ferroui_theme_studio::tokens::{
    STUDIO_PANEL_BG, STUDIO_TEXT_BRIGHT, STUDIO_TEXT_PRIMARY, STUDIO_TEXT_SECONDARY, brush,
};
use ferroui_theme_studio::widgets::{axis_indicator, boxed_text, label, numeric_well};
use ferroui_treedatagrid_core::{
    Accessor, HierarchicalTreeDataGridSource, ITreeDataGridSource, IndexPath, Models,
};
use std::cell::RefCell;
use std::rc::Rc;

/// One row in a Studio `TreeDataGrid` property panel (either a collapsible category or a property).
pub struct PropertyRow {
    pub name: String,
    pub editor: Option<Ref<Control>>,
    cell_host: RefCell<Option<Ref<Border>>>,
    pub summary: String,
    pub children: Vec<Rc<PropertyRow>>,
}

impl PartialEq for PropertyRow {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl PropertyRow {
    /// Create a collapsible Studio section group (e.g., `TRANSFORM`, `MODIFIERS`, `SURFACE SHADER`).
    pub fn section(title: &str, summary: &str, children: Vec<Rc<PropertyRow>>) -> Rc<Self> {
        Rc::new(Self {
            name: title.to_owned(),
            editor: None,
            cell_host: RefCell::new(None),
            summary: summary.to_owned(),
            children,
        })
    }

    /// Create a leaf attribute row with a live FerroUI editor control in Column 1.
    pub fn item(name: &str, axis_color: Option<Color>, editor: Ref<Control>) -> Rc<Self> {
        let wrapped = if let Some(axis) = axis_color {
            let g = Grid::new();
            g.column_definitions()
                .add(ColumnDefinition::with_width(GridLength::auto()));
            g.column_definitions()
                .add(ColumnDefinition::with_width(GridLength::star()));
            let bar = axis_indicator(axis);
            Grid::set_column(&bar, 0);
            Grid::set_column(&editor, 1);
            g.children().add(bar);
            g.children().add(editor);
            g.upcast::<Control>()
        } else {
            editor
        };

        Rc::new(Self {
            name: name.to_owned(),
            editor: Some(wrapped),
            cell_host: RefCell::new(None),
            summary: String::new(),
            children: Vec::new(),
        })
    }

    fn children_models(&self) -> Option<Models<Self>> {
        if self.children.is_empty() {
            None
        } else {
            Some(Rc::new(FerroList::from_items(self.children.clone())) as Models<Self>)
        }
    }

    /// Safely mount `self.editor` into a fresh cell `Border`, detaching from any previous
    /// cell host so repeated TreeDataGrid collapse/expand/scroll cycles never conflict.
    fn mount_editor(&self) -> Option<Ref<Control>> {
        let ctrl = self.editor.as_ref()?;
        let prev = self.cell_host.borrow_mut().take();
        if let Some(prev) = prev {
            prev.set_child(None);
        }
        let host = Border::new();
        host.set_padding(Thickness::new(4.0, 2.0, 6.0, 2.0));
        host.set_vertical_alignment(VerticalAlignment::Center);
        host.set_horizontal_alignment(HorizontalAlignment::Stretch);
        host.set_child(Some(ctrl.clone()));
        *self.cell_host.borrow_mut() = Some(host.clone());
        Some(host.upcast::<Control>())
    }
}

/// Build an inline Studio slider + recessed `#2B2B2B` numeric well control for a `PropertyRow`.
pub fn slider_editor_cell(
    slider: Ref<ferroui_controls::Slider>,
    initial_text: &str,
    well_width: f64,
) -> (Ref<Control>, Ref<ferroui_controls::TextBlock>) {
    let (well, text_block) = numeric_well(initial_text, well_width);
    let g = Grid::new();
    g.column_definitions()
        .add(ColumnDefinition::with_width(GridLength::star()));
    g.column_definitions()
        .add(ColumnDefinition::with_width(GridLength::auto()));
    slider.set_margin(Thickness::new(0.0, 0.0, 6.0, 0.0));
    Grid::set_column(&slider, 0);
    Grid::set_column(&well, 1);
    g.children().add(slider);
    g.children().add(well);
    g.set_vertical_alignment(VerticalAlignment::Center);
    g.set_horizontal_alignment(HorizontalAlignment::Stretch);
    (g.upcast::<Control>(), text_block)
}

/// Build a Studio `TreeDataGrid` property panel with collapsible sections and live inline editors,
/// returning both the `TreeDataGrid` and its `HierarchicalTreeDataGridSource` for programmatic
/// section expansion/focusing (e.g., Attribute Editor node-history tabs).
pub fn build_property_tree_grid_with_source(
    col0_title: &str,
    col1_title: &str,
    sections: Vec<Rc<PropertyRow>>,
    expand_all: bool,
) -> (
    Ref<TreeDataGrid>,
    Rc<HierarchicalTreeDataGridSource<PropertyRow>>,
) {
    let section_count = sections.len();
    let models = Rc::new(FerroList::from_items(sections)) as Models<PropertyRow>;

    let value_template: Rc<dyn IDataTemplate> = FuncDataTemplate::new(
        |data| data.is_some_and(|v| v.is::<PropertyRow>() || v.is::<Rc<PropertyRow>>()),
        |data, _| {
            let boxed = data.as_ref()?;
            let row: &PropertyRow = boxed
                .downcast_ref::<PropertyRow>()
                .or_else(|| boxed.downcast_ref::<Rc<PropertyRow>>().map(|r| r.as_ref()))?;
            if let Some(ctrl) = row.mount_editor() {
                return Some(ctrl);
            }
            let sum = label(
                &row.summary,
                9.5,
                FontWeight::Normal,
                if row.children.is_empty() {
                    STUDIO_TEXT_PRIMARY
                } else {
                    STUDIO_TEXT_SECONDARY
                },
            );
            sum.set_horizontal_alignment(HorizontalAlignment::Right);
            sum.set_margin(Thickness::new(4.0, 0.0, 8.0, 0.0));
            Some(sum.upcast::<Control>())
        },
        false,
    );

    let source = HierarchicalTreeDataGridSource::new(models)
        .with_hierarchical_expander_text_column(
            Some(boxed_text(col0_title)),
            Accessor::member("Attribute", |x: &Rc<PropertyRow>| x.name.clone()),
            |x: &Rc<PropertyRow>| x.children_models(),
            |o| {
                // Wide enough for indented section headers and leaf labels with zero ellipsis clipping
                o.width = GridLength::new(152.0, GridUnitType::Pixel);
            },
        )
        .with_template_column(Some(boxed_text(col1_title)), value_template, None, |o| {
            o.width = GridLength::new(1.0, GridUnitType::Star);
        });

    if expand_all {
        for i in 0..section_count {
            source.expand(&IndexPath::from_indexes(&[i as i32]));
        }
    } else if section_count > 0 {
        source.expand(&IndexPath::from_indexes(&[0]));
    }

    let grid = TreeDataGrid::new();
    grid.set_background(Some(brush(STUDIO_PANEL_BG)));
    grid.set_foreground(Some(brush(STUDIO_TEXT_BRIGHT)));
    grid.set_font_size(11.0);
    grid.set_can_user_resize_columns(true);
    grid.set_can_user_sort_columns(false);
    let dyn_src: Rc<dyn ITreeDataGridSource> = source.clone();
    grid.set_source(Some(TreeDataGridSourceRef::new(dyn_src)));
    (grid, source)
}

/// Replace the root sections of an existing property `TreeDataGrid` source (used for
/// context-aware Attribute Editor panels) and expand either all or only the first section.
pub fn set_property_grid_sections(
    source: &Rc<HierarchicalTreeDataGridSource<PropertyRow>>,
    sections: Vec<Rc<PropertyRow>>,
    expand_all: bool,
) {
    let section_count = sections.len();
    let models = Rc::new(FerroList::from_items(sections)) as Models<PropertyRow>;
    source.set_items(models);
    if expand_all {
        for i in 0..section_count {
            source.expand(&IndexPath::from_indexes(&[i as i32]));
        }
    } else if section_count > 0 {
        source.expand(&IndexPath::from_indexes(&[0]));
    }
}

/// Build a Studio `TreeDataGrid` property panel with collapsible sections and live inline editors.
pub fn build_property_tree_grid(
    col0_title: &str,
    col1_title: &str,
    sections: Vec<Rc<PropertyRow>>,
    expand_all: bool,
) -> Ref<TreeDataGrid> {
    build_property_tree_grid_with_source(col0_title, col1_title, sections, expand_all).0
}
