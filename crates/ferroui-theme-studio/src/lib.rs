//! Reusable dark 3D DCC workstation theme built on top of **WinUI 3** (`ferroui-themes-winui`),
//! adapting design tokens cleanly across:
//!
//! - **WinUI 3** (`WinUITheme` in `DensityStyle::Compact` + `ThemeVariant::dark()`)
//! - **FerroDock** (`DockFluentTheme` in `DockDensityStyle::Compact` with full workstation dock tokens)
//! - **TreeDataGrid** (`TreeDataGridFluentTheme` with neutral slate gridlines & `#5285A6` selection)
//! - **FerroRibbon** (`RibbonThemeStyle::Cad` + `#5285A6` steel-blue palette & dark chrome)

pub mod icons;
pub mod tokens;
pub mod widgets;

use ferrodock_ferro::themes::DockDensityStyle;
use ferrodock_ferro_themes_fluent::DockFluentTheme;
use ferroribbon::theming::{
    RibbonChromeStyle, RibbonColor, RibbonTheme, RibbonThemePalette, RibbonThemeStyle,
};
use ferroui_base::controls::ResourceDictionary;
use ferroui_base::data::core::ValueTypes;
use ferroui_base::media::{Color, FontFamily, FontManagerOptions, SolidColorBrush};
use ferroui_base::styling::ThemeVariant;
use ferroui_base::{CornerRadius, Ref, Thickness};
use ferroui_controls::Application;
use ferroui_controls_treedatagrid::TreeDataGridFluentTheme;
use ferroui_themes_winui::{DensityStyle, WinUITheme};
use std::collections::HashMap;
use std::rc::Rc;

use tokens::{
    STUDIO_ACCENT, STUDIO_ACCENT_BRIGHT, STUDIO_ACCENT_DARK, STUDIO_ACCENT_LIGHT,
    STUDIO_ACCENT_SUBTLE, STUDIO_BORDER_CONTROL, STUDIO_BORDER_STRONG, STUDIO_BORDER_SUBTLE,
    STUDIO_BTN_DISABLED, STUDIO_BTN_HOVER, STUDIO_BTN_IDLE, STUDIO_BTN_PRESSED, STUDIO_CHROME_BG,
    STUDIO_CHROME_DIM, STUDIO_DANGER, STUDIO_HEADER_BG, STUDIO_INPUT_ACTIVE_BG, STUDIO_INPUT_BG,
    STUDIO_MENU_BG, STUDIO_MENU_SEP, STUDIO_PANEL_ALT, STUDIO_PANEL_BG, STUDIO_TEXT_BRIGHT,
    STUDIO_TEXT_MUTED, STUDIO_TEXT_PRIMARY, STUDIO_TEXT_SECONDARY, STUDIO_VIEWPORT_BG,
};

/// Construct the custom steel-blue workstation palette for `FerroRibbon`.
pub fn studio_ribbon_palette() -> Rc<RibbonThemePalette> {
    RibbonThemePalette::new(
        Some("3D Workstation".into()),
        RibbonColor::from_rgb(0x52, 0x85, 0xA6),
        RibbonColor::from_rgb(0x52, 0x85, 0xA6),
    )
}

/// Font manager configuration pairing embedded Inter with `FerroRibbon`'s bundled
/// symbol icon font so all Ribbon, Dock, and WinUI glyphs render identically on desktop and WebAssembly.
pub fn studio_font_manager_options() -> FontManagerOptions {
    let symbols =
        FontFamily::new("ferres://FerroRibbon/Assets/Fonts/uno-fluentui-assets.ttf#Symbols");
    FontManagerOptions {
        default_family_name: Some("fonts:Inter#Inter".to_owned()),
        font_family_mappings: Some(HashMap::from([
            ("Segoe Fluent Icons".to_owned(), symbols.clone()),
            ("Segoe MDL2 Assets".to_owned(), symbols),
        ])),
        ..Default::default()
    }
}

fn set_color(dict: &ResourceDictionary, key: &str, c: Color) {
    dict.set(key, Some(Rc::new(c)));
}

fn set_brush(dict: &ResourceDictionary, key: &str, c: Color) {
    let b = SolidColorBrush::new();
    b.set_color(c);
    dict.set(key, Some(Rc::new(b)));
}

fn set_f64(dict: &ResourceDictionary, key: &str, v: f64) {
    dict.set(key, Some(Rc::new(v)));
}

fn set_corner(dict: &ResourceDictionary, key: &str, r: f64) {
    dict.set(key, Some(Rc::new(CornerRadius::uniform(r))));
}

fn set_thickness(dict: &ResourceDictionary, key: &str, t: Thickness) {
    dict.set(key, Some(Rc::new(t)));
}

/// Apply the complete dark 3D DCC workstation theme onto `app`:
/// 1. Registers FerroRibbon, FerroDock, and TreeDataGrid types.
/// 2. Installs `WinUITheme` (Compact + Dark), `DockFluentTheme` (Compact + cached documents),
///    `TreeDataGridFluentTheme`, and `FerroRibbon` generic templates.
/// 3. Overrides all WinUI 3, FerroDock, TreeDataGrid, and FerroRibbon design tokens with
///    neutral dark slate surfaces (`#373737`/`#444444`/`#2B2B2B`) and steel-blue accent (`#5285A6`).
pub fn install_studio_workstation_theme(app: &Application, winui: Ref<WinUITheme>) {
    ferroribbon::register_types();
    ferrodock_ferro::register_types();
    ferroui_controls_treedatagrid::register_types();

    app.set_requested_theme_variant(Some(ThemeVariant::dark()));

    app.resources().set(
        "SymbolThemeFontFamily",
        Some(Rc::new(FontFamily::new(
            "ferres://FerroRibbon/Assets/Fonts/uno-fluentui-assets.ttf#Symbols",
        ))),
    );

    RibbonTheme::ensure_resources();
    if let Ok(Some(value)) =
        ferroribbon::compiled_shared::try_load(None, "ferres://FerroRibbon/Themes/Generic.xaml")
        && let Some(obj) = ValueTypes::as_object(&*value)
        && let Some(ribbon_dict) = obj.cast::<ResourceDictionary>()
    {
        app.resources()
            .merged_dictionaries()
            .add(ribbon_dict.into());
    }
    let _ = RibbonTheme::apply_with_style(
        Some(studio_ribbon_palette()),
        RibbonChromeStyle::Neutral,
        RibbonThemeStyle::Cad,
    );

    winui.set_density_style(DensityStyle::Compact);
    app.styles().add(winui.as_style());

    let dock_theme = DockFluentTheme::new();
    dock_theme.set_density_style(DockDensityStyle::Compact);
    dock_theme.set_cache_document_tab_content(true);
    app.styles().add(dock_theme.as_style());

    let tdg_theme = TreeDataGridFluentTheme::new();
    app.styles().add(tdg_theme.as_style());

    let res = app.resources();
    apply_winui3_studio_tokens(&res);
    apply_dock_studio_tokens(&res);
    apply_treedatagrid_studio_tokens(&res);
    apply_ribbon_studio_tokens(&res);

    let ribbon_res = RibbonTheme::resources();
    apply_ribbon_studio_tokens(&ribbon_res);
}

fn apply_winui3_studio_tokens(d: &ResourceDictionary) {
    set_color(d, "SystemAccentColor", STUDIO_ACCENT);
    set_color(d, "SystemAccentColorLight1", STUDIO_ACCENT_LIGHT);
    set_color(d, "SystemAccentColorLight2", STUDIO_ACCENT_LIGHT);
    set_color(d, "SystemAccentColorLight3", STUDIO_ACCENT_BRIGHT);
    set_color(d, "SystemAccentColorDark1", STUDIO_ACCENT_DARK);
    set_color(d, "SystemAccentColorDark2", STUDIO_ACCENT_SUBTLE);
    set_color(
        d,
        "SystemAccentColorDark3",
        Color::from_rgb(0x28, 0x3E, 0x4E),
    );

    set_brush(d, "AccentFillColorDefaultBrush", STUDIO_ACCENT);
    set_brush(d, "AccentFillColorSecondaryBrush", STUDIO_ACCENT_LIGHT);
    set_brush(d, "AccentFillColorTertiaryBrush", STUDIO_ACCENT_DARK);
    set_brush(
        d,
        "AccentFillColorSelectedTextBackgroundBrush",
        STUDIO_ACCENT,
    );
    set_brush(d, "AccentFillColorDisabledBrush", STUDIO_BTN_DISABLED);

    set_color(d, "RegionColor", STUDIO_CHROME_BG);
    set_color(d, "SystemAltHighColor", STUDIO_INPUT_BG);
    set_color(d, "SystemBaseHighColor", STUDIO_TEXT_BRIGHT);
    set_color(d, "SystemBaseMediumLowColor", STUDIO_BORDER_SUBTLE);
    set_color(d, "SystemListLowColor", STUDIO_BORDER_SUBTLE);

    set_color(d, "SolidBackgroundFillColorBase", STUDIO_CHROME_BG);
    set_color(d, "SolidBackgroundFillColorSecondary", STUDIO_CHROME_DIM);
    set_color(d, "SolidBackgroundFillColorTertiary", STUDIO_PANEL_BG);
    set_color(d, "SolidBackgroundFillColorQuarternary", STUDIO_HEADER_BG);
    set_color(d, "SolidBackgroundFillColorQuinary", STUDIO_PANEL_ALT);
    set_color(d, "SolidBackgroundFillColorSenary", STUDIO_BTN_IDLE);
    set_brush(d, "ApplicationPageBackgroundThemeBrush", STUDIO_CHROME_BG);
    set_brush(d, "SolidBackgroundFillColorBaseBrush", STUDIO_CHROME_BG);
    set_brush(
        d,
        "SolidBackgroundFillColorSecondaryBrush",
        STUDIO_CHROME_DIM,
    );
    set_brush(d, "SolidBackgroundFillColorTertiaryBrush", STUDIO_PANEL_BG);

    set_color(d, "LayerFillColorDefault", STUDIO_PANEL_BG);
    set_color(d, "LayerFillColorAlt", STUDIO_PANEL_ALT);
    set_brush(d, "LayerFillColorDefaultBrush", STUDIO_PANEL_BG);
    set_brush(d, "LayerFillColorAltBrush", STUDIO_PANEL_ALT);

    set_color(d, "CardBackgroundFillColorDefault", STUDIO_PANEL_ALT);
    set_color(d, "CardBackgroundFillColorSecondary", STUDIO_CHROME_BG);
    set_brush(d, "CardBackgroundFillColorDefaultBrush", STUDIO_PANEL_ALT);
    set_brush(d, "CardBackgroundFillColorSecondaryBrush", STUDIO_CHROME_BG);

    set_color(d, "ControlFillColorDefault", STUDIO_BTN_IDLE);
    set_color(d, "ControlFillColorSecondary", STUDIO_BTN_HOVER);
    set_color(d, "ControlFillColorTertiary", STUDIO_BTN_PRESSED);
    set_color(d, "ControlFillColorDisabled", STUDIO_BTN_DISABLED);
    set_color(d, "ControlFillColorInputActive", STUDIO_INPUT_ACTIVE_BG);
    set_brush(d, "ControlFillColorDefaultBrush", STUDIO_BTN_IDLE);
    set_brush(d, "ControlFillColorSecondaryBrush", STUDIO_BTN_HOVER);
    set_brush(d, "ControlFillColorTertiaryBrush", STUDIO_BTN_PRESSED);
    set_brush(d, "ControlFillColorDisabledBrush", STUDIO_BTN_DISABLED);
    set_brush(
        d,
        "ControlFillColorInputActiveBrush",
        STUDIO_INPUT_ACTIVE_BG,
    );
    set_brush(d, "ControlStrongFillColorDefaultBrush", STUDIO_INPUT_BG);
    set_brush(d, "ControlSolidFillColorDefaultBrush", STUDIO_BTN_IDLE);

    set_brush(d, "SubtleFillColorSecondaryBrush", STUDIO_HEADER_BG);
    set_brush(d, "SubtleFillColorTertiaryBrush", STUDIO_PANEL_ALT);

    set_color(d, "ControlStrokeColorDefault", STUDIO_BORDER_STRONG);
    set_color(d, "ControlStrokeColorSecondary", STUDIO_BORDER_CONTROL);
    set_brush(d, "ControlStrokeColorDefaultBrush", STUDIO_BORDER_STRONG);
    set_brush(d, "ControlStrokeColorSecondaryBrush", STUDIO_BORDER_CONTROL);
    set_brush(d, "ControlElevationBorderBrush", STUDIO_BORDER_STRONG);
    set_brush(d, "CardStrokeColorDefaultBrush", STUDIO_BORDER_SUBTLE);
    set_brush(d, "DividerStrokeColorDefaultBrush", STUDIO_BORDER_STRONG);
    set_brush(d, "SurfaceStrokeColorDefaultBrush", STUDIO_BORDER_STRONG);
    set_brush(d, "SurfaceStrokeColorFlyoutBrush", STUDIO_BORDER_STRONG);

    set_color(d, "TextFillColorPrimary", STUDIO_TEXT_PRIMARY);
    set_color(d, "TextFillColorSecondary", STUDIO_TEXT_SECONDARY);
    set_color(d, "TextFillColorTertiary", STUDIO_TEXT_MUTED);
    set_color(d, "TextFillColorDisabled", STUDIO_TEXT_MUTED);
    set_brush(d, "TextFillColorPrimaryBrush", STUDIO_TEXT_PRIMARY);
    set_brush(d, "TextFillColorSecondaryBrush", STUDIO_TEXT_SECONDARY);
    set_brush(d, "TextFillColorTertiaryBrush", STUDIO_TEXT_MUTED);
    set_brush(d, "TextFillColorDisabledBrush", STUDIO_TEXT_MUTED);

    set_brush(d, "TextControlBackground", STUDIO_INPUT_BG);
    set_brush(d, "TextControlBackgroundPointerOver", STUDIO_INPUT_BG);
    set_brush(d, "TextControlBackgroundFocused", STUDIO_INPUT_ACTIVE_BG);
    set_brush(d, "TextControlBorderBrush", STUDIO_BORDER_STRONG);
    set_brush(
        d,
        "TextControlBorderBrushPointerOver",
        STUDIO_BORDER_CONTROL,
    );
    set_brush(d, "TextControlBorderBrushFocused", STUDIO_ACCENT);
    set_brush(d, "TextControlForeground", STUDIO_TEXT_BRIGHT);

    // Unified compact 3D workstation typography & control density (eliminates 14px WinUI defaults)
    set_f64(d, "ControlContentThemeFontSize", 11.5);
    set_f64(d, "ContentControlFontSize", 11.5);
    set_f64(d, "TextControlThemeMinHeight", 22.0);
    set_thickness(
        d,
        "TextControlThemePadding",
        Thickness::new(6.0, 2.0, 6.0, 2.0),
    );
    set_brush(d, "ButtonForegroundPointerOver", STUDIO_TEXT_BRIGHT);
    set_brush(d, "ButtonForegroundPressed", STUDIO_TEXT_BRIGHT);
    set_brush(d, "ButtonForegroundDisabled", STUDIO_TEXT_MUTED);

    set_brush(d, "SliderTrackFill", STUDIO_INPUT_BG);
    set_brush(d, "SliderTrackFillPointerOver", STUDIO_INPUT_BG);
    set_brush(d, "SliderTrackFillPressed", STUDIO_INPUT_BG);
    set_brush(d, "SliderTrackValueFill", STUDIO_ACCENT);
    set_brush(d, "SliderTrackValueFillPointerOver", STUDIO_ACCENT_LIGHT);
    set_brush(d, "SliderTrackValueFillPressed", STUDIO_ACCENT_DARK);
    set_brush(d, "SliderThumbBackground", STUDIO_ACCENT);
    set_brush(d, "SliderThumbBackgroundPointerOver", STUDIO_ACCENT_LIGHT);
    set_brush(d, "SliderThumbBackgroundPressed", STUDIO_ACCENT_BRIGHT);
    set_brush(d, "SliderOuterThumbBackground", STUDIO_BTN_HOVER);
    // Precision DCC slider geometry (replaces oversized WinUI touch thumbs)
    set_f64(d, "SliderHorizontalHeight", 20.0);
    set_f64(d, "SliderHorizontalThumbWidth", 12.0);
    set_f64(d, "SliderHorizontalThumbHeight", 12.0);
    set_f64(d, "SliderInnerThumbWidth", 7.0);
    set_f64(d, "SliderInnerThumbHeight", 7.0);
    set_f64(d, "SliderTrackThemeHeight", 3.0);

    set_brush(d, "CheckBoxCheckBackgroundFillChecked", STUDIO_ACCENT);
    set_brush(
        d,
        "CheckBoxCheckBackgroundFillCheckedPointerOver",
        STUDIO_ACCENT_LIGHT,
    );
    set_brush(
        d,
        "CheckBoxCheckBackgroundFillCheckedPressed",
        STUDIO_ACCENT_DARK,
    );
    set_brush(d, "CheckBoxCheckBackgroundFillUnchecked", STUDIO_INPUT_BG);
    set_brush(
        d,
        "CheckBoxCheckBackgroundStrokeUnchecked",
        STUDIO_BORDER_CONTROL,
    );

    // Menu Bar & MenuFlyout dark DCC chrome (matte opaque #2E2E2E popups + crisp hairlines)
    set_f64(d, "MenuBarHeight", 24.0);
    set_f64(d, "FlyoutThemeMinWidth", 168.0);
    set_brush(d, "AcrylicBackgroundFillColorDefaultBrush", STUDIO_MENU_BG);
    set_brush(d, "MenuBarBackground", STUDIO_CHROME_DIM);
    set_brush(d, "MenuBarItemForeground", STUDIO_TEXT_PRIMARY);
    set_brush(d, "MenuBarItemBackgroundPointerOver", STUDIO_ACCENT);
    set_brush(d, "MenuBarItemBackgroundPressed", STUDIO_ACCENT_DARK);
    set_brush(d, "MenuBarItemBackgroundSelected", STUDIO_ACCENT);
    set_brush(d, "MenuBarItemBorderBrushPointerOver", STUDIO_ACCENT);
    set_brush(d, "MenuBarItemBorderBrushPressed", STUDIO_ACCENT_DARK);
    set_brush(d, "MenuBarItemBorderBrushSelected", STUDIO_ACCENT);
    set_thickness(d, "MenuBarItemMargin", Thickness::new(1.0, 0.0, 1.0, 0.0));
    set_thickness(d, "MenuBarItemPadding", Thickness::new(6.0, 1.0, 6.0, 1.0));
    set_thickness(
        d,
        "MenuBarItemButtonPadding",
        Thickness::new(7.0, 1.0, 7.0, 1.0),
    );
    set_brush(d, "MenuFlyoutPresenterBackground", STUDIO_MENU_BG);
    set_brush(d, "MenuFlyoutPresenterBorderBrush", STUDIO_BORDER_STRONG);
    set_brush(d, "MenuFlyoutItemBackgroundPointerOver", STUDIO_ACCENT);
    set_brush(d, "MenuFlyoutItemBackgroundPressed", STUDIO_ACCENT_DARK);
    set_brush(d, "MenuFlyoutItemForeground", STUDIO_TEXT_PRIMARY);
    set_brush(d, "MenuFlyoutItemForegroundPointerOver", STUDIO_TEXT_BRIGHT);
    set_brush(d, "MenuFlyoutItemForegroundPressed", STUDIO_TEXT_BRIGHT);
    set_brush(d, "MenuFlyoutSubItemBackgroundPointerOver", STUDIO_ACCENT);
    set_brush(d, "MenuFlyoutSubItemBackgroundPressed", STUDIO_ACCENT_DARK);
    set_brush(
        d,
        "MenuFlyoutSubItemBackgroundSubMenuOpened",
        STUDIO_ACCENT_SUBTLE,
    );
    set_brush(d, "MenuFlyoutSubItemForeground", STUDIO_TEXT_PRIMARY);
    set_brush(
        d,
        "MenuFlyoutSubItemForegroundPointerOver",
        STUDIO_TEXT_BRIGHT,
    );
    set_brush(d, "MenuFlyoutSubItemForegroundPressed", STUDIO_TEXT_BRIGHT);
    set_brush(
        d,
        "MenuFlyoutSubItemForegroundSubMenuOpened",
        STUDIO_TEXT_BRIGHT,
    );
    set_brush(d, "MenuFlyoutSubItemChevron", STUDIO_TEXT_SECONDARY);
    set_brush(d, "MenuFlyoutSubItemChevronPointerOver", STUDIO_TEXT_BRIGHT);
    set_brush(
        d,
        "MenuFlyoutSubItemChevronSubMenuOpened",
        STUDIO_TEXT_BRIGHT,
    );
    set_brush(
        d,
        "MenuFlyoutItemKeyboardAcceleratorTextForeground",
        STUDIO_TEXT_SECONDARY,
    );
    set_brush(
        d,
        "MenuFlyoutItemKeyboardAcceleratorTextForegroundPointerOver",
        STUDIO_TEXT_BRIGHT,
    );
    set_brush(
        d,
        "ToggleMenuFlyoutItemKeyboardAcceleratorTextForeground",
        STUDIO_TEXT_SECONDARY,
    );
    set_brush(
        d,
        "ToggleMenuFlyoutItemKeyboardAcceleratorTextForegroundPointerOver",
        STUDIO_TEXT_BRIGHT,
    );
    set_brush(d, "MenuFlyoutSeparatorBackground", STUDIO_MENU_SEP);

    // Compact DCC ComboBox (22px height, recessed #2B2B2B surface)
    set_f64(d, "ComboBoxMinHeight", 22.0);
    set_thickness(d, "ComboBoxPadding", Thickness::new(7.0, 2.0, 6.0, 2.0));
    set_brush(d, "ComboBoxBackground", STUDIO_INPUT_BG);
    set_brush(d, "ComboBoxBackgroundPointerOver", STUDIO_PANEL_ALT);
    set_brush(d, "ComboBoxBackgroundPressed", STUDIO_INPUT_ACTIVE_BG);
    set_brush(d, "ComboBoxBorderBrush", STUDIO_BORDER_STRONG);
    set_brush(d, "ComboBoxBorderBrushPointerOver", STUDIO_BORDER_CONTROL);
    set_brush(d, "ComboBoxForeground", STUDIO_TEXT_BRIGHT);
    set_brush(d, "ComboBoxDropDownBackground", STUDIO_MENU_BG);
    set_brush(d, "ComboBoxDropDownBorderBrush", STUDIO_BORDER_STRONG);
    set_brush(d, "ComboBoxDropDownGlyphForeground", STUDIO_TEXT_PRIMARY);

    // ToggleButton steel-blue checked state
    set_brush(d, "ToggleButtonBackground", STUDIO_BTN_IDLE);
    set_brush(d, "ToggleButtonBackgroundPointerOver", STUDIO_BTN_HOVER);
    set_brush(d, "ToggleButtonBackgroundPressed", STUDIO_BTN_PRESSED);
    set_brush(d, "ToggleButtonBackgroundChecked", STUDIO_ACCENT);
    set_brush(
        d,
        "ToggleButtonBackgroundCheckedPointerOver",
        STUDIO_ACCENT_LIGHT,
    );
    set_brush(
        d,
        "ToggleButtonBackgroundCheckedPressed",
        STUDIO_ACCENT_DARK,
    );
    set_brush(d, "ToggleButtonForeground", STUDIO_TEXT_BRIGHT);
    set_brush(d, "ToggleButtonForegroundChecked", STUDIO_TEXT_BRIGHT);
    set_brush(d, "ToggleButtonBorderBrush", STUDIO_BORDER_STRONG);
    set_brush(d, "ToggleButtonBorderBrushChecked", STUDIO_ACCENT_BRIGHT);

    set_corner(d, "ControlCornerRadius", 2.0);
    set_corner(d, "OverlayCornerRadius", 3.0);
}

fn apply_dock_studio_tokens(d: &ResourceDictionary) {
    set_brush(d, "DockApplicationAccentBrushLow", STUDIO_ACCENT);
    set_brush(d, "DockApplicationAccentBrushMed", STUDIO_ACCENT_LIGHT);
    set_brush(d, "DockApplicationAccentBrushHigh", STUDIO_ACCENT_BRIGHT);
    set_brush(
        d,
        "DockApplicationAccentForegroundBrush",
        STUDIO_TEXT_BRIGHT,
    );
    set_brush(d, "DockApplicationAccentBrushIndicator", STUDIO_ACCENT);

    set_brush(d, "DockThemeBorderLowBrush", STUDIO_BORDER_STRONG);
    set_brush(d, "DockThemeBackgroundBrush", STUDIO_PANEL_BG);
    set_brush(d, "DockThemeAccentBrush", STUDIO_ACCENT);
    set_brush(d, "DockThemeForegroundBrush", STUDIO_TEXT_PRIMARY);
    set_brush(d, "DockThemeControlBackgroundBrush", STUDIO_CHROME_BG);

    set_brush(d, "DockSurfaceWorkbenchBrush", STUDIO_CHROME_BG);
    set_brush(d, "DockSurfaceSidebarBrush", STUDIO_PANEL_BG);
    set_brush(d, "DockSurfaceEditorBrush", STUDIO_VIEWPORT_BG);
    set_brush(d, "DockSurfacePanelBrush", STUDIO_PANEL_BG);
    set_brush(d, "DockSurfaceHeaderBrush", STUDIO_CHROME_DIM);
    set_brush(d, "DockSurfaceHeaderActiveBrush", STUDIO_ACCENT);

    set_brush(d, "DockBorderSubtleBrush", STUDIO_BORDER_STRONG);
    set_brush(d, "DockBorderStrongBrush", STUDIO_BORDER_STRONG);
    set_brush(d, "DockSeparatorBrush", STUDIO_BORDER_STRONG);
    set_brush(d, "DockSplitterIdleBrush", STUDIO_BORDER_STRONG);
    set_brush(d, "DockSplitterHoverBrush", STUDIO_ACCENT);
    set_brush(d, "DockSplitterDragBrush", STUDIO_ACCENT_LIGHT);

    set_brush(d, "DockTabBackgroundBrush", STUDIO_CHROME_BG);
    set_brush(d, "DockTabHoverBackgroundBrush", STUDIO_HEADER_BG);
    set_brush(d, "DockTabActiveBackgroundBrush", STUDIO_PANEL_BG);
    set_brush(d, "DockTabActiveIndicatorBrush", STUDIO_ACCENT);
    set_brush(d, "DockTabForegroundBrush", STUDIO_TEXT_SECONDARY);
    set_brush(d, "DockTabSelectedForegroundBrush", STUDIO_TEXT_BRIGHT);
    set_brush(d, "DockTabActiveForegroundBrush", STUDIO_TEXT_BRIGHT);
    set_brush(d, "DockTabCloseHoverBackgroundBrush", STUDIO_DANGER);
    set_brush(d, "DockDocumentTabStripBackgroundBrush", STUDIO_CHROME_DIM);
    set_brush(
        d,
        "DockDocumentTabSelectedForegroundBrush",
        STUDIO_TEXT_BRIGHT,
    );
    set_brush(
        d,
        "DockDocumentTabPointerOverForegroundBrush",
        STUDIO_TEXT_BRIGHT,
    );
    set_brush(
        d,
        "DockDocumentTabCloseSelectedForegroundBrush",
        STUDIO_TEXT_BRIGHT,
    );
    set_brush(
        d,
        "DockDocumentTabClosePointerOverForegroundBrush",
        STUDIO_TEXT_BRIGHT,
    );
    set_brush(d, "DockTargetIndicatorBrush", STUDIO_ACCENT);
    set_brush(d, "DockChromeButtonHoverBackgroundBrush", STUDIO_BTN_HOVER);
    set_brush(
        d,
        "DockChromeButtonPressedBackgroundBrush",
        STUDIO_BTN_PRESSED,
    );

    set_f64(d, "DockFontSizeNormal", 11.0);
    set_f64(d, "DockCornerRadiusSmall", 0.0);
    set_f64(d, "DockHeaderHeight", 21.0);
    set_f64(d, "DockTabHeight", 23.0);
    set_f64(d, "DockTabItemMinHeight", 21.0);
    set_f64(d, "DockDocumentTabItemMinHeight", 21.0);
    set_f64(d, "DockTabHorizontalPadding", 9.0);
    set_corner(d, "DockDocumentTabItemCornerRadius", 0.0);
    set_thickness(
        d,
        "DockDocumentTabItemPadding",
        Thickness::new(9.0, 2.0, 9.0, 2.0),
    );
}

fn apply_treedatagrid_studio_tokens(d: &ResourceDictionary) {
    set_brush(d, "TreeDataGridGridLinesBrush", STUDIO_BORDER_SUBTLE);
    set_brush(
        d,
        "TreeDataGridHeaderBackgroundPointerOverBrush",
        STUDIO_BTN_IDLE,
    );
    set_brush(
        d,
        "TreeDataGridHeaderBackgroundPressedBrush",
        STUDIO_BTN_PRESSED,
    );
    set_brush(
        d,
        "TreeDataGridHeaderBorderBrushPointerOverBrush",
        STUDIO_BORDER_STRONG,
    );
    set_brush(
        d,
        "TreeDataGridHeaderBorderBrushPressedBrush",
        STUDIO_BORDER_STRONG,
    );
    set_brush(
        d,
        "TreeDataGridHeaderForegroundPointerOverBrush",
        STUDIO_TEXT_BRIGHT,
    );
    set_brush(
        d,
        "TreeDataGridHeaderForegroundPressedBrush",
        STUDIO_TEXT_BRIGHT,
    );
    set_brush(d, "TreeDataGridSelectedCellBackgroundBrush", STUDIO_ACCENT);
}

fn apply_ribbon_studio_tokens(d: &ResourceDictionary) {
    set_brush(d, "RibbonAccentBrush", STUDIO_ACCENT);
    set_brush(d, "RibbonAccentForegroundBrush", STUDIO_TEXT_BRIGHT);
    set_brush(d, "RibbonChromeBackgroundBrush", STUDIO_CHROME_BG);
    set_brush(d, "RibbonCommandBarBackgroundBrush", STUDIO_PANEL_BG);
    set_brush(d, "RibbonCommandBarBorderBrush", STUDIO_BORDER_STRONG);
    set_brush(d, "RibbonForegroundBrush", STUDIO_TEXT_PRIMARY);
    set_brush(d, "RibbonSecondaryForegroundBrush", STUDIO_TEXT_SECONDARY);
    set_brush(d, "RibbonDisabledForegroundBrush", STUDIO_TEXT_MUTED);
    set_brush(d, "RibbonIconBrush", STUDIO_TEXT_BRIGHT);
    set_brush(d, "RibbonItemHoverBrush", STUDIO_BTN_IDLE);
    set_brush(d, "RibbonItemBorderHoverBrush", STUDIO_BORDER_CONTROL);
    set_brush(d, "RibbonItemPressedBrush", STUDIO_BTN_PRESSED);
    set_brush(d, "RibbonItemCheckedBrush", STUDIO_ACCENT);
    set_brush(d, "RibbonItemCheckedHoverBrush", STUDIO_ACCENT_LIGHT);
    set_brush(d, "RibbonItemCheckedBorderBrush", STUDIO_ACCENT_BRIGHT);
    set_brush(d, "RibbonTabForegroundBrush", STUDIO_TEXT_PRIMARY);
    set_brush(d, "RibbonTabHoverBrush", STUDIO_HEADER_BG);
    set_brush(d, "RibbonTabIndicatorBrush", STUDIO_ACCENT);
    set_brush(d, "RibbonGroupCaptionBackgroundBrush", STUDIO_PANEL_ALT);
    set_brush(
        d,
        "RibbonGroupCaptionForegroundBrush",
        STUDIO_TEXT_SECONDARY,
    );
    set_brush(d, "RibbonSeparatorBrush", STUDIO_BORDER_STRONG);
    set_brush(d, "RibbonInputBackgroundBrush", STUDIO_INPUT_BG);
    set_brush(d, "RibbonInputBorderBrush", STUDIO_BORDER_STRONG);
    set_brush(d, "RibbonInputHoverBorderBrush", STUDIO_BORDER_CONTROL);
    set_brush(d, "RibbonInputFocusBorderBrush", STUDIO_ACCENT);
    set_brush(d, "RibbonBackstagePaneBackgroundBrush", STUDIO_CHROME_DIM);
    set_brush(d, "RibbonBackstagePaneForegroundBrush", STUDIO_TEXT_BRIGHT);
    set_brush(d, "RibbonBackstageContentBackgroundBrush", STUDIO_PANEL_BG);
    set_corner(d, "RibbonControlCornerRadius", 2.0);
    set_corner(d, "RibbonTabCornerRadius", 2.0);
    set_corner(d, "RibbonCommandBarCornerRadius", 0.0);
}
