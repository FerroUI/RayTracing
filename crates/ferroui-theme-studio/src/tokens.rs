//! Neutral dark 3D DCC workstation design tokens adapted onto WinUI 3,
//! FerroDock, TreeDataGrid, and FerroRibbon.

use ferroui_base::media::immutable::ImmutableSolidColorBrush;
use ferroui_base::media::{Color, IBrush};
use std::rc::Rc;

// =============================================================================
// Core 3D Workstation Dark Slate Surfaces
// =============================================================================

/// Recessed numeric input fields, TreeDataGrid value wells, command line (#292929).
pub const STUDIO_INPUT_BG: Color = Color::from_rgb(0x29, 0x29, 0x29);
/// Recessed input hover / focused background (#222222).
pub const STUDIO_INPUT_ACTIVE_BG: Color = Color::from_rgb(0x22, 0x22, 0x22);
/// Matte opaque dropdown menu & flyout popup surface (#2E2E2E).
pub const STUDIO_MENU_BG: Color = Color::from_rgb(0x2E, 0x2E, 0x2E);
/// Crisp hairline menu separator (#4B4B4B).
pub const STUDIO_MENU_SEP: Color = Color::from_rgb(0x4B, 0x4B, 0x4B);
/// Outer window frame, menu/ribbon chrome, dock tab strip, left tool box, status bar (#373737).
pub const STUDIO_CHROME_BG: Color = Color::from_rgb(0x37, 0x37, 0x37);
/// Secondary chrome strip / inactive dock tab / menu bar (#2F2F2F).
pub const STUDIO_CHROME_DIM: Color = Color::from_rgb(0x2F, 0x2F, 0x2F);
/// Main panel body: Outliner, Channel Box, Attribute Editor, Ribbon command bar (#444444).
pub const STUDIO_PANEL_BG: Color = Color::from_rgb(0x44, 0x44, 0x44);
/// Subtle alternating row / card surface (#3D3D3D).
pub const STUDIO_PANEL_ALT: Color = Color::from_rgb(0x3D, 0x3D, 0x3D);
/// Collapsible section header & TreeDataGrid column header (#4E4E4E).
pub const STUDIO_HEADER_BG: Color = Color::from_rgb(0x4E, 0x4E, 0x4E);
/// Viewport surround dark slate (#22252B).
pub const STUDIO_VIEWPORT_BG: Color = Color::from_rgb(0x22, 0x25, 0x2B);

// =============================================================================
// Matte Slate Interactive Controls
// =============================================================================

/// Standard flat slate workstation button (#5D5D5D).
pub const STUDIO_BTN_IDLE: Color = Color::from_rgb(0x5D, 0x5D, 0x5D);
/// Button hover (#6C6C6C).
pub const STUDIO_BTN_HOVER: Color = Color::from_rgb(0x6C, 0x6C, 0x6C);
/// Button pressed (#484848).
pub const STUDIO_BTN_PRESSED: Color = Color::from_rgb(0x48, 0x48, 0x48);
/// Button disabled (#3C3C3C).
pub const STUDIO_BTN_DISABLED: Color = Color::from_rgb(0x3C, 0x3C, 0x3C);

// =============================================================================
// Steel-Blue Selection & Semantic 3D Axis Accents
// =============================================================================

/// Signature steel-blue selection, active tab bar, slider fill, active tool (#5285A6).
pub const STUDIO_ACCENT: Color = Color::from_rgb(0x52, 0x85, 0xA6);
/// Lightened hover accent (#6499BC).
pub const STUDIO_ACCENT_LIGHT: Color = Color::from_rgb(0x64, 0x99, 0xBC);
/// Bright highlight accent (#78AED0).
pub const STUDIO_ACCENT_BRIGHT: Color = Color::from_rgb(0x78, 0xAE, 0xD0);
/// Pressed / deep accent (#3F6E8D).
pub const STUDIO_ACCENT_DARK: Color = Color::from_rgb(0x3F, 0x6E, 0x8D);
/// Subtle selected row hover tint (#3B5568).
pub const STUDIO_ACCENT_SUBTLE: Color = Color::from_rgb(0x3B, 0x55, 0x68);

/// X-axis crimson red (#D94A4A).
pub const STUDIO_AXIS_X: Color = Color::from_rgb(0xD9, 0x4A, 0x4A);
/// Y-axis emerald green (#5CB85C).
pub const STUDIO_AXIS_Y: Color = Color::from_rgb(0x5C, 0xB8, 0x5C);
/// Z-axis cobalt blue (#4A8FD9).
pub const STUDIO_AXIS_Z: Color = Color::from_rgb(0x4A, 0x8F, 0xD9);
/// Keyframed channel indicator red (#C94A4A).
pub const STUDIO_KEYED: Color = Color::from_rgb(0xC9, 0x4A, 0x4A);
/// Locked channel slate (#6B7A8C).
pub const STUDIO_LOCKED: Color = Color::from_rgb(0x6B, 0x7A, 0x8C);
/// Danger / Delete action red (#9E3636).
pub const STUDIO_DANGER: Color = Color::from_rgb(0x9E, 0x36, 0x36);
/// Playback / live active green (#3E8E5A).
pub const STUDIO_LIVE_GREEN: Color = Color::from_rgb(0x3E, 0x8E, 0x5A);
/// Calm muted sage green for Outliner / Display Layer visibility pills (#3A6C4E).
pub const STUDIO_VIS_ON: Color = Color::from_rgb(0x3A, 0x6C, 0x4E);
/// Subtle dark slate for hidden Outliner / Display Layer pills (#343434).
pub const STUDIO_VIS_OFF: Color = Color::from_rgb(0x34, 0x34, 0x34);
/// Hardware RT / special purple badge (#6E44A8).
pub const STUDIO_BADGE_PURPLE: Color = Color::from_rgb(0x6E, 0x44, 0xA8);
/// Amber warning / CPU fallback badge (#B8731A).
pub const STUDIO_BADGE_AMBER: Color = Color::from_rgb(0xB8, 0x73, 0x1A);

// =============================================================================
// Hairline Borders, Dividers & Typography
// =============================================================================

/// Crisp dark panel frame & splitter border (#222222).
pub const STUDIO_BORDER_STRONG: Color = Color::from_rgb(0x22, 0x22, 0x22);
/// Subtle internal grid lines & dividers (#353535).
pub const STUDIO_BORDER_SUBTLE: Color = Color::from_rgb(0x35, 0x35, 0x35);
/// Control elevation hairline (#545454).
pub const STUDIO_BORDER_CONTROL: Color = Color::from_rgb(0x54, 0x54, 0x54);

/// Primary UI text (#D6D6D6).
pub const STUDIO_TEXT_PRIMARY: Color = Color::from_rgb(0xD6, 0xD6, 0xD6);
/// Bright emphasized / selected text (#F0F0F0).
pub const STUDIO_TEXT_BRIGHT: Color = Color::from_rgb(0xF0, 0xF0, 0xF0);
/// Secondary metadata / labels (#A6A6A6).
pub const STUDIO_TEXT_SECONDARY: Color = Color::from_rgb(0xA6, 0xA6, 0xA6);
/// Muted / disabled text (#7C7C7C).
pub const STUDIO_TEXT_MUTED: Color = Color::from_rgb(0x7C, 0x7C, 0x7C);

/// Construct an immutable solid-color brush from a studio design token.
pub fn brush(color: Color) -> Rc<dyn IBrush> {
    Rc::new(ImmutableSolidColorBrush::new(color))
}
