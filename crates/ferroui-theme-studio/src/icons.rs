//! Multi-tone vector 3D DCC workstation icon definitions (`24x24` viewBox).
//!
//! Every constant follows `FerroRibbon`'s layered vector path grammar
//! (`[color=#RRGGBB;stroke=1.5;opacity=0.9]M...|[color=#...]M...`), so the exact
//! same icon definitions render natively inside:
//! - `FerroRibbon` (`RibbonButton` / `RibbonToggleButton` via `RibbonIconPresenter`)
//! - Standard FerroUI buttons, `ToggleButton`s, `MenuItem`s, Tool Box, Status Line,
//!   Viewport Toolbar, Timeline Transport, and Outliner `TreeDataGrid` cells via
//!   [`render_vector_icon`].

use ferroui_base::layout::{HorizontalAlignment, VerticalAlignment};
use ferroui_base::media::immutable::ImmutableSolidColorBrush;
use ferroui_base::media::{
    Color, Geometry, IBrush, PenLineCap, PenLineJoin, Stretch, StretchDirection,
};
use ferroui_base::{BoxedValue, Ref};
use ferroui_controls::shapes::Path;
use ferroui_controls::{Canvas, Control, Viewbox};
use std::rc::Rc;

// =============================================================================
// 3D Transform Tools (Left Tool Box & Status Line)
// =============================================================================

/// Select Tool (Q): crisp white/silver pointer arrow with dark outline.
pub const ICON_SELECT: &str = "[color=#E6EDF2]M6,3 L6,18.5 L10.2,14.6 L13.4,20.5 L15.8,19.3 L12.6,13.4 L18,13.4 Z|[color=#1F2429;stroke=1.1]M6,3 L6,18.5 L10.2,14.6 L13.4,20.5 L15.8,19.3 L12.6,13.4 L18,13.4 Z";

/// Move Tool (W): classic 3D RGB 4-way translation axes with crisp arrowheads.
pub const ICON_MOVE: &str = "[color=#5CB85C;stroke=2.0]M12,3.5 L12,20.5|[color=#5CB85C]M12,2 L8.8,6.2 L15.2,6.2 Z|[color=#D94A4A;stroke=2.0]M3.5,12 L20.5,12|[color=#D94A4A]M22,12 L17.8,8.8 L17.8,15.2 Z|[color=#4A8FD9]M12,22 L8.8,17.8 L15.2,17.8 Z|[color=#D94A4A]M2,12 L6.2,8.8 L6.2,15.2 Z|[color=#F0F0F0]M10,10 L14,10 L14,14 L10,14 Z";

/// Rotate Tool (E): intersecting RGB 3D rotation gimbal rings.
pub const ICON_ROTATE: &str = "[color=#5CB85C;stroke=1.8]M4,12 A8,3.5 0 1 0 20,12 A8,3.5 0 1 0 4,12 Z|[color=#D94A4A;stroke=1.8]M12,4 A3.5,8 0 1 0 12,20 A3.5,8 0 1 0 12,4 Z|[color=#4A8FD9;stroke=1.6]M4.5,12 A7.5,7.5 0 1 0 19.5,12 A7.5,7.5 0 1 0 4.5,12 Z|[color=#F0F0F0]M10.5,10.5 L13.5,10.5 L13.5,13.5 L10.5,13.5 Z";

/// Scale Tool (R): RGB 3D axis bars with solid cube end-handles.
pub const ICON_SCALE: &str = "[color=#5CB85C;stroke=1.9]M12,12 L12,5|[color=#D94A4A;stroke=1.9]M12,12 L19,12|[color=#4A8FD9;stroke=1.9]M12,12 L6.5,17.5|[color=#5CB85C]M9.5,2.5 L14.5,2.5 L14.5,7.5 L9.5,7.5 Z|[color=#D94A4A]M16.5,9.5 L21.5,9.5 L21.5,14.5 L16.5,14.5 Z|[color=#4A8FD9]M4,15 L9,15 L9,20 L4,20 Z|[color=#F2C94C]M9.8,9.8 L14.2,9.8 L14.2,14.2 L9.8,14.2 Z";

// =============================================================================
// 3D Polygon Primitives (Multi-tone Steel-Blue / Slate Shaded Shelf Icons)
// =============================================================================

/// Polygon Cube: classic 3-face isometric shaded steel-blue cube.
pub const ICON_PRIM_CUBE: &str = "[color=#88BCE0]M12,3 L20.5,7.6 L12,12.2 L3.5,7.6 Z|[color=#4A7596]M3.5,7.6 L12,12.2 L12,21 L3.5,16.4 Z|[color=#6496BA]M12,12.2 L20.5,7.6 L20.5,16.4 L12,21 Z|[color=#1E2A34;stroke=0.9]M12,3 L20.5,7.6 L20.5,16.4 L12,21 L3.5,16.4 L3.5,7.6 Z";

/// Polygon Sphere: shaded sphere with meridian/latitude wireframe accents and specular highlight.
pub const ICON_PRIM_SPHERE: &str = "[color=#5A8DB0]M4,12 A8,8 0 1 0 20,12 A8,8 0 1 0 4,12 Z|[color=#8FC4E8;opacity=0.75]M6.8,9.2 A4.2,4.2 0 1 0 13.8,6.8 A4.2,4.2 0 1 0 6.8,9.2 Z|[color=#D8EEFF;opacity=0.85]M8.2,7.8 A1.6,1.6 0 1 0 10.6,7.8 A1.6,1.6 0 1 0 8.2,7.8 Z|[color=#2A455A;stroke=0.9]M4,12 A8,8 0 1 0 20,12 A8,8 0 1 0 4,12 Z|[color=#C2E0F4;stroke=0.85;opacity=0.7]M4.3,12 A7.7,3 0 1 0 19.7,12|[color=#C2E0F4;stroke=0.85;opacity=0.7]M12,4 A3.4,8 0 1 0 12,20";

/// Polygon Cylinder: shaded 3D cylinder with bright elliptical cap.
pub const ICON_PRIM_CYLINDER: &str = "[color=#5483A4]M5.5,7 L5.5,17 A6.5,3 0 0 0 18.5,17 L18.5,7 Z|[color=#8CC0E4]M5.5,7 A6.5,3 0 1 0 18.5,7 A6.5,3 0 1 0 5.5,7 Z|[color=#72A6CA;opacity=0.55]M8.5,9.8 L8.5,19.4 L12.5,19.9 L12.5,10 Z|[color=#1E2A34;stroke=0.95]M5.5,7 L5.5,17 A6.5,3 0 0 0 18.5,17 L18.5,7 A6.5,3 0 1 0 5.5,7 Z";

/// Polygon Cone: shaded 3D cone with left/right lighting facet split.
pub const ICON_PRIM_CONE: &str = "[color=#7CB2D8]M12,3.5 L4.5,17.5 A7.5,3 0 0 0 12,20.5 Z|[color=#4C799B]M12,3.5 L12,20.5 A7.5,3 0 0 0 19.5,17.5 Z|[color=#1E2A34;stroke=0.95]M12,3.5 L4.5,17.5 A7.5,3 0 0 0 19.5,17.5 Z";

/// Polygon Torus: shaded 3D ring donut with glossy top highlight.
pub const ICON_PRIM_TORUS: &str = "[color=#5A8EB2;stroke=4.8]M4.5,12 A7.5,5.2 0 1 0 19.5,12 A7.5,5.2 0 1 0 4.5,12 Z|[color=#96C9EC;stroke=1.6;opacity=0.85]M6.2,9.5 A6.2,3.6 0 0 1 17.8,9.5|[color=#1E2A34;stroke=0.8]M2.2,12 A9.8,7.4 0 1 0 21.8,12 A9.8,7.4 0 1 0 2.2,12 Z";

/// Polygon Prism: shaded triangular glass prism with bright refractive edge.
pub const ICON_PRIM_PRISM: &str = "[color=#88C4EC]M12,3.5 L4,17.5 L12,20.5 Z|[color=#4D7FA3]M12,3.5 L12,20.5 L20,17.5 Z|[color=#D4F0FF;stroke=1.1]M12,4.5 L12,19.8|[color=#1E2A34;stroke=0.95]M12,3.5 L20,17.5 L12,20.5 L4,17.5 Z";

/// Polygon Capsule: rounded vertical pill mesh with highlight strip.
pub const ICON_PRIM_CAPSULE: &str = "[color=#598BB0]M7,8 A5,5 0 0 1 17,8 L17,16 A5,5 0 0 1 7,16 Z|[color=#93C7EA;opacity=0.75]M8.8,7.2 A3.2,3.2 0 0 1 12.6,4.6 L12.6,18.2 L8.8,16.5 Z|[color=#1E2A34;stroke=0.95]M7,8 A5,5 0 0 1 17,8 L17,16 A5,5 0 0 1 7,16 Z";

/// Beveled Block: chamfered mechanical 3D block.
pub const ICON_PRIM_BEVEL: &str = "[color=#94C4E4]M8,4 L16,4 L20,8 L16,11.5 L8,11.5 L4,8 Z|[color=#5280A2]M4,8 L8,11.5 L8,19.5 L4,16 Z|[color=#6A9BBE]M8,11.5 L16,11.5 L16,19.5 L8,19.5 Z|[color=#426A88]M16,11.5 L20,8 L20,16 L16,19.5 Z|[color=#1E2A34;stroke=0.9]M8,4 L16,4 L20,8 L20,16 L16,19.5 L8,19.5 L4,16 L4,8 Z";

/// Point Light: golden radial sunburst emitter.
pub const ICON_POINT_LIGHT: &str = "[color=#F5C84C]M8,12 A4,4 0 1 0 16,12 A4,4 0 1 0 8,12 Z|[color=#FFE89C]M10,11 A2,2 0 1 0 13.5,11 A2,2 0 1 0 10,11 Z|[color=#F5C84C;stroke=1.6]M12,2.5 L12,6 M12,18 L12,21.5 M2.5,12 L6,12 M18,12 L21.5,12 M5.3,5.3 L7.8,7.8 M16.2,16.2 L18.7,18.7 M18.7,5.3 L16.2,7.8 M7.8,16.2 L5.3,18.7";

// =============================================================================
// Modeling, Scene & File Actions
// =============================================================================

/// Smooth / Subdivide mesh: cage to smooth subdivided diamond.
pub const ICON_SMOOTH: &str = "[color=#6D9EC2;stroke=1.3;opacity=0.8]M4,4 L20,4 L20,20 L4,20 Z|[color=#8EC8EC]M12,5.5 C16,5.5 18.5,8 18.5,12 C18.5,16 16,18.5 12,18.5 C8,18.5 5.5,16 5.5,12 C5.5,8 8,5.5 12,5.5 Z|[color=#284052;stroke=1.0]M12,5.5 L12,18.5 M5.5,12 L18.5,12";

/// Drop to Ground Plane (Y=0): arrow descending onto horizontal green ground plane.
pub const ICON_DROP_GROUND: &str = "[color=#7AB8E0;stroke=2.0]M12,3.5 L12,14.5|[color=#7AB8E0]M7.5,11.5 L12,16.5 L16.5,11.5 Z|[color=#5CB85C;stroke=2.2]M3.5,19.5 L20.5,19.5";

/// Duplicate Selected: overlapping twin geometry squares.
pub const ICON_DUPLICATE: &str = "[color=#5A88AA]M4,8 L14,8 L14,19 L4,19 Z|[color=#92C6EA]M9,4 L19.5,4 L19.5,15 L9,15 Z|[color=#1E2A34;stroke=0.9]M9,4 L19.5,4 L19.5,15 L9,15 Z";

/// Delete Selected: crisp crimson trash/cross glyph.
pub const ICON_DELETE: &str = "[color=#D95A5A;stroke=2.3]M6,6 L18,18 M18,6 L6,18";

/// Undo: curved counter-clockwise amber/light-slate history arrow.
pub const ICON_UNDO: &str = "[color=#D8DCE0;stroke=2.0]M8,8 L14.5,8 A5,5 0 1 1 14.5,18 L9,18|[color=#D8DCE0]M4,8 L9.5,4.2 L9.5,11.8 Z";

/// Redo: curved clockwise history arrow.
pub const ICON_REDO: &str = "[color=#D8DCE0;stroke=2.0]M16,8 L9.5,8 A5,5 0 1 0 9.5,18 L15,18|[color=#D8DCE0]M20,8 L14.5,4.2 L14.5,11.8 Z";

/// New / Reset Scene document icon.
pub const ICON_NEW_SCENE: &str = "[color=#CFD6DC]M5.5,3 L14.5,3 L18.5,7 L18.5,21 L5.5,21 Z|[color=#7FA8C7]M14.5,3 L18.5,7 L14.5,7 Z|[color=#34424E;stroke=1.0]M5.5,3 L14.5,3 L18.5,7 L18.5,21 L5.5,21 Z";

/// Refresh / Reset Accumulation circular arrow.
pub const ICON_RESET: &str = "[color=#7BB4DA;stroke=2.0]M18.5,12 A6.5,6.5 0 1 1 15.8,6.7|[color=#7BB4DA]M19.5,4 L19.5,9.5 L14,9.5 Z";

/// Snap to Grid magnet + grid ticks.
pub const ICON_SNAP_GRID: &str = "[color=#7A8B99;stroke=1.1]M3,8 L21,8 M3,16 L21,16 M8,3 L8,21 M16,3 L16,21|[color=#E06C6C;stroke=2.2]M7.5,14.5 L7.5,10 A4.5,4.5 0 0 1 16.5,10 L16.5,14.5|[color=#E6EDF2]M6,14.5 L9,14.5 L9,17 L6,17 Z M15,14.5 L18,14.5 L18,17 L15,17 Z";

// =============================================================================
// Camera, Viewport Shading & Rendering Icons
// =============================================================================

/// 3D Studio Camera icon.
pub const ICON_CAMERA: &str = "[color=#7FB0D4]M3.5,8 L15,8 L15,17 L3.5,17 Z|[color=#A9D0EC]M15,10.5 L20.5,7.5 L20.5,17.5 L15,14.5 Z|[color=#5A88AA]M5.5,5 A2.5,2.5 0 1 0 10.5,5 A2.5,2.5 0 1 0 5.5,5 Z M10.5,5 A2.5,2.5 0 1 0 15.5,5 A2.5,2.5 0 1 0 10.5,5 Z";

/// Frame Selected (F): target corner brackets around a selected cube.
pub const ICON_FRAME_SELECTED: &str = "[color=#7BB4DA;stroke=1.8]M4,8.5 L4,4 L8.5,4 M15.5,4 L20,4 L20,8.5 M4,15.5 L4,20 L8.5,20 M15.5,20 L20,20 L20,15.5|[color=#E6B84C]M9,9 L15,9 L15,15 L9,15 Z";

/// Frame All (A): wide viewport frame around multiple nodes.
pub const ICON_FRAME_ALL: &str = "[color=#D4DCE2;stroke=1.7]M3.5,7.5 L3.5,3.5 L7.5,3.5 M16.5,3.5 L20.5,3.5 L20.5,7.5 M3.5,16.5 L3.5,20.5 L7.5,20.5 M16.5,20.5 L20.5,20.5 L20.5,16.5|[color=#6EA6CC]M7.5,8.5 L12,8.5 L12,13 L7.5,13 Z|[color=#5CB85C]M13,11.5 L17,11.5 L17,15.5 L13,15.5 Z";

/// Viewport Shading 4 (Draft / Wireframe Sphere).
pub const ICON_SHADE_WIRE: &str = "[color=#88BCE0;stroke=1.4]M4,12 A8,8 0 1 0 20,12 A8,8 0 1 0 4,12 Z M4.2,12 A7.8,3.2 0 1 0 19.8,12 A7.8,3.2 0 1 0 4.2,12 Z M12,4 A3.5,8 0 1 0 12,20 A3.5,8 0 1 0 12,4 Z";

/// Viewport Shading 5 (Smooth Shaded Solid Sphere).
pub const ICON_SHADE_SOLID: &str = "[color=#7694AA]M4,12 A8,8 0 1 0 20,12 A8,8 0 1 0 4,12 Z|[color=#B4CCE0;opacity=0.8]M7,8.8 A3.8,3.8 0 1 0 13.4,7.2 A3.8,3.8 0 1 0 7,8.8 Z|[color=#2A3540;stroke=1.0]M4,12 A8,8 0 1 0 20,12 A8,8 0 1 0 4,12 Z";

/// Viewport Shading 6 (PBR Materials & Reflections).
pub const ICON_SHADE_PBR: &str = "[color=#5285A6]M4,12 A8,8 0 1 0 20,12 A8,8 0 1 0 4,12 Z|[color=#E6C15A]M12,4 A8,8 0 0 1 20,12 L12,12 Z|[color=#FFFFFF;opacity=0.9]M7.5,8 A2.2,2.2 0 1 0 11,8 A2.2,2.2 0 1 0 7.5,8 Z|[color=#222C36;stroke=1.0]M4,12 A8,8 0 1 0 20,12 A8,8 0 1 0 4,12 Z";

/// Viewport Shading 7 (Full Global Illumination & Lights).
pub const ICON_SHADE_GI: &str = "[color=#F5C84C]M4.5,12 A7.5,7.5 0 1 0 19.5,12 A7.5,7.5 0 1 0 4.5,12 Z|[color=#FFF4C2]M7.5,9.5 A3,3 0 1 0 12.5,8.5 A3,3 0 1 0 7.5,9.5 Z|[color=#F5C84C;stroke=1.5]M12,1.8 L12,3.6 M12,20.4 L12,22.2 M1.8,12 L3.6,12 M20.4,12 L22.2,12";

/// Classic 3D Render Clapboard (Render Current Frame).
pub const ICON_RENDER_CLAP: &str = "[color=#4E7999]M3.5,9.5 L20.5,9.5 L20.5,20 L3.5,20 Z|[color=#E0E6EC]M3.5,5.5 L20.5,5.5 L20.5,9.5 L3.5,9.5 Z|[color=#2B3540]M5.5,5.5 L8.5,5.5 L7,9.5 L4,9.5 Z M11,5.5 L14,5.5 L12.5,9.5 L9.5,9.5 Z M16.5,5.5 L19.5,5.5 L18,9.5 L15,9.5 Z|[color=#1E252C;stroke=0.9]M3.5,5.5 L20.5,5.5 L20.5,20 L3.5,20 Z";

/// Interactive IPR Render (Clapboard + Golden Lightning Bolt).
pub const ICON_RENDER_IPR: &str = "[color=#4A708E]M3,9 L17.5,9 L17.5,19.5 L3,19.5 Z|[color=#D0D8E0]M3,5.5 L17.5,5.5 L17.5,9 L3,9 Z|[color=#F5C84C]M15,6 L10.5,13.5 L14,13.5 L12.2,21 L20,12 L16,12 Z";

/// Render Settings (Clapboard + Gear Wheel).
pub const ICON_RENDER_SETTINGS: &str = "[color=#5884A6]M3,8.5 L16,8.5 L16,18 L3,18 Z|[color=#D6DCE2]M3,5 L16,5 L16,8.5 L3,8.5 Z|[color=#E6B84C;stroke=1.9]M14,16 A3.2,3.2 0 1 0 20.4,16 A3.2,3.2 0 1 0 14,16 Z|[color=#343C44]M16,16 A1.2,1.2 0 1 0 18.4,16 A1.2,1.2 0 1 0 16,16 Z";

/// Soft Shadows toggle icon.
pub const ICON_SHADOWS: &str = "[color=#22262C;opacity=0.9]M10,16 A7,2.6 0 1 0 22,16 A7,2.6 0 1 0 10,16 Z|[color=#8CC0E4]M5.5,10 A5,5 0 1 0 15.5,10 A5,5 0 1 0 5.5,10 Z";

/// Reflections / Gloss toggle icon.
pub const ICON_REFLECTIONS: &str = "[color=#6EA6CC]M4,12 A8,8 0 1 0 20,12 A8,8 0 1 0 4,12 Z|[color=#FFFFFF;stroke=1.6]M7,9 L11,5 M8.5,14 L15.5,7";

/// Ambient Occlusion / GI toggle icon.
pub const ICON_AO_GI: &str = "[color=#4E7896]M4,12 A8,8 0 1 0 20,12 A8,8 0 1 0 4,12 Z|[color=#D8EEFF]M7.5,12 A4.5,4.5 0 1 0 16.5,12 A4.5,4.5 0 1 0 7.5,12 Z";

/// Turntable Orbit icon.
pub const ICON_TURNTABLE: &str = "[color=#7BB4DA;stroke=1.8]M4,14 A8,3.6 0 1 0 20,14|[color=#7BB4DA]M18.5,10.5 L21.5,14.5 L16.8,15.5 Z|[color=#92C6EA]M8.5,7 L15.5,7 L15.5,13.5 L8.5,13.5 Z";

/// Pause / Hold render icon.
pub const ICON_PAUSE: &str = "[color=#E6B84C]M6.5,4.5 L10.5,4.5 L10.5,19.5 L6.5,19.5 Z M13.5,4.5 L17.5,4.5 L17.5,19.5 L13.5,19.5 Z";

/// Shader Ball icon (Shading & Material Presets).
pub const ICON_SHADER_BALL: &str = "[color=#6A9EC2]M4.5,11.5 A7.5,7.5 0 1 0 19.5,11.5 A7.5,7.5 0 1 0 4.5,11.5 Z|[color=#344D60]M5,18.5 L19,18.5 L17.5,21 L6.5,21 Z|[color=#DCF0FF;opacity=0.9]M7.5,8 A2.5,2.5 0 1 0 12,7.5 A2.5,2.5 0 1 0 7.5,8 Z";

/// Lighting Rig Sun icon.
pub const ICON_SUN_RIG: &str = "[color=#F2B84B]M7.5,12 A4.5,4.5 0 1 0 16.5,12 A4.5,4.5 0 1 0 7.5,12 Z|[color=#F2B84B;stroke=1.8]M12,2.5 L12,5.5 M12,18.5 L12,21.5 M2.5,12 L5.5,12 M18.5,12 L21.5,12 M5.2,5.2 L7.4,7.4 M16.6,16.6 L18.8,18.8 M18.8,5.2 L16.6,7.4 M7.4,16.6 L5.2,18.8";

/// ProGPU Hardware / Compute Tier Lightning Chip.
pub const ICON_RT_TIER: &str = "[color=#6F54B8]M5,5 L19,5 L19,19 L5,19 Z|[color=#F5D05A]M13,6.5 L8.5,13 L12,13 L10.8,17.8 L16,11 L12.5,11 Z";

/// Resolution Display Monitor icon.
pub const ICON_RESOLUTION: &str = "[color=#76A8CC;stroke=1.8]M3.5,5 L20.5,5 L20.5,16 L3.5,16 Z|[color=#5285A6]M5.5,7 L18.5,7 L18.5,14 L5.5,14 Z|[color=#C8D0D8;stroke=1.8]M9,19.5 L15,19.5 M12,16 L12,19.5";

/// Color / Tone Mapping Prism icon.
pub const ICON_TONE_MAP: &str = "[color=#D94A4A]M4,12 A8,8 0 0 1 12,4 L12,12 Z|[color=#5CB85C]M12,4 A8,8 0 0 1 20,12 L12,12 Z|[color=#4A8FD9]M20,12 A8,8 0 0 1 4,12 L12,12 Z";

/// Curated 3D Scene Clapper/Stage icon.
pub const ICON_SCENE_STAGE: &str = "[color=#72A8D0]M12,3 L20.5,7.5 L12,12 L3.5,7.5 Z|[color=#446E8E]M3.5,7.5 L12,12 L12,20.5 L3.5,16 Z|[color=#E6C15A]M12,12 L20.5,7.5 L20.5,16 L12,20.5 Z";

/// UI RT Optical Glass Effect icon.
pub const ICON_UI_RT_FX: &str = "[color=#4AB4E0;opacity=0.85]M3.5,5.5 L15.5,5.5 L15.5,15.5 L3.5,15.5 Z|[color=#D478E8;opacity=0.85]M8.5,8.5 L20.5,8.5 L20.5,18.5 L8.5,18.5 Z|[color=#FFFFFF;stroke=1.3]M10,10.5 L14.5,10.5 M10,13.5 L17.5,13.5";

// =============================================================================
// Outliner DAG Node Icons (Color-Coded 14x14 Scene Hierarchy Badges)
// =============================================================================

pub const ICON_DAG_WORLD: &str = "[color=#88BCE0;stroke=1.5]M4,12 A8,8 0 1 0 20,12 A8,8 0 1 0 4,12 Z M4,12 L20,12 M12,4 A4,8 0 1 0 12,20";
pub const ICON_DAG_CAMERA: &str =
    "[color=#76C48A]M3.5,8 L14.5,8 L14.5,17 L3.5,17 Z M14.5,10.5 L20.5,7.5 L20.5,17.5 L14.5,14.5 Z";
pub const ICON_DAG_GROUP: &str = "[color=#D8B45A]M3,6.5 L10,6.5 L12,9 L21,9 L21,19 L3,19 Z";
pub const ICON_DAG_MESH: &str = "[color=#72B0DC]M12,3.5 L19.5,7.8 L12,12.2 L4.5,7.8 Z|[color=#4A799C]M4.5,7.8 L12,12.2 L12,20.5 L4.5,16.2 Z|[color=#5E95BC]M12,12.2 L19.5,7.8 L19.5,16.2 L12,20.5 Z";
pub const ICON_DAG_SHAPE: &str = "[color=#58C4C4;stroke=1.7]M5,18 L12,5 L19,18 Z";
pub const ICON_DAG_SHADER: &str = "[color=#C886E0]M5,12 A7,7 0 1 0 19,12 A7,7 0 1 0 5,12 Z|[color=#F4E0FF]M8.5,9 A2,2 0 1 0 11.5,9 A2,2 0 1 0 8.5,9 Z";
pub const ICON_DAG_LIGHT: &str = "[color=#F5C84C]M7.5,12 A4.5,4.5 0 1 0 16.5,12 A4.5,4.5 0 1 0 7.5,12 Z|[color=#F5C84C;stroke=1.6]M12,3 L12,6 M12,18 L12,21 M3,12 L6,12 M18,12 L21,12";

// =============================================================================
// Left Tool Box Quick Layout Schematics & Status Line Right Panel Icons
// =============================================================================

/// Single Perspective Viewport Layout schematic.
pub const ICON_LAYOUT_SINGLE: &str = "[color=#4E7896]M3.5,4.5 L20.5,4.5 L20.5,19.5 L3.5,19.5 Z|[color=#D0DCE6;stroke=1.3]M3.5,4.5 L20.5,4.5 L20.5,19.5 L3.5,19.5 Z";

/// Classic 3D Layout schematic (Outliner | Viewport | Channel Box).
pub const ICON_LAYOUT_CLASSIC: &str = "[color=#5285A6]M8,4.5 L16,4.5 L16,19.5 L8,19.5 Z|[color=#8E9AA4]M3.5,4.5 L7.5,4.5 L7.5,19.5 L3.5,19.5 Z M16.5,4.5 L20.5,4.5 L20.5,19.5 L16.5,19.5 Z|[color=#D0DCE6;stroke=1.1]M3.5,4.5 L20.5,4.5 L20.5,19.5 L3.5,19.5 Z";

/// Rendering / LookDev Layout schematic (Content Browser | Viewport | Render Settings).
pub const ICON_LAYOUT_LOOKDEV: &str = "[color=#5285A6]M3.5,4.5 L15,4.5 L15,19.5 L3.5,19.5 Z|[color=#E6B84C]M15.5,4.5 L20.5,4.5 L20.5,19.5 L15.5,19.5 Z|[color=#D0DCE6;stroke=1.1]M3.5,4.5 L20.5,4.5 L20.5,19.5 L3.5,19.5 Z";

/// UI RT Effects Lab schematic (split dual pane with glowing accent).
pub const ICON_LAYOUT_UIFX: &str = "[color=#6E44A8]M3.5,4.5 L20.5,4.5 L20.5,13 L3.5,13 Z|[color=#4AB4E0]M3.5,13.5 L20.5,13.5 L20.5,19.5 L3.5,19.5 Z|[color=#D0DCE6;stroke=1.1]M3.5,4.5 L20.5,4.5 L20.5,19.5 L3.5,19.5 Z";

/// Right sidebar toggle: Channel Box icon (rows with axis bars).
pub const ICON_PANEL_CHANNEL: &str = "[color=#D94A4A]M4,6 L7,6 L7,9 L4,9 Z|[color=#5CB85C]M4,10.5 L7,10.5 L7,13.5 L4,13.5 Z|[color=#4A8FD9]M4,15 L7,15 L7,18 L4,18 Z|[color=#D4DCE2;stroke=1.6]M9,7.5 L20,7.5 M9,12 L20,12 M9,16.5 L20,16.5";

/// Right sidebar toggle: Attribute Editor icon (tabs + sliders).
pub const ICON_PANEL_ATTR: &str = "[color=#76A8CC]M3.5,4.5 L10,4.5 L10,7.5 L3.5,7.5 Z|[color=#8E9AA4]M11,4.5 L17,4.5 L17,7.5 L11,7.5 Z|[color=#D4DCE2;stroke=1.5]M4,11.5 L20,11.5 M4,16.5 L20,16.5|[color=#5285A6]M12,9.5 L15,9.5 L15,13.5 L12,13.5 Z M7,14.5 L10,14.5 L10,18.5 L7,18.5 Z";

/// Left sidebar toggle: Outliner DAG hierarchy icon.
pub const ICON_PANEL_OUTLINER: &str = "[color=#88BCE0]M4,5 L8,5 L8,8 L4,8 Z M10,10.5 L14,10.5 L14,13.5 L10,13.5 Z M10,16 L14,16 L14,19 L10,19 Z|[color=#D4DCE2;stroke=1.4]M6,8 L6,17.5 L10,17.5 M6,12 L10,12 M15.5,12 L20,12 M15.5,17.5 L20,17.5";

// =============================================================================
// Timeline Transport Icons
// =============================================================================

pub const ICON_T_REWIND: &str = "[color=#DCE2E8]M5,6 L7.5,6 L7.5,18 L5,18 Z M18,6 L9,12 L18,18 Z";
pub const ICON_T_STEP_BACK: &str =
    "[color=#DCE2E8]M8,6 L10.2,6 L10.2,18 L8,18 Z M17.5,6.5 L11,12 L17.5,17.5 Z";
pub const ICON_T_PLAY: &str = "[color=#66CC88]M7,5 L19,12 L7,19 Z";
pub const ICON_T_STOP: &str = "[color=#E06464]M6.5,6.5 L17.5,6.5 L17.5,17.5 L6.5,17.5 Z";
pub const ICON_T_STEP_FWD: &str =
    "[color=#DCE2E8]M13.8,6 L16,6 L16,18 L13.8,18 Z M6.5,6.5 L13,12 L6.5,17.5 Z";
pub const ICON_T_END: &str = "[color=#DCE2E8]M16.5,6 L19,6 L19,18 L16.5,18 Z M6,6 L15,12 L6,18 Z";
pub const ICON_T_KEY: &str = "[color=#E05A5A]M12,4 L19,12 L12,20 L5,12 Z";
pub const ICON_T_LOOP: &str = "[color=#7BB4DA;stroke=1.9]M6,9 L16,9 A3,3 0 0 1 19,12 L19,13 M18,15 L8,15 A3,3 0 0 1 5,12 L5,11|[color=#7BB4DA]M14.5,6 L18.5,9 L14.5,12 Z M9.5,12 L5.5,15 L9.5,18 Z";

// =============================================================================
// Renderer: Multi-layer SVG Path String -> FerroUI Viewbox(Canvas(Path...))
// =============================================================================

/// Box a layered vector icon string for `RibbonButton::set_icon` / `RibbonToggleButton::set_icon`.
/// `FerroRibbon`'s `RibbonIconPresenter` natively parses `[color=...;stroke=...]M...|...` into
/// multi-layer colored vector `Path` geometry inside a `Viewbox`.
pub fn ribbon_vector_icon(spec: &str) -> BoxedValue {
    Rc::new(spec.to_owned()) as BoxedValue
}

fn parse_hex_color(s: &str) -> Option<Color> {
    let hex = s.trim().strip_prefix('#')?;
    match hex.len() {
        6 => {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            Some(Color::from_rgb(r, g, b))
        }
        8 => {
            let a = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let r = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let g = u8::from_str_radix(&hex[4..6], 16).ok()?;
            let b = u8::from_str_radix(&hex[6..8], 16).ok()?;
            Some(Color::from_argb(a, r, g, b))
        }
        _ => None,
    }
}

/// Render a multi-layer `24x24` vector icon string into a crisp FerroUI [`Viewbox`] control
/// at `size x size` DIPs, using built-in `Canvas` + `shapes::Path` + `Geometry::parse`.
pub fn render_vector_icon(spec: &str, size: f64) -> Ref<Control> {
    let canvas = Canvas::new();
    canvas.set_width(24.0);
    canvas.set_height(24.0);

    let default_brush: Rc<dyn IBrush> = Rc::new(ImmutableSolidColorBrush::new(Color::from_rgb(
        0xD8, 0xE0, 0xE8,
    )));

    for raw_layer in spec.split('|').map(str::trim).filter(|s| !s.is_empty()) {
        let mut stroke_w = 0.0_f64;
        let mut opacity = 1.0_f64;
        let mut color_opt: Option<Color> = None;
        let mut path_data = raw_layer;

        if let Some(rest) = raw_layer.strip_prefix('[')
            && let Some(end) = rest.find(']')
        {
            let header = &rest[..end];
            path_data = rest[end + 1..].trim();
            for kv in header.split(';').map(str::trim).filter(|s| !s.is_empty()) {
                if let Some((k, v)) = kv.split_once('=') {
                    let k = k.trim();
                    let v = v.trim();
                    if k.eq_ignore_ascii_case("stroke") {
                        stroke_w = v.parse::<f64>().unwrap_or(1.5);
                    } else if k.eq_ignore_ascii_case("opacity") {
                        opacity = v.parse::<f64>().unwrap_or(1.0).clamp(0.0, 1.0);
                    } else if k.eq_ignore_ascii_case("color") || k.eq_ignore_ascii_case("fill") {
                        color_opt = parse_hex_color(v);
                    }
                }
            }
        }

        if path_data.is_empty() {
            continue;
        }
        let Ok(geom) = Geometry::parse(path_data) else {
            continue;
        };
        let path = Path::new();
        path.set_data(geom);
        let br: Rc<dyn IBrush> = match color_opt {
            Some(c) => Rc::new(ImmutableSolidColorBrush::new(c)),
            None => default_brush.clone(),
        };
        if stroke_w > 0.0 {
            path.set_fill(None);
            path.set_stroke(Some(br));
            path.set_stroke_thickness(stroke_w);
            path.set_stroke_line_cap(PenLineCap::Round);
            path.set_stroke_join(PenLineJoin::Round);
        } else {
            path.set_fill(Some(br));
        }
        if opacity < 1.0 {
            path.set_opacity(opacity);
        }
        canvas.children().add(path);
    }

    let vb = Viewbox::new();
    vb.set_width(size);
    vb.set_height(size);
    vb.set_stretch(Stretch::Uniform);
    vb.set_stretch_direction(StretchDirection::Both);
    vb.set_horizontal_alignment(HorizontalAlignment::Center);
    vb.set_vertical_alignment(VerticalAlignment::Center);
    vb.set_is_hit_test_visible(false);
    vb.set_child(canvas.upcast::<Control>());
    vb.upcast::<Control>()
}
