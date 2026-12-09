//! Multi-tone vector 3D DCC workstation icon definitions (`24x24` viewBox).
//!
//! All icon layers use pure filled closed vector geometry (`[color=#RRGGBB]M...Z|...`)
//! so they render through ProGPU's filled-path pipeline at any DPI with zero stroke-batch
//! clip fallback and zero offscreen opacity sub-layers on both Desktop and WebAssembly.

use ferroui_base::layout::{HorizontalAlignment, VerticalAlignment};
use ferroui_base::media::immutable::ImmutableSolidColorBrush;
use ferroui_base::media::{Color, Geometry, IBrush, Stretch, StretchDirection};
use ferroui_base::{BoxedValue, Ref};
use ferroui_controls::shapes::Path;
use ferroui_controls::{Canvas, Control, Viewbox};
use std::rc::Rc;

// =============================================================================
// 3D Transform Tools (Left Tool Box & Status Line)
// =============================================================================

/// Select Tool (Q): crisp white/silver pointer arrow with dark backing.
pub const ICON_SELECT: &str = "[color=#1B2127]M5,1.8 L5,20.2 L10.2,15.8 L13.4,21.8 L17.0,20.0 L13.8,14.2 L19.6,14.2 Z|[color=#E8EFF5]M6.3,3.5 L6.3,17.8 L10.1,14.4 L13.5,20.2 L15.5,19.1 L12.2,13.2 L17.6,13.2 Z";

/// Move Tool (W): classic 3D RGB 4-way translation axes with crisp arrowheads.
pub const ICON_MOVE: &str = "[color=#5CB85C]M11,5 L13,5 L13,12 L11,12 Z M12,2 L8.6,6.4 L15.4,6.4 Z|[color=#4A8FD9]M11,12 L13,12 L13,19 L11,19 Z M12,22 L8.6,17.6 L15.4,17.6 Z|[color=#D94A4A]M5,11 L19,11 L19,13 L5,13 Z M2,12 L6.4,8.6 L6.4,15.4 Z M22,12 L17.6,8.6 L17.6,15.4 Z|[color=#F0F0F0]M10,10 L14,10 L14,14 L10,14 Z";

/// Rotate Tool (E): intersecting RGB 3D rotation gimbal rings (even-odd filled rings).
pub const ICON_ROTATE: &str = "[color=#4A8FD9]M12,3.2 A8.8,8.8 0 1 0 12,20.8 A8.8,8.8 0 1 0 12,3.2 Z M12,5.0 A7.0,7.0 0 1 1 12,19.0 A7.0,7.0 0 1 1 12,5.0 Z|[color=#5CB85C]M12,8.2 A8.4,3.8 0 1 0 12,15.8 A8.4,3.8 0 1 0 12,8.2 Z M12,9.7 A6.8,2.3 0 1 1 12,14.3 A6.8,2.3 0 1 1 12,9.7 Z|[color=#D94A4A]M8.2,12 A3.8,8.4 0 1 0 15.8,12 A3.8,8.4 0 1 0 8.2,12 Z M9.7,12 A2.3,6.8 0 1 1 14.3,12 A2.3,6.8 0 1 1 9.7,12 Z|[color=#F0F0F0]M10.4,10.4 L13.6,10.4 L13.6,13.6 L10.4,13.6 Z";

/// Scale Tool (R): RGB 3D axis bars with solid cube end-handles.
pub const ICON_SCALE: &str = "[color=#5CB85C]M11.1,5.5 L12.9,5.5 L12.9,12.5 L11.1,12.5 Z M9.4,2.5 L14.6,2.5 L14.6,7.5 L9.4,7.5 Z|[color=#D94A4A]M11.5,11.1 L18.5,11.1 L18.5,12.9 L11.5,12.9 Z M16.4,9.4 L21.4,9.4 L21.4,14.6 L16.4,14.6 Z|[color=#4A8FD9]M11.4,11.4 L12.6,12.6 L7.6,17.6 L6.4,16.4 Z M3.8,15.2 L9.0,15.2 L9.0,20.2 L3.8,20.2 Z|[color=#F2C94C]M9.8,9.8 L14.2,9.8 L14.2,14.2 L9.8,14.2 Z";

// =============================================================================
// 3D Polygon Primitives (Multi-tone Steel-Blue / Slate Shaded Shelf Icons)
// =============================================================================

/// Polygon Cube: classic 3-face isometric shaded steel-blue cube.
pub const ICON_PRIM_CUBE: &str = "[color=#1E2A34]M12,2.2 L21.3,7.2 L21.3,16.8 L12,21.8 L2.7,16.8 L2.7,7.2 Z|[color=#88BCE0]M12,3.2 L20.2,7.6 L12,12.0 L3.8,7.6 Z|[color=#4A7596]M3.8,7.6 L12,12.0 L12,20.6 L3.8,16.2 Z|[color=#6496BA]M12,12.0 L20.2,7.6 L20.2,16.2 L12,20.6 Z";

/// Polygon Sphere: shaded sphere with highlight and meridian ring.
pub const ICON_PRIM_SPHERE: &str = "[color=#223747]M3.2,12 A8.8,8.8 0 1 0 20.8,12 A8.8,8.8 0 1 0 3.2,12 Z|[color=#5A8DB0]M4.1,12 A7.9,7.9 0 1 0 19.9,12 A7.9,7.9 0 1 0 4.1,12 Z|[color=#84B9DC]M6.6,9.2 A4.2,4.2 0 1 0 13.8,6.8 A4.2,4.2 0 1 0 6.6,9.2 Z|[color=#D4ECFC]M8.0,7.8 A1.7,1.7 0 1 0 10.6,7.8 A1.7,1.7 0 1 0 8.0,7.8 Z|[color=#A6CDE6]M4.4,11.6 L19.6,11.6 L19.6,12.6 L4.4,12.6 Z";

/// Polygon Cylinder: shaded 3D cylinder with bright elliptical cap.
pub const ICON_PRIM_CYLINDER: &str = "[color=#1E2A34]M4.7,7 A7.3,3.5 0 1 1 19.3,7 L19.3,17 A7.3,3.5 0 0 1 4.7,17 Z|[color=#5483A4]M5.6,7.2 L5.6,16.8 A6.4,2.8 0 0 0 18.4,16.8 L18.4,7.2 Z|[color=#6A98BA]M8.4,9.8 L8.4,19.1 L12.4,19.5 L12.4,10.0 Z|[color=#8CC0E4]M5.6,7.0 A6.4,2.8 0 1 0 18.4,7.0 A6.4,2.8 0 1 0 5.6,7.0 Z";

/// Polygon Cone: shaded 3D cone with left/right lighting facet split.
pub const ICON_PRIM_CONE: &str = "[color=#1E2A34]M12,2.4 L3.7,17.7 A8.3,3.6 0 0 0 20.3,17.7 Z|[color=#7CB2D8]M12,3.8 L4.7,17.4 A7.3,2.9 0 0 0 12,20.3 Z|[color=#4C799B]M12,3.8 L12,20.3 A7.3,2.9 0 0 0 19.3,17.4 Z";

/// Polygon Torus: shaded 3D ring donut with glossy top highlight.
pub const ICON_PRIM_TORUS: &str = "[color=#1E2A34]M2.0,12 A10.0,7.4 0 1 0 22.0,12 A10.0,7.4 0 1 0 2.0,12 Z M8.2,12 A3.8,2.2 0 1 1 15.8,12 A3.8,2.2 0 1 1 8.2,12 Z|[color=#5A8EB2]M2.9,12 A9.1,6.5 0 1 0 21.1,12 A9.1,6.5 0 1 0 2.9,12 Z M7.5,12 A4.5,2.7 0 1 1 16.5,12 A4.5,2.7 0 1 1 7.5,12 Z|[color=#96C9EC]M5.0,9.8 A7.2,3.8 0 0 1 19.0,9.8 L17.6,10.8 A5.6,2.4 0 0 0 6.4,10.8 Z";

/// Polygon Prism: shaded triangular glass prism with bright refractive edge.
pub const ICON_PRIM_PRISM: &str = "[color=#1E2A34]M12,2.4 L20.8,17.8 L12,21.3 L3.2,17.8 Z|[color=#88C4EC]M12,3.7 L4.2,17.4 L12,20.3 Z|[color=#4D7FA3]M12,3.7 L12,20.3 L19.8,17.4 Z|[color=#D4F0FF]M11.5,4.6 L12.5,4.6 L12.5,19.8 L11.5,19.8 Z";

/// Polygon Capsule: rounded vertical pill mesh with highlight strip.
pub const ICON_PRIM_CAPSULE: &str = "[color=#1E2A34]M6.2,8 A5.8,5.8 0 0 1 17.8,8 L17.8,16 A5.8,5.8 0 0 1 6.2,16 Z|[color=#598BB0]M7.1,8 A4.9,4.9 0 0 1 16.9,8 L16.9,16 A4.9,4.9 0 0 1 7.1,16 Z|[color=#8EC4E8]M8.8,7.4 A3.2,3.2 0 0 1 12.5,4.7 L12.5,18.2 L8.8,16.4 Z";

/// Beveled Block: chamfered mechanical 3D block.
pub const ICON_PRIM_BEVEL: &str = "[color=#1E2A34]M7.6,3.2 L16.4,3.2 L20.8,7.6 L20.8,16.4 L16.4,20.3 L7.6,20.3 L3.2,16.4 L3.2,7.6 Z|[color=#94C4E4]M8,4.1 L16,4.1 L19.8,7.9 L16,11.4 L8,11.4 L4.2,7.9 Z|[color=#5280A2]M4.2,7.9 L8,11.4 L8,19.3 L4.2,15.9 Z|[color=#6A9BBE]M8,11.4 L16,11.4 L16,19.3 L8,19.3 Z|[color=#426A88]M16,11.4 L19.8,7.9 L19.8,15.9 L16,19.3 Z";

/// Point Light: golden radial sunburst emitter.
pub const ICON_POINT_LIGHT: &str = "[color=#F5C84C]M8,12 A4,4 0 1 0 16,12 A4,4 0 1 0 8,12 Z M11.2,2.2 L12.8,2.2 L12.8,6.2 L11.2,6.2 Z M11.2,17.8 L12.8,17.8 L12.8,21.8 L11.2,21.8 Z M2.2,11.2 L6.2,11.2 L6.2,12.8 L2.2,12.8 Z M17.8,11.2 L21.8,11.2 L21.8,12.8 L17.8,12.8 Z M4.8,5.8 L5.9,4.7 L8.6,7.4 L7.5,8.5 Z M15.4,16.5 L16.5,15.4 L19.2,18.1 L18.1,19.2 Z M18.1,4.7 L19.2,5.8 L16.5,8.5 L15.4,7.4 Z M7.5,15.4 L8.6,16.5 L5.9,19.2 L4.8,18.1 Z|[color=#FFE89C]M10,11 A2,2 0 1 0 13.5,11 A2,2 0 1 0 10,11 Z";

// =============================================================================
// Modeling, Scene & File Actions
// =============================================================================

/// Smooth / Subdivide mesh: cage around smooth subdivided sphere.
pub const ICON_SMOOTH: &str = "[color=#6490B2]M3.5,3.5 L20.5,3.5 L20.5,20.5 L3.5,20.5 Z M5.0,5.0 L5.0,19.0 L19.0,19.0 L19.0,5.0 Z|[color=#8EC8EC]M12,5.5 A6.5,6.5 0 1 0 12,18.5 A6.5,6.5 0 1 0 12,5.5 Z|[color=#284052]M11.5,5.8 L12.5,5.8 L12.5,18.2 L11.5,18.2 Z M5.8,11.5 L18.2,11.5 L18.2,12.5 L5.8,12.5 Z";

/// Drop to Ground Plane (Y=0): arrow descending onto horizontal green ground plane.
pub const ICON_DROP_GROUND: &str = "[color=#7AB8E0]M10.9,3.5 L13.1,3.5 L13.1,12.5 L16.8,12.5 L12,17.2 L7.2,12.5 L10.9,12.5 Z|[color=#5CB85C]M3.5,18.4 L20.5,18.4 L20.5,20.8 L3.5,20.8 Z";

/// Duplicate Selected: overlapping twin geometry squares.
pub const ICON_DUPLICATE: &str = "[color=#5A88AA]M4,8.5 L14.5,8.5 L14.5,19.5 L4,19.5 Z|[color=#1E2A34]M8.2,3.2 L20.3,3.2 L20.3,15.8 L8.2,15.8 Z|[color=#92C6EA]M9.2,4.2 L19.3,4.2 L19.3,14.8 L9.2,14.8 Z";

/// Delete Selected: crisp crimson cross glyph.
pub const ICON_DELETE: &str = "[color=#D95A5A]M6.8,5.2 L12,10.4 L17.2,5.2 L18.8,6.8 L13.6,12 L18.8,17.2 L17.2,18.8 L12,13.6 L6.8,18.8 L5.2,17.2 L10.4,12 L5.2,6.8 Z";

/// Undo: curved counter-clockwise history arrow.
pub const ICON_UNDO: &str = "[color=#D8DCE0]M4,8.5 L9.8,4.0 L9.8,7.3 L14.5,7.3 A5.8,5.8 0 1 1 14.5,18.9 L8.5,18.9 L8.5,16.7 L14.5,16.7 A3.6,3.6 0 1 0 14.5,9.5 L9.8,9.5 L9.8,12.6 Z";

/// Redo: curved clockwise history arrow.
pub const ICON_REDO: &str = "[color=#D8DCE0]M20,8.5 L14.2,4.0 L14.2,7.3 L9.5,7.3 A5.8,5.8 0 1 0 9.5,18.9 L15.5,18.9 L15.5,16.7 L9.5,16.7 A3.6,3.6 0 1 1 9.5,9.5 L14.2,9.5 L14.2,12.6 Z";

/// New / Reset Scene document icon.
pub const ICON_NEW_SCENE: &str = "[color=#34424E]M4.6,2.2 L14.9,2.2 L19.4,6.7 L19.4,21.8 L4.6,21.8 Z|[color=#CFD6DC]M5.7,3.3 L14.3,3.3 L18.3,7.3 L18.3,20.7 L5.7,20.7 Z|[color=#7FA8C7]M14.3,3.3 L18.3,7.3 L14.3,7.3 Z";

/// Refresh / Reset Accumulation circular arrow.
pub const ICON_RESET: &str = "[color=#7BB4DA]M12,4.5 A7.5,7.5 0 1 0 19.5,12 L17.3,12 A5.3,5.3 0 1 1 12,6.7 L12,9.5 L17.2,5.6 L12,1.8 Z";

/// Snap to Grid magnet + grid ticks.
pub const ICON_SNAP_GRID: &str = "[color=#7A8B99]M3,7.4 L21,7.4 L21,8.6 L3,8.6 Z M3,15.4 L21,15.4 L21,16.6 L3,16.6 Z M7.4,3 L8.6,3 L8.6,21 L7.4,21 Z M15.4,3 L16.6,3 L16.6,21 L15.4,21 Z|[color=#E06C6C]M6.4,14.8 L6.4,10.2 A5.6,5.6 0 0 1 17.6,10.2 L17.6,14.8 L15.2,14.8 L15.2,10.2 A3.2,3.2 0 0 0 8.8,10.2 L8.8,14.8 Z|[color=#E6EDF2]M6.0,14.8 L9.2,14.8 L9.2,17.4 L6.0,17.4 Z M14.8,14.8 L18.0,14.8 L18.0,17.4 L14.8,17.4 Z";

// =============================================================================
// Camera, Viewport Shading & Rendering Icons
// =============================================================================

/// 3D Studio Camera icon.
pub const ICON_CAMERA: &str = "[color=#7FB0D4]M3.5,8 L15,8 L15,17 L3.5,17 Z|[color=#A9D0EC]M15,10.5 L20.5,7.5 L20.5,17.5 L15,14.5 Z|[color=#5A88AA]M5.5,5.2 A2.4,2.4 0 1 0 10.3,5.2 A2.4,2.4 0 1 0 5.5,5.2 Z M10.5,5.2 A2.4,2.4 0 1 0 15.3,5.2 A2.4,2.4 0 1 0 10.5,5.2 Z";

/// Frame Selected (F): target corner brackets around a selected cube.
pub const ICON_FRAME_SELECTED: &str = "[color=#7BB4DA]M3.5,3.5 L8.8,3.5 L8.8,5.3 L5.3,5.3 L5.3,8.8 L3.5,8.8 Z M15.2,3.5 L20.5,3.5 L20.5,8.8 L18.7,8.8 L18.7,5.3 L15.2,5.3 Z M3.5,15.2 L5.3,15.2 L5.3,18.7 L8.8,18.7 L8.8,20.5 L3.5,20.5 Z M18.7,15.2 L20.5,15.2 L20.5,20.5 L15.2,20.5 L15.2,18.7 L18.7,18.7 Z|[color=#E6B84C]M8.8,8.8 L15.2,8.8 L15.2,15.2 L8.8,15.2 Z";

/// Frame All (A): wide viewport frame around multiple nodes.
pub const ICON_FRAME_ALL: &str = "[color=#D4DCE2]M3,3 L8,3 L8,4.8 L4.8,4.8 L4.8,8 L3,8 Z M16,3 L21,3 L21,8 L19.2,8 L19.2,4.8 L16,4.8 Z M3,16 L4.8,16 L4.8,19.2 L8,19.2 L8,21 L3,21 Z M19.2,16 L21,16 L21,21 L16,21 L16,19.2 L19.2,19.2 Z|[color=#6EA6CC]M7.2,8.0 L12.0,8.0 L12.0,12.8 L7.2,12.8 Z|[color=#5CB85C]M12.6,11.4 L17.0,11.4 L17.0,15.8 L12.6,15.8 Z";

/// Viewport Shading 4 (Draft / Wireframe Sphere).
pub const ICON_SHADE_WIRE: &str = "[color=#88BCE0]M3.5,12 A8.5,8.5 0 1 0 20.5,12 A8.5,8.5 0 1 0 3.5,12 Z M5.1,12 A6.9,6.9 0 1 1 18.9,12 A6.9,6.9 0 1 1 5.1,12 Z M4.4,11.3 L19.6,11.3 L19.6,12.7 L4.4,12.7 Z M11.3,4.4 L12.7,4.4 L12.7,19.6 L11.3,19.6 Z";

/// Viewport Shading 5 (Smooth Shaded Solid Sphere).
pub const ICON_SHADE_SOLID: &str = "[color=#2A3540]M3.2,12 A8.8,8.8 0 1 0 20.8,12 A8.8,8.8 0 1 0 3.2,12 Z|[color=#7694AA]M4.2,12 A7.8,7.8 0 1 0 19.8,12 A7.8,7.8 0 1 0 4.2,12 Z|[color=#B0CAE0]M6.8,8.8 A3.8,3.8 0 1 0 13.4,7.2 A3.8,3.8 0 1 0 6.8,8.8 Z";

/// Viewport Shading 6 (PBR Materials & Reflections).
pub const ICON_SHADE_PBR: &str = "[color=#222C36]M3.2,12 A8.8,8.8 0 1 0 20.8,12 A8.8,8.8 0 1 0 3.2,12 Z|[color=#5285A6]M4.2,12 A7.8,7.8 0 1 0 19.8,12 A7.8,7.8 0 1 0 4.2,12 Z|[color=#E6C15A]M12,4.2 A7.8,7.8 0 0 1 19.8,12 L12,12 Z|[color=#EBF4FA]M7.4,8.0 A2.2,2.2 0 1 0 11.0,8.0 A2.2,2.2 0 1 0 7.4,8.0 Z";

/// Viewport Shading 7 (Full Global Illumination & Lights).
pub const ICON_SHADE_GI: &str = "[color=#F5C84C]M4.8,12 A7.2,7.2 0 1 0 19.2,12 A7.2,7.2 0 1 0 4.8,12 Z M11.2,1.6 L12.8,1.6 L12.8,3.8 L11.2,3.8 Z M11.2,20.2 L12.8,20.2 L12.8,22.4 L11.2,22.4 Z M1.6,11.2 L3.8,11.2 L3.8,12.8 L1.6,12.8 Z M20.2,11.2 L22.4,11.2 L22.4,12.8 L20.2,12.8 Z|[color=#FFF4C2]M7.6,9.5 A3.0,3.0 0 1 0 12.6,8.5 A3.0,3.0 0 1 0 7.6,9.5 Z";

/// Classic 3D Render Clapboard (Render Current Frame).
pub const ICON_RENDER_CLAP: &str = "[color=#1E252C]M2.7,4.7 L21.3,4.7 L21.3,20.8 L2.7,20.8 Z|[color=#4E7999]M3.7,9.5 L20.3,9.5 L20.3,19.8 L3.7,19.8 Z|[color=#E0E6EC]M3.7,5.7 L20.3,5.7 L20.3,9.5 L3.7,9.5 Z|[color=#2B3540]M5.5,5.7 L8.5,5.7 L7,9.5 L4,9.5 Z M11,5.7 L14,5.7 L12.5,9.5 L9.5,9.5 Z M16.5,5.7 L19.5,5.7 L18,9.5 L15,9.5 Z";

/// Interactive IPR Render (Clapboard + Golden Lightning Bolt).
pub const ICON_RENDER_IPR: &str = "[color=#4A708E]M3,9 L17.5,9 L17.5,19.5 L3,19.5 Z|[color=#D0D8E0]M3,5.5 L17.5,5.5 L17.5,9 L3,9 Z|[color=#F5C84C]M15,5.8 L10.4,13.5 L14,13.5 L12.2,21.2 L20.2,12 L16,12 Z";

/// Render Settings (Clapboard + Gear Wheel).
pub const ICON_RENDER_SETTINGS: &str = "[color=#5884A6]M3,8.5 L16,8.5 L16,18 L3,18 Z|[color=#D6DCE2]M3,5 L16,5 L16,8.5 L3,8.5 Z|[color=#E6B84C]M13.2,16 A4.0,4.0 0 1 0 21.2,16 A4.0,4.0 0 1 0 13.2,16 Z|[color=#343C44]M15.4,16 A1.8,1.8 0 1 0 19.0,16 A1.8,1.8 0 1 0 15.4,16 Z";

/// Soft Shadows toggle icon.
pub const ICON_SHADOWS: &str = "[color=#22262C]M9.5,16.2 A7.2,2.8 0 1 0 22.0,16.2 A7.2,2.8 0 1 0 9.5,16.2 Z|[color=#8CC0E4]M5.2,10 A5.2,5.2 0 1 0 15.6,10 A5.2,5.2 0 1 0 5.2,10 Z";

/// Reflections / Gloss toggle icon.
pub const ICON_REFLECTIONS: &str = "[color=#6EA6CC]M4,12 A8,8 0 1 0 20,12 A8,8 0 1 0 4,12 Z|[color=#FFFFFF]M6.6,8.6 L10.8,4.4 L12.0,5.6 L7.8,9.8 Z M8.2,13.8 L15.4,6.6 L16.6,7.8 L9.4,15.0 Z";

/// Ambient Occlusion / GI toggle icon.
pub const ICON_AO_GI: &str = "[color=#4E7896]M4,12 A8,8 0 1 0 20,12 A8,8 0 1 0 4,12 Z|[color=#D8EEFF]M7.5,12 A4.5,4.5 0 1 0 16.5,12 A4.5,4.5 0 1 0 7.5,12 Z";

/// Turntable Orbit icon.
pub const ICON_TURNTABLE: &str = "[color=#7BB4DA]M3.2,14.5 A8.8,4.0 0 1 0 20.8,14.5 L18.8,14.5 A6.8,2.5 0 1 1 5.2,14.5 Z M17.5,10.5 L21.8,14.6 L16.6,15.8 Z|[color=#92C6EA]M8.5,6.2 L15.5,6.2 L15.5,13.2 L8.5,13.2 Z";

/// Pause / Hold render icon.
pub const ICON_PAUSE: &str = "[color=#E6B84C]M6.5,4.5 L10.5,4.5 L10.5,19.5 L6.5,19.5 Z M13.5,4.5 L17.5,4.5 L17.5,19.5 L13.5,19.5 Z";

/// Shader Ball icon (Shading & Material Presets).
pub const ICON_SHADER_BALL: &str = "[color=#6A9EC2]M4.5,11.5 A7.5,7.5 0 1 0 19.5,11.5 A7.5,7.5 0 1 0 4.5,11.5 Z|[color=#344D60]M5,18.5 L19,18.5 L17.5,21 L6.5,21 Z|[color=#D2EAFC]M7.5,8 A2.5,2.5 0 1 0 12,7.5 A2.5,2.5 0 1 0 7.5,8 Z";

/// Lighting Rig Sun icon.
pub const ICON_SUN_RIG: &str = "[color=#F2B84B]M7.5,12 A4.5,4.5 0 1 0 16.5,12 A4.5,4.5 0 1 0 7.5,12 Z M11.1,2.2 L12.9,2.2 L12.9,5.8 L11.1,5.8 Z M11.1,18.2 L12.9,18.2 L12.9,21.8 L11.1,21.8 Z M2.2,11.1 L5.8,11.1 L5.8,12.9 L2.2,12.9 Z M18.2,11.1 L21.8,11.1 L21.8,12.9 L18.2,12.9 Z";

/// ProGPU Hardware / Compute Tier Lightning Chip.
pub const ICON_RT_TIER: &str = "[color=#6F54B8]M5,5 L19,5 L19,19 L5,19 Z|[color=#F5D05A]M13,6.5 L8.5,13 L12,13 L10.8,17.8 L16,11 L12.5,11 Z";

/// Resolution Display Monitor icon.
pub const ICON_RESOLUTION: &str = "[color=#76A8CC]M3,4.5 L21,4.5 L21,16.5 L3,16.5 Z|[color=#5285A6]M5,6.5 L19,6.5 L19,14.5 L5,14.5 Z|[color=#C8D0D8]M11,16.5 L13,16.5 L13,19.5 L15.5,19.5 L15.5,20.8 L8.5,20.8 L8.5,19.5 L11,19.5 Z";

/// Color / Tone Mapping Prism icon.
pub const ICON_TONE_MAP: &str = "[color=#D94A4A]M4,12 A8,8 0 0 1 12,4 L12,12 Z|[color=#5CB85C]M12,4 A8,8 0 0 1 20,12 L12,12 Z|[color=#4A8FD9]M20,12 A8,8 0 0 1 4,12 L12,12 Z";

/// Curated 3D Scene Stage icon.
pub const ICON_SCENE_STAGE: &str = "[color=#72A8D0]M12,3 L20.5,7.5 L12,12 L3.5,7.5 Z|[color=#446E8E]M3.5,7.5 L12,12 L12,20.5 L3.5,16 Z|[color=#E6C15A]M12,12 L20.5,7.5 L20.5,16 L12,20.5 Z";

/// UI RT Optical Glass Effect icon.
pub const ICON_UI_RT_FX: &str = "[color=#48A8D4]M3.5,5.5 L15.5,5.5 L15.5,15.5 L3.5,15.5 Z|[color=#C470D8]M8.5,8.5 L20.5,8.5 L20.5,18.5 L8.5,18.5 Z|[color=#FFFFFF]M10,10.2 L15,10.2 L15,11.4 L10,11.4 Z M10,13.2 L18,13.2 L18,14.4 L10,14.4 Z";

// =============================================================================
// Outliner DAG Node Icons (Color-Coded 14x14 Scene Hierarchy Badges)
// =============================================================================

pub const ICON_DAG_WORLD: &str = "[color=#88BCE0]M3.6,12 A8.4,8.4 0 1 0 20.4,12 A8.4,8.4 0 1 0 3.6,12 Z M5.3,12 A6.7,6.7 0 1 1 18.7,12 A6.7,6.7 0 1 1 5.3,12 Z M4.4,11.2 L19.6,11.2 L19.6,12.8 L4.4,12.8 Z M11.2,4.4 L12.8,4.4 L12.8,19.6 L11.2,19.6 Z";
pub const ICON_DAG_CAMERA: &str =
    "[color=#76C48A]M3.5,8 L14.5,8 L14.5,17 L3.5,17 Z M14.5,10.5 L20.5,7.5 L20.5,17.5 L14.5,14.5 Z";
pub const ICON_DAG_GROUP: &str = "[color=#D8B45A]M3,6.5 L10,6.5 L12,9 L21,9 L21,19 L3,19 Z";
pub const ICON_DAG_MESH: &str = "[color=#72B0DC]M12,3.5 L19.5,7.8 L12,12.2 L4.5,7.8 Z|[color=#4A799C]M4.5,7.8 L12,12.2 L12,20.5 L4.5,16.2 Z|[color=#5E95BC]M12,12.2 L19.5,7.8 L19.5,16.2 L12,20.5 Z";
pub const ICON_DAG_SHAPE: &str =
    "[color=#58C4C4]M12,4.2 L20.0,18.8 L4.0,18.8 Z M12,8.0 L7.2,16.8 L16.8,16.8 Z";
pub const ICON_DAG_SHADER: &str = "[color=#C886E0]M5,12 A7,7 0 1 0 19,12 A7,7 0 1 0 5,12 Z|[color=#F4E0FF]M8.5,9 A2,2 0 1 0 11.5,9 A2,2 0 1 0 8.5,9 Z";
pub const ICON_DAG_LIGHT: &str = "[color=#F5C84C]M7.5,12 A4.5,4.5 0 1 0 16.5,12 A4.5,4.5 0 1 0 7.5,12 Z M11.1,2.6 L12.9,2.6 L12.9,6.2 L11.1,6.2 Z M11.1,17.8 L12.9,17.8 L12.9,21.4 L11.1,21.4 Z M2.6,11.1 L6.2,11.1 L6.2,12.9 L2.6,12.9 Z M17.8,11.1 L21.4,11.1 L21.4,12.9 L17.8,12.9 Z";

// =============================================================================
// Left Tool Box Quick Layout Schematics & Status Line Right Panel Icons
// =============================================================================

/// Single Perspective Viewport Layout schematic.
pub const ICON_LAYOUT_SINGLE: &str = "[color=#D0DCE6]M2.8,3.8 L21.2,3.8 L21.2,20.2 L2.8,20.2 Z|[color=#4E7896]M4.2,5.2 L19.8,5.2 L19.8,18.8 L4.2,18.8 Z";

/// Classic 3D Layout schematic (Outliner | Viewport | Channel Box).
pub const ICON_LAYOUT_CLASSIC: &str = "[color=#D0DCE6]M2.8,3.8 L21.2,3.8 L21.2,20.2 L2.8,20.2 Z|[color=#8E9AA4]M4.0,5.0 L7.6,5.0 L7.6,19.0 L4.0,19.0 Z M16.4,5.0 L20.0,5.0 L20.0,19.0 L16.4,19.0 Z|[color=#5285A6]M8.4,5.0 L15.6,5.0 L15.6,19.0 L8.4,19.0 Z";

/// Modeling Layout schematic (Left Toolkit | Main Viewport).
pub const ICON_LAYOUT_MODELING: &str = "[color=#D0DCE6]M2.8,3.8 L21.2,3.8 L21.2,20.2 L2.8,20.2 Z|[color=#5A98C4]M4.0,5.0 L8.8,5.0 L8.8,19.0 L4.0,19.0 Z|[color=#4A7596]M9.6,5.0 L20.0,5.0 L20.0,19.0 L9.6,19.0 Z";

/// Rendering / LookDev Layout schematic (Content Browser | Viewport | Render Settings).
pub const ICON_LAYOUT_LOOKDEV: &str = "[color=#D0DCE6]M2.8,3.8 L21.2,3.8 L21.2,20.2 L2.8,20.2 Z|[color=#5285A6]M4.0,5.0 L14.8,5.0 L14.8,19.0 L4.0,19.0 Z|[color=#E6B84C]M15.6,5.0 L20.0,5.0 L20.0,19.0 L15.6,19.0 Z";

/// UI RT Effects Lab schematic (split dual pane with glowing accent).
pub const ICON_LAYOUT_UIFX: &str = "[color=#D0DCE6]M2.8,3.8 L21.2,3.8 L21.2,20.2 L2.8,20.2 Z|[color=#6E44A8]M4.0,5.0 L20.0,5.0 L20.0,12.6 L4.0,12.6 Z|[color=#4AB4E0]M4.0,13.6 L20.0,13.6 L20.0,19.0 L4.0,19.0 Z";

/// Nanite Virtualized Micropolygon Cluster Mosaic icon (multi-facet pastel hex clusters).
pub const ICON_NANITE_CLUSTER: &str = "[color=#58C4E0]M12,3.0 L18.5,6.8 L12,10.6 L5.5,6.8 Z|[color=#E68A52]M5.2,7.6 L11.5,11.3 L11.5,19.6 L5.2,15.8 Z|[color=#6AD48A]M18.8,7.6 L18.8,15.8 L12.5,19.6 L12.5,11.3 Z|[color=#F2D45C]M12,11.0 L15.4,13.0 L12,15.0 L8.6,13.0 Z";

/// Nanite Hierarchical DAG LOD Tree icon (multi-tier pyramid levels).
pub const ICON_NANITE_LOD: &str = "[color=#66D47A]M10,3.5 L14,3.5 L14,7.0 L10,7.0 Z|[color=#4AB4E0]M6.0,9.5 L10.5,9.5 L10.5,13.0 L6.0,13.0 Z M13.5,9.5 L18.0,9.5 L18.0,13.0 L13.5,13.0 Z|[color=#E89844]M3.2,16.0 L7.2,16.0 L7.2,19.5 L3.2,19.5 Z M10.0,16.0 L14.0,16.0 L14.0,19.5 L10.0,19.5 Z M16.8,16.0 L20.8,16.0 L20.8,19.5 L16.8,19.5 Z";

/// Nanite Freeze Culling Camera icon (ice crystal lock diamond).
pub const ICON_NANITE_FREEZE: &str = "[color=#76D2F5]M12,3.0 L15.5,9.0 L21.0,12.0 L15.5,15.0 L12,21.0 L8.5,15.0 L3.0,12.0 L8.5,9.0 Z|[color=#E8F6FF]M12,8.0 L15.0,12.0 L12,16.0 L9.0,12.0 Z";

/// Nanite Temporal Hi-Z Occlusion Pyramid icon (nested depth planes).
pub const ICON_NANITE_HIZ: &str = "[color=#4E7896]M3.5,4.5 L16.0,4.5 L16.0,14.5 L3.5,14.5 Z|[color=#78B0D4]M6.5,7.5 L18.5,7.5 L18.5,17.0 L6.5,17.0 Z|[color=#D6EAF8]M9.5,10.5 L20.5,10.5 L20.5,19.5 L9.5,19.5 Z";

/// Nanite 100M+ Multi-Instance Scene icon (sculpted temple pillars & spires).
pub const ICON_NANITE_SCENE: &str = "[color=#D8A860]M4.0,17.5 L20.0,17.5 L20.0,20.0 L4.0,20.0 Z|[color=#96C0DE]M5.5,7.5 L8.2,7.5 L8.2,17.0 L5.5,17.0 Z M10.6,4.5 L13.4,4.5 L13.4,17.0 L10.6,17.0 Z M15.8,8.5 L18.5,8.5 L18.5,17.0 L15.8,17.0 Z";

/// Right sidebar toggle: Channel Box icon (rows with axis bars).
pub const ICON_PANEL_CHANNEL: &str = "[color=#D94A4A]M4,6 L7,6 L7,9 L4,9 Z|[color=#5CB85C]M4,10.5 L7,10.5 L7,13.5 L4,13.5 Z|[color=#4A8FD9]M4,15 L7,15 L7,18 L4,18 Z|[color=#D4DCE2]M9,6.7 L20,6.7 L20,8.3 L9,8.3 Z M9,11.2 L20,11.2 L20,12.8 L9,12.8 Z M9,15.7 L20,15.7 L20,17.3 L9,17.3 Z";

/// Right sidebar toggle: Attribute Editor icon (tabs + sliders).
pub const ICON_PANEL_ATTR: &str = "[color=#76A8CC]M3.5,4.5 L10,4.5 L10,7.5 L3.5,7.5 Z|[color=#8E9AA4]M11,4.5 L17,4.5 L17,7.5 L11,7.5 Z|[color=#D4DCE2]M4,10.8 L20,10.8 L20,12.2 L4,12.2 Z M4,15.8 L20,15.8 L20,17.2 L4,17.2 Z|[color=#5285A6]M12,9.5 L15,9.5 L15,13.5 L12,13.5 Z M7,14.5 L10,14.5 L10,18.5 L7,18.5 Z";

/// Left sidebar toggle: Outliner DAG hierarchy icon.
pub const ICON_PANEL_OUTLINER: &str = "[color=#88BCE0]M4,5 L8,5 L8,8 L4,8 Z M10,10.5 L14,10.5 L14,13.5 L10,13.5 Z M10,16 L14,16 L14,19 L10,19 Z|[color=#D4DCE2]M5.3,8 L6.7,8 L6.7,18.2 L10,18.2 L10,16.8 L6.7,16.8 L6.7,12.7 L10,12.7 L10,11.3 L6.7,11.3 Z M15.5,11.3 L20,11.3 L20,12.7 L15.5,12.7 Z M15.5,16.8 L20,16.8 L20,18.2 L15.5,18.2 Z";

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
pub const ICON_T_LOOP: &str = "[color=#7BB4DA]M5.5,8.0 L15.5,8.0 L15.5,5.6 L20.0,9.0 L15.5,12.4 L15.5,10.0 L7.5,10.0 L7.5,12.0 L5.5,12.0 Z M18.5,16.0 L8.5,16.0 L8.5,18.4 L4.0,15.0 L8.5,11.6 L8.5,14.0 L16.5,14.0 L16.5,12.0 L18.5,12.0 Z";

// Wavefront OBJ / MTL Icons (100% filled closed paths; zero stroke=/opacity=)
pub const ICON_OBJ_IMPORT: &str = "[color=#E8C06A]M3,6 L9.5,6 L11.5,8.5 L21,8.5 L21,19 L3,19 Z|[color=#4AC4E8]M12,10.2 L16.2,14.5 L13.4,14.5 L13.4,17.8 L10.6,17.8 L10.6,14.5 L7.8,14.5 Z";
pub const ICON_OBJ_MESH: &str = "[color=#6CC4E8]M12,3 L20.5,7.8 L12,12.6 L3.5,7.8 Z|[color=#3C8AB8]M3.5,7.8 L12,12.6 L12,21 L3.5,16.2 Z|[color=#2A648C]M20.5,7.8 L12,12.6 L12,21 L20.5,16.2 Z|[color=#E6F4FC]M12,4.8 L17.6,7.9 L12,11.0 L6.4,7.9 Z";
pub const ICON_OBJ_WIREFRAME: &str = "[color=#8AD8F8]M12,3 L20.5,7.8 L20.5,16.2 L12,21 L3.5,16.2 L3.5,7.8 Z M12,5.3 L5.6,9.0 L5.6,15.0 L12,18.7 L18.4,15.0 L18.4,9.0 Z|[color=#64B4DE]M11.2,4.4 L12.8,4.4 L12.8,19.6 L11.2,19.6 Z|[color=#64B4DE]M5.0,8.2 L12.4,12.4 L11.6,13.8 L4.2,9.6 Z M19.0,8.2 L19.8,9.6 L12.4,13.8 L11.6,12.4 Z";
pub const ICON_OBJ_CURVES: &str = "[color=#F0A854]M4,18 C4,10 9,5 15,6 C18,6.5 20,9 20,12 L17.6,12 C17.6,10.2 16.4,8.6 14.6,8.3 C10.4,7.6 6.6,11.4 6.4,18 Z|[color=#52D4A8]M3.5,16.5 L7.5,16.5 L7.5,20.5 L3.5,20.5 Z M16.8,10.5 L20.8,10.5 L20.8,14.5 L16.8,14.5 Z M11.0,4.2 L15.0,4.2 L15.0,8.2 L11.0,8.2 Z";
pub const ICON_OBJ_SEND_RT: &str = "[color=#F2B850]M12,3.5 L14.4,9.6 L20.5,12 L14.4,14.4 L12,20.5 L9.6,14.4 L3.5,12 L9.6,9.6 Z|[color=#FFF4CE]M12,8.2 L13.4,10.6 L15.8,12 L13.4,13.4 L12,15.8 L10.6,13.4 L8.2,12 L10.6,10.6 Z";
pub const ICON_OBJ_SEND_NANITE: &str = "[color=#B088F4]M12,3 L19.5,7.5 L12,12 L4.5,7.5 Z|[color=#68C8E8]M4.5,11.5 L12,16 L19.5,11.5 L19.5,14.0 L12,18.5 L4.5,14.0 Z|[color=#64DC9C]M4.5,15.5 L12,20 L19.5,15.5 L19.5,17.8 L12,22.2 L4.5,17.8 Z";

// =============================================================================
// Renderer: Multi-layer SVG Path String -> FerroUI Viewbox(Canvas(Path...))
// =============================================================================

/// Box a layered vector icon string for `RibbonButton::set_icon` / `RibbonToggleButton::set_icon`.
/// `FerroRibbon`'s `RibbonIconPresenter` natively parses `[color=#RRGGBB]M...|...` into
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
                    if k.eq_ignore_ascii_case("color") || k.eq_ignore_ascii_case("fill") {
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
        path.set_fill(Some(br));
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
