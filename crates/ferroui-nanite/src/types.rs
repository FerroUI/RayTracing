//! GPU-aligned data structures, configuration, telemetry, and visualization modes
//! for the `ferroui-nanite` virtualized micropolygon geometry engine.

use bytemuck::{Pod, Zeroable};

/// Maximum triangles per Nanite cluster (matches Unreal Engine 5 Nanite's 128-triangle cluster).
pub const MAX_CLUSTER_TRIS: usize = 128;

/// Maximum unique vertices per Nanite cluster (fits cooperatively in 1 KB of workgroup SRAM).
pub const MAX_CLUSTER_VERTS: usize = 64;

/// Maximum visible clusters queued per frame across SW (327,675) + HW (65,535) paths.
pub const MAX_VISIBLE_CLUSTERS: u32 = 393_216;

/// Maximum instances supported per Nanite scene buffer.
pub const MAX_INSTANCES: u32 = 16_384;

/// Flag bitmask constants for `NaniteFrameUniforms::viewport_flags[3]`.
pub const FLAG_FRUSTUM_CULL: u32 = 1 << 0;
pub const FLAG_HIZ_OCCLUSION: u32 = 1 << 1;
pub const FLAG_CONE_CULL: u32 = 1 << 2;
pub const FLAG_HAS_VALID_HIZ: u32 = 1 << 3;
pub const FLAG_FREEZE_CULLING: u32 = 1 << 4;

/// Selectable Nanite Visualization Modes (matching Unreal Engine 5 Nanite View Modes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum NaniteVisualizationMode {
    /// Full deferred Visibility Buffer Cook-Torrance PBR + triplanar micro-detail + SSAO + contact shadows.
    #[default]
    LitPbr = 0,
    /// Distinct pastel color per 128-triangle cluster (signature Nanite cluster overview).
    Clusters = 1,
    /// Distinct color per individual micropolygon triangle.
    Triangles = 2,
    /// Hierarchical DAG LOD level heatmap (LOD 0 green -> LOD 1 cyan -> LOD 2 yellow -> LOD 3 orange -> LOD 4+ red).
    LodLevel = 3,
    /// Rasterizer path split: Steel-Blue = Software Compute Micropolygon, Amber = Large-Triangle / HW path.
    RasterizerPath = 4,
    /// Per-pixel rasterization overdraw heatmap from atomic overdraw counters.
    Overdraw = 5,
    /// Smooth perspective-correct interpolated world-space normals.
    WorldNormals = 6,
    /// Linearized Reverse-Z depth / Hi-Z buffer view.
    HiZDepth = 7,
    /// Distinct color per virtualized instanced asset.
    Instances = 8,
}

impl NaniteVisualizationMode {
    pub const ALL: [Self; 9] = [
        Self::LitPbr,
        Self::Clusters,
        Self::Triangles,
        Self::LodLevel,
        Self::RasterizerPath,
        Self::Overdraw,
        Self::WorldNormals,
        Self::HiZDepth,
        Self::Instances,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::LitPbr => "Lit PBR",
            Self::Clusters => "Clusters",
            Self::Triangles => "Triangles",
            Self::LodLevel => "LOD Map",
            Self::RasterizerPath => "SW vs HW",
            Self::Overdraw => "Overdraw",
            Self::WorldNormals => "Normals",
            Self::HiZDepth => "Hi-Z Depth",
            Self::Instances => "Instances",
        }
    }

    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Curated multi-million-triangle Nanite showcase scenes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum NanitePresetScene {
    /// 12.8M+ virtualized triangles: Sunlit ancient sculpted colonnade temple & hero torus-knot monolith.
    #[default]
    AncientColumnValley,
    /// 52.4M+ virtualized triangles: Dense towering geometric citadel of 512+ instanced megastructures.
    MegacityCitadel,
    /// 104.8M+ virtualized triangles: 1,024 high-detail sculpted monoliths receding to the horizon (100M+ stress test).
    SculptedGallery100M,
    /// 25.6M+ virtualized triangles: Ridged multifractal canyon cliffs, stratified mesas, and boulders.
    CanyonCliffs,
}

impl NanitePresetScene {
    pub const ALL: [Self; 4] = [
        Self::AncientColumnValley,
        Self::MegacityCitadel,
        Self::SculptedGallery100M,
        Self::CanyonCliffs,
    ];

    pub const fn title(self) -> &'static str {
        match self {
            Self::AncientColumnValley => "12.8M Ruins",
            Self::MegacityCitadel => "52.4M Citadel",
            Self::SculptedGallery100M => "104.8M Gallery",
            Self::CanyonCliffs => "25.6M Canyon",
        }
    }

    pub const fn full_title(self) -> &'static str {
        match self {
            Self::AncientColumnValley => "Nanite Ancient Ruins (12.8M+ Virtual Tris)",
            Self::MegacityCitadel => "Nanite Megacity Citadel (52.4M+ Virtual Tris)",
            Self::SculptedGallery100M => "Nanite 100M+ Sculpted Gallery (104.8M+ Virtual Tris)",
            Self::CanyonCliffs => "Nanite Canyon Cliffs (25.6M+ Virtual Tris)",
        }
    }
}

/// Interactive camera state for the Nanite virtualized geometry viewport.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NaniteCamera {
    pub target: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y_deg: f32,
    pub near: f32,
}

impl Default for NaniteCamera {
    fn default() -> Self {
        Self {
            target: [0.0, 2.2, 0.0],
            yaw: 0.52,
            pitch: 0.24,
            distance: 15.5,
            fov_y_deg: 50.0,
            near: 0.15,
        }
    }
}

impl NaniteCamera {
    pub fn eye_position(&self) -> [f32; 3] {
        let cp = self.pitch.clamp(-1.48, 1.48).cos();
        let sp = self.pitch.clamp(-1.48, 1.48).sin();
        let sy = self.yaw.sin();
        let cy = self.yaw.cos();
        let d = self.distance.clamp(0.8, 220.0);
        [
            self.target[0] + d * cp * sy,
            self.target[1] + d * sp,
            self.target[2] + d * cp * cy,
        ]
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.0065;
        self.pitch = (self.pitch + dy * 0.0055).clamp(-1.42, 1.42);
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        let eye = self.eye_position();
        let fwd = normalize3([
            self.target[0] - eye[0],
            self.target[1] - eye[1],
            self.target[2] - eye[2],
        ]);
        let right = normalize3(cross3(fwd, [0.0, 1.0, 0.0]));
        let up = cross3(right, fwd);
        let speed = self.distance * 0.0018;
        for i in 0..3 {
            self.target[i] += (-right[i] * dx + up[i] * dy) * speed;
        }
    }

    pub fn dolly(&mut self, factor: f32) {
        self.distance = (self.distance * factor).clamp(1.0, 180.0);
    }

    /// Build a Reverse-Z infinite-far perspective `view_proj` matrix (column-major for WGSL),
    /// where `z = near / view_z` maps `near -> 1.0` and `infinity -> 0.0`!
    pub fn view_proj_reverse_z(&self, aspect: f32) -> [[f32; 4]; 4] {
        let eye = self.eye_position();
        let f = normalize3([
            self.target[0] - eye[0],
            self.target[1] - eye[1],
            self.target[2] - eye[2],
        ]);
        let r = normalize3(cross3(f, [0.0, 1.0, 0.0]));
        let u = cross3(r, f);

        let fov_rad = self.fov_y_deg.clamp(15.0, 110.0).to_radians();
        let fy = 1.0 / (0.5 * fov_rad).tan();
        let fx = fy / aspect.max(0.1);
        let near = self.near.max(0.05);

        // View matrix rows: r, u, -f (so view_z = dot(p - eye, f) > 0 in front of camera)
        // Clip:
        //   clip.x = fx * dot(r, p - eye)
        //   clip.y = fy * dot(u, p - eye)
        //   clip.z = near  (Reverse-Z infinite far: ndc.z = near / view_z in [0, 1])
        //   clip.w = dot(f, p - eye) = view_z
        let tx = -dot3(r, eye);
        let ty = -dot3(u, eye);
        let tz = -dot3(f, eye);

        [
            [fx * r[0], fy * u[0], 0.0, f[0]],
            [fx * r[1], fy * u[1], 0.0, f[1]],
            [fx * r[2], fy * u[2], 0.0, f[2]],
            [fx * tx, fy * ty, near, tz],
        ]
    }

    /// Extract 6 normalized inward-pointing frustum planes `(nx, ny, nz, d)` (`dot(n, p) + d >= 0` inside)
    /// for our Reverse-Z infinite-far projection matrix.
    pub fn frustum_planes(&self, aspect: f32) -> [[f32; 4]; 6] {
        let vp = self.view_proj_reverse_z(aspect);
        let row = |r: usize| [vp[0][r], vp[1][r], vp[2][r], vp[3][r]];
        let r0 = row(0);
        let r1 = row(1);
        let r2 = row(2);
        let r3 = row(3);

        let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
        let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
        let norm = |p: [f32; 4]| {
            let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-8);
            [p[0] / len, p[1] / len, p[2] / len, p[3] / len]
        };

        // Reverse-Z infinite-far clip volume: -w <= x <= w, -w <= y <= w, 0 <= z <= w
        [
            norm(add(r3, r0)), // Left:   w + x >= 0
            norm(sub(r3, r0)), // Right:  w - x >= 0
            norm(add(r3, r1)), // Bottom: w + y >= 0
            norm(sub(r3, r1)), // Top:    w - y >= 0
            norm(sub(r3, r2)), // Near:   w - z >= 0  (view_z >= near)
            norm(r2),          // Far:    z >= 0 (always >= 0 for infinite far; keeps w > 0)
        ]
    }
}

/// Runtime render configuration for [`crate::NaniteEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NaniteRenderConfig {
    pub width: u32,
    pub height: u32,
    /// Target maximum screen-space geometric error in pixels (default `1.0` px — sub-pixel micropolygon detail!).
    pub pixel_error_threshold: f32,
    /// Triangle pixel extent above which clusters route to the Large-Triangle / HW rasterizer queue (default `28.0` px).
    pub sw_hw_threshold_px: f32,
    pub vis_mode: NaniteVisualizationMode,
    pub enable_frustum_culling: bool,
    pub enable_hiz_occlusion: bool,
    pub enable_cone_culling: bool,
    /// Signature Nanite debug toggle: freeze the culling & LOD camera while freely orbiting to inspect culled regions!
    pub freeze_culling_camera: bool,
    pub exposure: f32,
    pub sun_elevation_deg: f32,
    pub sun_azimuth_deg: f32,
    pub time: f32,
}

impl Default for NaniteRenderConfig {
    fn default() -> Self {
        Self {
            width: 800,
            height: 500,
            pixel_error_threshold: 1.0,
            sw_hw_threshold_px: 28.0,
            vis_mode: NaniteVisualizationMode::LitPbr,
            enable_frustum_culling: true,
            enable_hiz_occlusion: true,
            enable_cone_culling: true,
            freeze_culling_camera: false,
            exposure: 1.15,
            sun_elevation_deg: 36.0,
            sun_azimuth_deg: 42.0,
            time: 0.0,
        }
    }
}

/// Per-frame telemetry and performance metrics from the Nanite pipeline.
#[derive(Clone, Debug, Default)]
pub struct NaniteTelemetry {
    pub width: u32,
    pub height: u32,
    /// Total full-detail LOD 0 triangles virtualized across all instances in the scene (e.g., 104,857,600).
    pub total_virtual_triangles: u64,
    pub total_instances: u32,
    pub visible_instances: u32,
    pub total_dag_clusters: u32,
    pub candidate_clusters: u32,
    pub visible_sw_clusters: u32,
    pub visible_hw_clusters: u32,
    pub rendered_triangles: u32,
    pub culled_frustum: u32,
    pub culled_hiz: u32,
    pub culled_backface: u32,
    pub culled_lod: u32,
    pub render_ms: f64,
    pub smoothed_fps: f64,
    /// Effective virtualized throughput in Giga-Triangles / second (`total_virtual_triangles / frame_time`).
    pub virtual_gtris_per_sec: f64,
    pub backend_label: String,
    pub adapter_name: String,
}

/// GPU-aligned vertex (32 bytes = 2 × `vec4<f32>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct NaniteVertex {
    /// `[x, y, z, u]`
    pub pos_u: [f32; 4],
    /// `[nx, ny, nz, v]`
    pub norm_v: [f32; 4],
}

/// GPU-aligned Nanite cluster descriptor (96 bytes = 6 × `vec4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct NaniteCluster {
    /// Cluster tight bounding sphere in mesh local space: `[cx, cy, cz, radius]`.
    pub bounds_sphere: [f32; 4],
    /// Monotonic DAG group LOD bounding sphere: `[cx, cy, cz, radius]`.
    pub lod_bounds: [f32; 4],
    /// Parent DAG group LOD bounding sphere (encloses all siblings): `[cx, cy, cz, radius]`.
    pub parent_lod_bounds: [f32; 4],
    /// Normal cone for cluster backface culling: `[axis_x, axis_y, axis_z, cone_cutoff]`.
    pub cone_axis_cutoff: [f32; 4],
    /// `[self_error, parent_error, lod_level as f32, group_id as f32]`.
    /// Note: root clusters use `parent_error = 1e20` so they are always selected if no finer child qualifies.
    pub error_data: [f32; 4],
    /// `[vert_offset, vert_count, tri_offset, tri_count]`.
    /// `tri_offset` indexes into `cluster_indices: array<u32>` where each `u32` packs `i0 | (i1 << 8) | (i2 << 16)`.
    pub mesh_slice: [u32; 4],
}

/// GPU-aligned instanced Nanite mesh descriptor (112 bytes = 7 × `vec4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct NaniteInstance {
    pub model_col0: [f32; 4],
    pub model_col1: [f32; 4],
    pub model_col2: [f32; 4],
    pub model_col3: [f32; 4],
    /// Enclosing world-space bounding sphere: `[cx, cy, cz, radius]`.
    pub world_bounds: [f32; 4],
    /// `[cluster_offset, cluster_count, material_id, instance_id]`.
    pub meta: [u32; 4],
    /// Per-instance albedo tint & roughness override: `[r, g, b, roughness]`.
    pub color_rough: [f32; 4],
}

/// GPU-aligned visible cluster entry emitted by `cs_cull_clusters` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct NaniteVisibleCluster {
    pub instance_idx: u32,
    pub cluster_idx: u32,
    /// `0` = Software Compute Micropolygon rasterizer, `1` = Large-Triangle / HW rasterizer.
    pub raster_mode: u32,
    pub pad: u32,
}

/// GPU-aligned frame uniforms (384 bytes = 24 × `vec4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct NaniteFrameUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub cull_view_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub frustum_planes: [[f32; 4]; 6],
    /// `[eye_x, eye_y, eye_z, fov_scale_px]`
    pub camera_pos: [f32; 4],
    /// `[cull_eye_x, cull_eye_y, cull_eye_z, pixel_error_threshold]`
    pub cull_camera_pos: [f32; 4],
    /// `[sun_x, sun_y, sun_z, sun_intensity]`
    pub sun_dir_intensity: [f32; 4],
    /// `[width, height, instance_count, flags_bitmask]`
    pub viewport_flags: [u32; 4],
    /// `[vis_mode_u32 as f32, sw_hw_threshold_px, exposure, time]`
    pub render_params: [f32; 4],
    /// `[hiz_width, hiz_height, hiz_mip_count, max_visible_clusters]`
    pub hiz_info: [u32; 4],
}

/// GPU-aligned atomic counters & telemetry buffer (64 bytes = 16 × `u32`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct NaniteGpuCounters {
    pub visible_instances: u32,
    pub candidate_clusters: u32,
    pub visible_sw_clusters: u32,
    pub visible_hw_clusters: u32,
    pub culled_frustum: u32,
    pub culled_hiz: u32,
    pub culled_backface: u32,
    pub culled_lod: u32,
    pub rendered_sw_tris: u32,
    pub rendered_hw_tris: u32,
    pub pad0: u32,
    pub pad1: u32,
    pub pad2: u32,
    pub pad3: u32,
    pub pad4: u32,
    pub pad5: u32,
}

/// GPU `DispatchIndirectArgs` (16 bytes, padded for storage alignment).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct DispatchIndirectArgs {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub pad: u32,
}

// =============================================================================
// Lightweight 3D Vector Math Helpers
// =============================================================================

#[inline]
pub fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

#[inline]
pub fn normalize3(a: [f32; 3]) -> [f32; 3] {
    let l = len3(a);
    if l > 1e-8 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Build an affine 4×4 TRS matrix (column-major) and its maximum uniform scale factor.
pub fn trs_matrix(
    translation: [f32; 3],
    rot_y_rad: f32,
    rot_x_rad: f32,
    scale: [f32; 3],
) -> ([[f32; 4]; 4], f32) {
    let (sy, cy) = rot_y_rad.sin_cos();
    let (sx, cx) = rot_x_rad.sin_cos();

    // R = Ry * Rx
    let c0 = [cy * scale[0], 0.0, -sy * scale[0], 0.0];
    let c1 = [sy * sx * scale[1], cx * scale[1], cy * sx * scale[1], 0.0];
    let c2 = [sy * cx * scale[2], -sx * scale[2], cy * cx * scale[2], 0.0];
    let c3 = [translation[0], translation[1], translation[2], 1.0];

    let max_scale = scale[0].abs().max(scale[1].abs()).max(scale[2].abs());
    ([c0, c1, c2, c3], max_scale)
}

/// Transform a 3D point by a column-major 4×4 matrix.
#[inline]
pub fn mul_mat4_point(m: &[[f32; 4]; 4], p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0],
        m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1],
        m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2],
    ]
}

/// Transform a 4D vector by a column-major 4×4 matrix.
#[inline]
pub fn mul_mat4_vec4(m: &[[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2] + m[3][0] * v[3],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2] + m[3][1] * v[3],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2] + m[3][2] * v[3],
        m[0][3] * v[0] + m[1][3] * v[1] + m[2][3] * v[2] + m[3][3] * v[3],
    ]
}

/// Compute a tight enclosing sphere for a set of bounding spheres.
pub fn merge_bounding_spheres(spheres: &[[f32; 4]]) -> [f32; 4] {
    if spheres.is_empty() {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for s in spheres {
        let r = s[3].max(0.0);
        for i in 0..3 {
            min_p[i] = min_p[i].min(s[i] - r);
            max_p[i] = max_p[i].max(s[i] + r);
        }
    }
    let center = [
        0.5 * (min_p[0] + max_p[0]),
        0.5 * (min_p[1] + max_p[1]),
        0.5 * (min_p[2] + max_p[2]),
    ];
    let mut radius = 0.0_f32;
    for s in spheres {
        let d = len3(sub3([s[0], s[1], s[2]], center)) + s[3].max(0.0);
        radius = radius.max(d);
    }
    [center[0], center[1], center[2], radius]
}
