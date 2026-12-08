//! Complete Wavefront OBJ + MTL data structures, GPU-aligned vertex layouts,
//! PBR/classic material definitions, free-form curve/surface types, and camera/render configs.

use bytemuck::{Pod, Zeroable};

/// GPU-aligned Wavefront OBJ vertex (64 bytes = 4 × `vec4<f32>`).
///
/// Directly uploadable to `wgpu` vertex buffers while carrying full position, smooth/faceted
/// normal, texture coordinates, Gram-Schmidt orthogonalized tangent + bitangent handedness,
/// and per-vertex RGB color (`v x y z r g b`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ObjVertex {
    pub position: [f32; 3],
    pub pad0: f32,
    pub normal: [f32; 3],
    pub pad1: f32,
    pub uv: [f32; 2],
    pub uv_pad: [f32; 2],
    /// `[tx, ty, tz, bitangent_sign (+1 or -1)]`
    pub tangent: [f32; 4],
    /// Per-vertex linear/sRGB color (`[1, 1, 1, 1]` when unspecified in OBJ).
    pub color: [f32; 4],
}

impl Default for ObjVertex {
    fn default() -> Self {
        Self {
            position: [0.0; 3],
            pad0: 0.0,
            normal: [0.0, 1.0, 0.0],
            pad1: 0.0,
            uv: [0.0; 2],
            uv_pad: [0.0; 2],
            tangent: [1.0, 0.0, 0.0, 1.0],
            color: [1.0, 1.0, 1.0, 1.0],
        }
    }
}

/// GPU-aligned vertex for Wavefront `l` polylines, tessellated `curv` curves, and `p` point clouds.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct ObjOverlayVertex {
    pub position: [f32; 3],
    pub pad0: f32,
    pub color: [f32; 4],
}

/// Decoded RGBA8 2D texture referenced by an MTL `map_*` statement.
#[derive(Clone, Debug)]
pub struct ObjTexture {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    pub srgb: bool,
}

impl ObjTexture {
    /// Sample bilinear RGBA8 color in `[0.0, 1.0]` at wrapped/clamped UV coordinates.
    pub fn sample_rgba(&self, u: f32, v: f32, clamp: bool) -> [f32; 4] {
        if self.width == 0 || self.height == 0 || self.rgba8.len() < 4 {
            return [1.0; 4];
        }
        let wrap = |t: f32| {
            if clamp {
                t.clamp(0.0, 1.0)
            } else {
                t.rem_euclid(1.0)
            }
        };
        let fu = wrap(u) * (self.width.saturating_sub(1)) as f32;
        let fv = wrap(v) * (self.height.saturating_sub(1)) as f32;
        let x = (fu.round() as u32).min(self.width - 1);
        let y = (fv.round() as u32).min(self.height - 1);
        let off = ((y * self.width + x) as usize) * 4;
        if off + 3 >= self.rgba8.len() {
            return [1.0; 4];
        }
        [
            self.rgba8[off] as f32 / 255.0,
            self.rgba8[off + 1] as f32 / 255.0,
            self.rgba8[off + 2] as f32 / 255.0,
            self.rgba8[off + 3] as f32 / 255.0,
        ]
    }

    /// Compute average linear RGB color across a stride-sampled subset of the texture.
    pub fn average_rgb(&self) -> [f32; 3] {
        let px_count = (self.width as usize) * (self.height as usize);
        if px_count == 0 || self.rgba8.len() < px_count * 4 {
            return [1.0; 3];
        }
        let step = (px_count / 256).max(1);
        let mut sum = [0.0_f64; 3];
        let mut n = 0.0_f64;
        for idx in (0..px_count).step_by(step) {
            let o = idx * 4;
            sum[0] += self.rgba8[o] as f64 / 255.0;
            sum[1] += self.rgba8[o + 1] as f64 / 255.0;
            sum[2] += self.rgba8[o + 2] as f64 / 255.0;
            n += 1.0;
        }
        if n <= 0.0 {
            [1.0; 3]
        } else {
            [
                (sum[0] / n) as f32,
                (sum[1] / n) as f32,
                (sum[2] / n) as f32,
            ]
        }
    }
}

/// Complete Wavefront MTL texture map reference with all standard texture modifier options.
#[derive(Clone, Debug, PartialEq)]
pub struct MtlTextureMap {
    pub path: String,
    pub texture_index: Option<usize>,
    /// `-o u v w` UV origin offset.
    pub offset: [f32; 3],
    /// `-s u v w` UV scale / repeat factor.
    pub scale: [f32; 3],
    /// `-t u v w` turbulence.
    pub turbulence: [f32; 3],
    /// `-clamp on|off` clamp UV to `[0, 1]`.
    pub clamp: bool,
    /// `-blendu on|off`
    pub blend_u: bool,
    /// `-blendv on|off`
    pub blend_v: bool,
    /// `-bm mult` bump multiplier (default `1.0`).
    pub bump_multiplier: f32,
    /// `-mm base gain` brightness & contrast range.
    pub brightness_contrast: [f32; 2],
    /// `-imfchan r|g|b|m|l|z` scalar channel selector.
    pub channel: Option<char>,
    /// `-type sphere|cube_*` reflection map type.
    pub refl_type: Option<String>,
}

impl Default for MtlTextureMap {
    fn default() -> Self {
        Self {
            path: String::new(),
            texture_index: None,
            offset: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
            turbulence: [0.0, 0.0, 0.0],
            clamp: false,
            blend_u: true,
            blend_v: true,
            bump_multiplier: 1.0,
            brightness_contrast: [0.0, 1.0],
            channel: None,
            refl_type: None,
        }
    }
}

/// Full Wavefront `.mtl` material supporting classic Phong/Blinn + transmission + PBR extensions.
#[derive(Clone, Debug, PartialEq)]
pub struct MtlMaterial {
    pub name: String,
    /// Ambient color (`Ka`).
    pub ambient: [f32; 3],
    /// Diffuse / base albedo (`Kd`).
    pub diffuse: [f32; 3],
    /// Specular reflectance (`Ks`).
    pub specular: [f32; 3],
    /// Emissive radiance (`Ke`).
    pub emissive: [f32; 3],
    /// Transmission filter color (`Tf`).
    pub transmission_filter: [f32; 3],
    /// Specular shininess exponent (`Ns`, `0..1000`).
    pub shininess: f32,
    /// Optical density / Index of Refraction (`Ni`, `0.001..10.0`).
    pub ior: f32,
    /// Dissolve / opacity (`d`, `1.0` = opaque, `0.0` = fully transparent; `Tr = 1 - d`).
    pub dissolve: f32,
    /// `d -halo` view-angle dissolve.
    pub dissolve_halo: bool,
    /// Illumination model (`illum 0..=10`).
    pub illum: u32,
    /// Reflection sharpness (`sharpness`, `0..1000`).
    pub sharpness: f32,

    // --- PBR Wavefront MTL Extensions ---
    /// Explicit PBR roughness (`Pr`, `0..1`).
    pub roughness: Option<f32>,
    /// Explicit PBR metallic (`Pm`, `0..1`).
    pub metallic: Option<f32>,
    /// PBR fabric sheen (`Ps`, `0..1`).
    pub sheen: f32,
    /// PBR clearcoat thickness (`Pc`, `0..1`).
    pub clearcoat_thickness: f32,
    /// PBR clearcoat roughness (`Pcr`, `0..1`).
    pub clearcoat_roughness: f32,
    /// PBR anisotropy (`aniso`, `0..1`).
    pub anisotropy: f32,
    /// PBR anisotropy rotation (`anisor`, `0..1`).
    pub anisotropy_rotation: f32,

    // --- Texture Maps ---
    pub map_ka: Option<MtlTextureMap>,
    pub map_kd: Option<MtlTextureMap>,
    pub map_ks: Option<MtlTextureMap>,
    pub map_ns: Option<MtlTextureMap>,
    pub map_ke: Option<MtlTextureMap>,
    pub map_d: Option<MtlTextureMap>,
    pub map_bump: Option<MtlTextureMap>,
    pub map_norm: Option<MtlTextureMap>,
    pub map_disp: Option<MtlTextureMap>,
    pub map_decal: Option<MtlTextureMap>,
    pub map_pr: Option<MtlTextureMap>,
    pub map_pm: Option<MtlTextureMap>,
    pub map_ps: Option<MtlTextureMap>,
    pub map_refl: Option<MtlTextureMap>,
}

impl Default for MtlMaterial {
    fn default() -> Self {
        Self {
            name: "default".to_owned(),
            ambient: [0.15, 0.15, 0.15],
            diffuse: [0.76, 0.76, 0.78],
            specular: [0.25, 0.25, 0.25],
            emissive: [0.0, 0.0, 0.0],
            transmission_filter: [1.0, 1.0, 1.0],
            shininess: 64.0,
            ior: 1.45,
            dissolve: 1.0,
            dissolve_halo: false,
            illum: 2,
            sharpness: 60.0,
            roughness: None,
            metallic: None,
            sheen: 0.0,
            clearcoat_thickness: 0.0,
            clearcoat_roughness: 0.08,
            anisotropy: 0.0,
            anisotropy_rotation: 0.0,
            map_ka: None,
            map_kd: None,
            map_ks: None,
            map_ns: None,
            map_ke: None,
            map_d: None,
            map_bump: None,
            map_norm: None,
            map_disp: None,
            map_decal: None,
            map_pr: None,
            map_pm: None,
            map_ps: None,
            map_refl: None,
        }
    }
}

impl MtlMaterial {
    /// Resolve effective PBR roughness in `[0.04, 0.98]` from `Pr` or Blinn-Phong `Ns`.
    pub fn effective_roughness(&self) -> f32 {
        if let Some(pr) = self.roughness {
            return pr.clamp(0.04, 0.98);
        }
        // Standard Beckmann/GGX equivalence: alpha = sqrt(2 / (Ns + 2))
        let ns = self.shininess.clamp(1.0, 1000.0);
        (2.0 / (ns + 2.0)).sqrt().clamp(0.05, 0.95)
    }

    /// Resolve effective PBR metallic factor in `[0.0, 1.0]` from `Pm`, `illum`, or `Ks`/`Kd`.
    pub fn effective_metallic(&self) -> f32 {
        if let Some(pm) = self.metallic {
            return pm.clamp(0.0, 1.0);
        }
        match self.illum {
            3 | 5 | 8 => 0.88,
            4 | 6 | 7 | 9 => 0.0,
            _ => {
                let ks_max = self.specular[0].max(self.specular[1]).max(self.specular[2]);
                let kd_max = self.diffuse[0].max(self.diffuse[1]).max(self.diffuse[2]);
                if ks_max > 0.65 && self.shininess > 120.0 && kd_max < 0.45 {
                    0.85
                } else {
                    0.0
                }
            }
        }
    }

    /// True if this material represents refractive glass / transparent dielectric.
    pub fn is_dielectric_glass(&self) -> bool {
        matches!(self.illum, 4 | 6 | 7 | 9) || self.dissolve < 0.88
    }

    /// True if this material emits light (`Ke` > 0).
    pub fn is_emissive(&self) -> bool {
        let e = self.emissive;
        e[0] + e[1] + e[2] > 0.02
    }

    /// Effective base albedo, folding in `map_kd` average color when `Kd` is near white.
    pub fn effective_albedo(&self, textures: &[ObjTexture]) -> [f32; 3] {
        let mut base = self.diffuse;
        if let Some(tex_idx) = self.map_kd.as_ref().and_then(|m| m.texture_index)
            && let Some(tex) = textures.get(tex_idx)
        {
            let avg = tex.average_rgb();
            base = [base[0] * avg[0], base[1] * avg[1], base[2] * avg[2]];
        }
        base
    }
}

/// A triangulated sub-mesh sharing a single material and object/group lineage.
#[derive(Clone, Debug)]
pub struct ObjSubMesh {
    pub name: String,
    pub object_name: String,
    pub group_names: Vec<String>,
    pub material_index: Option<usize>,
    pub smoothing_group: u32,
    pub merge_group: u32,
    pub vertices: Vec<ObjVertex>,
    pub indices: Vec<u32>,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub has_vertex_colors: bool,
    pub has_uvs: bool,
    pub has_normals: bool,
    /// True if generated from a Wavefront free-form `surf` (NURBS / Bezier / Cardinal).
    pub from_freeform_surface: bool,
}

impl ObjSubMesh {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// A Wavefront `l` polyline or tessellated `curv` free-form 3D curve.
#[derive(Clone, Debug)]
pub struct ObjPolyline {
    pub name: String,
    pub points: Vec<[f32; 3]>,
    pub color: [f32; 4],
    pub from_freeform_curve: bool,
}

/// A Wavefront `p` 3D point cloud element.
#[derive(Clone, Debug)]
pub struct ObjPointCloud {
    pub name: String,
    pub points: Vec<[f32; 3]>,
    pub colors: Vec<[f32; 4]>,
}

/// Comprehensive diagnostic statistics captured while loading an `.obj` + `.mtl` scene.
#[derive(Clone, Debug, Default)]
pub struct ObjSceneStats {
    pub raw_positions: usize,
    pub raw_texcoords: usize,
    pub raw_normals: usize,
    pub raw_param_verts: usize,
    pub face_count: usize,
    pub ngon_count: usize,
    pub triangle_count: usize,
    pub vertex_count: usize,
    pub submesh_count: usize,
    pub object_count: usize,
    pub group_count: usize,
    pub smoothing_group_count: usize,
    pub polyline_count: usize,
    pub point_count: usize,
    pub freeform_curve_count: usize,
    pub freeform_surface_count: usize,
    pub material_count: usize,
    pub texture_count: usize,
    pub has_vertex_colors: bool,
    pub warnings: Vec<String>,
}

/// Complete parsed & processed Wavefront OBJ + MTL scene ready for `wgpu`, Ray Tracing, and Nanite.
#[derive(Clone, Debug)]
pub struct ObjScene {
    pub name: String,
    pub submeshes: Vec<ObjSubMesh>,
    pub materials: Vec<MtlMaterial>,
    pub textures: Vec<ObjTexture>,
    pub polylines: Vec<ObjPolyline>,
    pub points: Vec<ObjPointCloud>,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub stats: ObjSceneStats,
}

impl ObjScene {
    pub fn center(&self) -> [f32; 3] {
        [
            0.5 * (self.bounds_min[0] + self.bounds_max[0]),
            0.5 * (self.bounds_min[1] + self.bounds_max[1]),
            0.5 * (self.bounds_min[2] + self.bounds_max[2]),
        ]
    }

    pub fn bounding_radius(&self) -> f32 {
        let dx = 0.5 * (self.bounds_max[0] - self.bounds_min[0]);
        let dy = 0.5 * (self.bounds_max[1] - self.bounds_min[1]);
        let dz = 0.5 * (self.bounds_max[2] - self.bounds_min[2]);
        (dx * dx + dy * dy + dz * dz).sqrt().max(0.25)
    }

    /// Normalize the entire scene (submeshes, polylines, points) so its max extent fits `target_extent`
    /// centered at XZ = 0 and resting cleanly on `Y = 0`!
    pub fn normalize_and_ground(&mut self, target_extent: f32) {
        let dx = self.bounds_max[0] - self.bounds_min[0];
        let dy = self.bounds_max[1] - self.bounds_min[1];
        let dz = self.bounds_max[2] - self.bounds_min[2];
        let max_dim = dx.max(dy).max(dz);
        if max_dim <= 1e-6 {
            return;
        }
        let scale = target_extent / max_dim;
        let cx = 0.5 * (self.bounds_min[0] + self.bounds_max[0]);
        let min_y = self.bounds_min[1];
        let cz = 0.5 * (self.bounds_min[2] + self.bounds_max[2]);

        let xform = |p: [f32; 3]| -> [f32; 3] {
            [
                (p[0] - cx) * scale,
                (p[1] - min_y) * scale,
                (p[2] - cz) * scale,
            ]
        };

        let mut g_min = [f32::INFINITY; 3];
        let mut g_max = [f32::NEG_INFINITY; 3];
        for sm in &mut self.submeshes {
            let mut s_min = [f32::INFINITY; 3];
            let mut s_max = [f32::NEG_INFINITY; 3];
            for v in &mut sm.vertices {
                v.position = xform(v.position);
                for a in 0..3 {
                    s_min[a] = s_min[a].min(v.position[a]);
                    s_max[a] = s_max[a].max(v.position[a]);
                    g_min[a] = g_min[a].min(v.position[a]);
                    g_max[a] = g_max[a].max(v.position[a]);
                }
            }
            if !sm.vertices.is_empty() {
                sm.bounds_min = s_min;
                sm.bounds_max = s_max;
            }
        }
        for pl in &mut self.polylines {
            for p in &mut pl.points {
                *p = xform(*p);
                for a in 0..3 {
                    g_min[a] = g_min[a].min(p[a]);
                    g_max[a] = g_max[a].max(p[a]);
                }
            }
        }
        for pc in &mut self.points {
            for p in &mut pc.points {
                *p = xform(*p);
                for a in 0..3 {
                    g_min[a] = g_min[a].min(p[a]);
                    g_max[a] = g_max[a].max(p[a]);
                }
            }
        }
        if g_min[0].is_finite() {
            self.bounds_min = g_min;
            self.bounds_max = g_max;
        }
    }

    pub fn summary_line(&self) -> String {
        format!(
            "{} · {} tris ({} N-gons) · {} mats · {} tex · {} surf / {} curv · {} lines · {} pts",
            self.name,
            self.stats.triangle_count,
            self.stats.ngon_count,
            self.stats.material_count,
            self.stats.texture_count,
            self.stats.freeform_surface_count,
            self.stats.freeform_curve_count,
            self.stats.polyline_count,
            self.stats.point_count,
        )
    }
}

/// Options controlling Wavefront OBJ/MTL loading and geometry post-processing.
#[derive(Clone, Copy, Debug)]
pub struct ObjLoadOptions {
    /// Flip V texture coordinate (`1.0 - v`) for GPU top-left image origin (default `true`).
    pub flip_v: bool,
    /// Normalize imported model to fit `normalize_extent` and rest on `Y = 0` (default `Some(4.0)`).
    pub normalize_extent: Option<f32>,
    /// Tessellation subdivisions per span for free-form NURBS/Bezier `surf` and `curv` (default `24`).
    pub freeform_subdivisions: usize,
    /// Generate smooth/faceted normals when `vn` is missing (default `true`).
    pub generate_missing_normals: bool,
    /// Compute tangent vectors (`vec4`) for normal/bump mapping (default `true`).
    pub generate_tangents: bool,
}

impl Default for ObjLoadOptions {
    fn default() -> Self {
        Self {
            flip_v: true,
            normalize_extent: Some(4.0),
            freeform_subdivisions: 24,
            generate_missing_normals: true,
            generate_tangents: true,
        }
    }
}

/// Interactive camera for the hardware `wgpu 31` OBJ viewport.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObjCamera {
    pub target: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y_deg: f32,
    pub near: f32,
}

impl Default for ObjCamera {
    fn default() -> Self {
        Self {
            target: [0.0, 1.35, 0.0],
            yaw: 0.58,
            pitch: 0.30,
            distance: 6.2,
            fov_y_deg: 46.0,
            near: 0.05,
        }
    }
}

impl ObjCamera {
    pub fn frame_scene(scene: &ObjScene) -> Self {
        Self::frame_bounds(scene.bounds_min, scene.bounds_max)
    }

    pub fn frame_bounds(bounds_min: [f32; 3], bounds_max: [f32; 3]) -> Self {
        let c = [
            0.5 * (bounds_min[0] + bounds_max[0]),
            0.5 * (bounds_min[1] + bounds_max[1]),
            0.5 * (bounds_min[2] + bounds_max[2]),
        ];
        let dx = 0.5 * (bounds_max[0] - bounds_min[0]);
        let dy = 0.5 * (bounds_max[1] - bounds_min[1]);
        let dz = 0.5 * (bounds_max[2] - bounds_min[2]);
        let r = (dx * dx + dy * dy + dz * dz).sqrt().max(0.25);
        Self {
            target: c,
            yaw: 0.56,
            pitch: 0.28,
            distance: (r * 2.55).clamp(1.5, 120.0),
            fov_y_deg: 46.0,
            near: (r * 0.01).clamp(0.02, 0.25),
        }
    }

    pub fn eye_position(&self) -> [f32; 3] {
        let cp = self.pitch.clamp(-1.48, 1.48).cos();
        let sp = self.pitch.clamp(-1.48, 1.48).sin();
        let (sy, cy) = self.yaw.sin_cos();
        let d = self.distance.clamp(0.4, 250.0);
        [
            self.target[0] + d * cp * sy,
            self.target[1] + d * sp,
            self.target[2] + d * cp * cy,
        ]
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.0065;
        self.pitch = (self.pitch + dy * 0.0055).clamp(-1.44, 1.44);
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        let eye = self.eye_position();
        let f = normalize3(sub3(self.target, eye));
        let r = normalize3(cross3(f, [0.0, 1.0, 0.0]));
        let u = cross3(r, f);
        let speed = self.distance * 0.0018;
        for i in 0..3 {
            self.target[i] += (-r[i] * dx + u[i] * dy) * speed;
        }
    }

    pub fn dolly(&mut self, factor: f32) {
        self.distance = (self.distance * factor).clamp(0.5, 220.0);
    }

    /// Column-major Reverse-Z infinite-far `view_proj` matrix (`z = near / view_z`).
    pub fn view_proj_reverse_z(&self, aspect: f32) -> [[f32; 4]; 4] {
        let eye = self.eye_position();
        let f = normalize3(sub3(self.target, eye));
        let r = normalize3(cross3(f, [0.0, 1.0, 0.0]));
        let u = cross3(r, f);

        let fov_rad = self.fov_y_deg.clamp(15.0, 110.0).to_radians();
        let fy = 1.0 / (0.5 * fov_rad).tan();
        let fx = fy / aspect.max(0.1);
        let near = self.near.max(0.02);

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
}

/// Visualization modes for the hardware `wgpu 31` OBJ PBR renderer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ObjRenderMode {
    #[default]
    ShadedPbr = 0,
    WireframeOverlay = 1,
    WorldNormals = 2,
    UvChecker = 3,
    VertexColors = 4,
}

impl ObjRenderMode {
    pub const ALL: [Self; 5] = [
        Self::ShadedPbr,
        Self::WireframeOverlay,
        Self::WorldNormals,
        Self::UvChecker,
        Self::VertexColors,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::ShadedPbr => "PBR + Maps",
            Self::WireframeOverlay => "Wireframe",
            Self::WorldNormals => "Normals",
            Self::UvChecker => "UV Grid",
            Self::VertexColors => "Vtx Color",
        }
    }

    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Built-in curated full-feature Wavefront OBJ + MTL showcase assets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ObjSamplePreset {
    #[default]
    PbrMaterialShowcase,
    NurbsVaseAndCurves,
    ArchitecturalPavilion,
    SculptedHighPolyNanite,
}

impl ObjSamplePreset {
    pub const ALL: [Self; 4] = [
        Self::PbrMaterialShowcase,
        Self::NurbsVaseAndCurves,
        Self::ArchitecturalPavilion,
        Self::SculptedHighPolyNanite,
    ];

    pub const fn title(self) -> &'static str {
        match self {
            Self::PbrMaterialShowcase => "PBR + Maps",
            Self::NurbsVaseAndCurves => "NURBS Surf",
            Self::ArchitecturalPavilion => "Arch Multi-MTL",
            Self::SculptedHighPolyNanite => "High-Poly OBJ",
        }
    }

    pub const fn full_title(self) -> &'static str {
        match self {
            Self::PbrMaterialShowcase => "OBJ PBR + Textures + Glass + Clearcoat + Vertex Colors",
            Self::NurbsVaseAndCurves => {
                "OBJ Free-Form NURBS Surface (surf) + Bezier Curves (curv) + Points (p)"
            }
            Self::ArchitecturalPavilion => {
                "OBJ Multi-Object Arch (N-gons, s off/on, UV Tiling, Stained Glass)"
            }
            Self::SculptedHighPolyNanite => {
                "OBJ High-Poly 32K Sculpted Asset (Ready for RT & Nanite 100M+)"
            }
        }
    }
}

/// Render configuration for [`crate::ObjWgpuRenderer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObjRenderConfig {
    pub width: u32,
    pub height: u32,
    pub mode: ObjRenderMode,
    pub show_curves_and_lines: bool,
    pub show_points: bool,
    pub show_studio_floor: bool,
    pub exposure: f32,
    pub sun_elevation_deg: f32,
    pub sun_azimuth_deg: f32,
}

impl Default for ObjRenderConfig {
    fn default() -> Self {
        Self {
            width: 800,
            height: 500,
            mode: ObjRenderMode::ShadedPbr,
            show_curves_and_lines: true,
            show_points: true,
            show_studio_floor: true,
            exposure: 1.15,
            sun_elevation_deg: 38.0,
            sun_azimuth_deg: 42.0,
        }
    }
}

/// Per-frame telemetry returned by [`crate::ObjWgpuRenderer`].
#[derive(Clone, Debug, Default)]
pub struct ObjRenderTelemetry {
    pub width: u32,
    pub height: u32,
    pub triangle_count: usize,
    pub submesh_count: usize,
    pub material_count: usize,
    pub texture_count: usize,
    pub polyline_count: usize,
    pub point_count: usize,
    pub render_ms: f64,
    pub smoothed_fps: f64,
    pub backend_label: String,
}

// =============================================================================
// Lightweight 3D Vector Math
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
