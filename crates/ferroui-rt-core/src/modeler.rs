//! Industry-standard parametric 3D modeling primitives, TRS transforms, and procedural
//! mesh modifiers (midpoint subdivision, twist, taper, extrusion height, smooth/flat normals).

use progpu::ray_tracing::RayTracingMesh;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// Standard 3D viewport manipulation tools (`Q`, `W`, `E`, `R`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TransformTool {
    #[default]
    Select,
    Translate,
    Rotate,
    Scale,
}

impl TransformTool {
    pub const ALL: [Self; 4] = [Self::Select, Self::Translate, Self::Rotate, Self::Scale];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Select => "Select (Q)",
            Self::Translate => "Move (W)",
            Self::Rotate => "Rotate (E)",
            Self::Scale => "Scale (R)",
        }
    }
}

/// Full 3D Translation-Rotation-Scale transform (XYZ Euler degrees).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform3D {
    pub translation: [f32; 3],
    pub rotation_deg: [f32; 3],
    pub scale: [f32; 3],
}

impl Default for Transform3D {
    fn default() -> Self {
        Self {
            translation: [0.0, 0.5, 0.0],
            rotation_deg: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        }
    }
}

impl Transform3D {
    pub const fn from_translation(x: f32, y: f32, z: f32) -> Self {
        Self {
            translation: [x, y, z],
            rotation_deg: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        }
    }

    /// Convert TRS into ProGPU's row-major 3×4 affine matrix `M = T * Rz * Ry * Rx * S`.
    pub fn to_matrix3x4(&self) -> [f32; 12] {
        let (sx, cx) = self.rotation_deg[0].to_radians().sin_cos();
        let (sy, cy) = self.rotation_deg[1].to_radians().sin_cos();
        let (sz, cz) = self.rotation_deg[2].to_radians().sin_cos();

        let scx = self.scale[0].max(0.02);
        let scy = self.scale[1].max(0.02);
        let scz = self.scale[2].max(0.02);

        // R = Rz * Ry * Rx
        let r00 = cz * cy;
        let r01 = cz * sy * sx - sz * cx;
        let r02 = cz * sy * cx + sz * sx;

        let r10 = sz * cy;
        let r11 = sz * sy * sx + cz * cx;
        let r12 = sz * sy * cx - cz * sx;

        let r20 = -sy;
        let r21 = cy * sx;
        let r22 = cy * cx;

        [
            r00 * scx,
            r01 * scy,
            r02 * scz,
            self.translation[0],
            r10 * scx,
            r11 * scy,
            r12 * scz,
            self.translation[1],
            r20 * scx,
            r21 * scy,
            r22 * scz,
            self.translation[2],
        ]
    }

    /// Snap translation coordinates to `step` units (e.g. `0.25`).
    pub fn snap_translation(&mut self, step: f32) {
        if step > 1e-4 {
            for c in &mut self.translation {
                *c = (*c / step).round() * step;
            }
        }
    }
}

/// Industry-standard parametric 3D modeling primitives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PrimitiveSpec {
    Cube {
        width: f32,
        height: f32,
        depth: f32,
    },
    Sphere {
        radius: f32,
        segments: u32,
        rings: u32,
    },
    Cylinder {
        radius: f32,
        height: f32,
        segments: u32,
    },
    Cone {
        radius: f32,
        height: f32,
        segments: u32,
    },
    Torus {
        major_radius: f32,
        minor_radius: f32,
        major_segments: u32,
        minor_segments: u32,
    },
    Plane {
        width: f32,
        depth: f32,
    },
    Prism {
        sides: u32,
        radius: f32,
        height: f32,
    },
    Capsule {
        radius: f32,
        height: f32,
        segments: u32,
    },
    BeveledBlock {
        width: f32,
        height: f32,
        depth: f32,
        bevel: f32,
    },
}

impl PrimitiveSpec {
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::Cube { .. } => "Cube",
            Self::Sphere { .. } => "Sphere",
            Self::Cylinder { .. } => "Cylinder",
            Self::Cone { .. } => "Cone",
            Self::Torus { .. } => "Torus",
            Self::Plane { .. } => "Plane",
            Self::Prism { .. } => "Prism",
            Self::Capsule { .. } => "Capsule",
            Self::BeveledBlock { .. } => "BevelBox",
        }
    }

    pub const fn default_cube() -> Self {
        Self::Cube {
            width: 1.0,
            height: 1.0,
            depth: 1.0,
        }
    }

    pub const fn default_sphere() -> Self {
        Self::Sphere {
            radius: 0.65,
            segments: 28,
            rings: 18,
        }
    }

    pub const fn default_cylinder() -> Self {
        Self::Cylinder {
            radius: 0.5,
            height: 1.3,
            segments: 28,
        }
    }

    pub const fn default_cone() -> Self {
        Self::Cone {
            radius: 0.6,
            height: 1.4,
            segments: 28,
        }
    }

    pub const fn default_torus() -> Self {
        Self::Torus {
            major_radius: 0.65,
            minor_radius: 0.22,
            major_segments: 32,
            minor_segments: 18,
        }
    }

    pub const fn default_plane() -> Self {
        Self::Plane {
            width: 6.0,
            depth: 6.0,
        }
    }

    pub const fn default_prism() -> Self {
        Self::Prism {
            sides: 6,
            radius: 0.55,
            height: 1.4,
        }
    }

    pub const fn default_capsule() -> Self {
        Self::Capsule {
            radius: 0.38,
            height: 0.85,
            segments: 24,
        }
    }

    pub const fn default_beveled_block() -> Self {
        Self::BeveledBlock {
            width: 1.2,
            height: 0.9,
            depth: 1.2,
            bevel: 0.14,
        }
    }
}

/// Non-destructive procedural modifier stack applied to any primitive mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshModifiers {
    /// Number of midpoint triangle subdivision passes (`0..=2`).
    pub subdivisions: u8,
    /// Y-axis twist deformation in degrees (`-360..=360`).
    pub twist_deg: f32,
    /// Top taper factor (`-0.8..=0.8`; `0.0` = none).
    pub taper: f32,
    /// Vertical extrusion multiplier (`0.2..=4.0`; `1.0` = none).
    pub extrude_y: f32,
    /// Smooth averaged vertex normals vs crisp faceted flat normals.
    pub smooth_shading: bool,
}

impl Default for MeshModifiers {
    fn default() -> Self {
        Self {
            subdivisions: 0,
            twist_deg: 0.0,
            taper: 0.0,
            extrude_y: 1.0,
            smooth_shading: true,
        }
    }
}

/// Build a [`RayTracingMesh`] from a [`PrimitiveSpec`] and apply its non-destructive
/// [`MeshModifiers`] stack (extrusion, subdivision, taper, twist, smooth/flat normals).
pub fn build_primitive_mesh(spec: PrimitiveSpec, modifiers: MeshModifiers) -> RayTracingMesh {
    let mesh = match spec {
        PrimitiveSpec::Cube {
            width,
            height,
            depth,
        } => build_box_mesh(width, height, depth, 2),
        PrimitiveSpec::Sphere {
            radius,
            segments,
            rings,
        } => RayTracingMesh::uv_sphere(radius.max(0.05), segments.clamp(8, 48), rings.clamp(6, 32)),
        PrimitiveSpec::Cylinder {
            radius,
            height,
            segments,
        } => build_cylinder_mesh(radius, height, segments.clamp(6, 48), 4),
        PrimitiveSpec::Cone {
            radius,
            height,
            segments,
        } => build_cone_mesh(radius, height, segments.clamp(6, 48)),
        PrimitiveSpec::Torus {
            major_radius,
            minor_radius,
            major_segments,
            minor_segments,
        } => RayTracingMesh::torus(
            major_radius.max(0.1),
            minor_radius.max(0.03),
            major_segments.clamp(12, 48),
            minor_segments.clamp(8, 32),
        ),
        PrimitiveSpec::Plane { width, depth } => build_plane_mesh(width, depth),
        PrimitiveSpec::Prism {
            sides,
            radius,
            height,
        } => build_cylinder_mesh(radius, height, sides.clamp(3, 16), 3),
        PrimitiveSpec::Capsule {
            radius,
            height,
            segments,
        } => build_capsule_mesh(radius, height, segments.clamp(10, 36)),
        PrimitiveSpec::BeveledBlock {
            width,
            height,
            depth,
            bevel,
        } => build_beveled_block_mesh(width, height, depth, bevel),
    };

    apply_mesh_modifiers(mesh, modifiers)
}

/// Apply the non-destructive [`MeshModifiers`] stack (subdivision, vertical extrusion, taper,
/// twist, and flat/smooth shading) to any [`RayTracingMesh`], including imported OBJ submeshes.
pub fn apply_mesh_modifiers(mut mesh: RayTracingMesh, modifiers: MeshModifiers) -> RayTracingMesh {
    // Subdivide before deformation so twist/taper curve cleanly across segments.
    let sub_passes = modifiers.subdivisions.min(2);
    for _ in 0..sub_passes {
        if mesh.triangle_count() <= 4_000 {
            mesh = subdivide_mesh(&mesh);
        }
    }

    let deformed = (modifiers.extrude_y - 1.0).abs() > 1e-4
        || modifiers.taper.abs() > 1e-4
        || modifiers.twist_deg.abs() > 1e-3;

    if deformed {
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for p in &mut mesh.positions {
            p[1] *= modifiers.extrude_y.clamp(0.2, 4.0);
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
        }
        let span_y = (max_y - min_y).max(1e-4);
        let twist_rad = modifiers.twist_deg.clamp(-360.0, 360.0).to_radians();
        let taper = modifiers.taper.clamp(-0.8, 0.8);
        for p in &mut mesh.positions {
            let t = ((p[1] - min_y) / span_y).clamp(0.0, 1.0);
            let taper_scale = (1.0 - taper * t).max(0.12);
            let mut x = p[0] * taper_scale;
            let mut z = p[2] * taper_scale;
            if twist_rad.abs() > 1e-4 {
                let a = (t - 0.5) * twist_rad;
                let (s, c) = a.sin_cos();
                let nx = x * c - z * s;
                let nz = x * s + z * c;
                x = nx;
                z = nz;
            }
            p[0] = x;
            p[2] = z;
        }
    }

    if !modifiers.smooth_shading {
        mesh = make_flat_shaded(&mesh);
    } else if deformed || sub_passes > 0 {
        recompute_smooth_normals(&mut mesh);
    }

    mesh
}

fn build_plane_mesh(width: f32, depth: f32) -> RayTracingMesh {
    let hw = width.max(0.1) * 0.5;
    let hd = depth.max(0.1) * 0.5;
    RayTracingMesh {
        positions: vec![
            [-hw, 0.0, hd],
            [hw, 0.0, hd],
            [hw, 0.0, -hd],
            [-hw, 0.0, -hd],
        ],
        normals: vec![[0.0, 1.0, 0.0]; 4],
        indices: vec![0, 1, 2, 0, 2, 3],
    }
}

fn build_box_mesh(width: f32, height: f32, depth: f32, segs: u32) -> RayTracingMesh {
    let hw = width.max(0.05) * 0.5;
    let hh = height.max(0.05) * 0.5;
    let hd = depth.max(0.05) * 0.5;
    let n = segs.max(1);
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();

    // Six faces defined by (origin, u_axis, v_axis, normal)
    let faces = [
        (
            [-hw, -hh, hd],
            [width, 0.0, 0.0],
            [0.0, height, 0.0],
            [0.0, 0.0, 1.0],
        ),
        (
            [hw, -hh, -hd],
            [-width, 0.0, 0.0],
            [0.0, height, 0.0],
            [0.0, 0.0, -1.0],
        ),
        (
            [hw, -hh, hd],
            [0.0, 0.0, -depth],
            [0.0, height, 0.0],
            [1.0, 0.0, 0.0],
        ),
        (
            [-hw, -hh, -hd],
            [0.0, 0.0, depth],
            [0.0, height, 0.0],
            [-1.0, 0.0, 0.0],
        ),
        (
            [-hw, hh, hd],
            [width, 0.0, 0.0],
            [0.0, 0.0, -depth],
            [0.0, 1.0, 0.0],
        ),
        (
            [-hw, -hh, -hd],
            [width, 0.0, 0.0],
            [0.0, 0.0, depth],
            [0.0, -1.0, 0.0],
        ),
    ];

    for (orig, u_ax, v_ax, norm) in faces {
        let base = positions.len() as u32;
        for j in 0..=n {
            let fv = j as f32 / n as f32;
            for i in 0..=n {
                let fu = i as f32 / n as f32;
                positions.push([
                    orig[0] + u_ax[0] * fu + v_ax[0] * fv,
                    orig[1] + u_ax[1] * fu + v_ax[1] * fv,
                    orig[2] + u_ax[2] * fu + v_ax[2] * fv,
                ]);
                normals.push(norm);
            }
        }
        let stride = n + 1;
        for j in 0..n {
            for i in 0..n {
                let a = base + j * stride + i;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                indices.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }
    }

    RayTracingMesh {
        positions,
        normals,
        indices,
    }
}

fn build_cylinder_mesh(radius: f32, height: f32, segs: u32, rings: u32) -> RayTracingMesh {
    let r = radius.max(0.05);
    let hh = height.max(0.05) * 0.5;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();

    // Side rings
    let side_base = 0u32;
    for ry in 0..=rings {
        let y = -hh + (ry as f32 / rings as f32) * (hh * 2.0);
        for s in 0..=segs {
            let a = (s as f32 / segs as f32) * TAU;
            let (sa, ca) = a.sin_cos();
            positions.push([r * ca, y, r * sa]);
            normals.push([ca, 0.0, sa]);
        }
    }
    let stride = segs + 1;
    for ry in 0..rings {
        for s in 0..segs {
            let a = side_base + ry * stride + s;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }

    // Top cap
    let top_center = positions.len() as u32;
    positions.push([0.0, hh, 0.0]);
    normals.push([0.0, 1.0, 0.0]);
    let top_ring = positions.len() as u32;
    for s in 0..segs {
        let a = (s as f32 / segs as f32) * TAU;
        let (sa, ca) = a.sin_cos();
        positions.push([r * ca, hh, r * sa]);
        normals.push([0.0, 1.0, 0.0]);
    }
    for s in 0..segs {
        let next = (s + 1) % segs;
        indices.extend_from_slice(&[top_center, top_ring + next, top_ring + s]);
    }

    // Bottom cap
    let bot_center = positions.len() as u32;
    positions.push([0.0, -hh, 0.0]);
    normals.push([0.0, -1.0, 0.0]);
    let bot_ring = positions.len() as u32;
    for s in 0..segs {
        let a = (s as f32 / segs as f32) * TAU;
        let (sa, ca) = a.sin_cos();
        positions.push([r * ca, -hh, r * sa]);
        normals.push([0.0, -1.0, 0.0]);
    }
    for s in 0..segs {
        let next = (s + 1) % segs;
        indices.extend_from_slice(&[bot_center, bot_ring + s, bot_ring + next]);
    }

    RayTracingMesh {
        positions,
        normals,
        indices,
    }
}

fn build_cone_mesh(radius: f32, height: f32, segs: u32) -> RayTracingMesh {
    let r = radius.max(0.05);
    let hh = height.max(0.05) * 0.5;
    let slope_len = (r * r + height * height).sqrt().max(1e-5);
    let ny = r / slope_len;
    let nr = height / slope_len;

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();

    for s in 0..segs {
        let a0 = (s as f32 / segs as f32) * TAU;
        let a1 = ((s + 1) as f32 / segs as f32) * TAU;
        let am = 0.5 * (a0 + a1);
        let base = positions.len() as u32;
        positions.push([0.0, hh, 0.0]);
        normals.push([am.cos() * nr, ny, am.sin() * nr]);
        positions.push([r * a0.cos(), -hh, r * a0.sin()]);
        normals.push([a0.cos() * nr, ny, a0.sin() * nr]);
        positions.push([r * a1.cos(), -hh, r * a1.sin()]);
        normals.push([a1.cos() * nr, ny, a1.sin() * nr]);
        indices.extend_from_slice(&[base, base + 2, base + 1]);
    }

    let bot_center = positions.len() as u32;
    positions.push([0.0, -hh, 0.0]);
    normals.push([0.0, -1.0, 0.0]);
    let bot_ring = positions.len() as u32;
    for s in 0..segs {
        let a = (s as f32 / segs as f32) * TAU;
        positions.push([r * a.cos(), -hh, r * a.sin()]);
        normals.push([0.0, -1.0, 0.0]);
    }
    for s in 0..segs {
        let next = (s + 1) % segs;
        indices.extend_from_slice(&[bot_center, bot_ring + s, bot_ring + next]);
    }

    RayTracingMesh {
        positions,
        normals,
        indices,
    }
}

fn build_capsule_mesh(radius: f32, cyl_height: f32, segs: u32) -> RayTracingMesh {
    let r = radius.max(0.05);
    let hh = cyl_height.max(0.05) * 0.5;
    let hemi_rings = 8u32;
    let total_rings = hemi_rings * 2 + 2;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();

    for ring in 0..=total_rings {
        let (y, ring_r, ny) = if ring <= hemi_rings {
            let t = ring as f32 / hemi_rings as f32;
            let phi = -FRAC_PI_2 + t * FRAC_PI_2;
            (-hh + r * phi.sin(), r * phi.cos(), phi.sin())
        } else if ring == hemi_rings + 1 {
            (hh, r, 0.0)
        } else {
            let t = (ring - hemi_rings - 1) as f32 / hemi_rings as f32;
            let phi = t * FRAC_PI_2;
            (hh + r * phi.sin(), r * phi.cos(), phi.sin())
        };
        let n_xz = (1.0 - ny * ny).max(0.0).sqrt();
        for s in 0..=segs {
            let a = (s as f32 / segs as f32) * TAU;
            let (sa, ca) = a.sin_cos();
            positions.push([ring_r * ca, y, ring_r * sa]);
            normals.push([n_xz * ca, ny, n_xz * sa]);
        }
    }
    let stride = segs + 1;
    for ring in 0..total_rings {
        for s in 0..segs {
            let a = ring * stride + s;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }

    RayTracingMesh {
        positions,
        normals,
        indices,
    }
}

/// Architectural chamfered block (smoothly rounded bevel edges via superellipsoid projection).
fn build_beveled_block_mesh(width: f32, height: f32, depth: f32, bevel: f32) -> RayTracingMesh {
    let mut mesh = RayTracingMesh::uv_sphere(1.0, 24, 16);
    let hw = width.max(0.1) * 0.5;
    let hh = height.max(0.1) * 0.5;
    let hd = depth.max(0.1) * 0.5;
    let b = bevel.clamp(0.02, hw.min(hh).min(hd) * 0.45);
    let ix = (hw - b).max(0.01);
    let iy = (hh - b).max(0.01);
    let iz = (hd - b).max(0.01);

    for (p, n) in mesh.positions.iter_mut().zip(mesh.normals.iter_mut()) {
        // Project unit sphere direction onto rounded box surface (minkowski sum of inner box + sphere(b))
        let sx = p[0].signum();
        let sy = p[1].signum();
        let sz = p[2].signum();
        let bx = sx * ix + p[0] * b;
        let by = sy * iy + p[1] * b;
        let bz = sz * iz + p[2] * b;
        *p = [bx, by, bz];
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-5);
        *n = [p[0] / len, p[1] / len, p[2] / len];
    }
    recompute_smooth_normals(&mut mesh);
    mesh
}

/// Midpoint 1-to-4 triangle subdivision pass.
pub fn subdivide_mesh(mesh: &RayTracingMesh) -> RayTracingMesh {
    let mut positions = mesh.positions.clone();
    let mut normals = mesh.normals.clone();
    let mut indices = Vec::with_capacity(mesh.indices.len() * 4);
    let mut edge_cache: std::collections::HashMap<(u32, u32), u32> =
        std::collections::HashMap::new();

    let mut midpoint = |a: u32, b: u32| -> u32 {
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(&idx) = edge_cache.get(&key) {
            return idx;
        }
        let pa = positions[a as usize];
        let pb = positions[b as usize];
        let na = normals[a as usize];
        let nb = normals[b as usize];
        let idx = positions.len() as u32;
        positions.push([
            0.5 * (pa[0] + pb[0]),
            0.5 * (pa[1] + pb[1]),
            0.5 * (pa[2] + pb[2]),
        ]);
        normals.push(normalize3([na[0] + nb[0], na[1] + nb[1], na[2] + nb[2]]));
        edge_cache.insert(key, idx);
        idx
    };

    for tri in mesh.indices.as_chunks::<3>().0 {
        let (a, b, c) = (tri[0], tri[1], tri[2]);
        let ab = midpoint(a, b);
        let bc = midpoint(b, c);
        let ca = midpoint(c, a);
        indices.extend_from_slice(&[a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca]);
    }

    RayTracingMesh {
        positions,
        normals,
        indices,
    }
}

fn recompute_smooth_normals(mesh: &mut RayTracingMesh) {
    let mut accum = vec![[0.0f32; 3]; mesh.positions.len()];
    for tri in mesh.indices.as_chunks::<3>().0 {
        let p0 = mesh.positions[tri[0] as usize];
        let p1 = mesh.positions[tri[1] as usize];
        let p2 = mesh.positions[tri[2] as usize];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let n = cross3(e1, e2);
        for &idx in tri {
            let a = &mut accum[idx as usize];
            a[0] += n[0];
            a[1] += n[1];
            a[2] += n[2];
        }
    }
    mesh.normals = accum
        .into_iter()
        .map(|n| {
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if l > 1e-6 {
                [n[0] / l, n[1] / l, n[2] / l]
            } else {
                [0.0, 1.0, 0.0]
            }
        })
        .collect();
}

fn make_flat_shaded(mesh: &RayTracingMesh) -> RayTracingMesh {
    let mut positions = Vec::with_capacity(mesh.indices.len());
    let mut normals = Vec::with_capacity(mesh.indices.len());
    let mut indices = Vec::with_capacity(mesh.indices.len());
    for tri in mesh.indices.as_chunks::<3>().0 {
        let p0 = mesh.positions[tri[0] as usize];
        let p1 = mesh.positions[tri[1] as usize];
        let p2 = mesh.positions[tri[2] as usize];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let n = normalize3(cross3(e1, e2));
        let base = positions.len() as u32;
        positions.extend_from_slice(&[p0, p1, p2]);
        normals.extend_from_slice(&[n, n, n]);
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    RayTracingMesh {
        positions,
        normals,
        indices,
    }
}

pub(crate) fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-6 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[allow(dead_code)]
const _PI_USED: f32 = PI;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_primitives_and_modifiers_build_valid_meshes() {
        let specs = [
            PrimitiveSpec::default_cube(),
            PrimitiveSpec::default_sphere(),
            PrimitiveSpec::default_cylinder(),
            PrimitiveSpec::default_cone(),
            PrimitiveSpec::default_torus(),
            PrimitiveSpec::default_plane(),
            PrimitiveSpec::default_prism(),
            PrimitiveSpec::default_capsule(),
            PrimitiveSpec::default_beveled_block(),
        ];
        let mods = MeshModifiers {
            subdivisions: 1,
            twist_deg: 45.0,
            taper: 0.25,
            extrude_y: 1.2,
            smooth_shading: true,
        };
        for spec in specs {
            let m = build_primitive_mesh(spec, mods);
            assert!(
                m.triangle_count() >= 2,
                "{} had too few tris",
                spec.kind_name()
            );
            assert_eq!(m.positions.len(), m.normals.len());
            assert_eq!(m.indices.len() % 3, 0);
        }
    }
}
