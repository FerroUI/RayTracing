//! Spatial Morton-ordered 128-triangle / 64-vertex Nanite Cluster Meshletizer.
//!
//! Partitions arbitrary high-polygon triangle meshes into tight, GPU-friendly clusters
//! (`<= 128` triangles, `<= 64` unique vertices) with:
//! - Tight bounding spheres
//! - Normal cones `(axis, cutoff)` for single-instruction GPU cluster backface culling
//! - Compact 1-byte-per-index local triangle packing (`i0 | (i1 << 8) | (i2 << 16)` in `u32`).

use crate::types::{
    MAX_CLUSTER_TRIS, MAX_CLUSTER_VERTS, NaniteVertex, cross3, dot3, len3, normalize3, sub3,
};
use std::collections::HashMap;

/// Intermediate CPU cluster produced by [`build_meshlets`] before DAG linking & GPU packing.
#[derive(Clone, Debug)]
pub struct RawCluster {
    pub vertices: Vec<NaniteVertex>,
    /// Local triangle indices into `self.vertices` (each in `0..64`).
    pub triangles: Vec<[u8; 3]>,
    /// Original global vertex indices (used to detect inter-cluster shared boundary edges in DAG grouping).
    pub global_vertex_ids: Vec<u32>,
    /// Tight cluster bounding sphere `[cx, cy, cz, radius]`.
    pub bounds_sphere: [f32; 4],
    /// Monotonic LOD group bounding sphere `[cx, cy, cz, radius]`.
    pub lod_bounds: [f32; 4],
    /// Parent DAG group LOD bounding sphere `[cx, cy, cz, radius]`.
    pub parent_lod_bounds: [f32; 4],
    /// Normal cone `[axis_x, axis_y, axis_z, cutoff]` for cluster backface culling.
    pub cone_axis_cutoff: [f32; 4],
    pub self_error: f32,
    pub parent_error: f32,
    pub lod_level: u32,
    pub group_id: u32,
}

fn expand_bits_10(v: u32) -> u32 {
    let mut x = v & 0x3FF;
    x = (x | (x << 16)) & 0x0300_00FF;
    x = (x | (x << 8)) & 0x0300_F00F;
    x = (x | (x << 4)) & 0x030C_30C3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

fn morton_3d(x: f32, y: f32, z: f32) -> u32 {
    let qx = (x.clamp(0.0, 1.0) * 1023.0) as u32;
    let qy = (y.clamp(0.0, 1.0) * 1023.0) as u32;
    let qz = (z.clamp(0.0, 1.0) * 1023.0) as u32;
    expand_bits_10(qx) | (expand_bits_10(qy) << 1) | (expand_bits_10(qz) << 2)
}

/// Compute tight bounding sphere + normal backface-culling cone for a cluster.
pub fn compute_cluster_bounds_and_cone(
    vertices: &[NaniteVertex],
    triangles: &[[u8; 3]],
) -> ([f32; 4], [f32; 4]) {
    if vertices.is_empty() || triangles.is_empty() {
        return ([0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0]);
    }
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for v in vertices {
        for i in 0..3 {
            min_p[i] = min_p[i].min(v.pos_u[i]);
            max_p[i] = max_p[i].max(v.pos_u[i]);
        }
    }
    let center = [
        0.5 * (min_p[0] + max_p[0]),
        0.5 * (min_p[1] + max_p[1]),
        0.5 * (min_p[2] + max_p[2]),
    ];
    let mut radius = 0.0_f32;
    for v in vertices {
        let d = len3(sub3([v.pos_u[0], v.pos_u[1], v.pos_u[2]], center));
        radius = radius.max(d);
    }

    // Compute average face normal and worst-case cone spread for conservative backface culling.
    // A cluster is guaranteed completely backfacing when:
    //   dot(normalize(center - camera_pos), cone_axis) >= cone_cutoff
    // where cone_cutoff = sin(cone_half_angle) + radius / distance (conservative sphere offset handled in shader).
    let mut sum_n = [0.0_f32; 3];
    let mut face_normals = Vec::with_capacity(triangles.len());
    for tri in triangles {
        let p0 = [
            vertices[tri[0] as usize].pos_u[0],
            vertices[tri[0] as usize].pos_u[1],
            vertices[tri[0] as usize].pos_u[2],
        ];
        let p1 = [
            vertices[tri[1] as usize].pos_u[0],
            vertices[tri[1] as usize].pos_u[1],
            vertices[tri[1] as usize].pos_u[2],
        ];
        let p2 = [
            vertices[tri[2] as usize].pos_u[0],
            vertices[tri[2] as usize].pos_u[1],
            vertices[tri[2] as usize].pos_u[2],
        ];
        let fn_raw = cross3(sub3(p1, p0), sub3(p2, p0));
        let flen = len3(fn_raw);
        if flen > 1e-9 {
            let fn_unit = [fn_raw[0] / flen, fn_raw[1] / flen, fn_raw[2] / flen];
            sum_n[0] += fn_unit[0];
            sum_n[1] += fn_unit[1];
            sum_n[2] += fn_unit[2];
            face_normals.push(fn_unit);
        }
    }

    let axis_len = len3(sum_n);
    if axis_len < 1e-5 || face_normals.is_empty() {
        // Omnidirectional cluster: cutoff > 1.0 disables backface culling safely
        return (
            [center[0], center[1], center[2], radius],
            [0.0, 1.0, 0.0, 2.0],
        );
    }
    let axis = [
        sum_n[0] / axis_len,
        sum_n[1] / axis_len,
        sum_n[2] / axis_len,
    ];
    let mut min_dot = 1.0_f32;
    for fn_unit in &face_normals {
        min_dot = min_dot.min(dot3(*fn_unit, axis));
    }

    // If normal spread >= 90 degrees (min_dot <= 0.05), disable cone culling conservatively (cutoff = 2.0)
    let cutoff = if min_dot <= 0.05 {
        2.0
    } else {
        // sin(alpha) = sqrt(1 - cos^2(alpha)); view ray dot(center - eye, axis) >= sin(alpha) => all faces backfacing
        (1.0 - min_dot * min_dot).max(0.0).sqrt()
    };

    (
        [center[0], center[1], center[2], radius],
        [axis[0], axis[1], axis[2], cutoff],
    )
}

/// Partition an indexed triangle mesh into compact spatial 128-tri / 64-vert Nanite meshlets.
pub fn build_meshlets(
    vertices: &[NaniteVertex],
    indices: &[u32],
    lod_level: u32,
    self_error: f32,
) -> Vec<RawCluster> {
    let tri_count = indices.len() / 3;
    if vertices.is_empty() || tri_count == 0 {
        return Vec::new();
    }

    // Compute overall AABB to map triangle centroids onto a 3D Morton Z-order space-filling curve.
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for v in vertices {
        for i in 0..3 {
            min_p[i] = min_p[i].min(v.pos_u[i]);
            max_p[i] = max_p[i].max(v.pos_u[i]);
        }
    }
    let extent = [
        (max_p[0] - min_p[0]).max(1e-5),
        (max_p[1] - min_p[1]).max(1e-5),
        (max_p[2] - min_p[2]).max(1e-5),
    ];

    let mut sorted_tris: Vec<(u32, usize)> = Vec::with_capacity(tri_count);
    for t in 0..tri_count {
        let i0 = indices[t * 3] as usize;
        let i1 = indices[t * 3 + 1] as usize;
        let i2 = indices[t * 3 + 2] as usize;
        if i0 >= vertices.len() || i1 >= vertices.len() || i2 >= vertices.len() {
            continue;
        }
        let cx = ((vertices[i0].pos_u[0] + vertices[i1].pos_u[0] + vertices[i2].pos_u[0]) / 3.0
            - min_p[0])
            / extent[0];
        let cy = ((vertices[i0].pos_u[1] + vertices[i1].pos_u[1] + vertices[i2].pos_u[1]) / 3.0
            - min_p[1])
            / extent[1];
        let cz = ((vertices[i0].pos_u[2] + vertices[i1].pos_u[2] + vertices[i2].pos_u[2]) / 3.0
            - min_p[2])
            / extent[2];
        sorted_tris.push((morton_3d(cx, cy, cz), t));
    }
    sorted_tris.sort_unstable_by_key(|&(code, _)| code);

    let mut clusters = Vec::new();
    let mut cur_verts: Vec<NaniteVertex> = Vec::with_capacity(MAX_CLUSTER_VERTS);
    let mut cur_global_ids: Vec<u32> = Vec::with_capacity(MAX_CLUSTER_VERTS);
    let mut cur_tris: Vec<[u8; 3]> = Vec::with_capacity(MAX_CLUSTER_TRIS);
    let mut vert_remap: HashMap<u32, u8> = HashMap::with_capacity(MAX_CLUSTER_VERTS * 2);

    let flush_cluster = |clusters: &mut Vec<RawCluster>,
                         cur_verts: &mut Vec<NaniteVertex>,
                         cur_global_ids: &mut Vec<u32>,
                         cur_tris: &mut Vec<[u8; 3]>,
                         vert_remap: &mut HashMap<u32, u8>| {
        if cur_tris.is_empty() {
            return;
        }
        let (bounds, cone) = compute_cluster_bounds_and_cone(cur_verts, cur_tris);
        clusters.push(RawCluster {
            vertices: std::mem::take(cur_verts),
            triangles: std::mem::take(cur_tris),
            global_vertex_ids: std::mem::take(cur_global_ids),
            bounds_sphere: bounds,
            lod_bounds: bounds,
            parent_lod_bounds: bounds,
            cone_axis_cutoff: cone,
            self_error,
            parent_error: 1e20,
            lod_level,
            group_id: 0,
        });
        vert_remap.clear();
    };

    for &(_, t) in &sorted_tris {
        let g = [indices[t * 3], indices[t * 3 + 1], indices[t * 3 + 2]];
        if g[0] == g[1] || g[1] == g[2] || g[0] == g[2] {
            continue;
        }

        // Count how many new unique vertices this triangle requires
        let mut needed = 0usize;
        for &vid in &g {
            if !vert_remap.contains_key(&vid) {
                needed += 1;
            }
        }
        if cur_tris.len() >= MAX_CLUSTER_TRIS || cur_verts.len() + needed > MAX_CLUSTER_VERTS {
            flush_cluster(
                &mut clusters,
                &mut cur_verts,
                &mut cur_global_ids,
                &mut cur_tris,
                &mut vert_remap,
            );
        }

        let mut local = [0u8; 3];
        for k in 0..3 {
            let vid = g[k];
            let lidx = *vert_remap.entry(vid).or_insert_with(|| {
                let idx = cur_verts.len() as u8;
                cur_verts.push(vertices[vid as usize]);
                cur_global_ids.push(vid);
                idx
            });
            local[k] = lidx;
        }
        cur_tris.push(local);
    }

    flush_cluster(
        &mut clusters,
        &mut cur_verts,
        &mut cur_global_ids,
        &mut cur_tris,
        &mut vert_remap,
    );

    // Ensure every vertex normal is unit-length
    for c in &mut clusters {
        for v in &mut c.vertices {
            let n = normalize3([v.norm_v[0], v.norm_v[1], v.norm_v[2]]);
            v.norm_v[0] = n[0];
            v.norm_v[1] = n[1];
            v.norm_v[2] = n[2];
        }
    }

    clusters
}
