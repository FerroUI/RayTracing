//! Canonical WGSL Compute Shaders for the `ferroui-nanite` Virtualized Geometry Pipeline.
//!
//! Designed for **100% WebGPU + Desktop `wgpu 31` portability**:
//! - Every compute pass uses `<= 8` storage buffers (exact WebGPU default limit).
//! - Zero 64-bit atomics required: uses deterministic 2-pass Reverse-Z `atomicMax` Depth +
//!   exact-depth-match Visibility Buffer stamping (zero race conditions, works on Metal/Vulkan/DX12/WebGPU).
//! - 100% GPU-driven indirect execution via `dispatch_workgroups_indirect`!

/// Pass 1: GPU-Driven Instance Frustum/Hi-Z Culling + Hierarchical Cluster DAG LOD Cut +
/// Frustum / Normal-Cone Backface / Temporal Hi-Z Occlusion Culling + SW/HW Queue Classification.
pub const NANITE_CULL_WGSL: &str = r#"
struct FrameUniforms {
    view_proj: mat4x4<f32>,
    cull_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    camera_pos: vec4<f32>,      // xyz = render eye, w = fov_scale_px
    cull_camera_pos: vec4<f32>, // xyz = cull eye,   w = pixel_error_threshold
    sun_dir_intensity: vec4<f32>,
    viewport_flags: vec4<u32>,  // x = w, y = h, z = instance_count, w = flags
    render_params: vec4<f32>,   // x = vis_mode, y = sw_hw_threshold_px, z = exposure, w = time
    hiz_info: vec4<u32>,        // x = hiz_w, y = hiz_h, z = hiz_mips, w = max_vis_clusters
};

struct NaniteInstance {
    model_col0: vec4<f32>,
    model_col1: vec4<f32>,
    model_col2: vec4<f32>,
    model_col3: vec4<f32>,
    world_bounds: vec4<f32>,
    inst_meta: vec4<u32>,            // x = cluster_offset, y = cluster_count, z = material_id, w = instance_id
    color_rough: vec4<f32>,
};

struct NaniteCluster {
    bounds_sphere: vec4<f32>,
    lod_bounds: vec4<f32>,
    parent_lod_bounds: vec4<f32>,
    cone_axis_cutoff: vec4<f32>,
    error_data: vec4<f32>,      // x = self_error, y = parent_error, z = lod_level, w = group_id
    mesh_slice: vec4<u32>,      // x = vert_offset, y = vert_count, z = tri_offset, w = tri_count
};

struct VisibleCluster {
    instance_idx: u32,
    cluster_idx: u32,
    raster_mode: u32,
    pad: u32,
};

const SW_QUEUE_CAP: u32 = 327675u;
const SW_DISPATCH_X_MAX: u32 = 65535u;
const HW_QUEUE_OFFSET: u32 = 327680u;
const HW_QUEUE_CAP: u32 = 65535u;

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> instances: array<NaniteInstance>;
@group(0) @binding(2) var<storage, read> clusters: array<NaniteCluster>;
@group(0) @binding(3) var<storage, read> hiz_buf: array<u32>;
@group(0) @binding(4) var<storage, read_write> visible_instances: array<u32>;
@group(0) @binding(5) var<storage, read_write> visible_clusters: array<VisibleCluster>;
@group(0) @binding(6) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> indirect_args: array<atomic<u32>>;

// indirect_args layout (3 × 4 u32 = 12 u32):
//   [0..3]:  SW raster dispatch indirect (x = sw_clusters, y = 1, z = 1)
//   [4..7]:  HW raster dispatch indirect (x = hw_clusters, y = 1, z = 1)
//   [8..11]: Cluster cull dispatch indirect (x = visible_instances, y = 1, z = 1)

fn instance_matrix(inst: NaniteInstance) -> mat4x4<f32> {
    return mat4x4<f32>(inst.model_col0, inst.model_col1, inst.model_col2, inst.model_col3);
}

fn instance_max_scale(inst: NaniteInstance) -> f32 {
    let sx = length(inst.model_col0.xyz);
    let sy = length(inst.model_col1.xyz);
    let sz = length(inst.model_col2.xyz);
    return max(sx, max(sy, sz));
}

fn sphere_in_frustum(center: vec3<f32>, radius: f32) -> bool {
    if ((u.viewport_flags.w & 1u) == 0u) {
        return true;
    }
    for (var i = 0u; i < 6u; i = i + 1u) {
        let p = u.frustum_planes[i];
        if (dot(p.xyz, center) + p.w < -radius) {
            return false;
        }
    }
    return true;
}

fn hiz_mip_offset(mip: u32, base_w: u32, base_h: u32) -> u32 {
    var off = 0u;
    var w = base_w;
    var h = base_h;
    for (var m = 0u; m < mip; m = m + 1u) {
        off = off + w * h;
        w = max(w >> 1u, 1u);
        h = max(h >> 1u, 1u);
    }
    return off;
}

// Conservative Temporal Hi-Z Occlusion test using Reverse-Z (near = 1.0, far = 0.0).
// Returns true if the world-space sphere is GUARANTEED occluded behind previous-frame geometry.
fn sphere_occluded_by_hiz(center: vec3<f32>, radius: f32) -> bool {
    let flags = u.viewport_flags.w;
    // Require Hi-Z enabled, valid previous frame Hi-Z, and culling camera not frozen
    if ((flags & 2u) == 0u || (flags & 8u) == 0u || (flags & 16u) != 0u) {
        return false;
    }
    let hiz_w = u.hiz_info.x;
    let hiz_h = u.hiz_info.y;
    let hiz_mips = u.hiz_info.z;
    if (hiz_w == 0u || hiz_h == 0u || hiz_mips == 0u) {
        return false;
    }

    let to_center = center - u.cull_camera_pos.xyz;
    let dist = length(to_center);
    // Never occlusion-cull spheres near or overlapping the camera
    if (dist <= radius * 1.45 + 0.5) {
        return false;
    }

    let clip_c = u.prev_view_proj * vec4<f32>(center, 1.0);
    if (clip_c.w <= radius + 0.25) {
        return false;
    }

    // Nearest point on sphere toward camera gives conservative max Reverse-Z depth
    let near_pt = center - (to_center / dist) * radius;
    let clip_near = u.prev_view_proj * vec4<f32>(near_pt, 1.0);
    if (clip_near.w <= 0.1) {
        return false;
    }
    let sphere_max_z = clamp(clip_near.z / clip_near.w, 0.0, 1.0);

    // Project sphere center and conservative screen radius
    let ndc = clip_c.xy / clip_c.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let px_radius = (radius / max(dist - radius, 0.25)) * u.camera_pos.w;
    let half_u = (px_radius * 1.15) / f32(u.viewport_flags.x);
    let half_v = (px_radius * 1.15) / f32(u.viewport_flags.y);

    let uv_min = vec2<f32>(uv.x - half_u, uv.y - half_v);
    let uv_max = vec2<f32>(uv.x + half_u, uv.y + half_v);
    // Conservative: if sphere partially exits previous viewport, keep it visible
    if (uv_min.x < 0.02 || uv_min.y < 0.02 || uv_max.x > 0.98 || uv_max.y > 0.98) {
        return false;
    }

    let rect_px = max((uv_max.x - uv_min.x) * f32(hiz_w), (uv_max.y - uv_min.y) * f32(hiz_h));
    let mip_f = ceil(log2(max(rect_px, 1.0)));
    let mip = min(u32(max(mip_f, 0.0)), hiz_mips - 1u);

    let mw = max(hiz_w >> mip, 1u);
    let mh = max(hiz_h >> mip, 1u);
    let base_off = hiz_mip_offset(mip, hiz_w, hiz_h);

    let x0 = min(u32(uv_min.x * f32(mw)), mw - 1u);
    let y0 = min(u32(uv_min.y * f32(mh)), mh - 1u);
    let x1 = min(u32(uv_max.x * f32(mw)), mw - 1u);
    let y1 = min(u32(uv_max.y * f32(mh)), mh - 1u);

    // Reverse-Z Hi-Z stores MIN depth (farthest occluder in the tile).
    // If sphere_max_z < min_occluder_z across all 4 conservative taps, it is strictly behind!
    let d00 = bitcast<f32>(hiz_buf[base_off + y0 * mw + x0]);
    let d10 = bitcast<f32>(hiz_buf[base_off + y0 * mw + x1]);
    let d01 = bitcast<f32>(hiz_buf[base_off + y1 * mw + x0]);
    let d11 = bitcast<f32>(hiz_buf[base_off + y1 * mw + x1]);
    let min_occluder = min(min(d00, d10), min(d01, d11));

    // Conservative bias guards against temporal reprojection jitter on thin silhouettes
    return sphere_max_z + 0.0025 < min_occluder;
}

// Compute projected screen-space geometric error in pixels for a monotonic DAG sphere & error.
fn projected_lod_error_px(world_center: vec3<f32>, world_radius: f32, world_error: f32) -> f32 {
    if (world_error >= 1e18) {
        return 1e18;
    }
    let d = max(length(world_center - u.cull_camera_pos.xyz) - world_radius, 0.15);
    return (world_error / d) * u.camera_pos.w;
}

@compute @workgroup_size(1)
fn cs_reset_counters() {
    for (var i = 0u; i < 16u; i = i + 1u) {
        atomicStore(&counters[i], 0u);
    }
    // SW indirect args
    atomicStore(&indirect_args[0], 0u);
    atomicStore(&indirect_args[1], 1u);
    atomicStore(&indirect_args[2], 1u);
    atomicStore(&indirect_args[3], 0u);
    // HW indirect args
    atomicStore(&indirect_args[4], 0u);
    atomicStore(&indirect_args[5], 1u);
    atomicStore(&indirect_args[6], 1u);
    atomicStore(&indirect_args[7], 0u);
    // Cluster-cull indirect args (x = visible_instances)
    atomicStore(&indirect_args[8], 0u);
    atomicStore(&indirect_args[9], 1u);
    atomicStore(&indirect_args[10], 1u);
    atomicStore(&indirect_args[11], 0u);
}

@compute @workgroup_size(64)
fn cs_cull_instances(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u.viewport_flags.z) {
        return;
    }
    let inst = instances[idx];
    let wb = inst.world_bounds;

    if (!sphere_in_frustum(wb.xyz, wb.w)) {
        atomicAdd(&counters[4], inst.inst_meta.y);
        return;
    }
    if (sphere_occluded_by_hiz(wb.xyz, wb.w)) {
        atomicAdd(&counters[5], inst.inst_meta.y);
        return;
    }

    let slot = atomicAdd(&counters[0], 1u);
    visible_instances[slot] = idx;
    atomicAdd(&indirect_args[8], 1u);
}

// Workgroup-local counter accumulators eliminate 64x+ global atomic contention in `cs_cull_clusters`.
// Indices: 0=cand, 1=frust, 2=hiz, 3=cone, 4=lod, 5=sw_tris, 6=hw_tris, 7=sw_ind_x, 8=hw_ind_x
var<workgroup> wg_stats: array<atomic<u32>, 9>;

// 1 workgroup (64 threads) per visible instance -> coherent L1 matrix & zero wasted work on culled instances!
@compute @workgroup_size(64)
fn cs_cull_clusters(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    if (lid.x < 9u) {
        atomicStore(&wg_stats[lid.x], 0u);
    }
    workgroupBarrier();

    let vis_inst_idx = wg_id.x;
    let total_vis_inst = atomicLoad(&counters[0]);

    var l_cand = 0u;
    var l_frust = 0u;
    var l_hiz = 0u;
    var l_cone = 0u;
    var l_lod = 0u;
    var l_sw_tris = 0u;
    var l_hw_tris = 0u;
    var l_sw_ind_x = 0u;
    var l_hw_ind_x = 0u;

    if (vis_inst_idx < total_vis_inst) {
        let inst_idx = visible_instances[vis_inst_idx];
        let inst = instances[inst_idx];
        let model = instance_matrix(inst);
        let max_scale = instance_max_scale(inst);
        let cluster_offset = inst.inst_meta.x;
        let cluster_count = inst.inst_meta.y;
        let err_thresh = max(u.cull_camera_pos.w, 0.1);
        let flags = u.viewport_flags.w;

        for (var ci = lid.x; ci < cluster_count; ci = ci + 64u) {
            let cidx = cluster_offset + ci;
            let c = clusters[cidx];
            l_cand = l_cand + 1u;

            // 1. Continuous Crack-Free Monotonic DAG LOD Cut (short-circuited for leaf/root clusters):
            //    Render cluster C iff self_error <= threshold AND parent_error > threshold!
            if (c.error_data.x > 0.0) {
                let self_center = (model * vec4<f32>(c.lod_bounds.xyz, 1.0)).xyz;
                let self_rad = c.lod_bounds.w * max_scale;
                let self_err_px = projected_lod_error_px(self_center, self_rad, c.error_data.x * max_scale);
                if (self_err_px > err_thresh) {
                    l_lod = l_lod + 1u;
                    continue;
                }
            }

            if (c.error_data.y < 1e18) {
                let parent_center = (model * vec4<f32>(c.parent_lod_bounds.xyz, 1.0)).xyz;
                let parent_rad = c.parent_lod_bounds.w * max_scale;
                let parent_err_px = projected_lod_error_px(parent_center, parent_rad, c.error_data.y * max_scale);
                if (parent_err_px <= err_thresh) {
                    l_lod = l_lod + 1u;
                    continue;
                }
            }

            // 2. Per-Cluster 6-Plane Frustum Culling
            let world_c = (model * vec4<f32>(c.bounds_sphere.xyz, 1.0)).xyz;
            let world_r = c.bounds_sphere.w * max_scale;
            if (!sphere_in_frustum(world_c, world_r)) {
                l_frust = l_frust + 1u;
                continue;
            }

            // 3. Per-Cluster Normal Cone Backface Culling (rejects entire 128-tri backfacing meshlets!)
            if ((flags & 4u) != 0u && c.cone_axis_cutoff.w < 1.05) {
                let world_axis = normalize((model * vec4<f32>(c.cone_axis_cutoff.xyz, 0.0)).xyz);
                let view_vec = world_c - u.cull_camera_pos.xyz;
                let view_dist = length(view_vec);
                if (view_dist > world_r * 1.15) {
                    let conservative_cutoff = c.cone_axis_cutoff.w + (world_r / view_dist);
                    if (dot(view_vec / view_dist, world_axis) >= conservative_cutoff) {
                        l_cone = l_cone + 1u;
                        continue;
                    }
                }
            }

            // 4. Per-Cluster Temporal Hi-Z Occlusion Culling
            if (sphere_occluded_by_hiz(world_c, world_r)) {
                l_hiz = l_hiz + 1u;
                continue;
            }

            // 5. Dual-Queue Classification: Software Compute Micropolygon vs Large-Triangle / HW Rasterizer
            let dist = max(length(world_c - u.camera_pos.xyz) - world_r, 0.2);
            let cluster_px_diam = (2.0 * world_r / dist) * u.camera_pos.w;
            let tri_count_f = max(f32(c.mesh_slice.w), 1.0);
            let avg_tri_px = cluster_px_diam / sqrt(tri_count_f);

            if (avg_tri_px <= u.render_params.y && dist > world_r * 1.35) {
                let sw_slot = atomicAdd(&counters[2], 1u);
                if (sw_slot < SW_QUEUE_CAP) {
                    visible_clusters[sw_slot] = VisibleCluster(inst_idx, cidx, 0u, u.hiz_info.w);
                    if (sw_slot < SW_DISPATCH_X_MAX) {
                        l_sw_ind_x = l_sw_ind_x + 1u;
                    } else if ((sw_slot % SW_DISPATCH_X_MAX) == 0u) {
                        let needed_y = (sw_slot / SW_DISPATCH_X_MAX) + 1u;
                        atomicMax(&indirect_args[1], needed_y);
                    }
                    l_sw_tris = l_sw_tris + c.mesh_slice.w;
                }
            } else {
                let hw_slot = atomicAdd(&counters[3], 1u);
                if (hw_slot < HW_QUEUE_CAP) {
                    visible_clusters[HW_QUEUE_OFFSET + hw_slot] = VisibleCluster(inst_idx, cidx, 1u, u.hiz_info.w);
                    l_hw_ind_x = l_hw_ind_x + 1u;
                    l_hw_tris = l_hw_tris + c.mesh_slice.w;
                }
            }
        }
    }

    if (l_cand != 0u) { atomicAdd(&wg_stats[0], l_cand); }
    if (l_frust != 0u) { atomicAdd(&wg_stats[1], l_frust); }
    if (l_hiz != 0u) { atomicAdd(&wg_stats[2], l_hiz); }
    if (l_cone != 0u) { atomicAdd(&wg_stats[3], l_cone); }
    if (l_lod != 0u) { atomicAdd(&wg_stats[4], l_lod); }
    if (l_sw_tris != 0u) { atomicAdd(&wg_stats[5], l_sw_tris); }
    if (l_hw_tris != 0u) { atomicAdd(&wg_stats[6], l_hw_tris); }
    if (l_sw_ind_x != 0u) { atomicAdd(&wg_stats[7], l_sw_ind_x); }
    if (l_hw_ind_x != 0u) { atomicAdd(&wg_stats[8], l_hw_ind_x); }
    workgroupBarrier();

    if (lid.x < 9u) {
        let v = atomicLoad(&wg_stats[lid.x]);
        if (v != 0u) {
            if (lid.x == 0u) { atomicAdd(&counters[1], v); }
            else if (lid.x == 1u) { atomicAdd(&counters[4], v); }
            else if (lid.x == 2u) { atomicAdd(&counters[5], v); }
            else if (lid.x == 3u) { atomicAdd(&counters[6], v); }
            else if (lid.x == 4u) { atomicAdd(&counters[7], v); }
            else if (lid.x == 5u) { atomicAdd(&counters[8], v); }
            else if (lid.x == 6u) { atomicAdd(&counters[9], v); }
            else if (lid.x == 7u) { atomicAdd(&indirect_args[0], v); }
            else { atomicAdd(&indirect_args[4], v); }
        }
    }
}
"#;

/// Pass 2: Visibility Buffer Clear + Cooperative-Shared-Memory Software Micropolygon Rasterizer
/// (`@workgroup_size(128)`, 1 thread per triangle!) + Workgroup-Cooperative Large-Triangle Rasterizer.
pub const NANITE_RASTER_WGSL: &str = r#"
struct FrameUniforms {
    view_proj: mat4x4<f32>,
    cull_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    camera_pos: vec4<f32>,
    cull_camera_pos: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    viewport_flags: vec4<u32>,
    render_params: vec4<f32>,
    hiz_info: vec4<u32>,
};

struct NaniteInstance {
    model_col0: vec4<f32>,
    model_col1: vec4<f32>,
    model_col2: vec4<f32>,
    model_col3: vec4<f32>,
    world_bounds: vec4<f32>,
    inst_meta: vec4<u32>,
    color_rough: vec4<f32>,
};

struct NaniteCluster {
    bounds_sphere: vec4<f32>,
    lod_bounds: vec4<f32>,
    parent_lod_bounds: vec4<f32>,
    cone_axis_cutoff: vec4<f32>,
    error_data: vec4<f32>,
    mesh_slice: vec4<u32>,
};

struct NaniteVertex {
    pos_u: vec4<f32>,
    norm_v: vec4<f32>,
};

struct VisibleCluster {
    instance_idx: u32,
    cluster_idx: u32,
    raster_mode: u32,
    pad: u32,
};

const SW_DISPATCH_X_MAX: u32 = 65535u;
const HW_QUEUE_OFFSET: u32 = 327680u;

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> instances: array<NaniteInstance>;
@group(0) @binding(2) var<storage, read> clusters: array<NaniteCluster>;
@group(0) @binding(3) var<storage, read> vertices: array<NaniteVertex>;
@group(0) @binding(4) var<storage, read> packed_indices: array<u32>;
@group(0) @binding(5) var<storage, read> visible_clusters: array<VisibleCluster>;
@group(0) @binding(6) var<storage, read_write> depth_buf: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> vis_buf: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> overdraw_buf: array<atomic<u32>>;

// Cooperative L1 workgroup vertex cache: 64 transformed screen-space vertices (1 KB SRAM) + shared MVP
var<workgroup> sh_screen: array<vec4<f32>, 64>;
var<workgroup> sh_valid: array<u32, 64>;
var<workgroup> sh_mvp: mat4x4<f32>;

fn instance_matrix(inst: NaniteInstance) -> mat4x4<f32> {
    return mat4x4<f32>(inst.model_col0, inst.model_col1, inst.model_col2, inst.model_col3);
}

fn edge_fn(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> f32 {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

@compute @workgroup_size(64)
fn cs_clear_targets(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_px = u.viewport_flags.x * u.viewport_flags.y;
    let idx = gid.x;
    if (idx >= total_px) {
        return;
    }
    atomicStore(&depth_buf[idx], 0u);
    atomicStore(&vis_buf[idx], 0xFFFFFFFFu);
    if (u32(u.render_params.x + 0.5) == 5u) {
        atomicStore(&overdraw_buf[idx], 0u);
    }
}

fn load_cluster_verts_shared(vc: VisibleCluster, lid: u32) {
    let c = clusters[vc.cluster_idx];
    let vert_offset = c.mesh_slice.x;
    let vert_count = c.mesh_slice.y;
    if (lid < vert_count && lid < 64u) {
        let v = vertices[vert_offset + lid];
        let clip = sh_mvp * vec4<f32>(v.pos_u.xyz, 1.0);
        if (clip.w > 0.02) {
            let inv_w = 1.0 / clip.w;
            let sx = (clip.x * inv_w * 0.5 + 0.5) * f32(u.viewport_flags.x);
            let sy = (0.5 - clip.y * inv_w * 0.5) * f32(u.viewport_flags.y);
            let sz = clamp(clip.z * inv_w, 0.0, 1.0);
            sh_screen[lid] = vec4<f32>(sx, sy, sz, inv_w);
            sh_valid[lid] = 1u;
        } else {
            sh_screen[lid] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            sh_valid[lid] = 0u;
        }
    }
}

fn raster_small_tri(vis_slot: u32, tri_id: u32, write_vis: bool) {
    let vc = visible_clusters[vis_slot];
    let c = clusters[vc.cluster_idx];
    if (tri_id >= c.mesh_slice.w) {
        return;
    }
    let packed = packed_indices[c.mesh_slice.z + tri_id];
    let i0 = packed & 0xFFu;
    let i1 = (packed >> 8u) & 0xFFu;
    let i2 = (packed >> 16u) & 0xFFu;
    if (sh_valid[i0] == 0u || sh_valid[i1] == 0u || sh_valid[i2] == 0u) {
        return;
    }

    let p0 = sh_screen[i0];
    let p1 = sh_screen[i1];
    let p2 = sh_screen[i2];

    let area = edge_fn(p0.xy, p1.xy, p2.xy);
    // Backface & zero-area culling in screen space (CCW front-face -> area < 0 in Y-down screen coords)
    if (area >= -1e-5) {
        return;
    }

    // Exact pixel-center inclusion bounds (samples at px + 0.5, py + 0.5):
    // immediately culls sub-pixel triangles covering zero pixel centers and shrinks 3x3 AABBs to 1x1!
    let w_f = f32(u.viewport_flags.x);
    let h_f = f32(u.viewport_flags.y);
    let min_xf = max(ceil(min(p0.x, min(p1.x, p2.x)) - 0.5), 0.0);
    let min_yf = max(ceil(min(p0.y, min(p1.y, p2.y)) - 0.5), 0.0);
    let max_xf = min(floor(max(p0.x, max(p1.x, p2.x)) - 0.5), w_f - 1.0);
    let max_yf = min(floor(max(p0.y, max(p1.y, p2.y)) - 0.5), h_f - 1.0);
    if (min_xf > max_xf || min_yf > max_yf) {
        return;
    }

    let x0 = i32(min_xf);
    let y0 = i32(min_yf);
    let x1 = i32(max_xf);
    let y1 = i32(max_yf);
    // Safety cap on SW thread bounding box so runaway close-up triangles cannot stall a warp
    if ((x1 - x0 + 1) * (y1 - y0 + 1) > 65536) {
        return;
    }

    let stride = u.viewport_flags.x;
    let track_overdraw = !write_vis && (u32(u.render_params.x + 0.5) == 5u);

    // Ultra-fast Early-Z rejection for single-pixel micropolygons before edge setup
    if (x0 == x1 && y0 == y1 && !track_overdraw) {
        let max_z_u = bitcast<u32>(max(p0.z, max(p1.z, p2.z)));
        let cur_z_u = atomicLoad(&depth_buf[u32(y0) * stride + u32(x0)]);
        if (write_vis) {
            if (max_z_u < cur_z_u) {
                return;
            }
        } else {
            if (max_z_u <= cur_z_u) {
                return;
            }
        }
    }

    let inv_area = 1.0 / area;
    let vis_payload = (vis_slot << 7u) | (tri_id & 0x7Fu);

    // Incremental edge equations: E(x, y) = (b.x - a.x)*(y - a.y) - (b.y - a.y)*(x - a.x)
    let dw0_dx = p1.y - p2.y;
    let dw0_dy = p2.x - p1.x;
    let dw1_dx = p2.y - p0.y;
    let dw1_dy = p0.x - p2.x;
    let dw2_dx = p0.y - p1.y;
    let dw2_dy = p1.x - p0.x;

    let p_start = vec2<f32>(f32(x0) + 0.5, f32(y0) + 0.5);
    var w0_row = edge_fn(p1.xy, p2.xy, p_start);
    var w1_row = edge_fn(p2.xy, p0.xy, p_start);
    var w2_row = edge_fn(p0.xy, p1.xy, p_start);

    for (var py = y0; py <= y1; py = py + 1) {
        var w0 = w0_row;
        var w1 = w1_row;
        var w2 = w2_row;
        let row_idx = u32(py) * stride;
        for (var px = x0; px <= x1; px = px + 1) {
            if (w0 <= 0.0 && w1 <= 0.0 && w2 <= 0.0) {
                let b0 = w0 * inv_area;
                let b1 = w1 * inv_area;
                let b2 = 1.0 - b0 - b1;
                let depth = clamp(b0 * p0.z + b1 * p1.z + b2 * p2.z, 0.0, 1.0);
                let depth_u = bitcast<u32>(depth);
                let idx = row_idx + u32(px);
                if (!write_vis) {
                    if (depth_u > atomicLoad(&depth_buf[idx])) {
                        atomicMax(&depth_buf[idx], depth_u);
                    }
                    if (track_overdraw) {
                        atomicAdd(&overdraw_buf[idx], 1u);
                    }
                } else {
                    if (depth_u == atomicLoad(&depth_buf[idx])) {
                        atomicStore(&vis_buf[idx], vis_payload);
                    }
                }
            }
            w0 = w0 + dw0_dx;
            w1 = w1 + dw1_dx;
            w2 = w2 + dw2_dx;
        }
        w0_row = w0_row + dw0_dy;
        w1_row = w1_row + dw1_dy;
        w2_row = w2_row + dw2_dy;
    }
}

// Software Compute Micropolygon Rasterizer — Depth Pass (`128` threads = 1 thread per triangle!)
// Supports 2D indirect grid (`wg_id.y * 65535 + wg_id.x`) up to 327,675 visible clusters per frame!
@compute @workgroup_size(128)
fn cs_sw_rasterize_depth(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let vis_slot = wg_id.y * SW_DISPATCH_X_MAX + wg_id.x;
    let vc = visible_clusters[vis_slot];
    let valid_slot = vc.pad == u.hiz_info.w;
    if (valid_slot && lid.x == 0u) {
        let inst = instances[vc.instance_idx];
        sh_mvp = u.view_proj * instance_matrix(inst);
    }
    workgroupBarrier();
    if (valid_slot) {
        load_cluster_verts_shared(vc, lid.x);
    }
    workgroupBarrier();
    if (valid_slot) {
        raster_small_tri(vis_slot, lid.x, false);
    }
}

// Software Compute Micropolygon Rasterizer — Exact-Depth-Match Visibility ID Pass
@compute @workgroup_size(128)
fn cs_sw_rasterize_vis(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let vis_slot = wg_id.y * SW_DISPATCH_X_MAX + wg_id.x;
    let vc = visible_clusters[vis_slot];
    let valid_slot = vc.pad == u.hiz_info.w;
    if (valid_slot && lid.x == 0u) {
        let inst = instances[vc.instance_idx];
        sh_mvp = u.view_proj * instance_matrix(inst);
    }
    workgroupBarrier();
    if (valid_slot) {
        load_cluster_verts_shared(vc, lid.x);
    }
    workgroupBarrier();
    if (valid_slot) {
        raster_small_tri(vis_slot, lid.x, true);
    }
}

// Workgroup-Cooperative Large-Triangle Rasterizer (HW-Queue Path):
// All 128 threads cooperate on every large triangle's pixel bounding box (128x speedup on close-up tris!)
fn raster_large_cluster(vis_slot: u32, lid: u32, write_vis: bool) {
    let vc = visible_clusters[vis_slot];
    let c = clusters[vc.cluster_idx];
    if (lid == 0u) {
        let inst = instances[vc.instance_idx];
        sh_mvp = u.view_proj * instance_matrix(inst);
    }
    workgroupBarrier();
    load_cluster_verts_shared(vc, lid);
    workgroupBarrier();

    let tri_count = c.mesh_slice.w;
    let tri_offset = c.mesh_slice.z;
    let w_f = f32(u.viewport_flags.x);
    let h_f = f32(u.viewport_flags.y);
    let stride = u.viewport_flags.x;
    let track_overdraw = !write_vis && (u32(u.render_params.x + 0.5) == 5u);

    for (var tri_id = 0u; tri_id < tri_count; tri_id = tri_id + 1u) {
        let packed = packed_indices[tri_offset + tri_id];
        let i0 = packed & 0xFFu;
        let i1 = (packed >> 8u) & 0xFFu;
        let i2 = (packed >> 16u) & 0xFFu;
        if (sh_valid[i0] == 0u || sh_valid[i1] == 0u || sh_valid[i2] == 0u) {
            continue;
        }
        let p0 = sh_screen[i0];
        let p1 = sh_screen[i1];
        let p2 = sh_screen[i2];
        let area = edge_fn(p0.xy, p1.xy, p2.xy);
        if (area >= -1e-5) {
            continue;
        }
        let min_xf = max(ceil(min(p0.x, min(p1.x, p2.x)) - 0.5), 0.0);
        let min_yf = max(ceil(min(p0.y, min(p1.y, p2.y)) - 0.5), 0.0);
        let max_xf = min(floor(max(p0.x, max(p1.x, p2.x)) - 0.5), w_f - 1.0);
        let max_yf = min(floor(max(p0.y, max(p1.y, p2.y)) - 0.5), h_f - 1.0);
        if (min_xf > max_xf || min_yf > max_yf) {
            continue;
        }

        let x0 = u32(min_xf);
        let y0 = u32(min_yf);
        let bw = u32(max_xf) - x0 + 1u;
        let bh = u32(max_yf) - y0 + 1u;
        let total = bw * bh;
        let inv_area = 1.0 / area;
        let vis_payload = (vis_slot << 7u) | (tri_id & 0x7Fu);

        for (var k = lid; k < total; k = k + 128u) {
            let px = x0 + (k % bw);
            let py = y0 + (k / bw);
            let p = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);
            let w0 = edge_fn(p1.xy, p2.xy, p);
            let w1 = edge_fn(p2.xy, p0.xy, p);
            let w2 = edge_fn(p0.xy, p1.xy, p);
            if (w0 <= 0.0 && w1 <= 0.0 && w2 <= 0.0) {
                let b0 = w0 * inv_area;
                let b1 = w1 * inv_area;
                let b2 = 1.0 - b0 - b1;
                let depth = clamp(b0 * p0.z + b1 * p1.z + b2 * p2.z, 0.0, 1.0);
                let depth_u = bitcast<u32>(depth);
                let idx = py * stride + px;
                if (!write_vis) {
                    if (depth_u > atomicLoad(&depth_buf[idx])) {
                        atomicMax(&depth_buf[idx], depth_u);
                    }
                    if (track_overdraw) {
                        atomicAdd(&overdraw_buf[idx], 1u);
                    }
                } else {
                    if (depth_u == atomicLoad(&depth_buf[idx])) {
                        atomicStore(&vis_buf[idx], vis_payload);
                    }
                }
            }
        }
    }
}

@compute @workgroup_size(128)
fn cs_hw_rasterize_depth(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    raster_large_cluster(HW_QUEUE_OFFSET + wg_id.x, lid.x, false);
}

@compute @workgroup_size(128)
fn cs_hw_rasterize_vis(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    raster_large_cluster(HW_QUEUE_OFFSET + wg_id.x, lid.x, true);
}
"#;

/// Pass 3: Hierarchical-Z Conservative Min-Depth Pyramid Builder (Reverse-Z).
pub const NANITE_HIZ_WGSL: &str = r#"
struct HizParams {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    src_offset: u32,
    dst_offset: u32,
    is_mip0: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> hp: HizParams;
@group(0) @binding(1) var<storage, read> depth_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> hiz_buf: array<u32>;

@compute @workgroup_size(8, 8)
fn cs_build_hiz(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= hp.dst_w || gid.y >= hp.dst_h) {
        return;
    }
    let sx0 = min(gid.x * 2u, hp.src_w - 1u);
    let sy0 = min(gid.y * 2u, hp.src_h - 1u);
    let sx1 = min(sx0 + 1u, hp.src_w - 1u);
    let sy1 = min(sy0 + 1u, hp.src_h - 1u);

    var d00: f32;
    var d10: f32;
    var d01: f32;
    var d11: f32;

    if (hp.is_mip0 != 0u) {
        d00 = bitcast<f32>(depth_buf[sy0 * hp.src_w + sx0]);
        d10 = bitcast<f32>(depth_buf[sy0 * hp.src_w + sx1]);
        d01 = bitcast<f32>(depth_buf[sy1 * hp.src_w + sx0]);
        d11 = bitcast<f32>(depth_buf[sy1 * hp.src_w + sx1]);
    } else {
        d00 = bitcast<f32>(hiz_buf[hp.src_offset + sy0 * hp.src_w + sx0]);
        d10 = bitcast<f32>(hiz_buf[hp.src_offset + sy0 * hp.src_w + sx1]);
        d01 = bitcast<f32>(hiz_buf[hp.src_offset + sy1 * hp.src_w + sx0]);
        d11 = bitcast<f32>(hiz_buf[hp.src_offset + sy1 * hp.src_w + sx1]);
    }

    // Reverse-Z conservative min-depth = farthest surface in the 2×2 (or 3×3 on odd edge) quad!
    var min_z = min(min(d00, d10), min(d01, d11));
    let extra_x = ((hp.src_w & 1u) != 0u) && (gid.x + 1u == hp.dst_w) && (sx1 + 1u < hp.src_w);
    let extra_y = ((hp.src_h & 1u) != 0u) && (gid.y + 1u == hp.dst_h) && (sy1 + 1u < hp.src_h);
    if (extra_x) {
        let sx2 = sx1 + 1u;
        let dx0 = select(bitcast<f32>(hiz_buf[hp.src_offset + sy0 * hp.src_w + sx2]), bitcast<f32>(depth_buf[sy0 * hp.src_w + sx2]), hp.is_mip0 != 0u);
        let dx1 = select(bitcast<f32>(hiz_buf[hp.src_offset + sy1 * hp.src_w + sx2]), bitcast<f32>(depth_buf[sy1 * hp.src_w + sx2]), hp.is_mip0 != 0u);
        min_z = min(min_z, min(dx0, dx1));
    }
    if (extra_y) {
        let sy2 = sy1 + 1u;
        let dy0 = select(bitcast<f32>(hiz_buf[hp.src_offset + sy2 * hp.src_w + sx0]), bitcast<f32>(depth_buf[sy2 * hp.src_w + sx0]), hp.is_mip0 != 0u);
        let dy1 = select(bitcast<f32>(hiz_buf[hp.src_offset + sy2 * hp.src_w + sx1]), bitcast<f32>(depth_buf[sy2 * hp.src_w + sx1]), hp.is_mip0 != 0u);
        min_z = min(min_z, min(dy0, dy1));
    }
    hiz_buf[hp.dst_offset + gid.y * hp.dst_w + gid.x] = bitcast<u32>(min_z);
}
"#;

/// Pass 4: Deferred Visibility Buffer Material Shader + 9 Nanite Debug Visualization Modes.
/// Executes **exactly once per screen pixel** (zero 2×2 quad overdraw!), reconstructing exact
/// perspective-correct barycentrics, triplanar micro-detail normals, SSAO, Hi-Z contact shadows,
/// Cook-Torrance PBR, physical sky, and ACES filmic tone mapping!
pub const NANITE_SHADE_WGSL: &str = r#"
struct FrameUniforms {
    view_proj: mat4x4<f32>,
    cull_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    camera_pos: vec4<f32>,
    cull_camera_pos: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    viewport_flags: vec4<u32>,
    render_params: vec4<f32>,
    hiz_info: vec4<u32>,
};

struct NaniteInstance {
    model_col0: vec4<f32>,
    model_col1: vec4<f32>,
    model_col2: vec4<f32>,
    model_col3: vec4<f32>,
    world_bounds: vec4<f32>,
    inst_meta: vec4<u32>,
    color_rough: vec4<f32>,
};

struct NaniteCluster {
    bounds_sphere: vec4<f32>,
    lod_bounds: vec4<f32>,
    parent_lod_bounds: vec4<f32>,
    cone_axis_cutoff: vec4<f32>,
    error_data: vec4<f32>,
    mesh_slice: vec4<u32>,
};

struct NaniteVertex {
    pos_u: vec4<f32>,
    norm_v: vec4<f32>,
};

struct VisibleCluster {
    instance_idx: u32,
    cluster_idx: u32,
    raster_mode: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> instances: array<NaniteInstance>;
@group(0) @binding(2) var<storage, read> clusters: array<NaniteCluster>;
@group(0) @binding(3) var<storage, read> vertices: array<NaniteVertex>;
@group(0) @binding(4) var<storage, read> packed_indices: array<u32>;
@group(0) @binding(5) var<storage, read> visible_clusters: array<VisibleCluster>;
@group(0) @binding(6) var<storage, read> depth_buf: array<u32>;
@group(0) @binding(7) var<storage, read> vis_buf: array<u32>;
@group(0) @binding(8) var<storage, read> overdraw_buf: array<u32>;
@group(0) @binding(9) var output_tex: texture_storage_2d<rgba8unorm, write>;

fn instance_matrix(inst: NaniteInstance) -> mat4x4<f32> {
    return mat4x4<f32>(inst.model_col0, inst.model_col1, inst.model_col2, inst.model_col3);
}

fn edge_fn(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> f32 {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

fn hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = (x >> 16u) ^ x;
    return x;
}

// UE5 Nanite-style vibrant pastel hash color from cluster/triangle/instance ID
fn nanite_pastel_color(id: u32) -> vec3<f32> {
    let h = hash_u32(id + 17u);
    let hue = f32(h & 0xFFFFu) / 65535.0;
    let sat = 0.56 + 0.28 * (f32((h >> 16u) & 0xFFu) / 255.0);
    let val = 0.68 + 0.26 * (f32((h >> 24u) & 0xFFu) / 255.0);
    let k = vec3<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0);
    let p = abs(fract(vec3<f32>(hue) + k) * 6.0 - 3.0);
    return val * mix(vec3<f32>(1.0), clamp(p - 1.0, vec3<f32>(0.0), vec3<f32>(1.0)), sat);
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sky_color(px: u32, py: u32, w: u32, h: u32) -> vec3<f32> {
    let v = 1.0 - (f32(py) + 0.5) / f32(h);
    let u_x = (f32(px) + 0.5) / f32(w) - 0.5;
    let zenith = vec3<f32>(0.11, 0.22, 0.42);
    let horizon = vec3<f32>(0.68, 0.77, 0.88);
    let ground = vec3<f32>(0.18, 0.20, 0.24);
    var col = select(mix(ground, horizon, clamp((v + 0.15) * 3.0, 0.0, 1.0)), mix(horizon, zenith, pow(clamp(v * 1.45, 0.0, 1.0), 0.7)), v > 0.35);
    // Warm sun glow near upper horizon
    let sun_glow = exp(-length(vec2<f32>(u_x - 0.22, v - 0.74)) * 5.0);
    col = col + vec3<f32>(1.0, 0.88, 0.65) * sun_glow * 0.45;
    return col;
}

// Fast 8-tap screen-space ambient occlusion directly on the Reverse-Z depth buffer
fn compute_ssao(px: i32, py: i32, w: i32, h: i32, center_z: f32) -> f32 {
    let offsets = array<vec2<i32>, 8>(
        vec2<i32>(3, 0), vec2<i32>(-3, 0), vec2<i32>(0, 3), vec2<i32>(0, -3),
        vec2<i32>(5, 5), vec2<i32>(-5, 5), vec2<i32>(5, -5), vec2<i32>(-5, -5)
    );
    var occ = 0.0;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let sx = clamp(px + offsets[i].x, 0, w - 1);
        let sy = clamp(py + offsets[i].y, 0, h - 1);
        let sz = bitcast<f32>(depth_buf[u32(sy) * u32(w) + u32(sx)]);
        // Reverse-Z: sz > center_z means neighbor is CLOSER than current pixel (occluding!)
        let diff = sz - center_z;
        if (diff > 0.00015 && diff < center_z * 0.35) {
            occ = occ + smoothstep(0.00015, center_z * 0.14, diff);
        }
    }
    return clamp(1.0 - (occ / 8.0) * 0.78, 0.22, 1.0);
}

// Screen-space contact shadow march toward screen-projected sun direction (early-exit on first hit!)
fn compute_contact_shadow(px: i32, py: i32, w: i32, h: i32, center_z: f32) -> f32 {
    let sun_step = normalize(vec2<f32>(u.sun_dir_intensity.x + 0.35, -max(u.sun_dir_intensity.y, 0.25)));
    let max_z = center_z * 1.45;
    let dz = center_z * 0.004;
    for (var s = 1; s <= 10; s = s + 1) {
        let sx = clamp(px + i32(sun_step.x * f32(s) * 2.2), 0, w - 1);
        let sy = clamp(py + i32(sun_step.y * f32(s) * 2.2), 0, h - 1);
        let sz = bitcast<f32>(depth_buf[u32(sy) * u32(w) + u32(sx)]);
        let expected_z = center_z + f32(s) * dz;
        if (sz > expected_z + 0.0002 && sz < max_z) {
            return 0.38;
        }
    }
    return 1.0;
}

@compute @workgroup_size(8, 8)
fn cs_shade_visbuffer(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.viewport_flags.x;
    let h = u.viewport_flags.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let idx = gid.y * w + gid.x;
    let vis = vis_buf[idx];
    let depth_z = bitcast<f32>(depth_buf[idx]);
    let vis_mode = u32(u.render_params.x + 0.5);

    if (vis == 0xFFFFFFFFu) {
        var bg: vec3<f32>;
        if (vis_mode == 0u) {
            bg = sky_color(gid.x, gid.y, w, h);
        } else if (vis_mode == 5u || vis_mode == 7u) {
            bg = vec3<f32>(0.05, 0.06, 0.08);
        } else {
            bg = vec3<f32>(0.11, 0.12, 0.14);
        }
        textureStore(output_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(bg, 1.0));
        return;
    }

    // Fast path for Overdraw & Depth debug views: skip all vertex/cluster/barycentric fetches!
    if (vis_mode == 5u) {
        let od = f32(overdraw_buf[idx]);
        let t = clamp((od - 1.0) / 10.0, 0.0, 1.0);
        let col = mix(vec3<f32>(0.08, 0.28, 0.78), mix(vec3<f32>(0.20, 0.88, 0.38), vec3<f32>(0.98, 0.22, 0.16), t), clamp(t * 2.0, 0.0, 1.0));
        textureStore(output_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(col, 1.0));
        return;
    }
    if (vis_mode == 7u) {
        let d_vis = clamp(pow(depth_z, 0.35), 0.0, 1.0);
        let col = vec3<f32>(d_vis, d_vis * 0.95, d_vis * 0.90);
        textureStore(output_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(col, 1.0));
        return;
    }

    let vis_slot = vis >> 7u;
    let tri_id = vis & 0x7Fu;
    let vc = visible_clusters[vis_slot];
    let inst = instances[vc.instance_idx];
    let c = clusters[vc.cluster_idx];
    let packed = packed_indices[c.mesh_slice.z + tri_id];
    let i0 = packed & 0xFFu;
    let i1 = (packed >> 8u) & 0xFFu;
    let i2 = (packed >> 16u) & 0xFFu;

    let v0 = vertices[c.mesh_slice.x + i0];
    let v1 = vertices[c.mesh_slice.x + i1];
    let v2 = vertices[c.mesh_slice.x + i2];

    let model = instance_matrix(inst);
    let wp0 = (model * vec4<f32>(v0.pos_u.xyz, 1.0)).xyz;
    let wp1 = (model * vec4<f32>(v1.pos_u.xyz, 1.0)).xyz;
    let wp2 = (model * vec4<f32>(v2.pos_u.xyz, 1.0)).xyz;

    let cp0 = u.view_proj * vec4<f32>(wp0, 1.0);
    let cp1 = u.view_proj * vec4<f32>(wp1, 1.0);
    let cp2 = u.view_proj * vec4<f32>(wp2, 1.0);

    let inv_w0 = 1.0 / max(cp0.w, 1e-4);
    let inv_w1 = 1.0 / max(cp1.w, 1e-4);
    let inv_w2 = 1.0 / max(cp2.w, 1e-4);

    let s0 = vec2<f32>((cp0.x * inv_w0 * 0.5 + 0.5) * f32(w), (0.5 - cp0.y * inv_w0 * 0.5) * f32(h));
    let s1 = vec2<f32>((cp1.x * inv_w1 * 0.5 + 0.5) * f32(w), (0.5 - cp1.y * inv_w1 * 0.5) * f32(h));
    let s2 = vec2<f32>((cp2.x * inv_w2 * 0.5 + 0.5) * f32(w), (0.5 - cp2.y * inv_w2 * 0.5) * f32(h));

    let p = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5);
    let area = edge_fn(s0, s1, s2);
    let safe_inv_area = select(1.0 / area, 0.0, abs(area) < 1e-6);
    var b0 = clamp(edge_fn(s1, s2, p) * safe_inv_area, 0.0, 1.0);
    var b1 = clamp(edge_fn(s2, s0, p) * safe_inv_area, 0.0, 1.0);
    var b2 = max(1.0 - b0 - b1, 0.0);

    // Perspective-correct barycentrics
    let pb0 = b0 * inv_w0;
    let pb1 = b1 * inv_w1;
    let pb2 = b2 * inv_w2;
    let pb_sum = max(pb0 + pb1 + pb2, 1e-8);
    let inv_pb = 1.0 / pb_sum;
    let bw0 = pb0 * inv_pb;
    let bw1 = pb1 * inv_pb;
    let bw2 = pb2 * inv_pb;

    let local_n = normalize(v0.norm_v.xyz * bw0 + v1.norm_v.xyz * bw1 + v2.norm_v.xyz * bw2);
    let world_n_base = normalize((model * vec4<f32>(local_n, 0.0)).xyz);

    var out_rgb: vec3<f32>;

    if (vis_mode == 1u) {
        // Clusters View Mode (signature UE5 Nanite pastel cluster mosaic + subtle shading)
        let base_c = nanite_pastel_color(vc.instance_idx * 977u + vc.cluster_idx * 31u);
        let ndl = 0.55 + 0.45 * max(dot(world_n_base, normalize(u.sun_dir_intensity.xyz)), 0.0);
        out_rgb = base_c * ndl;
    } else if (vis_mode == 2u) {
        // Micropolygon Triangles View Mode
        let base_c = nanite_pastel_color(vc.instance_idx * 131071u + vc.cluster_idx * 131u + tri_id);
        let ndl = 0.60 + 0.40 * max(dot(world_n_base, normalize(u.sun_dir_intensity.xyz)), 0.0);
        out_rgb = base_c * ndl;
    } else if (vis_mode == 3u) {
        // Hierarchical DAG LOD Level Heatmap (LOD 0 green -> LOD 1 cyan -> LOD 2 yellow -> LOD 3 orange -> LOD 4+ red)
        let lod = u32(c.error_data.z + 0.5);
        var lc: vec3<f32>;
        if (lod == 0u) {
            lc = vec3<f32>(0.22, 0.85, 0.36);
        } else if (lod == 1u) {
            lc = vec3<f32>(0.20, 0.78, 0.90);
        } else if (lod == 2u) {
            lc = vec3<f32>(0.95, 0.86, 0.24);
        } else if (lod == 3u) {
            lc = vec3<f32>(0.96, 0.52, 0.18);
        } else {
            lc = vec3<f32>(0.92, 0.22, 0.24);
        }
        let ndl = 0.55 + 0.45 * max(dot(world_n_base, normalize(u.sun_dir_intensity.xyz)), 0.0);
        out_rgb = lc * ndl;
    } else if (vis_mode == 4u) {
        // Dual Rasterizer Path View Mode (Steel Blue = Software Compute Micropolygon, Amber = Large-Tri HW Path)
        let rc = select(vec3<f32>(0.24, 0.62, 0.95), vec3<f32>(0.96, 0.62, 0.18), vc.raster_mode != 0u);
        let ndl = 0.55 + 0.45 * max(dot(world_n_base, normalize(u.sun_dir_intensity.xyz)), 0.0);
        out_rgb = rc * ndl;
    } else if (vis_mode == 6u) {
        // Smooth World Normals
        out_rgb = world_n_base * 0.5 + 0.5;
    } else if (vis_mode == 8u) {
        // Instanced Asset IDs
        let ic = nanite_pastel_color(vc.instance_idx * 73u + 5u);
        let ndl = 0.55 + 0.45 * max(dot(world_n_base, normalize(u.sun_dir_intensity.xyz)), 0.0);
        out_rgb = ic * ndl;
    } else {
        // Full Deferred Cook-Torrance PBR + Triplanar Detail + SSAO + Contact Shadows + Aerial Fog + ACES!
        let world_pos = wp0 * bw0 + wp1 * bw1 + wp2 * bw2;
        let bump_p = world_pos * 5.2;
        let bump = vec3<f32>(
            sin(bump_p.y * 2.1 + bump_p.z * 1.7) * 0.045,
            cos(bump_p.x * 1.9 - bump_p.z * 2.3) * 0.045,
            sin(bump_p.x * 2.4 + bump_p.y * 1.5) * 0.045,
        );
        let n = normalize(world_n_base + bump);

        let sun_dir = normalize(u.sun_dir_intensity.xyz);
        let sun_int = u.sun_dir_intensity.w;
        let view_dir = normalize(u.camera_pos.xyz - world_pos);
        let half_dir = normalize(sun_dir + view_dir);

        let albedo = inst.color_rough.rgb * (0.92 + 0.08 * sin(world_pos.x * 3.1 + world_pos.y * 4.3));
        let rough = clamp(inst.color_rough.w, 0.08, 0.95);
        let metallic = select(0.08, 0.78, inst.inst_meta.z == 1u);

        let ndl = max(dot(n, sun_dir), 0.0);
        let ndv = max(dot(n, view_dir), 0.02);
        let ndh = max(dot(n, half_dir), 0.0);
        let vdh = max(dot(view_dir, half_dir), 0.0);

        // GGX Microfacet Specular BRDF
        let a = rough * rough;
        let a2 = a * a;
        let denom = ndh * ndh * (a2 - 1.0) + 1.0;
        let dist_ggx = a2 / max(3.14159265 * denom * denom, 1e-5);
        let f0 = mix(vec3<f32>(0.04), albedo, metallic);
        let om_vdh = 1.0 - vdh;
        let om_vdh2 = om_vdh * om_vdh;
        let fresnel = f0 + (1.0 - f0) * (om_vdh2 * om_vdh2 * om_vdh);
        let k = (rough + 1.0) * (rough + 1.0) * 0.125;
        let g_v = ndv / (ndv * (1.0 - k) + k);
        let g_l = ndl / (ndl * (1.0 - k) + k);
        let spec = (dist_ggx * fresnel * g_v * g_l) / max(4.0 * ndv * ndl, 0.05);
        let kd = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);
        let diff = kd * albedo * 0.318309886;

        let ao = compute_ssao(i32(gid.x), i32(gid.y), i32(w), i32(h), depth_z);
        var shadow = 0.26;
        if (ndl > 0.04) {
            shadow = compute_contact_shadow(i32(gid.x), i32(gid.y), i32(w), i32(h), depth_z);
        }

        let sun_col = vec3<f32>(1.15, 0.96, 0.74) * (sun_int * 0.88);
        let direct = (diff + spec) * sun_col * ndl * shadow;

        // Deep cinematic hemisphere sky + warm bounced ground GI (high dynamic contrast!)
        let sky_hemi = mix(vec3<f32>(0.18, 0.14, 0.11), vec3<f32>(0.22, 0.36, 0.58), n.y * 0.5 + 0.5);
        let om_ndv = 1.0 - ndv;
        let rim = (om_ndv * om_ndv * om_ndv * sqrt(om_ndv)) * vec3<f32>(0.32, 0.44, 0.62) * (1.0 - rough * 0.55);
        let ambient = (albedo * sky_hemi * (1.0 - metallic * 0.55) + fresnel * sky_hemi * 0.65 + rim) * (ao * ao) * 0.42;

        var hdr = (direct + ambient) * (u.render_params.z * 0.92);

        // Subtle atmospheric aerial perspective haze for vast multi-million-triangle vistas
        let cam_dist = length(world_pos - u.camera_pos.xyz);
        let fog_t = 1.0 - exp(-cam_dist * 0.0046);
        let fog_col = vec3<f32>(0.34, 0.42, 0.54);
        hdr = mix(hdr, fog_col, clamp(fog_t * 0.46, 0.0, 0.44));

        let mapped = aces_tonemap(hdr);
        out_rgb = pow(mapped, vec3<f32>(1.0 / 2.2));
    }

    textureStore(output_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}
"#;
