//! Pure-Rust CPU Nanite Virtualized Geometry Reference & Fallback Rasterizer.
//!
//! Mirrors the exact GPU Nanite algorithm (monotonic DAG LOD cut, 6-plane frustum culling,
//! normal-cone backface culling, dual SW/HW classification, Reverse-Z depth & Visibility Buffer
//! rasterization, and deferred Visibility Buffer material shading across all 9 visualization modes).
//! Used as an automatic fallback when no WebGPU/GPU adapter is present and for deterministic testing.

use crate::scenes::NaniteScene;
use crate::types::{
    NaniteCamera, NaniteRenderConfig, NaniteTelemetry, NaniteVisibleCluster,
    NaniteVisualizationMode, dot3, len3, mul_mat4_point, mul_mat4_vec4, normalize3, sub3,
};

#[inline]
fn edge_fn(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x = ((x >> 16) ^ x).wrapping_mul(0x045d_9f3b);
    x = ((x >> 16) ^ x).wrapping_mul(0x045d_9f3b);
    (x >> 16) ^ x
}

#[inline]
fn nanite_pastel_color(id: u32) -> [f32; 3] {
    let h = hash_u32(id.wrapping_add(17));
    let hue = (h & 0xFFFF) as f32 / 65535.0;
    let sat = 0.56 + 0.28 * (((h >> 16) & 0xFF) as f32 / 255.0);
    let val = 0.68 + 0.26 * (((h >> 24) & 0xFF) as f32 / 255.0);
    let k = [1.0_f32, 2.0 / 3.0, 1.0 / 3.0];
    let mut rgb = [0.0_f32; 3];
    for i in 0..3 {
        let p = ((hue + k[i]).fract() * 6.0 - 3.0).abs();
        let c = (p - 1.0).clamp(0.0, 1.0);
        rgb[i] = val * (1.0 + (c - 1.0) * sat);
    }
    rgb
}

#[inline]
fn aces_tonemap(x: [f32; 3]) -> [f32; 3] {
    let f = |v: f32| {
        let num = v * (2.51 * v + 0.03);
        let den = v * (2.43 * v + 0.59) + 0.14;
        (num / den).clamp(0.0, 1.0)
    };
    [f(x[0]), f(x[1]), f(x[2])]
}

#[inline]
fn instance_matrix(inst: &crate::types::NaniteInstance) -> [[f32; 4]; 4] {
    [
        inst.model_col0,
        inst.model_col1,
        inst.model_col2,
        inst.model_col3,
    ]
}

#[inline]
fn instance_max_scale(inst: &crate::types::NaniteInstance) -> f32 {
    let sx = len3([inst.model_col0[0], inst.model_col0[1], inst.model_col0[2]]);
    let sy = len3([inst.model_col1[0], inst.model_col1[1], inst.model_col1[2]]);
    let sz = len3([inst.model_col2[0], inst.model_col2[1], inst.model_col2[2]]);
    sx.max(sy).max(sz)
}

#[inline]
fn sphere_in_frustum(planes: &[[f32; 4]; 6], center: [f32; 3], radius: f32) -> bool {
    for p in planes {
        if p[0] * center[0] + p[1] * center[1] + p[2] * center[2] + p[3] < -radius {
            return false;
        }
    }
    true
}

/// Render one frame of `scene` on the CPU using the exact Nanite cluster DAG + Visibility Buffer algorithm.
pub fn render_cpu_nanite(
    scene: &NaniteScene,
    render_cam: &NaniteCamera,
    cull_cam: &NaniteCamera,
    config: &NaniteRenderConfig,
    w: u32,
    h: u32,
) -> (Vec<u8>, NaniteTelemetry) {
    let w = w.max(64);
    let h = h.max(64);
    let aspect = w as f32 / h as f32;
    let view_proj = render_cam.view_proj_reverse_z(aspect);
    let planes = cull_cam.frustum_planes(aspect);
    let eye = render_cam.eye_position();
    let cull_eye = cull_cam.eye_position();
    let fov_rad = render_cam.fov_y_deg.clamp(15.0, 110.0).to_radians();
    let fov_scale_px = (0.5 * h as f32) / (0.5 * fov_rad).tan();
    let err_thresh = config.pixel_error_threshold.max(0.1);

    let mut visible_instances = 0u32;
    let mut candidate_clusters = 0u32;
    let mut visible_sw_clusters = 0u32;
    let mut visible_hw_clusters = 0u32;
    let mut culled_frustum = 0u32;
    let mut culled_backface = 0u32;
    let mut culled_lod = 0u32;
    let mut rendered_triangles = 0u32;

    let mut visible_list: Vec<NaniteVisibleCluster> = Vec::with_capacity(4096);

    for (inst_idx, inst) in scene.instances.iter().enumerate() {
        let wb = inst.world_bounds;
        if config.enable_frustum_culling
            && !sphere_in_frustum(&planes, [wb[0], wb[1], wb[2]], wb[3])
        {
            culled_frustum += inst.meta[1];
            continue;
        }
        visible_instances += 1;

        let model = instance_matrix(inst);
        let max_scale = instance_max_scale(inst);
        let cluster_offset = inst.meta[0] as usize;
        let cluster_count = inst.meta[1] as usize;

        for ci in 0..cluster_count {
            let cidx = cluster_offset + ci;
            let c = &scene.clusters[cidx];
            candidate_clusters += 1;

            // Monotonic DAG LOD cut
            let self_c =
                mul_mat4_point(&model, [c.lod_bounds[0], c.lod_bounds[1], c.lod_bounds[2]]);
            let self_r = c.lod_bounds[3] * max_scale;
            let self_d = (len3(sub3(self_c, cull_eye)) - self_r).max(0.15);
            let self_err = if c.error_data[0] >= 1e18 {
                1e18
            } else {
                (c.error_data[0] * max_scale / self_d) * fov_scale_px
            };

            let par_c = mul_mat4_point(
                &model,
                [
                    c.parent_lod_bounds[0],
                    c.parent_lod_bounds[1],
                    c.parent_lod_bounds[2],
                ],
            );
            let par_r = c.parent_lod_bounds[3] * max_scale;
            let par_d = (len3(sub3(par_c, cull_eye)) - par_r).max(0.15);
            let par_err = if c.error_data[1] >= 1e18 {
                1e18
            } else {
                (c.error_data[1] * max_scale / par_d) * fov_scale_px
            };

            if !(self_err <= err_thresh && par_err > err_thresh) {
                culled_lod += 1;
                continue;
            }

            let world_c = mul_mat4_point(
                &model,
                [c.bounds_sphere[0], c.bounds_sphere[1], c.bounds_sphere[2]],
            );
            let world_r = c.bounds_sphere[3] * max_scale;

            if config.enable_frustum_culling && !sphere_in_frustum(&planes, world_c, world_r) {
                culled_frustum += 1;
                continue;
            }

            if config.enable_cone_culling && c.cone_axis_cutoff[3] < 1.05 {
                let ax = mul_mat4_vec4(
                    &model,
                    [
                        c.cone_axis_cutoff[0],
                        c.cone_axis_cutoff[1],
                        c.cone_axis_cutoff[2],
                        0.0,
                    ],
                );
                let world_axis = normalize3([ax[0], ax[1], ax[2]]);
                let view_vec = sub3(world_c, cull_eye);
                let view_dist = len3(view_vec);
                if view_dist > world_r * 1.15 {
                    let cutoff = c.cone_axis_cutoff[3] + (world_r / view_dist);
                    if dot3(
                        [
                            view_vec[0] / view_dist,
                            view_vec[1] / view_dist,
                            view_vec[2] / view_dist,
                        ],
                        world_axis,
                    ) >= cutoff
                    {
                        culled_backface += 1;
                        continue;
                    }
                }
            }

            let dist = (len3(sub3(world_c, eye)) - world_r).max(0.2);
            let cluster_px = (2.0 * world_r / dist) * fov_scale_px;
            let avg_tri_px = cluster_px / (c.mesh_slice[3].max(1) as f32).sqrt();
            let raster_mode = if avg_tri_px <= config.sw_hw_threshold_px && dist > world_r * 1.35 {
                visible_sw_clusters += 1;
                0
            } else {
                visible_hw_clusters += 1;
                1
            };
            rendered_triangles += c.mesh_slice[3];
            visible_list.push(NaniteVisibleCluster {
                instance_idx: inst_idx as u32,
                cluster_idx: cidx as u32,
                raster_mode,
                pad: 0,
            });
        }
    }

    let pixel_count = (w as usize) * (h as usize);
    let mut depth_buf = vec![0.0_f32; pixel_count];
    let mut vis_buf = vec![u32::MAX; pixel_count];
    let mut overdraw_buf = vec![0u32; pixel_count];
    let mut sh_screen = [[0.0_f32; 4]; 64];
    let mut sh_valid = [false; 64];

    for (vis_slot, vc) in visible_list.iter().enumerate() {
        let inst = &scene.instances[vc.instance_idx as usize];
        let c = &scene.clusters[vc.cluster_idx as usize];
        let model = instance_matrix(inst);
        let vert_offset = c.mesh_slice[0] as usize;
        let vert_count = (c.mesh_slice[1] as usize).min(64);
        for lv in 0..vert_count {
            let v = &scene.vertices[vert_offset + lv];
            let wp = mul_mat4_point(&model, [v.pos_u[0], v.pos_u[1], v.pos_u[2]]);
            let clip = mul_mat4_vec4(&view_proj, [wp[0], wp[1], wp[2], 1.0]);
            if clip[3] > 0.02 {
                let inv_w = 1.0 / clip[3];
                let sx = (clip[0] * inv_w * 0.5 + 0.5) * w as f32;
                let sy = (0.5 - clip[1] * inv_w * 0.5) * h as f32;
                let sz = (clip[2] * inv_w).clamp(0.0, 1.0);
                sh_screen[lv] = [sx, sy, sz, inv_w];
                sh_valid[lv] = true;
            } else {
                sh_valid[lv] = false;
            }
        }

        let tri_offset = c.mesh_slice[2] as usize;
        let tri_count = c.mesh_slice[3] as usize;
        for tri_id in 0..tri_count {
            let packed = scene.packed_indices[tri_offset + tri_id];
            let i0 = (packed & 0xFF) as usize;
            let i1 = ((packed >> 8) & 0xFF) as usize;
            let i2 = ((packed >> 16) & 0xFF) as usize;
            if !sh_valid[i0] || !sh_valid[i1] || !sh_valid[i2] {
                continue;
            }
            let p0 = sh_screen[i0];
            let p1 = sh_screen[i1];
            let p2 = sh_screen[i2];
            let area = edge_fn([p0[0], p0[1]], [p1[0], p1[1]], [p2[0], p2[1]]);
            if area >= -1e-5 {
                continue;
            }

            let min_x = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as i32;
            let min_y = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as i32;
            let max_x = p0[0].max(p1[0]).max(p2[0]).ceil().min(w as f32 - 1.0) as i32;
            let max_y = p0[1].max(p1[1]).max(p2[1]).ceil().min(h as f32 - 1.0) as i32;
            if min_x > max_x || min_y > max_y {
                continue;
            }

            let inv_area = 1.0 / area;
            let payload = ((vis_slot as u32) << 7) | ((tri_id as u32) & 0x7F);

            for py in min_y..=max_y {
                for px in min_x..=max_x {
                    let pt = [px as f32 + 0.5, py as f32 + 0.5];
                    let w0 = edge_fn([p1[0], p1[1]], [p2[0], p2[1]], pt);
                    let w1 = edge_fn([p2[0], p2[1]], [p0[0], p0[1]], pt);
                    let w2 = edge_fn([p0[0], p0[1]], [p1[0], p1[1]], pt);
                    if w0 <= 0.0 && w1 <= 0.0 && w2 <= 0.0 {
                        let b0 = w0 * inv_area;
                        let b1 = w1 * inv_area;
                        let b2 = 1.0 - b0 - b1;
                        let z = (b0 * p0[2] + b1 * p1[2] + b2 * p2[2]).clamp(0.0, 1.0);
                        let idx = (py as usize) * (w as usize) + (px as usize);
                        overdraw_buf[idx] = overdraw_buf[idx].saturating_add(1);
                        if z > depth_buf[idx] {
                            depth_buf[idx] = z;
                            vis_buf[idx] = payload;
                        }
                    }
                }
            }
        }
    }

    // Deferred Visibility Buffer shading pass (1 eval per pixel)
    let elev = config.sun_elevation_deg.to_radians();
    let azim = config.sun_azimuth_deg.to_radians();
    let sun_dir = normalize3([
        elev.cos() * azim.cos(),
        elev.sin().max(0.1),
        elev.cos() * azim.sin(),
    ]);
    let mut pixels = vec![0u8; pixel_count * 4];

    for py in 0..h {
        for px in 0..w {
            let idx = (py as usize) * (w as usize) + (px as usize);
            let vis = vis_buf[idx];
            let rgb = if vis == u32::MAX {
                if config.vis_mode == NaniteVisualizationMode::LitPbr {
                    let v = 1.0 - (py as f32 + 0.5) / h as f32;
                    let t = (v * 1.45).clamp(0.0, 1.0).powf(0.7);
                    [
                        0.68 + (0.11 - 0.68) * t,
                        0.77 + (0.22 - 0.77) * t,
                        0.88 + (0.42 - 0.88) * t,
                    ]
                } else {
                    [0.11, 0.12, 0.14]
                }
            } else {
                let vis_slot = (vis >> 7) as usize;
                let tri_id = (vis & 0x7F) as usize;
                let vc = visible_list[vis_slot];
                let inst = &scene.instances[vc.instance_idx as usize];
                let c = &scene.clusters[vc.cluster_idx as usize];
                let packed = scene.packed_indices[c.mesh_slice[2] as usize + tri_id];
                let v0 = &scene.vertices[c.mesh_slice[0] as usize + (packed & 0xFF) as usize];
                let v1 =
                    &scene.vertices[c.mesh_slice[0] as usize + ((packed >> 8) & 0xFF) as usize];
                let v2 =
                    &scene.vertices[c.mesh_slice[0] as usize + ((packed >> 16) & 0xFF) as usize];
                let model = instance_matrix(inst);
                let wp0 = mul_mat4_point(&model, [v0.pos_u[0], v0.pos_u[1], v0.pos_u[2]]);
                let wp1 = mul_mat4_point(&model, [v1.pos_u[0], v1.pos_u[1], v1.pos_u[2]]);
                let wp2 = mul_mat4_point(&model, [v2.pos_u[0], v2.pos_u[1], v2.pos_u[2]]);
                let n0 = [
                    (v0.norm_v[0] + v1.norm_v[0] + v2.norm_v[0]) / 3.0,
                    (v0.norm_v[1] + v1.norm_v[1] + v2.norm_v[1]) / 3.0,
                    (v0.norm_v[2] + v1.norm_v[2] + v2.norm_v[2]) / 3.0,
                ];
                let wn4 = mul_mat4_vec4(&model, [n0[0], n0[1], n0[2], 0.0]);
                let wn = normalize3([wn4[0], wn4[1], wn4[2]]);
                let ndl = dot3(wn, sun_dir).max(0.0);

                match config.vis_mode {
                    NaniteVisualizationMode::Clusters => {
                        let base = nanite_pastel_color(
                            vc.instance_idx
                                .wrapping_mul(977)
                                .wrapping_add(vc.cluster_idx.wrapping_mul(31)),
                        );
                        let s = 0.55 + 0.45 * ndl;
                        [base[0] * s, base[1] * s, base[2] * s]
                    }
                    NaniteVisualizationMode::Triangles => {
                        let base = nanite_pastel_color(
                            vc.instance_idx
                                .wrapping_mul(131_071)
                                .wrapping_add(vc.cluster_idx.wrapping_mul(131))
                                .wrapping_add(tri_id as u32),
                        );
                        let s = 0.60 + 0.40 * ndl;
                        [base[0] * s, base[1] * s, base[2] * s]
                    }
                    NaniteVisualizationMode::LodLevel => {
                        let lod = (c.error_data[2] + 0.5) as u32;
                        let lc = match lod {
                            0 => [0.22, 0.85, 0.36],
                            1 => [0.20, 0.78, 0.90],
                            2 => [0.95, 0.86, 0.24],
                            3 => [0.96, 0.52, 0.18],
                            _ => [0.92, 0.22, 0.24],
                        };
                        let s = 0.55 + 0.45 * ndl;
                        [lc[0] * s, lc[1] * s, lc[2] * s]
                    }
                    NaniteVisualizationMode::RasterizerPath => {
                        let rc = if vc.raster_mode != 0 {
                            [0.96, 0.62, 0.18]
                        } else {
                            [0.24, 0.62, 0.95]
                        };
                        let s = 0.55 + 0.45 * ndl;
                        [rc[0] * s, rc[1] * s, rc[2] * s]
                    }
                    NaniteVisualizationMode::Overdraw => {
                        let t = ((overdraw_buf[idx] as f32 - 1.0) / 10.0).clamp(0.0, 1.0);
                        [0.12 + 0.86 * t, 0.75 * (1.0 - t) + 0.2, 0.78 * (1.0 - t)]
                    }
                    NaniteVisualizationMode::WorldNormals => {
                        [wn[0] * 0.5 + 0.5, wn[1] * 0.5 + 0.5, wn[2] * 0.5 + 0.5]
                    }
                    NaniteVisualizationMode::HiZDepth => {
                        let d = depth_buf[idx].powf(0.35).clamp(0.0, 1.0);
                        [d, d * 0.95, d * 0.90]
                    }
                    NaniteVisualizationMode::Instances => {
                        let ic =
                            nanite_pastel_color(vc.instance_idx.wrapping_mul(73).wrapping_add(5));
                        let s = 0.55 + 0.45 * ndl;
                        [ic[0] * s, ic[1] * s, ic[2] * s]
                    }
                    NaniteVisualizationMode::LitPbr => {
                        let wp = [
                            (wp0[0] + wp1[0] + wp2[0]) / 3.0,
                            (wp0[1] + wp1[1] + wp2[1]) / 3.0,
                            (wp0[2] + wp1[2] + wp2[2]) / 3.0,
                        ];
                        let view_dir = normalize3(sub3(eye, wp));
                        let half_dir = normalize3([
                            sun_dir[0] + view_dir[0],
                            sun_dir[1] + view_dir[1],
                            sun_dir[2] + view_dir[2],
                        ]);
                        let spec = dot3(wn, half_dir).max(0.0).powf(24.0) * 0.35;
                        let amb = 0.24 + 0.16 * (wn[1] * 0.5 + 0.5);
                        let hdr = [
                            (inst.color_rough[0] * (ndl * 1.15 + amb) + spec) * config.exposure,
                            (inst.color_rough[1] * (ndl * 1.05 + amb) + spec) * config.exposure,
                            (inst.color_rough[2] * (ndl * 0.92 + amb * 1.1) + spec)
                                * config.exposure,
                        ];
                        let m = aces_tonemap(hdr);
                        [
                            m[0].powf(1.0 / 2.2),
                            m[1].powf(1.0 / 2.2),
                            m[2].powf(1.0 / 2.2),
                        ]
                    }
                }
            };

            let off = idx * 4;
            pixels[off] = (rgb[0].clamp(0.0, 1.0) * 255.0) as u8;
            pixels[off + 1] = (rgb[1].clamp(0.0, 1.0) * 255.0) as u8;
            pixels[off + 2] = (rgb[2].clamp(0.0, 1.0) * 255.0) as u8;
            pixels[off + 3] = 255;
        }
    }

    let telemetry = NaniteTelemetry {
        width: w,
        height: h,
        total_virtual_triangles: scene.total_virtual_triangles,
        total_instances: scene.instances.len() as u32,
        visible_instances,
        total_dag_clusters: scene.clusters.len() as u32,
        candidate_clusters,
        visible_sw_clusters,
        visible_hw_clusters,
        rendered_triangles,
        culled_frustum,
        culled_hiz: 0,
        culled_backface,
        culled_lod,
        render_ms: 0.0,
        smoothed_fps: 0.0,
        virtual_gtris_per_sec: 0.0,
        backend_label: "CPU Reference Nanite".to_owned(),
        adapter_name: "CPU Reference".to_owned(),
    };

    (pixels, telemetry)
}
