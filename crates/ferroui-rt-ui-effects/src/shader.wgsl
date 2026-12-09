// Algorithm: Real-time ray-traced UI effects compute shader supporting beveled 3D glass UI cards
// with Snell's law RGB chromatic dispersion, cursor-tracked 3D area-light soft ray-traced shadows,
// glossy desktop reflections, anisotropic brushed metallic UI controls, and emissive GI bounce.
// Time complexity: O(W * H * S) where S is the bounded shadow/reflection sample count per pixel.
// Space complexity: O(W * H) for the output RGBA8 texture plus one 64-byte uniform buffer.

struct UiRtUniforms {
    resolution_time_mode: vec4<f32>,  // (width, height, time, mode_as_f32)
    pointer_light: vec4<f32>,         // (ptr_x_ndc, ptr_y_ndc, light_z, light_radius)
    optics: vec4<f32>,                // (ior, dispersion, roughness, bevel)
    scene_params: vec4<f32>,          // (elevation, gi_intensity, animate_flag, aspect)
};

@group(0) @binding(0) var<uniform> u: UiRtUniforms;
@group(0) @binding(1) var output_tex: texture_storage_2d<rgba8unorm, write>;

fn sd_rounded_box(p: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - b + vec2<f32>(r, r);
    return min(max(q.x, q.y), 0.0) + length(max(q, vec2<f32>(0.0, 0.0))) - r;
}

// 3D beveled rounded-card height & normal from 2D SDF
fn card_surface(p: vec2<f32>, center: vec2<f32>, half_size: vec2<f32>, corner: f32, bevel: f32, thickness: f32) -> vec4<f32> {
    let lp = p - center;
    let d = sd_rounded_box(lp, half_size, corner);
    if (d > 0.0) {
        return vec4<f32>(0.0, 0.0, 1.0, -1.0);
    }
    let bev = max(bevel, 0.008);
    // Flat interior fast path: skips 4 finite-difference SDF evaluations across ~80% of each card!
    if (-d >= bev) {
        return vec4<f32>(0.0, 0.0, 1.0, thickness);
    }
    let eps = 0.0025;
    let gx = sd_rounded_box(lp + vec2<f32>(eps, 0.0), half_size, corner)
           - sd_rounded_box(lp - vec2<f32>(eps, 0.0), half_size, corner);
    let gy = sd_rounded_box(lp + vec2<f32>(0.0, eps), half_size, corner)
           - sd_rounded_box(lp - vec2<f32>(0.0, eps), half_size, corner);
    let grad = normalize(vec2<f32>(gx, gy) + vec2<f32>(1e-6, 0.0));
    let edge_t = clamp(-d / bev, 0.0, 1.0);
    let dome = sqrt(max(0.0, 1.0 - (1.0 - edge_t) * (1.0 - edge_t)));
    let slope = (1.0 - edge_t) * 1.15;
    let n = normalize(vec3<f32>(grad.x * slope, grad.y * slope, max(0.25, dome)));
    return vec4<f32>(n, dome * thickness);
}

// Procedural rich studio UI canvas behind the ray-traced floating glass / shadow elements
fn sample_studio_backdrop(uv: vec2<f32>, time: f32) -> vec3<f32> {
    // Deep studio grid canvas
    var col = mix(vec3<f32>(0.06, 0.075, 0.105), vec3<f32>(0.095, 0.115, 0.16), clamp(1.0 - uv.y * 0.85, 0.0, 1.0));

    // Fine engineering grid lines
    let grid_uv = uv * vec2<f32>(24.0, 15.0);
    let g = abs(fract(grid_uv - 0.5) - 0.5) / fwidth_approx(grid_uv);
    let line = 1.0 - clamp(min(g.x, g.y), 0.0, 1.0);
    col += vec3<f32>(0.04, 0.055, 0.08) * line * 0.45;

    // Colorful waveform / analytics curves behind glass so refraction & chromatic dispersion pop!
    let w1 = 0.50 + 0.16 * sin(uv.x * 8.5 + time * 0.9) * cos(uv.x * 3.1 - time * 0.4);
    let w2 = 0.52 + 0.14 * cos(uv.x * 6.2 - time * 0.7) * sin(uv.x * 2.4 + 0.8);
    let d1 = abs(uv.y - w1);
    let d2 = abs(uv.y - w2);
    col += vec3<f32>(0.08, 0.72, 1.0) * exp(-d1 * 55.0) * 1.15;
    col += vec3<f32>(0.96, 0.28, 0.62) * exp(-d2 * 55.0) * 1.05;

    // Vibrant gradient accent orbs behind the frosted/refractive panels
    let o1 = length(uv - vec2<f32>(0.26, 0.46));
    let o2 = length(uv - vec2<f32>(0.74, 0.54));
    let o3 = length(uv - vec2<f32>(0.50, 0.30));
    col += vec3<f32>(0.10, 0.52, 0.98) * exp(-o1 * o1 * 18.0) * 0.75;
    col += vec3<f32>(0.94, 0.36, 0.22) * exp(-o2 * o2 * 20.0) * 0.65;
    col += vec3<f32>(0.20, 0.86, 0.58) * exp(-o3 * o3 * 22.0) * 0.50;

    // Crisp horizontal UI bar accents embedded in the backdrop
    for (var i = 0; i < 4; i = i + 1) {
        let by = 0.22 + f32(i) * 0.18;
        let bar_d = sd_rounded_box(uv - vec2<f32>(0.5, by), vec2<f32>(0.36, 0.012), 0.006);
        if (bar_d < 0.0) {
            let fill = smoothstep(0.14, 0.86, uv.x);
            let tint = mix(vec3<f32>(0.18, 0.65, 1.0), vec3<f32>(0.76, 0.34, 0.98), fill);
            col = mix(col, tint * 0.55, 0.45);
        }
    }
    return col;
}

fn fwidth_approx(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(0.035, 0.035);
}

// Studio HDRI softbox environment map for real metallic & Fresnel reflections
fn sample_studio_env(dir: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir);
    let up = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
    var env = mix(vec3<f32>(0.04, 0.05, 0.07), vec3<f32>(0.18, 0.24, 0.36), up);
    // Overhead key softbox
    let sb1 = smoothstep(0.72, 0.92, dot(d, normalize(vec3<f32>(-0.35, 0.68, 0.64))));
    let sb2 = smoothstep(0.78, 0.95, dot(d, normalize(vec3<f32>(0.55, 0.35, 0.75))));
    let rim = smoothstep(0.80, 0.96, dot(d, normalize(vec3<f32>(0.0, -0.45, 0.89))));
    env += vec3<f32>(1.65, 1.72, 1.85) * sb1;
    env += vec3<f32>(0.35, 0.88, 1.45) * sb2;
    env += vec3<f32>(1.15, 0.62, 0.32) * rim * 0.6;
    return env;
}

// Exact ray-plane intersection from point `ro` along `rd` against a floating card at `z = elev`
fn ray_hits_card(ro: vec3<f32>, rd: vec3<f32>, center: vec2<f32>, half_size: vec2<f32>, corner: f32, elev: f32) -> bool {
    if (rd.z <= 1e-4) {
        return false;
    }
    let t = (elev - ro.z) / rd.z;
    if (t <= 0.0 || t >= 1.0) {
        return false;
    }
    let hit_xy = ro.xy + rd.xy * t;
    return sd_rounded_box(hit_xy - center, half_size, corner) < 0.0;
}

// 12-sample stratified disk soft shadow against the 3 floating UI cards
fn trace_ui_soft_shadow(p: vec2<f32>, light_pos: vec3<f32>, light_radius: f32, elev: f32) -> f32 {
    let ro = vec3<f32>(p, 0.0);
    var lit = 0.0;
    let samples = 12;
    for (var i = 0; i < samples; i = i + 1) {
        let fi = f32(i);
        let angle = fi * 2.39996323;
        let rad = sqrt((fi + 0.5) / f32(samples)) * light_radius;
        let lpt = light_pos + vec3<f32>(cos(angle) * rad, sin(angle) * rad, 0.0);
        let rd = lpt - ro;
        var blocked = false;
        if (ray_hits_card(ro, rd, vec2<f32>(-0.46, 0.05), vec2<f32>(0.24, 0.30), 0.045, elev)) {
            blocked = true;
        } else if (ray_hits_card(ro, rd, vec2<f32>(0.02, -0.02), vec2<f32>(0.22, 0.28), 0.045, elev * 1.25)) {
            blocked = true;
        } else if (ray_hits_card(ro, rd, vec2<f32>(0.48, 0.04), vec2<f32>(0.22, 0.26), 0.045, elev * 0.85)) {
            blocked = true;
        }
        if (!blocked) {
            lit += 1.0;
        }
    }
    return lit / f32(samples);
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// =============================================================================
// MODE 4: 3D SPECTRAL RAY-TRACED FERROFLUID CRYSTAL GLASS BENTO TABLET
// =============================================================================

const FERRO_HX: f32 = 1.00;
const FERRO_HZ: f32 = 1.07;
const FERRO_HY: f32 = 0.124;

fn ferro_smin(a: f32, b: f32, k: f32) -> f32 {
    let h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

fn ferro_smax(a: f32, b: f32, k: f32) -> f32 {
    return -ferro_smin(-a, -b, k);
}

fn ferro_bevel_extrude(d_xz: f32, d_y: f32, r: f32) -> f32 {
    let q = vec2<f32>(d_xz + r, d_y + r);
    return min(max(q.x, q.y), 0.0) + length(max(q, vec2<f32>(0.0, 0.0))) - r;
}

fn ferro_round_cone(p: vec3<f32>, h: f32, r1: f32, r2: f32) -> f32 {
    let b = (r1 - r2) / h;
    let a = sqrt(max(1.0 - b * b, 1e-4));
    let q = vec2<f32>(length(p.xz), p.y);
    let k = dot(q, vec2<f32>(-b, a));
    if (k < 0.0) {
        return length(q) - r1;
    }
    if (k > a * h) {
        return length(q - vec2<f32>(0.0, h)) - r2;
    }
    return dot(q, vec2<f32>(a, b)) - r1;
}

fn ferro_inv_smooth(lo: f32, hi: f32, x: f32) -> f32 {
    return 1.0 - smoothstep(lo, hi, x);
}

// Broad, sculptural radial surface-tension fluted waves radiating from the ferrofluid cluster
// across C_top, L2, R3, and ALL the way down C_bot (staying cleanly flat at the outer crystal walls!)
fn ferro_ripple_height(xz: vec2<f32>, anim_t: f32, spike_scale: f32) -> f32 {
    if (abs(xz.x) >= 0.94 || abs(xz.y) >= 1.02) {
        return 0.0;
    }
    let dp = xz - vec2<f32>(0.012, 0.035);
    // Elliptical reach extended along Z so bold radial petals sweep across both C_top AND C_bot!
    let ex = dp.x * 1.1627907;
    let ey = dp.y * 0.9433962;
    let r_ell2 = ex * ex + ey * ey;
    if (r_ell2 >= 0.9216 || r_ell2 <= 0.0025) {
        return 0.0;
    }
    let r_ell = sqrt(r_ell2);
    let edge_guard = ferro_inv_smooth(0.84, 0.94, abs(xz.x)) * ferro_inv_smooth(0.92, 1.02, abs(xz.y));
    let moat = -0.018 * ferro_inv_smooth(0.28, 0.76, r_ell) * smoothstep(0.05, 0.22, r_ell) * edge_guard;
    let r_env = ferro_inv_smooth(0.32, 0.96, r_ell) * smoothstep(0.08, 0.24, r_ell) * edge_guard;
    if (r_env <= 1e-5) {
        return moat * spike_scale;
    }
    let ang = atan2(dp.y, dp.x);
    // 13 broad sculptural petals with gentle organic angular modulation (silky smooth liquid-lens optics!)
    let ang_warp = ang + 0.08 * sin(4.0 * ang + 0.60);
    let fluted = 0.78 * cos(13.0 * ang_warp + 0.15 + anim_t * 0.40)
               + 0.22 * cos(7.0 * ang - 0.85);
    return (fluted * r_env * 0.064 + moat) * spike_scale;
}

// Raised molded crystal glass bento tile (delicate glowing glass rim + clean clear flat pane)
fn ferro_tile_sdf(
    p: vec3<f32>,
    u0: f32,
    u1: f32,
    v0: f32,
    v1: f32,
    corner_r: f32,
    height: f32,
    rim_w: f32,
    dish: f32,
    y_base: f32,
) -> f32 {
    let x0 = u0 * 2.0 - 1.0;
    let x1 = u1 * 2.0 - 1.0;
    let z0 = (v0 * 2.0 - 1.0) * FERRO_HZ;
    let z1 = (v1 * 2.0 - 1.0) * FERRO_HZ;
    let c = vec2<f32>((x0 + x1) * 0.5, (z0 + z1) * 0.5);
    let h = vec2<f32>((x1 - x0) * 0.5, (z1 - z0) * 0.5);
    let d2 = sd_rounded_box(p.xz - c, h, min(corner_r, min(h.x, h.y)));
    let mid_y = y_base + height * 0.5 - 0.015;
    let half_h = height * 0.5 + 0.015;
    let d_outer = ferro_bevel_extrude(d2, abs(p.y - mid_y) - half_h, 0.0075);
    if (dish <= 0.0005) {
        return d_outer;
    }
    let y_well = y_base + height - dish;
    let d_cut = ferro_bevel_extrude(d2 + rim_w, y_well - p.y, 0.0045);
    return ferro_smax(d_outer, -d_cut, 0.003);
}

// Exact dynamic-radius-pruned Rosensweig spire contribution (zero stack array, zero register spill!)
fn ferro_add_spike(
    d_cur: f32,
    p: vec3<f32>,
    y_origin: f32,
    sx: f32,
    sz: f32,
    sh_base: f32,
    sr: f32,
    phase: f32,
    anim_t: f32,
    spike_scale: f32,
) -> f32 {
    let dx = p.x - sx;
    let dz = p.z - sz;
    let r1 = sr * 1.04;
    // Exact lower-bound pruning: if horizontal distance exceeds current d + smin radius (0.058),
    // ferro_smin(d_cur, ds, 0.058) is mathematically identical to d_cur!
    let lim = max(d_cur, 0.0) + r1 + 0.059;
    if (dx * dx + dz * dz >= lim * lim) {
        return d_cur;
    }
    let pulse = select(1.0, 1.0 + 0.08 * sin(anim_t * 2.0 + phase), anim_t > 0.0001);
    let sh = sh_base * spike_scale * pulse;
    let tip_r = mix(0.030, 0.038, clamp(0.28 - sh_base, 0.0, 1.0));
    let ds = ferro_round_cone(vec3<f32>(dx, p.y - y_origin, dz), sh, r1, tip_r);
    return ferro_smin(d_cur, ds, 0.058);
}

// 23 cleanly separated, sculptural Rosensweig ferrofluid spires matching the exact reference crown!
fn ferro_union_spikes(d_slab: f32, p: vec3<f32>, y_base: f32, anim_t: f32, spike_scale: f32) -> f32 {
    // Tight 3D AABB early-out around the 23-spike crown (returns exact outer box distance!)
    let y_origin = y_base - 0.028;
    let box_center = vec3<f32>(0.028, y_origin + 0.17 * spike_scale, 0.055);
    let box_half = vec3<f32>(0.535, 0.21 * spike_scale + 0.06, 0.545);
    let q_box = abs(p - box_center) - box_half;
    let b_dist = length(max(q_box, vec3<f32>(0.0, 0.0, 0.0))) + min(max(q_box.x, max(q_box.y, q_box.z)), 0.0);
    if (b_dist >= max(d_slab, 0.0) + 0.069) {
        return d_slab;
    }
    if (b_dist > 0.12) {
        return min(d_slab, b_dist);
    }

    var d: f32 = 1000.0;

    // 23-spike crown evaluated with exact dynamic-radius pruning (no z-band overshoot!)
    d = ferro_add_spike(d, p, y_origin, -0.295, -0.220, 0.240, 0.112, 0.00, anim_t, spike_scale);
    d = ferro_add_spike(d, p, y_origin, -0.130, -0.330, 0.295, 0.118, 1.23, anim_t, spike_scale);
    d = ferro_add_spike(d, p, y_origin,  0.085, -0.340, 0.305, 0.120, 2.46, anim_t, spike_scale);
    d = ferro_add_spike(d, p, y_origin,  0.280, -0.260, 0.275, 0.114, 3.69, anim_t, spike_scale);

    d = ferro_add_spike(d, p, y_origin, -0.360, -0.035, 0.205, 0.105, 4.92, anim_t, spike_scale);
    d = ferro_add_spike(d, p, y_origin, -0.190, -0.110, 0.280, 0.115, 6.15, anim_t, spike_scale);
    d = ferro_add_spike(d, p, y_origin,  0.005, -0.140, 0.300, 0.118, 7.38, anim_t, spike_scale);
    d = ferro_add_spike(d, p, y_origin,  0.205, -0.100, 0.295, 0.116, 8.61, anim_t, spike_scale);
    d = ferro_add_spike(d, p, y_origin,  0.375, -0.050, 0.230, 0.108, 9.84, anim_t, spike_scale);

    d = ferro_add_spike(d, p, y_origin, -0.300,  0.135, 0.210, 0.106, 11.07, anim_t, spike_scale);
    d = ferro_add_spike(d, p, y_origin, -0.105,  0.075, 0.290, 0.118, 12.30, anim_t, spike_scale);
    d = ferro_add_spike(d, p, y_origin,  0.100,  0.080, 0.285, 0.118, 13.53, anim_t, spike_scale);
    d = ferro_add_spike(d, p, y_origin,  0.300,  0.110, 0.255, 0.112, 14.76, anim_t, spike_scale);
    d = ferro_add_spike(d, p, y_origin,  0.435,  0.165, 0.170, 0.098, 15.99, anim_t, spike_scale);

    d = ferro_add_spike(d, p, y_origin, -0.220,  0.295, 0.190, 0.104, 17.22, anim_t, spike_scale);
    d = ferro_add_spike(d, p, y_origin, -0.025,  0.235, 0.250, 0.112, 18.45, anim_t, spike_scale);
    d = ferro_add_spike(d, p, y_origin,  0.185,  0.255, 0.240, 0.110, 19.68, anim_t, spike_scale);
    d = ferro_add_spike(d, p, y_origin,  0.340,  0.305, 0.190, 0.104, 20.91, anim_t, spike_scale);

    d = ferro_add_spike(d, p, y_origin, -0.125,  0.395, 0.140, 0.096, 22.14, anim_t, spike_scale);
    d = ferro_add_spike(d, p, y_origin,  0.065,  0.390, 0.160, 0.098, 23.37, anim_t, spike_scale);
    d = ferro_add_spike(d, p, y_origin,  0.235,  0.415, 0.135, 0.094, 24.60, anim_t, spike_scale);
    d = ferro_add_spike(d, p, y_origin, -0.380,  0.195, 0.125, 0.092, 25.83, anim_t, spike_scale);
    d = ferro_add_spike(d, p, y_origin,  0.020,  0.480, 0.105, 0.088, 27.06, anim_t, spike_scale);
    return ferro_smin(d_slab, d, 0.068);
}

// Fast exact analytic slab SDF used for the lower crystal volume (p.y <= -0.02, zero ripples/tiles/spikes!)
fn ferro_map_slab_only(p: vec3<f32>, bevel_scale: f32) -> f32 {
    let d_xz = sd_rounded_box(p.xz, vec2<f32>(FERRO_HX, FERRO_HZ), 0.086);
    let r_bev = clamp(0.017 * bevel_scale, 0.008, 0.028);
    return ferro_bevel_extrude(d_xz, abs(p.y) - FERRO_HY, r_bev);
}

// Complete unified 3D solid crystal-glass SDF with spatial column/row partitioning
// (evaluates only 0-4 local tiles instead of all 18, preserving the exact SDF!)
fn ferro_map(p: vec3<f32>, anim_t: f32, spike_scale: f32, bevel_scale: f32) -> f32 {
    // Lower slab fast path: top_mask == 0 for p.y <= -0.02 -> pure beveled rounded slab (8 flops!)
    if (p.y <= -0.02) {
        return ferro_map_slab_only(p, bevel_scale);
    }

    let ripple = ferro_ripple_height(p.xz, anim_t, spike_scale);
    let top_mask = smoothstep(-0.02, 0.08, p.y);
    let y_top = FERRO_HY + ripple * top_mask;

    // 1. Main crystal glass block with crisp outer rounded corners and beveled edges
    let d_xz = sd_rounded_box(p.xz, vec2<f32>(FERRO_HX, FERRO_HZ), 0.086);
    let y_mid = (y_top - FERRO_HY) * 0.5;
    let y_half = (y_top + FERRO_HY) * 0.5;
    let r_bev = clamp(0.017 * bevel_scale, 0.008, 0.028);
    var d = ferro_bevel_extrude(d_xz, abs(p.y - y_mid) - y_half, r_bev);

    // 2. Top UI layer (only evaluated inside the thin top UI band!)
    if (p.y > FERRO_HY - 0.045) {
        if (p.y < FERRO_HY + 0.115) {
            // Crisp clean horizontal header divider seam at v = 0.114 (z = -0.826)
            let z_div = (0.114 * 2.0 - 1.0) * FERRO_HZ;
            if (abs(p.z - z_div) < 0.075) {
                let d_div_groove = ferro_bevel_extrude(
                    sd_rounded_box(p.xz - vec2<f32>(0.0, z_div), vec2<f32>(FERRO_HX - 0.008, 0.006), 0.003),
                    (FERRO_HY - 0.013) - p.y,
                    0.0035
                );
                d = ferro_smax(d, -d_div_groove, 0.003);
            }

            var d_ui: f32 = 100000.0;

            // Header bar: 3 circular window control buttons at top-left (z_btn = -0.950, x in [-0.892, -0.500])
            if (p.z < -0.74 && p.x < -0.34) {
                let z_btn = (0.056 * 2.0 - 1.0) * FERRO_HZ;
                for (var k = 0; k < 3; k = k + 1) {
                    let u_btn = 0.078 + f32(k) * 0.074;
                    let x_btn = u_btn * 2.0 - 1.0;
                    let r_cyl = length(p.xz - vec2<f32>(x_btn, z_btn)) - 0.048;
                    let btn_h = 0.032;
                    let cyl = ferro_bevel_extrude(
                        r_cyl,
                        abs(p.y - (FERRO_HY + btn_h * 0.5 - 0.01)) - (btn_h * 0.5 + 0.01),
                        0.0065
                    );
                    let dimple = length(p - vec3<f32>(x_btn, FERRO_HY + btn_h + 0.014, z_btn)) - 0.036;
                    d_ui = min(d_ui, ferro_smax(cyl, -dimple, 0.0035));
                }
            }

            // Spatial column/row partitioned raised crystal-glass bento trays (exact local tiles only!)
            if (p.z > -0.84) {
                let yb = y_top;
                let card_h = 0.025;
                let rim = 0.013;
                let dish = 0.011;

                // Left Column (x in [-0.908, -0.440])
                if (p.x < -0.34) {
                    if (p.z < 0.36) {
                        d_ui = min(d_ui, ferro_tile_sdf(p, 0.046, 0.274, 0.142, 0.366, 0.042, card_h, rim, dish, yb));
                        d_ui = min(d_ui, ferro_tile_sdf(p, 0.046, 0.274, 0.390, 0.625, 0.042, card_h, rim, dish, yb));
                    }
                    if (p.z > 0.22 && p.z < 0.56) {
                        d_ui = min(d_ui, ferro_tile_sdf(p, 0.058, 0.268, 0.654, 0.718, 0.066, 0.023, 0.010, 0.008, yb));
                        d_ui = min(d_ui, ferro_tile_sdf(p, 0.064, 0.172, 0.659, 0.713, 0.054, 0.034, 0.009, 0.004, yb));
                    }
                    if (p.z > 0.42) {
                        d_ui = min(d_ui, ferro_tile_sdf(p, 0.056, 0.158, 0.746, 0.842, 0.028, 0.029, 0.012, 0.009, yb));
                        d_ui = min(d_ui, ferro_tile_sdf(p, 0.178, 0.280, 0.746, 0.842, 0.028, 0.029, 0.012, 0.009, yb));
                        d_ui = min(d_ui, ferro_tile_sdf(p, 0.056, 0.158, 0.862, 0.952, 0.028, 0.029, 0.012, 0.009, yb));
                        d_ui = min(d_ui, ferro_tile_sdf(p, 0.178, 0.280, 0.862, 0.952, 0.028, 0.029, 0.012, 0.009, yb));
                    }
                }

                // Center Column (x in [-0.408, +0.448]) — 0 tiles evaluated inside central spike crown!
                if (p.x > -0.50 && p.x < 0.54) {
                    if (p.z < -0.18) {
                        d_ui = min(d_ui, ferro_tile_sdf(p, 0.296, 0.716, 0.142, 0.366, 0.044, card_h, rim, dish, yb));
                    } else if (p.z > 0.42) {
                        d_ui = min(d_ui, ferro_tile_sdf(p, 0.298, 0.724, 0.745, 0.954, 0.044, card_h, rim, dish, yb));
                    }
                }

                // Right Column (x in [+0.472, +0.916])
                if (p.x > 0.37) {
                    if (p.z < -0.18) {
                        d_ui = min(d_ui, ferro_tile_sdf(p, 0.736, 0.838, 0.142, 0.238, 0.028, 0.029, 0.012, 0.009, yb));
                        d_ui = min(d_ui, ferro_tile_sdf(p, 0.858, 0.958, 0.142, 0.238, 0.028, 0.029, 0.012, 0.009, yb));
                        d_ui = min(d_ui, ferro_tile_sdf(p, 0.736, 0.838, 0.258, 0.356, 0.028, 0.029, 0.012, 0.009, yb));
                        d_ui = min(d_ui, ferro_tile_sdf(p, 0.858, 0.958, 0.258, 0.356, 0.028, 0.029, 0.012, 0.009, yb));
                    }
                    if (p.z > -0.32 && p.z < 0.58) {
                        d_ui = min(d_ui, ferro_tile_sdf(p, 0.748, 0.952, 0.390, 0.454, 0.066, 0.023, 0.010, 0.008, yb));
                        d_ui = min(d_ui, ferro_tile_sdf(p, 0.754, 0.846, 0.395, 0.449, 0.054, 0.034, 0.009, 0.004, yb));
                        d_ui = min(d_ui, ferro_tile_sdf(p, 0.742, 0.956, 0.478, 0.726, 0.042, card_h, rim, dish, yb));
                    }
                    if (p.z > 0.42) {
                        d_ui = min(d_ui, ferro_tile_sdf(p, 0.742, 0.956, 0.746, 0.954, 0.042, card_h, rim, dish, yb));
                    }
                }
            }

            if (d_ui < 100.0) {
                d = ferro_smin(d, d_ui, 0.004);
            }
        }

        // Smooth-union the 23-spike sculptural Rosensweig crown right into the slab & tiles!
        d = ferro_union_spikes(d, p, y_top, anim_t, spike_scale);
    }

    return d;
}

fn ferro_normal(p: vec3<f32>, anim_t: f32, spike_scale: f32, bevel_scale: f32) -> vec3<f32> {
    let e = 0.0014;
    let k0 = vec3<f32>( 1.0, -1.0, -1.0);
    let k1 = vec3<f32>(-1.0, -1.0,  1.0);
    let k2 = vec3<f32>(-1.0,  1.0, -1.0);
    let k3 = vec3<f32>( 1.0,  1.0,  1.0);
    if (p.y < -0.025) {
        let n = k0 * ferro_map_slab_only(p + k0 * e, bevel_scale)
              + k1 * ferro_map_slab_only(p + k1 * e, bevel_scale)
              + k2 * ferro_map_slab_only(p + k2 * e, bevel_scale)
              + k3 * ferro_map_slab_only(p + k3 * e, bevel_scale);
        return normalize(n + vec3<f32>(1e-7, 1e-7, 1e-7));
    }
    let n = k0 * ferro_map(p + k0 * e, anim_t, spike_scale, bevel_scale)
          + k1 * ferro_map(p + k1 * e, anim_t, spike_scale, bevel_scale)
          + k2 * ferro_map(p + k2 * e, anim_t, spike_scale, bevel_scale)
          + k3 * ferro_map(p + k3 * e, anim_t, spike_scale, bevel_scale);
    return normalize(n + vec3<f32>(1e-7, 1e-7, 1e-7));
}

// Ray-AABB intersection returning (t_enter, t_exit); miss if t_enter > t_exit
fn ferro_intersect_aabb(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let inv_d = vec3<f32>(1.0) / (rd + select(vec3<f32>(0.0), vec3<f32>(1e-7), abs(rd) < vec3<f32>(1e-7)));
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let enter = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
    let exit = min(min(tmax.x, tmax.y), tmax.z);
    return vec2<f32>(enter, exit);
}

// Luxury Darkroom Glass Photography Studio Rig with CRISP photographic softbox edges!
// Sharp black-vs-white softbox edges let 6-wavelength Cauchy dispersion cleanly separate
// cyan/blue from amber/red across the curved radial glass flutes while keeping flat tiles obsidian dark.
fn sample_ferro_studio_env(pos: vec3<f32>, dir: vec3<f32>, light_shift: vec2<f32>, light_gain: f32) -> f32 {
    let d = normalize(dir);
    var lum = 0.005;

    // 1. Overhead Softbox Plane at y = +2.35
    if (d.y > 0.02) {
        let t = (2.35 - pos.y) / d.y;
        let hit = pos.xz + d.xz * t;

        // Primary Broad Overhead-Right Softbox: feathered diagonal edge illuminates ONLY the
        // upper-right half (Header-right, Top-Right 2x2, Right Toggle, R3), while Left/Bottom stay dark!
        let hx = hit.x - (2.42 + light_shift.x * 0.95);
        let hz = hit.y - (-2.38 + light_shift.y * 0.95);
        let rx = hx * 0.85 + hz * 0.52;
        let rz = -hx * 0.52 + hz * 0.85;
        let sx = ferro_inv_smooth(0.75, 1.72, abs(rx));
        let sz = ferro_inv_smooth(1.00, 1.95, abs(rz));
        lum += 2.75 * sx * sz;

        // 2. High-Zenith Rim Strip strictly at `d.y > 0.86` (avoids flat top reflection at d.y=0.71
        //    so flat panels stay deep obsidian, while 45-deg raised bento bevels & spike tips gleam!)
        let zenith_ring = smoothstep(0.86, 0.95, d.y);
        lum += 1.65 * zenith_ring;

        // 3. Smooth Overhead Chrome Strip (carves broad silky silver crescents on spike flanks!)
        let zx = hit.x - (-1.45 + light_shift.x * 0.6);
        let zz = hit.y - (-0.80 + light_shift.y * 0.6);
        let strip1 = ferro_inv_smooth(0.16, 0.42, abs(zx * 0.72 - zz * 0.69))
                   * ferro_inv_smooth(1.15, 1.90, abs(zx * 0.69 + zz * 0.72));
        lum += 1.65 * strip1;
    }

    // 4. High-Contrast Dark Horizon with 3 Focused Studio Strip Lights (`-0.26 < d.y < +0.30`):
    let horizon_band = smoothstep(-0.26, -0.05, d.y) * ferro_inv_smooth(0.06, 0.28, d.y);
    let az = atan2(d.z, d.x);
    let strip_left = smoothstep(0.42, 0.78, cos(az + 2.55));
    let strip_right = smoothstep(0.44, 0.80, cos(az - 0.75));
    let strip_front = smoothstep(0.46, 0.82, cos(az - 1.75));
    lum += horizon_band * (0.12 + 1.35 * strip_left + 1.25 * strip_right + 1.15 * strip_front);

    // 5. CRISP Low-Angle Refracted Studio Softbox Panels (`-0.60 < d.y < -0.10`):
    //    Strictly above the `d.y ≈ -0.68` flat-top & far-wall TIR cones so neither the flat tiles
    //    nor the top-back/right slab borders clip white, while curved radial flutes split across
    //    sharp panel edges into vivid cyan-blue-white-amber-red Cauchy rainbows!
    if (d.y < -0.08 && d.y > -0.64) {
        let low_band = smoothstep(-0.60, -0.45, d.y) * ferro_inv_smooth(-0.20, -0.10, d.y);
        let c1 = smoothstep(0.60, 0.72, cos(az - 0.32));
        let c2 = smoothstep(0.60, 0.72, cos(az - 1.85));
        let c3 = smoothstep(0.60, 0.72, cos(az + 2.45));
        let c4 = smoothstep(0.62, 0.74, cos(az - 1.12));
        let flat_cone_guard = ferro_inv_smooth(0.72, 0.84, dot(d, normalize(vec3<f32>(0.45, -0.71, -0.53))));
        lum += low_band * flat_cone_guard * (2.55 * c1 + 2.45 * c2 + 2.55 * c3 + 2.15 * c4);
    }

    // 6. Silky Translucent Side-Wall Diffuser for Left & Front Thick Crystal Slab Walls
    if (d.y < 0.25 && d.y > -0.86) {
        let left_wall = ferro_inv_smooth(-0.55, -0.22, d.x) * smoothstep(-0.84, -0.46, d.y) * ferro_inv_smooth(-0.08, 0.22, d.y);
        let front_wall = smoothstep(0.32, 0.62, d.z) * smoothstep(-0.84, -0.46, d.y) * ferro_inv_smooth(-0.08, 0.18, d.y);
        // Subtle soft silver rim on far-wall TIR beams (gentle translucent edge, never clipped white!)
        let back_tir_guard = ferro_inv_smooth(0.84, 0.94, dot(d, normalize(vec3<f32>(0.45, -0.71, 0.53))));
        let right_tir_guard = ferro_inv_smooth(0.84, 0.94, dot(d, normalize(vec3<f32>(-0.45, -0.71, -0.53))));
        let edge_calm = back_tir_guard * right_tir_guard;
        lum += (0.92 * left_wall + 0.68 * front_wall) * (0.28 + 0.72 * edge_calm);
    }

    return lum * light_gain;
}

// Exact unpolarized dielectric Fresnel reflectance (returns 1.0 on Total Internal Reflection)
fn ferro_fresnel(cos_i: f32, eta_i: f32, eta_t: f32) -> f32 {
    let ci = clamp(abs(cos_i), 0.0, 1.0);
    let sin_t2 = (eta_i / eta_t) * (eta_i / eta_t) * max(0.0, 1.0 - ci * ci);
    if (sin_t2 >= 1.0) {
        return 1.0;
    }
    let ct = sqrt(max(0.0, 1.0 - sin_t2));
    let rs = (eta_i * ci - eta_t * ct) / max(eta_i * ci + eta_t * ct, 1e-5);
    let rp = (eta_t * ci - eta_i * ct) / max(eta_t * ci + eta_i * ct, 1e-5);
    return clamp(0.5 * (rs * rs + rp * rp), 0.0, 1.0);
}

// March exterior ray in air (`sdf > 0`) to first glass hit; returns vec2(t_hit_or_neg1, min_d)
fn ferro_march_outside(
    ro: vec3<f32>,
    rd: vec3<f32>,
    t_start: f32,
    t_end: f32,
    max_steps: i32,
    anim_t: f32,
    spike_scale: f32,
    bevel_scale: f32,
) -> vec2<f32> {
    var t = t_start;
    var min_d: f32 = 100.0;
    for (var i = 0; i < max_steps; i = i + 1) {
        let p = ro + rd * t;
        let d = ferro_map(p, anim_t, spike_scale, bevel_scale);
        min_d = min(min_d, d);
        if (d < 0.00055) {
            return vec2<f32>(t, 0.0);
        }
        let relax = select(0.76, 0.98, p.y <= -0.02);
        t += max(d * relax, 0.0007);
        if (t > t_end) {
            break;
        }
    }
    return vec2<f32>(-1.0, min_d);
}

// March interior ray inside solid glass (`sdf < 0`) to boundary exit; returns vec2(dist, hit_flat_bottom)
fn ferro_march_inside(
    ro: vec3<f32>,
    rd: vec3<f32>,
    max_dist: f32,
    max_steps: i32,
    anim_t: f32,
    spike_scale: f32,
    bevel_scale: f32,
) -> vec2<f32> {
    var t = 0.0032;
    // Fast exact analytic skip across empty homogeneous lower slab when heading upward from bottom face
    if (ro.y < -0.025 && rd.y > 0.20) {
        let t_up = (-0.022 - ro.y) / rd.y;
        let p_up = ro + rd * t_up;
        if (t_up > t && abs(p_up.x) < FERRO_HX - 0.11 && abs(p_up.z) < FERRO_HZ - 0.11) {
            t = t_up;
        }
    }
    for (var i = 0; i < max_steps; i = i + 1) {
        let p = ro + rd * t;
        // Once safely inside the homogeneous lower crystal (p.y <= -0.02, zero ripples/tiles/spikes!)
        // heading downward strictly inside the flat bottom footprint -> exact 0-step analytic bottom exit!
        if (p.y <= -0.02 && rd.y < -0.18) {
            let t_rem = (-FERRO_HY - p.y) / rd.y;
            let p_bot = p + rd * t_rem;
            if (t_rem >= 0.0 && abs(p_bot.x) < FERRO_HX - 0.11 && abs(p_bot.z) < FERRO_HZ - 0.11) {
                return vec2<f32>(t + t_rem, 1.0);
            }
        }
        let d = -ferro_map(p, anim_t, spike_scale, bevel_scale);
        if (d < 0.00065) {
            return vec2<f32>(t, 0.0);
        }
        let relax = select(0.78, 0.98, p.y <= -0.02);
        t += max(d * relax, 0.0012);
        if (t > max_dist) {
            break;
        }
    }
    return vec2<f32>(t, 0.0);
}

// Trace one spectral wavelength inside the solid glass volume with up to 4 internal TIR/Fresnel bounces.
// Returns vec3(total_radiance, bounce0_radiance, pure_parallel_plate_flag):
//   - When bounce0 exits the flat bottom with low Fresnel (< 0.085), callers can reuse (total - bounce0)
//     for Bounce-1+ internal reflections while evaluating Bounce-0 across all 6 wavelengths analytically!
fn ferro_trace_spectral_internal(
    p_enter: vec3<f32>,
    n_enter: vec3<f32>,
    rd_air: vec3<f32>,
    ior: f32,
    anim_t: f32,
    spike_scale: f32,
    bevel_scale: f32,
    light_shift: vec2<f32>,
    light_gain: f32,
) -> vec3<f32> {
    var d_in = refract(rd_air, n_enter, 1.0 / ior);
    if (dot(d_in, d_in) < 1e-5) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    d_in = normalize(d_in);
    var pos = p_enter - n_enter * 0.0038;
    var throughput = 1.0;
    var acc = 0.0;
    var b0_acc = 0.0;
    var total_dist = 0.0;
    var flat_parallel = 1.0;

    for (var bounce = 0; bounce < 4; bounce = bounce + 1) {
        var seg: f32;
        var analytic_bottom = false;

        // Exact 0-SDF analytic bottom exit for strictly horizontal flat glass panels heading into solid slab
        if (bounce == 0 && n_enter.y > 0.995 && d_in.y < -0.62 && pos.y <= FERRO_HY + 0.030 && pos.y > -FERRO_HY + 0.004) {
            let t_bot = (-FERRO_HY - pos.y) / d_in.y;
            let p_bot = pos + d_in * t_bot;
            if (abs(p_bot.x) < FERRO_HX - 0.11 && abs(p_bot.z) < FERRO_HZ - 0.11) {
                seg = t_bot;
                pos = p_bot;
                analytic_bottom = true;
            }
        }

        if (!analytic_bottom) {
            let hit_in = ferro_march_inside(pos, d_in, 2.8, 36, anim_t, spike_scale, bevel_scale);
            seg = hit_in.x;
            analytic_bottom = hit_in.y > 0.5;
            pos = pos + d_in * seg;
        }
        total_dist += seg;
        // Realistic crystal depth absorption (keeps tall spike cores sleek dark liquid-glass!)
        let atten = exp(-total_dist * 0.34);

        var n_out: vec3<f32>;
        if (analytic_bottom) {
            n_out = vec3<f32>(0.0, -1.0, 0.0);
        } else {
            n_out = ferro_normal(pos, anim_t, spike_scale, bevel_scale);
            if (abs(n_out.y) < 0.992) {
                flat_parallel = 0.0;
            }
        }

        let n_in = -n_out;
        let cos_i = clamp(dot(-d_in, n_in), 0.0, 1.0);
        let fres = ferro_fresnel(cos_i, ior, 1.0);
        let d_out = refract(d_in, n_in, ior);

        if (dot(d_out, d_out) > 1e-5 && fres < 0.995) {
            let exit_dir = normalize(d_out);
            var occ = 1.0;
            if (!analytic_bottom && pos.y > FERRO_HY + 0.03 && exit_dir.y < 0.35) {
                let probe = ferro_map(pos + exit_dir * 0.085, anim_t, spike_scale, bevel_scale);
                occ = smoothstep(-0.01, 0.045, probe) * 0.75 + 0.25;
            }
            let env_l = sample_ferro_studio_env(pos, exit_dir, light_shift, light_gain) * occ;
            let contrib = throughput * atten * (1.0 - fres) * env_l;
            acc += contrib;
            if (bounce == 0) {
                b0_acc = contrib;
            }
            throughput *= fres;
        } else {
            flat_parallel = 0.0;
            throughput *= 0.92;
        }

        if (throughput < 0.04) {
            break;
        }
        d_in = normalize(reflect(d_in, n_in));
        pos = pos + n_in * 0.0038;
    }
    return vec3<f32>(acc, b0_acc, flat_parallel);
}

fn ferro_spectrum_weight6(s: i32) -> vec3<f32> {
    if (s == 0) { return vec3<f32>(0.14, 0.02, 0.42); } // violet (440nm)
    if (s == 1) { return vec3<f32>(0.02, 0.14, 0.44); } // blue (480nm)
    if (s == 2) { return vec3<f32>(0.02, 0.34, 0.14); } // cyan-green (520nm)
    if (s == 3) { return vec3<f32>(0.22, 0.34, 0.00); } // yellow-green (565nm)
    if (s == 4) { return vec3<f32>(0.34, 0.14, 0.00); } // amber-orange (605nm)
    return vec3<f32>(0.26, 0.02, 0.00);                 // deep red (645nm)
}

fn ferro_spectrum_weight4(s: i32) -> vec3<f32> {
    if (s == 0) { return vec3<f32>(0.15, 0.05, 0.58); } // violet-blue
    if (s == 1) { return vec3<f32>(0.03, 0.45, 0.42); } // cyan-green
    if (s == 2) { return vec3<f32>(0.36, 0.44, 0.00); } // yellow-gold
    return vec3<f32>(0.46, 0.06, 0.00);                 // orange-red
}

// Pure 0-SDF analytic Bounce-0 Snell refraction through the flat crystal bottom face (y = -FERRO_HY)
fn ferro_analytic_b0_lum(
    pos_start: vec3<f32>,
    n_enter: vec3<f32>,
    rd_air: vec3<f32>,
    ior: f32,
    light_shift: vec2<f32>,
    light_gain: f32,
) -> f32 {
    let d_in = refract(rd_air, n_enter, 1.0 / ior);
    if (d_in.y >= -0.05) {
        return 0.0;
    }
    let dir_in = normalize(d_in);
    let seg = (-FERRO_HY - pos_start.y) / dir_in.y;
    let p_bot = pos_start + dir_in * seg;
    let atten = exp(-seg * 0.34);
    let cos_i = clamp(-dir_in.y, 0.0, 1.0);
    let fres = ferro_fresnel(cos_i, ior, 1.0);
    let d_out = refract(dir_in, vec3<f32>(0.0, 1.0, 0.0), ior);
    if (dot(d_out, d_out) <= 1e-5 || fres >= 0.995) {
        return 0.0;
    }
    let env_l = sample_ferro_studio_env(p_bot, normalize(d_out), light_shift, light_gain);
    return atten * (1.0 - fres) * env_l;
}

// Trace a single full-spectrum camera ray against the Ferrofluid Glass Bento tablet.
fn ferro_trace_ray(
    ro: vec3<f32>,
    rd: vec3<f32>,
    ior_base: f32,
    disp_strength: f32,
    anim_t: f32,
    spike_scale: f32,
    bevel_scale: f32,
    light_shift: vec2<f32>,
    light_gain: f32,
) -> vec4<f32> {
    let bmin = vec3<f32>(-1.06, -0.16, -1.14);
    let bmax = vec3<f32>( 1.06,  0.58,  1.14);
    let hit_box = ferro_intersect_aabb(ro, rd, bmin, bmax);
    if (hit_box.x > hit_box.y) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let hit = ferro_march_outside(ro, rd, hit_box.x, hit_box.y, 72, anim_t, spike_scale, bevel_scale);
    if (hit.x < 0.0) {
        let near_edge = select(0.0, 0.5, hit.y < 0.022);
        return vec4<f32>(0.0, 0.0, 0.0, near_edge);
    }

    let p0 = ro + rd * hit.x;
    let n0 = ferro_normal(p0, anim_t, spike_scale, bevel_scale);
    let cos_v = clamp(dot(-rd, n0), 0.0, 1.0);
    let fres0 = ferro_fresnel(cos_v, 1.0, ior_base);

    // 1. Primary Specular Reflection (skip self-march only when heading steeply up into guaranteed open sky!)
    let r0 = normalize(reflect(rd, n0));
    let r_origin = p0 + n0 * 0.0032;
    var refl_lum = sample_ferro_studio_env(p0, r0, light_shift, light_gain);
    let can_self_hit = !(r0.y > 0.52 && p0.y >= FERRO_HY - 0.01 && dot(r_origin.xz, r_origin.xz) > 0.42 && dot(r_origin.xz, r0.xz) >= 0.0);
    if (can_self_hit) {
        let r_box = ferro_intersect_aabb(r_origin, r0, bmin, bmax);
        if (r_box.x < r_box.y && r_box.y > 0.01) {
            let self_hit = ferro_march_outside(r_origin, r0, max(r_box.x, 0.002), min(r_box.y, 1.25), 26, anim_t, spike_scale, bevel_scale);
            if (self_hit.x > 0.0) {
                let pr = r_origin + r0 * self_hit.x;
                let nr = ferro_normal(pr, anim_t, spike_scale, bevel_scale);
                let r1 = normalize(reflect(r0, nr));
                let fr = ferro_fresnel(dot(-r0, nr), 1.0, ior_base);
                let env1 = sample_ferro_studio_env(pr, r1, light_shift, light_gain);
                refl_lum = env1 * (0.20 + 0.80 * fr);
            }
        }
    }
    let spike_height_t = smoothstep(FERRO_HY + 0.042, FERRO_HY + 0.14, p0.y);
    let refl_col = vec3<f32>(0.96, 0.98, 1.0) * refl_lum * mix(1.0, 0.74, spike_height_t);

    // 2. Single-Call-Site Spectral Cauchy Dispersion + Hybrid Analytic Bounce-0 / Exact Bounce-1+!
    let r_skirt = length(vec2<f32>((p0.x - 0.012) * 1.1627907, (p0.z - 0.035) * 0.9433962));
    let ripple_zone = smoothstep(0.24, 0.42, r_skirt) * ferro_inv_smooth(0.76, 0.96, r_skirt);
    let ripple_boost = mix(0.55, 2.15, ripple_zone);
    let wall_mask = smoothstep(0.86, 0.98, abs(p0.x)) + smoothstep(0.94, 1.05, abs(p0.z));
    let wall_calm = mix(1.0, 0.48, clamp(wall_mask, 0.0, 1.0));
    let header_calm = mix(0.15, 1.0, smoothstep(-0.98, -0.68, p0.z));
    let local_disp = disp_strength * ripple_boost * mix(1.0, 0.12, spike_height_t) * wall_calm * header_calm;

    let is_achromatic = local_disp < 0.012;
    let is_flat_top = !is_achromatic && n0.y > 0.995;

    // Hybrid Analytic Bounce-0 eligibility: curved ripple/top ray exiting straight through flat bottom with
    // low Bounce-1 Fresnel (< 0.085 at max_ior, zero TIR!). Computes Bounce 1+ ONCE via exact SDF trace,
    // then evaluates all 6 Cauchy Bounce-0 wavelengths analytically in 0 SDF calls!
    var can_hybrid_b0 = false;
    let pos0 = p0 - n0 * 0.0038;
    if (!is_achromatic && !is_flat_top && n0.y > 0.78 && p0.y <= FERRO_HY + 0.068 && p0.y > -FERRO_HY + 0.004) {
        let d_mid = refract(rd, n0, 1.0 / ior_base);
        if (dot(d_mid, d_mid) > 1e-5) {
            let dir_mid = normalize(d_mid);
            let max_ior = ior_base + local_disp;
            let fres_max = ferro_fresnel(-dir_mid.y, max_ior, 1.0);
            if (dir_mid.y < -0.70 && fres_max < 0.085) {
                let t_b = (-FERRO_HY - pos0.y) / dir_mid.y;
                let p_b = pos0 + dir_mid * t_b;
                if (abs(p_b.x) < FERRO_HX - 0.135 && abs(p_b.z) < FERRO_HZ - 0.135) {
                    can_hybrid_b0 = true;
                }
            }
        }
    }

    let use_6 = !is_achromatic && (ripple_zone > 0.08 || is_flat_top);
    let n_spec = select(select(4, 6, use_6), 1, is_achromatic || can_hybrid_b0);
    let step_off = select(0.6666667, 0.4, use_6);

    var refr_col = vec3<f32>(0.0, 0.0, 0.0);
    var is_pure_flat = false;
    var s = select(0, -1, is_flat_top);
    loop {
        if (s >= n_spec) {
            break;
        }
        let off = select(1.0 - f32(s) * step_off, 0.0, is_achromatic || can_hybrid_b0 || s < 0);
        let ior_s = max(1.06, ior_base + local_disp * off);
        let tr = ferro_trace_spectral_internal(
            p0, n0, rd, ior_s, anim_t, spike_scale, bevel_scale, light_shift, light_gain,
        );
        if (is_achromatic || (s < 0 && tr.z > 0.5)) {
            refr_col = vec3<f32>(tr.x, tr.x, tr.x);
            is_pure_flat = (s < 0 && tr.z > 0.5);
            break;
        }
        if (can_hybrid_b0) {
            // Preserve exact Bounce-1+ internal reflections (tr.x - tr.y) + 6-wavelength exact analytic Bounce-0!
            let b1_plus = max(tr.x - tr.y, 0.0);
            refr_col = vec3<f32>(b1_plus, b1_plus, b1_plus);
            for (var k = 0; k < 6; k = k + 1) {
                let ior_k = max(1.06, ior_base + local_disp * (1.0 - f32(k) * 0.4));
                let lum_k = ferro_analytic_b0_lum(pos0, n0, rd, ior_k, light_shift, light_gain);
                refr_col += ferro_spectrum_weight6(k) * lum_k;
            }
            break;
        }
        if (s >= 0) {
            let w_s = select(ferro_spectrum_weight4(s), ferro_spectrum_weight6(s), use_6);
            refr_col += w_s * tr.x;
        }
        s = s + 1;
    }

    let spike_dark_core = mix(1.0, 0.30, spike_height_t);
    let quartz_refr = refr_col * vec3<f32>(0.96, 0.985, 1.0) * spike_dark_core;
    let f_blend = clamp(fres0 * 1.10 + 0.055, 0.055, 0.95);
    let status = select(1.0, 2.0, is_pure_flat);
    return vec4<f32>(mix(quartz_refr, refl_col, f_blend), status);
}

fn render_ferrofluid_glass_tablet(gid: vec2<u32>, w: u32, h: u32) -> vec3<f32> {
    let wf = f32(w);
    let hf = f32(h);
    let aspect = wf / hf;
    let time = u.resolution_time_mode.z;
    let anim_flag = u.scene_params.z;
    let anim_t = select(0.0, time, anim_flag > 0.5);

    let px = (u.pointer_light.x - 0.5) * 2.0;
    let py = (u.pointer_light.y - 0.5) * 2.0;
    let light_shift = vec2<f32>(px * 0.85, py * 0.85);

    let dist = 9.32;
    let yaw = -0.710 + px * 0.12;
    let pitch = 0.785 - py * 0.08;
    let roll = 0.345;
    let fov_rad = 15.03 * 3.14159265 / 180.0;
    let tan_half = tan(fov_rad * 0.5);

    let look_at = vec3<f32>(0.025, -0.055, 0.035);
    let cam = look_at + vec3<f32>(
        dist * cos(pitch) * sin(yaw),
        dist * sin(pitch),
        dist * cos(pitch) * cos(yaw),
    );
    let fwd = normalize(look_at - cam);
    let right0 = normalize(cross(fwd, vec3<f32>(0.0, 1.0, 0.0)));
    let up0 = cross(right0, fwd);
    let cr = cos(roll);
    let sr = sin(roll);
    let right = right0 * cr + up0 * sr;
    let up = up0 * cr - right0 * sr;

    let ior_base = clamp(u.optics.x, 1.15, 2.25);
    let disp_strength = clamp(u.optics.y * 0.85, 0.0, 0.16);
    let bevel_scale = clamp(u.optics.w / 0.045, 0.45, 2.2);
    let spike_scale = clamp(u.scene_params.x / 0.12, 0.35, 2.0);
    let light_gain = clamp(u.scene_params.y / 1.25, 0.3, 2.5);

    let rx_scale = right * (tan_half * aspect);
    let uy_scale = up * tan_half;
    let inv_res = vec2<f32>(1.0 / wf, 1.0 / hf);

    let ndc_c = vec2<f32>(
        (f32(gid.x) + 0.5) * inv_res.x * 2.0 - 1.0,
        1.0 - (f32(gid.y) + 0.5) * inv_res.y * 2.0,
    );
    let rd_c = normalize(fwd + rx_scale * ndc_c.x + uy_scale * ndc_c.y);
    let bb = ferro_intersect_aabb(cam, rd_c, vec3<f32>(-1.12, -0.20, -1.20), vec3<f32>(1.12, 0.60, 1.20));
    if (bb.x > bb.y) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }

    if (anim_flag > 0.5) {
        return ferro_trace_ray(
            cam, rd_c, ior_base, disp_strength, anim_t, spike_scale, bevel_scale, light_shift, light_gain,
        ).rgb;
    }

    var offsets = array<vec2<f32>, 4>(
        vec2<f32>(0.125, 0.375),
        vec2<f32>(0.875, 0.625),
        vec2<f32>(0.625, 0.125),
        vec2<f32>(0.375, 0.875)
    );
    var sum = vec3<f32>(0.0, 0.0, 0.0);
    var s0 = vec4<f32>(0.0);
    for (var k = 0; k < 4; k = k + 1) {
        let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + offsets[k]) * inv_res;
        let rd = normalize(fwd + rx_scale * (uv.x * 2.0 - 1.0) + uy_scale * (1.0 - uv.y * 2.0));
        let sr = ferro_trace_ray(cam, rd, ior_base, disp_strength, anim_t, spike_scale, bevel_scale, light_shift, light_gain);
        if (k == 0) {
            if (sr.w < 0.25) {
                return vec3<f32>(0.0, 0.0, 0.0);
            }
            s0 = sr;
        }
        sum += sr.rgb;
        if (k == 1 && s0.w > 1.995 && sr.w > 1.995) {
            let d = abs(s0.rgb - sr.rgb);
            let md = max(d.r, max(d.g, d.b));
            let ml = max(max(s0.r, max(s0.g, s0.b)), max(sr.r, max(sr.g, sr.b)));
            if (md < 0.015 * (0.15 + ml)) {
                return sum * 0.5;
            }
        }
    }
    return sum * 0.25;
}

// Dedicated entry point for Mode 4 (Ferrofluid Glass Bento) so modes 0..3 and mode 4 each
// compile with optimal register allocation and maximum GPU threadgroup occupancy!
@compute @workgroup_size(8, 8, 1)
fn cs_ferrofluid_glass_tablet(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(u.resolution_time_mode.x);
    let h = u32(u.resolution_time_mode.y);
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let hdr = render_ferrofluid_glass_tablet(gid.xy, w, h);
    let mapped = pow(aces_tonemap(hdr * 0.82), vec3<f32>(1.0 / 2.2));
    textureStore(output_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(mapped, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_ui_ray_trace_effects(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(u.resolution_time_mode.x);
    let h = u32(u.resolution_time_mode.y);
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let mode = u32(u.resolution_time_mode.w + 0.5);

    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5, 0.5)) / vec2<f32>(f32(w), f32(h));
    let aspect = u.scene_params.w;
    let p = vec2<f32>((uv.x - 0.5) * aspect, 0.5 - uv.y);
    let time = u.resolution_time_mode.z;

    let ior = clamp(u.optics.x, 1.05, 2.3);
    let disp = clamp(u.optics.y, 0.0, 0.14);
    let rough = clamp(u.optics.z, 0.0, 0.6);
    let bevel = clamp(u.optics.w, 0.01, 0.12);
    let elev = clamp(u.scene_params.x, 0.02, 0.35);
    let gi_int = clamp(u.scene_params.y, 0.2, 2.5);

    let ptr = vec2<f32>((u.pointer_light.x - 0.5) * aspect, 0.5 - u.pointer_light.y);
    let light_pos = vec3<f32>(ptr.x, ptr.y, clamp(u.pointer_light.z, 0.15, 1.5));
    let light_rad = clamp(u.pointer_light.w, 0.02, 0.35);

    let view_dir = normalize(vec3<f32>(-p.x * 0.25, -p.y * 0.25, 1.0));

    // Check cursor glass lens & 3 non-overlapping floating UI cards FIRST so covered pixels skip
    // the 12-sample soft shadow + backdrop computation completely!
    let dist_ptr = length(p - ptr);
    let lens_r = 0.18;
    if (mode == 0u && dist_ptr < lens_r) {
        let lp = (p - ptr) / lens_r;
        let lz = sqrt(max(0.0, 1.0 - dot(lp, lp)));
        let ln = normalize(vec3<f32>(lp.x, lp.y, lz));
        let f0 = pow((ior - 1.0) / (ior + 1.0), 2.0);
        let fresnel = f0 + (1.0 - f0) * pow(1.0 - max(dot(ln, view_dir), 0.0), 5.0);
        let rr = refract(-view_dir, ln, 1.0 / max(1.02, ior - disp * 1.6));
        let rg = refract(-view_dir, ln, 1.0 / ior);
        let rb = refract(-view_dir, ln, 1.0 / (ior + disp * 1.6));
        let mag = 0.24 * lz;
        let col_r = sample_studio_backdrop(uv + vec2<f32>(rr.x / aspect, -rr.y) * mag, time).r;
        let col_g = sample_studio_backdrop(uv + vec2<f32>(rg.x / aspect, -rg.y) * mag, time).g;
        let col_b = sample_studio_backdrop(uv + vec2<f32>(rb.x / aspect, -rb.y) * mag, time).b;
        let refl = sample_studio_env(reflect(-view_dir, ln));
        var lcol = mix(vec3<f32>(col_r, col_g, col_b) * 1.18, refl, clamp(fresnel * 1.25, 0.0, 0.9));
        let rim = smoothstep(0.84, 1.0, length(lp));
        lcol += vec3<f32>(0.55, 0.85, 1.0) * rim * 0.55;
        let mapped = pow(aces_tonemap(lcol), vec3<f32>(1.0 / 2.2));
        textureStore(output_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(mapped, 1.0));
        return;
    }

    var centers = array<vec2<f32>, 3>(
        vec2<f32>(-0.46, 0.05),
        vec2<f32>(0.02, -0.02),
        vec2<f32>(0.48, 0.04)
    );
    var sizes = array<vec2<f32>, 3>(
        vec2<f32>(0.24, 0.30),
        vec2<f32>(0.22, 0.28),
        vec2<f32>(0.22, 0.26)
    );
    var card_tints = array<vec3<f32>, 3>(
        vec3<f32>(0.88, 0.94, 1.0),
        vec3<f32>(0.98, 0.84, 0.48),
        vec3<f32>(0.74, 0.92, 1.0)
    );

    var hit_card = false;
    var color = vec3<f32>(0.0, 0.0, 0.0);
    for (var c = 0; c < 3; c = c + 1) {
        let surf = card_surface(p, centers[c], sizes[c], 0.045, bevel, elev);
        if (surf.w >= 0.0) {
            hit_card = true;
            let n = surf.xyz;
            let hit3 = vec3<f32>(p, elev + surf.w);
            let tl = light_pos - hit3;
            let ld = max(length(tl), 0.1);
            let l = tl / ld;
            let hvec = normalize(l + view_dir);
            let ndotv = max(dot(n, view_dir), 0.02);
            let ndotl = max(dot(n, l), 0.0);
            let refl_dir = reflect(-view_dir, n);

            if (mode == 0u) {
                let f0 = pow((ior - 1.0) / (ior + 1.0), 2.0);
                let fresnel = f0 + (1.0 - f0) * pow(1.0 - ndotv, 5.0);
                let r_r = refract(-view_dir, n, 1.0 / max(1.02, ior - disp));
                let r_g = refract(-view_dir, n, 1.0 / ior);
                let r_b = refract(-view_dir, n, 1.0 / (ior + disp));
                let travel = elev + surf.w * 1.4;
                let uv_r = uv + vec2<f32>(r_r.x / aspect, -r_r.y) * travel;
                let uv_g = uv + vec2<f32>(r_g.x / aspect, -r_g.y) * travel;
                let uv_b = uv + vec2<f32>(r_b.x / aspect, -r_b.y) * travel;
                let refr = vec3<f32>(
                    sample_studio_backdrop(uv_r, time).r,
                    sample_studio_backdrop(uv_g, time).g,
                    sample_studio_backdrop(uv_b, time).b
                ) * mix(vec3<f32>(0.92, 0.96, 1.0), card_tints[c], 0.25);
                let env_refl = sample_studio_env(refl_dir);
                let spec = pow(max(dot(n, hvec), 0.0), mix(180.0, 24.0, rough)) / (1.0 + ld * ld);
                color = mix(refr, env_refl, clamp(fresnel * 1.35 + 0.08, 0.0, 0.92))
                      + vec3<f32>(1.0, 0.98, 0.95) * spec * 1.45;
            } else if (mode == 2u) {
                let grain = sin((p.x - centers[c].x) * 260.0 + sin((p.y - centers[c].y) * 32.0)) * 0.04 * (0.25 + rough);
                let bn = normalize(n + vec3<f32>(grain, -grain * 0.5, 0.0));
                let brefl = reflect(-view_dir, bn);
                let metal_base = card_tints[c];
                let env_refl = sample_studio_env(brefl) * metal_base;
                let spec = pow(max(dot(bn, hvec), 0.0), mix(140.0, 18.0, rough)) / (1.0 + ld * ld * 0.8);
                let rim = pow(1.0 - max(dot(bn, view_dir), 0.0), 3.0);
                color = env_refl * (0.55 + 0.55 * ndotl) + metal_base * spec * 1.7 + metal_base * rim * 0.35;
            } else {
                let base_card = vec3<f32>(0.13, 0.145, 0.175);
                let spec = pow(max(dot(n, hvec), 0.0), mix(96.0, 14.0, rough)) / (1.0 + ld * ld);
                let rim = pow(1.0 - ndotv, 4.0);
                let env_sheen = sample_studio_env(refl_dir) * (0.14 + 0.28 * rim);
                color = base_card * (0.45 + 0.95 * ndotl / (1.0 + ld * ld)) * gi_int
                      + env_sheen
                      + vec3<f32>(0.85, 0.93, 1.0) * spec * 0.85;
                if (mode == 3u) {
                    let accent = select(select(vec3<f32>(0.10, 0.85, 1.0), vec3<f32>(1.0, 0.22, 0.68), c == 1), vec3<f32>(1.0, 0.72, 0.14), c == 2);
                    color += accent * (0.16 + 0.35 * rim) * gi_int;
                }
            }

            let lp = p - centers[c];
            let dot_d = length(lp - vec2<f32>(-sizes[c].x + 0.05, sizes[c].y - 0.055)) - 0.015;
            if (dot_d < 0.0) {
                let led = select(select(vec3<f32>(0.12, 0.86, 0.55), vec3<f32>(0.18, 0.68, 1.0), c == 1), vec3<f32>(0.98, 0.64, 0.15), c == 2);
                color = mix(color, led * 1.9, 0.85);
            }
            let bar1 = sd_rounded_box(lp - vec2<f32>(0.0, -0.06), vec2<f32>(sizes[c].x * 0.72, 0.012), 0.006);
            let bar2 = sd_rounded_box(lp - vec2<f32>(-sizes[c].x * 0.15, -0.115), vec2<f32>(sizes[c].x * 0.55, 0.012), 0.006);
            if (bar1 < 0.0 || bar2 < 0.0) {
                color = mix(color, vec3<f32>(0.92, 0.96, 1.0), 0.32);
            }
            break;
        }
    }

    if (!hit_card) {
        // Base studio canvas illuminated by the 3D cursor light & soft ray-traced card shadows
        let shadow = trace_ui_soft_shadow(p, light_pos, light_rad, elev);
        let to_light = light_pos - vec3<f32>(p, 0.0);
        let ldist = max(length(to_light), 0.12);
        let ldir = to_light / ldist;
        let atten = 1.0 / (1.0 + ldist * ldist * 1.45);
        color = sample_studio_backdrop(uv, time) * (0.42 + 0.82 * shadow * atten * max(ldir.z, 0.0) * gi_int);

        let half_bg = normalize(ldir + view_dir);
        let bg_spec = pow(max(dot(vec3<f32>(0.0, 0.0, 1.0), half_bg), 0.0), mix(96.0, 12.0, rough));
        color += vec3<f32>(0.24, 0.52, 0.85) * bg_spec * shadow * atten * 0.45;

        if (mode == 3u) {
            var em_centers = array<vec2<f32>, 3>(
                vec2<f32>(-0.46, 0.28),
                vec2<f32>(0.02, -0.24),
                vec2<f32>(0.48, 0.24)
            );
            var em_colors = array<vec3<f32>, 3>(
                vec3<f32>(0.10, 0.85, 1.0),
                vec3<f32>(1.0, 0.22, 0.68),
                vec3<f32>(1.0, 0.72, 0.14)
            );
            for (var k = 0; k < 3; k = k + 1) {
                let ec = em_centers[k];
                let dbar = sd_rounded_box(p - ec, vec2<f32>(0.16, 0.018), 0.009);
                let glow = exp(-max(dbar, 0.0) * 6.5) * gi_int;
                color += em_colors[k] * glow * (0.35 + 0.65 * shadow);
                if (dbar < 0.0) {
                    color = em_colors[k] * (2.6 * gi_int);
                }
            }
        }
    }

    if (dist_ptr < 0.032) {
        let halo = exp(-dist_ptr * 55.0);
        color += vec3<f32>(1.0, 0.95, 0.82) * halo * 1.4;
    }

    let mapped = pow(aces_tonemap(color), vec3<f32>(1.0 / 2.2));
    textureStore(output_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(mapped, 1.0));
}
