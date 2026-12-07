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
    let eps = 0.0025;
    let gx = sd_rounded_box(lp + vec2<f32>(eps, 0.0), half_size, corner)
           - sd_rounded_box(lp - vec2<f32>(eps, 0.0), half_size, corner);
    let gy = sd_rounded_box(lp + vec2<f32>(0.0, eps), half_size, corner)
           - sd_rounded_box(lp - vec2<f32>(0.0, eps), half_size, corner);
    let grad = normalize(vec2<f32>(gx, gy) + vec2<f32>(1e-6, 0.0));
    let edge_t = clamp(-d / max(bevel, 0.008), 0.0, 1.0);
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

@compute @workgroup_size(8, 8, 1)
fn cs_ui_ray_trace_effects(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(u.resolution_time_mode.x);
    let h = u32(u.resolution_time_mode.y);
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5, 0.5)) / vec2<f32>(f32(w), f32(h));
    let aspect = u.scene_params.w;
    let p = vec2<f32>((uv.x - 0.5) * aspect, 0.5 - uv.y);
    let time = u.resolution_time_mode.z;
    let mode = u32(u.resolution_time_mode.w + 0.5);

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

    // Base studio canvas illuminated by the 3D cursor light & soft ray-traced card shadows
    let shadow = trace_ui_soft_shadow(p, light_pos, light_rad, elev);
    let to_light = light_pos - vec3<f32>(p, 0.0);
    let ldist = max(length(to_light), 0.12);
    let ldir = to_light / ldist;
    let atten = 1.0 / (1.0 + ldist * ldist * 1.45);
    var color = sample_studio_backdrop(uv, time) * (0.42 + 0.82 * shadow * atten * max(ldir.z, 0.0) * gi_int);

    // Glossy specular sheen on the studio desktop from the cursor light
    let half_bg = normalize(ldir + view_dir);
    let bg_spec = pow(max(dot(vec3<f32>(0.0, 0.0, 1.0), half_bg), 0.0), mix(96.0, 12.0, rough));
    color += vec3<f32>(0.24, 0.52, 0.85) * bg_spec * shadow * atten * 0.45;

    // Mode 3: Emissive Neon GI — area-light bounce from 3 glowing UI accent bars
    if (mode == 3u) {
        let em_centers = array<vec2<f32>, 3>(
            vec2<f32>(-0.46, 0.28),
            vec2<f32>(0.02, -0.24),
            vec2<f32>(0.48, 0.24)
        );
        let em_colors = array<vec3<f32>, 3>(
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

    // Evaluate 3 floating 3D UI cards (refraction, metallic chrome, or matte shadow-deck)
    let centers = array<vec2<f32>, 3>(
        vec2<f32>(-0.46, 0.05),
        vec2<f32>(0.02, -0.02),
        vec2<f32>(0.48, 0.04)
    );
    let sizes = array<vec2<f32>, 3>(
        vec2<f32>(0.24, 0.30),
        vec2<f32>(0.22, 0.28),
        vec2<f32>(0.22, 0.26)
    );
    let card_tints = array<vec3<f32>, 3>(
        vec3<f32>(0.88, 0.94, 1.0),
        vec3<f32>(0.98, 0.84, 0.48),
        vec3<f32>(0.74, 0.92, 1.0)
    );

    for (var c = 0; c < 3; c = c + 1) {
        let surf = card_surface(p, centers[c], sizes[c], 0.045, bevel, elev);
        if (surf.w >= 0.0) {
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
                // Refractive Glass UI Cards with Snell's law RGB chromatic dispersion + Fresnel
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
                // Brushed Metallic Chrome / Gold / Titanium UI Controls
                let grain = sin((p.x - centers[c].x) * 260.0 + sin((p.y - centers[c].y) * 32.0)) * 0.04 * (0.25 + rough);
                let bn = normalize(n + vec3<f32>(grain, -grain * 0.5, 0.0));
                let brefl = reflect(-view_dir, bn);
                let metal_base = card_tints[c];
                let env_refl = sample_studio_env(brefl) * metal_base;
                let spec = pow(max(dot(bn, hvec), 0.0), mix(140.0, 18.0, rough)) / (1.0 + ld * ld * 0.8);
                let rim = pow(1.0 - max(dot(bn, view_dir), 0.0), 3.0);
                color = env_refl * (0.55 + 0.55 * ndotl) + metal_base * spec * 1.7 + metal_base * rim * 0.35;
            } else {
                // Mode 1 (Shadow Deck) & Mode 3 (Emissive GI): Physical satin studio UI cards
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

            // Crisp micro-UI widgets inside each card (status dot + metric bars)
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
        }
    }

    // Cursor-tracking Optical Refractive Glass Lens (in Mode 0) or glowing 3D Light Orb indicator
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
        color = mix(vec3<f32>(col_r, col_g, col_b) * 1.18, refl, clamp(fresnel * 1.25, 0.0, 0.9));
        // Crisp optical rim highlight
        let rim = smoothstep(0.84, 1.0, length(lp));
        color += vec3<f32>(0.55, 0.85, 1.0) * rim * 0.55;
    } else if (dist_ptr < 0.032) {
        // Subtle glowing 3D cursor light handle
        let halo = exp(-dist_ptr * 55.0);
        color += vec3<f32>(1.0, 0.95, 0.82) * halo * 1.4;
    }

    let mapped = pow(aces_tonemap(color), vec3<f32>(1.0 / 2.2));
    textureStore(output_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(mapped, 1.0));
}
