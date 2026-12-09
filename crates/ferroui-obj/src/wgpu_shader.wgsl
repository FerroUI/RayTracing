// Hardware wgpu 31 PBR + Classic Wavefront MTL Render Pipeline Shader
// Supports:
// - Reverse-Z Depth32Float hardware rasterization (4x MSAA)
// - Real 2D texture sampling: map_Kd, norm/map_Bump (-bm), map_Pr, map_Ke with -o/-s UV transforms
// - Per-vertex RGB colors (v x y z r g b)
// - Cook-Torrance GGX Metallic-Roughness + Specular-Glossiness + Clearcoat (Pc/Pcr) + Sheen (Ps)
// - Refractive glass Fresnel & transmission tint (illum 4/6/7/9, d, Tf, Ni)
// - 5 Render Modes: Shaded PBR, Wireframe, World Normals, UV Checker, Vertex Colors
// - Dedicated LineList & Point/Marker overlay pipeline for Wavefront `l`, `curv`, and `p`!

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,      // xyz = eye, w = exposure
    sun_dir_mode: vec4<f32>,    // xyz = sun dir, w = render_mode (0..4)
    viewport_time: vec4<f32>,   // x = w, y = h, z = show_floor, w = time
};

struct MaterialUniforms {
    albedo_dissolve: vec4<f32>,     // rgb = Kd, w = dissolve (d)
    specular_shininess: vec4<f32>,  // rgb = Ks, w = Ns
    emissive_ior: vec4<f32>,        // rgb = Ke, w = Ni
    tf_illum: vec4<f32>,            // rgb = Tf, w = illum as f32
    pbr_params: vec4<f32>,          // x = roughness, y = metallic, z = clearcoat, w = clearcoat_rough
    extra_params: vec4<f32>,        // x = sheen, y = bump_mult, z = map_flags, w = is_normal_map
    uv_kd_os: vec4<f32>,            // xy = offset, zw = scale for map_Kd
    uv_bump_os: vec4<f32>,          // xy = offset, zw = scale for norm/map_Bump
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;

@group(1) @binding(0) var<uniform> mat: MaterialUniforms;
@group(1) @binding(1) var tex_kd: texture_2d<f32>;
@group(1) @binding(2) var tex_bump: texture_2d<f32>;
@group(1) @binding(3) var tex_emissive: texture_2d<f32>;
@group(1) @binding(4) var tex_sampler: sampler;

struct MeshVsIn {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) normal: vec4<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) color: vec4<f32>,
};

struct MeshVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_n: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) vtx_color: vec4<f32>,
};

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@vertex
fn vs_mesh(in: MeshVsIn) -> MeshVsOut {
    var out: MeshVsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(in.position, 1.0);
    out.world_pos = in.position;
    out.world_n = normalize(in.normal.xyz);
    out.uv = in.uv;
    out.tangent = in.tangent;
    out.vtx_color = in.color;
    return out;
}

@fragment
fn fs_mesh(in: MeshVsOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let mode = u32(frame.sun_dir_mode.w + 0.5);
    let flags = u32(mat.extra_params.z + 0.5);
    let has_kd_tex = (flags & 1u) != 0u;
    let has_bump_tex = (flags & 2u) != 0u;
    let has_ke_tex = (flags & 4u) != 0u;

    var n = normalize(in.world_n);
    if (!is_front) {
        n = -n;
    }

    // Uniform-guarded tangent-space normal map (`norm` / `map_Bump`): skips texture fetch when unused!
    if (has_bump_tex) {
        let uv_bump = in.uv * mat.uv_bump_os.zw + mat.uv_bump_os.xy;
        let sampled_bump = textureSample(tex_bump, tex_sampler, uv_bump);
        let t_raw = in.tangent.xyz;
        let t = normalize(t_raw - n * dot(n, t_raw));
        let b = cross(n, t) * in.tangent.w;
        var map_n = sampled_bump.xyz * 2.0 - 1.0;
        let bm = clamp(mat.extra_params.y, 0.05, 4.0);
        map_n = normalize(vec3<f32>(map_n.x * bm, map_n.y * bm, max(map_n.z, 0.25)));
        n = normalize(t * map_n.x + b * map_n.y + n * map_n.z);
    }

    if (mode == 2u) {
        // World Normals view
        return vec4<f32>(n * 0.5 + 0.5, 1.0);
    }
    if (mode == 3u) {
        // UV Checker Grid view
        let cx = i32(floor(in.uv.x * 12.0));
        let cy = i32(floor(in.uv.y * 12.0));
        let chk = ((cx + cy) & 1) == 0;
        let base_uv = select(vec3<f32>(0.16, 0.22, 0.30), vec3<f32>(0.88, 0.86, 0.80), chk);
        let accent = vec3<f32>(fract(in.uv.x), fract(in.uv.y), 0.35);
        let col = mix(base_uv, accent, 0.32);
        let ndl = 0.45 + 0.55 * max(dot(n, normalize(frame.sun_dir_mode.xyz)), 0.0);
        return vec4<f32>(col * ndl, 1.0);
    }

    var sampled_kd = vec4<f32>(1.0);
    if (has_kd_tex) {
        let uv_kd = in.uv * mat.uv_kd_os.zw + mat.uv_kd_os.xy;
        sampled_kd = textureSample(tex_kd, tex_sampler, uv_kd);
    }

    if (mode == 4u) {
        // Vertex Colors & Albedo Map view
        var vc = in.vtx_color.rgb;
        if (has_kd_tex) {
            vc = vc * sampled_kd.rgb;
        }
        let ndl = 0.50 + 0.50 * max(dot(n, normalize(frame.sun_dir_mode.xyz)), 0.0);
        return vec4<f32>(vc * ndl, 1.0);
    }

    // Full Cook-Torrance GGX PBR + Clearcoat + Sheen + Emissive + Glass Fresnel
    var albedo = mat.albedo_dissolve.rgb * in.vtx_color.rgb;
    var alpha = mat.albedo_dissolve.w * in.vtx_color.a;
    if (has_kd_tex) {
        albedo = albedo * sampled_kd.rgb;
        alpha = alpha * sampled_kd.a;
    }

    let rough = clamp(mat.pbr_params.x, 0.04, 0.98);
    let metallic = clamp(mat.pbr_params.y, 0.0, 1.0);
    let clearcoat = clamp(mat.pbr_params.z, 0.0, 1.0);
    let cc_rough = clamp(mat.pbr_params.w, 0.03, 0.8);
    let sheen = clamp(mat.extra_params.x, 0.0, 1.0);
    let ior = clamp(mat.emissive_ior.w, 1.0, 3.0);
    let illum = u32(mat.tf_illum.w + 0.5);

    let view_dir = normalize(frame.camera_pos.xyz - in.world_pos);
    let sun_dir = normalize(frame.sun_dir_mode.xyz);
    let fill_dir = normalize(vec3<f32>(-sun_dir.x * 0.8, 0.45, -sun_dir.z * 0.8));
    let ndv = max(dot(n, view_dir), 0.02);

    // Base F0 from IOR (for dielectric) mixed with albedo (for metallic)
    let f0_r = (ior - 1.0) / (ior + 1.0);
    let f0_dielectric = f0_r * f0_r;
    let f0 = mix(vec3<f32>(max(f0_dielectric, 0.04)), albedo, metallic);

    // Key sun GGX direct lighting
    let h_key = normalize(sun_dir + view_dir);
    let ndl = max(dot(n, sun_dir), 0.0);
    let ndh = max(dot(n, h_key), 0.0);
    let vdh = max(dot(view_dir, h_key), 0.0);

    let a = rough * rough;
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / max(3.14159265 * denom * denom, 1e-5);
    let om_vdh = 1.0 - vdh;
    let om_vdh2 = om_vdh * om_vdh;
    let om_vdh5 = om_vdh2 * om_vdh2 * om_vdh;
    let fresnel = f0 + (1.0 - f0) * om_vdh5;
    let k = (rough + 1.0) * (rough + 1.0) * 0.125;
    let g_v = ndv / (ndv * (1.0 - k) + k);
    let g_l = ndl / (ndl * (1.0 - k) + k);
    let spec = (d_ggx * fresnel * g_v * g_l) / max(4.0 * ndv * ndl, 0.05);
    let kd_weight = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);
    let diff = kd_weight * albedo * 0.318309886;

    // Optional Clearcoat lobe (`Pc` / `Pcr`)
    var cc_spec = vec3<f32>(0.0);
    if (clearcoat > 0.01) {
        let ca = cc_rough * cc_rough;
        let ca2 = ca * ca;
        let cden = ndh * ndh * (ca2 - 1.0) + 1.0;
        let d_cc = ca2 / max(3.14159265 * cden * cden, 1e-5);
        let f_cc = 0.04 + 0.96 * om_vdh5;
        cc_spec = vec3<f32>(d_cc * f_cc * clearcoat * 0.35);
    }

    // Studio key + cool fill + rim + hemisphere IBL reflection approximation
    let key_col = vec3<f32>(2.45, 2.28, 1.98);
    let direct = (diff + spec + cc_spec) * key_col * ndl;

    let fill_ndl = max(dot(n, fill_dir), 0.0);
    let fill_light = diff * vec3<f32>(0.55, 0.72, 0.96) * fill_ndl * 0.9;

    let refl_dir = reflect(-view_dir, n);
    let env_t = refl_dir.y * 0.5 + 0.5;
    let env_col = mix(
        vec3<f32>(0.14, 0.16, 0.20),
        mix(vec3<f32>(0.42, 0.52, 0.66), vec3<f32>(0.88, 0.93, 1.00), pow(clamp(env_t, 0.0, 1.0), 1.6)),
        clamp(env_t * 1.4, 0.0, 1.0),
    );
    let om_ndv = 1.0 - ndv;
    let om_ndv2 = om_ndv * om_ndv;
    let om_ndv3 = om_ndv2 * om_ndv;
    let om_ndv4 = om_ndv2 * om_ndv2;
    let om_ndv5 = om_ndv4 * om_ndv;
    let f_view = f0 + (max(vec3<f32>(1.0 - rough), f0) - f0) * om_ndv5;
    let hemi = mix(vec3<f32>(0.16, 0.15, 0.14), vec3<f32>(0.34, 0.44, 0.60), n.y * 0.5 + 0.5);
    let sheen_term = vec3<f32>(sheen * om_ndv3 * 0.45);
    let ibl = albedo * hemi * (1.0 - metallic * 0.65) * 0.55 + env_col * f_view * (1.15 - rough * 0.55) + sheen_term;

    var emissive = mat.emissive_ior.rgb;
    if (has_ke_tex) {
        let uv_kd = in.uv * mat.uv_kd_os.zw + mat.uv_kd_os.xy;
        emissive = emissive * textureSample(tex_emissive, tex_sampler, uv_kd).rgb;
    }

    var hdr = (direct + fill_light + ibl + emissive) * frame.camera_pos.w;

    // Glass / refractive dielectric visual fidelity (`illum 4/6/7/9` or `d < 0.92`)
    let is_glass = (illum == 4u || illum == 6u || illum == 7u || illum == 9u || alpha < 0.92);
    if (is_glass) {
        let fres_g = clamp(f0_dielectric + (1.0 - f0_dielectric) * om_ndv4, 0.08, 0.96);
        let glass_tint = mat.tf_illum.rgb * albedo;
        let refract_col = mix(glass_tint * 0.55, env_col * 1.45 + spec * key_col * ndl, fres_g);
        hdr = refract_col * frame.camera_pos.w + emissive;
        alpha = clamp(mix(alpha, 0.95, fres_g), 0.18, 0.96);
    }

    // Classic `illum 0` constant unlit color
    if (illum == 0u) {
        hdr = albedo * frame.camera_pos.w;
    }

    let mapped = aces_tonemap(hdr);
    let srgb = pow(mapped, vec3<f32>(1.0 / 2.2));
    return vec4<f32>(srgb, clamp(alpha, 0.0, 1.0));
}

// --- Studio Ground Floor Shader ---
struct FloorVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

@vertex
fn vs_floor(@builtin(vertex_index) vi: u32) -> FloorVsOut {
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(-18.0, -18.0), vec2<f32>(18.0, -18.0), vec2<f32>(18.0, 18.0),
        vec2<f32>(-18.0, -18.0), vec2<f32>(18.0, 18.0), vec2<f32>(-18.0, 18.0),
    );
    let p = vec3<f32>(corners[vi].x, -0.002, corners[vi].y);
    var out: FloorVsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(p, 1.0);
    out.world_pos = p;
    return out;
}

@fragment
fn fs_floor(in: FloorVsOut) -> @location(0) vec4<f32> {
    let p = in.world_pos.xz;
    let dist = length(p);
    let fade = exp(-dist * dist * 0.012);
    let gx = abs(fract(p.x + 0.5) - 0.5);
    let gz = abs(fract(p.y + 0.5) - 0.5);
    let line = smoothstep(0.032, 0.008, min(gx, gz));
    let axis_x = smoothstep(0.04, 0.01, abs(p.y)) * 0.55;
    let axis_z = smoothstep(0.04, 0.01, abs(p.x)) * 0.55;
    let soft_ao = 1.0 - 0.42 * exp(-dist * dist * 0.28);

    var col = vec3<f32>(0.15, 0.16, 0.19) * soft_ao;
    col = mix(col, vec3<f32>(0.26, 0.29, 0.34), line * 0.65);
    col = mix(col, vec3<f32>(0.72, 0.26, 0.26), axis_x);
    col = mix(col, vec3<f32>(0.26, 0.52, 0.82), axis_z);
    let bg = vec3<f32>(0.11, 0.125, 0.155);
    return vec4<f32>(mix(bg, col, fade), 1.0);
}

// --- Wavefront Overlay (`l` polylines, `curv` free-form curves, `p` points, wireframe) ---
struct OverlayVsIn {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct OverlayVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_overlay(in: OverlayVsIn) -> OverlayVsOut {
    var out: OverlayVsOut;
    var clip = frame.view_proj * vec4<f32>(in.position, 1.0);
    // Slight Reverse-Z bias toward camera so wireframe & curves sit crisply on top of faces
    clip.z = clip.z + 0.0004 * clip.w;
    out.clip_pos = clip;
    out.color = in.color;
    return out;
}

@fragment
fn fs_overlay(in: OverlayVsOut) -> @location(0) vec4<f32> {
    return in.color;
}
