//! 4 Built-In Full-Feature Wavefront `.obj` + `.mtl` Showcase Assets.
//!
//! Every showcase is generated as authentic Wavefront `.obj` + `.mtl` text + RGBA8 textures
//! and parsed through the exact same [`crate::parser::parse_obj_str`] pipeline, exercising:
//! - PBR MTL (`Pr`, `Pm`, `Ps`, `Pc`, `Pcr`, `Ke`, `Ni`, `d`, `Tf`, `illum 2/3/4/7`)
//! - Texture maps (`map_Kd`, `map_Bump -bm`, `map_Ke`, `map_Pr`) with `-o`/`-s` UV transforms
//! - Per-vertex RGB colors (`v x y z r g b`), negative relative indices, concave N-gons
//! - Smoothing groups (`s off` vs `s 1`), multi-object (`o`), multi-group (`g`)
//! - Genuine free-form `cstype rat bspline` NURBS `surf` + `cstype bezier` `curv` + `l` + `p`!

use crate::mtl::MemoryAssetResolver;
use crate::parser::parse_obj_str;
use crate::types::{ObjLoadOptions, ObjSamplePreset, ObjScene, ObjTexture};
use std::f32::consts::{PI, TAU};
use std::fmt::Write as _;

/// Load one of the 4 curated full-feature Wavefront OBJ/MTL showcase scenes.
pub fn load_sample_preset(preset: ObjSamplePreset) -> ObjScene {
    let opts = ObjLoadOptions {
        flip_v: true,
        normalize_extent: Some(4.2),
        freeform_subdivisions: 28,
        generate_missing_normals: true,
        generate_tangents: true,
    };
    match preset {
        ObjSamplePreset::PbrMaterialShowcase => build_pbr_material_showcase(opts),
        ObjSamplePreset::NurbsVaseAndCurves => build_nurbs_vase_and_curves(opts),
        ObjSamplePreset::ArchitecturalPavilion => build_architectural_pavilion(opts),
        ObjSamplePreset::SculptedHighPolyNanite => build_sculpted_highpoly_obj(opts),
    }
}

// =============================================================================
// Procedural Texture Generators for Embedded MTL `map_*` Maps
// =============================================================================

fn make_marble_checker_albedo(size: u32) -> ObjTexture {
    let mut rgba8 = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        let v = y as f32 / size as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;
            let cx = ((u * 8.0).floor() as i32 + (v * 8.0).floor() as i32) & 1;
            let vein = ((u * 14.0 + (v * 10.0).sin() * 1.8).sin() * 0.5 + 0.5).powf(4.0);
            let (r, g, b) = if cx == 0 {
                (0.86 - vein * 0.22, 0.80 - vein * 0.20, 0.72 - vein * 0.18)
            } else {
                (0.18 + vein * 0.28, 0.30 + vein * 0.24, 0.44 + vein * 0.22)
            };
            rgba8.extend_from_slice(&[
                (r.clamp(0.0, 1.0) * 255.0) as u8,
                (g.clamp(0.0, 1.0) * 255.0) as u8,
                (b.clamp(0.0, 1.0) * 255.0) as u8,
                255,
            ]);
        }
    }
    ObjTexture {
        name: "marble_checker.png".to_owned(),
        width: size,
        height: size,
        rgba8,
        srgb: true,
    }
}

fn make_carved_normal_map(size: u32) -> ObjTexture {
    let mut rgba8 = Vec::with_capacity((size * size * 4) as usize);
    let height_fn = |u: f32, v: f32| -> f32 {
        let flutes = (u * TAU * 12.0).sin() * 0.35;
        let rings = (v * TAU * 8.0 + (u * TAU * 6.0).cos() * 0.5).cos() * 0.25;
        let micro = ((u * 40.0).sin() * (v * 40.0).cos()) * 0.08;
        flutes + rings + micro
    };
    let eps = 1.0 / size as f32;
    for y in 0..size {
        let v = y as f32 / size as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;
            let dx = (height_fn(u + eps, v) - height_fn(u - eps, v)) * 1.6;
            let dy = (height_fn(u, v + eps) - height_fn(u, v - eps)) * 1.6;
            let len = (dx * dx + dy * dy + 1.0).sqrt();
            let nx = (-dx / len) * 0.5 + 0.5;
            let ny = (-dy / len) * 0.5 + 0.5;
            let nz = (1.0 / len) * 0.5 + 0.5;
            rgba8.extend_from_slice(&[
                (nx.clamp(0.0, 1.0) * 255.0) as u8,
                (ny.clamp(0.0, 1.0) * 255.0) as u8,
                (nz.clamp(0.0, 1.0) * 255.0) as u8,
                255,
            ]);
        }
    }
    ObjTexture {
        name: "carved_norm.png".to_owned(),
        width: size,
        height: size,
        rgba8,
        srgb: false,
    }
}

fn make_circuit_emissive_map(size: u32) -> ObjTexture {
    let mut rgba8 = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        let v = y as f32 / size as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;
            let band_u = ((u * 8.0).fract() - 0.5).abs() < 0.06;
            let band_v = ((v * 6.0).fract() - 0.5).abs() < 0.06;
            let node = ((u * 8.0).fract() - 0.5).hypot((v * 6.0).fract() - 0.5) < 0.14;
            let (r, g, b) = if node {
                (1.0, 0.85, 0.35)
            } else if band_u || band_v {
                (0.18, 0.85, 1.0)
            } else {
                (0.0, 0.0, 0.0)
            };
            rgba8.extend_from_slice(&[
                (r * 255.0) as u8,
                (g * 255.0) as u8,
                (b * 255.0) as u8,
                255,
            ]);
        }
    }
    ObjTexture {
        name: "circuit_emissive.png".to_owned(),
        width: size,
        height: size,
        rgba8,
        srgb: true,
    }
}

fn make_stone_tile_albedo(size: u32) -> ObjTexture {
    let mut rgba8 = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        let v = y as f32 / size as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;
            let row = (v * 4.0).floor() as i32;
            let u_shift = (u * 4.0 + if row & 1 != 0 { 0.5 } else { 0.0 }).fract();
            let v_frac = (v * 4.0).fract();
            let grout = u_shift < 0.05 || v_frac < 0.06;
            let grain = ((u * 37.0 + v * 19.0).sin() * (u * 13.0 - v * 29.0).cos()) * 0.06;
            let (r, g, b) = if grout {
                (0.28, 0.25, 0.22)
            } else {
                (0.76 + grain, 0.68 + grain * 0.9, 0.56 + grain * 0.8)
            };
            rgba8.extend_from_slice(&[
                (r.clamp(0.0, 1.0) * 255.0) as u8,
                (g.clamp(0.0, 1.0) * 255.0) as u8,
                (b.clamp(0.0, 1.0) * 255.0) as u8,
                255,
            ]);
        }
    }
    ObjTexture {
        name: "stone_tiles.png".to_owned(),
        width: size,
        height: size,
        rgba8,
        srgb: true,
    }
}

// =============================================================================
// Helper: Emit UV-Mapped Parametric Mesh into Wavefront OBJ Text
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn append_uv_sphere_obj(
    out: &mut String,
    v_off: &mut usize,
    vt_off: &mut usize,
    center: [f32; 3],
    radius: f32,
    rings: usize,
    segs: usize,
    vertex_color_rainbow: bool,
) {
    let base_v = *v_off;
    let base_vt = *vt_off;
    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let phi = v * PI;
        let (sp, cp) = phi.sin_cos();
        for s in 0..=segs {
            let u = s as f32 / segs as f32;
            let theta = u * TAU;
            let (st, ct) = theta.sin_cos();
            let px = center[0] + radius * sp * ct;
            let py = center[1] + radius * cp;
            let pz = center[2] + radius * sp * st;
            if vertex_color_rainbow {
                let cr = 0.55 + 0.45 * (theta).cos();
                let cg = 0.55 + 0.45 * (theta + 2.094).cos();
                let cb = 0.55 + 0.45 * (theta + 4.188).cos();
                let _ = writeln!(out, "v {px:.5} {py:.5} {pz:.5} {cr:.3} {cg:.3} {cb:.3}");
            } else {
                let _ = writeln!(out, "v {px:.5} {py:.5} {pz:.5}");
            }
            let _ = writeln!(out, "vt {u:.5} {v:.5}");
        }
    }
    let stride = segs + 1;
    for r in 0..rings {
        for s in 0..segs {
            let a = base_v + r * stride + s + 1;
            let b = a + 1;
            let c = base_v + (r + 1) * stride + s + 1;
            let d = c + 1;
            let ta = base_vt + r * stride + s + 1;
            let tb = ta + 1;
            let tc = base_vt + (r + 1) * stride + s + 1;
            let td = tc + 1;
            // Outward CCW
            let _ = writeln!(out, "f {a}/{ta} {b}/{tb} {d}/{td} {c}/{tc}");
        }
    }
    *v_off += (rings + 1) * (segs + 1);
    *vt_off += (rings + 1) * (segs + 1);
}

#[allow(clippy::too_many_arguments)]
fn append_torus_obj(
    out: &mut String,
    v_off: &mut usize,
    vt_off: &mut usize,
    center: [f32; 3],
    major_r: f32,
    minor_r: f32,
    u_segs: usize,
    v_segs: usize,
) {
    let base_v = *v_off;
    let base_vt = *vt_off;
    for iu in 0..=u_segs {
        let u = iu as f32 / u_segs as f32;
        let a = u * TAU;
        let (sa, ca) = a.sin_cos();
        for iv in 0..=v_segs {
            let v = iv as f32 / v_segs as f32;
            let b = v * TAU;
            let (sb, cb) = b.sin_cos();
            let r = major_r + minor_r * cb;
            let px = center[0] + r * ca;
            let py = center[1] + minor_r * sb;
            let pz = center[2] + r * sa;
            let _ = writeln!(out, "v {px:.5} {py:.5} {pz:.5}");
            let _ = writeln!(out, "vt {:.5} {:.5}", u * 4.0, v * 2.0);
        }
    }
    let stride = v_segs + 1;
    for iu in 0..u_segs {
        for iv in 0..v_segs {
            let a = base_v + iu * stride + iv + 1;
            let b = a + 1;
            let c = base_v + (iu + 1) * stride + iv + 1;
            let d = c + 1;
            let ta = base_vt + iu * stride + iv + 1;
            let tb = ta + 1;
            let tc = base_vt + (iu + 1) * stride + iv + 1;
            let td = tc + 1;
            let _ = writeln!(out, "f {a}/{ta} {c}/{tc} {d}/{td} {b}/{tb}");
        }
    }
    *v_off += (u_segs + 1) * (v_segs + 1);
    *vt_off += (u_segs + 1) * (v_segs + 1);
}

// =============================================================================
// Preset 1: PBR Material Showcase (Textures + Bump + Emissive + Glass + Clearcoat + Concave N-gon + Vertex Colors)
// =============================================================================

fn build_pbr_material_showcase(opts: ObjLoadOptions) -> ObjScene {
    let mtl = r#"
# Wavefront PBR + Classic MTL Showcase
newmtl MarbleNormalOrb
Ka 0.12 0.12 0.14
Kd 1.00 1.00 1.00
Ks 0.45 0.45 0.45
Ns 180.0
Pr 0.24
Pm 0.08
Pc 0.65
Pcr 0.06
illum 2
map_Kd -s 2.0 2.0 marble_checker.png
norm -bm 1.35 -s 2.0 2.0 carved_norm.png

newmtl BrushedGoldRing
Ka 0.22 0.16 0.06
Kd 0.94 0.72 0.30
Ks 0.98 0.86 0.55
Ns 360.0
Pr 0.18
Pm 0.96
aniso 0.65
illum 3

newmtl EmissiveCircuitCore
Ka 0.05 0.08 0.12
Kd 0.16 0.22 0.30
Ke 1.80 1.90 2.20
Pr 0.32
Pm 0.45
illum 2
map_Ke -s 2.0 2.0 circuit_emissive.png

newmtl CrystalPrismGlass
Ka 0.04 0.08 0.12
Kd 0.68 0.88 0.98
Ks 0.95 0.98 1.00
Tf 0.78 0.94 1.00
Ni 1.52
d 0.42
Pr 0.06
Pm 0.00
illum 7

newmtl VertexColorStarBase
Ka 0.14 0.14 0.16
Kd 0.92 0.92 0.95
Pr 0.38
Pm 0.15
Pc 0.40
illum 2
"#;

    let mut obj = String::with_capacity(64 * 1024);
    obj.push_str("# FerroUI Full Wavefront OBJ Feature Showcase\nmtllib showcase.mtl\n");
    let mut v_off = 0usize;
    let mut vt_off = 0usize;

    // 1. Concave 10-point Star Pedestal (tests concave N-gon ear-clipping + vertex colors + s off!)
    obj.push_str("o StarPedestal\ng pedestal base\ns off\nusemtl VertexColorStarBase\n");
    let star_pts = 10usize;
    let star_base_v = v_off;
    for &y in &[0.0_f32, 0.32_f32] {
        for i in 0..star_pts {
            let a = (i as f32 / star_pts as f32) * TAU;
            let r = if i % 2 == 0 { 2.35 } else { 1.48 };
            let cr = 0.35 + 0.45 * (a).cos().abs();
            let cg = 0.45 + 0.40 * (a + 1.2).sin().abs();
            let cb = 0.62 + 0.35 * (a + 2.4).cos().abs();
            let _ = writeln!(
                obj,
                "v {:.5} {:.5} {:.5} {:.3} {:.3} {:.3}",
                r * a.cos(),
                y,
                r * a.sin(),
                cr,
                cg,
                cb
            );
        }
    }
    // Top concave 10-gon face (CCW viewed from +Y) using negative relative indices!
    obj.push('f');
    for i in (0..star_pts).rev() {
        let rel = -((star_pts - i) as isize);
        let _ = write!(obj, " {rel}");
    }
    obj.push('\n');
    // Side quads
    for i in 0..star_pts {
        let j = (i + 1) % star_pts;
        let b0 = star_base_v + i + 1;
        let b1 = star_base_v + j + 1;
        let t0 = star_base_v + star_pts + i + 1;
        let t1 = star_base_v + star_pts + j + 1;
        let _ = writeln!(obj, "f {b0} {t0} {t1} {b1}");
    }
    v_off += star_pts * 2;

    // 2. Hero Textured + Normal-Mapped + Clearcoat Orb
    obj.push_str("o TexturedNormalOrb\ng hero\ns 1\nusemtl MarbleNormalOrb\n");
    append_uv_sphere_obj(
        &mut obj,
        &mut v_off,
        &mut vt_off,
        [0.0, 1.38, 0.0],
        0.96,
        36,
        56,
        false,
    );

    // 3. Brushed Gold Orbiting Torus Ring
    obj.push_str("o BrushedGoldRing\ng hero\ns 1\nusemtl BrushedGoldRing\n");
    append_torus_obj(
        &mut obj,
        &mut v_off,
        &mut vt_off,
        [0.0, 1.38, 0.0],
        1.48,
        0.16,
        56,
        24,
    );

    // 4. Emissive Circuit Orb (left)
    obj.push_str("o EmissiveCore\ng satellite\ns 1\nusemtl EmissiveCircuitCore\n");
    append_uv_sphere_obj(
        &mut obj,
        &mut v_off,
        &mut vt_off,
        [-1.52, 0.92, 0.72],
        0.52,
        24,
        36,
        false,
    );

    // 5. Refractive Crystal Glass Orb (right, illum 7, d 0.42, Ni 1.52)
    obj.push_str("o CrystalGlassOrb\ng satellite\ns 1\nusemtl CrystalPrismGlass\n");
    append_uv_sphere_obj(
        &mut obj,
        &mut v_off,
        &mut vt_off,
        [1.52, 0.92, 0.72],
        0.56,
        28,
        42,
        false,
    );

    // 6. Rainbow Vertex-Color Sphere (back)
    obj.push_str("o RainbowVtxColorOrb\ng satellite\ns 1\nusemtl VertexColorStarBase\n");
    append_uv_sphere_obj(
        &mut obj,
        &mut v_off,
        &mut vt_off,
        [0.0, 0.85, -1.45],
        0.48,
        22,
        32,
        true,
    );

    // 7. Decorative 3D Orbit Polyline (`l`) + Sparkle Point Cloud (`p`)
    obj.push_str("o OrbitGuides\nusemtl BrushedGoldRing\n");
    let line_start = v_off;
    for i in 0..=48 {
        let a = (i as f32 / 48.0) * TAU;
        let _ = writeln!(
            obj,
            "v {:.5} {:.5} {:.5}",
            2.15 * a.cos(),
            1.38 + 0.32 * (a * 2.0).sin(),
            2.15 * a.sin()
        );
    }
    obj.push('l');
    for i in 0..=48 {
        let _ = write!(obj, " {}", line_start + i + 1);
    }
    obj.push('\n');
    v_off += 49;

    let pt_start = v_off;
    for i in 0..24 {
        let a = (i as f32 / 24.0) * TAU;
        let _ = writeln!(
            obj,
            "v {:.5} {:.5} {:.5} 1.00 0.88 0.35",
            2.45 * a.cos(),
            0.55 + (i % 5) as f32 * 0.42,
            2.45 * a.sin()
        );
    }
    obj.push('p');
    for i in 0..24 {
        let _ = write!(obj, " {}", pt_start + i + 1);
    }
    obj.push('\n');

    let mut resolver = MemoryAssetResolver::new();
    resolver.insert_text("showcase.mtl", mtl);
    resolver.insert_texture("marble_checker.png", make_marble_checker_albedo(256));
    resolver.insert_texture("carved_norm.png", make_carved_normal_map(256));
    resolver.insert_texture("circuit_emissive.png", make_circuit_emissive_map(256));

    parse_obj_str("PBR_Showcase.obj", &obj, Some(&resolver), opts).expect("built-in PBR OBJ")
}

// =============================================================================
// Preset 2: Genuine Free-Form NURBS Surface (`surf`) + Bezier Curves (`curv`) + `l` + `p`
// =============================================================================

fn build_nurbs_vase_and_curves(opts: ObjLoadOptions) -> ObjScene {
    let mtl = r#"
newmtl GlazedPorcelain
Ka 0.10 0.14 0.18
Kd 0.24 0.56 0.74
Ks 0.90 0.95 1.00
Ns 420.0
Pr 0.14
Pm 0.12
Pc 0.90
Pcr 0.04
illum 2

newmtl SculptedBronzeCurve
Kd 0.94 0.72 0.32
Ke 0.35 0.22 0.06
Pr 0.22
Pm 0.92
illum 3

newmtl ControlCageLine
Kd 0.36 0.88 0.96
illum 1
"#;

    let mut obj = String::with_capacity(16 * 1024);
    obj.push_str("# Wavefront Free-Form Rational B-Spline (NURBS) Surface & Bezier Curves\n");
    obj.push_str("mtllib nurbs.mtl\n");

    // Build a 9×7 control-point grid for a sculpted rational B-spline amphora/vase (`cstype rat bspline`)
    let nu = 9usize;
    let nv = 7usize;
    let profile: [(f32, f32); 7] = [
        (0.55, 0.00),
        (0.88, 0.35),
        (1.38, 1.05),
        (1.12, 1.85),
        (0.58, 2.55),
        (0.84, 3.15),
        (1.06, 3.55),
    ];

    obj.push_str("o NurbsAmphora\nusemtl GlazedPorcelain\n");
    let mut v_idx = 0usize;
    for &(rad, y) in &profile {
        for iu in 0..nu {
            let u = iu as f32 / (nu - 1) as f32;
            let theta = u * TAU;
            let wave = 1.0 + 0.10 * (theta * 4.0).cos();
            let w = if iu % 2 == 1 { 0.88 } else { 1.0 };
            let _ = writeln!(
                obj,
                "v {:.5} {:.5} {:.5} {:.4}",
                rad * wave * theta.cos(),
                y,
                rad * wave * theta.sin(),
                w
            );
            v_idx += 1;
        }
    }
    obj.push_str("cstype rat bspline\ndeg 3 3\nsurf 0.0 1.0 0.0 1.0");
    for i in 1..=(nu * nv) {
        let _ = write!(obj, " {i}");
    }
    obj.push_str("\nparm u 0 0 0 0 0.1667 0.3333 0.5 0.6667 0.8333 1 1 1 1\n");
    obj.push_str("parm v 0 0 0 0 0.25 0.5 0.75 1 1 1 1\nend\n");

    // 4 Sweeping 3D Cubic Bezier Curves (`cstype bezier` + `curv`) orbiting the NURBS vase!
    obj.push_str("o BezierRibbons\nusemtl SculptedBronzeCurve\ncstype bezier\ndeg 3\n");
    for k in 0..4 {
        let base_a = (k as f32 / 4.0) * TAU;
        let start = v_idx + 1;
        for j in 0..4 {
            let a = base_a + j as f32 * 0.72;
            let r = 1.55 + 0.45 * (j as f32 * 1.1).sin();
            let y = 0.25 + j as f32 * 1.15;
            let _ = writeln!(obj, "v {:.5} {:.5} {:.5}", r * a.cos(), y, r * a.sin());
            v_idx += 1;
        }
        let _ = writeln!(
            obj,
            "curv 0.0 1.0 {} {} {} {}\nparm u 0.0 1.0\nend",
            start,
            start + 1,
            start + 2,
            start + 3
        );
    }

    // Architectural control-cage polylines (`l`) + crown point cloud (`p`)
    obj.push_str("o ControlCage\nusemtl ControlCageLine\n");
    for iv in 0..nv {
        obj.push('l');
        for iu in 0..nu {
            let _ = write!(obj, " {}", iv * nu + iu + 1);
        }
        obj.push('\n');
    }
    obj.push('p');
    for i in 1..=(nu * nv) {
        let _ = write!(obj, " {i}");
    }
    obj.push('\n');

    let mut resolver = MemoryAssetResolver::new();
    resolver.insert_text("nurbs.mtl", mtl);
    parse_obj_str("NURBS_Amphora.obj", &obj, Some(&resolver), opts).expect("built-in NURBS OBJ")
}

// =============================================================================
// Preset 3: Multi-Object Architectural Pavilion (N-gons, s off/1, UV tiling, Stained Glass)
// =============================================================================

fn build_architectural_pavilion(opts: ObjLoadOptions) -> ObjScene {
    let mtl = r#"
newmtl TravertineStone
Kd 0.96 0.92 0.86
Pr 0.68
Pm 0.02
illum 2
map_Kd -s 3.0 3.0 stone_tiles.png
norm -bm 0.9 -s 3.0 3.0 carved_norm.png

newmtl FlutedMarbleColumn
Kd 0.84 0.80 0.74
Pr 0.34
Pm 0.04
Pc 0.25
illum 2

newmtl PatinaBronzeRoof
Kd 0.30 0.56 0.48
Ks 0.75 0.85 0.80
Pr 0.28
Pm 0.84
illum 3

newmtl StainedGlassDome
Kd 0.96 0.54 0.22
Tf 0.92 0.64 0.38
Ni 1.50
d 0.46
Pr 0.08
Pm 0.0
illum 4
"#;

    let mut obj = String::with_capacity(48 * 1024);
    obj.push_str(
        "# Multi-Object Classical Pavilion (s off/1, Octagonal N-gons, UV Tiling, Glass)\n",
    );
    obj.push_str("mtllib pavilion.mtl\n");
    let mut v_off = 0usize;
    let mut vt_off = 0usize;

    // Octagonal stepped podium (`s off` crisp faceted stone + octagonal N-gon top!)
    obj.push_str("o OctagonPodium\ng podium masonry\ns off\nusemtl TravertineStone\n");
    let sides = 8usize;
    for &(y0, y1, r) in &[(0.0_f32, 0.28_f32, 2.75_f32), (0.28, 0.54, 2.38)] {
        let bv = v_off;
        let bvt = vt_off;
        for &y in &[y0, y1] {
            for i in 0..sides {
                let a = (i as f32 / sides as f32) * TAU + PI / 8.0;
                let _ = writeln!(obj, "v {:.5} {:.5} {:.5}", r * a.cos(), y, r * a.sin());
                let _ = writeln!(
                    obj,
                    "vt {:.5} {:.5}",
                    a.cos() * 0.5 + 0.5,
                    a.sin() * 0.5 + 0.5
                );
            }
        }
        // Top octagonal N-gon
        obj.push('f');
        for i in (0..sides).rev() {
            let vi = bv + sides + i + 1;
            let ti = bvt + sides + i + 1;
            let _ = write!(obj, " {vi}/{ti}");
        }
        obj.push('\n');
        for i in 0..sides {
            let j = (i + 1) % sides;
            let _ = writeln!(
                obj,
                "f {}/{} {}/{} {}/{} {}/{}",
                bv + i + 1,
                bvt + i + 1,
                bv + sides + i + 1,
                bvt + sides + i + 1,
                bv + sides + j + 1,
                bvt + sides + j + 1,
                bv + j + 1,
                bvt + j + 1,
            );
        }
        v_off += sides * 2;
        vt_off += sides * 2;
    }

    // 8 Smooth Fluted Perimeter Columns (`s 1`)
    obj.push_str("o ColonnadePillars\ng columns\ns 1\nusemtl FlutedMarbleColumn\n");
    for k in 0..8 {
        let a = (k as f32 / 8.0) * TAU + PI / 8.0;
        let cx = 1.92 * a.cos();
        let cz = 1.92 * a.sin();
        let bv = v_off;
        let bvt = vt_off;
        let segs = 20usize;
        let rings = 10usize;
        for r in 0..=rings {
            let vr = r as f32 / rings as f32;
            let y = 0.54 + vr * 2.15;
            let prof = if !(0.10..=0.90).contains(&vr) {
                0.24
            } else {
                0.175
            };
            for s in 0..=segs {
                let u = s as f32 / segs as f32;
                let th = u * TAU;
                let flute = if (0.12..=0.88).contains(&vr) {
                    -0.014 * (10.0 * th).cos().abs()
                } else {
                    0.0
                };
                let rad = prof + flute;
                let _ = writeln!(
                    obj,
                    "v {:.5} {:.5} {:.5}",
                    cx + rad * th.cos(),
                    y,
                    cz + rad * th.sin()
                );
                let _ = writeln!(obj, "vt {u:.4} {vr:.4}");
            }
        }
        let stride = segs + 1;
        for r in 0..rings {
            for s in 0..segs {
                let p0 = bv + r * stride + s + 1;
                let p1 = p0 + 1;
                let p2 = bv + (r + 1) * stride + s + 1;
                let p3 = p2 + 1;
                let t0 = bvt + r * stride + s + 1;
                let t1 = t0 + 1;
                let t2 = bvt + (r + 1) * stride + s + 1;
                let t3 = t2 + 1;
                let _ = writeln!(obj, "f {p0}/{t0} {p2}/{t2} {p3}/{t3} {p1}/{t1}");
            }
        }
        v_off += (rings + 1) * (segs + 1);
        vt_off += (rings + 1) * (segs + 1);
    }

    // Patina Bronze Cornice Ring + Stained Glass Dome
    obj.push_str("o BronzeCornice\ng roof\ns 1\nusemtl PatinaBronzeRoof\n");
    append_torus_obj(
        &mut obj,
        &mut v_off,
        &mut vt_off,
        [0.0, 2.74, 0.0],
        1.94,
        0.22,
        48,
        20,
    );

    obj.push_str("o StainedGlassDome\ng roof glass\ns 1\nusemtl StainedGlassDome\n");
    append_uv_sphere_obj(
        &mut obj,
        &mut v_off,
        &mut vt_off,
        [0.0, 2.75, 0.0],
        1.65,
        22,
        36,
        false,
    );

    let mut resolver = MemoryAssetResolver::new();
    resolver.insert_text("pavilion.mtl", mtl);
    resolver.insert_texture("stone_tiles.png", make_stone_tile_albedo(256));
    resolver.insert_texture("carved_norm.png", make_carved_normal_map(256));
    parse_obj_str("Classical_Pavilion.obj", &obj, Some(&resolver), opts)
        .expect("built-in pavilion OBJ")
}

// =============================================================================
// Preset 4: High-Poly 32,768-Triangle Sculpted Wavefront OBJ (Ready for RT & Nanite!)
// =============================================================================

fn build_sculpted_highpoly_obj(opts: ObjLoadOptions) -> ObjScene {
    let mtl = r#"
newmtl BurnishedSculptureBronze
Ka 0.14 0.10 0.05
Kd 0.88 0.64 0.30
Ks 0.95 0.84 0.56
Ns 320.0
Pr 0.22
Pm 0.88
Pc 0.35
Pcr 0.08
illum 3
norm -bm 0.65 -s 4.0 2.0 carved_norm.png
"#;

    let u_segs = 128usize;
    let v_segs = 128usize; // 128 * 128 * 2 = 32,768 triangles!
    let mut obj = String::with_capacity(2 * 1024 * 1024);
    obj.push_str("# High-Poly 32,768-Triangle Sculpted Wavefront OBJ\nmtllib highpoly.mtl\n");
    obj.push_str("o SculptedKnot32K\ng sculpture\ns 1\nusemtl BurnishedSculptureBronze\n");

    let knot_pos = |t: f32| -> [f32; 3] {
        let r = 1.35 + 0.52 * (3.0 * t).cos();
        [
            r * (2.0 * t).cos(),
            0.58 * (3.0 * t).sin() + 1.55,
            r * (2.0 * t).sin(),
        ]
    };

    for iu in 0..=u_segs {
        let u = iu as f32 / u_segs as f32;
        let t = u * TAU;
        let c = knot_pos(t);
        let n_pt = knot_pos(t + 0.002);
        let p_pt = knot_pos(t - 0.002);
        let tang = crate::types::normalize3(crate::types::sub3(n_pt, p_pt));
        let up = if tang[1].abs() < 0.92 {
            [0.0, 1.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let binorm = crate::types::normalize3(crate::types::cross3(tang, up));
        let norm = crate::types::cross3(binorm, tang);

        for iv in 0..=v_segs {
            let v = iv as f32 / v_segs as f32;
            let phi = v * TAU;
            let rib = 0.068 * (12.0 * phi + 18.0 * t).sin() + 0.028 * (24.0 * t - 6.0 * phi).cos();
            let tr = 0.42 + rib;
            let (sp, cp) = phi.sin_cos();
            let px = c[0] + (norm[0] * cp + binorm[0] * sp) * tr;
            let py = c[1] + (norm[1] * cp + binorm[1] * sp) * tr;
            let pz = c[2] + (norm[2] * cp + binorm[2] * sp) * tr;
            let _ = writeln!(obj, "v {px:.4} {py:.4} {pz:.4}");
            let _ = writeln!(obj, "vt {:.4} {:.4}", u * 6.0, v * 2.0);
        }
    }

    let stride = v_segs + 1;
    for iu in 0..u_segs {
        for iv in 0..v_segs {
            let a = iu * stride + iv + 1;
            let b = a + 1;
            let c = (iu + 1) * stride + iv + 1;
            let d = c + 1;
            // Outward CCW
            let _ = writeln!(obj, "f {a}/{a} {b}/{b} {d}/{d} {c}/{c}");
        }
    }

    let mut resolver = MemoryAssetResolver::new();
    resolver.insert_text("highpoly.mtl", mtl);
    resolver.insert_texture("carved_norm.png", make_carved_normal_map(256));
    parse_obj_str("Sculpted_Knot_32K.obj", &obj, Some(&resolver), opts)
        .expect("built-in highpoly OBJ")
}
