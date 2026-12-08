//! # `ferroui-obj` — Full Wavefront OBJ / MTL Loader & Hardware `wgpu 31` PBR Renderer
//!
//! Complete Wavefront `.obj` & `.mtl` specification support built in pure Rust for Desktop and
//! Browser WebAssembly, designed to feed directly into:
//! - **Hardware `wgpu 31` 4× MSAA PBR Rasterizer** ([`ObjWgpuRenderer`])
//! - **ProGPU Multi-Tier Ray Tracing** (`ferroui-rt-core` / `ferroui-rt-engine`)
//! - **Nanite Virtualized Micropolygon Geometry** (`ferroui-nanite`)
//!
//! ## Supported Wavefront OBJ / MTL Features
//! - **Geometry**: `v x y z [w]`, extended vertex colors `v x y z r g b [a]`, `vt`, `vn`, `vp`,
//!   all face forms (`v`, `v/vt`, `v//vn`, `v/vt/vn`), negative/relative indices, convex & concave
//!   N-gon ear-clipping triangulation, polylines (`l`), point clouds (`p`).
//! - **Hierarchy & Shading**: `o` objects, `g` multi-groups, `s` smoothing groups (`off`/`0` flat
//!   vs `1..N` smooth normal accumulation), `mg` merging groups, Lengyel tangent generation.
//! - **Free-Form Geometry**: `cstype [rat] (bezier|bspline|cardinal|taylor|bmatrix)`, `deg`, `bmat`,
//!   `step`, `curv`, `surf`, `parm`, `end` — real De Boor NURBS & Bezier curve/surface tessellation!
//! - **Materials (`.mtl`)**: Classic (`Ka`, `Kd`, `Ks`, `Ke`, `Tf`, `Ns`, `Ni`, `d`, `d -halo`,
//!   `Tr`, `illum 0..=10`, `sharpness`) + PBR extensions (`Pr`, `Pm`, `Ps`, `Pc`, `Pcr`, `aniso`,
//!   `anisor`) + all `map_*` textures (`map_Kd`, `map_Bump`/`bump`, `norm`, `map_Ke`, `map_Pr`,
//!   `map_Pm`, `map_d`, `disp`, `decal`, `refl`) with full `-o`, `-s`, `-t`, `-bm`, `-mm`, `-clamp`
//!   UV options!

#[cfg(target_os = "emscripten")]
pub mod browser;
pub mod freeform;
pub mod mtl;
pub mod parser;
pub mod samples;
pub mod types;
pub mod wgpu_renderer;

pub use mtl::{
    FilesystemResolver, MemoryAssetResolver, ObjAssetResolver, decode_texture_bytes, parse_mtl,
};
pub use parser::{load_obj_file, parse_obj_bytes, parse_obj_str};
pub use samples::{load_sample_preset, load_sample_preset as build_sample_obj_scene};
pub use types::{
    MtlMaterial, MtlTextureMap, ObjCamera, ObjLoadOptions, ObjOverlayVertex, ObjPointCloud,
    ObjPolyline, ObjRenderConfig, ObjRenderMode, ObjRenderTelemetry, ObjSamplePreset, ObjScene,
    ObjSceneStats, ObjSubMesh, ObjTexture, ObjVertex,
};
pub use wgpu_renderer::{ObjWgpuRenderer, render_obj_cpu_fallback};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_wavefront_obj_and_mtl_features_accurately() {
        let mtl_src = r#"
newmtl FullPbrMat
Ka 0.1 0.1 0.1
Kd 0.8 0.4 0.2
Ks 0.9 0.9 0.9
Ke 0.2 0.1 0.0
Tf 0.7 0.8 0.9
Ns 240.0
Ni 1.52
Tr 0.25
illum 7
Pr 0.18
Pm 0.65
Ps 0.30
Pc 0.80
Pcr 0.05
aniso 0.4
map_Kd -o 0.1 0.2 -s 2.0 3.0 -clamp on albedo.ppm
map_Bump -bm 1.75 -s 4.0 4.0 bump.ppm
"#;
        // 2×2 P6 PPM texture bytes
        let mut ppm = b"P6\n2 2\n255\n".to_vec();
        ppm.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]);

        let obj_src = r#"
mtllib test.mtl
o ConcaveArrow
g main_group arrow
s off
usemtl FullPbrMat
# Concave 5-vertex arrow N-gon with vertex colors + line continuation!
v 0.0 0.0 0.0 1.0 0.0 0.0
v 2.0 0.0 0.0 0.0 1.0 0.0
v 1.0 1.0 0.0 0.0 0.0 1.0
v 2.0 2.0 0.0 1.0 1.0 0.0
v 0.0 2.0 0.0 1.0 0.0 1.0
vt 0.0 0.0
vt 1.0 0.0
vt 0.5 0.5
vt 1.0 1.0
vt 0.0 1.0
f -5/-5 -4/-4 -3/-3 \
  -2/-2 -1/-1
# Polyline & Point Cloud
l -5 -3 -1
p -5 -4 -3 -2 -1
"#;

        let mut res = MemoryAssetResolver::new();
        res.insert_text("test.mtl", mtl_src);
        res.insert_bytes("albedo.ppm", ppm.clone());
        res.insert_bytes("bump.ppm", ppm);

        let scene = parse_obj_str(
            "FullFeatureTest",
            obj_src,
            Some(&res),
            ObjLoadOptions {
                normalize_extent: None,
                ..Default::default()
            },
        )
        .expect("parse full OBJ");

        assert_eq!(scene.stats.ngon_count, 1);
        assert_eq!(scene.stats.triangle_count, 3, "5-gon must clip into 3 tris");
        assert!(scene.stats.has_vertex_colors);
        assert_eq!(scene.polylines.len(), 1);
        assert_eq!(scene.stats.point_count, 5);
        assert_eq!(scene.materials.len(), 1);
        assert_eq!(scene.textures.len(), 2);

        let m = &scene.materials[0];
        assert!((m.dissolve - 0.75).abs() < 1e-4, "Tr 0.25 => d 0.75");
        assert!((m.ior - 1.52).abs() < 1e-4);
        assert!((m.effective_roughness() - 0.18).abs() < 1e-4);
        assert!((m.effective_metallic() - 0.65).abs() < 1e-4);
        assert!((m.clearcoat_thickness - 0.80).abs() < 1e-4);
        let kd_map = m.map_kd.as_ref().expect("map_Kd");
        assert_eq!(kd_map.scale, [2.0, 3.0, 1.0]);
        assert!(kd_map.clamp);
        assert!(kd_map.texture_index.is_some());
        let bump_map = m.map_bump.as_ref().expect("map_Bump");
        assert!((bump_map.bump_multiplier - 1.75).abs() < 1e-4);
    }

    #[test]
    fn all_four_built_in_obj_samples_load_and_render_on_wgpu() {
        for preset in ObjSamplePreset::ALL {
            let scene = load_sample_preset(preset);
            assert!(
                scene.stats.triangle_count >= 500,
                "{preset:?} produced too few triangles: {}",
                scene.stats.triangle_count
            );
            let mut renderer = ObjWgpuRenderer::new(scene.clone());
            let cam = ObjCamera::frame_scene(&scene);
            let cfg = ObjRenderConfig {
                width: 320,
                height: 200,
                ..Default::default()
            };
            let (rgba, tel) = renderer.render(&cam, &cfg).expect("render OBJ");
            assert_eq!(rgba.len(), (tel.width * tel.height * 4) as usize);
            let first = &rgba[0..4];
            assert!(
                rgba.as_chunks::<4>().0.iter().any(|px| px != first),
                "{preset:?} rendered a flat image"
            );
        }

        let nurbs = load_sample_preset(ObjSamplePreset::NurbsVaseAndCurves);
        assert!(nurbs.stats.freeform_surface_count >= 1);
        assert!(nurbs.stats.freeform_curve_count >= 4);
        assert!(nurbs.stats.polyline_count >= 10);
        assert!(nurbs.stats.point_count >= 60);
    }

    #[test]
    fn parse_obj_bytes_handles_scientific_notation_inline_comments_and_wireframe_mode() {
        let obj = b"# Header comment\r\n\
o QuadTest\r\n\
v -1.0e0 0.0 0.0 # inline comment\r\n\
v +1.0e0 0.0 0.0#glued comment\r\n\
v 1.0 2.0e0 0.0\r\n\
v -1.0 2.0 0.0\r\n\
vn 0.0 0.0 1.0\r\n\
vt 0.0 0.0\r\n\
vt 1.0 0.0\r\n\
vt 1.0 1.0\r\n\
vt 0.0 1.0\r\n\
f 1/1/1 2/2/1 \\\r\n\
  3/3/1 4/4/1\r\n";

        let scene = parse_obj_bytes(
            "QuadTest",
            obj,
            None,
            ObjLoadOptions {
                normalize_extent: None,
                ..Default::default()
            },
        )
        .expect("parse_obj_bytes");

        assert_eq!(scene.stats.raw_positions, 4);
        assert_eq!(scene.stats.triangle_count, 2);
        assert_eq!(scene.submeshes.len(), 1);
        assert_eq!(std::mem::size_of::<ObjVertex>(), 64);

        let cam = ObjCamera::frame_scene(&scene);
        let mut renderer = ObjWgpuRenderer::new(scene.clone());
        for mode in ObjRenderMode::ALL {
            let cfg = ObjRenderConfig {
                width: 160,
                height: 120,
                mode,
                ..Default::default()
            };
            let (gpu_rgba, tel) = renderer.render(&cam, &cfg).expect("gpu render");
            assert_eq!(gpu_rgba.len(), (tel.width * tel.height * 4) as usize);
            let cpu_rgba = render_obj_cpu_fallback(&scene, &cam, &cfg, 160, 120);
            assert_eq!(cpu_rgba.len(), 160 * 120 * 4);
            let bg = &cpu_rgba[0..4];
            assert!(
                cpu_rgba.as_chunks::<4>().0.iter().any(|px| px != bg),
                "CPU fallback rendered flat image for {mode:?}"
            );
        }
    }
}
