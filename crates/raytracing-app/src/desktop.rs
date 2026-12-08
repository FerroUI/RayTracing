//! Native desktop launcher using FerroUI platform backends and ProGPU rendering.

use ferroui_controls::AppBuilder;
use ferroui_progpu::ProGpuApplicationExtensions;
use std::rc::Rc;

/// Configure platform + ProGPU render backend on desktop hosts.
pub fn configure(builder: AppBuilder, software: bool) -> AppBuilder {
    let builder = builder.use_progpu();

    #[cfg(target_os = "macos")]
    {
        use ferroui_native::{
            FerroNativePlatformExtensions, FerroNativePlatformOptions, FerroNativeRenderingMode,
        };
        let modes = if software {
            vec![FerroNativeRenderingMode::Software]
        } else {
            vec![
                FerroNativeRenderingMode::Metal,
                FerroNativeRenderingMode::Software,
            ]
        };
        builder
            .with(Rc::new(FerroNativePlatformOptions {
                rendering_mode: modes,
                ..FerroNativePlatformOptions::default()
            }))
            .use_ferro_native()
    }

    #[cfg(target_os = "linux")]
    {
        use ferroui_x11::{FerroX11PlatformExtensions, X11PlatformOptions, X11RenderingMode};
        let modes = if software {
            vec![X11RenderingMode::Software]
        } else {
            vec![X11RenderingMode::Glx, X11RenderingMode::Software]
        };
        builder
            .with(Rc::new(X11PlatformOptions {
                rendering_mode: modes,
                wm_class: Some("FerroUI3DStudio".to_owned()),
                use_retained_framebuffer: Some(true),
                use_x_shm_framebuffer: Some(true),
                ..X11PlatformOptions::default()
            }))
            .use_x11()
    }

    #[cfg(windows)]
    {
        use ferroui_win32::{Win32ApplicationExtensions, Win32PlatformOptions, Win32RenderingMode};
        let modes = if software {
            vec![Win32RenderingMode::Software]
        } else {
            vec![Win32RenderingMode::Wgl, Win32RenderingMode::Software]
        };
        builder
            .with(Rc::new(Win32PlatformOptions {
                rendering_mode: modes,
                ..Win32PlatformOptions::default()
            }))
            .use_win32()
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        let _ = (builder, software);
        panic!("Native desktop launcher supports macOS, Linux/X11, and Windows");
    }
}

/// Launch the interactive desktop window or run headless smoke renders:
/// - `--load-obj <file.obj>`: opens the interactive Studio directly with the given `.obj` loaded
/// - `--render-smoke <out.png>`: renders Architectural Showroom on best ProGPU tier
/// - `--render-ui-fx <out.png>`: renders Real-Time Ray-Traced UI Effects (Refractive Glass & Lens)
/// - `--render-nanite <out.png> [preset] [vis_mode]`: renders Nanite 100M+ virtualized geometry
/// - `--render-obj-wgpu <pbr|nurbs|arch|highpoly|file.obj> <out.png> [mode]`: renders Wavefront OBJ via hardware wgpu 31 PBR
/// - `--render-obj-rt <pbr|nurbs|arch|highpoly|file.obj> <out.png>`: imports Wavefront OBJ into ProGPU Ray Tracer & renders
/// - `--render-obj-nanite <pbr|nurbs|arch|highpoly|file.obj> <out.png> [grid_n]`: converts Wavefront OBJ into Nanite Cluster DAG & renders
/// - `--bench-nanite`: benchmarks all 4 multi-million-triangle Nanite scenes on GPU
/// - `--capture-ui <out.png> [width] [height] [nanite|obj]`: renders the complete 3D DCC Studio UI headlessly
pub fn run() -> i32 {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(index) = args.iter().position(|arg| arg == "--render-smoke") {
        let Some(path) = args.get(index + 1) else {
            eprintln!("Usage: raytracing-app --render-smoke <output.png>");
            return 2;
        };
        return render_smoke_png(path);
    }
    if let Some(index) = args.iter().position(|arg| arg == "--render-ui-fx") {
        let Some(path) = args.get(index + 1) else {
            eprintln!("Usage: raytracing-app --render-ui-fx <output.png>");
            return 2;
        };
        return render_ui_fx_png(path);
    }
    if let Some(index) = args.iter().position(|arg| arg == "--render-nanite") {
        let Some(path) = args.get(index + 1) else {
            eprintln!(
                "Usage: raytracing-app --render-nanite <output.png> [ruins|citadel|gallery|canyon] [lit|clusters|tris|lod|swhw|overdraw|normals|hiz|instances]"
            );
            return 2;
        };
        let preset_arg = args.get(index + 2).map(String::as_str).unwrap_or("ruins");
        let vis_arg = args.get(index + 3).map(String::as_str).unwrap_or("lit");
        return render_nanite_png(path, preset_arg, vis_arg);
    }
    if let Some(index) = args.iter().position(|arg| arg == "--render-obj-wgpu") {
        let (Some(src), Some(out)) = (args.get(index + 1), args.get(index + 2)) else {
            eprintln!(
                "Usage: raytracing-app --render-obj-wgpu <pbr|nurbs|arch|highpoly|file.obj> <output.png> [pbr|wire|normals|uv|vtx]"
            );
            return 2;
        };
        let mode_arg = args.get(index + 3).map(String::as_str).unwrap_or("pbr");
        return render_obj_wgpu_png(src, out, mode_arg);
    }
    if let Some(index) = args.iter().position(|arg| arg == "--render-obj-rt") {
        let (Some(src), Some(out)) = (args.get(index + 1), args.get(index + 2)) else {
            eprintln!(
                "Usage: raytracing-app --render-obj-rt <pbr|nurbs|arch|highpoly|file.obj> <output.png> [auto|hw|bvh|cpu]"
            );
            return 2;
        };
        let tier_arg = args.get(index + 3).map(String::as_str).unwrap_or("auto");
        return render_obj_rt_png(src, out, tier_arg);
    }
    if let Some(index) = args.iter().position(|arg| arg == "--render-obj-nanite") {
        let (Some(src), Some(out)) = (args.get(index + 1), args.get(index + 2)) else {
            eprintln!(
                "Usage: raytracing-app --render-obj-nanite <pbr|nurbs|arch|highpoly|file.obj> <output.png> [grid_n]"
            );
            return 2;
        };
        let grid_n = args
            .get(index + 3)
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(8);
        return render_obj_nanite_png(src, out, grid_n);
    }
    if args.iter().any(|arg| arg == "--bench-nanite") {
        return bench_nanite_all();
    }
    if let Some(index) = args.iter().position(|arg| arg == "--capture-ui") {
        let Some(path) = args.get(index + 1) else {
            eprintln!(
                "Usage: raytracing-app --capture-ui <output.png> [width] [height] [nanite|obj]"
            );
            return 2;
        };
        let width = args
            .get(index + 2)
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(1280);
        let height = args
            .get(index + 3)
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(800);
        let mode = args.get(index + 4).map(String::as_str).unwrap_or("studio");
        return capture_ui_png(path, width, height, mode);
    }

    if let Some(index) = args.iter().position(|arg| arg == "--load-obj")
        && let Some(path) = args.get(index + 1)
    {
        crate::app::set_initial_obj_path(Some(path.clone()));
    }

    let software = args.iter().any(|arg| arg == "--software");
    let builder = configure(crate::app::build_app(), software);
    builder.start_with_classic_desktop_lifetime(&args)
}

fn capture_ui_png(out_path: &str, width: u32, height: u32, mode: &str) -> i32 {
    use ferroui_base::PixelRect;
    use ferroui_base::platform::PixelFormats;
    use ferroui_controls::{Control, Window};
    use ferroui_headless::{
        FerroHeadlessPlatformExtensions, FerroHeadlessPlatformOptions, HeadlessWindowExtensions,
    };
    use ferroui_rt_studio_ui::RayTracingStudio;

    crate::app::build_app()
        .use_progpu()
        .use_headless(FerroHeadlessPlatformOptions {
            use_headless_drawing: false,
            should_render_on_ui_thread: true,
            frame_buffer_format: PixelFormats::RGBA8888,
            ..Default::default()
        })
        .setup_without_starting();

    let studio = RayTracingStudio::new();
    match mode {
        "nanite" => {
            studio.focus_nanite_workspace(
                Some(ferroui_nanite::NanitePresetScene::AncientColumnValley),
                Some(ferroui_nanite::NaniteVisualizationMode::LitPbr),
            );
        }
        "obj" => {
            studio.focus_obj_workspace(Some(ferroui_obj::ObjSamplePreset::PbrMaterialShowcase));
        }
        _ => {}
    }
    let window = Window::new();
    window.set_width(width as f64);
    window.set_height(height as f64);
    window.set_content(Some(Control::boxed(studio.root())));
    window.show();

    // First capture triggers layout so Viewport stage & Timeline ruler obtain final bounds
    let _ = window.capture_rendered_frame();
    for _ in 0..4 {
        studio.render_one_step(false);
    }
    let Some(frame) = window.capture_rendered_frame() else {
        eprintln!("Failed to capture headless UI frame");
        return 1;
    };
    let size = frame.pixel_size();
    let w = size.width as u32;
    let h = size.height as u32;
    let stride = (w * 4) as i32;
    let mut pixels = vec![0u8; (w as usize) * (h as usize) * 4];
    frame.copy_pixels(
        PixelRect::new(0, 0, size.width, size.height),
        &mut pixels,
        stride,
    );
    let Some(img) = image::RgbaImage::from_raw(w, h, pixels) else {
        eprintln!("Invalid UI capture dimensions {w}x{h}");
        return 1;
    };
    if let Err(err) = img.save(out_path) {
        eprintln!("Failed to save {out_path}: {err}");
        return 1;
    }
    println!("Saved UI capture {out_path} ({w}x{h})");
    0
}

fn render_smoke_png(out_path: &str) -> i32 {
    use ferroui_rt_core::StudioPresetScene;
    use ferroui_rt_engine::{StudioRayTracingEngine, StudioRenderConfig};

    let mut engine = StudioRayTracingEngine::new();
    engine.load_preset(StudioPresetScene::ArchitecturalShowroom);
    let config = StudioRenderConfig {
        width: 800,
        height: 500,
        samples_per_frame: 4,
        max_bounces: 6,
        ..Default::default()
    };
    let mut last_rgba = Vec::new();
    let mut last_report = None;
    for _ in 0..8 {
        match engine.render_frame(&config, false) {
            Ok((rgba, report)) => {
                last_rgba = rgba;
                last_report = Some(report);
            }
            Err(err) => {
                eprintln!("3D Studio smoke render failed: {err}");
                return 1;
            }
        }
    }
    let Some(img) = image::RgbaImage::from_raw(config.width, config.height, last_rgba) else {
        eprintln!("Invalid RGBA8 dimensions");
        return 1;
    };
    if let Err(err) = img.save(out_path) {
        eprintln!("Failed to save {out_path}: {err}");
        return 1;
    }
    if let Some(r) = last_report {
        println!(
            "Saved {out_path} ({}x{}, tier={}, spp={}, tris={}, {:.1}ms, {:.1} Mrays/s)",
            r.width,
            r.height,
            r.active_tier.display_name(),
            r.total_samples_per_pixel,
            r.triangle_count,
            r.render_ms,
            r.mrays_per_sec
        );
    }
    0
}

fn render_ui_fx_png(out_path: &str) -> i32 {
    use ferroui_rt_ui_effects::{
        UiEffectParams, UiRayTracingEffectMode, UiRayTracingEffectsEngine,
    };

    let mut engine = UiRayTracingEffectsEngine::new();
    let params = UiEffectParams {
        mode: UiRayTracingEffectMode::RefractiveGlassCards,
        width: 800,
        height: 500,
        pointer_x: 0.42,
        pointer_y: 0.44,
        animate_light: false,
        time: 1.2,
        ..Default::default()
    };
    match engine.render(&params) {
        Ok((rgba, r)) => {
            let Some(img) = image::RgbaImage::from_raw(r.width, r.height, rgba) else {
                eprintln!("Invalid UI FX dimensions");
                return 1;
            };
            if let Err(err) = img.save(out_path) {
                eprintln!("Failed to save {out_path}: {err}");
                return 1;
            }
            println!(
                "Saved {out_path} ({}x{}, {:.2}ms, {})",
                r.width, r.height, r.render_ms, r.backend_label
            );
            0
        }
        Err(err) => {
            eprintln!("UI FX render failed: {err}");
            1
        }
    }
}

fn render_nanite_png(out_path: &str, preset_arg: &str, vis_arg: &str) -> i32 {
    use ferroui_nanite::{
        NaniteEngine, NanitePresetScene, NaniteRenderConfig, NaniteVisualizationMode,
    };

    let preset = match preset_arg {
        "citadel" => NanitePresetScene::MegacityCitadel,
        "gallery" | "100m" => NanitePresetScene::SculptedGallery100M,
        "canyon" => NanitePresetScene::CanyonCliffs,
        _ => NanitePresetScene::AncientColumnValley,
    };
    let vis_mode = match vis_arg {
        "clusters" => NaniteVisualizationMode::Clusters,
        "tris" | "triangles" => NaniteVisualizationMode::Triangles,
        "lod" => NaniteVisualizationMode::LodLevel,
        "swhw" => NaniteVisualizationMode::RasterizerPath,
        "overdraw" => NaniteVisualizationMode::Overdraw,
        "normals" => NaniteVisualizationMode::WorldNormals,
        "hiz" => NaniteVisualizationMode::HiZDepth,
        "instances" => NaniteVisualizationMode::Instances,
        _ => NaniteVisualizationMode::LitPbr,
    };

    let mut engine = NaniteEngine::new(preset);
    let cam = engine.default_camera();
    let cfg = NaniteRenderConfig {
        width: 1280,
        height: 720,
        vis_mode,
        ..Default::default()
    };

    // Run 3 warm-up frames so temporal Hi-Z occlusion pyramid is populated & GPU clocks settle
    let mut last_rgba = Vec::new();
    let mut last_tel = None;
    for _ in 0..4 {
        match engine.render(&cam, &cfg) {
            Ok((rgba, tel)) => {
                last_rgba = rgba;
                last_tel = Some(tel);
            }
            Err(err) => {
                eprintln!("Nanite render failed: {err}");
                return 1;
            }
        }
    }

    let Some(tel) = last_tel else {
        eprintln!("No Nanite frame rendered");
        return 1;
    };
    let Some(img) = image::RgbaImage::from_raw(tel.width, tel.height, last_rgba) else {
        eprintln!(
            "Invalid Nanite RGBA dimensions {}x{}",
            tel.width, tel.height
        );
        return 1;
    };
    if let Err(err) = img.save(out_path) {
        eprintln!("Failed to save {out_path}: {err}");
        return 1;
    }
    println!(
        "Saved {out_path} ({}x{}, {}, {:.1}M vTris, {:.1}K drawn, SW={} HW={} clusters, culled frust={} hiz={} cone={} lod={}, {:.2}ms / {:.0} FPS, {:.1} Virtual GTris/s, {})",
        tel.width,
        tel.height,
        vis_mode.label(),
        tel.total_virtual_triangles as f64 / 1.0e6,
        tel.rendered_triangles as f64 / 1.0e3,
        tel.visible_sw_clusters,
        tel.visible_hw_clusters,
        tel.culled_frustum,
        tel.culled_hiz,
        tel.culled_backface,
        tel.culled_lod,
        tel.render_ms,
        tel.smoothed_fps,
        tel.virtual_gtris_per_sec,
        tel.backend_label,
    );
    0
}

fn load_cli_obj_scene(src: &str) -> Result<ferroui_obj::ObjScene, String> {
    match src.to_ascii_lowercase().as_str() {
        "pbr" | "showcase" => Ok(ferroui_obj::build_sample_obj_scene(
            ferroui_obj::ObjSamplePreset::PbrMaterialShowcase,
        )),
        "nurbs" | "vase" | "curves" => Ok(ferroui_obj::build_sample_obj_scene(
            ferroui_obj::ObjSamplePreset::NurbsVaseAndCurves,
        )),
        "arch" | "pavilion" => Ok(ferroui_obj::build_sample_obj_scene(
            ferroui_obj::ObjSamplePreset::ArchitecturalPavilion,
        )),
        "highpoly" | "sculpt" | "knot" => Ok(ferroui_obj::build_sample_obj_scene(
            ferroui_obj::ObjSamplePreset::SculptedHighPolyNanite,
        )),
        _ => ferroui_obj::load_obj_file(src, ferroui_obj::ObjLoadOptions::default()),
    }
}

fn render_obj_wgpu_png(src: &str, out_path: &str, mode_arg: &str) -> i32 {
    use ferroui_obj::{ObjCamera, ObjRenderConfig, ObjRenderMode, ObjWgpuRenderer};

    let scene = match load_cli_obj_scene(src) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("Failed to load OBJ '{src}': {err}");
            return 1;
        }
    };
    let mode = match mode_arg {
        "wire" | "wireframe" => ObjRenderMode::WireframeOverlay,
        "normals" => ObjRenderMode::WorldNormals,
        "uv" => ObjRenderMode::UvChecker,
        "vtx" | "color" => ObjRenderMode::VertexColors,
        _ => ObjRenderMode::ShadedPbr,
    };
    let cam = ObjCamera::frame_bounds(scene.bounds_min, scene.bounds_max);
    let name = scene.name.clone();
    let mut renderer = ObjWgpuRenderer::new(scene);
    let cfg = ObjRenderConfig {
        width: 1280,
        height: 720,
        mode,
        ..Default::default()
    };
    match renderer.render(&cam, &cfg) {
        Ok((rgba, tel)) => {
            let Some(img) = image::RgbaImage::from_raw(tel.width, tel.height, rgba) else {
                eprintln!("Invalid OBJ RGBA dimensions {}x{}", tel.width, tel.height);
                return 1;
            };
            if let Err(err) = img.save(out_path) {
                eprintln!("Failed to save {out_path}: {err}");
                return 1;
            }
            println!(
                "Saved {out_path} (OBJ='{name}', {}x{}, {} tris, {} sub, {} mtls, {} tex, {} curves, {} pts, {:.2}ms, {})",
                tel.width,
                tel.height,
                tel.triangle_count,
                tel.submesh_count,
                tel.material_count,
                tel.texture_count,
                tel.polyline_count,
                tel.point_count,
                tel.render_ms,
                tel.backend_label,
            );
            0
        }
        Err(err) => {
            eprintln!("OBJ wgpu render failed: {err}");
            1
        }
    }
}

fn render_obj_rt_png(src: &str, out_path: &str, tier_arg: &str) -> i32 {
    use ferroui_rt_engine::{StudioRayTracingEngine, StudioRenderConfig};
    use progpu::ray_tracing::RayTracingBackendPreference;

    let scene = match load_cli_obj_scene(src) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("Failed to load OBJ '{src}': {err}");
            return 1;
        }
    };
    let name = scene.name.clone();
    let mut engine = StudioRayTracingEngine::new();
    let imported = engine.import_obj_scene(&scene, true);
    let backend_preference = match tier_arg {
        "bvh" => RayTracingBackendPreference::ComputeBvh,
        "cpu" => RayTracingBackendPreference::CpuReference,
        "hw" => RayTracingBackendPreference::HardwareRayQuery,
        _ => RayTracingBackendPreference::Auto,
    };
    let config = StudioRenderConfig {
        width: 960,
        height: 600,
        samples_per_frame: 4,
        max_bounces: 6,
        backend_preference,
        ..Default::default()
    };
    let mut last_rgba = Vec::new();
    let mut last_report = None;
    for _ in 0..8 {
        match engine.render_frame(&config, false) {
            Ok((rgba, report)) => {
                last_rgba = rgba;
                last_report = Some(report);
            }
            Err(err) => {
                eprintln!("OBJ RT render failed: {err}");
                return 1;
            }
        }
    }
    let Some(r) = last_report else {
        eprintln!("No OBJ RT frame rendered");
        return 1;
    };
    let Some(img) = image::RgbaImage::from_raw(r.width, r.height, last_rgba) else {
        eprintln!("Invalid OBJ RT RGBA dimensions");
        return 1;
    };
    if let Err(err) = img.save(out_path) {
        eprintln!("Failed to save {out_path}: {err}");
        return 1;
    }
    println!(
        "Saved {out_path} (OBJ->RT '{name}', {imported} meshes, {}x{}, tier={}, spp={}, tris={}, {:.1}ms, {:.1} Mrays/s)",
        r.width,
        r.height,
        r.active_tier.display_name(),
        r.total_samples_per_pixel,
        r.triangle_count,
        r.render_ms,
        r.mrays_per_sec,
    );
    0
}

fn render_obj_nanite_png(src: &str, out_path: &str, grid_n: u32) -> i32 {
    use ferroui_nanite::{NaniteEngine, NanitePresetScene, NaniteRenderConfig};

    let scene = match load_cli_obj_scene(src) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("Failed to load OBJ '{src}': {err}");
            return 1;
        }
    };
    let name = scene.name.clone();
    let mut engine = NaniteEngine::new(NanitePresetScene::AncientColumnValley);
    let cam = engine.load_obj_scene(&scene, grid_n);
    let cfg = NaniteRenderConfig {
        width: 1280,
        height: 720,
        ..Default::default()
    };
    let mut last_rgba = Vec::new();
    let mut last_tel = None;
    for _ in 0..4 {
        match engine.render(&cam, &cfg) {
            Ok((rgba, tel)) => {
                last_rgba = rgba;
                last_tel = Some(tel);
            }
            Err(err) => {
                eprintln!("OBJ Nanite render failed: {err}");
                return 1;
            }
        }
    }
    let Some(tel) = last_tel else {
        eprintln!("No OBJ Nanite frame rendered");
        return 1;
    };
    let Some(img) = image::RgbaImage::from_raw(tel.width, tel.height, last_rgba) else {
        eprintln!("Invalid OBJ Nanite RGBA dimensions");
        return 1;
    };
    if let Err(err) = img.save(out_path) {
        eprintln!("Failed to save {out_path}: {err}");
        return 1;
    }
    println!(
        "Saved {out_path} (OBJ->Nanite '{name}' {grid_n}x{grid_n}, {}x{}, {:.2}M vTris, {:.1}K drawn, SW={} HW={} clusters, {:.2}ms / {:.0} FPS, {})",
        tel.width,
        tel.height,
        tel.total_virtual_triangles as f64 / 1.0e6,
        tel.rendered_triangles as f64 / 1.0e3,
        tel.visible_sw_clusters,
        tel.visible_hw_clusters,
        tel.render_ms,
        tel.smoothed_fps,
        tel.backend_label,
    );
    0
}

fn bench_nanite_all() -> i32 {
    use ferroui_nanite::{NaniteEngine, NanitePresetScene, NaniteRenderConfig};

    println!("=== FerroUI Nanite Virtualized Micropolygon Geometry Benchmark (1280x720) ===");
    let mut engine = NaniteEngine::new(NanitePresetScene::AncientColumnValley);
    let cfg = NaniteRenderConfig {
        width: 1280,
        height: 720,
        ..Default::default()
    };

    for preset in NanitePresetScene::ALL {
        let build_t0 = std::time::Instant::now();
        let cam = engine.load_preset(preset);
        let build_ms = build_t0.elapsed().as_secs_f64() * 1000.0;

        // 3 warmup frames (populates Hi-Z) + 20 timed frames
        for _ in 0..3 {
            if let Err(e) = engine.render(&cam, &cfg) {
                eprintln!("Warmup failed on {:?}: {e}", preset);
                return 1;
            }
        }
        let mut total_ms = 0.0_f64;
        let mut min_ms = f64::INFINITY;
        let mut last_tel = None;
        let frames = 20;
        for _ in 0..frames {
            match engine.render(&cam, &cfg) {
                Ok((_, tel)) => {
                    total_ms += tel.render_ms;
                    min_ms = min_ms.min(tel.render_ms);
                    last_tel = Some(tel);
                }
                Err(e) => {
                    eprintln!("Bench frame failed on {:?}: {e}", preset);
                    return 1;
                }
            }
        }
        if let Some(t) = last_tel {
            let avg_ms = total_ms / frames as f64;
            let avg_fps = 1000.0 / avg_ms.max(0.05);
            let v_gtris = (t.total_virtual_triangles as f64) / (avg_ms * 1.0e6);
            println!(
                "{:<16} | build {:6.1}ms | {:6.1}M vTris ({:4} inst) | drawn {:6.1}K tris (SW {:4} / HW {:3}) | culled H:{:5} C:{:5} F:{:5} | avg {:5.2}ms (min {:5.2}ms, {:5.0} FPS) | {:6.1} Virtual GTris/s | {}",
                preset.title(),
                build_ms,
                t.total_virtual_triangles as f64 / 1.0e6,
                t.total_instances,
                t.rendered_triangles as f64 / 1.0e3,
                t.visible_sw_clusters,
                t.visible_hw_clusters,
                t.culled_hiz,
                t.culled_backface,
                t.culled_frustum,
                avg_ms,
                min_ms,
                avg_fps,
                v_gtris,
                t.backend_label,
            );
        }
    }
    0
}
