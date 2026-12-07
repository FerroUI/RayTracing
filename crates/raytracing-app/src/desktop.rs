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
/// - `--render-smoke <out.png>`: renders Architectural Showroom on best ProGPU tier
/// - `--render-ui-fx <out.png>`: renders Real-Time Ray-Traced UI Effects (Refractive Glass & Lens)
/// - `--capture-ui <out.png> [width] [height]`: renders the complete 3D DCC Studio UI headlessly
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
    if let Some(index) = args.iter().position(|arg| arg == "--capture-ui") {
        let Some(path) = args.get(index + 1) else {
            eprintln!("Usage: raytracing-app --capture-ui <output.png> [width] [height]");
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
        return capture_ui_png(path, width, height);
    }

    let software = args.iter().any(|arg| arg == "--software");
    let builder = configure(crate::app::build_app(), software);
    builder.start_with_classic_desktop_lifetime(&args)
}

fn capture_ui_png(out_path: &str, width: u32, height: u32) -> i32 {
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
