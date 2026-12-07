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
                wm_class: Some("FerroUIRayTracing".to_owned()),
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

/// Launch the interactive desktop window or run `--render-smoke <out.png>`.
pub fn run() -> i32 {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(index) = args.iter().position(|arg| arg == "--render-smoke") {
        let Some(path) = args.get(index + 1) else {
            eprintln!("Usage: raytracing-app --render-smoke <output.png>");
            return 2;
        };
        return render_smoke_png(path);
    }

    let software = args.iter().any(|arg| arg == "--software");
    let builder = configure(crate::app::build_app(), software);
    builder.start_with_classic_desktop_lifetime(&args)
}

fn render_smoke_png(out_path: &str) -> i32 {
    use crate::engine::RayTracingEngine;
    use progpu::ray_tracing::{RayTracingPresetScene, RayTracingRenderSettings};

    let mut engine = RayTracingEngine::new();
    engine.load_preset(RayTracingPresetScene::ReflectiveSpheres);
    let mut settings = RayTracingRenderSettings {
        width: 640,
        height: 400,
        samples_per_frame: 4,
        max_bounces: 5,
        frame_index: 0,
        ..Default::default()
    };
    let mut last_rgba = Vec::new();
    let mut last_report = None;
    for frame in 0..8 {
        settings.frame_index = frame;
        match engine.render_frame(&settings) {
            Ok((rgba, report)) => {
                last_rgba = rgba;
                last_report = Some(report);
            }
            Err(err) => {
                eprintln!("RayTracing smoke render failed: {err}");
                return 1;
            }
        }
    }
    let Some(img) = image::RgbaImage::from_raw(settings.width, settings.height, last_rgba) else {
        eprintln!("Invalid RGBA8 frame dimensions");
        return 1;
    };
    if let Err(err) = img.save(out_path) {
        eprintln!("Failed to save {out_path}: {err}");
        return 1;
    }
    if let Some(r) = last_report {
        println!(
            "Saved {out_path} ({}x{}, tier={}, spp={}, tris={}, {:.1}ms)",
            r.width,
            r.height,
            r.active_tier.display_name(),
            r.total_samples_per_pixel,
            r.triangle_count,
            r.render_ms
        );
    }
    0
}
