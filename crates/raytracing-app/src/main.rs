#![cfg_attr(target_os = "emscripten", no_main)]

#[cfg(target_os = "emscripten")]
use wasm_bindgen::prelude::*;

#[cfg(target_os = "emscripten")]
#[wasm_bindgen(js_name = runMain)]
pub fn run_main(query: &str) -> Result<(), JsValue> {
    use ferroui_browser::{
        BrowserAppBuilder, BrowserPlatformOptions, BrowserRenderer, BrowserRenderingMode,
    };
    use ferroui_progpu::ProGpuApplicationExtensions;

    ferroui_browser::register_progpu_renderer(|builder| builder.use_progpu());
    let mut options = BrowserPlatformOptions::default();
    options.renderer = BrowserRenderer::ProGpu;
    options.rendering_mode = vec![BrowserRenderingMode::WebGPU];
    for item in query.trim_start_matches('?').split('&') {
        let Some((key, value)) = item.split_once('=') else {
            continue;
        };
        if key == "RenderingMode" {
            if let Some(mode) = BrowserRenderingMode::parse(value) {
                if matches!(mode, BrowserRenderingMode::WebGPU) {
                    options.rendering_mode = vec![mode];
                }
            }
        }
    }
    options.register_ferro_service_worker = false;
    raytracing_app::app::build_app().start_browser_app("out", Some(options));
    Ok(())
}

#[cfg(not(target_os = "emscripten"))]
fn main() {
    std::process::exit(raytracing_app::desktop::run());
}
