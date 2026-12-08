//! Browser WebGPU Nanite Virtualized Geometry Bridge (`#[cfg(target_os = "emscripten")]`).
//!
//! Dispatches the exact same 4 canonical WGSL compute shaders (`NANITE_CULL_WGSL`,
//! `NANITE_RASTER_WGSL`, `NANITE_HIZ_WGSL`, `NANITE_SHADE_WGSL`) on the browser's native
//! WebGPU device via `wwwroot/rt-webgpu-bridge.js` with double-buffered staging readback.

use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_name = progpuNaniteInit)]
    pub fn init(cull_wgsl: &str, raster_wgsl: &str, hiz_wgsl: &str, shade_wgsl: &str);

    #[wasm_bindgen(js_name = progpuNaniteReady)]
    pub fn is_ready() -> bool;

    #[wasm_bindgen(js_name = progpuNaniteUploadScene)]
    pub fn upload_scene(
        instances: &[u8],
        clusters: &[u8],
        vertices: &[u8],
        indices: &[u8],
        instance_count: u32,
    ) -> bool;

    #[wasm_bindgen(js_name = progpuNaniteDispatch)]
    pub fn dispatch(uniforms: &[u8], width: u32, height: u32) -> bool;

    #[wasm_bindgen(js_name = progpuNaniteTakeFrame)]
    pub fn take_frame() -> JsValue;

    #[wasm_bindgen(js_name = progpuNaniteReadCounters)]
    pub fn read_counters() -> JsValue;

    #[wasm_bindgen(js_name = progpuNaniteLastMs)]
    pub fn last_ms() -> f64;
}
