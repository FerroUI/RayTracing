//! Browser WebGPU 4× MSAA Reverse-Z PBR Wavefront OBJ Renderer Bridge (`#[cfg(target_os = "emscripten")]`).
//!
//! Shares the browser's live WebGPU `GPUDevice` / `GPUQueue` initialized by `wwwroot/rt-webgpu-bridge.js`,
//! executing the exact same canonical `wgpu_shader.wgsl` with compact 36-byte packed vertices,
//! single merged vertex/index buffers, material-batched draw calls, real `GPUTexture` maps,
//! and double-buffered async `mapAsync` readback.

use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_name = progpuObjGpuInit)]
    pub fn init(wgsl_source: &str);

    #[wasm_bindgen(js_name = progpuObjGpuReady)]
    pub fn is_ready() -> bool;

    #[wasm_bindgen(js_name = progpuObjGpuFailed)]
    pub fn is_failed() -> bool;

    #[wasm_bindgen(js_name = progpuObjGpuAdapterName)]
    pub fn adapter_name() -> String;

    #[wasm_bindgen(js_name = progpuObjGpuClearTextures)]
    pub fn clear_textures();

    #[wasm_bindgen(js_name = progpuObjGpuUploadTexture)]
    pub fn upload_texture(width: u32, height: u32, rgba: &[u8]) -> bool;

    #[wasm_bindgen(js_name = progpuObjGpuUploadScene)]
    pub fn upload_scene(
        vertices: &[u8],
        indices: &[u8],
        materials: &[u8],
        mat_tex_indices: &[u32],
        batches: &[u32],
        curves: &[u8],
        points: &[u8],
    ) -> bool;

    #[wasm_bindgen(js_name = progpuObjGpuUploadWireframe)]
    pub fn upload_wireframe(wire_verts: &[u8]) -> bool;

    #[wasm_bindgen(js_name = progpuObjGpuDispatch)]
    pub fn dispatch(
        frame_uniforms: &[u8],
        width: u32,
        height: u32,
        show_floor: bool,
        show_wireframe: bool,
        show_curves: bool,
        show_points: bool,
    ) -> bool;

    #[wasm_bindgen(js_name = progpuObjGpuTakeFrameInto)]
    pub fn take_frame_into(dst: &mut [u8]) -> u32;

    #[wasm_bindgen(js_name = progpuObjGpuLastMs)]
    pub fn last_ms() -> f64;
}
