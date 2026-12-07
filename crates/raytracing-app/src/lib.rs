//! FerroUI Ray Tracing Studio — interactive multi-tier ProGPU ray tracing samples for
//! desktop (macOS Metal Hardware Ray Query, Vulkan Hardware RT Pipelines / Ray Query, DX12,
//! GPU Compute SAH-BVH, CPU Reference) and browser (ProGPU WebGPU + fast wasm brotli loader).

pub mod app;
#[cfg(not(target_os = "emscripten"))]
pub mod desktop;
pub mod engine;
pub mod ui;
