//! FerroUI 3D Ray Tracing Studio — thin desktop + browser application host built from reusable crates:
//! - [`ferroui_rt_core`] — headless 3D scene graph, parametric modeling, camera rig, ray picking, undo/redo
//! - [`ferroui_rt_engine`] — high-performance multi-tier ProGPU ray tracing engine (Desktop wgpu 31 + Browser WebGPU)
//! - [`ferroui_rt_ui_effects`] — real-time ray-traced UI effects (glass lenses, soft 3D cursor shadows, brushed chrome, GI)
//! - [`ferroui_rt_studio_ui`] — modern dark-neutral 3D DCC Studio workspace shell

pub mod app;
#[cfg(not(target_os = "emscripten"))]
pub mod desktop;

pub use ferroui_rt_core as core;
pub use ferroui_rt_engine as engine;
pub use ferroui_rt_studio_ui as ui;
pub use ferroui_rt_ui_effects as ui_effects;
