//! Cross-platform ProGPU ray tracing engine for FerroUI/RayTracing.
//!
//! - **Desktop (`not(target_os = "emscripten")`)**: initializes a live `wgpu 31` device via
//!   [`progpu::ray_tracing::request_ray_tracing_device`] with experimental ray tracing features
//!   enabled, unlocking:
//!   1. Hardware Ray Tracing Pipelines (Vulkan `VK_KHR_ray_tracing_pipeline`, wgpu 31 PR #10144),
//!   2. Hardware Inline Ray Queries (Apple Silicon Metal / Vulkan / DX12 BLAS+TLAS),
//!   3. Portable GPU Compute SAH-BVH (`RayTracingComputeBvh.wgsl`),
//!   4. Deterministic CPU SAH-BVH Reference (`CpuRayTracer`).
//! - **Browser (`target_os = "emscripten"`)**: dispatches ProGPU's exact canonical
//!   `RayTracingComputeBvh.wgsl` through the browser WebGPU bridge (`rt-webgpu-bridge.js`) with
//!   async double-buffered readback, seamlessly falling back to progressive `CpuRayTracer` while
//!   WebGPU initializes or on browsers without WebGPU.

use progpu::ray_tracing::{
    CpuRayTracer, RayTracingBackendPreference, RayTracingCamera, RayTracingCapabilities,
    RayTracingPresetScene, RayTracingRenderSettings, RayTracingScene, RayTracingSceneBuffers,
    RayTracingTier,
};
use std::time::Instant;

/// Interactive spherical orbit camera around a 3D focus point.
#[derive(Clone, Copy, Debug)]
pub struct CameraOrbit {
    pub target: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y_degrees: f32,
    pub aperture: f32,
    pub focus_distance: f32,
}

impl CameraOrbit {
    /// Extract an interactive orbit parameterization from a preset scene camera.
    pub fn from_camera(cam: &RayTracingCamera) -> Self {
        let dx = cam.origin[0] - cam.target[0];
        let dy = cam.origin[1] - cam.target[1];
        let dz = cam.origin[2] - cam.target[2];
        let distance = (dx * dx + dy * dy + dz * dz).sqrt().max(0.5);
        let pitch = (dy / distance).clamp(-0.98, 0.98).asin();
        let yaw = dx.atan2(dz);
        Self {
            target: cam.target,
            yaw,
            pitch,
            distance,
            fov_y_degrees: cam.fov_y_degrees,
            aperture: cam.aperture,
            focus_distance: cam.focus_distance.max(0.5),
        }
    }

    /// Reconstruct a [`RayTracingCamera`] from spherical orbit coordinates.
    pub fn to_camera(&self) -> RayTracingCamera {
        let cp = self.pitch.cos();
        let origin = [
            self.target[0] + self.distance * cp * self.yaw.sin(),
            self.target[1] + self.distance * self.pitch.sin(),
            self.target[2] + self.distance * cp * self.yaw.cos(),
        ];
        RayTracingCamera {
            origin,
            target: self.target,
            up: [0.0, 1.0, 0.0],
            fov_y_degrees: self.fov_y_degrees,
            aperture: self.aperture,
            focus_distance: self.distance.max(0.5),
        }
    }

    /// Apply pointer drag delta (in DIPs) to yaw and pitch.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.0085;
        self.pitch = (self.pitch + dy * 0.0065).clamp(-1.35, 1.35);
    }

    /// Zoom camera distance in or out while keeping a comfortable clamp.
    pub fn zoom(&mut self, wheel_delta: f32) {
        let factor = (1.0 - wheel_delta * 0.12).clamp(0.75, 1.35);
        self.distance = (self.distance * factor).clamp(1.2, 22.0);
    }
}

/// Telemetry returned for each rendered frame.
#[derive(Clone, Debug)]
pub struct FrameReport {
    pub width: u32,
    pub height: u32,
    pub active_tier: RayTracingTier,
    pub accumulated_frames: u32,
    pub total_samples_per_pixel: u32,
    pub triangle_count: u32,
    pub bvh_node_count: u32,
    pub estimated_total_rays: u64,
    pub render_ms: f64,
    pub adapter_name: String,
    pub webgpu_status: String,
}

#[cfg(target_os = "emscripten")]
mod browser_bridge {
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    extern "C" {
        #[wasm_bindgen(js_name = progpuRtBrowserInit)]
        pub fn init(shader_source: &str);

        #[wasm_bindgen(js_name = progpuRtBrowserStatus)]
        pub fn status() -> String;

        #[wasm_bindgen(js_name = progpuRtBrowserUploadScene)]
        pub fn upload_scene(bvh: &[u8], tris: &[u8], mats: &[u8], lights: &[u8]) -> bool;

        #[wasm_bindgen(js_name = progpuRtBrowserDispatch)]
        pub fn dispatch(uniforms: &[u8], width: u32, height: u32) -> bool;

        #[wasm_bindgen(js_name = progpuRtBrowserTakeFrame)]
        pub fn take_frame() -> JsValue;

        #[wasm_bindgen(js_name = progpuRtBrowserLastMs)]
        pub fn last_ms() -> f64;
    }
}

/// Stateful multi-tier ray tracing engine backing the FerroUI Studio UI.
pub struct RayTracingEngine {
    #[cfg(not(target_os = "emscripten"))]
    gpu_renderer: Option<progpu::ray_tracing::RayTracingRenderer>,
    capabilities: RayTracingCapabilities,
    cpu_tracer: CpuRayTracer,
    preset: RayTracingPresetScene,
    scene: RayTracingScene,
    buffers: RayTracingSceneBuffers,
    orbit: CameraOrbit,
    accumulated_frames: u32,
    #[cfg(target_os = "emscripten")]
    browser_scene_uploaded: bool,
    #[cfg(target_os = "emscripten")]
    browser_last_rgba: Option<(u32, u32, Vec<u8>)>,
    #[cfg(target_os = "emscripten")]
    browser_preview_shown: bool,
}

impl Default for RayTracingEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl RayTracingEngine {
    /// Initialize the best available ray tracing backend on the current host.
    pub fn new() -> Self {
        let preset = RayTracingPresetScene::CornellBox;
        let scene = preset.build();
        let orbit = CameraOrbit::from_camera(&scene.camera);
        let buffers = RayTracingSceneBuffers::from_scene(&scene);

        #[cfg(not(target_os = "emscripten"))]
        let (gpu_renderer, capabilities) = Self::init_native_gpu(&scene);

        #[cfg(target_os = "emscripten")]
        let capabilities = {
            browser_bridge::init(progpu::shaders::RAY_TRACING_COMPUTE_BVH);
            let mut caps = RayTracingCapabilities::cpu_only();
            caps.adapter_summary = "Browser WebGPU (initializing)".to_owned();
            caps.supports_compute_bvh = true;
            caps.best_tier = RayTracingTier::ComputeBvh;
            caps
        };

        #[cfg_attr(not(target_os = "emscripten"), allow(unused_mut))]
        let mut engine = Self {
            #[cfg(not(target_os = "emscripten"))]
            gpu_renderer,
            capabilities,
            cpu_tracer: CpuRayTracer::new(),
            preset,
            scene,
            buffers,
            orbit,
            accumulated_frames: 0,
            #[cfg(target_os = "emscripten")]
            browser_scene_uploaded: false,
            #[cfg(target_os = "emscripten")]
            browser_last_rgba: None,
            #[cfg(target_os = "emscripten")]
            browser_preview_shown: false,
        };

        #[cfg(target_os = "emscripten")]
        engine.try_upload_browser_scene();

        engine
    }

    #[cfg(not(target_os = "emscripten"))]
    fn init_native_gpu(
        initial_scene: &RayTracingScene,
    ) -> (
        Option<progpu::ray_tracing::RayTracingRenderer>,
        RayTracingCapabilities,
    ) {
        use progpu::ray_tracing::{RayTracingRenderer, request_ray_tracing_device};
        use progpu::wgpu;

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .ok();

        let Some(adapter) = adapter else {
            let mut caps = RayTracingCapabilities::cpu_only();
            caps.adapter_summary = "CPU Reference (no GPU adapter)".to_owned();
            return (None, caps);
        };

        let info = adapter.get_info();
        let adapter_summary = format!("{} ({:?})", info.name, info.backend);
        // SAFETY: ExperimentalFeatures::enabled() is gated behind wgpu's unsafe marker because
        // Vulkan/Metal/DX12 ray tracing extensions are still experimental in wgpu 31.
        let experimental = unsafe { wgpu::ExperimentalFeatures::enabled() };
        let req = pollster::block_on(request_ray_tracing_device(
            &adapter,
            Some("FerroUI RayTracing Studio"),
            wgpu::Features::empty(),
            experimental,
        ));

        match req {
            Ok((device, queue, _caps)) => {
                match RayTracingRenderer::new(device, queue, adapter_summary.clone()) {
                    Ok(mut renderer) => {
                        let caps = renderer.capabilities().clone();
                        let _ = renderer.set_scene(initial_scene.clone());
                        (Some(renderer), caps)
                    }
                    Err(err) => {
                        let mut caps = RayTracingCapabilities::cpu_only();
                        caps.adapter_summary = format!("CPU Reference (renderer init: {err})");
                        (None, caps)
                    }
                }
            }
            Err(err) => {
                let mut caps = RayTracingCapabilities::cpu_only();
                caps.adapter_summary = format!("CPU Reference ({adapter_summary}: {err})");
                (None, caps)
            }
        }
    }

    #[cfg(target_os = "emscripten")]
    fn try_upload_browser_scene(&mut self) {
        let bvh_bytes: &[u8] = if self.buffers.bvh_nodes.is_empty() {
            &[0u8; 32]
        } else {
            bytemuck::cast_slice(&self.buffers.bvh_nodes)
        };
        let tri_bytes: &[u8] = if self.buffers.bvh_triangles.is_empty() {
            &[0u8; 96]
        } else {
            bytemuck::cast_slice(&self.buffers.bvh_triangles)
        };
        let mat_bytes = bytemuck::cast_slice(&self.buffers.materials);
        let light_bytes = bytemuck::cast_slice(&self.buffers.lights);
        self.browser_scene_uploaded =
            browser_bridge::upload_scene(bvh_bytes, tri_bytes, mat_bytes, light_bytes);
        self.browser_last_rgba = None;
        self.browser_preview_shown = false;
    }

    /// Active host capabilities snapshot.
    pub fn capabilities(&self) -> &RayTracingCapabilities {
        &self.capabilities
    }

    /// Currently loaded preset scene.
    pub fn current_preset(&self) -> RayTracingPresetScene {
        self.preset
    }

    /// Current interactive camera orbit state.
    pub fn camera_orbit(&self) -> CameraOrbit {
        self.orbit
    }

    /// Number of triangles in the current scene.
    pub fn triangle_count(&self) -> u32 {
        self.buffers.hw_triangles.len() as u32
    }

    /// Number of linear SAH-BVH nodes in the current scene.
    pub fn bvh_node_count(&self) -> u32 {
        self.buffers.bvh_nodes.len() as u32
    }

    /// Current accumulated progressive frames.
    pub fn accumulated_frames(&self) -> u32 {
        self.accumulated_frames
    }

    /// Switch to a new curated preset scene and reset progressive accumulation.
    pub fn load_preset(&mut self, preset: RayTracingPresetScene) {
        self.preset = preset;
        self.scene = preset.build();
        self.orbit = CameraOrbit::from_camera(&self.scene.camera);
        self.buffers = RayTracingSceneBuffers::from_scene(&self.scene);
        self.reset_accumulation();

        #[cfg(not(target_os = "emscripten"))]
        if let Some(renderer) = self.gpu_renderer.as_mut() {
            let _ = renderer.set_scene(self.scene.clone());
        }

        #[cfg(target_os = "emscripten")]
        self.try_upload_browser_scene();
    }

    /// Reset camera back to the active preset's curated default viewpoint.
    pub fn reset_camera(&mut self) {
        let fresh = self.preset.build();
        self.orbit = CameraOrbit::from_camera(&fresh.camera);
        self.apply_orbit();
    }

    /// Apply interactive drag orbit delta (DIPs) and restart progressive accumulation.
    pub fn orbit_camera(&mut self, dx: f32, dy: f32) {
        self.orbit.orbit(dx, dy);
        self.apply_orbit();
    }

    /// Apply scroll wheel zoom and restart progressive accumulation.
    pub fn zoom_camera(&mut self, wheel_delta: f32) {
        self.orbit.zoom(wheel_delta);
        self.apply_orbit();
    }

    /// Apply orbit state to the scene and renderer camera.
    pub fn apply_orbit(&mut self) {
        let cam = self.orbit.to_camera();
        self.scene.camera = cam;
        self.reset_accumulation();

        #[cfg(not(target_os = "emscripten"))]
        if let Some(renderer) = self.gpu_renderer.as_mut() {
            renderer.update_camera(cam);
        }
    }

    /// Clear progressive accumulation history.
    pub fn reset_accumulation(&mut self) {
        self.accumulated_frames = 0;
        self.cpu_tracer.reset_accumulation();
        #[cfg(not(target_os = "emscripten"))]
        if let Some(renderer) = self.gpu_renderer.as_mut() {
            renderer.reset_accumulation();
        }
        #[cfg(target_os = "emscripten")]
        {
            self.browser_last_rgba = None;
            self.browser_preview_shown = false;
        }
    }

    /// Check whether a specific backend preference is supported on this host.
    pub fn supports_preference(&self, pref: RayTracingBackendPreference) -> bool {
        match pref {
            RayTracingBackendPreference::Auto | RayTracingBackendPreference::CpuReference => true,
            RayTracingBackendPreference::ComputeBvh => {
                #[cfg(not(target_os = "emscripten"))]
                {
                    self.gpu_renderer.is_some()
                }
                #[cfg(target_os = "emscripten")]
                {
                    browser_bridge::status().starts_with("ready:")
                }
            }
            RayTracingBackendPreference::HardwareRayQuery => self.capabilities.supports_ray_query,
            RayTracingBackendPreference::HardwarePipeline => {
                self.capabilities.supports_ray_tracing_pipelines
            }
        }
    }

    /// Render a single frame (progressive when `settings.enable_accumulation` is true) and return
    /// packed `RGBA8` pixels plus telemetry.
    pub fn render_frame(
        &mut self,
        settings: &RayTracingRenderSettings,
    ) -> Result<(Vec<u8>, FrameReport), String> {
        let width = settings.width.max(1);
        let height = settings.height.max(1);

        #[cfg(not(target_os = "emscripten"))]
        {
            self.render_frame_native(settings, width, height)
        }

        #[cfg(target_os = "emscripten")]
        {
            self.render_frame_browser(settings, width, height)
        }
    }

    #[cfg(not(target_os = "emscripten"))]
    fn render_frame_native(
        &mut self,
        settings: &RayTracingRenderSettings,
        width: u32,
        height: u32,
    ) -> Result<(Vec<u8>, FrameReport), String> {
        let start = Instant::now();
        let mut effective = *settings;
        if !self.supports_preference(effective.backend_preference) {
            effective.backend_preference = RayTracingBackendPreference::Auto;
        }

        if effective.backend_preference != RayTracingBackendPreference::CpuReference
            && let Some(renderer) = self.gpu_renderer.as_mut()
        {
            if !effective.enable_accumulation {
                renderer.reset_accumulation();
            }
            effective.frame_index = self.accumulated_frames;
            let stats = renderer
                .render_frame(&effective)
                .map_err(|e| e.to_string())?;
            let (rw, rh, rgba) = renderer.read_rgba8_blocking().map_err(|e| e.to_string())?;
            self.accumulated_frames = stats.accumulated_frames;
            return Ok((
                rgba,
                FrameReport {
                    width: rw,
                    height: rh,
                    active_tier: stats.active_tier,
                    accumulated_frames: stats.accumulated_frames,
                    total_samples_per_pixel: stats.total_samples_per_pixel,
                    triangle_count: stats.triangle_count,
                    bvh_node_count: stats.bvh_node_count,
                    estimated_total_rays: stats.estimated_total_rays,
                    render_ms: start.elapsed().as_secs_f64() * 1000.0,
                    adapter_name: self.capabilities.adapter_summary.clone(),
                    webgpu_status: "Native wgpu 31".to_owned(),
                },
            ));
        }

        self.render_frame_cpu(settings, width, height, "Native CPU SAH-BVH")
    }

    #[cfg(target_os = "emscripten")]
    fn render_frame_browser(
        &mut self,
        settings: &RayTracingRenderSettings,
        width: u32,
        height: u32,
    ) -> Result<(Vec<u8>, FrameReport), String> {
        let status = browser_bridge::status();
        let webgpu_ready = status.starts_with("ready:");
        let adapter_label = status
            .split_once(':')
            .map(|(_, name)| name.to_owned())
            .unwrap_or_else(|| status.clone());

        if webgpu_ready {
            self.capabilities.adapter_summary = adapter_label.clone();
            self.capabilities.supports_compute_bvh = true;
            if !self.browser_scene_uploaded {
                // First transition into live Browser WebGPU: reset accumulation so frame 0
                // initializes the GPU accumulation buffer cleanly instead of inheriting CPU frames.
                self.accumulated_frames = 0;
                self.try_upload_browser_scene();
            }
        }

        let want_gpu = webgpu_ready
            && settings.backend_preference != RayTracingBackendPreference::CpuReference;

        if want_gpu {
            let mut effective = *settings;
            effective.width = width;
            effective.height = height;
            if !effective.enable_accumulation {
                self.accumulated_frames = 0;
            }

            // 1. Harvest any completed GPU frame first.
            let taken = browser_bridge::take_frame();
            if !taken.is_null() && !taken.is_undefined() {
                let array = js_sys::Uint8Array::new(&taken);
                let mut pixels = vec![0u8; array.length() as usize];
                array.copy_to(&mut pixels);
                if pixels.len() == (width as usize) * (height as usize) * 4 {
                    self.accumulated_frames = self.accumulated_frames.saturating_add(1);
                    self.browser_last_rgba = Some((width, height, pixels.clone()));

                    // Immediately pipeline the next GPU frame so the GPU stays saturated.
                    effective.frame_index = self.accumulated_frames;
                    let next_uniforms = self.buffers.build_uniforms(
                        &self.scene,
                        &effective,
                        self.accumulated_frames,
                    );
                    let _ =
                        browser_bridge::dispatch(bytemuck::bytes_of(&next_uniforms), width, height);

                    let spp = effective.samples_per_frame.max(1);
                    let primary = (width as u64) * (height as u64) * (spp as u64);
                    return Ok((
                        pixels,
                        FrameReport {
                            width,
                            height,
                            active_tier: RayTracingTier::ComputeBvh,
                            accumulated_frames: self.accumulated_frames,
                            total_samples_per_pixel: self.accumulated_frames.saturating_mul(spp),
                            triangle_count: self.buffers.hw_triangles.len() as u32,
                            bvh_node_count: self.buffers.bvh_nodes.len() as u32,
                            estimated_total_rays: primary
                                .saturating_mul(effective.max_bounces.max(1) as u64),
                            render_ms: browser_bridge::last_ms(),
                            adapter_name: adapter_label,
                            webgpu_status: "Browser WebGPU Compute BVH".to_owned(),
                        },
                    ));
                }
            }

            // 2. Kick off a GPU dispatch if the bridge is idle.
            effective.frame_index = self.accumulated_frames;
            let uniforms =
                self.buffers
                    .build_uniforms(&self.scene, &effective, self.accumulated_frames);
            let _ = browser_bridge::dispatch(bytemuck::bytes_of(&uniforms), width, height);

            // 3. While GPU readback is in flight, keep the last frame intact instead of burning CPU.
            if self.browser_last_rgba.is_some() || self.browser_preview_shown {
                return Err("gpu_frame_pending".to_owned());
            }
            // Show one fast CPU preview while waiting for the first GPU frame, without advancing GPU accum.
            self.browser_preview_shown = true;
            let cpu_w = width.min(280);
            let cpu_h = ((height as f32) * (cpu_w as f32 / width as f32))
                .round()
                .max(1.0) as u32;
            let mut cpu_settings = *settings;
            cpu_settings.width = cpu_w;
            cpu_settings.height = cpu_h;
            cpu_settings.samples_per_frame = 1;
            cpu_settings.max_bounces = cpu_settings.max_bounces.min(4);
            let res = self.render_frame_cpu(&cpu_settings, cpu_w, cpu_h, &adapter_label);
            self.accumulated_frames = 0;
            return res;
        }

        // Fast progressive CPU preview while WebGPU warms up or when CPU tier is selected.
        let cpu_w = width.min(280);
        let cpu_h = ((height as f32) * (cpu_w as f32 / width as f32))
            .round()
            .max(1.0) as u32;
        let mut cpu_settings = *settings;
        cpu_settings.width = cpu_w;
        cpu_settings.height = cpu_h;
        cpu_settings.samples_per_frame = 1;
        cpu_settings.max_bounces = cpu_settings.max_bounces.min(4);
        self.render_frame_cpu(&cpu_settings, cpu_w, cpu_h, &adapter_label)
    }

    fn render_frame_cpu(
        &mut self,
        settings: &RayTracingRenderSettings,
        width: u32,
        height: u32,
        status_label: &str,
    ) -> Result<(Vec<u8>, FrameReport), String> {
        let start = Instant::now();
        if !settings.enable_accumulation {
            self.accumulated_frames = 0;
            self.cpu_tracer.reset_accumulation();
        }
        let mut effective = *settings;
        effective.width = width;
        effective.height = height;
        effective.frame_index = self.accumulated_frames;
        let rgba = self
            .cpu_tracer
            .render_rgba8(&self.scene, &self.buffers, &effective);
        self.accumulated_frames = self.accumulated_frames.saturating_add(1);
        let spp = effective.samples_per_frame.max(1);
        let primary = (width as u64) * (height as u64) * (spp as u64);
        Ok((
            rgba,
            FrameReport {
                width,
                height,
                active_tier: RayTracingTier::CpuReference,
                accumulated_frames: self.accumulated_frames,
                total_samples_per_pixel: self.accumulated_frames.saturating_mul(spp),
                triangle_count: self.buffers.hw_triangles.len() as u32,
                bvh_node_count: self.buffers.bvh_nodes.len() as u32,
                estimated_total_rays: primary.saturating_mul(effective.max_bounces.max(1) as u64),
                render_ms: start.elapsed().as_secs_f64() * 1000.0,
                adapter_name: self.capabilities.adapter_summary.clone(),
                webgpu_status: status_label.to_owned(),
            },
        ))
    }

    /// Concise 3-way ProGPU parity summary shown in the inspector.
    pub fn parity_summary(&self) -> String {
        let c = &self.capabilities;
        let hw_rt = if c.supports_ray_tracing_pipelines {
            "ACTIVE (wgpu 31 PR #10144)"
        } else {
            "Vulkan VK_KHR_ray_tracing_pipeline"
        };
        let hw_rq = if c.supports_ray_query {
            "ACTIVE (BLAS + TLAS)"
        } else {
            "Metal / Vulkan / DX12"
        };
        format!(
            "Rust (wgpu 31.0.1): {}\n\
             • HW RT Pipelines: {}\n\
             • HW Ray Query: {}\n\
             • Compute SAH-BVH: RayTracingComputeBvh.wgsl\n\
             • C++ & .NET C#: Explicit NotSupported capability\n\
               contract until wgpu-native / Dawn C ABI ships\n\
               BLAS/TLAS + ray tracing pipeline extensions.",
            c.best_tier.display_name(),
            hw_rt,
            hw_rq
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orbit_roundtrip_preserves_camera_origin() {
        let scene = RayTracingPresetScene::CornellBox.build();
        let orbit = CameraOrbit::from_camera(&scene.camera);
        let rebuilt = orbit.to_camera();
        for i in 0..3 {
            assert!(
                (rebuilt.origin[i] - scene.camera.origin[i]).abs() < 1e-4,
                "axis {i} mismatch: {:?} vs {:?}",
                rebuilt.origin,
                scene.camera.origin
            );
        }
    }

    #[test]
    fn all_five_preset_scenes_render_non_black_frames() {
        let mut engine = RayTracingEngine::new();
        for preset in RayTracingPresetScene::ALL {
            engine.load_preset(preset);
            let settings = RayTracingRenderSettings {
                width: 64,
                height: 48,
                samples_per_frame: 1,
                max_bounces: 3,
                ..Default::default()
            };
            let (rgba, report) = engine.render_frame(&settings).expect("render frame");
            assert_eq!(rgba.len(), (report.width * report.height * 4) as usize);
            let non_black = rgba
                .chunks_exact(4)
                .filter(|px| px[0] > 4 || px[1] > 4 || px[2] > 4)
                .count();
            assert!(
                non_black > 20,
                "preset {} rendered nearly black ({non_black} lit pixels)",
                preset.title()
            );
        }
    }
}
