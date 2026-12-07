//! High-performance multi-tier ProGPU ray tracing execution engine.
//!
//! Key performance optimizations over naive frame-by-frame tracing:
//! - **Desktop (`wgpu 31`)**: Persistent reused `MAP_READ` staging buffer (zero per-frame buffer
//!   allocation), live `EXPERIMENTAL_RAY_TRACING_PIPELINES` / `EXPERIMENTAL_RAY_QUERY` (BLAS+TLAS),
//!   zero-rebuild camera updates, and interactive fast-IPR resolution scaling during manipulation.
//! - **Browser (`WebGPU`)**: Double-buffered ping-pong staging ring + cached `GPUBindGroup` +
//!   incremental material/light buffer updates via `rt-webgpu-bridge.js`, keeping the GPU
//!   continuously saturated without main-thread stalls.

use ferroui_rt_core::{SceneDocument, StudioCameraRig, StudioPresetScene, build_studio_preset};
use progpu::ray_tracing::{
    CpuRayTracer, RayTracingBackendPreference, RayTracingCapabilities, RayTracingRenderSettings,
    RayTracingScene, RayTracingSceneBuffers, RayTracingTier, RayTracingToneMapping,
};
use std::time::Instant;

/// Full studio render configuration extending ProGPU's core settings with IPR scaling and
/// auto-convergence target SPP.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StudioRenderConfig {
    pub width: u32,
    pub height: u32,
    pub samples_per_frame: u32,
    pub max_bounces: u32,
    pub target_spp: u32,
    pub exposure: f32,
    pub enable_accumulation: bool,
    pub enable_shadows: bool,
    pub enable_reflections: bool,
    pub enable_ambient_occlusion: bool,
    pub tone_mapping: RayTracingToneMapping,
    pub backend_preference: RayTracingBackendPreference,
    /// Enable automatic lower-resolution interactive preview while dragging camera/controls.
    pub interactive_ipr_scaling: bool,
    /// Resolution multiplier used during interactive drag (`0.35..=1.0`, default `0.55`).
    pub interactive_scale: f32,
}

impl Default for StudioRenderConfig {
    fn default() -> Self {
        #[cfg(target_os = "emscripten")]
        let (width, height) = (640, 400);
        #[cfg(not(target_os = "emscripten"))]
        let (width, height) = (800, 500);
        Self {
            width,
            height,
            samples_per_frame: 1,
            max_bounces: 6,
            target_spp: 256,
            exposure: 1.20,
            enable_accumulation: true,
            enable_shadows: true,
            enable_reflections: true,
            enable_ambient_occlusion: true,
            tone_mapping: RayTracingToneMapping::AcesFilmic,
            backend_preference: RayTracingBackendPreference::Auto,
            interactive_ipr_scaling: true,
            interactive_scale: 0.55,
        }
    }
}

impl StudioRenderConfig {
    /// Convert to ProGPU's [`RayTracingRenderSettings`] applying optional interactive IPR scaling.
    pub fn to_progpu_settings(
        &self,
        interactive: bool,
        frame_index: u32,
    ) -> RayTracingRenderSettings {
        let (w, h, spp, bounces) = if interactive && self.interactive_ipr_scaling {
            let s = self.interactive_scale.clamp(0.35, 1.0);
            let sw = ((self.width as f32 * s).round() as u32).max(160);
            let sh = ((self.height as f32 * s).round() as u32).max(100);
            // Align to workgroup multiple of 8 for peak GPU occupancy
            ((sw + 7) & !7, (sh + 7) & !7, 1, self.max_bounces.min(4))
        } else {
            (
                self.width.max(64),
                self.height.max(64),
                self.samples_per_frame.clamp(1, 8),
                self.max_bounces.clamp(1, 16),
            )
        };
        RayTracingRenderSettings {
            width: w,
            height: h,
            samples_per_frame: spp,
            max_bounces: bounces,
            frame_index,
            enable_shadows: self.enable_shadows,
            enable_reflections: self.enable_reflections,
            enable_ambient_occlusion: self.enable_ambient_occlusion,
            enable_accumulation: self.enable_accumulation && !interactive,
            exposure: self.exposure.clamp(0.15, 4.0),
            tone_mapping: self.tone_mapping,
            backend_preference: self.backend_preference,
        }
    }
}

/// Telemetry returned for each rendered frame.
#[derive(Clone, Debug)]
pub struct FrameTelemetry {
    pub width: u32,
    pub height: u32,
    pub active_tier: RayTracingTier,
    pub accumulated_frames: u32,
    pub total_samples_per_pixel: u32,
    pub triangle_count: u32,
    pub bvh_node_count: u32,
    pub estimated_total_rays: u64,
    pub render_ms: f64,
    pub smoothed_fps: f64,
    pub mrays_per_sec: f64,
    pub interactive_preview: bool,
    pub converged: bool,
    pub adapter_name: String,
    pub backend_label: String,
}

#[cfg(not(target_os = "emscripten"))]
struct StagingReadbackCache {
    width: u32,
    height: u32,
    padded_row: u32,
    buffer: progpu::wgpu::Buffer,
    pixel_scratch: Vec<u8>,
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

        #[wasm_bindgen(js_name = progpuRtBrowserUpdateMaterialsLights)]
        pub fn update_materials_lights(mats: &[u8], lights: &[u8]) -> bool;

        #[wasm_bindgen(js_name = progpuRtBrowserDispatch)]
        pub fn dispatch(uniforms: &[u8], width: u32, height: u32) -> bool;

        #[wasm_bindgen(js_name = progpuRtBrowserTakeFrame)]
        pub fn take_frame() -> JsValue;

        #[wasm_bindgen(js_name = progpuRtBrowserLastMs)]
        pub fn last_ms() -> f64;
    }
}

/// Stateful high-performance multi-tier ray tracing engine powering FerroUI 3D Studio.
pub struct StudioRayTracingEngine {
    #[cfg(not(target_os = "emscripten"))]
    gpu_renderer: Option<progpu::ray_tracing::RayTracingRenderer>,
    #[cfg(not(target_os = "emscripten"))]
    staging_cache: Option<StagingReadbackCache>,

    capabilities: RayTracingCapabilities,
    cpu_tracer: CpuRayTracer,
    preset: StudioPresetScene,
    pub document: SceneDocument,
    pub camera: StudioCameraRig,
    compiled_scene: RayTracingScene,
    buffers: RayTracingSceneBuffers,

    accumulated_frames: u32,
    smoothed_ms: f64,
    last_render_was_interactive: bool,

    #[cfg(target_os = "emscripten")]
    browser_scene_uploaded: bool,
    #[cfg(target_os = "emscripten")]
    browser_last_dims: (u32, u32),
    #[cfg(target_os = "emscripten")]
    browser_has_gpu_frame: bool,
    #[cfg(target_os = "emscripten")]
    browser_preview_shown: bool,
}

impl Default for StudioRayTracingEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl StudioRayTracingEngine {
    /// Initialize the engine with the highest available ProGPU ray tracing tier on this host.
    pub fn new() -> Self {
        let preset = StudioPresetScene::ReflectiveSpheres;
        let document = build_studio_preset(preset);
        let camera = document.default_camera;
        let compiled_scene = document.compile_to_progpu(camera.to_camera());
        let buffers = RayTracingSceneBuffers::from_scene(&compiled_scene);

        #[cfg(not(target_os = "emscripten"))]
        let (gpu_renderer, capabilities) = Self::init_native_gpu(&compiled_scene);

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
            #[cfg(not(target_os = "emscripten"))]
            staging_cache: None,
            capabilities,
            cpu_tracer: CpuRayTracer::new(),
            preset,
            document,
            camera,
            compiled_scene,
            buffers,
            accumulated_frames: 0,
            smoothed_ms: 16.0,
            last_render_was_interactive: false,
            #[cfg(target_os = "emscripten")]
            browser_scene_uploaded: false,
            #[cfg(target_os = "emscripten")]
            browser_last_dims: (0, 0),
            #[cfg(target_os = "emscripten")]
            browser_has_gpu_frame: false,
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
        // SAFETY: Opts into wgpu 31 experimental ray tracing extensions (RayQuery / RTPipelines)
        // strictly when advertised by the active adapter.
        let experimental = unsafe { wgpu::ExperimentalFeatures::enabled() };
        let req = pollster::block_on(request_ray_tracing_device(
            &adapter,
            Some("FerroUI 3D Studio"),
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
        self.browser_has_gpu_frame = false;
        self.browser_preview_shown = false;
    }

    pub fn capabilities(&self) -> &RayTracingCapabilities {
        &self.capabilities
    }

    pub fn current_preset(&self) -> StudioPresetScene {
        self.preset
    }

    pub fn accumulated_frames(&self) -> u32 {
        self.accumulated_frames
    }

    pub fn triangle_count(&self) -> u32 {
        self.buffers.hw_triangles.len() as u32
    }

    pub fn bvh_node_count(&self) -> u32 {
        self.buffers.bvh_nodes.len() as u32
    }

    /// Load one of the 8 curated studio scenes.
    pub fn load_preset(&mut self, preset: StudioPresetScene) {
        self.preset = preset;
        self.document = build_studio_preset(preset);
        self.camera = self.document.default_camera;
        self.sync_full_scene();
    }

    /// Rebuild BVH / BLAS / TLAS after geometry, transform, modifier, or hierarchy edits.
    pub fn sync_full_scene(&mut self) {
        self.compiled_scene = self.document.compile_to_progpu(self.camera.to_camera());
        self.buffers = RayTracingSceneBuffers::from_scene(&self.compiled_scene);
        self.reset_accumulation();

        #[cfg(not(target_os = "emscripten"))]
        if let Some(renderer) = self.gpu_renderer.as_mut() {
            let _ = renderer.set_scene(self.compiled_scene.clone());
        }

        #[cfg(target_os = "emscripten")]
        self.try_upload_browser_scene();
    }

    /// Lightweight sync for camera-only edits (zero BVH/BLAS/buffer rebuild!).
    pub fn sync_camera(&mut self) {
        let cam = self.camera.to_camera();
        self.compiled_scene.camera = cam;
        self.reset_accumulation();

        #[cfg(not(target_os = "emscripten"))]
        if let Some(renderer) = self.gpu_renderer.as_mut() {
            renderer.update_camera(cam);
        }
    }

    /// Lightweight sync for material/light/sky edits — avoids BVH rebuild on Browser WebGPU!
    pub fn sync_lookdev(&mut self) {
        self.compiled_scene = self.document.compile_to_progpu(self.camera.to_camera());
        // Rebuild packed material/light tables cleanly
        let fresh = RayTracingSceneBuffers::from_scene(&self.compiled_scene);
        let same_topology = fresh.bvh_nodes.len() == self.buffers.bvh_nodes.len()
            && fresh.bvh_triangles.len() == self.buffers.bvh_triangles.len();
        self.buffers.materials = fresh.materials;
        self.buffers.lights = fresh.lights;
        if !same_topology {
            self.buffers.bvh_nodes = fresh.bvh_nodes;
            self.buffers.bvh_triangles = fresh.bvh_triangles;
            self.buffers.hw_triangles = fresh.hw_triangles;
            self.buffers.instance_triangle_offsets = fresh.instance_triangle_offsets;
        }
        self.reset_accumulation();

        #[cfg(not(target_os = "emscripten"))]
        if let Some(renderer) = self.gpu_renderer.as_mut() {
            let _ = renderer.set_scene(self.compiled_scene.clone());
        }

        #[cfg(target_os = "emscripten")]
        {
            if same_topology && self.browser_scene_uploaded {
                let mat_bytes = bytemuck::cast_slice(&self.buffers.materials);
                let light_bytes = bytemuck::cast_slice(&self.buffers.lights);
                if !browser_bridge::update_materials_lights(mat_bytes, light_bytes) {
                    self.try_upload_browser_scene();
                }
            } else {
                self.try_upload_browser_scene();
            }
        }
    }

    /// Reset progressive accumulation history.
    pub fn reset_accumulation(&mut self) {
        self.accumulated_frames = 0;
        self.cpu_tracer.reset_accumulation();
        #[cfg(not(target_os = "emscripten"))]
        if let Some(renderer) = self.gpu_renderer.as_mut() {
            renderer.reset_accumulation();
        }
        #[cfg(target_os = "emscripten")]
        {
            self.browser_has_gpu_frame = false;
            self.browser_preview_shown = false;
        }
    }

    /// Advance real-time animations in the document and sync efficiently.
    pub fn step_realtime_animation(&mut self, dt_sec: f32) -> bool {
        let (geom_moved, lights_moved) = self.document.step_animation(dt_sec);
        if geom_moved {
            self.sync_full_scene();
            true
        } else if lights_moved {
            self.sync_lookdev();
            true
        } else {
            false
        }
    }

    /// Deterministically scrub real-time animation timeline to `time_sec`.
    pub fn set_realtime_time(&mut self, time_sec: f32) -> bool {
        let (geom_moved, lights_moved) = self.document.set_animation_time(time_sec);
        if geom_moved {
            self.sync_full_scene();
            true
        } else if lights_moved {
            self.sync_lookdev();
            true
        } else {
            false
        }
    }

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

    /// Returns `true` when progressive accumulation has reached `config.target_spp`.
    pub fn is_converged(&self, config: &StudioRenderConfig, interactive: bool) -> bool {
        !interactive
            && config.enable_accumulation
            && self
                .accumulated_frames
                .saturating_mul(config.samples_per_frame.max(1))
                >= config.target_spp.max(1)
    }

    /// Render a single frame (using fast interactive IPR scaling when `interactive == true`)
    /// and return packed `RGBA8` pixels + telemetry.
    pub fn render_frame(
        &mut self,
        config: &StudioRenderConfig,
        interactive: bool,
    ) -> Result<(Vec<u8>, FrameTelemetry), String> {
        // When transitioning from interactive low-res preview back to full-res, reset accumulation!
        if self.last_render_was_interactive && !interactive {
            self.reset_accumulation();
        }
        self.last_render_was_interactive = interactive;

        let settings = config.to_progpu_settings(interactive, self.accumulated_frames);

        #[cfg(not(target_os = "emscripten"))]
        {
            self.render_frame_native(config, &settings, interactive)
        }

        #[cfg(target_os = "emscripten")]
        {
            self.render_frame_browser(config, &settings, interactive)
        }
    }

    #[cfg(not(target_os = "emscripten"))]
    fn render_frame_native(
        &mut self,
        config: &StudioRenderConfig,
        settings: &RayTracingRenderSettings,
        interactive: bool,
    ) -> Result<(Vec<u8>, FrameTelemetry), String> {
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
            let rgba = Self::readback_cached(renderer, &mut self.staging_cache)?;
            self.accumulated_frames = stats.accumulated_frames;
            let render_ms = start.elapsed().as_secs_f64() * 1000.0;
            self.smoothed_ms = self.smoothed_ms * 0.78 + render_ms * 0.22;
            let mrays = if render_ms > 0.01 {
                (stats.estimated_total_rays as f64) / (render_ms * 1_000.0)
            } else {
                0.0
            };
            let converged = self.is_converged(config, interactive);
            return Ok((
                rgba,
                FrameTelemetry {
                    width: stats.width,
                    height: stats.height,
                    active_tier: stats.active_tier,
                    accumulated_frames: stats.accumulated_frames,
                    total_samples_per_pixel: stats.total_samples_per_pixel,
                    triangle_count: stats.triangle_count,
                    bvh_node_count: stats.bvh_node_count,
                    estimated_total_rays: stats.estimated_total_rays,
                    render_ms,
                    smoothed_fps: (1000.0 / self.smoothed_ms.max(0.1)).min(999.0),
                    mrays_per_sec: mrays,
                    interactive_preview: interactive,
                    converged,
                    adapter_name: self.capabilities.adapter_summary.clone(),
                    backend_label: "Native wgpu 31".to_owned(),
                },
            ));
        }

        self.render_frame_cpu(config, settings, interactive, "Native CPU SAH-BVH")
    }

    /// Zero-allocation persistent staging readback (reuses `wgpu::Buffer` & scratch `Vec<u8>`
    /// across frames of the same resolution instead of allocating a new GPU buffer per frame).
    #[cfg(not(target_os = "emscripten"))]
    fn readback_cached(
        renderer: &progpu::ray_tracing::RayTracingRenderer,
        cache_slot: &mut Option<StagingReadbackCache>,
    ) -> Result<Vec<u8>, String> {
        use progpu::wgpu;

        let tex = renderer
            .output_texture()
            .ok_or_else(|| "no rendered frame".to_owned())?;
        let extent = tex.size();
        let width = extent.width;
        let height = extent.height;
        let unpadded_row = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = unpadded_row.div_ceil(align) * align;

        let need_alloc = cache_slot
            .as_ref()
            .is_none_or(|c| c.width != width || c.height != height);
        if need_alloc {
            let buffer = renderer.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("FerroUI Studio Cached Staging"),
                size: (padded_row as u64) * (height as u64),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            *cache_slot = Some(StagingReadbackCache {
                width,
                height,
                padded_row,
                buffer,
                pixel_scratch: vec![0u8; (width as usize) * (height as usize) * 4],
            });
        }

        let cache = cache_slot.as_mut().expect("staging cache initialized");
        let mut encoder =
            renderer
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("FerroUI Studio Staging Copy"),
                });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &cache.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(cache.padded_row),
                    rows_per_image: Some(height),
                },
            },
            extent,
        );
        renderer.queue().submit([encoder.finish()]);

        let slice = cache.buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = renderer.device().poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|_| "staging map channel closed".to_owned())?
            .map_err(|e| format!("staging map failed: {e:?}"))?;

        {
            let data = slice
                .get_mapped_range()
                .map_err(|e| format!("staging mapped range failed: {e:?}"))?;
            let row_bytes = unpadded_row as usize;
            let stride = cache.padded_row as usize;
            for y in 0..height as usize {
                let src = y * stride;
                let dst = y * row_bytes;
                cache.pixel_scratch[dst..dst + row_bytes]
                    .copy_from_slice(&data[src..src + row_bytes]);
            }
        }
        cache.buffer.unmap();
        Ok(cache.pixel_scratch.clone())
    }

    #[cfg(target_os = "emscripten")]
    fn render_frame_browser(
        &mut self,
        config: &StudioRenderConfig,
        settings: &RayTracingRenderSettings,
        interactive: bool,
    ) -> Result<(Vec<u8>, FrameTelemetry), String> {
        let width = settings.width.max(64);
        let height = settings.height.max(64);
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
                self.accumulated_frames = 0;
                self.try_upload_browser_scene();
            }
        }

        let want_gpu = webgpu_ready
            && settings.backend_preference != RayTracingBackendPreference::CpuReference;

        if want_gpu {
            if self.browser_last_dims != (width, height) {
                self.browser_last_dims = (width, height);
                self.accumulated_frames = 0;
            }
            let mut effective = *settings;
            if !effective.enable_accumulation {
                self.accumulated_frames = 0;
            }

            // 1. Harvest any completed GPU frame from the double-buffered ping-pong ring.
            let taken = browser_bridge::take_frame();
            if !taken.is_null() && !taken.is_undefined() {
                let array = js_sys::Uint8Array::new(&taken);
                let mut pixels = vec![0u8; array.length() as usize];
                array.copy_to(&mut pixels);
                if pixels.len() == (width as usize) * (height as usize) * 4 {
                    self.accumulated_frames = self.accumulated_frames.saturating_add(1);
                    self.browser_has_gpu_frame = true;

                    let converged = self.is_converged(config, interactive);
                    // Immediately pipeline next GPU frame into the alternate staging slot!
                    if !converged {
                        effective.frame_index = self.accumulated_frames;
                        let next_uniforms = self.buffers.build_uniforms(
                            &self.compiled_scene,
                            &effective,
                            self.accumulated_frames,
                        );
                        let _ = browser_bridge::dispatch(
                            bytemuck::bytes_of(&next_uniforms),
                            width,
                            height,
                        );
                    }

                    let render_ms = browser_bridge::last_ms().max(0.1);
                    self.smoothed_ms = self.smoothed_ms * 0.78 + render_ms * 0.22;
                    let spp = effective.samples_per_frame.max(1);
                    let primary = (width as u64) * (height as u64) * (spp as u64);
                    let est_rays = primary
                        .saturating_mul(effective.max_bounces.max(1) as u64)
                        .saturating_mul(if effective.enable_shadows { 2 } else { 1 });
                    return Ok((
                        pixels,
                        FrameTelemetry {
                            width,
                            height,
                            active_tier: RayTracingTier::ComputeBvh,
                            accumulated_frames: self.accumulated_frames,
                            total_samples_per_pixel: self.accumulated_frames.saturating_mul(spp),
                            triangle_count: self.buffers.hw_triangles.len() as u32,
                            bvh_node_count: self.buffers.bvh_nodes.len() as u32,
                            estimated_total_rays: est_rays,
                            render_ms,
                            smoothed_fps: (1000.0 / self.smoothed_ms.max(0.1)).min(999.0),
                            mrays_per_sec: (est_rays as f64) / (render_ms * 1_000.0),
                            interactive_preview: interactive,
                            converged,
                            adapter_name: adapter_label,
                            backend_label: "Browser WebGPU Compute (Double-Buffered)".to_owned(),
                        },
                    ));
                }
            }

            // 2. Dispatch into an available staging slot if idle.
            effective.frame_index = self.accumulated_frames;
            let uniforms = self.buffers.build_uniforms(
                &self.compiled_scene,
                &effective,
                self.accumulated_frames,
            );
            let _ = browser_bridge::dispatch(bytemuck::bytes_of(&uniforms), width, height);

            if self.browser_has_gpu_frame || self.browser_preview_shown {
                return Err("gpu_frame_pending".to_owned());
            }

            // One instant low-res CPU preview frame while GPU pipeline warms up.
            self.browser_preview_shown = true;
            let cpu_w = width.min(240);
            let cpu_h = ((height as f32) * (cpu_w as f32 / width as f32))
                .round()
                .max(1.0) as u32;
            let mut cpu_settings = *settings;
            cpu_settings.width = cpu_w;
            cpu_settings.height = cpu_h;
            cpu_settings.samples_per_frame = 1;
            cpu_settings.max_bounces = 3;
            let res = self.render_frame_cpu(config, &cpu_settings, true, &adapter_label);
            self.accumulated_frames = 0;
            return res;
        }

        let cpu_w = if interactive {
            width.min(200)
        } else {
            width.min(280)
        };
        let cpu_h = ((height as f32) * (cpu_w as f32 / width as f32))
            .round()
            .max(1.0) as u32;
        let mut cpu_settings = *settings;
        cpu_settings.width = cpu_w;
        cpu_settings.height = cpu_h;
        cpu_settings.samples_per_frame = 1;
        cpu_settings.max_bounces = cpu_settings.max_bounces.min(4);
        self.render_frame_cpu(config, &cpu_settings, interactive, &adapter_label)
    }

    fn render_frame_cpu(
        &mut self,
        config: &StudioRenderConfig,
        settings: &RayTracingRenderSettings,
        interactive: bool,
        status_label: &str,
    ) -> Result<(Vec<u8>, FrameTelemetry), String> {
        let start = Instant::now();
        if !settings.enable_accumulation {
            self.accumulated_frames = 0;
            self.cpu_tracer.reset_accumulation();
        }
        let mut effective = *settings;
        effective.frame_index = self.accumulated_frames;
        let rgba = self
            .cpu_tracer
            .render_rgba8(&self.compiled_scene, &self.buffers, &effective);
        self.accumulated_frames = self.accumulated_frames.saturating_add(1);
        let render_ms = start.elapsed().as_secs_f64() * 1000.0;
        self.smoothed_ms = self.smoothed_ms * 0.78 + render_ms * 0.22;
        let spp = effective.samples_per_frame.max(1);
        let primary = (effective.width as u64) * (effective.height as u64) * (spp as u64);
        let est_rays = primary.saturating_mul(effective.max_bounces.max(1) as u64);
        let converged = self.is_converged(config, interactive);
        Ok((
            rgba,
            FrameTelemetry {
                width: effective.width,
                height: effective.height,
                active_tier: RayTracingTier::CpuReference,
                accumulated_frames: self.accumulated_frames,
                total_samples_per_pixel: self.accumulated_frames.saturating_mul(spp),
                triangle_count: self.buffers.hw_triangles.len() as u32,
                bvh_node_count: self.buffers.bvh_nodes.len() as u32,
                estimated_total_rays: est_rays,
                render_ms,
                smoothed_fps: (1000.0 / self.smoothed_ms.max(0.1)).min(999.0),
                mrays_per_sec: if render_ms > 0.01 {
                    (est_rays as f64) / (render_ms * 1_000.0)
                } else {
                    0.0
                },
                interactive_preview: interactive,
                converged,
                adapter_name: self.capabilities.adapter_summary.clone(),
                backend_label: status_label.to_owned(),
            },
        ))
    }

    /// Concise 3-way ProGPU parity & hardware capability report.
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
             • C++ & .NET C#: Explicit NotSupported contract\n\
               pending upstream wgpu-native / Dawn C ABI RT.",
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
    fn engine_renders_interactive_and_full_res_across_presets() {
        let mut engine = StudioRayTracingEngine::new();
        let cfg = StudioRenderConfig {
            width: 128,
            height: 80,
            samples_per_frame: 1,
            max_bounces: 3,
            ..Default::default()
        };
        for preset in [
            StudioPresetScene::ReflectiveSpheres,
            StudioPresetScene::CornellBoxGi,
            StudioPresetScene::RealtimeOrbitLights,
            StudioPresetScene::ArchitecturalShowroom,
        ] {
            engine.load_preset(preset);
            let (rgba_fast, rep_fast) = engine.render_frame(&cfg, true).expect("interactive frame");
            assert_eq!(
                rgba_fast.len(),
                (rep_fast.width * rep_fast.height * 4) as usize
            );
            let (rgba_full, rep_full) = engine.render_frame(&cfg, false).expect("full frame");
            assert_eq!(
                rgba_full.len(),
                (rep_full.width * rep_full.height * 4) as usize
            );
            let lit = rgba_full
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[0] > 5 || px[1] > 5 || px[2] > 5)
                .count();
            assert!(lit > 40, "{} rendered too dark ({lit})", preset.title());
        }
    }
}
