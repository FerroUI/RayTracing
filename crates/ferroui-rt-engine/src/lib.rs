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
    pub blas_compacted: bool,
    pub using_vertex_return: bool,
    pub using_invocation_reorder: bool,
    pub using_indirect_dispatch: bool,
    pub blas_build_count: u64,
    pub tlas_update_count: u64,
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

        #[wasm_bindgen(js_name = progpuRtBrowserTakeFrameInto)]
        pub fn take_frame_into(dst: &mut [u8]) -> u32;

        #[wasm_bindgen(js_name = progpuRtBrowserLastMs)]
        pub fn last_ms() -> f64;
    }
}

/// Stateful high-performance multi-tier ray tracing engine powering FerroUI 3D Studio.
pub struct StudioRayTracingEngine {
    #[cfg(not(target_os = "emscripten"))]
    gpu_renderer: Option<progpu::ray_tracing::RayTracingRenderer>,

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
            Ok((device, queue, dev_caps)) => {
                match RayTracingRenderer::new_with_capabilities(device, queue, dev_caps) {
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

    /// Import a loaded Wavefront [`ferroui_obj::ObjScene`] directly into the ProGPU ray tracer
    /// (supporting full BLAS/TLAS/BVH hardware ray tracing, Outliner selection, and LookDev).
    pub fn import_obj_scene(&mut self, obj: &ferroui_obj::ObjScene, replace_scene: bool) -> usize {
        let count = self.document.import_obj_scene(obj, replace_scene);
        if replace_scene {
            self.camera = self.document.default_camera;
        }
        self.sync_full_scene();
        count
    }

    /// Sync scene edits using fast in-place hardware TLAS refit (`ALLOW_UPDATE` + `PreferUpdate`)
    /// whenever mesh topology is unchanged, falling back to full compacted BLAS/TLAS rebuild only
    /// when meshes or instance counts change.
    pub fn sync_full_scene(&mut self) {
        self.compiled_scene = self.document.compile_to_progpu(self.camera.to_camera());
        self.buffers = RayTracingSceneBuffers::from_scene(&self.compiled_scene);
        self.reset_accumulation();

        #[cfg(not(target_os = "emscripten"))]
        if let Some(renderer) = self.gpu_renderer.as_mut() {
            let _ = renderer.update_scene_transforms(self.compiled_scene.clone());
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

    /// Lightweight sync for material/light/sky edits — updates GPU storage buffers in place with
    /// **zero BLAS, TLAS, or BVH rebuilds** on both Desktop wgpu 31 and Browser WebGPU!
    pub fn sync_lookdev(&mut self) {
        self.compiled_scene = self.document.compile_to_progpu(self.camera.to_camera());
        let same_topology = self.compiled_scene.instances.len() == self.buffers.instance_meta.len();
        self.buffers.materials =
            progpu::ray_tracing::pack_gpu_materials(&self.compiled_scene.materials);
        self.buffers.lights = progpu::ray_tracing::pack_gpu_lights(&self.compiled_scene.lights);
        if !same_topology {
            self.buffers = RayTracingSceneBuffers::from_scene(&self.compiled_scene);
        }
        self.reset_accumulation();

        #[cfg(not(target_os = "emscripten"))]
        if let Some(renderer) = self.gpu_renderer.as_mut() {
            if same_topology {
                let _ = renderer.update_materials_and_lights(
                    &self.compiled_scene.materials,
                    &self.compiled_scene.lights,
                    self.compiled_scene.sky,
                );
            } else {
                let _ = renderer.set_scene(self.compiled_scene.clone());
            }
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
    /// into a newly allocated buffer (convenience wrapper over [`Self::render_frame_into`]).
    pub fn render_frame(
        &mut self,
        config: &StudioRenderConfig,
        interactive: bool,
    ) -> Result<(Vec<u8>, FrameTelemetry), String> {
        let mut rgba = Vec::new();
        let telemetry = self.render_frame_into(config, interactive, &mut rgba)?;
        Ok((rgba, telemetry))
    }

    /// Zero-allocation render path writing packed `RGBA8` pixels directly into `out`.
    pub fn render_frame_into(
        &mut self,
        config: &StudioRenderConfig,
        interactive: bool,
        out: &mut Vec<u8>,
    ) -> Result<FrameTelemetry, String> {
        // When transitioning from interactive low-res preview back to full-res, reset accumulation!
        if self.last_render_was_interactive && !interactive {
            self.reset_accumulation();
        }
        self.last_render_was_interactive = interactive;

        let settings = config.to_progpu_settings(interactive, self.accumulated_frames);

        #[cfg(not(target_os = "emscripten"))]
        {
            self.render_frame_native_into(config, &settings, interactive, out)
        }

        #[cfg(target_os = "emscripten")]
        {
            self.render_frame_browser_into(config, &settings, interactive, out)
        }
    }

    #[cfg(not(target_os = "emscripten"))]
    fn render_frame_native_into(
        &mut self,
        config: &StudioRenderConfig,
        settings: &RayTracingRenderSettings,
        interactive: bool,
        out: &mut Vec<u8>,
    ) -> Result<FrameTelemetry, String> {
        let start = Instant::now();
        let mut effective = *settings;
        if !self.supports_preference(effective.backend_preference) {
            effective.backend_preference = RayTracingBackendPreference::Auto;
        }
        // On Apple Metal, wgpu 31's batched BLAS builder can alias scratch memory across >= 4
        // high-poly heterogeneous BLASes (such as imported multi-submesh Wavefront OBJs). Route
        // Auto mode to GPU Compute SAH-BVH for those heavy multi-mesh scenes so zero geometry drops.
        #[cfg(target_os = "macos")]
        if effective.backend_preference == RayTracingBackendPreference::Auto
            && self.compiled_scene.meshes.len() >= 4
            && self.buffers.hw_triangles.len() > 3_500
        {
            effective.backend_preference = RayTracingBackendPreference::ComputeBvh;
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
            let (_, _, rgba) = renderer.read_rgba8_blocking().map_err(|e| e.to_string())?;
            *out = rgba;
            self.accumulated_frames = stats.accumulated_frames;
            let render_ms = start.elapsed().as_secs_f64() * 1000.0;
            self.smoothed_ms = self.smoothed_ms * 0.78 + render_ms * 0.22;
            let mrays = if render_ms > 0.01 {
                (stats.estimated_total_rays as f64) / (render_ms * 1_000.0)
            } else {
                0.0
            };
            let converged = self.is_converged(config, interactive);
            return Ok(FrameTelemetry {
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
                blas_compacted: stats.blas_compacted,
                using_vertex_return: stats.using_vertex_return,
                using_invocation_reorder: stats.using_invocation_reorder,
                using_indirect_dispatch: stats.using_indirect_dispatch,
                blas_build_count: stats.blas_build_count,
                tlas_update_count: stats.tlas_update_count,
            });
        }

        let (rgba, tel) =
            self.render_frame_cpu(config, settings, interactive, "Native CPU SAH-BVH")?;
        *out = rgba;
        Ok(tel)
    }

    #[cfg(target_os = "emscripten")]
    fn render_frame_browser_into(
        &mut self,
        config: &StudioRenderConfig,
        settings: &RayTracingRenderSettings,
        interactive: bool,
        out: &mut Vec<u8>,
    ) -> Result<FrameTelemetry, String> {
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

            // 1. Harvest any completed GPU frame directly into `out` (zero allocation!).
            let byte_len = (width as usize) * (height as usize) * 4;
            out.resize(byte_len, 0);
            let copied = browser_bridge::take_frame_into(out) as usize;
            if copied == byte_len {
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
                    let _ =
                        browser_bridge::dispatch(bytemuck::bytes_of(&next_uniforms), width, height);
                }

                let render_ms = browser_bridge::last_ms().max(0.1);
                self.smoothed_ms = self.smoothed_ms * 0.78 + render_ms * 0.22;
                let spp = effective.samples_per_frame.max(1);
                let primary = (width as u64) * (height as u64) * (spp as u64);
                let est_rays = primary
                    .saturating_mul(effective.max_bounces.max(1) as u64)
                    .saturating_mul(if effective.enable_shadows { 2 } else { 1 });
                return Ok(FrameTelemetry {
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
                    blas_compacted: false,
                    using_vertex_return: false,
                    using_invocation_reorder: false,
                    using_indirect_dispatch: false,
                    blas_build_count: 0,
                    tlas_update_count: 0,
                });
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
            let (rgba, tel) = self.render_frame_cpu(config, &cpu_settings, true, &adapter_label)?;
            *out = rgba;
            self.accumulated_frames = 0;
            return Ok(tel);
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
        let (rgba, tel) =
            self.render_frame_cpu(config, &cpu_settings, interactive, &adapter_label)?;
        *out = rgba;
        Ok(tel)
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
                blas_compacted: false,
                using_vertex_return: false,
                using_invocation_reorder: false,
                using_indirect_dispatch: false,
                blas_build_count: 0,
                tlas_update_count: 0,
            },
        ))
    }

    /// Concise 3-way ProGPU parity & hardware capability report.
    pub fn parity_summary(&self) -> String {
        let c = &self.capabilities;
        let hw_rt = if c.supports_ray_tracing_pipelines {
            format!(
                "ACTIVE (SER={}, Indirect={}, MaxDepth={})",
                if c.supports_ray_tracing_invocation_reorder {
                    "On"
                } else {
                    "Off"
                },
                if c.supports_ray_tracing_pipelines_indirect {
                    "On"
                } else {
                    "Off"
                },
                c.max_ray_recursion_depth,
            )
        } else {
            "Vulkan VK_KHR_ray_tracing_pipeline".to_owned()
        };
        let hw_rq = if c.supports_ray_query {
            format!(
                "ACTIVE (Compacted BLAS + TLAS Refit, VertexReturn={})",
                if c.supports_ray_hit_vertex_return {
                    "On"
                } else {
                    "Off"
                },
            )
        } else {
            "Metal / Vulkan / DX12".to_owned()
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

    #[test]
    fn hardware_fast_paths_avoid_blas_rebuilds_on_transforms_and_lookdev() {
        let mut engine = StudioRayTracingEngine::new();
        let cfg = StudioRenderConfig {
            width: 96,
            height: 64,
            samples_per_frame: 1,
            max_bounces: 3,
            ..Default::default()
        };
        engine.load_preset(StudioPresetScene::RealtimeOrbitLights);
        let (_, rep0) = engine.render_frame(&cfg, false).expect("initial frame");
        if rep0.active_tier.is_hardware_accelerated() {
            assert!(
                rep0.blas_compacted,
                "expected compacted static BLAS on native hardware RT"
            );
            let initial_blas_builds = rep0.blas_build_count;
            let initial_tlas_updates = rep0.tlas_update_count;

            // Step real-time animation (moves objects & orbiting lights) -> must refit TLAS only!
            assert!(engine.step_realtime_animation(0.25));
            let (_, rep1) = engine.render_frame(&cfg, true).expect("animated frame");
            assert_eq!(
                rep1.blas_build_count, initial_blas_builds,
                "transform animation must NOT rebuild BLASes"
            );
            assert!(
                rep1.tlas_update_count > initial_tlas_updates,
                "transform animation should increment TLAS refit count"
            );

            // LookDev edit -> must update GPU buffers in place with zero BLAS or TLAS rebuild!
            let tlas_before_lookdev = rep1.tlas_update_count;
            engine.document.sky.sun_intensity = 3.5;
            engine.sync_lookdev();
            let (_, rep2) = engine.render_frame(&cfg, false).expect("lookdev frame");
            assert_eq!(rep2.blas_build_count, initial_blas_builds);
            assert_eq!(rep2.tlas_update_count, tlas_before_lookdev);
        }
    }

    #[test]
    fn wavefront_obj_imports_and_ray_traces_cleanly() {
        let mut engine = StudioRayTracingEngine::new();
        let cfg = StudioRenderConfig {
            width: 128,
            height: 80,
            samples_per_frame: 1,
            max_bounces: 4,
            ..Default::default()
        };
        for preset in [
            ferroui_obj::ObjSamplePreset::PbrMaterialShowcase,
            ferroui_obj::ObjSamplePreset::NurbsVaseAndCurves,
        ] {
            let obj = ferroui_obj::build_sample_obj_scene(preset);
            let imported = engine.import_obj_scene(&obj, true);
            assert!(imported >= 1, "expected at least 1 imported OBJ submesh");
            assert!(engine.triangle_count() >= 100);
            let (rgba, rep) = engine.render_frame(&cfg, false).expect("OBJ RT frame");
            assert_eq!(rgba.len(), (rep.width * rep.height * 4) as usize);
            let lit = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[0] > 8 || px[1] > 8 || px[2] > 8)
                .count();
            assert!(lit > 40, "OBJ RT render too dark ({lit})");
        }
    }
}
