//! Reusable Real-Time Ray-Traced UI Effects Engine.
//!
//! Demonstrates how ProGPU ray tracing powers not only 3D viewports, but also real-time optical
//! UI effects:
//! 1. **Refractive Glass UI & Optical Lens** — Snell's law RGB chromatic dispersion + Fresnel + caustics
//! 2. **Cursor-Lit 3D UI Soft Shadows** — 12-sample stratified area-light soft shadows & glossy desk sheen
//! 3. **Anisotropic Brushed Metallic UI** — Chrome/gold micro-grooved studio HDRI reflections
//! 4. **Emissive Neon GI UI Glow** — Physically-based area-light bounce illumination across UI panels
//! 5. **Ferrofluid Glass Bento** — 3D spectral ray-traced crystal glass UI tablet with Rosensweig
//!    ferrofluid spikes, radial surface-tension ripples, and 6-wavelength Cauchy dispersion
//!
//! Executes on Desktop `wgpu 31` compute (with cached persistent staging readback), Browser WebGPU
//! compute (`rt-webgpu-bridge.js`), and a matching pure-Rust CPU fallback.

use bytemuck::{Pod, Zeroable};
use std::time::Instant;

/// Canonical WGSL compute shader for real-time ray-traced UI effects.
pub const UI_RT_EFFECTS_WGSL: &str = include_str!("shader.wgsl");

/// Selectable showcase modes in the Real-Time UI Ray-Traced Effects Lab.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum UiRayTracingEffectMode {
    #[default]
    RefractiveGlassCards = 0,
    CursorAreaShadows = 1,
    BrushedMetallicControls = 2,
    EmissiveNeonGi = 3,
    FerrofluidGlassTablet = 4,
}

impl UiRayTracingEffectMode {
    pub const ALL: [Self; 5] = [
        Self::RefractiveGlassCards,
        Self::CursorAreaShadows,
        Self::BrushedMetallicControls,
        Self::EmissiveNeonGi,
        Self::FerrofluidGlassTablet,
    ];

    pub const fn title(self) -> &'static str {
        match self {
            Self::RefractiveGlassCards => "Refractive Glass & Lens",
            Self::CursorAreaShadows => "3D Cursor Soft Shadows",
            Self::BrushedMetallicControls => "Brushed Chrome & Gold UI",
            Self::EmissiveNeonGi => "Emissive Neon GI UI",
            Self::FerrofluidGlassTablet => "Ferrofluid Glass Bento",
        }
    }

    pub const fn description(self) -> &'static str {
        match self {
            Self::RefractiveGlassCards => {
                "Snell's law RGB chromatic dispersion, Fresnel rim reflections & cursor glass lens"
            }
            Self::CursorAreaShadows => {
                "12-sample area-light ray-traced soft shadows & glossy desk reflections"
            }
            Self::BrushedMetallicControls => {
                "Anisotropic brushed metallic UI cards with real-time HDRI softbox reflections"
            }
            Self::EmissiveNeonGi => {
                "Physically-based emissive UI area lights casting GI bounce onto satin panels"
            }
            Self::FerrofluidGlassTablet => {
                "3D spectral ray-traced crystal glass UI tablet with Rosensweig ferrofluid spikes & Cauchy dispersion"
            }
        }
    }
}

/// Interactive parameters for real-time ray-traced UI effects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiEffectParams {
    pub mode: UiRayTracingEffectMode,
    pub width: u32,
    pub height: u32,
    /// Normalized cursor/light X in `0.0..=1.0`.
    pub pointer_x: f32,
    /// Normalized cursor/light Y in `0.0..=1.0`.
    pub pointer_y: f32,
    /// Index of refraction (`1.05..=2.30`).
    pub ior: f32,
    /// RGB chromatic dispersion spread (`0.0..=0.14`).
    pub dispersion: f32,
    /// Surface microfacet roughness (`0.0..=0.60`).
    pub roughness: f32,
    /// 3D point/area light height above the UI plane (`0.15..=1.50`).
    pub light_height: f32,
    /// Spherical area light radius controlling shadow penumbra (`0.02..=0.35`).
    pub light_radius: f32,
    /// Floating card Z-elevation (`0.02..=0.35`).
    pub elevation: f32,
    /// 3D card edge bevel thickness (`0.01..=0.12`).
    pub bevel: f32,
    /// Global illumination & radiance intensity multiplier (`0.2..=2.5`).
    pub gi_intensity: f32,
    /// Auto-sweep the 3D light smoothly in a figure-8 when not hovering.
    pub animate_light: bool,
    pub time: f32,
}

impl Default for UiEffectParams {
    fn default() -> Self {
        Self {
            mode: UiRayTracingEffectMode::RefractiveGlassCards,
            width: 640,
            height: 400,
            pointer_x: 0.56,
            pointer_y: 0.44,
            ior: 1.52,
            dispersion: 0.048,
            roughness: 0.09,
            light_height: 0.55,
            light_radius: 0.13,
            elevation: 0.12,
            bevel: 0.045,
            gi_intensity: 1.25,
            animate_light: true,
            time: 0.0,
        }
    }
}

impl UiEffectParams {
    /// Returns curated studio optical defaults tailored to the selected effect mode.
    pub fn for_mode(mode: UiRayTracingEffectMode) -> Self {
        match mode {
            UiRayTracingEffectMode::FerrofluidGlassTablet => Self {
                mode,
                width: 768,
                height: 576,
                pointer_x: 0.5,
                pointer_y: 0.5,
                ior: 1.56,
                dispersion: 0.09,
                roughness: 0.03,
                light_height: 0.55,
                light_radius: 0.13,
                elevation: 0.12,
                bevel: 0.045,
                gi_intensity: 1.25,
                animate_light: false,
                time: 0.0,
            },
            _ => Self {
                mode,
                ..Self::default()
            },
        }
    }
}

/// Telemetry returned by [`UiRayTracingEffectsEngine::render`].
#[derive(Clone, Debug)]
pub struct UiEffectTelemetry {
    pub width: u32,
    pub height: u32,
    pub render_ms: f64,
    pub backend_label: String,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct UiRtUniforms {
    resolution_time_mode: [f32; 4],
    pointer_light: [f32; 4],
    optics: [f32; 4],
    scene_params: [f32; 4],
}

impl UiRtUniforms {
    fn from_params(p: &UiEffectParams, w: u32, h: u32) -> Self {
        let (px, py) = if p.animate_light {
            (
                0.5 + 0.28 * (p.time * 0.85).sin(),
                0.5 + 0.20 * (p.time * 1.70).sin() * 0.55,
            )
        } else {
            (p.pointer_x.clamp(0.02, 0.98), p.pointer_y.clamp(0.02, 0.98))
        };
        Self {
            resolution_time_mode: [w as f32, h as f32, p.time, (p.mode as u32) as f32],
            pointer_light: [px, py, p.light_height, p.light_radius],
            optics: [p.ior, p.dispersion, p.roughness, p.bevel],
            scene_params: [
                p.elevation,
                p.gi_intensity,
                if p.animate_light { 1.0 } else { 0.0 },
                (w as f32) / (h.max(1) as f32),
            ],
        }
    }
}

#[cfg(not(target_os = "emscripten"))]
struct NativeUiEffectGpu {
    device: progpu::wgpu::Device,
    queue: progpu::wgpu::Queue,
    pipeline_cards: progpu::wgpu::ComputePipeline,
    pipeline_ferro: progpu::wgpu::ComputePipeline,
    bgl: progpu::wgpu::BindGroupLayout,
    uniform_buf: progpu::wgpu::Buffer,
    width: u32,
    height: u32,
    padded_row: u32,
    tex: Option<progpu::wgpu::Texture>,
    bg: Option<progpu::wgpu::BindGroup>,
    staging: Option<progpu::wgpu::Buffer>,
    adapter_label: String,
}

#[cfg(target_os = "emscripten")]
mod browser_ui_fx {
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    extern "C" {
        #[wasm_bindgen(js_name = progpuRtUiEffectInit)]
        pub fn init(shader_source: &str);

        #[wasm_bindgen(js_name = progpuRtUiEffectReady)]
        pub fn is_ready() -> bool;

        #[wasm_bindgen(js_name = progpuRtUiEffectFailed)]
        pub fn is_failed() -> bool;

        #[wasm_bindgen(js_name = progpuRtUiEffectPending)]
        pub fn is_pending() -> bool;

        #[wasm_bindgen(js_name = progpuRtUiEffectDispatch)]
        pub fn dispatch(uniforms: &[u8], width: u32, height: u32) -> bool;

        #[wasm_bindgen(js_name = progpuRtUiEffectTakeFrameInto)]
        pub fn take_frame_into(dst: &mut [u8]) -> u32;

        #[wasm_bindgen(js_name = progpuRtUiEffectLastMs)]
        pub fn last_ms() -> f64;
    }
}

/// Real-time ray-traced UI effects renderer.
pub struct UiRayTracingEffectsEngine {
    #[cfg(not(target_os = "emscripten"))]
    gpu: Option<NativeUiEffectGpu>,
    #[cfg(target_os = "emscripten")]
    browser_has_frame: bool,
    #[cfg(target_os = "emscripten")]
    browser_in_flight: bool,
    #[cfg(target_os = "emscripten")]
    last_dispatched_key: Option<[u8; 64]>,
    last_rendered_key: Option<[u8; 64]>,
}

impl Default for UiRayTracingEffectsEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl UiRayTracingEffectsEngine {
    pub fn new() -> Self {
        #[cfg(not(target_os = "emscripten"))]
        let gpu = Self::init_native_gpu();

        #[cfg(target_os = "emscripten")]
        browser_ui_fx::init(UI_RT_EFFECTS_WGSL);

        Self {
            #[cfg(not(target_os = "emscripten"))]
            gpu,
            #[cfg(target_os = "emscripten")]
            browser_has_frame: false,
            #[cfg(target_os = "emscripten")]
            browser_in_flight: false,
            #[cfg(target_os = "emscripten")]
            last_dispatched_key: None,
            last_rendered_key: None,
        }
    }

    /// Computes a deterministic 64-byte uniform cache key (zeroing `time` for static modes).
    fn static_uniform_key(params: &UiEffectParams) -> [u8; 64] {
        let w = params.width.clamp(128, 1280);
        let h = params.height.clamp(80, 960);
        let mut norm = *params;
        if norm.mode == UiRayTracingEffectMode::FerrofluidGlassTablet && !norm.animate_light {
            norm.time = 0.0;
        }
        let u = UiRtUniforms::from_params(&norm, w, h);
        let mut key = [0u8; 64];
        key.copy_from_slice(bytemuck::bytes_of(&u));
        key
    }

    /// Returns `true` when the active optical shader needs another render/poll tick.
    pub fn needs_tick(&self, params: &UiEffectParams) -> bool {
        if params.animate_light || params.mode != UiRayTracingEffectMode::FerrofluidGlassTablet {
            return true;
        }
        let key = Self::static_uniform_key(params);
        #[cfg(target_os = "emscripten")]
        {
            if !browser_ui_fx::is_failed() {
                if !browser_ui_fx::is_ready() {
                    return true;
                }
                if self.browser_in_flight || !self.browser_has_frame || browser_ui_fx::is_pending()
                {
                    return true;
                }
            }
        }
        self.last_rendered_key != Some(key)
    }

    #[cfg(not(target_os = "emscripten"))]
    fn init_native_gpu() -> Option<NativeUiEffectGpu> {
        use progpu::wgpu;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .ok()?;
        let info = adapter.get_info();
        let adapter_label = format!("GPU UI RT ({})", info.name);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("FerroUI UI RT Effects"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            ..Default::default()
        }))
        .ok()?;

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("UI RT Effects BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("UI RT Effects WGSL"),
            source: wgpu::ShaderSource::Wgsl(UI_RT_EFFECTS_WGSL.into()),
        });
        if let Some(err) = pollster::block_on(scope.pop()) {
            let info = pollster::block_on(module.get_compilation_info());
            for msg in &info.messages {
                eprintln!(
                    "WGSL {:?} at {:?}: {}",
                    msg.message_type, msg.location, msg.message
                );
            }
            eprintln!("WGSL validation error: {err}");
            return None;
        }
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("UI RT Effects Layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline_cards = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("UI RT Effects Cards Pipeline"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("cs_ui_ray_trace_effects"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let pipeline_ferro = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("UI RT Effects Ferrofluid Pipeline"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("cs_ferrofluid_glass_tablet"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("UI RT Effects Uniforms"),
            size: std::mem::size_of::<UiRtUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Some(NativeUiEffectGpu {
            device,
            queue,
            pipeline_cards,
            pipeline_ferro,
            bgl,
            uniform_buf,
            width: 0,
            height: 0,
            padded_row: 0,
            tex: None,
            bg: None,
            staging: None,
            adapter_label,
        })
    }

    /// Render one real-time frame into a newly allocated buffer (convenience wrapper over [`Self::render_into`]).
    pub fn render(
        &mut self,
        params: &UiEffectParams,
    ) -> Result<(Vec<u8>, UiEffectTelemetry), String> {
        let mut rgba = Vec::new();
        let telemetry = self.render_into(params, &mut rgba)?;
        Ok((rgba, telemetry))
    }

    /// Zero-allocation render path writing packed `RGBA8` pixels directly into `out`.
    pub fn render_into(
        &mut self,
        params: &UiEffectParams,
        out: &mut Vec<u8>,
    ) -> Result<UiEffectTelemetry, String> {
        let w = params.width.clamp(128, 1280);
        let h = params.height.clamp(80, 960);
        let key = Self::static_uniform_key(params);

        #[cfg(not(target_os = "emscripten"))]
        {
            let res = if let Some(gpu) = self.gpu.as_mut() {
                Self::render_native_gpu_into(gpu, params, w, h, out)
            } else {
                Ok(render_cpu_ui_effects_into(
                    params,
                    w.min(320),
                    h.min(200),
                    out,
                ))
            };
            if res.is_ok() {
                self.last_rendered_key = Some(key);
            }
            res
        }

        #[cfg(target_os = "emscripten")]
        {
            let is_static_hero = params.mode == UiRayTracingEffectMode::FerrofluidGlassTablet
                && !params.animate_light;
            if browser_ui_fx::is_ready() {
                let uniforms = UiRtUniforms::from_params(params, w, h);
                let byte_len = (w as usize) * (h as usize) * 4;
                out.resize(byte_len, 0);
                let copied = browser_ui_fx::take_frame_into(out) as usize;
                let mut completed = None;
                if copied == byte_len {
                    self.browser_has_frame = true;
                    self.browser_in_flight = false;
                    self.last_rendered_key = self.last_dispatched_key;
                    completed = Some(UiEffectTelemetry {
                        width: w,
                        height: h,
                        render_ms: browser_ui_fx::last_ms(),
                        backend_label: "Browser WebGPU UI Ray Tracing".to_owned(),
                    });
                }
                let should_dispatch = if is_static_hero {
                    self.last_dispatched_key != Some(key)
                } else {
                    true
                };
                if should_dispatch && browser_ui_fx::dispatch(bytemuck::bytes_of(&uniforms), w, h) {
                    self.last_dispatched_key = Some(key);
                    self.browser_in_flight = true;
                }
                if let Some(telemetry) = completed {
                    return Ok(telemetry);
                }
                if self.browser_has_frame || self.browser_in_flight {
                    return Err("ui_fx_pending".to_owned());
                }
            }
            Ok(render_cpu_ui_effects_into(
                params,
                w.min(240),
                h.min(180),
                out,
            ))
        }
    }

    #[cfg(not(target_os = "emscripten"))]
    fn render_native_gpu_into(
        gpu: &mut NativeUiEffectGpu,
        params: &UiEffectParams,
        w: u32,
        h: u32,
        out: &mut Vec<u8>,
    ) -> Result<UiEffectTelemetry, String> {
        use progpu::wgpu;

        let start = Instant::now();
        if gpu.width != w || gpu.height != h || gpu.tex.is_none() {
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_row = (w * 4).div_ceil(align) * align;
            let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("UI RT Effects Target"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("UI RT Effects BG"),
                layout: &gpu.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: gpu.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                ],
            });
            let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("UI RT Effects Staging"),
                size: (padded_row as u64) * (h as u64),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            gpu.width = w;
            gpu.height = h;
            gpu.padded_row = padded_row;
            gpu.tex = Some(tex);
            gpu.bg = Some(bg);
            gpu.staging = Some(staging);
        }

        let uniforms = UiRtUniforms::from_params(params, w, h);
        gpu.queue
            .write_buffer(&gpu.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("UI RT Effects Encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("UI RT Effects Pass"),
                timestamp_writes: None,
            });
            let pipe = if params.mode == UiRayTracingEffectMode::FerrofluidGlassTablet {
                &gpu.pipeline_ferro
            } else {
                &gpu.pipeline_cards
            };
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, gpu.bg.as_ref().expect("bg"), &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: gpu.tex.as_ref().expect("tex"),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: gpu.staging.as_ref().expect("staging"),
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(gpu.padded_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        gpu.queue.submit([encoder.finish()]);

        let staging = gpu.staging.as_ref().expect("staging");
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|_| "ui rt staging channel closed".to_owned())?
            .map_err(|e| format!("ui rt map failed: {e:?}"))?;
        {
            let data = slice
                .get_mapped_range()
                .map_err(|e| format!("ui rt mapped range failed: {e:?}"))?;
            let row_bytes = (w * 4) as usize;
            let stride = gpu.padded_row as usize;
            out.resize(row_bytes * (h as usize), 0);
            if stride == row_bytes {
                out.copy_from_slice(&data[..row_bytes * (h as usize)]);
            } else {
                for y in 0..h as usize {
                    out[y * row_bytes..(y + 1) * row_bytes]
                        .copy_from_slice(&data[y * stride..y * stride + row_bytes]);
                }
            }
        }
        staging.unmap();

        Ok(UiEffectTelemetry {
            width: w,
            height: h,
            render_ms: start.elapsed().as_secs_f64() * 1000.0,
            backend_label: gpu.adapter_label.clone(),
        })
    }
}

/// Fast pure-Rust CPU fallback mirroring `shader.wgsl` so UI RT effects work everywhere.
fn render_cpu_ui_effects_into(
    params: &UiEffectParams,
    w: u32,
    h: u32,
    rgba: &mut Vec<u8>,
) -> UiEffectTelemetry {
    let start = Instant::now();
    let u = UiRtUniforms::from_params(params, w, h);
    let aspect = u.scene_params[3];
    let ptr = [
        (u.pointer_light[0] - 0.5) * aspect,
        0.5 - u.pointer_light[1],
    ];
    let lz = u.pointer_light[2];
    let mode = params.mode;
    let time = params.time;

    rgba.resize((w as usize) * (h as usize) * 4, 0);
    for y in 0..h {
        let uv_y = (y as f32 + 0.5) / h as f32;
        let py = 0.5 - uv_y;
        for x in 0..w {
            let uv_x = (x as f32 + 0.5) / w as f32;
            let px = (uv_x - 0.5) * aspect;
            let wave = (uv_y - (0.5 + 0.14 * (uv_x * 8.0 + time).sin())).abs();
            let mut r = 0.07 + 0.10 * (-wave * 30.0).exp();
            let mut g = 0.09 + 0.58 * (-wave * 30.0).exp();
            let mut b = 0.13 + 0.90 * (-wave * 30.0).exp();

            let dx = px - ptr[0];
            let dy = py - ptr[1];
            let ldist = (dx * dx + dy * dy + lz * lz).sqrt().max(0.1);
            let light = 1.0 / (1.0 + ldist * ldist * 1.6);
            r *= 0.45 + 0.9 * light;
            g *= 0.45 + 0.9 * light;
            b *= 0.45 + 0.9 * light;

            // Three floating UI cards
            for (cx, cy, hx, hy) in [
                (-0.46f32, 0.05f32, 0.24f32, 0.30f32),
                (0.02, -0.02, 0.22, 0.28),
                (0.48, 0.04, 0.22, 0.26),
            ] {
                if (px - cx).abs() < hx && (py - cy).abs() < hy {
                    match mode {
                        UiRayTracingEffectMode::RefractiveGlassCards => {
                            r = r * 0.72 + 0.14 * light + 0.06;
                            g = g * 0.76 + 0.18 * light + 0.08;
                            b = b * 0.84 + 0.24 * light + 0.12;
                        }
                        UiRayTracingEffectMode::BrushedMetallicControls => {
                            let spec = (1.0 - ((px - ptr[0]).abs() + (py - ptr[1]).abs())).max(0.0);
                            r = 0.22 + 0.55 * spec;
                            g = 0.25 + 0.56 * spec;
                            b = 0.30 + 0.58 * spec;
                        }
                        UiRayTracingEffectMode::EmissiveNeonGi => {
                            r = 0.12 + 0.25 * light;
                            g = 0.18 + 0.48 * light;
                            b = 0.26 + 0.65 * light;
                        }
                        UiRayTracingEffectMode::CursorAreaShadows => {
                            r = 0.15 + 0.20 * light;
                            g = 0.17 + 0.22 * light;
                            b = 0.20 + 0.25 * light;
                        }
                        UiRayTracingEffectMode::FerrofluidGlassTablet => {
                            let rad = ((px * 1.15).hypot(py * 1.15)).max(0.01);
                            let petals = (px.atan2(py) * 18.0).cos() * (-rad * 2.5).exp();
                            let rim = 0.35 + 0.45 * petals.abs();
                            r = rim + 0.18 * petals.max(0.0);
                            g = rim * 0.96 + 0.08 * light;
                            b = rim + 0.22 * (-petals).max(0.0);
                        }
                    }
                }
            }

            let idx = ((y * w + x) * 4) as usize;
            rgba[idx] = (r.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
            rgba[idx + 1] = (g.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
            rgba[idx + 2] = (b.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
            rgba[idx + 3] = 255;
        }
    }
    UiEffectTelemetry {
        width: w,
        height: h,
        render_ms: start.elapsed().as_secs_f64() * 1000.0,
        backend_label: "CPU UI Ray Tracing Fallback".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_five_ui_rt_effect_modes_render_valid_pixels() {
        let mut engine = UiRayTracingEffectsEngine::new();
        for mode in UiRayTracingEffectMode::ALL {
            let params = UiEffectParams {
                mode,
                width: 160,
                height: 120,
                animate_light: false,
                pointer_x: 0.5,
                pointer_y: 0.5,
                ..Default::default()
            };
            let (rgba, report) = engine.render(&params).expect("render ui rt effect");
            assert_eq!(rgba.len(), (report.width * report.height * 4) as usize);
            let lit = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[0] > 10 || px[1] > 10 || px[2] > 10)
                .count();
            assert!(lit > 100, "{:?} produced too few lit pixels ({lit})", mode);
        }
    }
}
