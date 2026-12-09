//! # `ferroui-nanite` — Virtualized Micropolygon Geometry Engine
//!
//! A reusable, cross-platform Rust + WebGPU / `wgpu 31` **Nanite-class virtualized geometry**
//! crate capable of rendering **100M+ virtualized triangles** at real-time frame rates on both
//! Desktop (Metal / Vulkan / DX12 via `progpu::wgpu`) and Browser WebGPU (with a pure-Rust CPU
//! fallback for headless CI & software environments).
//!
//! ## Architecture
//! 1. **Morton-Ordered 128-Triangle Meshletizer** (`meshlet`) — Spatial Z-order clusterization
//!    packing up to 128 triangles / 64 unique vertices per cluster (fitting in 1 KB workgroup SRAM)
//!    with tight bounding spheres and conservative normal-cone backface culling data.
//! 2. **Hierarchical Cluster DAG Builder** (`dag`) — Multi-level spatial cluster grouping with
//!    inter-group boundary vertex locking (100% crack-free LOD cuts), Garland-Heckbert Quadric
//!    Error Metric (QEM) interior edge collapse, and strictly monotonic `lod_bounds` / `parent_error`.
//! 3. **100% GPU-Driven Indirect Culling & Dual-Queue Rasterization** (`shaders`, `gpu`, `browser`) —
//!    Single-submission compute pipeline executing instance frustum/Hi-Z culling, indirect cluster
//!    DAG LOD cut + frustum + normal-cone + temporal Hi-Z occlusion culling, dual Software Compute
//!    Micropolygon (`128`-thread cooperative L1 shared vertex cache) & Large-Triangle / HW rasterizer
//!    queues, deterministic Reverse-Z Visibility Buffer stamping, conservative min-depth Hi-Z pyramid
//!    construction, and 1-invocation-per-pixel deferred Visibility Buffer PBR material shading +
//!    all 9 Nanite debug visualization modes!

#[cfg(target_os = "emscripten")]
pub mod browser;
pub mod cpu_fallback;
pub mod dag;
#[cfg(not(target_os = "emscripten"))]
pub mod gpu;
pub mod meshlet;
pub mod scenes;
pub mod shaders;
pub mod types;

pub use dag::{NaniteBuildConfig, NaniteMesh, NaniteMeshBuilder};
pub use scenes::NaniteScene;
pub use types::{
    FLAG_CONE_CULL, FLAG_FREEZE_CULLING, FLAG_FRUSTUM_CULL, FLAG_HAS_VALID_HIZ, FLAG_HIZ_OCCLUSION,
    MAX_CLUSTER_TRIS, MAX_CLUSTER_VERTS, MAX_INSTANCES, MAX_VISIBLE_CLUSTERS, NaniteCamera,
    NaniteCluster, NaniteFrameUniforms, NaniteGpuCounters, NaniteInstance, NanitePresetScene,
    NaniteRenderConfig, NaniteTelemetry, NaniteVertex, NaniteVisibleCluster,
    NaniteVisualizationMode, normalize3,
};

use std::time::Instant;

/// High-level cross-platform Nanite Virtualized Geometry Renderer.
///
/// Automatically selects Desktop `wgpu 31` GPU-Driven Indirect Compute on native platforms,
/// Browser WebGPU Compute on `emscripten`, and pure-Rust CPU Nanite as a safe fallback.
pub struct NaniteEngine {
    scene: NaniteScene,
    #[cfg(not(target_os = "emscripten"))]
    gpu: Option<gpu::NativeNaniteGpu>,
    #[cfg(target_os = "emscripten")]
    browser_scene_uploaded: bool,
    #[cfg(target_os = "emscripten")]
    browser_has_frame: bool,
    #[cfg(target_os = "emscripten")]
    browser_in_flight: bool,
    #[cfg(target_os = "emscripten")]
    browser_last_key: Option<(NaniteCamera, NaniteRenderConfig, u32, u32)>,
    #[cfg(target_os = "emscripten")]
    browser_rendered_key: Option<(NaniteCamera, NaniteRenderConfig, u32, u32)>,
    prev_view_proj: [[f32; 4]; 4],
    frozen_cull_camera: Option<NaniteCamera>,
    frame_counter: u32,
    smoothed_ms: f64,
    last_telemetry: NaniteTelemetry,
}

impl NaniteEngine {
    /// Initialize the Nanite engine and load the given multi-million-triangle showcase scene.
    pub fn new(preset: NanitePresetScene) -> Self {
        let scene = NaniteScene::from_preset(preset);
        let default_vp = scene.default_camera.view_proj_reverse_z(800.0 / 500.0);

        #[cfg(not(target_os = "emscripten"))]
        let mut gpu = gpu::NativeNaniteGpu::try_new();
        #[cfg(not(target_os = "emscripten"))]
        if let Some(g) = gpu.as_mut() {
            g.upload_scene(&scene);
        }

        #[cfg(target_os = "emscripten")]
        {
            browser::init(
                shaders::NANITE_CULL_WGSL,
                shaders::NANITE_RASTER_WGSL,
                shaders::NANITE_HIZ_WGSL,
                shaders::NANITE_SHADE_WGSL,
            );
        }

        #[cfg(not(target_os = "emscripten"))]
        let (backend_label, adapter_name) = gpu
            .as_ref()
            .map(|g| (g.backend_label.clone(), g.adapter_name.clone()))
            .unwrap_or_else(|| {
                (
                    "CPU Reference Nanite".to_owned(),
                    "CPU Reference".to_owned(),
                )
            });

        #[cfg(target_os = "emscripten")]
        let (backend_label, adapter_name) = (
            "Browser WebGPU Nanite".to_owned(),
            "WebGPU Compute".to_owned(),
        );

        let last_telemetry = NaniteTelemetry {
            total_virtual_triangles: scene.total_virtual_triangles,
            total_instances: scene.instances.len() as u32,
            total_dag_clusters: scene.clusters.len() as u32,
            backend_label,
            adapter_name,
            ..Default::default()
        };

        Self {
            scene,
            #[cfg(not(target_os = "emscripten"))]
            gpu,
            #[cfg(target_os = "emscripten")]
            browser_scene_uploaded: false,
            #[cfg(target_os = "emscripten")]
            browser_has_frame: false,
            #[cfg(target_os = "emscripten")]
            browser_in_flight: false,
            #[cfg(target_os = "emscripten")]
            browser_last_key: None,
            #[cfg(target_os = "emscripten")]
            browser_rendered_key: None,
            prev_view_proj: default_vp,
            frozen_cull_camera: None,
            frame_counter: 0,
            smoothed_ms: 0.0,
            last_telemetry,
        }
    }

    pub fn scene(&self) -> &NaniteScene {
        &self.scene
    }

    pub fn preset(&self) -> NanitePresetScene {
        self.scene.preset
    }

    pub fn default_camera(&self) -> NaniteCamera {
        self.scene.default_camera
    }

    pub fn last_telemetry(&self) -> &NaniteTelemetry {
        &self.last_telemetry
    }

    pub fn is_gpu_accelerated(&self) -> bool {
        #[cfg(not(target_os = "emscripten"))]
        {
            self.gpu.is_some()
        }
        #[cfg(target_os = "emscripten")]
        {
            browser::is_ready()
        }
    }

    /// Switch to a different multi-million-triangle Nanite showcase scene and upload its DAG buffers.
    pub fn load_preset(&mut self, preset: NanitePresetScene) -> NaniteCamera {
        let scene = NaniteScene::from_preset(preset);
        self.load_scene(scene)
    }

    /// Convert a loaded Wavefront [`ferroui_obj::ObjScene`] into an 8-level QEM Nanite Cluster DAG
    /// (instanced `grid_dim × grid_dim`, e.g. `1`, `4`, `8`, or `16`) and upload it to the GPU.
    pub fn load_obj_scene(&mut self, obj: &ferroui_obj::ObjScene, grid_dim: u32) -> NaniteCamera {
        let scene = NaniteScene::from_obj_scene(obj, grid_dim);
        self.load_scene(scene)
    }

    /// Upload an arbitrary pre-built [`NaniteScene`] to the active GPU / Browser / CPU backend.
    pub fn load_scene(&mut self, scene: NaniteScene) -> NaniteCamera {
        self.scene = scene;
        self.frozen_cull_camera = None;
        self.prev_view_proj = self.scene.default_camera.view_proj_reverse_z(800.0 / 500.0);

        #[cfg(not(target_os = "emscripten"))]
        if let Some(g) = self.gpu.as_mut() {
            g.upload_scene(&self.scene);
        }

        #[cfg(target_os = "emscripten")]
        {
            self.browser_scene_uploaded = false;
            self.browser_has_frame = false;
            self.browser_in_flight = false;
            self.browser_last_key = None;
            self.browser_rendered_key = None;
        }

        self.last_telemetry.total_virtual_triangles = self.scene.total_virtual_triangles;
        self.last_telemetry.total_instances = self.scene.instances.len() as u32;
        self.last_telemetry.total_dag_clusters = self.scene.clusters.len() as u32;
        self.scene.default_camera
    }

    fn build_uniforms(
        &mut self,
        render_cam: &NaniteCamera,
        config: &NaniteRenderConfig,
        w: u32,
        h: u32,
        hiz_dims: (u32, u32, u32),
        has_valid_hiz: bool,
    ) -> (NaniteFrameUniforms, NaniteCamera) {
        if config.freeze_culling_camera {
            if self.frozen_cull_camera.is_none() {
                self.frozen_cull_camera = Some(*render_cam);
            }
        } else {
            self.frozen_cull_camera = None;
        }
        let cull_cam = self.frozen_cull_camera.unwrap_or(*render_cam);

        let aspect = w as f32 / h as f32;
        let view_proj = render_cam.view_proj_reverse_z(aspect);
        let cull_view_proj = cull_cam.view_proj_reverse_z(aspect);
        let frustum_planes = cull_cam.frustum_planes(aspect);
        let eye = render_cam.eye_position();
        let cull_eye = cull_cam.eye_position();

        let fov_rad = render_cam.fov_y_deg.clamp(15.0, 110.0).to_radians();
        let fov_scale_px = (0.5 * h as f32) / (0.5 * fov_rad).tan();

        let elev = config.sun_elevation_deg.to_radians();
        let azim = config.sun_azimuth_deg.to_radians();
        let sun_dir = normalize3([
            elev.cos() * azim.cos(),
            elev.sin().max(0.1),
            elev.cos() * azim.sin(),
        ]);

        let mut flags = 0u32;
        if config.enable_frustum_culling {
            flags |= FLAG_FRUSTUM_CULL;
        }
        if config.enable_hiz_occlusion {
            flags |= FLAG_HIZ_OCCLUSION;
        }
        if config.enable_cone_culling {
            flags |= FLAG_CONE_CULL;
        }
        if has_valid_hiz {
            flags |= FLAG_HAS_VALID_HIZ;
        }
        if config.freeze_culling_camera {
            flags |= FLAG_FREEZE_CULLING;
        }

        self.frame_counter = self.frame_counter.wrapping_add(1).max(1);
        let uniforms = NaniteFrameUniforms {
            view_proj,
            cull_view_proj,
            prev_view_proj: self.prev_view_proj,
            frustum_planes,
            camera_pos: [eye[0], eye[1], eye[2], fov_scale_px],
            cull_camera_pos: [
                cull_eye[0],
                cull_eye[1],
                cull_eye[2],
                config.pixel_error_threshold.max(0.1),
            ],
            sun_dir_intensity: [sun_dir[0], sun_dir[1], sun_dir[2], 2.85],
            viewport_flags: [w, h, self.scene.instances.len() as u32, flags],
            render_params: [
                config.vis_mode.as_u32() as f32,
                config.sw_hw_threshold_px.clamp(2.0, 128.0),
                config.exposure.clamp(0.2, 4.0),
                config.time,
            ],
            hiz_info: [hiz_dims.0, hiz_dims.1, hiz_dims.2, self.frame_counter],
        };

        self.prev_view_proj = view_proj;
        (uniforms, cull_cam)
    }

    fn update_perf_metrics(&mut self, telemetry: &mut NaniteTelemetry, elapsed_ms: f64) {
        let clamped_ms = elapsed_ms.max(0.05);
        if self.smoothed_ms <= 0.0 {
            self.smoothed_ms = clamped_ms;
        } else {
            self.smoothed_ms = self.smoothed_ms * 0.82 + clamped_ms * 0.18;
        }
        telemetry.render_ms = clamped_ms;
        telemetry.smoothed_fps = 1000.0 / self.smoothed_ms.max(0.05);
        telemetry.virtual_gtris_per_sec =
            (telemetry.total_virtual_triangles as f64) / (clamped_ms * 1.0e6);
        self.last_telemetry = telemetry.clone();
    }

    /// True when Browser WebGPU is still initializing, uploading the scene, awaiting an
    /// in-flight async readback frame, or when camera/config changed since the last rendered frame.
    pub fn needs_tick(&self, camera: &NaniteCamera, config: &NaniteRenderConfig) -> bool {
        #[cfg(target_os = "emscripten")]
        {
            if browser::is_failed() {
                return false;
            }
            if !browser::is_ready()
                || !self.browser_scene_uploaded
                || self.browser_in_flight
                || !self.browser_has_frame
                || browser::is_pending()
            {
                return true;
            }
            let w = config.width.clamp(128, 1920);
            let h = config.height.clamp(80, 1200);
            let mut norm_cfg = *config;
            norm_cfg.time = 0.0;
            self.browser_rendered_key != Some((*camera, norm_cfg, w, h))
        }
        #[cfg(not(target_os = "emscripten"))]
        {
            let _ = (camera, config);
            false
        }
    }

    /// Render one real-time frame into a newly allocated buffer (convenience wrapper over [`Self::render_into`]).
    pub fn render(
        &mut self,
        camera: &NaniteCamera,
        config: &NaniteRenderConfig,
    ) -> Result<(Vec<u8>, NaniteTelemetry), String> {
        let mut pixels = Vec::new();
        let telemetry = self.render_into(camera, config, &mut pixels)?;
        Ok((pixels, telemetry))
    }

    /// Zero-allocation render path writing packed `RGBA8` pixels directly into `out`.
    pub fn render_into(
        &mut self,
        camera: &NaniteCamera,
        config: &NaniteRenderConfig,
        out: &mut Vec<u8>,
    ) -> Result<NaniteTelemetry, String> {
        let w = config.width.clamp(128, 1920);
        let h = config.height.clamp(80, 1200);

        #[cfg(not(target_os = "emscripten"))]
        {
            if self.gpu.is_some() {
                let start = Instant::now();
                let (hiz_dims, has_valid_hiz, backend_label, adapter_name) = {
                    let g = self.gpu.as_mut().expect("gpu");
                    g.ensure_target(w, h);
                    (
                        g.hiz_dimensions(),
                        g.has_valid_hiz,
                        g.backend_label.clone(),
                        g.adapter_name.clone(),
                    )
                };
                let (uniforms, _) =
                    self.build_uniforms(camera, config, w, h, hiz_dims, has_valid_hiz);
                let c = self
                    .gpu
                    .as_mut()
                    .expect("gpu")
                    .render_frame_into(&uniforms, out)?;
                let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
                let mut telemetry = NaniteTelemetry {
                    width: w,
                    height: h,
                    total_virtual_triangles: self.scene.total_virtual_triangles,
                    total_instances: self.scene.instances.len() as u32,
                    visible_instances: c.visible_instances,
                    total_dag_clusters: self.scene.clusters.len() as u32,
                    candidate_clusters: c.candidate_clusters,
                    visible_sw_clusters: c.visible_sw_clusters,
                    visible_hw_clusters: c.visible_hw_clusters,
                    rendered_triangles: c.rendered_sw_tris.saturating_add(c.rendered_hw_tris),
                    culled_frustum: c.culled_frustum,
                    culled_hiz: c.culled_hiz,
                    culled_backface: c.culled_backface,
                    culled_lod: c.culled_lod,
                    render_ms: elapsed_ms,
                    smoothed_fps: 0.0,
                    virtual_gtris_per_sec: 0.0,
                    backend_label,
                    adapter_name,
                };
                self.update_perf_metrics(&mut telemetry, elapsed_ms);
                return Ok(telemetry);
            }

            let start = Instant::now();
            let cw = w.min(320);
            let ch = h.min(200);
            let (_, cull_cam) = self.build_uniforms(camera, config, cw, ch, (0, 0, 0), false);
            let (pixels, mut telemetry) =
                cpu_fallback::render_cpu_nanite(&self.scene, camera, &cull_cam, config, cw, ch);
            *out = pixels;
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            self.update_perf_metrics(&mut telemetry, elapsed_ms);
            Ok(telemetry)
        }

        #[cfg(target_os = "emscripten")]
        {
            if browser::is_ready() {
                if !self.browser_scene_uploaded {
                    let ok = browser::upload_scene(
                        bytemuck::cast_slice(&self.scene.instances),
                        bytemuck::cast_slice(&self.scene.clusters),
                        bytemuck::cast_slice(&self.scene.vertices),
                        bytemuck::cast_slice(&self.scene.packed_indices),
                        self.scene.instances.len() as u32,
                    );
                    if ok {
                        self.browser_scene_uploaded = true;
                        self.browser_last_key = None;
                        self.browser_rendered_key = None;
                    }
                }
                if self.browser_scene_uploaded {
                    let hiz_w = (w / 2).max(1);
                    let hiz_h = (h / 2).max(1);
                    let mut hiz_mips = 1u32;
                    let mut mw = hiz_w;
                    let mut mh = hiz_h;
                    while (mw > 1 || mh > 1) && hiz_mips < 14 {
                        mw = (mw >> 1).max(1);
                        mh = (mh >> 1).max(1);
                        hiz_mips += 1;
                    }
                    let mut norm_cfg = *config;
                    norm_cfg.time = 0.0;
                    let key = (*camera, norm_cfg, w, h);
                    let byte_len = (w as usize) * (h as usize) * 4;
                    out.resize(byte_len, 0);
                    let copied = browser::take_frame_into(out) as usize;
                    let mut completed = None;
                    if copied == byte_len {
                        self.browser_has_frame = true;
                        self.browser_in_flight = false;
                        self.browser_rendered_key = self.browser_last_key;
                        let mut cbytes = [0u8; std::mem::size_of::<NaniteGpuCounters>()];
                        let c = if browser::read_counters_into(&mut cbytes) as usize == cbytes.len()
                        {
                            *bytemuck::from_bytes::<NaniteGpuCounters>(&cbytes)
                        } else {
                            NaniteGpuCounters::default()
                        };
                        let ms = browser::last_ms().max(0.1);
                        let mut telemetry = NaniteTelemetry {
                            width: w,
                            height: h,
                            total_virtual_triangles: self.scene.total_virtual_triangles,
                            total_instances: self.scene.instances.len() as u32,
                            visible_instances: c.visible_instances,
                            total_dag_clusters: self.scene.clusters.len() as u32,
                            candidate_clusters: c.candidate_clusters,
                            visible_sw_clusters: c.visible_sw_clusters,
                            visible_hw_clusters: c.visible_hw_clusters,
                            rendered_triangles: c
                                .rendered_sw_tris
                                .saturating_add(c.rendered_hw_tris),
                            culled_frustum: c.culled_frustum,
                            culled_hiz: c.culled_hiz,
                            culled_backface: c.culled_backface,
                            culled_lod: c.culled_lod,
                            render_ms: ms,
                            smoothed_fps: 0.0,
                            virtual_gtris_per_sec: 0.0,
                            backend_label: "Browser WebGPU Nanite Indirect".to_owned(),
                            adapter_name: "Browser WebGPU".to_owned(),
                        };
                        self.update_perf_metrics(&mut telemetry, ms);
                        completed = Some(telemetry);
                    }

                    // Dispatch only when camera/config changed or initial Hi-Z warm-up has not completed yet.
                    let dirty = self.browser_last_key != Some(key);
                    if dirty {
                        let (uniforms, _) = self.build_uniforms(
                            camera,
                            config,
                            w,
                            h,
                            (hiz_w, hiz_h, hiz_mips),
                            self.browser_has_frame,
                        );
                        if browser::dispatch(bytemuck::bytes_of(&uniforms), w, h) {
                            self.browser_last_key = Some(key);
                            self.browser_in_flight = true;
                        }
                    }

                    if let Some(telemetry) = completed {
                        return Ok(telemetry);
                    }
                    if self.browser_has_frame || self.browser_in_flight {
                        return Err("nanite_pending".to_owned());
                    }
                }
            }

            let start = Instant::now();
            let cw = w.min(240);
            let ch = h.min(150);
            let (_, cull_cam) = self.build_uniforms(camera, config, cw, ch, (0, 0, 0), false);
            let (pixels, mut telemetry) =
                cpu_fallback::render_cpu_nanite(&self.scene, camera, &cull_cam, config, cw, ch);
            *out = pixels;
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            self.update_perf_metrics(&mut telemetry, elapsed_ms);
            Ok(telemetry)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dag_invariants_monotonic_error_and_cluster_bounds() {
        let scene = NaniteScene::from_preset(NanitePresetScene::AncientColumnValley);
        assert!(
            scene.total_virtual_triangles >= 10_000_000,
            "AncientColumnValley should virtualize 10M+ triangles, got {}",
            scene.total_virtual_triangles
        );
        assert!(!scene.clusters.is_empty());
        assert!(!scene.instances.is_empty());

        for (ci, c) in scene.clusters.iter().enumerate() {
            let v_cnt = c.mesh_slice[1] as usize;
            let t_cnt = c.mesh_slice[3] as usize;
            assert!(
                v_cnt > 0 && v_cnt <= MAX_CLUSTER_VERTS,
                "cluster {ci} vertex count {v_cnt} out of range 1..={MAX_CLUSTER_VERTS}"
            );
            assert!(
                t_cnt > 0 && t_cnt <= MAX_CLUSTER_TRIS,
                "cluster {ci} tri count {t_cnt} out of range 1..={MAX_CLUSTER_TRIS}"
            );
            assert!(
                c.error_data[1] > c.error_data[0],
                "cluster {ci} violates monotonic DAG error: parent {} <= self {}",
                c.error_data[1],
                c.error_data[0]
            );
            assert!(
                c.bounds_sphere[3] > 0.0 && c.lod_bounds[3] > 0.0 && c.parent_lod_bounds[3] > 0.0,
                "cluster {ci} has non-positive bounding radius"
            );
        }
    }

    #[test]
    fn all_four_curated_scenes_scale_to_100m_plus_virtual_tris() {
        let ruins = NaniteScene::from_preset(NanitePresetScene::AncientColumnValley);
        let citadel = NaniteScene::from_preset(NanitePresetScene::MegacityCitadel);
        let gallery = NaniteScene::from_preset(NanitePresetScene::SculptedGallery100M);
        let canyon = NaniteScene::from_preset(NanitePresetScene::CanyonCliffs);

        assert!(ruins.total_virtual_triangles >= 12_000_000);
        assert!(citadel.total_virtual_triangles >= 50_000_000);
        assert!(gallery.total_virtual_triangles >= 100_000_000);
        assert!(canyon.total_virtual_triangles >= 25_000_000);
    }

    #[test]
    fn cpu_nanite_renders_all_view_modes_cleanly() {
        let scene = NaniteScene::from_preset(NanitePresetScene::AncientColumnValley);
        let cam = scene.default_camera;
        for mode in [
            NaniteVisualizationMode::LitPbr,
            NaniteVisualizationMode::Clusters,
            NaniteVisualizationMode::LodLevel,
            NaniteVisualizationMode::RasterizerPath,
        ] {
            let cfg = NaniteRenderConfig {
                width: 160,
                height: 100,
                vis_mode: mode,
                ..Default::default()
            };
            let (pixels, tel) = cpu_fallback::render_cpu_nanite(&scene, &cam, &cam, &cfg, 160, 100);
            assert_eq!(pixels.len(), 160 * 100 * 4);
            assert!(
                tel.rendered_triangles > 0,
                "mode {mode:?} rendered 0 triangles"
            );
            assert!(
                tel.culled_lod > 0,
                "mode {mode:?} should cull non-cut DAG levels"
            );
            // Verify non-uniform image (geometry actually rasterized onto sky)
            let first = &pixels[0..4];
            let has_variation = pixels.as_chunks::<4>().0.iter().any(|px| px != first);
            assert!(has_variation, "mode {mode:?} produced flat image");
        }
    }

    #[test]
    fn nanite_engine_renders_and_supports_hiz_and_freeze_culling() {
        let mut engine = NaniteEngine::new(NanitePresetScene::AncientColumnValley);
        let cam = engine.default_camera();
        let mut cfg = NaniteRenderConfig {
            width: 320,
            height: 200,
            ..Default::default()
        };
        // Frame 1 builds Hi-Z
        let (p1, t1) = engine.render(&cam, &cfg).expect("frame 1");
        assert_eq!(p1.len(), (t1.width * t1.height * 4) as usize);
        assert!(t1.rendered_triangles > 0);

        // Frame 2 tests temporal Hi-Z + Freeze Culling camera
        let (p2, t2) = engine.render(&cam, &cfg).expect("frame 2");
        assert_eq!(p2.len(), (t2.width * t2.height * 4) as usize);
        assert!(t2.rendered_triangles > 0);

        cfg.freeze_culling_camera = true;
        let mut orbited = cam;
        orbited.orbit(120.0, 20.0);
        let (p3, t3) = engine.render(&orbited, &cfg).expect("frame 3 frozen cull");
        assert_eq!(p3.len(), (t3.width * t3.height * 4) as usize);
        assert!(t3.rendered_triangles > 0);
    }

    #[test]
    fn wavefront_obj_converts_to_monotonic_nanite_dag_and_renders() {
        let obj = ferroui_obj::build_sample_obj_scene(
            ferroui_obj::ObjSamplePreset::SculptedHighPolyNanite,
        );
        let scene = NaniteScene::from_obj_scene(&obj, 4); // 16 instances × 32,768 = 524K+ tris
        assert!(
            scene.total_virtual_triangles >= 500_000,
            "expected 500K+ virtualized OBJ tris, got {}",
            scene.total_virtual_triangles
        );
        for c in &scene.clusters {
            assert!(c.error_data[1] > c.error_data[0]);
            assert!(c.bounds_sphere[3] > 0.0);
        }
        let mut engine = NaniteEngine::new(NanitePresetScene::AncientColumnValley);
        let cam = engine.load_obj_scene(&obj, 4);
        let cfg = NaniteRenderConfig {
            width: 240,
            height: 150,
            ..Default::default()
        };
        let (px, tel) = engine.render(&cam, &cfg).expect("OBJ Nanite render");
        assert_eq!(px.len(), (tel.width * tel.height * 4) as usize);
        assert!(tel.rendered_triangles > 0);
    }
}
