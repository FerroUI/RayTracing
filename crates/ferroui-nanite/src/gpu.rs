//! Desktop `wgpu 31` GPU-Driven Indirect Nanite Virtualized Geometry Renderer.
//!
//! Executes the entire 10-pass Nanite pipeline inside a **single `CommandEncoder` submission**:
//! 1. `cs_reset_counters` — resets GPU atomic telemetry + indirect dispatch args
//! 2. `cs_cull_instances` — 6-plane frustum + temporal Hi-Z instance culling
//! 3. `cs_cull_clusters` (`dispatch_workgroups_indirect`) — monotonic DAG LOD cut, frustum, normal-cone & Hi-Z culling + SW/HW queue split
//! 4. `cs_clear_targets` — clears Reverse-Z depth, Visibility Buffer & overdraw counters
//! 5. `cs_sw_rasterize_depth` (`dispatch_workgroups_indirect`) — 128-thread cooperative shared-vertex micropolygon depth pass
//! 6. `cs_hw_rasterize_depth` (`dispatch_workgroups_indirect`) — 128-thread workgroup-cooperative large-triangle depth pass
//! 7. `cs_sw_rasterize_vis` (`dispatch_workgroups_indirect`) — exact-depth-match Visibility Buffer ID pass (SW)
//! 8. `cs_hw_rasterize_vis` (`dispatch_workgroups_indirect`) — exact-depth-match Visibility Buffer ID pass (HW)
//! 9. `cs_build_hiz` (mip chain via dynamic uniform offsets) — Reverse-Z conservative min-depth Hi-Z pyramid
//! 10. `cs_shade_visbuffer` — 1-invocation-per-pixel deferred PBR + SSAO + contact shadows + 9 Nanite debug views!

use crate::scenes::NaniteScene;
use crate::shaders::{NANITE_CULL_WGSL, NANITE_HIZ_WGSL, NANITE_RASTER_WGSL, NANITE_SHADE_WGSL};
use crate::types::{
    DispatchIndirectArgs, MAX_INSTANCES, MAX_VISIBLE_CLUSTERS, NaniteFrameUniforms,
    NaniteGpuCounters, NaniteVisibleCluster,
};
use bytemuck::{Pod, Zeroable};
use progpu::wgpu;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct HizParams {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    src_offset: u32,
    dst_offset: u32,
    is_mip0: u32,
    pad: u32,
}

const HIZ_PARAMS_STRIDE: u64 = 256;
const MAX_HIZ_MIPS: usize = 14;

struct SceneGpuBuffers {
    instances_buf: wgpu::Buffer,
    clusters_buf: wgpu::Buffer,
    vertices_buf: wgpu::Buffer,
    indices_buf: wgpu::Buffer,
    instance_count: u32,
}

struct TargetGpuResources {
    width: u32,
    height: u32,
    padded_row: u32,
    hiz_w: u32,
    hiz_h: u32,
    hiz_mips: u32,
    hiz_mip_dims: Vec<(u32, u32)>,
    depth_buf: wgpu::Buffer,
    vis_buf: wgpu::Buffer,
    overdraw_buf: wgpu::Buffer,
    hiz_buf: wgpu::Buffer,
    output_tex: wgpu::Texture,
    output_view: wgpu::TextureView,
    staging_rgba: wgpu::Buffer,
}

/// Persistent GPU device, pipelines, scene buffers, and render targets for Native `wgpu 31` Nanite.
pub struct NativeNaniteGpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub adapter_name: String,
    pub backend_label: String,

    // Bind group layouts
    bgl_cull: wgpu::BindGroupLayout,
    bgl_raster: wgpu::BindGroupLayout,
    bgl_hiz: wgpu::BindGroupLayout,
    bgl_shade: wgpu::BindGroupLayout,

    // Compute pipelines
    pipe_reset: wgpu::ComputePipeline,
    pipe_cull_instances: wgpu::ComputePipeline,
    pipe_cull_clusters: wgpu::ComputePipeline,
    pipe_clear: wgpu::ComputePipeline,
    pipe_sw_depth: wgpu::ComputePipeline,
    pipe_sw_vis: wgpu::ComputePipeline,
    pipe_hw_depth: wgpu::ComputePipeline,
    pipe_hw_vis: wgpu::ComputePipeline,
    pipe_hiz: wgpu::ComputePipeline,
    pipe_shade: wgpu::ComputePipeline,

    // Persistent frame-level buffers
    uniform_buf: wgpu::Buffer,
    hiz_params_buf: wgpu::Buffer,
    visible_instances_buf: wgpu::Buffer,
    visible_clusters_buf: wgpu::Buffer,
    counters_buf: wgpu::Buffer,
    indirect_args_buf: wgpu::Buffer,
    cull_indirect_buf: wgpu::Buffer,
    staging_counters: wgpu::Buffer,

    // Scene & screen-dependent resources + cached bind groups
    scene_gpu: Option<SceneGpuBuffers>,
    target: Option<TargetGpuResources>,
    bg_cull: Option<wgpu::BindGroup>,
    bg_raster: Option<wgpu::BindGroup>,
    bg_hiz: Option<wgpu::BindGroup>,
    bg_shade: Option<wgpu::BindGroup>,
    pub has_valid_hiz: bool,
}

fn bgl_buf(binding: u32, ty: wgpu::BufferBindingType, dynamic: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        },
        count: None,
    }
}

fn create_storage_init(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    bytes: &[u8],
) -> wgpu::Buffer {
    let size = (bytes.len().max(16) as u64).div_ceil(16) * 16;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !bytes.is_empty() {
        queue.write_buffer(&buf, 0, bytes);
    }
    buf
}

impl NativeNaniteGpu {
    pub fn try_new() -> Option<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .ok()?;

        let info = adapter.get_info();
        let adapter_name = info.name.clone();
        let backend_label = format!("GPU Nanite Indirect ({:?} · {})", info.backend, info.name);

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("FerroUI Nanite GPU"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            ..Default::default()
        }))
        .ok()?;

        // Bind Group Layouts (each pass strictly <= 8 storage buffers for 100% WebGPU parity!)
        let bgl_cull = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Nanite Cull BGL"),
            entries: &[
                bgl_buf(0, wgpu::BufferBindingType::Uniform, false),
                bgl_buf(
                    1,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    false,
                ),
                bgl_buf(
                    2,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    false,
                ),
                bgl_buf(
                    3,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    false,
                ),
                bgl_buf(
                    4,
                    wgpu::BufferBindingType::Storage { read_only: false },
                    false,
                ),
                bgl_buf(
                    5,
                    wgpu::BufferBindingType::Storage { read_only: false },
                    false,
                ),
                bgl_buf(
                    6,
                    wgpu::BufferBindingType::Storage { read_only: false },
                    false,
                ),
                bgl_buf(
                    7,
                    wgpu::BufferBindingType::Storage { read_only: false },
                    false,
                ),
            ],
        });

        let bgl_raster = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Nanite Raster BGL"),
            entries: &[
                bgl_buf(0, wgpu::BufferBindingType::Uniform, false),
                bgl_buf(
                    1,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    false,
                ),
                bgl_buf(
                    2,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    false,
                ),
                bgl_buf(
                    3,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    false,
                ),
                bgl_buf(
                    4,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    false,
                ),
                bgl_buf(
                    5,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    false,
                ),
                bgl_buf(
                    6,
                    wgpu::BufferBindingType::Storage { read_only: false },
                    false,
                ),
                bgl_buf(
                    7,
                    wgpu::BufferBindingType::Storage { read_only: false },
                    false,
                ),
                bgl_buf(
                    8,
                    wgpu::BufferBindingType::Storage { read_only: false },
                    false,
                ),
            ],
        });

        let bgl_hiz = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Nanite HiZ BGL"),
            entries: &[
                bgl_buf(0, wgpu::BufferBindingType::Uniform, true),
                bgl_buf(
                    1,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    false,
                ),
                bgl_buf(
                    2,
                    wgpu::BufferBindingType::Storage { read_only: false },
                    false,
                ),
            ],
        });

        let bgl_shade = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Nanite Shade BGL"),
            entries: &[
                bgl_buf(0, wgpu::BufferBindingType::Uniform, false),
                bgl_buf(
                    1,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    false,
                ),
                bgl_buf(
                    2,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    false,
                ),
                bgl_buf(
                    3,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    false,
                ),
                bgl_buf(
                    4,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    false,
                ),
                bgl_buf(
                    5,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    false,
                ),
                bgl_buf(
                    6,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    false,
                ),
                bgl_buf(
                    7,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    false,
                ),
                bgl_buf(
                    8,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    false,
                ),
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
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

        // Compile 4 WGSL shader modules
        let compile_wgsl = |label: &str, src: &str| {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            if let Some(err) = pollster::block_on(scope.pop()) {
                let info = pollster::block_on(module.get_compilation_info());
                for m in &info.messages {
                    eprintln!("[{label}] {:?}: {}", m.message_type, m.message);
                }
                panic!("Shader '{label}' failed: {err}");
            }
            module
        };
        let mod_cull = compile_wgsl("Nanite Cull WGSL", NANITE_CULL_WGSL);
        let mod_raster = compile_wgsl("Nanite Raster WGSL", NANITE_RASTER_WGSL);
        let mod_hiz = compile_wgsl("Nanite HiZ WGSL", NANITE_HIZ_WGSL);
        let mod_shade = compile_wgsl("Nanite Shade WGSL", NANITE_SHADE_WGSL);

        let make_pl = |label: &str, bgl: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            })
        };
        let make_pipe =
            |label: &str, pl: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, entry: &str| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(pl),
                    module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                })
            };

        let pl_cull = make_pl("Nanite Cull PL", &bgl_cull);
        let pl_raster = make_pl("Nanite Raster PL", &bgl_raster);
        let pl_hiz = make_pl("Nanite HiZ PL", &bgl_hiz);
        let pl_shade = make_pl("Nanite Shade PL", &bgl_shade);

        let pipe_reset = make_pipe("Nanite Reset", &pl_cull, &mod_cull, "cs_reset_counters");
        let pipe_cull_instances = make_pipe(
            "Nanite Cull Instances",
            &pl_cull,
            &mod_cull,
            "cs_cull_instances",
        );
        let pipe_cull_clusters = make_pipe(
            "Nanite Cull Clusters",
            &pl_cull,
            &mod_cull,
            "cs_cull_clusters",
        );
        let pipe_clear = make_pipe("Nanite Clear", &pl_raster, &mod_raster, "cs_clear_targets");
        let pipe_sw_depth = make_pipe(
            "Nanite SW Depth",
            &pl_raster,
            &mod_raster,
            "cs_sw_rasterize_depth",
        );
        let pipe_sw_vis = make_pipe(
            "Nanite SW Vis",
            &pl_raster,
            &mod_raster,
            "cs_sw_rasterize_vis",
        );
        let pipe_hw_depth = make_pipe(
            "Nanite HW Depth",
            &pl_raster,
            &mod_raster,
            "cs_hw_rasterize_depth",
        );
        let pipe_hw_vis = make_pipe(
            "Nanite HW Vis",
            &pl_raster,
            &mod_raster,
            "cs_hw_rasterize_vis",
        );
        let pipe_hiz = make_pipe("Nanite Build HiZ", &pl_hiz, &mod_hiz, "cs_build_hiz");
        let pipe_shade = make_pipe(
            "Nanite Shade VisBuffer",
            &pl_shade,
            &mod_shade,
            "cs_shade_visbuffer",
        );

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite Frame Uniforms"),
            size: std::mem::size_of::<NaniteFrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let hiz_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite HiZ Dynamic Uniforms"),
            size: HIZ_PARAMS_STRIDE * MAX_HIZ_MIPS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let visible_instances_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite Visible Instances"),
            size: (MAX_INSTANCES as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let visible_clusters_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite Visible Clusters"),
            size: (MAX_VISIBLE_CLUSTERS as u64)
                * std::mem::size_of::<NaniteVisibleCluster>() as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let counters_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite GPU Counters"),
            size: std::mem::size_of::<NaniteGpuCounters>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let indirect_args_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite Indirect Dispatch Args"),
            size: (std::mem::size_of::<DispatchIndirectArgs>() * 3) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cull_indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite Cluster Cull Indirect Args"),
            size: std::mem::size_of::<DispatchIndirectArgs>() as u64,
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_counters = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite Counters Staging"),
            size: std::mem::size_of::<NaniteGpuCounters>() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Some(Self {
            device,
            queue,
            adapter_name,
            backend_label,
            bgl_cull,
            bgl_raster,
            bgl_hiz,
            bgl_shade,
            pipe_reset,
            pipe_cull_instances,
            pipe_cull_clusters,
            pipe_clear,
            pipe_sw_depth,
            pipe_sw_vis,
            pipe_hw_depth,
            pipe_hw_vis,
            pipe_hiz,
            pipe_shade,
            uniform_buf,
            hiz_params_buf,
            visible_instances_buf,
            visible_clusters_buf,
            counters_buf,
            indirect_args_buf,
            cull_indirect_buf,
            staging_counters,
            scene_gpu: None,
            target: None,
            bg_cull: None,
            bg_raster: None,
            bg_hiz: None,
            bg_shade: None,
            has_valid_hiz: false,
        })
    }

    pub fn upload_scene(&mut self, scene: &NaniteScene) {
        let instances_buf = create_storage_init(
            &self.device,
            &self.queue,
            "Nanite Instances",
            bytemuck::cast_slice(&scene.instances),
        );
        let clusters_buf = create_storage_init(
            &self.device,
            &self.queue,
            "Nanite Clusters",
            bytemuck::cast_slice(&scene.clusters),
        );
        let vertices_buf = create_storage_init(
            &self.device,
            &self.queue,
            "Nanite Vertices",
            bytemuck::cast_slice(&scene.vertices),
        );
        let indices_buf = create_storage_init(
            &self.device,
            &self.queue,
            "Nanite Packed Indices",
            bytemuck::cast_slice(&scene.packed_indices),
        );
        self.scene_gpu = Some(SceneGpuBuffers {
            instances_buf,
            clusters_buf,
            vertices_buf,
            indices_buf,
            instance_count: scene.instances.len() as u32,
        });
        self.has_valid_hiz = false;
        self.rebuild_bind_groups();
    }

    pub fn hiz_dimensions(&self) -> (u32, u32, u32) {
        self.target
            .as_ref()
            .map(|t| (t.hiz_w, t.hiz_h, t.hiz_mips))
            .unwrap_or((0, 0, 0))
    }

    pub fn ensure_target(&mut self, width: u32, height: u32) {
        if let Some(t) = self.target.as_ref()
            && t.width == width
            && t.height == height
        {
            return;
        }

        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = (width * 4).div_ceil(align) * align;
        let px_bytes = (width as u64) * (height as u64) * 4;

        let depth_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite Depth Buffer"),
            size: px_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let vis_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite Visibility Buffer"),
            size: px_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let overdraw_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite Overdraw Buffer"),
            size: px_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // Compute Hi-Z mip pyramid dimensions & offsets (starts at half resolution)
        let hiz_w = (width / 2).max(1);
        let hiz_h = (height / 2).max(1);
        let mut hiz_mip_dims = Vec::new();
        let mut mw = hiz_w;
        let mut mh = hiz_h;
        let mut total_hiz_texels = 0u64;
        let mut hiz_params_blob = vec![0u8; (HIZ_PARAMS_STRIDE as usize) * MAX_HIZ_MIPS];

        let mut prev_w = width;
        let mut prev_h = height;
        let mut prev_off = 0u32;
        for mip in 0..MAX_HIZ_MIPS {
            let dst_off = total_hiz_texels as u32;
            let params = HizParams {
                src_w: prev_w,
                src_h: prev_h,
                dst_w: mw,
                dst_h: mh,
                src_offset: prev_off,
                dst_offset: dst_off,
                is_mip0: u32::from(mip == 0),
                pad: 0,
            };
            let p_bytes = bytemuck::bytes_of(&params);
            let slot_off = mip * (HIZ_PARAMS_STRIDE as usize);
            hiz_params_blob[slot_off..slot_off + p_bytes.len()].copy_from_slice(p_bytes);

            hiz_mip_dims.push((mw, mh));
            total_hiz_texels += (mw as u64) * (mh as u64);
            prev_w = mw;
            prev_h = mh;
            prev_off = dst_off;
            if mw == 1 && mh == 1 {
                break;
            }
            mw = (mw >> 1).max(1);
            mh = (mh >> 1).max(1);
        }
        let hiz_mips = hiz_mip_dims.len() as u32;
        self.queue
            .write_buffer(&self.hiz_params_buf, 0, &hiz_params_blob);

        let hiz_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite HiZ Pyramid Buffer"),
            size: (total_hiz_texels.max(16)) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let output_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Nanite Output RGBA"),
            size: wgpu::Extent3d {
                width,
                height,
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
        let output_view = output_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let staging_rgba = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite Output Staging"),
            size: (padded_row as u64) * (height as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        self.target = Some(TargetGpuResources {
            width,
            height,
            padded_row,
            hiz_w,
            hiz_h,
            hiz_mips,
            hiz_mip_dims,
            depth_buf,
            vis_buf,
            overdraw_buf,
            hiz_buf,
            output_tex,
            output_view,
            staging_rgba,
        });
        self.has_valid_hiz = false;
        self.rebuild_bind_groups();
    }

    fn rebuild_bind_groups(&mut self) {
        let (Some(scene), Some(target)) = (self.scene_gpu.as_ref(), self.target.as_ref()) else {
            return;
        };

        self.bg_cull = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Nanite Cull BG"),
            layout: &self.bgl_cull,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene.instances_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scene.clusters_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: target.hiz_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.visible_instances_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.visible_clusters_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.counters_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: self.indirect_args_buf.as_entire_binding(),
                },
            ],
        }));

        self.bg_raster = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Nanite Raster BG"),
            layout: &self.bgl_raster,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene.instances_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scene.clusters_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: scene.vertices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: scene.indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.visible_clusters_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: target.depth_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: target.vis_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: target.overdraw_buf.as_entire_binding(),
                },
            ],
        }));

        self.bg_hiz =
            Some(
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Nanite HiZ BG"),
                    layout: &self.bgl_hiz,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &self.hiz_params_buf,
                                offset: 0,
                                size: std::num::NonZeroU64::new(
                                    std::mem::size_of::<HizParams>() as u64
                                ),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: target.depth_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: target.hiz_buf.as_entire_binding(),
                        },
                    ],
                }),
            );

        self.bg_shade = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Nanite Shade BG"),
            layout: &self.bgl_shade,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene.instances_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scene.clusters_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: scene.vertices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: scene.indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.visible_clusters_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: target.depth_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: target.vis_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: target.overdraw_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&target.output_view),
                },
            ],
        }));
    }

    /// Execute the full 10-pass GPU-driven Nanite frame in ONE submission and write RGBA directly into `out`.
    pub fn render_frame_into(
        &mut self,
        uniforms: &NaniteFrameUniforms,
        out: &mut Vec<u8>,
    ) -> Result<NaniteGpuCounters, String> {
        let instance_count = self
            .scene_gpu
            .as_ref()
            .ok_or_else(|| "Nanite scene not uploaded".to_owned())?
            .instance_count;
        let bg_cull = self
            .bg_cull
            .as_ref()
            .ok_or_else(|| "Nanite cull bind group missing".to_owned())?;
        let bg_raster = self
            .bg_raster
            .as_ref()
            .ok_or_else(|| "Nanite raster bind group missing".to_owned())?;
        let bg_hiz = self
            .bg_hiz
            .as_ref()
            .ok_or_else(|| "Nanite HiZ bind group missing".to_owned())?;
        let bg_shade = self
            .bg_shade
            .as_ref()
            .ok_or_else(|| "Nanite shade bind group missing".to_owned())?;
        let target = self
            .target
            .as_mut()
            .ok_or_else(|| "Nanite target missing".to_owned())?;

        let w = target.width;
        let h = target.height;
        self.queue
            .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniforms));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Nanite GPU Frame Encoder"),
            });

        // Pass 1A: Reset + Instance Frustum/Hi-Z Cull
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Nanite Pass 1A: Instance Culling"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, bg_cull, &[]);

            pass.set_pipeline(&self.pipe_reset);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&self.pipe_cull_instances);
            pass.dispatch_workgroups(instance_count.div_ceil(64).max(1), 1, 1);
        }

        // Copy visible-instance indirect dispatch args to dedicated INDIRECT-only buffer
        // (WebGPU disallows STORAGE_READ_WRITE + INDIRECT on the same buffer in one dispatch!)
        encoder.copy_buffer_to_buffer(&self.indirect_args_buf, 32, &self.cull_indirect_buf, 0, 16);

        // Pass 1B: Indirect Cluster DAG LOD Cut + Frustum/Cone/Hi-Z Cull + SW/HW Queue Split
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Nanite Pass 1B: Indirect Cluster DAG Cut"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, bg_cull, &[]);
            pass.set_pipeline(&self.pipe_cull_clusters);
            pass.dispatch_workgroups_indirect(&self.cull_indirect_buf, 0);
        }

        // Pass 2: Clear Depth/Vis + Indirect SW/HW Depth + Indirect SW/HW Visibility Buffer
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Nanite Pass 2: SW+HW Visibility Raster"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, bg_raster, &[]);

            pass.set_pipeline(&self.pipe_clear);
            pass.dispatch_workgroups((w * h).div_ceil(64), 1, 1);

            // Reverse-Z Depth Pre-Pass (SW micropolygons + HW cooperative large tris)
            pass.set_pipeline(&self.pipe_sw_depth);
            pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 0);

            pass.set_pipeline(&self.pipe_hw_depth);
            pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 16);

            // Deterministic Exact-Depth-Match Visibility Buffer Pass (zero 64-bit atomics!)
            pass.set_pipeline(&self.pipe_sw_vis);
            pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 0);

            pass.set_pipeline(&self.pipe_hw_vis);
            pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 16);
        }

        // Pass 3: Build Conservative Min-Depth Reverse-Z Hi-Z Pyramid for next frame's occlusion culling
        for (mip, &(mw, mh)) in target.hiz_mip_dims.iter().enumerate() {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Nanite Pass 3: Build Hi-Z Mip"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_hiz);
            pass.set_bind_group(0, bg_hiz, &[(mip as u32) * (HIZ_PARAMS_STRIDE as u32)]);
            pass.dispatch_workgroups(mw.div_ceil(8), mh.div_ceil(8), 1);
        }

        // Pass 4: Deferred Visibility Buffer Shading (1 invocation per pixel!)
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Nanite Pass 4: Deferred VisBuffer Shade"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_shade);
            pass.set_bind_group(0, bg_shade, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }

        // Copy RGBA output + 64-byte atomic counters to persistent staging buffers
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target.output_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &target.staging_rgba,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(target.padded_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        encoder.copy_buffer_to_buffer(
            &self.counters_buf,
            0,
            &self.staging_counters,
            0,
            std::mem::size_of::<NaniteGpuCounters>() as u64,
        );

        self.queue.submit([encoder.finish()]);

        // Map both staging buffers in a single device poll!
        let rgba_slice = target.staging_rgba.slice(..);
        let cnt_slice = self.staging_counters.slice(..);
        let (tx_r, rx_r) = std::sync::mpsc::channel();
        let (tx_c, rx_c) = std::sync::mpsc::channel();
        rgba_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx_r.send(r);
        });
        cnt_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx_c.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        rx_r.recv()
            .map_err(|_| "nanite rgba channel closed".to_owned())?
            .map_err(|e| format!("nanite rgba map failed: {e:?}"))?;
        rx_c.recv()
            .map_err(|_| "nanite counters channel closed".to_owned())?
            .map_err(|e| format!("nanite counters map failed: {e:?}"))?;

        let counters = {
            let data = cnt_slice
                .get_mapped_range()
                .map_err(|e| format!("nanite counters mapped range failed: {e:?}"))?;
            *bytemuck::from_bytes::<NaniteGpuCounters>(&data)
        };
        self.staging_counters.unmap();

        {
            let data = rgba_slice
                .get_mapped_range()
                .map_err(|e| format!("nanite rgba mapped range failed: {e:?}"))?;
            let row_bytes = (w * 4) as usize;
            let stride = target.padded_row as usize;
            out.resize(row_bytes * (h as usize), 0);
            if stride == row_bytes {
                out.copy_from_slice(&data[..row_bytes * (h as usize)]);
            } else {
                for y in 0..(h as usize) {
                    let src = &data[y * stride..y * stride + row_bytes];
                    let dst = &mut out[y * row_bytes..(y + 1) * row_bytes];
                    dst.copy_from_slice(src);
                }
            }
        }
        target.staging_rgba.unmap();
        self.has_valid_hiz = true;

        Ok(counters)
    }

    /// Execute one GPU frame into a newly allocated buffer (convenience wrapper).
    pub fn render_frame(
        &mut self,
        uniforms: &NaniteFrameUniforms,
    ) -> Result<(Vec<u8>, NaniteGpuCounters), String> {
        let mut out = Vec::new();
        let counters = self.render_frame_into(uniforms, &mut out)?;
        Ok((out, counters))
    }
}
