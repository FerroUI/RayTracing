//! Hardware `wgpu 31` PBR Rasterizer + Pure-Rust Software Fallback for Wavefront OBJ/MTL Scenes.
//!
//! Renders every Wavefront OBJ & MTL feature directly on GPU hardware pipelines:
//! - 4× MSAA Reverse-Z (`Depth32Float`, `Greater`) hardware triangle rasterization
//! - Opaque pass + alpha-blended transparent/glass pass (`d < 1.0`, `illum 4/6/7/9`)
//! - Real `wgpu::Texture` + `Sampler` bindings per material (`map_Kd`, `norm`/`map_Bump`, `map_Ke`)
//! - Full `-o` offset & `-s` scale UV transforms, `-bm` bump multiplier, clearcoat `Pc`/`Pcr`, sheen `Ps`
//! - `LineList` overlay pipeline rendering Wavefront `l` polylines, tessellated `curv` curves,
//!   `p` 3D point markers, and optional wireframe overlay!

use crate::types::{
    MtlMaterial, ObjCamera, ObjOverlayVertex, ObjRenderConfig, ObjRenderMode, ObjRenderTelemetry,
    ObjScene, ObjTexture, ObjVertex, dot3, normalize3, sub3,
};
use bytemuck::{Pod, Zeroable};
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct FrameUniforms {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun_dir_mode: [f32; 4],
    viewport_time: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct MaterialUniforms {
    albedo_dissolve: [f32; 4],
    specular_shininess: [f32; 4],
    emissive_ior: [f32; 4],
    tf_illum: [f32; 4],
    pbr_params: [f32; 4],
    extra_params: [f32; 4],
    uv_kd_os: [f32; 4],
    uv_bump_os: [f32; 4],
}

fn material_to_uniforms(mat: &MtlMaterial) -> MaterialUniforms {
    let mut flags = 0u32;
    let mut uv_kd_os = [0.0_f32, 0.0, 1.0, 1.0];
    if let Some(m) = mat.map_kd.as_ref()
        && m.texture_index.is_some()
    {
        flags |= 1;
        uv_kd_os = [m.offset[0], m.offset[1], m.scale[0], m.scale[1]];
    }
    let bump_map = mat.map_norm.as_ref().or(mat.map_bump.as_ref());
    let mut uv_bump_os = [0.0_f32, 0.0, 1.0, 1.0];
    let mut bump_mult = 1.0_f32;
    let is_norm = u32::from(mat.map_norm.is_some());
    if let Some(m) = bump_map
        && m.texture_index.is_some()
    {
        flags |= 2;
        uv_bump_os = [m.offset[0], m.offset[1], m.scale[0], m.scale[1]];
        bump_mult = m.bump_multiplier;
    }
    if let Some(m) = mat.map_ke.as_ref()
        && m.texture_index.is_some()
    {
        flags |= 4;
    }

    MaterialUniforms {
        albedo_dissolve: [mat.diffuse[0], mat.diffuse[1], mat.diffuse[2], mat.dissolve],
        specular_shininess: [
            mat.specular[0],
            mat.specular[1],
            mat.specular[2],
            mat.shininess,
        ],
        emissive_ior: [mat.emissive[0], mat.emissive[1], mat.emissive[2], mat.ior],
        tf_illum: [
            mat.transmission_filter[0],
            mat.transmission_filter[1],
            mat.transmission_filter[2],
            mat.illum as f32,
        ],
        pbr_params: [
            mat.effective_roughness(),
            mat.effective_metallic(),
            mat.clearcoat_thickness,
            mat.clearcoat_roughness,
        ],
        extra_params: [mat.sheen, bump_mult, flags as f32, is_norm as f32],
        uv_kd_os,
        uv_bump_os,
    }
}

#[cfg(not(target_os = "emscripten"))]
mod native_gpu {
    use super::*;
    use progpu::wgpu;

    const OBJ_WGPU_SHADER: &str = include_str!("wgpu_shader.wgsl");

    struct GpuSubMesh {
        vbuf: wgpu::Buffer,
        ibuf: wgpu::Buffer,
        index_count: u32,
        mat_idx: usize,
        transparent: bool,
    }

    struct GpuMaterial {
        _ubuf: wgpu::Buffer,
        bg: wgpu::BindGroup,
    }

    struct GpuTarget {
        width: u32,
        height: u32,
        padded_row: u32,
        msaa_tex: wgpu::Texture,
        msaa_view: wgpu::TextureView,
        resolve_tex: wgpu::Texture,
        resolve_view: wgpu::TextureView,
        depth_tex: wgpu::Texture,
        depth_view: wgpu::TextureView,
        staging: wgpu::Buffer,
        scratch: Vec<u8>,
    }

    pub struct NativeObjWgpu {
        device: wgpu::Device,
        queue: wgpu::Queue,
        pub backend_label: String,
        bgl_mat: wgpu::BindGroupLayout,
        pipe_opaque: wgpu::RenderPipeline,
        pipe_transparent: wgpu::RenderPipeline,
        pipe_floor: wgpu::RenderPipeline,
        pipe_lines: wgpu::RenderPipeline,
        frame_buf: wgpu::Buffer,
        bg_frame: wgpu::BindGroup,
        sampler: wgpu::Sampler,
        default_white_view: wgpu::TextureView,
        default_normal_view: wgpu::TextureView,
        default_black_view: wgpu::TextureView,
        _default_textures: Vec<wgpu::Texture>,
        scene_textures: Vec<(wgpu::Texture, wgpu::TextureView)>,
        gpu_materials: Vec<GpuMaterial>,
        gpu_submeshes: Vec<GpuSubMesh>,
        curves_buf: Option<(wgpu::Buffer, u32)>,
        points_buf: Option<(wgpu::Buffer, u32)>,
        wire_buf: Option<(wgpu::Buffer, u32)>,
        target: Option<GpuTarget>,
    }

    fn upload_rgba_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        w: u32,
        h: u32,
        rgba: &[u8],
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let w = w.max(1);
        let h = h.max(1);
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    fn create_buffer_with_bytes(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        usage: wgpu::BufferUsages,
        bytes: &[u8],
    ) -> wgpu::Buffer {
        let size = (bytes.len().max(16) as u64).div_ceil(16) * 16;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !bytes.is_empty() {
            queue.write_buffer(&buf, 0, bytes);
        }
        buf
    }

    impl NativeObjWgpu {
        pub fn try_new() -> Option<Self> {
            let instance =
                wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            let adapter =
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    apply_limit_buckets: false,
                }))
                .ok()?;
            let info = adapter.get_info();
            let backend_label = format!("wgpu 31 OBJ PBR ({:?} · {})", info.backend, info.name);

            let (device, queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("FerroUI OBJ wgpu Renderer"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    memory_hints: wgpu::MemoryHints::Performance,
                    trace: wgpu::Trace::Off,
                    ..Default::default()
                }))
                .ok()?;

            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("OBJ PBR WGSL"),
                source: wgpu::ShaderSource::Wgsl(OBJ_WGPU_SHADER.into()),
            });

            let bgl_frame = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("OBJ Frame BGL"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

            let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            };

            let bgl_mat = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("OBJ Material BGL"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    tex_entry(1),
                    tex_entry(2),
                    tex_entry(3),
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

            let pl_mesh = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("OBJ Mesh PL"),
                bind_group_layouts: &[Some(&bgl_frame), Some(&bgl_mat)],
                immediate_size: 0,
            });
            let pl_frame_only = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("OBJ FrameOnly PL"),
                bind_group_layouts: &[Some(&bgl_frame)],
                immediate_size: 0,
            });

            let mesh_vbuf_layout = wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<ObjVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 16,
                        shader_location: 1,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x2,
                        offset: 32,
                        shader_location: 2,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x4,
                        offset: 48,
                        shader_location: 3,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x4,
                        offset: 64,
                        shader_location: 4,
                    },
                ],
            };

            let make_mesh_pipe = |label: &str, transparent: bool| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pl_mesh),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs_mesh"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[Some(mesh_vbuf_layout.clone())],
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        strip_index_format: None,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: None, // Two-sided OBJ support (fragment flips normal cleanly)
                        unclipped_depth: false,
                        polygon_mode: wgpu::PolygonMode::Fill,
                        conservative: false,
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(!transparent),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState {
                        count: 4,
                        mask: !0,
                        alpha_to_coverage_enabled: false,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs_mesh"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba8Unorm,
                            blend: if transparent {
                                Some(wgpu::BlendState::ALPHA_BLENDING)
                            } else {
                                Some(wgpu::BlendState::REPLACE)
                            },
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };

            let pipe_opaque = make_mesh_pipe("OBJ Opaque PBR Pipeline", false);
            let pipe_transparent = make_mesh_pipe("OBJ Glass/Alpha PBR Pipeline", true);

            let pipe_floor = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("OBJ Studio Floor Pipeline"),
                layout: Some(&pl_frame_only),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_floor"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: 4,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_floor"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });

            let overlay_layout = wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<ObjOverlayVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x4,
                        offset: 16,
                        shader_location: 1,
                    },
                ],
            };

            let pipe_lines = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("OBJ Curves/Lines/Wireframe Pipeline"),
                layout: Some(&pl_frame_only),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_overlay"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(overlay_layout)],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::LineList,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: 4,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_overlay"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });

            let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("OBJ Frame Uniforms"),
                size: std::mem::size_of::<FrameUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg_frame = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("OBJ Frame BG"),
                layout: &bgl_frame,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buf.as_entire_binding(),
                }],
            });

            let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("OBJ Linear Repeat Sampler"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                address_mode_w: wgpu::AddressMode::Repeat,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            });

            let (tw, vw) = upload_rgba_texture(
                &device,
                &queue,
                "OBJ Default White",
                1,
                1,
                &[255, 255, 255, 255],
            );
            let (tn, vn) = upload_rgba_texture(
                &device,
                &queue,
                "OBJ Default Normal",
                1,
                1,
                &[128, 128, 255, 255],
            );
            let (tb, vb) =
                upload_rgba_texture(&device, &queue, "OBJ Default Black", 1, 1, &[0, 0, 0, 255]);

            Some(Self {
                device,
                queue,
                backend_label,
                bgl_mat,
                pipe_opaque,
                pipe_transparent,
                pipe_floor,
                pipe_lines,
                frame_buf,
                bg_frame,
                sampler,
                default_white_view: vw,
                default_normal_view: vn,
                default_black_view: vb,
                _default_textures: vec![tw, tn, tb],
                scene_textures: Vec::new(),
                gpu_materials: Vec::new(),
                gpu_submeshes: Vec::new(),
                curves_buf: None,
                points_buf: None,
                wire_buf: None,
                target: None,
            })
        }

        pub fn upload_scene(&mut self, scene: &ObjScene) {
            self.scene_textures.clear();
            for tex in &scene.textures {
                self.scene_textures.push(upload_rgba_texture(
                    &self.device,
                    &self.queue,
                    &tex.name,
                    tex.width,
                    tex.height,
                    &tex.rgba8,
                ));
            }

            self.gpu_materials.clear();
            for mat in &scene.materials {
                let u = material_to_uniforms(mat);
                let ubuf = create_buffer_with_bytes(
                    &self.device,
                    &self.queue,
                    &format!("OBJ Mat {}", mat.name),
                    wgpu::BufferUsages::UNIFORM,
                    bytemuck::bytes_of(&u),
                );
                let kd_view = mat
                    .map_kd
                    .as_ref()
                    .and_then(|m| m.texture_index)
                    .and_then(|i| self.scene_textures.get(i))
                    .map(|(_, v)| v)
                    .unwrap_or(&self.default_white_view);
                let bump_view = mat
                    .map_norm
                    .as_ref()
                    .or(mat.map_bump.as_ref())
                    .and_then(|m| m.texture_index)
                    .and_then(|i| self.scene_textures.get(i))
                    .map(|(_, v)| v)
                    .unwrap_or(&self.default_normal_view);
                let ke_view = mat
                    .map_ke
                    .as_ref()
                    .and_then(|m| m.texture_index)
                    .and_then(|i| self.scene_textures.get(i))
                    .map(|(_, v)| v)
                    .unwrap_or(&self.default_black_view);

                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("OBJ Material BG"),
                    layout: &self.bgl_mat,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: ubuf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(kd_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(bump_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(ke_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                    ],
                });
                self.gpu_materials.push(GpuMaterial { _ubuf: ubuf, bg });
            }

            self.gpu_submeshes.clear();
            let mut wire_verts: Vec<ObjOverlayVertex> = Vec::new();
            const MAX_WIRE_EDGES: usize = 90_000;

            for sm in &scene.submeshes {
                if sm.vertices.is_empty() || sm.indices.is_empty() {
                    continue;
                }
                let mat_idx = sm
                    .material_index
                    .unwrap_or(0)
                    .min(self.gpu_materials.len().saturating_sub(1));
                let transparent = scene
                    .materials
                    .get(mat_idx)
                    .is_some_and(MtlMaterial::is_dielectric_glass);
                let vbuf = create_buffer_with_bytes(
                    &self.device,
                    &self.queue,
                    &format!("OBJ VB {}", sm.name),
                    wgpu::BufferUsages::VERTEX,
                    bytemuck::cast_slice(&sm.vertices),
                );
                let ibuf = create_buffer_with_bytes(
                    &self.device,
                    &self.queue,
                    &format!("OBJ IB {}", sm.name),
                    wgpu::BufferUsages::INDEX,
                    bytemuck::cast_slice(&sm.indices),
                );
                self.gpu_submeshes.push(GpuSubMesh {
                    vbuf,
                    ibuf,
                    index_count: sm.indices.len() as u32,
                    mat_idx,
                    transparent,
                });

                // Build wireframe overlay edges (capped cleanly for huge meshes)
                let wc = [0.76, 0.90, 1.0, 0.72];
                for tri in sm.indices.as_chunks::<3>().0 {
                    if wire_verts.len() / 2 >= MAX_WIRE_EDGES {
                        break;
                    }
                    let p0 = sm.vertices[tri[0] as usize].position;
                    let p1 = sm.vertices[tri[1] as usize].position;
                    let p2 = sm.vertices[tri[2] as usize].position;
                    for &(a, b) in &[(p0, p1), (p1, p2), (p2, p0)] {
                        wire_verts.push(ObjOverlayVertex {
                            position: a,
                            pad0: 0.0,
                            color: wc,
                        });
                        wire_verts.push(ObjOverlayVertex {
                            position: b,
                            pad0: 0.0,
                            color: wc,
                        });
                    }
                }
            }

            self.wire_buf = if wire_verts.is_empty() {
                None
            } else {
                let buf = create_buffer_with_bytes(
                    &self.device,
                    &self.queue,
                    "OBJ Wireframe Lines",
                    wgpu::BufferUsages::VERTEX,
                    bytemuck::cast_slice(&wire_verts),
                );
                Some((buf, wire_verts.len() as u32))
            };

            // Upload Wavefront `l` polylines & tessellated `curv` free-form curves
            let mut curve_verts: Vec<ObjOverlayVertex> = Vec::new();
            for pl in &scene.polylines {
                for seg in pl.points.windows(2) {
                    curve_verts.push(ObjOverlayVertex {
                        position: seg[0],
                        pad0: 0.0,
                        color: pl.color,
                    });
                    curve_verts.push(ObjOverlayVertex {
                        position: seg[1],
                        pad0: 0.0,
                        color: pl.color,
                    });
                }
            }
            self.curves_buf = if curve_verts.is_empty() {
                None
            } else {
                let buf = create_buffer_with_bytes(
                    &self.device,
                    &self.queue,
                    "OBJ Polylines & FreeForm Curves",
                    wgpu::BufferUsages::VERTEX,
                    bytemuck::cast_slice(&curve_verts),
                );
                Some((buf, curve_verts.len() as u32))
            };

            // Upload Wavefront `p` point clouds as crisp 3D crosshair markers
            let mut pt_verts: Vec<ObjOverlayVertex> = Vec::new();
            let rad = (scene.bounding_radius() * 0.016).clamp(0.018, 0.08);
            for pc in &scene.points {
                for (i, &p) in pc.points.iter().enumerate() {
                    let col = pc.colors.get(i).copied().unwrap_or([1.0, 0.85, 0.3, 1.0]);
                    for axis in [[rad, 0.0, 0.0], [0.0, rad, 0.0], [0.0, 0.0, rad]] {
                        pt_verts.push(ObjOverlayVertex {
                            position: [p[0] - axis[0], p[1] - axis[1], p[2] - axis[2]],
                            pad0: 0.0,
                            color: col,
                        });
                        pt_verts.push(ObjOverlayVertex {
                            position: [p[0] + axis[0], p[1] + axis[1], p[2] + axis[2]],
                            pad0: 0.0,
                            color: col,
                        });
                    }
                }
            }
            self.points_buf = if pt_verts.is_empty() {
                None
            } else {
                let buf = create_buffer_with_bytes(
                    &self.device,
                    &self.queue,
                    "OBJ Point Cloud Markers",
                    wgpu::BufferUsages::VERTEX,
                    bytemuck::cast_slice(&pt_verts),
                );
                Some((buf, pt_verts.len() as u32))
            };
        }

        fn ensure_target(&mut self, width: u32, height: u32) {
            if let Some(t) = self.target.as_ref()
                && t.width == width
                && t.height == height
            {
                return;
            }
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_row = (width * 4).div_ceil(align) * align;

            let msaa_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("OBJ 4x MSAA Color"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 4,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let msaa_view = msaa_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let resolve_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("OBJ Resolved RGBA8"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let resolve_view = resolve_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("OBJ 4x MSAA Reverse-Z Depth"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 4,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("OBJ Staging Readback"),
                size: (padded_row as u64) * (height as u64),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            self.target = Some(GpuTarget {
                width,
                height,
                padded_row,
                msaa_tex,
                msaa_view,
                resolve_tex,
                resolve_view,
                depth_tex,
                depth_view,
                staging,
                scratch: vec![0u8; (width as usize) * (height as usize) * 4],
            });
        }

        pub fn render(
            &mut self,
            camera: &ObjCamera,
            config: &ObjRenderConfig,
            w: u32,
            h: u32,
        ) -> Result<Vec<u8>, String> {
            self.ensure_target(w, h);
            let aspect = w as f32 / h as f32;
            let eye = camera.eye_position();
            let elev = config.sun_elevation_deg.to_radians();
            let azim = config.sun_azimuth_deg.to_radians();
            let sun = normalize3([
                elev.cos() * azim.cos(),
                elev.sin().max(0.1),
                elev.cos() * azim.sin(),
            ]);

            let fu = FrameUniforms {
                view_proj: camera.view_proj_reverse_z(aspect),
                camera_pos: [eye[0], eye[1], eye[2], config.exposure.clamp(0.2, 4.0)],
                sun_dir_mode: [sun[0], sun[1], sun[2], config.mode.as_u32() as f32],
                viewport_time: [
                    w as f32,
                    h as f32,
                    u32::from(config.show_studio_floor) as f32,
                    0.0,
                ],
            };
            self.queue
                .write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&fu));

            let target = self.target.as_mut().expect("target");
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("OBJ wgpu Render Encoder"),
                });

            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("OBJ 4x MSAA PBR Pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target.msaa_view,
                        depth_slice: None,
                        resolve_target: Some(&target.resolve_view),
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.11,
                                g: 0.125,
                                b: 0.155,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Discard,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &target.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0), // Reverse-Z far = 0.0!
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });

                pass.set_bind_group(0, &self.bg_frame, &[]);

                // 1. Studio Grid Floor
                if config.show_studio_floor {
                    pass.set_pipeline(&self.pipe_floor);
                    pass.draw(0..6, 0..1);
                }

                // 2. Opaque OBJ Submeshes
                pass.set_pipeline(&self.pipe_opaque);
                for sm in &self.gpu_submeshes {
                    if !sm.transparent {
                        pass.set_bind_group(1, &self.gpu_materials[sm.mat_idx].bg, &[]);
                        pass.set_vertex_buffer(0, sm.vbuf.slice(..));
                        pass.set_index_buffer(sm.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..sm.index_count, 0, 0..1);
                    }
                }

                // 3. Transparent / Refractive Glass OBJ Submeshes
                pass.set_pipeline(&self.pipe_transparent);
                for sm in &self.gpu_submeshes {
                    if sm.transparent {
                        pass.set_bind_group(1, &self.gpu_materials[sm.mat_idx].bg, &[]);
                        pass.set_vertex_buffer(0, sm.vbuf.slice(..));
                        pass.set_index_buffer(sm.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..sm.index_count, 0, 0..1);
                    }
                }

                // 4. Overlay Pass: Wireframe, Wavefront `l` Polylines & `curv`, and `p` Points
                pass.set_pipeline(&self.pipe_lines);
                if config.mode == ObjRenderMode::WireframeOverlay
                    && let Some((buf, count)) = self.wire_buf.as_ref()
                {
                    pass.set_vertex_buffer(0, buf.slice(..));
                    pass.draw(0..*count, 0..1);
                }
                if config.show_curves_and_lines
                    && let Some((buf, count)) = self.curves_buf.as_ref()
                {
                    pass.set_vertex_buffer(0, buf.slice(..));
                    pass.draw(0..*count, 0..1);
                }
                if config.show_points
                    && let Some((buf, count)) = self.points_buf.as_ref()
                {
                    pass.set_vertex_buffer(0, buf.slice(..));
                    pass.draw(0..*count, 0..1);
                }
            }

            let _ = (&target.msaa_tex, &target.depth_tex);
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &target.resolve_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &target.staging,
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
            self.queue.submit([enc.finish()]);

            let slice = target.staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv()
                .map_err(|_| "obj wgpu staging channel closed".to_owned())?
                .map_err(|e| format!("obj wgpu staging map failed: {e:?}"))?;

            {
                let data = slice
                    .get_mapped_range()
                    .map_err(|e| format!("obj wgpu mapped range failed: {e:?}"))?;
                let row_bytes = (w * 4) as usize;
                let stride = target.padded_row as usize;
                if stride == row_bytes {
                    target
                        .scratch
                        .copy_from_slice(&data[..row_bytes * (h as usize)]);
                } else {
                    for y in 0..(h as usize) {
                        let src = &data[y * stride..y * stride + row_bytes];
                        let dst = &mut target.scratch[y * row_bytes..(y + 1) * row_bytes];
                        dst.copy_from_slice(src);
                    }
                }
            }
            target.staging.unmap();
            Ok(target.scratch.clone())
        }
    }
}

/// Cross-platform hardware `wgpu 31` + CPU fallback Wavefront OBJ/MTL renderer.
pub struct ObjWgpuRenderer {
    scene: ObjScene,
    #[cfg(not(target_os = "emscripten"))]
    gpu: Option<native_gpu::NativeObjWgpu>,
    smoothed_ms: f64,
}

impl ObjWgpuRenderer {
    pub fn new(scene: ObjScene) -> Self {
        #[cfg(not(target_os = "emscripten"))]
        let mut gpu = native_gpu::NativeObjWgpu::try_new();
        #[cfg(not(target_os = "emscripten"))]
        if let Some(g) = gpu.as_mut() {
            g.upload_scene(&scene);
        }
        Self {
            scene,
            #[cfg(not(target_os = "emscripten"))]
            gpu,
            smoothed_ms: 0.0,
        }
    }

    pub fn scene(&self) -> &ObjScene {
        &self.scene
    }

    pub fn set_scene(&mut self, scene: ObjScene) {
        self.scene = scene;
        #[cfg(not(target_os = "emscripten"))]
        if let Some(g) = self.gpu.as_mut() {
            g.upload_scene(&self.scene);
        }
    }

    pub fn render(
        &mut self,
        camera: &ObjCamera,
        config: &ObjRenderConfig,
    ) -> Result<(Vec<u8>, ObjRenderTelemetry), String> {
        let w = config.width.clamp(128, 1920);
        let h = config.height.clamp(80, 1200);
        let t0 = Instant::now();

        #[cfg(not(target_os = "emscripten"))]
        if let Some(gpu) = self.gpu.as_mut() {
            let rgba = gpu.render(camera, config, w, h)?;
            let label = gpu.backend_label.clone();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.smoothed_ms = if self.smoothed_ms <= 0.0 {
                ms
            } else {
                self.smoothed_ms * 0.8 + ms * 0.2
            };
            let tel = self.make_telemetry(w, h, ms, label);
            return Ok((rgba, tel));
        }

        // Software rasterizer fallback (used on Browser Emscripten & headless without GPU)
        let cw = w.min(512);
        let ch = h.min(320);
        let rgba = render_obj_cpu_fallback(&self.scene, camera, config, cw, ch);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.smoothed_ms = if self.smoothed_ms <= 0.0 {
            ms
        } else {
            self.smoothed_ms * 0.8 + ms * 0.2
        };
        let tel = self.make_telemetry(cw, ch, ms, "OBJ Software PBR Rasterizer".to_owned());
        Ok((rgba, tel))
    }

    fn make_telemetry(&self, w: u32, h: u32, ms: f64, backend_label: String) -> ObjRenderTelemetry {
        ObjRenderTelemetry {
            width: w,
            height: h,
            triangle_count: self.scene.stats.triangle_count,
            submesh_count: self.scene.submeshes.len(),
            material_count: self.scene.materials.len(),
            texture_count: self.scene.textures.len(),
            polyline_count: self.scene.polylines.len(),
            point_count: self.scene.stats.point_count,
            render_ms: ms,
            smoothed_fps: 1000.0 / self.smoothed_ms.max(0.1),
            backend_label,
        }
    }
}

// =============================================================================
// Portable Pure-Rust Software OBJ PBR Rasterizer (Browser & Headless Fallback)
// =============================================================================

#[inline]
fn mul_mat4_vec4(m: &[[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2] + m[3][0] * v[3],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2] + m[3][1] * v[3],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2] + m[3][2] * v[3],
        m[0][3] * v[0] + m[1][3] * v[1] + m[2][3] * v[2] + m[3][3] * v[3],
    ]
}

#[inline]
fn edge2(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Pure-Rust software OBJ PBR + texture + curves + points rasterizer.
pub fn render_obj_cpu_fallback(
    scene: &ObjScene,
    camera: &ObjCamera,
    config: &ObjRenderConfig,
    w: u32,
    h: u32,
) -> Vec<u8> {
    let w_usize = w as usize;
    let h_usize = h as usize;
    let mut pixels = vec![0u8; w_usize * h_usize * 4];
    for y in 0..h_usize {
        let t = y as f32 / h_usize.max(1) as f32;
        let bg = [
            ((0.09 + 0.05 * t) * 255.0) as u8,
            ((0.105 + 0.05 * t) * 255.0) as u8,
            ((0.135 + 0.05 * t) * 255.0) as u8,
            255,
        ];
        for x in 0..w_usize {
            let o = (y * w_usize + x) * 4;
            pixels[o..o + 4].copy_from_slice(&bg);
        }
    }

    let mut depth = vec![0.0_f32; w_usize * h_usize];
    let vp = camera.view_proj_reverse_z(w as f32 / h as f32);
    let eye = camera.eye_position();
    let elev = config.sun_elevation_deg.to_radians();
    let azim = config.sun_azimuth_deg.to_radians();
    let sun = normalize3([
        elev.cos() * azim.cos(),
        elev.sin().max(0.1),
        elev.cos() * azim.sin(),
    ]);

    let project = |p: [f32; 3]| -> Option<[f32; 4]> {
        let clip = mul_mat4_vec4(&vp, [p[0], p[1], p[2], 1.0]);
        if clip[3] <= 0.02 {
            return None;
        }
        let inv_w = 1.0 / clip[3];
        Some([
            (clip[0] * inv_w * 0.5 + 0.5) * w as f32,
            (0.5 - clip[1] * inv_w * 0.5) * h as f32,
            (clip[2] * inv_w).clamp(0.0, 1.0),
            inv_w,
        ])
    };

    let draw_line = |a: [f32; 3], b: [f32; 3], col: [f32; 4], depth: &[f32], pixels: &mut [u8]| {
        let (Some(pa), Some(pb)) = (project(a), project(b)) else {
            return;
        };
        let steps = ((pb[0] - pa[0]).abs().max((pb[1] - pa[1]).abs()).ceil() as i32).clamp(1, 512);
        for s in 0..=steps {
            let t = s as f32 / steps as f32;
            let x = (pa[0] + (pb[0] - pa[0]) * t).round() as i32;
            let y = (pa[1] + (pb[1] - pa[1]) * t).round() as i32;
            if x >= 0 && x < w as i32 && y >= 0 && y < h as i32 {
                let z = pa[2] + (pb[2] - pa[2]) * t + 0.0005;
                let idx = (y as usize) * w_usize + (x as usize);
                if z >= depth[idx] {
                    let o = idx * 4;
                    pixels[o] = (col[0].clamp(0.0, 1.0) * 255.0) as u8;
                    pixels[o + 1] = (col[1].clamp(0.0, 1.0) * 255.0) as u8;
                    pixels[o + 2] = (col[2].clamp(0.0, 1.0) * 255.0) as u8;
                    pixels[o + 3] = 255;
                }
            }
        }
    };

    // Draw opaque then transparent submeshes
    for pass_trans in [false, true] {
        for sm in &scene.submeshes {
            let mat = sm
                .material_index
                .and_then(|i| scene.materials.get(i))
                .or_else(|| scene.materials.first());
            let is_trans = mat.is_some_and(MtlMaterial::is_dielectric_glass);
            if is_trans != pass_trans {
                continue;
            }
            let kd_tex: Option<&ObjTexture> = mat
                .and_then(|m| m.map_kd.as_ref())
                .and_then(|map| map.texture_index)
                .and_then(|ti| scene.textures.get(ti));
            let kd_scale = mat
                .and_then(|m| m.map_kd.as_ref())
                .map(|m| [m.scale[0], m.scale[1]])
                .unwrap_or([1.0, 1.0]);
            let kd_off = mat
                .and_then(|m| m.map_kd.as_ref())
                .map(|m| [m.offset[0], m.offset[1]])
                .unwrap_or([0.0, 0.0]);
            let base_kd = mat.map(|m| m.diffuse).unwrap_or([0.75, 0.75, 0.78]);
            let base_ke = mat.map(|m| m.emissive).unwrap_or([0.0; 3]);
            let alpha = mat.map(|m| m.dissolve).unwrap_or(1.0);
            let rough = mat.map(MtlMaterial::effective_roughness).unwrap_or(0.5);

            for tri in sm.indices.as_chunks::<3>().0 {
                let v0 = &sm.vertices[tri[0] as usize];
                let v1 = &sm.vertices[tri[1] as usize];
                let v2 = &sm.vertices[tri[2] as usize];
                let (Some(p0), Some(p1), Some(p2)) = (
                    project(v0.position),
                    project(v1.position),
                    project(v2.position),
                ) else {
                    continue;
                };
                let area = edge2([p0[0], p0[1]], [p1[0], p1[1]], [p2[0], p2[1]]);
                if area.abs() < 1e-4 {
                    continue;
                }
                let sign = if area < 0.0 { -1.0_f32 } else { 1.0_f32 };
                let inv_area = 1.0 / (area * sign);

                let x0 = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as i32;
                let y0 = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as i32;
                let x1 = p0[0].max(p1[0]).max(p2[0]).ceil().min(w as f32 - 1.0) as i32;
                let y1 = p0[1].max(p1[1]).max(p2[1]).ceil().min(h as f32 - 1.0) as i32;

                for py in y0..=y1 {
                    for px in x0..=x1 {
                        let pt = [px as f32 + 0.5, py as f32 + 0.5];
                        let w0 = edge2([p1[0], p1[1]], [p2[0], p2[1]], pt) * sign;
                        let w1 = edge2([p2[0], p2[1]], [p0[0], p0[1]], pt) * sign;
                        let w2 = edge2([p0[0], p0[1]], [p1[0], p1[1]], pt) * sign;
                        if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                            let b0 = w0 * inv_area;
                            let b1 = w1 * inv_area;
                            let b2 = 1.0 - b0 - b1;
                            let z = b0 * p0[2] + b1 * p1[2] + b2 * p2[2];
                            let idx = (py as usize) * w_usize + (px as usize);
                            if z <= depth[idx] {
                                continue;
                            }
                            if !is_trans {
                                depth[idx] = z;
                            }
                            let n = normalize3([
                                v0.normal[0] * b0 + v1.normal[0] * b1 + v2.normal[0] * b2,
                                v0.normal[1] * b0 + v1.normal[1] * b1 + v2.normal[1] * b2,
                                v0.normal[2] * b0 + v1.normal[2] * b1 + v2.normal[2] * b2,
                            ]);
                            let u = v0.uv[0] * b0 + v1.uv[0] * b1 + v2.uv[0] * b2;
                            let v = v0.uv[1] * b0 + v1.uv[1] * b1 + v2.uv[1] * b2;
                            let vc = [
                                v0.color[0] * b0 + v1.color[0] * b1 + v2.color[0] * b2,
                                v0.color[1] * b0 + v1.color[1] * b1 + v2.color[1] * b2,
                                v0.color[2] * b0 + v1.color[2] * b1 + v2.color[2] * b2,
                            ];
                            let ndl = dot3(n, sun).abs().max(0.0);

                            let rgb = match config.mode {
                                ObjRenderMode::WorldNormals => {
                                    [n[0] * 0.5 + 0.5, n[1] * 0.5 + 0.5, n[2] * 0.5 + 0.5]
                                }
                                ObjRenderMode::UvChecker => {
                                    let chk =
                                        ((u * 12.0).floor() as i32 + (v * 12.0).floor() as i32) & 1
                                            == 0;
                                    let s = 0.45 + 0.55 * ndl;
                                    if chk {
                                        [0.85 * s, 0.82 * s, 0.76 * s]
                                    } else {
                                        [0.20 * s, 0.28 * s, 0.38 * s]
                                    }
                                }
                                ObjRenderMode::VertexColors => {
                                    let s = 0.45 + 0.55 * ndl;
                                    [vc[0] * s, vc[1] * s, vc[2] * s]
                                }
                                ObjRenderMode::ShadedPbr | ObjRenderMode::WireframeOverlay => {
                                    let mut alb = [
                                        base_kd[0] * vc[0],
                                        base_kd[1] * vc[1],
                                        base_kd[2] * vc[2],
                                    ];
                                    if let Some(tex) = kd_tex {
                                        let tc = tex.sample_rgba(
                                            u * kd_scale[0] + kd_off[0],
                                            v * kd_scale[1] + kd_off[1],
                                            false,
                                        );
                                        alb = [alb[0] * tc[0], alb[1] * tc[1], alb[2] * tc[2]];
                                    }
                                    let wp = [
                                        v0.position[0] * b0
                                            + v1.position[0] * b1
                                            + v2.position[0] * b2,
                                        v0.position[1] * b0
                                            + v1.position[1] * b1
                                            + v2.position[1] * b2,
                                        v0.position[2] * b0
                                            + v1.position[2] * b1
                                            + v2.position[2] * b2,
                                    ];
                                    let view_d = normalize3(sub3(eye, wp));
                                    let hvec = normalize3([
                                        sun[0] + view_d[0],
                                        sun[1] + view_d[1],
                                        sun[2] + view_d[2],
                                    ]);
                                    let shin = (2.0 / (rough * rough).max(0.01)).clamp(4.0, 128.0);
                                    let spec = dot3(n, hvec).max(0.0).powf(shin) * 0.45;
                                    let lit = 0.24 + 0.88 * ndl;
                                    [
                                        (alb[0] * lit + spec + base_ke[0]).min(1.0),
                                        (alb[1] * lit + spec + base_ke[1]).min(1.0),
                                        (alb[2] * lit + spec + base_ke[2]).min(1.0),
                                    ]
                                }
                            };

                            let o = idx * 4;
                            if is_trans {
                                let a = alpha.clamp(0.25, 0.85);
                                let bg_r = pixels[o] as f32 / 255.0;
                                let bg_g = pixels[o + 1] as f32 / 255.0;
                                let bg_b = pixels[o + 2] as f32 / 255.0;
                                pixels[o] =
                                    ((rgb[0] * a + bg_r * (1.0 - a)).clamp(0.0, 1.0) * 255.0) as u8;
                                pixels[o + 1] =
                                    ((rgb[1] * a + bg_g * (1.0 - a)).clamp(0.0, 1.0) * 255.0) as u8;
                                pixels[o + 2] =
                                    ((rgb[2] * a + bg_b * (1.0 - a)).clamp(0.0, 1.0) * 255.0) as u8;
                            } else {
                                pixels[o] = (rgb[0].clamp(0.0, 1.0) * 255.0) as u8;
                                pixels[o + 1] = (rgb[1].clamp(0.0, 1.0) * 255.0) as u8;
                                pixels[o + 2] = (rgb[2].clamp(0.0, 1.0) * 255.0) as u8;
                            }
                            pixels[o + 3] = 255;
                        }
                    }
                }
            }
        }
    }

    if config.show_curves_and_lines {
        for pl in &scene.polylines {
            for seg in pl.points.windows(2) {
                draw_line(seg[0], seg[1], pl.color, &depth, &mut pixels);
            }
        }
    }
    if config.show_points {
        let r = (scene.bounding_radius() * 0.02).clamp(0.02, 0.08);
        for pc in &scene.points {
            for (i, &p) in pc.points.iter().enumerate() {
                let c = pc.colors.get(i).copied().unwrap_or([1.0, 0.85, 0.3, 1.0]);
                draw_line(
                    [p[0] - r, p[1], p[2]],
                    [p[0] + r, p[1], p[2]],
                    c,
                    &depth,
                    &mut pixels,
                );
                draw_line(
                    [p[0], p[1] - r, p[2]],
                    [p[0], p[1] + r, p[2]],
                    c,
                    &depth,
                    &mut pixels,
                );
            }
        }
    }
    pixels
}
