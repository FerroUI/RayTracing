# FerroUI Ray Tracing Studio

Interactive multi-tier ray tracing showcase built with [FerroUI](https://github.com/wieslawsoltes/FerroUI) and [ProGPU](https://github.com/wieslawsoltes/ProGPU) (`wgpu 31.0.1`), targeting both native Desktop and Browser (ProGPU WebGPU + fast WASM Brotli loader).

**Live Browser Demo:** <https://ferroui.github.io/RayTracing/>

## Multi-Tier ProGPU Ray Tracing Architecture

ProGPU selects the highest hardware-accelerated tier available on the current host while sharing one unified scene graph, camera model, and canonical WGSL shading core:

| Tier | API / Backend | Hardware Acceleration | Shader |
| :--- | :--- | :--- | :--- |
| **1. Hardware Ray Tracing Pipeline** | `wgpu 31` (`EXPERIMENTAL_RAY_TRACING_PIPELINES`, PR #10144) | Vulkan (`VK_KHR_ray_tracing_pipeline`, SER) | `RayTracingPipeline.wgsl` |
| **2. Hardware Inline Ray Query** | `wgpu 31` (`EXPERIMENTAL_RAY_QUERY` + BLAS/TLAS) | Apple Silicon Metal, Vulkan, DirectX 12 | `RayTracingQuery.wgsl` |
| **3. GPU Compute SAH-BVH** | Portable WebGPU Compute (`@workgroup_size(8, 8)`) | Desktop & Browser WebGPU | `RayTracingComputeBvh.wgsl` |
| **4. CPU Reference SAH-BVH** | Pure Rust (`#![forbid(unsafe_code)]`) | All platforms incl. WASM fallback | Deterministic CPU path tracer |

> **3-Way ProGPU Parity (Rust / C++ / .NET C#):** Rust exposes full live `wgpu 31` BLAS/TLAS, inline ray queries, ray tracing pipelines, compute SAH-BVH, and CPU reference tracing. C++ (`ProGPU.Native`) and .NET C# (`ProGPU.Backend`) expose matching capability and `NotSupported` diagnostic contracts until upstream C ABI providers (`wgpu-native` / Dawn) ship `wgpu 31` ray tracing extensions.

## Curated Samples

- **Cornell Box** — Diffuse global illumination, ceiling area light, chrome and glass spheres
- **Reflective Spheres** — Metallic and dielectric spheres over an infinite checkerboard ground
- **Hardware Prism Showcase** — Refractive crystal prism and specular tower
- **Glass Gallery** — Nested dielectric IOR refraction and caustics study
- **Shadow Benchmark** — Multi-light soft shadows and dense triangle mesh stress test

## Building & Running

### Desktop (macOS Metal / Linux Vulkan / Windows DX12)

```bash
git clone --recursive https://github.com/FerroUI/RayTracing.git
cd RayTracing
cargo run --release -p raytracing-app
```

Headless smoke render (saves a PNG using the highest supported tier on the host):

```bash
cargo run --release -p raytracing-app -- --render-smoke out.png
```

### Browser (ProGPU WebGPU + Fast WASM Brotli Loader)

```bash
FERROUI_BROWSER_WORKSPACE="$PWD" FerroUI/scripts/build-browser.sh raytracing-app --brotli --out dist/site
```

The browser bundle compresses `raytracing-app.wasm` with Brotli level 11 (`raytracing-app.wasm.br`) and streams it through FerroUI's zero-dependency `ferroui-loader.js` + `ferroui-brotli.wasm` decoder while dispatching `RayTracingComputeBvh.wgsl` directly on WebGPU.
