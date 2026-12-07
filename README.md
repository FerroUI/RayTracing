# FerroUI 3D Studio — ProGPU Ray Tracing

Interactive modern 3D modeling, LookDev, real-time ray tracing, and ray-traced UI effects studio built with [FerroUI](https://github.com/wieslawsoltes/FerroUI) and [ProGPU](https://github.com/wieslawsoltes/ProGPU) (`wgpu 31.0.1`), targeting both native Desktop and Browser (ProGPU WebGPU + fast WASM Brotli loader).

**Live Browser Studio:** <https://ferroui.com/RayTracing/>

## Modular Reusable Crate Architecture

| Crate | Purpose |
| :--- | :--- |
| `crates/ferroui-rt-core` | Headless 3D studio scene graph, parametric 3D modeling primitives (`Cube`, `Sphere`, `Cylinder`, `Cone`, `Torus`, `Plane`, `Prism`, `Capsule`, `BeveledBlock`), non-destructive modifiers (`Subdivide`, `Twist`, `Taper`, `Extrude`, `Smooth/Flat`), industry-standard DCC camera rig (`Orbit`, `Pan`, `Dolly`, `Frame`, view presets, thin-lens DoF), exact Möller–Trumbore viewport ray picking, 64-step Undo/Redo, 12-preset material library, spherical sun/sky studio, and 8 editable scenes. |
| `crates/ferroui-rt-engine` | High-performance multi-tier ProGPU ray tracing execution engine: Desktop `wgpu 31` (`EXPERIMENTAL_RAY_TRACING_PIPELINES`, `EXPERIMENTAL_RAY_QUERY` BLAS/TLAS, Compute SAH-BVH, CPU Reference) with persistent cached staging readback, interactive Fast-IPR scaling, auto-convergence pause, and double-buffered ping-pong WebGPU compute bridge + incremental material/light buffer updates on Browser. |
| `crates/ferroui-rt-ui-effects` | Reusable real-time ray-traced UI effects engine (WGSL compute on Desktop `wgpu 31` & Browser WebGPU + CPU fallback) demonstrating Snell's law RGB chromatic-dispersion glass UI cards & cursor optical lens, 12-sample area-light soft shadows, anisotropic brushed metallic chrome/gold controls, and emissive neon GI glow. |
| `crates/ferroui-rt-studio-ui` | Reusable dark-neutral 3D DCC Studio UI kit & workspace shell (workspace tabs, modeling/creation shelf, tabbed Outliner & Scene gallery, zero-allocation persistent `WriteableBitmap` viewport, tabbed `Object`/`Material`/`Light`/`Render` attribute editor, and interactive `UI RT Effects` lab). |
| `crates/raytracing-app` | Thin desktop + browser application host with ProGPU WebGPU integration and Brotli-compressed WASM packaging. |

## Viewport Navigation & Modeling Shortcuts

- **LMB Drag**: Orbit camera around target
- **Shift + LMB Drag** or **Middle Mouse Drag**: Aspect-accurate screen-space Pan
- **Scroll Wheel** or **RMB Drag**: Smooth exponential Dolly Zoom
- **Click**: Ray-cast pick & select 3D object directly in viewport
- **Alt + Click**: Set thin-lens Depth-of-Field focus distance to clicked surface
- **Ctrl + LMB Drag**: Interactive 3D Move / Rotate / Scale of selected object (with `W`/`E`/`R` tool active)
- **Keyboard**: `Q` Select · `W` Move · `E` Rotate · `R` Scale · `F` Frame Selected · `A` Fit All · `Space` Play/Pause Real-Time RT · `Ctrl+D` Duplicate · `Delete` Delete · `Ctrl+Z` / `Ctrl+Y` Undo / Redo

## Building & Running

### Desktop (macOS Metal / Linux Vulkan / Windows DX12)

```bash
git clone --recursive https://github.com/FerroUI/RayTracing.git
cd RayTracing
cargo run --release -p raytracing-app
```

Headless smoke renders:

```bash
cargo run --release -p raytracing-app -- --render-smoke showroom.png
cargo run --release -p raytracing-app -- --render-ui-fx ui_effects.png
```

### Browser (ProGPU WebGPU + Fast WASM Brotli Loader)

```bash
FERROUI_BROWSER_WORKSPACE="$PWD" FerroUI/scripts/build-browser.sh raytracing-app --brotli --out target/site
```
