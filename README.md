# FerroUI 3D Studio — ProGPU Ray Tracing

Interactive professional 3D modeling, LookDev, real-time ray tracing, and ray-traced UI effects workstation built with [FerroUI](https://github.com/wieslawsoltes/FerroUI) (**WinUI 3** theme, **FerroRibbon**, **FerroDock**, and **TreeDataGrid**) and [ProGPU](https://github.com/wieslawsoltes/ProGPU) (`wgpu 31.0.1`), targeting both native Desktop and Browser (ProGPU WebGPU + fast WASM Brotli loader).

**Live Browser Studio:** <https://ferroui.com/RayTracing/>

## Modular Reusable Crate Architecture

| Crate | Purpose |
| :--- | :--- |
| `crates/ferroui-theme-studio` | Reusable dark 3D DCC workstation theme built on **WinUI 3** (`WinUITheme` Compact Dark) with unified design tokens (`#373737` chrome, `#444444` panels, `#2B2B2B` numeric wells, `#5285A6` steel-blue accent, RGB axis indicators) adapted cleanly across **WinUI 3**, **FerroDock**, **TreeDataGrid**, and **FerroRibbon**. |
| `crates/ferroui-rt-core` | Headless 3D scene graph, parametric 3D modeling primitives (`Cube`, `Sphere`, `Cylinder`, `Cone`, `Torus`, `Plane`, `Prism`, `Capsule`, `BeveledBlock`), non-destructive modifiers (`Subdivide`, `Twist`, `Taper`, `Extrude`, `Smooth/Flat`), DCC camera rig (`Tumble`, `Track`, `Dolly`, `Frame`, view presets, thin-lens DoF), exact Möller–Trumbore viewport ray picking, interactive scene command interpreter, 64-step Undo/Redo, 12 PBR material presets, 5 lighting rigs, and 8 curated scenes. |
| `crates/ferroui-rt-engine` | High-performance multi-tier ProGPU ray tracing execution engine: Desktop `wgpu 31` (`EXPERIMENTAL_RAY_TRACING_PIPELINES`, `EXPERIMENTAL_RAY_QUERY` BLAS/TLAS, Compute SAH-BVH, CPU Reference) with persistent cached staging readback, interactive Fast-IPR scaling, convergence auto-pause, timeline scrubbing, and double-buffered ping-pong WebGPU compute bridge + incremental material/light buffer updates on Browser. |
| `crates/ferroui-rt-ui-effects` | Reusable real-time ray-traced UI effects engine (WGSL compute on Desktop `wgpu 31` & Browser WebGPU + CPU fallback) demonstrating Snell's law RGB chromatic-dispersion glass UI cards & cursor optical lens, 12-sample area-light soft shadows, anisotropic brushed metallic controls, and emissive neon GI glow. |
| `crates/ferroui-rt-studio-ui` | Reusable 3D DCC workstation UI shell integrating **FerroRibbon** (File menu, Quick Access Toolbar, 5 shelf tabs), **FerroDock** (dockable/resizable/pinnable Outliner, Content Browser, `persp` & `UI RT Effects` viewports, Channel Box, Attribute Editor, Render Settings), **TreeDataGrid** (hierarchical DAG Outliner + collapsible Channel Box / Attribute Editor / Render Settings property panels), Left Tool Box, Time Slider, Command Line, and Help/Status Line. |
| `crates/raytracing-app` | Thin desktop + browser application host with ProGPU WebGPU integration and Brotli-compressed WASM packaging. |

## Viewport Navigation, Modeling & Command Line

- **Alt + LMB Drag** (or **LMB Drag** in Select mode): Tumble (Orbit) camera around target
- **Alt + MMB Drag**, **Shift + LMB Drag**, or **MMB Drag**: Aspect-accurate Track (Pan)
- **Alt + RMB Drag**, **Scroll Wheel**, or **RMB Drag**: Smooth exponential Dolly (Zoom)
- **LMB Click**: Exact ray-cast pick & select 3D object (synced 2-way with Outliner & Channel Box)
- **Alt + Click**: Focus thin-lens Depth-of-Field distance on clicked surface
- **Ctrl + LMB Drag** (or **LMB Drag** with `W`/`E`/`R` Move/Rotate/Scale tool): Direct 3D viewport transform manipulation
- **Hotkeys**: `Q` Select · `W` Move · `E` Rotate · `R` Scale · `4`/`5`/`6`/`7` Shading Quality (Draft / Shaded / PBR / Full GI) · `F` Frame Selected · `A` Fit All · `Space` Play/Pause Timeline · `Ctrl+D` Duplicate · `Delete` Delete · `Ctrl+Z` / `Ctrl+Y` Undo / Redo
- **Command Line (`CMD`)**: `polyCube`, `polySphere`, `polyCylinder`, `polyCone`, `polyTorus`, `polyPrism`, `polyCapsule`, `polyBevel`, `pointLight`, `move x y z`, `rotate x y z`, `scale s`, `subdiv`, `drop`, `duplicate`, `delete`, `select <name>`, `ls`, `undo`, `redo`, `help`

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
