// High-performance Browser WebGPU Compute bridge for FerroUI 3D Studio:
// 1. Executes ProGPU's exact canonical `RayTracingComputeBvh.wgsl` with double-buffered
//    ping-pong staging readback, cached GPUBindGroup, and incremental material/light updates.
// 2. Executes `ferroui-rt-ui-effects`'s real-time ray-traced UI effects compute shader on the
//    same WebGPU device at 60 FPS (chromatic glass lens, 3D cursor soft shadows, brushed chrome, GI).

export function installRayTracingWebGpuBridge() {
    const state = {
        ready: false,
        failed: false,
        adapterName: "WebGPU (initializing)",
        device: null,
        queue: null,

        // 3D Path Tracer Compute BVH resources
        pipeline: null,
        bgl: null,
        bindGroup: null,
        uniformBuf: null,
        bvhBuf: null,
        triBuf: null,
        matBuf: null,
        matCap: 0,
        lightBuf: null,
        lightCap: 0,
        accumBuf: null,
        outputTex: null,
        outputView: null,
        width: 0,
        height: 0,
        paddedRow: 0,
        stagingSlots: [
            { buf: null, busy: false },
            { buf: null, busy: false },
        ],
        nextSlot: 0,
        latestFrame: null,
        latestMs: 0,
        pendingScene: null,

        // Real-Time UI Ray-Traced Effects resources
        uiShaderSource: null,
        uiReady: false,
        uiPipeline: null,
        uiBgl: null,
        uiBg: null,
        uiUniformBuf: null,
        uiTex: null,
        uiView: null,
        uiW: 0,
        uiH: 0,
        uiPaddedRow: 0,
        uiSlots: [
            { buf: null, busy: false },
            { buf: null, busy: false },
        ],
        uiNextSlot: 0,
        uiLatestFrame: null,
        uiLatestMs: 0,
    };

    function createStorageBuffer(bytes) {
        const padded = Math.max(64, (bytes.byteLength + 15) & ~15);
        const buf = state.device.createBuffer({
            size: padded,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        state.queue.writeBuffer(buf, 0, bytes);
        return { buf, cap: padded };
    }

    function rebuildBindGroup() {
        if (!state.ready || !state.bvhBuf || !state.outputView) {
            state.bindGroup = null;
            return;
        }
        state.bindGroup = state.device.createBindGroup({
            layout: state.bgl,
            entries: [
                { binding: 0, resource: { buffer: state.uniformBuf } },
                { binding: 1, resource: { buffer: state.bvhBuf } },
                { binding: 2, resource: { buffer: state.triBuf } },
                { binding: 3, resource: { buffer: state.matBuf } },
                { binding: 4, resource: { buffer: state.lightBuf } },
                { binding: 5, resource: { buffer: state.accumBuf } },
                { binding: 6, resource: state.outputView },
            ],
        });
    }

    function uploadSceneBuffers(bvh, tris, mats, lights) {
        state.bvhBuf?.destroy();
        state.triBuf?.destroy();
        state.matBuf?.destroy();
        state.lightBuf?.destroy();
        state.bvhBuf = createStorageBuffer(bvh).buf;
        state.triBuf = createStorageBuffer(tris).buf;
        const m = createStorageBuffer(mats);
        state.matBuf = m.buf;
        state.matCap = m.cap;
        const l = createStorageBuffer(lights);
        state.lightBuf = l.buf;
        state.lightCap = l.cap;
        state.latestFrame = null;
        rebuildBindGroup();
    }

    function ensureTarget(width, height) {
        if (state.width === width && state.height === height && state.outputTex) return;
        state.outputTex?.destroy();
        state.accumBuf?.destroy();
        for (const slot of state.stagingSlots) {
            if (slot.buf && !slot.busy) slot.buf.destroy();
            slot.buf = null;
            slot.busy = false;
        }
        state.width = width;
        state.height = height;
        state.paddedRow = Math.ceil((width * 4) / 256) * 256;
        state.outputTex = state.device.createTexture({
            size: [width, height, 1],
            format: "rgba8unorm",
            usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
        });
        state.outputView = state.outputTex.createView();
        state.accumBuf = state.device.createBuffer({
            size: Math.max(16, width * height * 16),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        for (const slot of state.stagingSlots) {
            slot.buf = state.device.createBuffer({
                size: state.paddedRow * height,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
        }
        rebuildBindGroup();
    }

    function initUiEffectPipeline() {
        if (!state.ready || state.uiReady || !state.uiShaderSource) return;
        try {
            state.uiUniformBuf = state.device.createBuffer({
                size: 64,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            });
            state.uiBgl = state.device.createBindGroupLayout({
                entries: [
                    { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
                    {
                        binding: 1,
                        visibility: GPUShaderStage.COMPUTE,
                        storageTexture: {
                            access: "write-only",
                            format: "rgba8unorm",
                            viewDimension: "2d",
                        },
                    },
                ],
            });
            const module = state.device.createShaderModule({ code: state.uiShaderSource });
            const layout = state.device.createPipelineLayout({ bindGroupLayouts: [state.uiBgl] });
            state.uiPipeline = state.device.createComputePipeline({
                layout,
                compute: { module, entryPoint: "cs_ui_ray_trace_effects" },
            });
            state.uiReady = true;
        } catch (err) {
            console.warn("ProGPU Browser UI RT Effects pipeline unavailable:", err);
        }
    }

    function ensureUiTarget(width, height) {
        if (state.uiW === width && state.uiH === height && state.uiTex) return;
        state.uiTex?.destroy();
        for (const slot of state.uiSlots) {
            if (slot.buf && !slot.busy) slot.buf.destroy();
            slot.buf = null;
            slot.busy = false;
        }
        state.uiW = width;
        state.uiH = height;
        state.uiPaddedRow = Math.ceil((width * 4) / 256) * 256;
        state.uiTex = state.device.createTexture({
            size: [width, height, 1],
            format: "rgba8unorm",
            usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
        });
        state.uiView = state.uiTex.createView();
        state.uiBg = state.device.createBindGroup({
            layout: state.uiBgl,
            entries: [
                { binding: 0, resource: { buffer: state.uiUniformBuf } },
                { binding: 1, resource: state.uiView },
            ],
        });
        for (const slot of state.uiSlots) {
            slot.buf = state.device.createBuffer({
                size: state.uiPaddedRow * height,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
        }
    }

    async function ensureDevice(shaderSource) {
        if (state.ready || state.failed) return;
        if (!navigator.gpu) {
            state.failed = true;
            state.adapterName = "CPU Reference (no WebGPU)";
            return;
        }
        try {
            const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
            if (!adapter) {
                state.failed = true;
                state.adapterName = "CPU Reference (no WebGPU adapter)";
                return;
            }
            const info = adapter.info || {};
            state.adapterName = info.description || info.device || info.architecture || "Browser WebGPU";
            const device = await adapter.requestDevice();
            state.device = device;
            state.queue = device.queue;
            state.uniformBuf = device.createBuffer({
                size: 192,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            });
            state.bgl = device.createBindGroupLayout({
                entries: [
                    { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
                    { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
                    { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
                    { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
                    { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
                    { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
                    {
                        binding: 6,
                        visibility: GPUShaderStage.COMPUTE,
                        storageTexture: {
                            access: "write-only",
                            format: "rgba8unorm",
                            viewDimension: "2d",
                        },
                    },
                ],
            });
            const module = device.createShaderModule({ code: shaderSource });
            const layout = device.createPipelineLayout({ bindGroupLayouts: [state.bgl] });
            state.pipeline = device.createComputePipeline({
                layout,
                compute: { module, entryPoint: "cs_ray_trace_bvh" },
            });
            state.ready = true;
            if (state.pendingScene) {
                const s = state.pendingScene;
                state.pendingScene = null;
                uploadSceneBuffers(s.bvh, s.tris, s.mats, s.lights);
            }
            initUiEffectPipeline();
        } catch (err) {
            console.warn("ProGPU Browser WebGPU RT fallback to CPU:", err);
            state.failed = true;
            state.adapterName = "CPU Reference (WebGPU unavailable)";
        }
    }

    // --- 3D Ray Tracer Bridge API ---
    globalThis.progpuRtBrowserInit = (shaderSource) => {
        void ensureDevice(shaderSource);
    };

    globalThis.progpuRtBrowserStatus = () => {
        if (state.ready) return `ready:${state.adapterName}`;
        if (state.failed) return `cpu:${state.adapterName}`;
        return `init:${state.adapterName}`;
    };

    globalThis.progpuRtBrowserUploadScene = (bvh, tris, mats, lights) => {
        const copy = {
            bvh: new Uint8Array(bvh),
            tris: new Uint8Array(tris),
            mats: new Uint8Array(mats),
            lights: new Uint8Array(lights),
        };
        if (!state.ready) {
            state.pendingScene = copy;
            return false;
        }
        uploadSceneBuffers(copy.bvh, copy.tris, copy.mats, copy.lights);
        return true;
    };

    globalThis.progpuRtBrowserUpdateMaterialsLights = (mats, lights) => {
        if (!state.ready || !state.matBuf || !state.lightBuf) return false;
        const mBytes = new Uint8Array(mats);
        const lBytes = new Uint8Array(lights);
        let rebound = false;
        if (mBytes.byteLength <= state.matCap) {
            state.queue.writeBuffer(state.matBuf, 0, mBytes);
        } else {
            state.matBuf.destroy();
            const m = createStorageBuffer(mBytes);
            state.matBuf = m.buf;
            state.matCap = m.cap;
            rebound = true;
        }
        if (lBytes.byteLength <= state.lightCap) {
            state.queue.writeBuffer(state.lightBuf, 0, lBytes);
        } else {
            state.lightBuf.destroy();
            const l = createStorageBuffer(lBytes);
            state.lightBuf = l.buf;
            state.lightCap = l.cap;
            rebound = true;
        }
        if (rebound) rebuildBindGroup();
        return true;
    };

    globalThis.progpuRtBrowserDispatch = (uniformBytes, width, height) => {
        if (!state.ready || !state.bvhBuf) return false;
        ensureTarget(width, height);
        if (!state.bindGroup) return false;

        // Pick an idle staging buffer from the double-buffered ping-pong ring
        let slotIdx = state.nextSlot;
        if (state.stagingSlots[slotIdx].busy) {
            slotIdx = 1 - slotIdx;
            if (state.stagingSlots[slotIdx].busy) return false;
        }
        const slot = state.stagingSlots[slotIdx];
        state.nextSlot = 1 - slotIdx;

        const t0 = performance.now();
        state.queue.writeBuffer(state.uniformBuf, 0, uniformBytes);
        const encoder = state.device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(state.pipeline);
        pass.setBindGroup(0, state.bindGroup);
        pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8), 1);
        pass.end();

        const staging = slot.buf;
        const paddedRow = state.paddedRow;
        encoder.copyTextureToBuffer(
            { texture: state.outputTex },
            { buffer: staging, bytesPerRow: paddedRow, rowsPerImage: height },
            [width, height, 1]
        );
        state.queue.submit([encoder.finish()]);
        slot.busy = true;
        staging.mapAsync(GPUMapMode.READ).then(() => {
            if (slot.buf !== staging) {
                staging.unmap();
                staging.destroy();
                return;
            }
            const mapped = new Uint8Array(staging.getMappedRange());
            const out = new Uint8Array(width * height * 4);
            const rowBytes = width * 4;
            if (paddedRow === rowBytes) {
                out.set(mapped.subarray(0, out.length));
            } else {
                for (let y = 0; y < height; y++) {
                    out.set(mapped.subarray(y * paddedRow, y * paddedRow + rowBytes), y * rowBytes);
                }
            }
            staging.unmap();
            state.latestFrame = out;
            state.latestMs = performance.now() - t0;
            slot.busy = false;
        }).catch(() => {
            slot.busy = false;
        });
        return true;
    };

    globalThis.progpuRtBrowserTakeFrame = () => {
        if (!state.latestFrame) return null;
        const frame = state.latestFrame;
        state.latestFrame = null;
        return frame;
    };

    globalThis.progpuRtBrowserLastMs = () => state.latestMs;

    // --- Real-Time UI Ray-Traced Effects Bridge API ---
    globalThis.progpuRtUiEffectInit = (shaderSource) => {
        state.uiShaderSource = shaderSource;
        initUiEffectPipeline();
    };

    globalThis.progpuRtUiEffectReady = () => state.uiReady;

    globalThis.progpuRtUiEffectDispatch = (uniformBytes, width, height) => {
        if (!state.uiReady) return false;
        ensureUiTarget(width, height);
        let slotIdx = state.uiNextSlot;
        if (state.uiSlots[slotIdx].busy) {
            slotIdx = 1 - slotIdx;
            if (state.uiSlots[slotIdx].busy) return false;
        }
        const slot = state.uiSlots[slotIdx];
        state.uiNextSlot = 1 - slotIdx;

        const t0 = performance.now();
        state.queue.writeBuffer(state.uiUniformBuf, 0, uniformBytes);
        const encoder = state.device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(state.uiPipeline);
        pass.setBindGroup(0, state.uiBg);
        pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8), 1);
        pass.end();

        const staging = slot.buf;
        const paddedRow = state.uiPaddedRow;
        encoder.copyTextureToBuffer(
            { texture: state.uiTex },
            { buffer: staging, bytesPerRow: paddedRow, rowsPerImage: height },
            [width, height, 1]
        );
        state.queue.submit([encoder.finish()]);
        slot.busy = true;
        staging.mapAsync(GPUMapMode.READ).then(() => {
            if (slot.buf !== staging) {
                staging.unmap();
                staging.destroy();
                return;
            }
            const mapped = new Uint8Array(staging.getMappedRange());
            const out = new Uint8Array(width * height * 4);
            const rowBytes = width * 4;
            if (paddedRow === rowBytes) {
                out.set(mapped.subarray(0, out.length));
            } else {
                for (let y = 0; y < height; y++) {
                    out.set(mapped.subarray(y * paddedRow, y * paddedRow + rowBytes), y * rowBytes);
                }
            }
            staging.unmap();
            state.uiLatestFrame = out;
            state.uiLatestMs = performance.now() - t0;
            slot.busy = false;
        }).catch(() => {
            slot.busy = false;
        });
        return true;
    };

    globalThis.progpuRtUiEffectTakeFrame = () => {
        if (!state.uiLatestFrame) return null;
        const f = state.uiLatestFrame;
        state.uiLatestFrame = null;
        return f;
    };

    globalThis.progpuRtUiEffectLastMs = () => state.uiLatestMs;
}
