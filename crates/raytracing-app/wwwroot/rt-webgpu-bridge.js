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

        // Nanite Virtualized Micropolygon Geometry resources (10-pass indirect compute!)
        nanite: {
            shaders: null,
            ready: false,
            bglCull: null,
            bglRaster: null,
            bglHiz: null,
            bglShade: null,
            pipeReset: null,
            pipeCullInstances: null,
            pipeCullClusters: null,
            pipeClear: null,
            pipeSwDepth: null,
            pipeSwVis: null,
            pipeHwDepth: null,
            pipeHwVis: null,
            pipeHiz: null,
            pipeShade: null,
            uniformBuf: null,
            hizParamsBuf: null,
            visInstancesBuf: null,
            visClustersBuf: null,
            countersBuf: null,
            indirectArgsBuf: null,
            cullIndirectBuf: null,
            instancesBuf: null,
            clustersBuf: null,
            verticesBuf: null,
            indicesBuf: null,
            instanceCount: 0,
            depthBuf: null,
            visBuf: null,
            overdrawBuf: null,
            hizBuf: null,
            outputTex: null,
            outputView: null,
            width: 0,
            height: 0,
            paddedRow: 0,
            hizMipDims: [],
            bgCull: null,
            bgRaster: null,
            bgHiz: null,
            bgShade: null,
            slots: [
                { rgba: null, cnt: null, busy: false },
                { rgba: null, cnt: null, busy: false },
            ],
            nextSlot: 0,
            latestFrame: null,
            latestCounters: null,
            latestMs: 0,
            pendingScene: null,
        },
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
            initNanitePipeline();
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

    // --- Nanite Virtualized Geometry Browser WebGPU Bridge ---
    const HIZ_STRIDE = 256;
    const MAX_HIZ_MIPS = 14;

    function rebuildNaniteBindGroups() {
        const n = state.nanite;
        if (!n.ready || !n.instancesBuf || !n.outputView) {
            n.bgCull = null;
            n.bgRaster = null;
            n.bgHiz = null;
            n.bgShade = null;
            return;
        }
        const dev = state.device;
        n.bgCull = dev.createBindGroup({
            layout: n.bglCull,
            entries: [
                { binding: 0, resource: { buffer: n.uniformBuf } },
                { binding: 1, resource: { buffer: n.instancesBuf } },
                { binding: 2, resource: { buffer: n.clustersBuf } },
                { binding: 3, resource: { buffer: n.hizBuf } },
                { binding: 4, resource: { buffer: n.visInstancesBuf } },
                { binding: 5, resource: { buffer: n.visClustersBuf } },
                { binding: 6, resource: { buffer: n.countersBuf } },
                { binding: 7, resource: { buffer: n.indirectArgsBuf } },
            ],
        });
        n.bgRaster = dev.createBindGroup({
            layout: n.bglRaster,
            entries: [
                { binding: 0, resource: { buffer: n.uniformBuf } },
                { binding: 1, resource: { buffer: n.instancesBuf } },
                { binding: 2, resource: { buffer: n.clustersBuf } },
                { binding: 3, resource: { buffer: n.verticesBuf } },
                { binding: 4, resource: { buffer: n.indicesBuf } },
                { binding: 5, resource: { buffer: n.visClustersBuf } },
                { binding: 6, resource: { buffer: n.depthBuf } },
                { binding: 7, resource: { buffer: n.visBuf } },
                { binding: 8, resource: { buffer: n.overdrawBuf } },
            ],
        });
        n.bgHiz = dev.createBindGroup({
            layout: n.bglHiz,
            entries: [
                { binding: 0, resource: { buffer: n.hizParamsBuf, offset: 0, size: 32 } },
                { binding: 1, resource: { buffer: n.depthBuf } },
                { binding: 2, resource: { buffer: n.hizBuf } },
            ],
        });
        n.bgShade = dev.createBindGroup({
            layout: n.bglShade,
            entries: [
                { binding: 0, resource: { buffer: n.uniformBuf } },
                { binding: 1, resource: { buffer: n.instancesBuf } },
                { binding: 2, resource: { buffer: n.clustersBuf } },
                { binding: 3, resource: { buffer: n.verticesBuf } },
                { binding: 4, resource: { buffer: n.indicesBuf } },
                { binding: 5, resource: { buffer: n.visClustersBuf } },
                { binding: 6, resource: { buffer: n.depthBuf } },
                { binding: 7, resource: { buffer: n.visBuf } },
                { binding: 8, resource: { buffer: n.overdrawBuf } },
                { binding: 9, resource: n.outputView },
            ],
        });
    }

    function uploadNaniteSceneBuffers(instBytes, clustBytes, vertBytes, idxBytes, instCount) {
        const n = state.nanite;
        n.instancesBuf?.destroy();
        n.clustersBuf?.destroy();
        n.verticesBuf?.destroy();
        n.indicesBuf?.destroy();
        n.instancesBuf = createStorageBuffer(instBytes).buf;
        n.clustersBuf = createStorageBuffer(clustBytes).buf;
        n.verticesBuf = createStorageBuffer(vertBytes).buf;
        n.indicesBuf = createStorageBuffer(idxBytes).buf;
        n.instanceCount = instCount >>> 0;
        n.latestFrame = null;
        n.latestCounters = null;
        rebuildNaniteBindGroups();
    }

    function ensureNaniteTarget(width, height) {
        const n = state.nanite;
        if (n.width === width && n.height === height && n.outputTex) return;
        const dev = state.device;
        n.depthBuf?.destroy();
        n.visBuf?.destroy();
        n.overdrawBuf?.destroy();
        n.hizBuf?.destroy();
        n.outputTex?.destroy();
        for (const slot of n.slots) {
            if (slot.rgba && !slot.busy) slot.rgba.destroy();
            if (slot.cnt && !slot.busy) slot.cnt.destroy();
            slot.rgba = null;
            slot.cnt = null;
            slot.busy = false;
        }
        n.width = width;
        n.height = height;
        n.paddedRow = Math.ceil((width * 4) / 256) * 256;
        const pxBytes = width * height * 4;
        n.depthBuf = dev.createBuffer({ size: pxBytes, usage: GPUBufferUsage.STORAGE });
        n.visBuf = dev.createBuffer({ size: pxBytes, usage: GPUBufferUsage.STORAGE });
        n.overdrawBuf = dev.createBuffer({ size: pxBytes, usage: GPUBufferUsage.STORAGE });

        const hizW = Math.max(1, width >> 1);
        const hizH = Math.max(1, height >> 1);
        n.hizMipDims = [];
        let mw = hizW;
        let mh = hizH;
        let totalTexels = 0;
        let prevW = width;
        let prevH = height;
        let prevOff = 0;
        const paramsBlob = new Uint32Array((HIZ_STRIDE / 4) * MAX_HIZ_MIPS);
        for (let mip = 0; mip < MAX_HIZ_MIPS; mip++) {
            const dstOff = totalTexels;
            const base = mip * (HIZ_STRIDE / 4);
            paramsBlob[base + 0] = prevW;
            paramsBlob[base + 1] = prevH;
            paramsBlob[base + 2] = mw;
            paramsBlob[base + 3] = mh;
            paramsBlob[base + 4] = prevOff;
            paramsBlob[base + 5] = dstOff;
            paramsBlob[base + 6] = mip === 0 ? 1 : 0;
            paramsBlob[base + 7] = 0;
            n.hizMipDims.push([mw, mh]);
            totalTexels += mw * mh;
            prevW = mw;
            prevH = mh;
            prevOff = dstOff;
            if (mw === 1 && mh === 1) break;
            mw = Math.max(1, mw >> 1);
            mh = Math.max(1, mh >> 1);
        }
        state.queue.writeBuffer(n.hizParamsBuf, 0, paramsBlob);
        n.hizBuf = dev.createBuffer({
            size: Math.max(64, totalTexels * 4),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        n.outputTex = dev.createTexture({
            size: [width, height, 1],
            format: "rgba8unorm",
            usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
        });
        n.outputView = n.outputTex.createView();
        for (const slot of n.slots) {
            slot.rgba = dev.createBuffer({
                size: n.paddedRow * height,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
            slot.cnt = dev.createBuffer({
                size: 64,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
        }
        rebuildNaniteBindGroups();
    }

    function initNanitePipeline() {
        const n = state.nanite;
        if (!state.ready || !n.shaders || n.ready) return;
        try {
            const dev = state.device;
            const b = (binding, type, hasDynamicOffset = false) => ({
                binding,
                visibility: GPUShaderStage.COMPUTE,
                buffer: { type, hasDynamicOffset },
            });
            n.bglCull = dev.createBindGroupLayout({
                entries: [
                    b(0, "uniform"),
                    b(1, "read-only-storage"),
                    b(2, "read-only-storage"),
                    b(3, "read-only-storage"),
                    b(4, "storage"),
                    b(5, "storage"),
                    b(6, "storage"),
                    b(7, "storage"),
                ],
            });
            n.bglRaster = dev.createBindGroupLayout({
                entries: [
                    b(0, "uniform"),
                    b(1, "read-only-storage"),
                    b(2, "read-only-storage"),
                    b(3, "read-only-storage"),
                    b(4, "read-only-storage"),
                    b(5, "read-only-storage"),
                    b(6, "storage"),
                    b(7, "storage"),
                    b(8, "storage"),
                ],
            });
            n.bglHiz = dev.createBindGroupLayout({
                entries: [
                    b(0, "uniform", true),
                    b(1, "read-only-storage"),
                    b(2, "storage"),
                ],
            });
            n.bglShade = dev.createBindGroupLayout({
                entries: [
                    b(0, "uniform"),
                    b(1, "read-only-storage"),
                    b(2, "read-only-storage"),
                    b(3, "read-only-storage"),
                    b(4, "read-only-storage"),
                    b(5, "read-only-storage"),
                    b(6, "read-only-storage"),
                    b(7, "read-only-storage"),
                    b(8, "read-only-storage"),
                    {
                        binding: 9,
                        visibility: GPUShaderStage.COMPUTE,
                        storageTexture: {
                            access: "write-only",
                            format: "rgba8unorm",
                            viewDimension: "2d",
                        },
                    },
                ],
            });

            const modCull = dev.createShaderModule({ code: n.shaders.cull });
            const modRaster = dev.createShaderModule({ code: n.shaders.raster });
            const modHiz = dev.createShaderModule({ code: n.shaders.hiz });
            const modShade = dev.createShaderModule({ code: n.shaders.shade });

            const plCull = dev.createPipelineLayout({ bindGroupLayouts: [n.bglCull] });
            const plRaster = dev.createPipelineLayout({ bindGroupLayouts: [n.bglRaster] });
            const plHiz = dev.createPipelineLayout({ bindGroupLayouts: [n.bglHiz] });
            const plShade = dev.createPipelineLayout({ bindGroupLayouts: [n.bglShade] });

            const mk = (layout, module, entryPoint) =>
                dev.createComputePipeline({ layout, compute: { module, entryPoint } });

            n.pipeReset = mk(plCull, modCull, "cs_reset_counters");
            n.pipeCullInstances = mk(plCull, modCull, "cs_cull_instances");
            n.pipeCullClusters = mk(plCull, modCull, "cs_cull_clusters");
            n.pipeClear = mk(plRaster, modRaster, "cs_clear_targets");
            n.pipeSwDepth = mk(plRaster, modRaster, "cs_sw_rasterize_depth");
            n.pipeSwVis = mk(plRaster, modRaster, "cs_sw_rasterize_vis");
            n.pipeHwDepth = mk(plRaster, modRaster, "cs_hw_rasterize_depth");
            n.pipeHwVis = mk(plRaster, modRaster, "cs_hw_rasterize_vis");
            n.pipeHiz = mk(plHiz, modHiz, "cs_build_hiz");
            n.pipeShade = mk(plShade, modShade, "cs_shade_visbuffer");

            n.uniformBuf = dev.createBuffer({
                size: 384,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            });
            n.hizParamsBuf = dev.createBuffer({
                size: HIZ_STRIDE * MAX_HIZ_MIPS,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            });
            n.visInstancesBuf = dev.createBuffer({
                size: 16384 * 4,
                usage: GPUBufferUsage.STORAGE,
            });
            n.visClustersBuf = dev.createBuffer({
                size: 393216 * 16,
                usage: GPUBufferUsage.STORAGE,
            });
            n.countersBuf = dev.createBuffer({
                size: 64,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
            });
            n.indirectArgsBuf = dev.createBuffer({
                size: 48,
                usage:
                    GPUBufferUsage.STORAGE |
                    GPUBufferUsage.INDIRECT |
                    GPUBufferUsage.COPY_SRC |
                    GPUBufferUsage.COPY_DST,
            });
            n.cullIndirectBuf = dev.createBuffer({
                size: 16,
                usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
            });
            n.ready = true;
            if (n.pendingScene) {
                const s = n.pendingScene;
                n.pendingScene = null;
                uploadNaniteSceneBuffers(s.inst, s.clust, s.vert, s.idx, s.count);
            }
        } catch (err) {
            console.warn("ProGPU Browser WebGPU Nanite init failed:", err);
        }
    }

    globalThis.progpuNaniteInit = (cull, raster, hiz, shade) => {
        state.nanite.shaders = { cull, raster, hiz, shade };
        initNanitePipeline();
    };

    globalThis.progpuNaniteReady = () => state.nanite.ready;

    globalThis.progpuNaniteUploadScene = (inst, clust, vert, idx, instCount) => {
        const copy = {
            inst: new Uint8Array(inst),
            clust: new Uint8Array(clust),
            vert: new Uint8Array(vert),
            idx: new Uint8Array(idx),
            count: instCount >>> 0,
        };
        if (!state.nanite.ready) {
            state.nanite.pendingScene = copy;
            return false;
        }
        uploadNaniteSceneBuffers(copy.inst, copy.clust, copy.vert, copy.idx, copy.count);
        return true;
    };

    globalThis.progpuNaniteDispatch = (uniformBytes, width, height) => {
        const n = state.nanite;
        if (!n.ready || !n.instancesBuf) return false;
        ensureNaniteTarget(width, height);
        if (!n.bgCull || !n.bgRaster || !n.bgHiz || !n.bgShade) return false;

        let slotIdx = n.nextSlot;
        if (n.slots[slotIdx].busy) {
            slotIdx = 1 - slotIdx;
            if (n.slots[slotIdx].busy) return false;
        }
        const slot = n.slots[slotIdx];
        n.nextSlot = 1 - slotIdx;

        const t0 = performance.now();
        state.queue.writeBuffer(n.uniformBuf, 0, uniformBytes);
        const enc = state.device.createCommandEncoder();

        // Pass 1A: GPU-driven instance frustum/Hi-Z culling
        {
            const pass = enc.beginComputePass();
            pass.setBindGroup(0, n.bgCull);
            pass.setPipeline(n.pipeReset);
            pass.dispatchWorkgroups(1, 1, 1);
            pass.setPipeline(n.pipeCullInstances);
            pass.dispatchWorkgroups(Math.max(1, Math.ceil(n.instanceCount / 64)), 1, 1);
            pass.end();
        }
        // Copy indirect args to dedicated INDIRECT-only buffer (strict WebGPU usage scope rule)
        enc.copyBufferToBuffer(n.indirectArgsBuf, 32, n.cullIndirectBuf, 0, 16);

        // Pass 1B: Indirect cluster DAG LOD cut + culling + SW/HW queue classification
        {
            const pass = enc.beginComputePass();
            pass.setBindGroup(0, n.bgCull);
            pass.setPipeline(n.pipeCullClusters);
            pass.dispatchWorkgroupsIndirect(n.cullIndirectBuf, 0);
            pass.end();
        }

        // Pass 2: Clear + indirect SW/HW Reverse-Z Depth + Visibility Buffer
        {
            const pass = enc.beginComputePass();
            pass.setBindGroup(0, n.bgRaster);
            pass.setPipeline(n.pipeClear);
            pass.dispatchWorkgroups(Math.ceil((width * height) / 64), 1, 1);
            pass.setPipeline(n.pipeSwDepth);
            pass.dispatchWorkgroupsIndirect(n.indirectArgsBuf, 0);
            pass.setPipeline(n.pipeHwDepth);
            pass.dispatchWorkgroupsIndirect(n.indirectArgsBuf, 16);
            pass.setPipeline(n.pipeSwVis);
            pass.dispatchWorkgroupsIndirect(n.indirectArgsBuf, 0);
            pass.setPipeline(n.pipeHwVis);
            pass.dispatchWorkgroupsIndirect(n.indirectArgsBuf, 16);
            pass.end();
        }

        // Pass 3: Conservative Reverse-Z Hi-Z Pyramid
        for (let mip = 0; mip < n.hizMipDims.length; mip++) {
            const [mw, mh] = n.hizMipDims[mip];
            const pass = enc.beginComputePass();
            pass.setPipeline(n.pipeHiz);
            pass.setBindGroup(0, n.bgHiz, [mip * HIZ_STRIDE]);
            pass.dispatchWorkgroups(Math.ceil(mw / 8), Math.ceil(mh / 8), 1);
            pass.end();
        }

        // Pass 4: Deferred Visibility Buffer Shading
        {
            const pass = enc.beginComputePass();
            pass.setPipeline(n.pipeShade);
            pass.setBindGroup(0, n.bgShade);
            pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8), 1);
            pass.end();
        }

        const rgbaBuf = slot.rgba;
        const cntBuf = slot.cnt;
        const paddedRow = n.paddedRow;
        enc.copyTextureToBuffer(
            { texture: n.outputTex },
            { buffer: rgbaBuf, bytesPerRow: paddedRow, rowsPerImage: height },
            [width, height, 1]
        );
        enc.copyBufferToBuffer(n.countersBuf, 0, cntBuf, 0, 64);
        state.queue.submit([enc.finish()]);

        slot.busy = true;
        Promise.all([rgbaBuf.mapAsync(GPUMapMode.READ), cntBuf.mapAsync(GPUMapMode.READ)])
            .then(() => {
                if (slot.rgba !== rgbaBuf) {
                    rgbaBuf.unmap();
                    rgbaBuf.destroy();
                    cntBuf.unmap();
                    cntBuf.destroy();
                    return;
                }
                const mapped = new Uint8Array(rgbaBuf.getMappedRange());
                const out = new Uint8Array(width * height * 4);
                const rowBytes = width * 4;
                if (paddedRow === rowBytes) {
                    out.set(mapped.subarray(0, out.length));
                } else {
                    for (let y = 0; y < height; y++) {
                        out.set(mapped.subarray(y * paddedRow, y * paddedRow + rowBytes), y * rowBytes);
                    }
                }
                rgbaBuf.unmap();

                const cntMapped = new Uint8Array(cntBuf.getMappedRange());
                const cntOut = new Uint8Array(64);
                cntOut.set(cntMapped.subarray(0, 64));
                cntBuf.unmap();

                n.latestFrame = out;
                n.latestCounters = cntOut;
                n.latestMs = performance.now() - t0;
                slot.busy = false;
            })
            .catch(() => {
                slot.busy = false;
            });
        return true;
    };

    globalThis.progpuNaniteTakeFrame = () => {
        const f = state.nanite.latestFrame;
        state.nanite.latestFrame = null;
        return f;
    };

    globalThis.progpuNaniteReadCounters = () => state.nanite.latestCounters;

    globalThis.progpuNaniteLastMs = () => state.nanite.latestMs;

    // =========================================================================
    // Browser Wavefront OBJ / MTL / Texture File Picker & Drag-and-Drop Bridge
    // =========================================================================
    const objImportState = {
        pending: null,
        inputEl: null,
    };

    async function decodeImageFileToRgba(file) {
        try {
            const bitmap = await createImageBitmap(file);
            const canvas =
                typeof OffscreenCanvas !== "undefined"
                    ? new OffscreenCanvas(bitmap.width, bitmap.height)
                    : Object.assign(document.createElement("canvas"), {
                          width: bitmap.width,
                          height: bitmap.height,
                      });
            const ctx = canvas.getContext("2d");
            if (!ctx) return null;
            ctx.drawImage(bitmap, 0, 0);
            const imgData = ctx.getImageData(0, 0, bitmap.width, bitmap.height);
            bitmap.close?.();
            return {
                name: file.name,
                width: imgData.width,
                height: imgData.height,
                rgba: new Uint8Array(imgData.data.buffer),
            };
        } catch (err) {
            console.warn("Wavefront OBJ browser image decode skipped:", file.name, err);
            return null;
        }
    }

    async function ingestObjFileList(fileList) {
        if (!fileList || fileList.length === 0) return;
        let objFile = null;
        const mtlFiles = [];
        const imgFiles = [];
        for (const f of Array.from(fileList)) {
            const lower = f.name.toLowerCase();
            if (lower.endsWith(".obj") && !objFile) {
                objFile = f;
            } else if (lower.endsWith(".mtl")) {
                mtlFiles.push(f);
            } else if (/\.(png|jpe?g|webp|gif|bmp|tga|ppm)$/.test(lower)) {
                imgFiles.push(f);
            }
        }
        if (!objFile) return;

        const objText = await objFile.text();
        const mtls = [];
        for (const mf of mtlFiles) {
            mtls.push({ name: mf.name, text: await mf.text() });
        }
        const textures = [];
        for (const imgf of imgFiles) {
            const decoded = await decodeImageFileToRgba(imgf);
            if (decoded) {
                textures.push(decoded);
            }
        }
        objImportState.pending = {
            name: objFile.name,
            objText,
            mtls,
            textures,
        };
    }

    if (typeof window !== "undefined") {
        window.addEventListener("dragover", (ev) => {
            if (ev.dataTransfer && ev.dataTransfer.types?.includes("Files")) {
                ev.preventDefault();
            }
        });
        window.addEventListener("drop", (ev) => {
            if (ev.dataTransfer && ev.dataTransfer.files?.length > 0) {
                const hasObj = Array.from(ev.dataTransfer.files).some((f) =>
                    f.name.toLowerCase().endsWith(".obj")
                );
                if (hasObj) {
                    ev.preventDefault();
                    ingestObjFileList(ev.dataTransfer.files);
                }
            }
        });
    }

    globalThis.progpuObjOpenFilePicker = () => {
        if (typeof document === "undefined") return false;
        if (!objImportState.inputEl) {
            const inp = document.createElement("input");
            inp.type = "file";
            inp.multiple = true;
            inp.accept = ".obj,.mtl,.png,.jpg,.jpeg,.webp,.gif,.bmp,.tga,.ppm";
            inp.style.display = "none";
            inp.addEventListener("change", () => {
                if (inp.files && inp.files.length > 0) {
                    ingestObjFileList(inp.files);
                }
                inp.value = "";
            });
            document.body?.appendChild(inp);
            objImportState.inputEl = inp;
        }
        objImportState.inputEl.click();
        return true;
    };

    globalThis.progpuObjHasPendingImport = () => objImportState.pending !== null;
    globalThis.progpuObjPendingName = () => objImportState.pending?.name ?? "";
    globalThis.progpuObjPendingObjText = () => objImportState.pending?.objText ?? "";
    globalThis.progpuObjPendingMtlCount = () => objImportState.pending?.mtls.length ?? 0;
    globalThis.progpuObjPendingMtlName = (i) => objImportState.pending?.mtls[i]?.name ?? "";
    globalThis.progpuObjPendingMtlText = (i) => objImportState.pending?.mtls[i]?.text ?? "";
    globalThis.progpuObjPendingTexCount = () => objImportState.pending?.textures.length ?? 0;
    globalThis.progpuObjPendingTexName = (i) => objImportState.pending?.textures[i]?.name ?? "";
    globalThis.progpuObjPendingTexWidth = (i) => objImportState.pending?.textures[i]?.width ?? 0;
    globalThis.progpuObjPendingTexHeight = (i) => objImportState.pending?.textures[i]?.height ?? 0;
    globalThis.progpuObjPendingTexRgba = (i) => objImportState.pending?.textures[i]?.rgba ?? null;
    globalThis.progpuObjClearPending = () => {
        objImportState.pending = null;
    };
}
