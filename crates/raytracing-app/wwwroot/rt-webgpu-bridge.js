// High-performance Browser WebGPU Compute & Render bridge for FerroUI 3D Studio:
// 1. Async parallel pipeline compilation (`createComputePipelineAsync` / `createRenderPipelineAsync`)
//    for zero main-thread startup stalls across all 4 engines.
// 2. 2-slot LRU resolution target cache for Core 3D RT IPR resizing (zero GPU realloc on orbit!).
// 3. Race-free 3-buffer persistent ping-pong readback ring + `TakeFrameInto(dst)` direct WASM
//    memory copies (zero per-frame `Uint8Array` / `JsValue` / `Vec<u8>` allocations!).
// 4. Dedicated `cs_ferrofluid_glass_tablet` pipeline dispatch for Ferrofluid Glass Bento and
//    Opaque-before-Floor Reverse-Z Early-Z draw ordering for 4× MSAA Wavefront OBJ PBR.

export function installRayTracingWebGpuBridge() {
    const state = {
        ready: false,
        failed: false,
        adapterName: "WebGPU (initializing)",
        device: null,
        queue: null,

        // 3D Path Tracer Compute BVH resources + 2-slot resolution cache (full-res & IPR)
        pipeline: null,
        bgl: null,
        uniformBuf: null,
        bvhBuf: null,
        triBuf: null,
        matBuf: null,
        matCap: 0,
        lightBuf: null,
        lightCap: 0,
        sceneGen: 0,
        targetCache: [],
        activeTarget: null,
        latestMs: 0,
        pendingScene: null,

        // Real-Time UI Ray-Traced Effects resources (split cards + ferrofluid pipelines)
        uiShaderSource: null,
        uiReady: false,
        uiFailed: false,
        uiInitializing: false,
        uiPipeline: null,
        uiFerroPipeline: null,
        uiBgl: null,
        uiBg: null,
        uiUniformBuf: null,
        uiTex: null,
        uiView: null,
        uiW: 0,
        uiH: 0,
        uiPaddedRow: 0,
        uiSlots: [
            { buf: null, out: null, busy: false },
            { buf: null, out: null, busy: false },
        ],
        uiNextSlot: 0,
        uiLatestFrame: null,
        uiSpareOut: null,
        uiLatestMs: 0,

        // Nanite Virtualized Micropolygon Geometry resources (10-pass indirect compute!)
        nanite: {
            shaders: null,
            ready: false,
            failed: false,
            initializing: false,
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
                { rgba: null, cnt: null, out: null, cntOut: new Uint8Array(64), busy: false },
                { rgba: null, cnt: null, out: null, cntOut: new Uint8Array(64), busy: false },
            ],
            nextSlot: 0,
            latestFrame: null,
            spareOut: null,
            latestCounters: null,
            spareCntOut: new Uint8Array(64),
            latestMs: 0,
            pendingScene: null,
        },

        // Hardware 4x MSAA Reverse-Z Wavefront OBJ PBR Renderer resources
        objGpu: {
            shaderSource: null,
            ready: false,
            failed: false,
            initializing: false,
            sceneGen: 0,
            bglFrame: null,
            bglMat: null,
            pipeOpaque: null,
            pipeTransparent: null,
            pipeFloor: null,
            pipeLines: null,
            frameBuf: null,
            bgFrame: null,
            sampler: null,
            defaultWhiteView: null,
            defaultNormalView: null,
            defaultBlackView: null,
            defaultTextures: [],
            sceneTextures: [],
            materials: [],
            vbuf: null,
            ibuf: null,
            batches: [],
            curvesBuf: null,
            curvesCount: 0,
            pointsBuf: null,
            pointsCount: 0,
            wireBuf: null,
            wireCount: 0,
            width: 0,
            height: 0,
            paddedRow: 0,
            msaaTex: null,
            msaaView: null,
            resolveTex: null,
            resolveView: null,
            depthTex: null,
            depthView: null,
            slots: [
                { buf: null, out: null, busy: false },
                { buf: null, out: null, busy: false },
            ],
            nextSlot: 0,
            latestFrame: null,
            spareOut: null,
            latestMs: 0,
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

    function copyMappedRows(mapped, out, width, height, paddedRow) {
        const rowBytes = width * 4;
        if (paddedRow === rowBytes) {
            out.set(mapped.subarray(0, out.length));
        } else {
            for (let y = 0; y < height; y++) {
                out.set(mapped.subarray(y * paddedRow, y * paddedRow + rowBytes), y * rowBytes);
            }
        }
    }

    function destroyCoreTarget(t) {
        t.outputTex?.destroy();
        t.accumBuf?.destroy();
        for (const slot of t.stagingSlots) {
            if (slot.buf && !slot.busy) slot.buf.destroy();
            slot.buf = null;
            slot.out = null;
            slot.busy = false;
        }
        t.latestFrame = null;
        t.spareOut = null;
        t.bindGroup = null;
    }

    function ensureTargetBindGroup(t) {
        if (!state.ready || !state.bvhBuf || !t || !t.outputView) {
            if (t) t.bindGroup = null;
            return;
        }
        if (t.bindGroup && t.sceneGen === state.sceneGen) return;
        t.bindGroup = state.device.createBindGroup({
            layout: state.bgl,
            entries: [
                { binding: 0, resource: { buffer: state.uniformBuf } },
                { binding: 1, resource: { buffer: state.bvhBuf } },
                { binding: 2, resource: { buffer: state.triBuf } },
                { binding: 3, resource: { buffer: state.matBuf } },
                { binding: 4, resource: { buffer: state.lightBuf } },
                { binding: 5, resource: { buffer: t.accumBuf } },
                { binding: 6, resource: t.outputView },
            ],
        });
        t.sceneGen = state.sceneGen;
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
        state.sceneGen++;
        for (const t of state.targetCache) {
            if (t.latestFrame) {
                t.spareOut = t.latestFrame;
                t.latestFrame = null;
            }
            t.bindGroup = null;
        }
        if (state.activeTarget) ensureTargetBindGroup(state.activeTarget);
    }

    function ensureTarget(width, height) {
        const key = `${width}x${height}`;
        const existingIdx = state.targetCache.findIndex((t) => t.key === key);
        if (existingIdx >= 0) {
            const t = state.targetCache[existingIdx];
            if (existingIdx > 0) {
                state.targetCache.splice(existingIdx, 1);
                state.targetCache.unshift(t);
            }
            if (state.activeTarget !== t) {
                if (state.activeTarget && state.activeTarget.latestFrame) {
                    state.activeTarget.spareOut = state.activeTarget.latestFrame;
                    state.activeTarget.latestFrame = null;
                }
                if (t.latestFrame) {
                    t.spareOut = t.latestFrame;
                    t.latestFrame = null;
                }
                t.useGen++;
                state.activeTarget = t;
            }
            ensureTargetBindGroup(t);
            return t;
        }

        // Keep at most 2 cached targets (full-res + IPR) so orbit start/stop is a zero-alloc O(1) hit!
        while (state.targetCache.length >= 2) {
            const evicted = state.targetCache.pop();
            if (evicted) destroyCoreTarget(evicted);
        }

        const paddedRow = Math.ceil((width * 4) / 256) * 256;
        const byteLen = width * height * 4;
        const outputTex = state.device.createTexture({
            size: [width, height, 1],
            format: "rgba8unorm",
            usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
        });
        const outputView = outputTex.createView();
        const accumBuf = state.device.createBuffer({
            size: Math.max(16, width * height * 16),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        const stagingSlots = [0, 1].map(() => ({
            buf: state.device.createBuffer({
                size: paddedRow * height,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            }),
            out: new Uint8Array(byteLen),
            busy: false,
        }));
        const t = {
            key,
            width,
            height,
            paddedRow,
            outputTex,
            outputView,
            accumBuf,
            stagingSlots,
            nextSlot: 0,
            latestFrame: null,
            spareOut: new Uint8Array(byteLen),
            bindGroup: null,
            sceneGen: -1,
            useGen: 0,
        };
        state.targetCache.unshift(t);
        state.activeTarget = t;
        ensureTargetBindGroup(t);
        return t;
    }

    async function initUiEffectPipeline() {
        if (!state.ready || state.uiReady || state.uiFailed || state.uiInitializing || !state.uiShaderSource) {
            return;
        }
        state.uiInitializing = true;
        try {
            const dev = state.device;
            state.uiUniformBuf = dev.createBuffer({
                size: 64,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            });
            state.uiBgl = dev.createBindGroupLayout({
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
            const module = dev.createShaderModule({ code: state.uiShaderSource });
            const layout = dev.createPipelineLayout({ bindGroupLayouts: [state.uiBgl] });
            const [pipeCards, pipeFerro] = await Promise.all([
                dev.createComputePipelineAsync({
                    layout,
                    compute: { module, entryPoint: "cs_ui_ray_trace_effects" },
                }),
                dev.createComputePipelineAsync({
                    layout,
                    compute: { module, entryPoint: "cs_ferrofluid_glass_tablet" },
                }),
            ]);
            state.uiPipeline = pipeCards;
            state.uiFerroPipeline = pipeFerro;
            state.uiReady = true;
        } catch (err) {
            state.uiFailed = true;
            console.warn("ProGPU Browser UI RT Effects pipeline unavailable:", err);
        } finally {
            state.uiInitializing = false;
        }
    }

    function ensureUiTarget(width, height) {
        if (state.uiW === width && state.uiH === height && state.uiTex) return;
        state.uiTex?.destroy();
        state.uiLatestFrame = null;
        for (const slot of state.uiSlots) {
            if (slot.buf && !slot.busy) slot.buf.destroy();
            slot.buf = null;
            slot.out = null;
            slot.busy = false;
        }
        state.uiW = width;
        state.uiH = height;
        state.uiPaddedRow = Math.ceil((width * 4) / 256) * 256;
        const byteLen = width * height * 4;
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
            slot.out = new Uint8Array(byteLen);
        }
        state.uiSpareOut = new Uint8Array(byteLen);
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
            const wantMaxBuf = Math.min(
                adapter.limits?.maxBufferSize || 268435456,
                512 * 1024 * 1024
            );
            let device;
            try {
                device = await adapter.requestDevice({
                    requiredLimits: { maxBufferSize: wantMaxBuf },
                });
            } catch {
                device = await adapter.requestDevice();
            }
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
            state.pipeline = await device.createComputePipelineAsync({
                layout,
                compute: { module, entryPoint: "cs_ray_trace_bvh" },
            });
            state.ready = true;
            if (state.pendingScene) {
                const s = state.pendingScene;
                state.pendingScene = null;
                uploadSceneBuffers(s.bvh, s.tris, s.mats, s.lights);
            }
            // Compile secondary engine pipelines asynchronously in parallel without blocking 3D RT!
            void initUiEffectPipeline();
            void initNanitePipeline();
            void initObjGpuPipeline();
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
        if (!state.ready) {
            state.pendingScene = {
                bvh: new Uint8Array(bvh),
                tris: new Uint8Array(tris),
                mats: new Uint8Array(mats),
                lights: new Uint8Array(lights),
            };
            return false;
        }
        uploadSceneBuffers(bvh, tris, mats, lights);
        return true;
    };

    globalThis.progpuRtBrowserUpdateMaterialsLights = (mats, lights) => {
        if (!state.ready || !state.matBuf || !state.lightBuf) return false;
        let rebound = false;
        if (mats.byteLength <= state.matCap) {
            state.queue.writeBuffer(state.matBuf, 0, mats);
        } else {
            state.matBuf.destroy();
            const m = createStorageBuffer(mats);
            state.matBuf = m.buf;
            state.matCap = m.cap;
            rebound = true;
        }
        if (lights.byteLength <= state.lightCap) {
            state.queue.writeBuffer(state.lightBuf, 0, lights);
        } else {
            state.lightBuf.destroy();
            const l = createStorageBuffer(lights);
            state.lightBuf = l.buf;
            state.lightCap = l.cap;
            rebound = true;
        }
        if (rebound) {
            state.sceneGen++;
            if (state.activeTarget) ensureTargetBindGroup(state.activeTarget);
        }
        return true;
    };

    globalThis.progpuRtBrowserDispatch = (uniformBytes, width, height) => {
        if (!state.ready || !state.bvhBuf) return false;
        const target = ensureTarget(width, height);
        if (!target.bindGroup) return false;

        // Pick an idle staging buffer from the target's double-buffered ping-pong ring
        let slotIdx = target.nextSlot;
        if (target.stagingSlots[slotIdx].busy) {
            slotIdx = 1 - slotIdx;
            if (target.stagingSlots[slotIdx].busy) return false;
        }
        const slot = target.stagingSlots[slotIdx];
        target.nextSlot = 1 - slotIdx;

        const t0 = performance.now();
        state.queue.writeBuffer(state.uniformBuf, 0, uniformBytes);
        const encoder = state.device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(state.pipeline);
        pass.setBindGroup(0, target.bindGroup);
        pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8), 1);
        pass.end();

        const staging = slot.buf;
        const paddedRow = target.paddedRow;
        const dispatchSceneGen = state.sceneGen;
        const dispatchUseGen = target.useGen;
        encoder.copyTextureToBuffer(
            { texture: target.outputTex },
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
            if (state.sceneGen === dispatchSceneGen && target.useGen === dispatchUseGen) {
                const mapped = new Uint8Array(staging.getMappedRange());
                copyMappedRows(mapped, slot.out, width, height, paddedRow);
                staging.unmap();
                const prev = target.latestFrame;
                target.latestFrame = slot.out;
                if (prev) {
                    slot.out = prev;
                } else {
                    slot.out = target.spareOut;
                    target.spareOut = null;
                }
                state.latestMs = performance.now() - t0;
            } else {
                staging.unmap();
            }
            slot.busy = false;
        }).catch(() => {
            slot.busy = false;
        });
        return true;
    };

    globalThis.progpuRtBrowserTakeFrameInto = (dst) => {
        const t = state.activeTarget;
        if (!t || !t.latestFrame) return 0;
        const frame = t.latestFrame;
        if (dst.byteLength !== frame.byteLength) return 0;
        dst.set(frame);
        t.spareOut = frame;
        t.latestFrame = null;
        return frame.byteLength;
    };

    globalThis.progpuRtBrowserTakeFrame = () => {
        const t = state.activeTarget;
        if (!t || !t.latestFrame) return null;
        const frame = t.latestFrame;
        const copy = new Uint8Array(frame);
        t.spareOut = frame;
        t.latestFrame = null;
        return copy;
    };

    globalThis.progpuRtBrowserLastMs = () => state.latestMs;

    // --- Real-Time UI Ray-Traced Effects Bridge API ---
    globalThis.progpuRtUiEffectInit = (shaderSource) => {
        state.uiShaderSource = shaderSource;
        void initUiEffectPipeline();
    };

    globalThis.progpuRtUiEffectReady = () => state.uiReady;
    globalThis.progpuRtUiEffectFailed = () => state.failed || state.uiFailed;
    globalThis.progpuRtUiEffectPending = () =>
        state.uiSlots[0].busy || state.uiSlots[1].busy || state.uiLatestFrame !== null;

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

        // Select dedicated compute entry point (mode 4 = Ferrofluid Glass Bento, modes 0..3 = UI Cards)
        const modeView = new DataView(uniformBytes.buffer, uniformBytes.byteOffset, 16);
        const isFerro = modeView.getFloat32(12, true) > 3.5;

        const t0 = performance.now();
        state.queue.writeBuffer(state.uiUniformBuf, 0, uniformBytes);
        const encoder = state.device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(isFerro ? state.uiFerroPipeline : state.uiPipeline);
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
            copyMappedRows(mapped, slot.out, width, height, paddedRow);
            staging.unmap();
            const prev = state.uiLatestFrame;
            state.uiLatestFrame = slot.out;
            if (prev) {
                slot.out = prev;
            } else {
                slot.out = state.uiSpareOut;
                state.uiSpareOut = null;
            }
            state.uiLatestMs = performance.now() - t0;
            slot.busy = false;
        }).catch(() => {
            slot.busy = false;
        });
        return true;
    };

    globalThis.progpuRtUiEffectTakeFrameInto = (dst) => {
        const frame = state.uiLatestFrame;
        if (!frame || dst.byteLength !== frame.byteLength) return 0;
        dst.set(frame);
        state.uiSpareOut = frame;
        state.uiLatestFrame = null;
        return frame.byteLength;
    };

    globalThis.progpuRtUiEffectTakeFrame = () => {
        const frame = state.uiLatestFrame;
        if (!frame) return null;
        const copy = new Uint8Array(frame);
        state.uiSpareOut = frame;
        state.uiLatestFrame = null;
        return copy;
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
        if (n.latestFrame) {
            n.spareOut = n.latestFrame;
            n.latestFrame = null;
        }
        if (n.latestCounters) {
            n.spareCntOut = n.latestCounters;
            n.latestCounters = null;
        }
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
        n.latestFrame = null;
        if (n.latestCounters) {
            n.spareCntOut = n.latestCounters;
            n.latestCounters = null;
        }
        for (const slot of n.slots) {
            if (slot.rgba && !slot.busy) slot.rgba.destroy();
            if (slot.cnt && !slot.busy) slot.cnt.destroy();
            slot.rgba = null;
            slot.cnt = null;
            slot.out = null;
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
            slot.out = new Uint8Array(pxBytes);
        }
        n.spareOut = new Uint8Array(pxBytes);
        rebuildNaniteBindGroups();
    }

    async function initNanitePipeline() {
        const n = state.nanite;
        if (!state.ready || !n.shaders || n.ready || n.failed || n.initializing) return;
        n.initializing = true;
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
                dev.createComputePipelineAsync({ layout, compute: { module, entryPoint } });

            const [
                pipeReset,
                pipeCullInstances,
                pipeCullClusters,
                pipeClear,
                pipeSwDepth,
                pipeSwVis,
                pipeHwDepth,
                pipeHwVis,
                pipeHiz,
                pipeShade,
            ] = await Promise.all([
                mk(plCull, modCull, "cs_reset_counters"),
                mk(plCull, modCull, "cs_cull_instances"),
                mk(plCull, modCull, "cs_cull_clusters"),
                mk(plRaster, modRaster, "cs_clear_targets"),
                mk(plRaster, modRaster, "cs_sw_rasterize_depth"),
                mk(plRaster, modRaster, "cs_sw_rasterize_vis"),
                mk(plRaster, modRaster, "cs_hw_rasterize_depth"),
                mk(plRaster, modRaster, "cs_hw_rasterize_vis"),
                mk(plHiz, modHiz, "cs_build_hiz"),
                mk(plShade, modShade, "cs_shade_visbuffer"),
            ]);

            n.pipeReset = pipeReset;
            n.pipeCullInstances = pipeCullInstances;
            n.pipeCullClusters = pipeCullClusters;
            n.pipeClear = pipeClear;
            n.pipeSwDepth = pipeSwDepth;
            n.pipeSwVis = pipeSwVis;
            n.pipeHwDepth = pipeHwDepth;
            n.pipeHwVis = pipeHwVis;
            n.pipeHiz = pipeHiz;
            n.pipeShade = pipeShade;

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
            n.failed = true;
            console.warn("ProGPU Browser WebGPU Nanite init failed:", err);
        } finally {
            n.initializing = false;
        }
    }

    globalThis.progpuNaniteInit = (cull, raster, hiz, shade) => {
        state.nanite.shaders = { cull, raster, hiz, shade };
        void initNanitePipeline();
    };

    globalThis.progpuNaniteReady = () => state.nanite.ready;
    globalThis.progpuNaniteFailed = () => state.failed || state.nanite.failed;
    globalThis.progpuNanitePending = () =>
        state.nanite.slots[0].busy ||
        state.nanite.slots[1].busy ||
        state.nanite.latestFrame !== null;

    globalThis.progpuNaniteUploadScene = (inst, clust, vert, idx, instCount) => {
        if (!state.nanite.ready) {
            state.nanite.pendingScene = {
                inst: new Uint8Array(inst),
                clust: new Uint8Array(clust),
                vert: new Uint8Array(vert),
                idx: new Uint8Array(idx),
                count: instCount >>> 0,
            };
            return false;
        }
        uploadNaniteSceneBuffers(inst, clust, vert, idx, instCount >>> 0);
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
                copyMappedRows(mapped, slot.out, width, height, paddedRow);
                rgbaBuf.unmap();

                const cntMapped = new Uint8Array(cntBuf.getMappedRange());
                slot.cntOut.set(cntMapped.subarray(0, 64));
                cntBuf.unmap();

                const prevFrame = n.latestFrame;
                n.latestFrame = slot.out;
                if (prevFrame) {
                    slot.out = prevFrame;
                } else {
                    slot.out = n.spareOut;
                    n.spareOut = null;
                }

                const prevCnt = n.latestCounters;
                n.latestCounters = slot.cntOut;
                if (prevCnt) {
                    slot.cntOut = prevCnt;
                } else {
                    slot.cntOut = n.spareCntOut;
                    n.spareCntOut = null;
                }

                n.latestMs = performance.now() - t0;
                slot.busy = false;
            })
            .catch(() => {
                slot.busy = false;
            });
        return true;
    };

    globalThis.progpuNaniteTakeFrameInto = (dst) => {
        const n = state.nanite;
        const frame = n.latestFrame;
        if (!frame || dst.byteLength !== frame.byteLength) return 0;
        dst.set(frame);
        n.spareOut = frame;
        n.latestFrame = null;
        return frame.byteLength;
    };

    globalThis.progpuNaniteReadCountersInto = (dst) => {
        const n = state.nanite;
        const cnt = n.latestCounters;
        if (!cnt || dst.byteLength !== cnt.byteLength) return 0;
        dst.set(cnt);
        n.spareCntOut = cnt;
        n.latestCounters = null;
        return cnt.byteLength;
    };

    globalThis.progpuNaniteTakeFrame = () => {
        const n = state.nanite;
        const frame = n.latestFrame;
        if (!frame) return null;
        const copy = new Uint8Array(frame);
        n.spareOut = frame;
        n.latestFrame = null;
        return copy;
    };

    globalThis.progpuNaniteReadCounters = () => {
        const cnt = state.nanite.latestCounters;
        return cnt ? new Uint8Array(cnt) : null;
    };

    globalThis.progpuNaniteLastMs = () => state.nanite.latestMs;

    // =========================================================================
    // Browser WebGPU Hardware 4× MSAA Reverse-Z Wavefront OBJ PBR Renderer
    // =========================================================================
    function createMappedGpuBuffer(usage, bytes) {
        const len = bytes ? bytes.byteLength : 0;
        const size = Math.max(16, Math.ceil(len / 16) * 16);
        const buf = state.device.createBuffer({
            size,
            usage,
            mappedAtCreation: true,
        });
        if (len > 0) {
            new Uint8Array(buf.getMappedRange(), 0, len).set(bytes);
        }
        buf.unmap();
        return buf;
    }

    function createRgbaTexture(width, height, rgbaBytes) {
        const w = Math.max(1, width >>> 0);
        const h = Math.max(1, height >>> 0);
        const tex = state.device.createTexture({
            size: [w, h, 1],
            format: "rgba8unorm",
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        state.queue.writeTexture(
            { texture: tex },
            rgbaBytes,
            { bytesPerRow: w * 4, rowsPerImage: h },
            [w, h, 1]
        );
        return { tex, view: tex.createView() };
    }

    async function initObjGpuPipeline() {
        const o = state.objGpu;
        if (!state.ready || !o.shaderSource || o.ready || o.failed || o.initializing) return;
        o.initializing = true;
        try {
            const dev = state.device;
            const mod = dev.createShaderModule({ code: o.shaderSource });

            o.bglFrame = dev.createBindGroupLayout({
                entries: [
                    {
                        binding: 0,
                        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
                        buffer: { type: "uniform" },
                    },
                ],
            });
            o.bglMat = dev.createBindGroupLayout({
                entries: [
                    { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
                    { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
                    { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
                    { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
                    { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
                ],
            });

            const plMesh = dev.createPipelineLayout({ bindGroupLayouts: [o.bglFrame, o.bglMat] });
            const plFrameOnly = dev.createPipelineLayout({ bindGroupLayouts: [o.bglFrame] });

            // Compact 36-byte packed GPU vertex layout matching `GpuObjVertex`
            const meshVbufLayout = {
                arrayStride: 36,
                stepMode: "vertex",
                attributes: [
                    { format: "float32x3", offset: 0, shaderLocation: 0 },
                    { format: "float32x2", offset: 12, shaderLocation: 1 },
                    { format: "snorm16x4", offset: 20, shaderLocation: 2 },
                    { format: "snorm8x4", offset: 28, shaderLocation: 3 },
                    { format: "unorm8x4", offset: 32, shaderLocation: 4 },
                ],
            };

            const makeMeshPipe = (transparent) =>
                dev.createRenderPipelineAsync({
                    layout: plMesh,
                    vertex: {
                        module: mod,
                        entryPoint: "vs_mesh",
                        buffers: [meshVbufLayout],
                    },
                    primitive: {
                        topology: "triangle-list",
                        frontFace: "ccw",
                        cullMode: "none",
                    },
                    depthStencil: {
                        format: "depth32float",
                        depthWriteEnabled: !transparent,
                        depthCompare: "greater-equal",
                    },
                    multisample: { count: 4 },
                    fragment: {
                        module: mod,
                        entryPoint: "fs_mesh",
                        targets: [
                            {
                                format: "rgba8unorm",
                                blend: transparent
                                    ? {
                                          color: {
                                              srcFactor: "src-alpha",
                                              dstFactor: "one-minus-src-alpha",
                                              operation: "add",
                                          },
                                          alpha: {
                                              srcFactor: "one",
                                              dstFactor: "one-minus-src-alpha",
                                              operation: "add",
                                          },
                                      }
                                    : undefined,
                            },
                        ],
                    },
                });

            const [pipeOpaque, pipeTransparent, pipeFloor, pipeLines] = await Promise.all([
                makeMeshPipe(false),
                makeMeshPipe(true),
                dev.createRenderPipelineAsync({
                    layout: plFrameOnly,
                    vertex: { module: mod, entryPoint: "vs_floor", buffers: [] },
                    primitive: { topology: "triangle-list" },
                    depthStencil: {
                        format: "depth32float",
                        depthWriteEnabled: true,
                        depthCompare: "greater-equal",
                    },
                    multisample: { count: 4 },
                    fragment: {
                        module: mod,
                        entryPoint: "fs_floor",
                        targets: [{ format: "rgba8unorm" }],
                    },
                }),
                dev.createRenderPipelineAsync({
                    layout: plFrameOnly,
                    vertex: {
                        module: mod,
                        entryPoint: "vs_overlay",
                        buffers: [
                            {
                                arrayStride: 32,
                                stepMode: "vertex",
                                attributes: [
                                    { format: "float32x3", offset: 0, shaderLocation: 0 },
                                    { format: "float32x4", offset: 16, shaderLocation: 1 },
                                ],
                            },
                        ],
                    },
                    primitive: { topology: "line-list" },
                    depthStencil: {
                        format: "depth32float",
                        depthWriteEnabled: false,
                        depthCompare: "greater-equal",
                    },
                    multisample: { count: 4 },
                    fragment: {
                        module: mod,
                        entryPoint: "fs_overlay",
                        targets: [
                            {
                                format: "rgba8unorm",
                                blend: {
                                    color: {
                                        srcFactor: "src-alpha",
                                        dstFactor: "one-minus-src-alpha",
                                        operation: "add",
                                    },
                                    alpha: {
                                        srcFactor: "one",
                                        dstFactor: "one-minus-src-alpha",
                                        operation: "add",
                                    },
                                },
                            },
                        ],
                    },
                }),
            ]);

            o.pipeOpaque = pipeOpaque;
            o.pipeTransparent = pipeTransparent;
            o.pipeFloor = pipeFloor;
            o.pipeLines = pipeLines;

            o.frameBuf = dev.createBuffer({
                size: 112,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            });
            o.bgFrame = dev.createBindGroup({
                layout: o.bglFrame,
                entries: [{ binding: 0, resource: { buffer: o.frameBuf } }],
            });

            o.sampler = dev.createSampler({
                addressModeU: "repeat",
                addressModeV: "repeat",
                addressModeW: "repeat",
                magFilter: "linear",
                minFilter: "linear",
                mipmapFilter: "linear",
            });

            const tw = createRgbaTexture(1, 1, new Uint8Array([255, 255, 255, 255]));
            const tn = createRgbaTexture(1, 1, new Uint8Array([128, 128, 255, 255]));
            const tb = createRgbaTexture(1, 1, new Uint8Array([0, 0, 0, 255]));
            o.defaultWhiteView = tw.view;
            o.defaultNormalView = tn.view;
            o.defaultBlackView = tb.view;
            o.defaultTextures = [tw.tex, tn.tex, tb.tex];
            o.ready = true;
        } catch (err) {
            o.failed = true;
            console.warn("ProGPU Browser WebGPU OBJ PBR pipeline init failed:", err);
        } finally {
            o.initializing = false;
        }
    }

    function ensureObjGpuTarget(width, height) {
        const o = state.objGpu;
        if (o.width === width && o.height === height && o.resolveTex) return;
        o.msaaTex?.destroy();
        o.resolveTex?.destroy();
        o.depthTex?.destroy();
        o.latestFrame = null;
        for (const slot of o.slots) {
            if (slot.buf && !slot.busy) slot.buf.destroy();
            slot.buf = null;
            slot.out = null;
            slot.busy = false;
        }
        const dev = state.device;
        o.width = width;
        o.height = height;
        o.paddedRow = Math.ceil((width * 4) / 256) * 256;
        const byteLen = width * height * 4;
        o.msaaTex = dev.createTexture({
            size: [width, height, 1],
            sampleCount: 4,
            format: "rgba8unorm",
            usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
        o.msaaView = o.msaaTex.createView();
        o.resolveTex = dev.createTexture({
            size: [width, height, 1],
            sampleCount: 1,
            format: "rgba8unorm",
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
        o.resolveView = o.resolveTex.createView();
        o.depthTex = dev.createTexture({
            size: [width, height, 1],
            sampleCount: 4,
            format: "depth32float",
            usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
        o.depthView = o.depthTex.createView();
        for (const slot of o.slots) {
            slot.buf = dev.createBuffer({
                size: o.paddedRow * height,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
            slot.out = new Uint8Array(byteLen);
        }
        o.spareOut = new Uint8Array(byteLen);
    }

    globalThis.progpuObjGpuInit = (wgslSource) => {
        state.objGpu.shaderSource = wgslSource;
        void initObjGpuPipeline();
    };

    globalThis.progpuObjGpuReady = () => state.objGpu.ready;
    globalThis.progpuObjGpuFailed = () => state.failed || state.objGpu.failed;
    globalThis.progpuObjGpuAdapterName = () => state.adapterName;

    globalThis.progpuObjGpuClearTextures = () => {
        const o = state.objGpu;
        for (const t of o.sceneTextures) {
            t.tex.destroy();
        }
        o.sceneTextures = [];
    };

    globalThis.progpuObjGpuUploadTexture = (width, height, rgbaBytes) => {
        const o = state.objGpu;
        if (!o.ready) return false;
        o.sceneTextures.push(createRgbaTexture(width, height, rgbaBytes));
        return true;
    };

    globalThis.progpuObjGpuUploadScene = (
        vertices,
        indices,
        materials,
        matTexIndices,
        batches,
        curves,
        points
    ) => {
        const o = state.objGpu;
        if (!o.ready) return false;
        const dev = state.device;
        try {
        o.sceneGen++;

        o.vbuf?.destroy();
        o.ibuf?.destroy();
        o.curvesBuf?.destroy();
        o.pointsBuf?.destroy();
        o.wireBuf?.destroy();
        o.vbuf = null;
        o.ibuf = null;
        o.curvesBuf = null;
        o.curvesCount = 0;
        o.pointsBuf = null;
        o.pointsCount = 0;
        o.wireBuf = null;
        o.wireCount = 0;
        for (const m of o.materials) {
            m.ubuf.destroy();
        }
        o.materials = [];

        const MAT_STRIDE = 128;
        const matCount = Math.floor(materials.byteLength / MAT_STRIDE);
        for (let mi = 0; mi < matCount; mi++) {
            const slice = materials.subarray(mi * MAT_STRIDE, (mi + 1) * MAT_STRIDE);
            const ubuf = createMappedGpuBuffer(GPUBufferUsage.UNIFORM, slice);
            const kdI = matTexIndices[mi * 3];
            const bumpI = matTexIndices[mi * 3 + 1];
            const keI = matTexIndices[mi * 3 + 2];
            const kdView =
                kdI !== 0xffffffff && o.sceneTextures[kdI]
                    ? o.sceneTextures[kdI].view
                    : o.defaultWhiteView;
            const bumpView =
                bumpI !== 0xffffffff && o.sceneTextures[bumpI]
                    ? o.sceneTextures[bumpI].view
                    : o.defaultNormalView;
            const keView =
                keI !== 0xffffffff && o.sceneTextures[keI]
                    ? o.sceneTextures[keI].view
                    : o.defaultBlackView;
            const bg = dev.createBindGroup({
                layout: o.bglMat,
                entries: [
                    { binding: 0, resource: { buffer: ubuf } },
                    { binding: 1, resource: kdView },
                    { binding: 2, resource: bumpView },
                    { binding: 3, resource: keView },
                    { binding: 4, resource: o.sampler },
                ],
            });
            o.materials.push({ ubuf, bg });
        }

        if (vertices.byteLength > 0 && indices.byteLength > 0) {
            o.vbuf = createMappedGpuBuffer(GPUBufferUsage.VERTEX, vertices);
            o.ibuf = createMappedGpuBuffer(GPUBufferUsage.INDEX, indices);
        }

        o.batches = [];
        for (let i = 0; i + 3 < batches.length; i += 4) {
            o.batches.push({
                matIdx: batches[i],
                transparent: batches[i + 1] !== 0,
                firstIndex: batches[i + 2],
                indexCount: batches[i + 3],
            });
        }

        if (curves.byteLength > 0) {
            o.curvesBuf = createMappedGpuBuffer(GPUBufferUsage.VERTEX, curves);
            o.curvesCount = Math.floor(curves.byteLength / 32);
        }
        if (points.byteLength > 0) {
            o.pointsBuf = createMappedGpuBuffer(GPUBufferUsage.VERTEX, points);
            o.pointsCount = Math.floor(points.byteLength / 32);
        }
        if (o.latestFrame) {
            o.spareOut = o.latestFrame;
            o.latestFrame = null;
        }
        return true;
        } catch (err) {
            o.failed = true;
            console.warn("ProGPU Browser WebGPU OBJ scene upload failed:", err);
            return false;
        }
    };

    globalThis.progpuObjGpuUploadWireframe = (wireVerts) => {
        const o = state.objGpu;
        if (!o.ready) return false;
        try {
            o.wireBuf?.destroy();
            o.wireBuf = null;
            o.wireCount = 0;
            if (wireVerts.byteLength > 0) {
                o.wireBuf = createMappedGpuBuffer(GPUBufferUsage.VERTEX, wireVerts);
                o.wireCount = Math.floor(wireVerts.byteLength / 32);
            }
            return true;
        } catch (err) {
            console.warn("ProGPU Browser WebGPU OBJ wireframe upload failed:", err);
            return false;
        }
    };

    globalThis.progpuObjGpuDispatch = (
        frameUniforms,
        width,
        height,
        showFloor,
        showWireframe,
        showCurves,
        showPoints
    ) => {
        const o = state.objGpu;
        if (!o.ready) return false;
        ensureObjGpuTarget(width, height);

        let slotIdx = o.nextSlot;
        if (o.slots[slotIdx].busy) {
            slotIdx = 1 - slotIdx;
            if (o.slots[slotIdx].busy) return false;
        }
        const slot = o.slots[slotIdx];
        o.nextSlot = 1 - slotIdx;

        const t0 = performance.now();
        state.queue.writeBuffer(o.frameBuf, 0, frameUniforms);

        const enc = state.device.createCommandEncoder();
        const pass = enc.beginRenderPass({
            colorAttachments: [
                {
                    view: o.msaaView,
                    resolveTarget: o.resolveView,
                    loadOp: "clear",
                    clearValue: { r: 0.11, g: 0.125, b: 0.155, a: 1.0 },
                    storeOp: "discard",
                },
            ],
            depthStencilAttachment: {
                view: o.depthView,
                depthLoadOp: "clear",
                depthClearValue: 0.0,
                depthStoreOp: "discard",
            },
        });

        pass.setBindGroup(0, o.bgFrame);

        // 1. Opaque Mesh Batches FIRST (populates Reverse-Z depth so hardware Early-Z culls covered floor!)
        const hasMesh = Boolean(o.vbuf && o.ibuf && o.batches.length > 0);
        if (hasMesh) {
            pass.setVertexBuffer(0, o.vbuf);
            pass.setIndexBuffer(o.ibuf, "uint32");
            pass.setPipeline(o.pipeOpaque);
            for (const b of o.batches) {
                if (!b.transparent && o.materials[b.matIdx]) {
                    pass.setBindGroup(1, o.materials[b.matIdx].bg);
                    pass.drawIndexed(b.indexCount, 1, b.firstIndex, 0, 0);
                }
            }
        }

        // 2. Studio Grid Floor SECOND (opaque; Early-Z rejects covered pixels, writes depth before glass!)
        if (showFloor) {
            pass.setPipeline(o.pipeFloor);
            pass.draw(6, 1, 0, 0);
        }

        // 3. Transparent / Glass Batches THIRD
        if (hasMesh) {
            let boundTrans = false;
            for (const b of o.batches) {
                if (b.transparent && o.materials[b.matIdx]) {
                    if (!boundTrans) {
                        pass.setVertexBuffer(0, o.vbuf);
                        pass.setIndexBuffer(o.ibuf, "uint32");
                        pass.setPipeline(o.pipeTransparent);
                        boundTrans = true;
                    }
                    pass.setBindGroup(1, o.materials[b.matIdx].bg);
                    pass.drawIndexed(b.indexCount, 1, b.firstIndex, 0, 0);
                }
            }
        }

        const drawWire = showWireframe && o.wireBuf && o.wireCount > 0;
        const drawCurves = showCurves && o.curvesBuf && o.curvesCount > 0;
        const drawPts = showPoints && o.pointsBuf && o.pointsCount > 0;
        if (drawWire || drawCurves || drawPts) {
            pass.setPipeline(o.pipeLines);
            if (drawWire) {
                pass.setVertexBuffer(0, o.wireBuf);
                pass.draw(o.wireCount, 1, 0, 0);
            }
            if (drawCurves) {
                pass.setVertexBuffer(0, o.curvesBuf);
                pass.draw(o.curvesCount, 1, 0, 0);
            }
            if (drawPts) {
                pass.setVertexBuffer(0, o.pointsBuf);
                pass.draw(o.pointsCount, 1, 0, 0);
            }
        }
        pass.end();

        const staging = slot.buf;
        const paddedRow = o.paddedRow;
        const dispatchGen = o.sceneGen;
        enc.copyTextureToBuffer(
            { texture: o.resolveTex },
            { buffer: staging, bytesPerRow: paddedRow, rowsPerImage: height },
            [width, height, 1]
        );
        state.queue.submit([enc.finish()]);

        slot.busy = true;
        staging
            .mapAsync(GPUMapMode.READ)
            .then(() => {
                if (slot.buf !== staging) {
                    staging.unmap();
                    staging.destroy();
                    return;
                }
                const mapped = new Uint8Array(staging.getMappedRange());
                if (o.sceneGen === dispatchGen) {
                    copyMappedRows(mapped, slot.out, width, height, paddedRow);
                    staging.unmap();
                    const prev = o.latestFrame;
                    o.latestFrame = slot.out;
                    if (prev) {
                        slot.out = prev;
                    } else {
                        slot.out = o.spareOut;
                        o.spareOut = null;
                    }
                    o.latestMs = performance.now() - t0;
                } else {
                    staging.unmap();
                }
                slot.busy = false;
            })
            .catch(() => {
                slot.busy = false;
            });
        return true;
    };

    globalThis.progpuObjGpuTakeFrameInto = (dst) => {
        const o = state.objGpu;
        const frame = o.latestFrame;
        if (!frame || dst.byteLength !== frame.byteLength) return 0;
        dst.set(frame);
        o.spareOut = frame;
        o.latestFrame = null;
        return frame.byteLength;
    };

    globalThis.progpuObjGpuTakeFrame = () => {
        const o = state.objGpu;
        const frame = o.latestFrame;
        if (!frame) return null;
        const copy = new Uint8Array(frame);
        o.spareOut = frame;
        o.latestFrame = null;
        return copy;
    };

    globalThis.progpuObjGpuLastMs = () => state.objGpu.latestMs;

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

        const objBytes = new Uint8Array(await objFile.arrayBuffer());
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
            objBytes,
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
    globalThis.progpuObjPendingObjBytes = () => objImportState.pending?.objBytes ?? null;
    globalThis.progpuObjPendingObjText = () => "";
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
