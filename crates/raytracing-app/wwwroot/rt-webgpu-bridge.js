// Browser WebGPU Compute SAH-BVH ray tracing bridge for FerroUI/RayTracing.
// Executes ProGPU's exact canonical `RayTracingComputeBvh.wgsl` directly on the browser's GPU
// with double-buffered async staging readback so the FerroUI UI stays 60fps responsive.

export function installRayTracingWebGpuBridge() {
    const state = {
        ready: false,
        failed: false,
        adapterName: "WebGPU (initializing)",
        device: null,
        queue: null,
        pipeline: null,
        bgl: null,
        uniformBuf: null,
        bvhBuf: null,
        triBuf: null,
        matBuf: null,
        lightBuf: null,
        accumBuf: null,
        outputTex: null,
        outputView: null,
        stagingBuf: null,
        width: 0,
        height: 0,
        paddedRow: 0,
        pendingReadback: false,
        latestFrame: null,
        latestWidth: 0,
        latestHeight: 0,
        latestMs: 0,
        shaderSource: null,
        pendingScene: null,
    };

    async function ensureDevice(shaderSource) {
        if (state.ready || state.failed) return;
        if (!navigator.gpu) {
            state.failed = true;
            state.adapterName = "CPU Reference (no WebGPU in browser)";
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
                    { binding: 6, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: "rgba8unorm", viewDimension: "2d" } },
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
        } catch (err) {
            console.warn("ProGPU Browser WebGPU RT fallback to CPU:", err);
            state.failed = true;
            state.adapterName = "CPU Reference (WebGPU compute unavailable)";
        }
    }

    function createStorageBuffer(bytes) {
        const padded = Math.max(32, (bytes.byteLength + 15) & ~15);
        const buf = state.device.createBuffer({
            size: padded,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        state.queue.writeBuffer(buf, 0, bytes);
        return buf;
    }

    function uploadSceneBuffers(bvh, tris, mats, lights) {
        state.bvhBuf?.destroy();
        state.triBuf?.destroy();
        state.matBuf?.destroy();
        state.lightBuf?.destroy();
        state.bvhBuf = createStorageBuffer(bvh);
        state.triBuf = createStorageBuffer(tris);
        state.matBuf = createStorageBuffer(mats);
        state.lightBuf = createStorageBuffer(lights);
        state.latestFrame = null;
    }

    function ensureTarget(width, height) {
        if (state.width === width && state.height === height && state.outputTex) return;
        state.outputTex?.destroy();
        state.accumBuf?.destroy();
        if (state.stagingBuf && !state.pendingReadback) {
            state.stagingBuf.destroy();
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
        state.stagingBuf = state.device.createBuffer({
            size: state.paddedRow * height,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        state.pendingReadback = false;
    }

    globalThis.progpuRtBrowserInit = (shaderSource) => {
        state.shaderSource = shaderSource;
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

    globalThis.progpuRtBrowserDispatch = (uniformBytes, width, height) => {
        if (!state.ready || !state.bvhBuf || state.pendingReadback) return false;
        ensureTarget(width, height);
        const t0 = performance.now();
        state.queue.writeBuffer(state.uniformBuf, 0, uniformBytes);
        const bg = state.device.createBindGroup({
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
        const encoder = state.device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(state.pipeline);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8), 1);
        pass.end();
        const staging = state.stagingBuf;
        const paddedRow = state.paddedRow;
        encoder.copyTextureToBuffer(
            { texture: state.outputTex },
            { buffer: staging, bytesPerRow: paddedRow, rowsPerImage: height },
            [width, height, 1]
        );
        state.queue.submit([encoder.finish()]);
        state.pendingReadback = true;
        staging.mapAsync(GPUMapMode.READ).then(() => {
            const mapped = new Uint8Array(staging.getMappedRange());
            const out = new Uint8Array(width * height * 4);
            const rowBytes = width * 4;
            for (let y = 0; y < height; y++) {
                out.set(mapped.subarray(y * paddedRow, y * paddedRow + rowBytes), y * rowBytes);
            }
            staging.unmap();
            state.latestFrame = out;
            state.latestWidth = width;
            state.latestHeight = height;
            state.latestMs = performance.now() - t0;
            state.pendingReadback = false;
        }).catch(() => {
            state.pendingReadback = false;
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
}
