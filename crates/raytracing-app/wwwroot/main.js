import { FerroExports } from "./ferroui.js";
import { loadModule } from "./ferroui-loader.js";
import { installRayTracingWebGpuBridge } from "./rt-webgpu-bridge.js";

const splash = document.querySelector(".ferroui-splash");
const message = document.getElementById("loading-message");
const errors = [];
globalThis.ferroRayTracingErrors = errors;

function reportError(error) {
    const detail = error?.stack || error?.message || String(error);
    errors.push(detail);
    console.error("FerroUI RayTracing", error);
    splash.classList.remove("splash-close");
    splash.classList.add("failed");
    message.textContent = "Ray Tracing Studio could not start";
    const output = document.getElementById("loading-error");
    output.hidden = false;
    output.textContent = detail;
}

try {
    installRayTracingWebGpuBridge();
    const loaded = await loadModule({
        script: "./raytracing-app.js",
        element: document.getElementById("out"),
    });
    if (!loaded) {
        throw new Error("The browser could not initialize the WebAssembly runtime.");
    }
    message.textContent = "Starting ProGPU WebGPU renderer";
    const runtime = await loaded.createRuntime();
    FerroExports.attach(runtime);
    globalThis.ferroRayTracing = runtime;
    runtime.runMain(globalThis.location.search);
    globalThis.ferroRayTracingReady = true;
    globalThis.dispatchEvent(new CustomEvent("ferroraytracing-ready"));
} catch (error) {
    reportError(error);
}
