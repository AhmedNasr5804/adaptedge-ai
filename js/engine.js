// Inference engine worker. Everything inside the agent's timed region that costs CPU runs here:
// the CPU-availability probe, image-quality perception, preprocessing (CLAHE / resize / normalise) and
// ONNX Runtime Web inference. Load workers run at the same thread priority as this worker, so
// contention from the CPU-load slider is real for every timed step. (Chromium keeps the page's main
// thread at a higher priority, so main-thread timing would not see the load.)
import * as ort from "../vendor/ort/ort.wasm.min.mjs";
const ops = await import("./imageops.js" + location.search);   // same build version as this worker

const sessions = {};
let img = null;

function softmaxPos(z) { const m = Math.max(z[0], z[1]); const a = Math.exp(z[0] - m), b = Math.exp(z[1] - m); return b / (a + b); }

const handlers = {
  async init({ wasmPaths, wasmBinary, models }) {
    ort.env.wasm.wasmPaths = wasmPaths; ort.env.wasm.numThreads = 1;
    if (wasmBinary) ort.env.wasm.wasmBinary = wasmBinary;   // downloaded once by the page (with progress)
    for (const m of models) sessions[m.file] = await ort.InferenceSession.create(m.bytes || m.url, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    return { loaded: Object.keys(sessions) };
  },
  setImage({ w, h, d }) { img = { w, h, d }; return true; },
  probe() { return ops.loadProbe(); },
  // Bring the core to its working clock before measuring: an idle laptop core is often parked at a low
  // frequency (or on an efficiency core), which a 1 ms probe would misread as CPU contention.
  warm({ ms = 30 } = {}) { const t0 = performance.now(); let n = 0; while (performance.now() - t0 < ms) { ops.loadProbe(); n++; } return n; },
  probeMedian({ n = 5 } = {}) { const v = []; for (let i = 0; i < n; i++) v.push(ops.loadProbe()); v.sort((a, b) => a - b); return v[Math.floor(n / 2)]; },
  features() { return ops.qualityFeatures(img); },
  async exec({ size, enhance, file }) {
    const t0 = performance.now();
    const x = enhance ? ops.claheLab(img) : img;
    const data = ops.toTensorData(x, size);
    const t1 = performance.now();
    const out = await sessions[file].run({ input: new ort.Tensor("float32", data, [1, 3, size, size]) });
    const t2 = performance.now();
    const p = softmaxPos(out.logits.data);
    return { prob_defect: p, preprocess_ms: t1 - t0, inference_ms: t2 - t1, worker_ms: performance.now() - t0 };
  },
};

onmessage = async e => {
  const { id, op, args } = e.data;
  try { postMessage({ id, ok: true, result: await handlers[op](args || {}) }); }
  catch (err) { postMessage({ id, ok: false, error: String(err && err.message || err) }); }
};
