// ---- Unified ONNX Runtime WebGPU Loader for CerebNet, uniGradICON, ACAPULCO ----
const _onnxSessionCache = new Map();

export async function runAuxOnnxWebGPU(onnxBuffer, inputTensorData, inputShape, onProgress = () => {}) {
  const ort = await import("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.webgpu.min.mjs");
  if (ort.env && ort.env.wasm) ort.env.wasm.proxy = true;
  const hasGpu = typeof navigator !== "undefined" && Boolean(navigator.gpu);
  const epList = hasGpu ? ["webgpu", "wasm"] : ["wasm"];
  const key = `${onnxBuffer.byteLength}_${hasGpu ? "gpu" : "wasm"}`;

  let session = _onnxSessionCache.get(key);
  let epUsed = hasGpu ? "WebGPU" : "WASM";
  if (!session) {
    onProgress(`Compiling ONNX model on ${epUsed}...`);
    try {
      session = await ort.InferenceSession.create(new Uint8Array(onnxBuffer), { executionProviders: epList });
    } catch (_) {
      epUsed = "WASM";
      session = await ort.InferenceSession.create(new Uint8Array(onnxBuffer), { executionProviders: ["wasm"] });
    }
    _onnxSessionCache.set(key, session);
  }
  const inName = session.inputNames[0];
  const outName = session.outputNames[0];
  const res = await session.run({ [inName]: new ort.Tensor("float32", inputTensorData, inputShape) });
  return { data: res[outName].data, dims: res[outName].dims, epUsed };
}
