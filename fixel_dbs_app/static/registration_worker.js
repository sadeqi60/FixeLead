import { initRustWasm, pairCalls } from "./wasm/fixelead_wasm.js";

const ready = initRustWasm();
ready.catch(() => {}); // reported by the first job
let held = new Map();

onmessage = async ({ data: { id, call, vols, args } }) => {
  // Before the first await, so that jobs see the scans in the order they were sent
  held = new Map(vols.map(({ key, vol }) => [key, vol ?? held.get(key)]));
  const [a, b] = vols.map((v) => held.get(v.key));
  try {
    await ready;
    postMessage({ id, result: pairCalls[call](a, b, args) });
  } catch (err) {
    postMessage({ id, error: err.message });
  }
};
