// Runs the engine calls that work on a pair of scans in background workers, so the page stays responsive and
// alignment and brain mapping can run at the same time. Where there are no web workers (Node) they run in place.
import { initRustWasm, pairCalls } from "./wasm/fixelead_wasm.js";

const lanes = new Map();
const keys = new WeakMap();
let nextKey = 1;

function keyOf(vol) {
  if (!keys.has(vol)) keys.set(vol, nextKey++);
  return keys.get(vol);
}

function makeLane() {
  const worker = new Worker(new URL("./registration_worker.js?v=1", import.meta.url), { type: "module" });
  const lane = { worker, pending: new Map(), sent: [], nextId: 1 };
  worker.onmessage = ({ data }) => {
    const job = lane.pending.get(data.id);
    lane.pending.delete(data.id);
    if (data.error) job.reject(new Error(data.error));
    else job.resolve(data.result);
  };
  return lane;
}

function closeLane(name, message) {
  const lane = lanes.get(name);
  lanes.delete(name);
  lane.worker.terminate();
  for (const job of lane.pending.values()) job.reject(new Error(message));
}

/** Runs `pairCalls[call](a, b, args)` in the worker called `lane`. Calls in one lane run one after another. */
export async function runPair(lane, call, a, b, args) {
  if (typeof Worker === "undefined") {
    await initRustWasm();
    return pairCalls[call](a, b, args);
  }
  if (!lanes.has(lane)) {
    lanes.set(lane, makeLane());
    lanes.get(lane).worker.onerror = (e) => closeLane(lane, `Calculation worker failed: ${e.message || "could not start"}`);
  }
  const { worker, pending } = lanes.get(lane);
  const entry = lanes.get(lane);
  // The worker keeps the last pair it was given, so only new scans are copied
  const vols = [a, b].map((v) => {
    const key = keyOf(v);
    if (entry.sent.includes(key)) return { key };
    const { shape, spacing, affine, data, order, p2, p98, min, max, isTemplate } = v;
    return { key, vol: { shape, spacing, affine, data, order, p2, p98, min, max, isTemplate } };
  });
  entry.sent = vols.map((v) => v.key);
  const id = entry.nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, call, vols, args });
  });
}
