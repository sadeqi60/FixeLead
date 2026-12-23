// Runs the VTA engine off the main thread. The page keeps one worker for the displayed VTA and a second one
// for the accuracy check, so scoring methods never holds up the sliders.
import {
  VTA_METHODS, axonBoundary, boundaryScalar, compareVta, equivRadius, initVta, leadKey, makeContext, methodScalar, surfaceMesh, vtaVolume,
} from "./vta_engine.js";

const ready = initVta();
const contexts = new Map();
function contextFor(spec) {
  const key = leadKey(spec);
  let ctx = contexts.get(key);
  if (!ctx) {
    ctx = makeContext(spec);
    if (contexts.size > 2) {
      const [oldest, old] = contexts.entries().next().value;
      old.free();
      contexts.delete(oldest);
    }
    contexts.set(key, ctx);
  }
  return ctx;
}

function estimate({ spec, stim, method }) {
  const ctx = contextFor(spec);
  const scalar = method === "axon" ? boundaryScalar(ctx.box, axonBoundary(ctx.field, stim)) : methodScalar(method, ctx, stim);
  const mesh = surfaceMesh(ctx.box, scalar);
  const { volume, clipped } = vtaVolume(ctx.box, scalar);
  return { box: ctx.box, scalar, mesh, volume, clipped, radius: equivRadius(volume) };
}

function compare({ spec, stim }, onProgress) {
  const ctx = contextFor(spec);
  const ref = boundaryScalar(ctx.box, axonBoundary(ctx.field, stim, { onProgress }));
  const own = vtaVolume(ctx.box, ref);
  const refRadius = equivRadius(own.volume);
  const rows = VTA_METHODS.map((m) => {
    const c = compareVta(ctx.box, methodScalar(m.id, ctx, stim), ref);
    return { id: m.id, dice: c.dice, volume: c.volume, volErrPct: c.volErrPct, radErrMm: equivRadius(c.volume) - refRadius };
  }).sort((a, b) => b.dice - a.dice);
  return { rows, refVolume: own.volume, refRadius, clipped: own.clipped, mesh: surfaceMesh(ctx.box, ref) };
}

self.onmessage = async ({ data }) => {
  try {
    await ready;
    if (data.type === "estimate") {
      const r = estimate(data);
      self.postMessage({ id: data.id, ok: true, result: r }, [r.scalar.buffer, r.mesh.positions.buffer, r.mesh.indices.buffer]);
    } else {
      const r = compare(data, (p) => self.postMessage({ id: data.id, progress: p }));
      self.postMessage({ id: data.id, ok: true, result: r }, [r.mesh.positions.buffer, r.mesh.indices.buffer]);
    }
  } catch (err) {
    self.postMessage({ id: data.id, ok: false, error: err.message });
  }
};
