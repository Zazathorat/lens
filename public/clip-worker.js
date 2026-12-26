// Lens CLIP worker: runs entirely in the browser, off the main thread.
// Loads transformers.js from a CDN so the app ships no heavy ML deps in its bundle.
import {
  env,
  AutoTokenizer,
  AutoProcessor,
  CLIPTextModelWithProjection,
  CLIPVisionModelWithProjection,
  RawImage,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

env.allowLocalModels = false;
env.useBrowserCache = true; // model weights are cached by the browser Cache API after first visit
// With COOP/COEP (see next.config.ts) the page is cross-origin isolated, so WASM can run multithreaded.
const THREADS = self.crossOriginIsolated ? Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) - 1)) : 1;
if (env.backends?.onnx?.wasm) env.backends.onnx.wasm.numThreads = THREADS;

const MODEL_ID = "Xenova/clip-vit-base-patch32";
const SHORT_EDGE = 224; // CLIP input; we pre-shrink big photos before the processor
const THUMB = 360;

let tokenizer, processor, textModel, visionModel;
let device = "wasm";
let dtype = "q8";

const post = (msg, transfer) => self.postMessage(msg, transfer || []);

async function pickDevice(pref) {
  if (pref === "wasm") return "wasm";
  try {
    if (!("gpu" in navigator)) return "wasm";
    const adapter = await navigator.gpu.requestAdapter();
    return adapter ? "webgpu" : "wasm";
  } catch {
    return "wasm";
  }
}

async function loadModels(pref) {
  const t0 = performance.now();
  device = await pickDevice(pref);
  dtype = device === "webgpu" ? "fp16" : "q8";
  let lastPost = 0;
  const progress_callback = (p) => {
    if (p.status === "progress" || p.status === "done") {
      const now = performance.now();
      if (p.status === "progress" && now - lastPost < 120) return; // throttle UI updates
      lastPost = now;
      post({ type: "progress", file: p.file, loaded: p.loaded ?? 0, total: p.total ?? 0, status: p.status });
    }
  };
  const load = async (dev, dt) => {
    [tokenizer, processor, textModel, visionModel] = await Promise.all([
      AutoTokenizer.from_pretrained(MODEL_ID, { progress_callback }),
      AutoProcessor.from_pretrained(MODEL_ID, { progress_callback }),
      CLIPTextModelWithProjection.from_pretrained(MODEL_ID, { device: dev, dtype: dt, progress_callback }),
      CLIPVisionModelWithProjection.from_pretrained(MODEL_ID, { device: dev, dtype: dt, progress_callback }),
    ]);
  };
  try {
    await load(device, dtype);
    // smoke test: some GPUs load fine but fail at first inference
    await embedTexts(["a photo"]);
  } catch (err) {
    if (device === "wasm") throw err;
    console.warn("[lens] WebGPU failed, falling back to WASM", err);
    device = "wasm";
    dtype = "q8";
    await load(device, dtype);
  }
  return { device, dtype, threads: device === "wasm" ? THREADS : undefined, ms: performance.now() - t0 };
}

function rows(tensor) {
  const [n, d] = tensor.dims;
  const data = tensor.data;
  const out = [];
  for (let r = 0; r < n; r++) {
    const v = new Float32Array(d);
    let s = 0;
    for (let i = 0; i < d; i++) {
      v[i] = data[r * d + i];
      s += v[i] * v[i];
    }
    s = Math.sqrt(s) || 1;
    for (let i = 0; i < d; i++) v[i] /= s;
    out.push(v);
  }
  return out;
}

async function embedTexts(texts) {
  // Padding every query to CLIP's 77-token context was measured and gave no steady-state win,
  // so batches are padded only to their longest member.
  const inputs = tokenizer(texts, { padding: true, truncation: true });
  const { text_embeds } = await textModel(inputs);
  return rows(text_embeds);
}

// Decode + shrink in one step (createImageBitmap resizes during decode), and make a thumbnail.
async function prepare(blob, wantThumb) {
  const bmp = await createImageBitmap(blob);
  const scale = SHORT_EDGE / Math.min(bmp.width, bmp.height);
  const w = Math.max(1, Math.round(bmp.width * Math.min(1, scale)));
  const h = Math.max(1, Math.round(bmp.height * Math.min(1, scale)));
  const c = new OffscreenCanvas(w, h);
  const ctx = c.getContext("2d");
  ctx.drawImage(bmp, 0, 0, w, h);
  const { data } = ctx.getImageData(0, 0, w, h);
  const image = new RawImage(new Uint8ClampedArray(data), w, h, 4).rgb();
  let thumb = null;
  if (wantThumb) {
    const ts = Math.min(1, THUMB / Math.max(bmp.width, bmp.height));
    const tw = Math.max(1, Math.round(bmp.width * ts));
    const th = Math.max(1, Math.round(bmp.height * ts));
    const tc = new OffscreenCanvas(tw, th);
    tc.getContext("2d").drawImage(bmp, 0, 0, tw, th);
    thumb = await tc.convertToBlob({ type: "image/webp", quality: 0.8 });
  }
  const meta = { width: bmp.width, height: bmp.height };
  bmp.close();
  return { image, thumb, meta };
}

async function embedImages(items) {
  const tDecode0 = performance.now();
  const prepared = await Promise.all(items.map((it) => prepare(it.blob, it.thumb).catch((e) => ({ error: String(e) }))));
  const decodeMs = performance.now() - tDecode0;
  const ok = prepared.map((p, i) => [p, i]).filter(([p]) => !p.error);
  const t0 = performance.now();
  let vecs = [];
  if (ok.length) {
    const inputs = await processor(ok.map(([p]) => p.image));
    const { image_embeds } = await visionModel(inputs);
    vecs = rows(image_embeds);
  }
  const inferMs = performance.now() - t0;
  const results = items.map((it) => ({ id: it.id, error: "decode failed" }));
  ok.forEach(([p, i], j) => {
    results[i] = { id: items[i].id, vec: vecs[j], thumb: p.thumb, width: p.meta.width, height: p.meta.height };
  });
  return { results, decodeMs, inferMs };
}

let umapMod = null;
async function project(data, n, dim, method) {
  if (method === "umap" && n >= 8) {
    umapMod = umapMod || (await import("https://cdn.jsdelivr.net/npm/umap-js@1.4.0/+esm"));
    const rowsArr = [];
    for (let r = 0; r < n; r++) rowsArr.push(Array.from(data.subarray(r * dim, (r + 1) * dim)));
    let seed = 7;
    const random = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
    const umap = new umapMod.UMAP({
      nComponents: 2,
      nNeighbors: Math.max(2, Math.min(15, Math.floor(n / 3))),
      minDist: 0.15,
      spread: 1.0,
      random,
    });
    const emb = umap.fit(rowsArr);
    const out = new Float32Array(n * 2);
    emb.forEach((p, r) => {
      out[2 * r] = p[0];
      out[2 * r + 1] = p[1];
    });
    return out;
  }
  return null; // caller falls back to PCA
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === "load") {
      const info = await loadModels(msg.device);
      post({ type: "ready", ...info });
    } else if (msg.type === "embedText") {
      const t0 = performance.now();
      const vecs = await embedTexts(msg.texts);
      post({ type: "textEmbeds", reqId: msg.reqId, vecs, ms: performance.now() - t0 });
    } else if (msg.type === "embedImages") {
      const { results, decodeMs, inferMs } = await embedImages(msg.items);
      post({ type: "imageEmbeds", reqId: msg.reqId, results, decodeMs, inferMs });
    } else if (msg.type === "project") {
      const t0 = performance.now();
      const xy = await project(msg.data, msg.n, msg.dim, msg.method);
      post({ type: "projected", reqId: msg.reqId, xy, ms: performance.now() - t0 });
    }
  } catch (err) {
    post({ type: "error", reqId: msg.reqId, message: err && err.message ? err.message : String(err) });
  }
};
