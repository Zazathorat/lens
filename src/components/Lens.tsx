"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ClipClient, type Device, type LoadProgress } from "@/lib/clip-client";
import { cache, type StoredItem } from "@/lib/db";
import { EXAMPLE_QUERIES, LABELS, prompt } from "@/lib/labels";
import { VectorIndex, pca2d, rescale2d, softmax, type Hit } from "@/lib/vector";
import credits from "@/lib/demo-credits.json";
import EmbeddingMap, { colorFor, type MapPoint } from "./EmbeddingMap";

const MODEL = "clip-vit-base-patch32";
const DIM = 512;
const BATCH = 8;
const TOP_K = 30;

type Tag = { label: string; p: number };
type Item = {
  id: string;
  source: "demo" | "user";
  name: string;
  url: string;
  tags: Tag[];
  author?: string;
  sourceUrl?: string;
};
type Phase = "boot" | "model" | "indexing" | "ready" | "error";
type QueryInfo =
  | { kind: "text"; text: string }
  | { kind: "similar"; id: string }
  | { kind: "image"; url: string };
type Latency = { embedMs: number; searchMs: number; n: number };
type IndexStats = { done: number; total: number; cached: number; startedAt: number; ips: number; inferIps: number };
type Bench = { textEmbedP50: number; searchP50: number; search10kP50: number; n: number };

const demoCredits = credits as { id: string; src: string; author: string; source: string }[];
const median = (a: number[]) => {
  const s = [...a].sort((x, y) => x - y);
  return s.length ? s[Math.floor(s.length / 2)] : 0;
};
const isImage = (f: File) => /^image\/(jpeg|png|webp|gif|bmp|avif)$/i.test(f.type) || /\.(jpe?g|png|webp|gif|bmp|avif)$/i.test(f.name);

export default function Lens() {
  const client = useRef<ClipClient | null>(null);
  const index = useRef(new VectorIndex(DIM, 512));
  const labelVecs = useRef<Float32Array[] | null>(null);
  const queue = useRef<Promise<void>>(Promise.resolve());

  const [phase, setPhase] = useState<Phase>("boot");
  const [error, setError] = useState<string | null>(null);
  const [device, setDevice] = useState<{ device: Device; dtype: string; ms: number; threads?: number } | null>(null);
  const [dl, setDl] = useState<Record<string, LoadProgress>>({});
  const [items, setItems] = useState<Map<string, Item>>(new Map());
  const [stats, setStats] = useState<IndexStats | null>(null);
  const [query, setQuery] = useState("");
  const [active, setActive] = useState<QueryInfo | null>(null);
  const [hits, setHits] = useState<Hit[] | null>(null);
  const [allScores, setAllScores] = useState<Map<string, number> | null>(null);
  const [latency, setLatency] = useState<Latency | null>(null);
  const [view, setView] = useState<"grid" | "map">("grid");
  const [tagFilter, setTagFilter] = useState<string | null>(null);
  const [mapMethod, setMapMethod] = useState<"umap" | "pca">("umap");
  const [xy, setXy] = useState<{ ids: string[]; xy: Float32Array; ms: number } | null>(null);
  const [projecting, setProjecting] = useState(false);
  const [bench, setBench] = useState<Bench | null>(null);
  const [benching, setBenching] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [detail, setDetail] = useState<string | null>(null);
  const [version, setVersion] = useState(0); // bumps when the index changes

  const tagsFor = useCallback((vec: Float32Array): Tag[] => {
    const L = labelVecs.current;
    if (!L) return [];
    const logits = L.map((l) => {
      let s = 0;
      for (let i = 0; i < DIM; i++) s += l[i] * vec[i];
      return s * 100; // CLIP logit scale
    });
    const p = softmax(logits);
    return Array.from(p)
      .map((pp, i) => ({ label: LABELS[i], p: pp }))
      .sort((a, b) => b.p - a.p)
      .filter((t, i) => (i === 0 ? t.p > 0.08 : t.p > 0.15))
      .slice(0, 3);
  }, []);

  /** Embed a list of images in batches, update index/cache/UI and measure throughput. */
  const indexBlobs = useCallback(
    (jobs: { id: string; source: "demo" | "user"; name: string; url?: string; getBlob: () => Promise<Blob>; extra?: Partial<Item> }[]) => {
      const run = async () => {
        const c = client.current!;
        const todo = jobs.filter((j) => !index.current.has(j.id));
        const cachedCount = jobs.length - todo.length;
        if (!todo.length) return;
        setPhase("indexing");
        const startedAt = performance.now();
        let inferTotal = 0;
        let done = 0;
        setStats({ done: 0, total: todo.length, cached: cachedCount, startedAt, ips: 0, inferIps: 0 });
        for (let b = 0; b < todo.length; b += BATCH) {
          const batch = todo.slice(b, b + BATCH);
          const blobs = await Promise.all(batch.map((j) => j.getBlob().catch(() => null)));
          const valid = batch.map((j, i) => ({ j, blob: blobs[i] })).filter((x) => x.blob) as { j: (typeof batch)[number]; blob: Blob }[];
          const { results, inferMs } = await c.embedImages(valid.map(({ j, blob }) => ({ id: j.id, blob, thumb: j.source === "user" })));
          inferTotal += inferMs;
          const toStore: StoredItem[] = [];
          const newItems: Item[] = [];
          results.forEach((r, i) => {
            if (!r.vec) return;
            const { j } = valid[i];
            index.current.add(j.id, r.vec);
            const url = j.url ?? (r.thumb ? URL.createObjectURL(r.thumb) : "");
            newItems.push({ id: j.id, source: j.source, name: j.name, url, tags: tagsFor(r.vec), ...j.extra });
            toStore.push({ key: `${MODEL}:${j.id}`, id: j.id, source: j.source, name: j.name, vec: r.vec, thumb: r.thumb ?? null, width: r.width, height: r.height, addedAt: Date.now() });
          });
          done += batch.length;
          cache.putMany(toStore).catch(() => {});
          setItems((prev) => {
            const m = new Map(prev);
            for (const it of newItems) m.set(it.id, it);
            return m;
          });
          const el = (performance.now() - startedAt) / 1000;
          setStats({ done, total: todo.length, cached: cachedCount, startedAt, ips: done / el, inferIps: (done / inferTotal) * 1000 });
          setVersion((v) => v + 1);
        }
        setPhase("ready");
      };
      queue.current = queue.current.then(run).catch((e) => {
        setError(String(e?.message ?? e));
        setPhase("error");
      });
      return queue.current;
    },
    [tagsFor],
  );

  // boot: load model, restore cache, index demo gallery
  useEffect(() => {
    let cancelled = false;
    const c = new ClipClient();
    client.current = c;
    (async () => {
      try {
        const params = new URLSearchParams(location.search);
        const pref = (params.get("device") as Device | null) ?? undefined;
        const stored = await cache.all();
        setPhase("model");
        const info = await c.load((p) => setDl((d) => ({ ...d, [p.file]: p })), pref);
        if (cancelled) return;
        setDevice(info);
        const { vecs } = await c.embedText(LABELS.map(prompt));
        labelVecs.current = vecs;

        const restored: Item[] = [];
        for (const s of stored) {
          if (!s.key.startsWith(MODEL + ":")) continue;
          index.current.add(s.id, s.vec);
          const demo = demoCredits.find((d) => `demo:${d.id}` === s.id);
          if (s.source === "demo" && !demo) continue;
          restored.push({
            id: s.id,
            source: s.source,
            name: s.name,
            url: demo ? demo.src : s.thumb ? URL.createObjectURL(s.thumb) : "",
            tags: tagsFor(s.vec),
            author: demo?.author,
            sourceUrl: demo?.source,
          });
        }
        setItems(new Map(restored.map((r) => [r.id, r])));
        setVersion((v) => v + 1);
        setPhase("ready");
        await indexBlobs(
          demoCredits.map((d) => ({
            id: `demo:${d.id}`,
            source: "demo" as const,
            name: `Photo by ${d.author}`,
            url: d.src,
            getBlob: () => fetch(d.src).then((r) => r.blob()),
            extra: { author: d.author, sourceUrl: d.source },
          })),
        );
      } catch (e) {
        setError(String((e as Error)?.message ?? e));
        setPhase("error");
      }
    })();
    return () => {
      cancelled = true;
      c.terminate();
    };
  }, [indexBlobs, tagsFor]);

  const addFiles = useCallback(
    (files: FileList | File[]) => {
      const list = Array.from(files).filter(isImage);
      if (!list.length || !client.current) return;
      indexBlobs(
        list.map((f) => ({
          id: `user:${f.name}:${f.size}:${f.lastModified}`,
          source: "user" as const,
          name: f.webkitRelativePath || f.name,
          getBlob: async () => f,
        })),
      );
    },
    [indexBlobs],
  );

  const runSearch = useCallback(async (q: QueryInfo, vecPromise: () => Promise<{ vec: Float32Array; ms: number }>, exclude?: string) => {
    if (!index.current.size) return;
    const { vec, ms } = await vecPromise();
    const t0 = performance.now();
    const res = index.current.search(vec, TOP_K, exclude ? new Set([exclude]) : undefined);
    const searchMs = performance.now() - t0;
    const { ids } = index.current.matrix();
    const full = index.current.scores(vec);
    setAllScores(new Map(ids.map((id, i) => [id, full[i]])));
    setActive(q);
    setHits(res);
    setLatency({ embedMs: ms, searchMs, n: index.current.size });
  }, []);

  const searchText = useCallback(
    (text: string) => {
      const t = text.trim();
      if (!t || !client.current || !labelVecs.current) return;
      setTagFilter(null);
      runSearch({ kind: "text", text: t }, async () => {
        const t0 = performance.now();
        const { vecs } = await client.current!.embedText([t]);
        return { vec: vecs[0], ms: performance.now() - t0 };
      });
    },
    [runSearch],
  );

  const findSimilar = useCallback(
    (id: string) => {
      const v = index.current.get(id);
      if (!v) return;
      setTagFilter(null);
      setQuery("");
      setDetail(null);
      runSearch({ kind: "similar", id }, async () => ({ vec: v, ms: 0 }), id);
      window.scrollTo({ top: 0, behavior: "smooth" });
    },
    [runSearch],
  );

  const searchByImage = useCallback(
    async (file: File) => {
      if (!client.current || !isImage(file)) return;
      const url = URL.createObjectURL(file);
      setQuery("");
      setTagFilter(null);
      runSearch({ kind: "image", url }, async () => {
        const t0 = performance.now();
        const { results } = await client.current!.embedImages([{ id: "query", blob: file }]);
        if (!results[0]?.vec) throw new Error("Could not read that image");
        return { vec: results[0].vec, ms: performance.now() - t0 };
      });
    },
    [runSearch],
  );

  // debounce typing
  useEffect(() => {
    if (!query.trim()) return;
    const h = setTimeout(() => searchText(query), 350);
    return () => clearTimeout(h);
  }, [query, searchText]);

  // 2D projection, recomputed when the index changes (debounced) or the method switches
  useEffect(() => {
    if (view !== "map" || phase === "indexing") return;
    const n = index.current.size;
    if (!n || !client.current) return;
    let stale = false;
    const h = setTimeout(async () => {
      setProjecting(true);
      const { ids, data } = index.current.matrix();
      const t0 = performance.now();
      let out: Float32Array | null = null;
      if (mapMethod === "umap") {
        try {
          out = (await client.current!.project(data, n, DIM, "umap")).xy;
        } catch {
          out = null;
        }
      }
      const res = out ? rescale2d(out) : pca2d(data, n, DIM);
      if (!stale) setXy({ ids, xy: res, ms: performance.now() - t0 });
      setProjecting(false);
    }, 150);
    return () => {
      stale = true;
      clearTimeout(h);
    };
  }, [view, version, mapMethod, phase]);

  const runBench = useCallback(async () => {
    const c = client.current;
    if (!c || !index.current.size) return;
    setBenching(true);
    const qs = [...EXAMPLE_QUERIES, "a red car", "people at the beach", "a bowl of fruit", "a quiet road"];
    await c.embedText(["warm up"]);
    const emb: number[] = [];
    const srch: number[] = [];
    for (const q of qs) {
      const t0 = performance.now();
      const { vecs } = await c.embedText([q]);
      emb.push(performance.now() - t0);
      const t1 = performance.now();
      index.current.search(vecs[0], TOP_K);
      srch.push(performance.now() - t1);
    }
    // synthetic 10k-image library to show how brute-force search scales
    const big = new VectorIndex(DIM, 10_000);
    const r = () => Math.random() - 0.5;
    for (let i = 0; i < 10_000; i++) big.add(String(i), Float32Array.from({ length: DIM }, r));
    const q = Float32Array.from({ length: DIM }, r);
    big.search(q, TOP_K);
    const s10: number[] = [];
    for (let i = 0; i < 15; i++) {
      const t0 = performance.now();
      big.search(q, TOP_K);
      s10.push(performance.now() - t0);
    }
    const b = { textEmbedP50: median(emb), searchP50: median(srch), search10kP50: median(s10), n: index.current.size };
    setBench(b);
    (window as unknown as { __lensBench: unknown }).__lensBench = { ...b, device, stats };
    console.log("[lens] benchmark", JSON.stringify({ ...b, device, stats }));
    setBenching(false);
  }, [device, stats]);

  const clearUser = useCallback(async () => {
    await cache.clear();
    location.reload();
  }, []);

  // ---------- derived ----------
  const all = useMemo(() => Array.from(items.values()), [items]);
  const tagCounts = useMemo(() => {
    const m = new Map<string, number>();
    for (const it of all) if (it.tags[0]) m.set(it.tags[0].label, (m.get(it.tags[0].label) ?? 0) + 1);
    return [...m.entries()].sort((a, b) => b[1] - a[1]);
  }, [all]);

  const shown: { item: Item; score?: number }[] = useMemo(() => {
    if (hits) return hits.map((h) => ({ item: items.get(h.id)!, score: h.score })).filter((x) => x.item);
    const base = tagFilter ? all.filter((it) => it.tags.some((t) => t.label === tagFilter)) : all;
    return [...base].sort((a, b) => (a.source === b.source ? 0 : a.source === "user" ? -1 : 1)).map((item) => ({ item }));
  }, [hits, items, all, tagFilter]);

  const mapPoints: MapPoint[] = useMemo(() => {
    if (!xy) return [];
    return xy.ids
      .map((id, i) => {
        const it = items.get(id);
        if (!it) return null;
        return { id, x: xy.xy[2 * i], y: xy.xy[2 * i + 1], url: it.url, tag: it.tags[0]?.label, score: hits ? (allScores?.get(id) ?? 0) : undefined };
      })
      .filter(Boolean) as MapPoint[];
  }, [xy, items, hits, allScores]);

  const totalBytes = Object.values(dl).reduce((s, p) => s + (p.total || 0), 0);
  const loadedBytes = Object.values(dl).reduce((s, p) => s + (p.status === "done" ? p.total || 0 : p.loaded || 0), 0);
  const modelPct = totalBytes ? Math.min(100, (loadedBytes / totalBytes) * 100) : 0;
  const topScore = hits?.[0]?.score ?? 1;
  const bottomScore = hits?.[hits.length - 1]?.score ?? 0;
  const userCount = all.filter((i) => i.source === "user").length;
  const ready = phase === "ready" || phase === "indexing";
  const detailItem = detail ? items.get(detail) : null;

  return (
    <div
      className="relative min-h-screen"
      onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
      onDragLeave={(e) => { if (e.currentTarget === e.target) setDragOver(false); }}
      onDrop={(e) => { e.preventDefault(); setDragOver(false); addFiles(e.dataTransfer.files); }}
    >
      <div className="pointer-events-none absolute inset-x-0 top-0 -z-10 h-[520px] bg-[radial-gradient(ellipse_at_top,rgba(139,92,246,0.25),transparent_60%)]" />

      {/* header */}
      <header className="mx-auto flex max-w-7xl items-center justify-between px-4 pt-6 sm:px-6">
        <div className="flex items-center gap-2.5">
          <div className="grid h-9 w-9 place-items-center rounded-xl bg-gradient-to-br from-violet-500 to-cyan-400 shadow-lg shadow-violet-500/30">
            <svg viewBox="0 0 24 24" className="h-5 w-5 text-white" fill="none" stroke="currentColor" strokeWidth="2.2"><circle cx="11" cy="11" r="6.5" /><path d="m20 20-4.2-4.2" strokeLinecap="round" /></svg>
          </div>
          <div>
            <div className="text-lg font-semibold tracking-tight text-white">Lens</div>
            <div className="-mt-1 text-[11px] text-zinc-400">semantic photo search · on‑device</div>
          </div>
        </div>
        <a href="https://github.com/Zazathorat/lens" target="_blank" rel="noreferrer" className="flex items-center gap-2 rounded-lg border border-white/10 px-3 py-1.5 text-sm text-zinc-300 hover:bg-white/5">
          <svg viewBox="0 0 24 24" className="h-4 w-4" fill="currentColor"><path d="M12 .5a11.5 11.5 0 0 0-3.64 22.4c.58.1.79-.25.79-.56v-2c-3.2.7-3.88-1.37-3.88-1.37-.53-1.33-1.28-1.69-1.28-1.69-1.05-.72.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.7 1.26 3.36.96.1-.75.4-1.26.73-1.55-2.55-.29-5.24-1.28-5.24-5.68 0-1.26.45-2.28 1.19-3.09-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.77 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.81 1.19 1.83 1.19 3.09 0 4.41-2.69 5.38-5.25 5.67.41.36.78 1.06.78 2.14v3.17c0 .31.21.67.8.56A11.5 11.5 0 0 0 12 .5Z" /></svg>
          <span className="hidden sm:inline">Source</span>
        </a>
      </header>

      <main className="mx-auto max-w-7xl px-4 pb-24 sm:px-6">
        {/* hero + search */}
        <section className="pt-10 pb-6 text-center sm:pt-14">
          <h1 className="mx-auto max-w-3xl text-3xl font-semibold tracking-tight text-white sm:text-5xl">
            Search your photos by <span className="bg-gradient-to-r from-violet-400 to-cyan-300 bg-clip-text text-transparent">meaning</span>, not filenames.
          </h1>
          <p className="mx-auto mt-3 max-w-2xl text-sm text-zinc-400 sm:text-base">
            CLIP runs in your browser on {device ? (device.device === "webgpu" ? "WebGPU" : "WebAssembly") : "WebGPU or WebAssembly"}. Type what you remember, drop in a reference photo, or explore the embedding map.
          </p>

          <form
            onSubmit={(e) => { e.preventDefault(); searchText(query); }}
            className="mx-auto mt-7 flex max-w-2xl items-center gap-2 rounded-2xl border border-white/10 bg-zinc-900/70 p-2 shadow-2xl shadow-black/40 backdrop-blur focus-within:border-violet-400/60"
          >
            <svg viewBox="0 0 24 24" className="ml-2 h-5 w-5 shrink-0 text-zinc-500" fill="none" stroke="currentColor" strokeWidth="2"><circle cx="11" cy="11" r="7" /><path d="m20 20-3.5-3.5" strokeLinecap="round" /></svg>
            <input
              value={query}
              onChange={(e) => { setQuery(e.target.value); if (!e.target.value) { setHits(null); setActive(null); } }}
              placeholder={ready ? "Try “a dog on the grass” or “palm trees on a beach”" : "Loading model…"}
              disabled={!ready}
              aria-label="Search photos"
              className="min-w-0 flex-1 bg-transparent px-1 py-2 text-base text-white placeholder:text-zinc-500 focus:outline-none disabled:opacity-60"
            />
            <label title="Search by image" className={`flex cursor-pointer items-center gap-1.5 rounded-xl border border-white/10 px-3 py-2 text-sm text-zinc-300 hover:bg-white/5 ${!ready ? "pointer-events-none opacity-40" : ""}`}>
              <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2"><rect x="3" y="5" width="18" height="14" rx="2" /><circle cx="9" cy="10" r="2" /><path d="m21 16-5-5-8 8" /></svg>
              <span className="hidden sm:inline">Image</span>
              <input type="file" accept="image/*" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) searchByImage(f); e.target.value = ""; }} />
            </label>
          </form>

          <div className="mx-auto mt-4 flex max-w-3xl flex-wrap justify-center gap-2">
            {EXAMPLE_QUERIES.map((q) => (
              <button
                key={q}
                disabled={!ready}
                onClick={() => { setQuery(q); searchText(q); }}
                className="rounded-full border border-white/10 bg-white/[0.03] px-3 py-1 text-xs text-zinc-300 transition hover:border-violet-400/50 hover:text-white disabled:opacity-40"
              >
                {q}
              </button>
            ))}
          </div>
        </section>

        {/* status strip */}
        <section className="grid gap-3 md:grid-cols-[1fr_auto]">
          <div className="rounded-2xl border border-white/10 bg-zinc-900/40 p-4">
            {phase === "error" ? (
              <p className="text-sm text-rose-300">Something went wrong: {error}. Try reloading, or add <code>?device=wasm</code> to the URL.</p>
            ) : phase === "boot" || phase === "model" ? (
              <div>
                <div className="flex justify-between text-sm">
                  <span className="text-zinc-200">Downloading CLIP (one‑time, cached afterwards)</span>
                  <span className="font-mono text-zinc-400">{totalBytes ? `${(loadedBytes / 1e6).toFixed(0)} / ${(totalBytes / 1e6).toFixed(0)} MB` : "starting…"}</span>
                </div>
                <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-white/5"><div className="h-full rounded-full bg-gradient-to-r from-violet-500 to-cyan-400 transition-all" style={{ width: `${modelPct}%` }} /></div>
              </div>
            ) : (
              <div className="flex flex-wrap items-center gap-x-6 gap-y-2 text-sm">
                <Stat label="Photos indexed" value={all.length.toString()} />
                <Stat label="Backend" value={`${device?.device === "webgpu" ? "WebGPU" : `WASM×${device?.threads ?? 1}`} · ${device?.dtype}`} />
                <Stat label="Model ready in" value={device ? `${(device.ms / 1000).toFixed(1)} s` : "–"} />
                {stats && <Stat label={phase === "indexing" ? "Indexing" : "Last index run"} value={`${stats.ips.toFixed(1)} img/s`} hint={`model only: ${stats.inferIps.toFixed(1)} img/s`} />}
                {latency && <Stat label="Last query" value={`${(latency.embedMs + latency.searchMs).toFixed(0)} ms`} hint={`embed ${latency.embedMs.toFixed(0)} + search ${latency.searchMs.toFixed(2)} ms`} />}
                {phase === "indexing" && stats && (
                  <div className="min-w-48 flex-1">
                    <div className="flex justify-between text-xs text-zinc-400"><span>Embedding {stats.done}/{stats.total}{stats.cached ? ` · ${stats.cached} from cache` : ""}</span><span>{Math.round((stats.done / stats.total) * 100)}%</span></div>
                    <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-white/5"><div className="h-full rounded-full bg-gradient-to-r from-violet-500 to-cyan-400 transition-all" style={{ width: `${(stats.done / stats.total) * 100}%` }} /></div>
                  </div>
                )}
              </div>
            )}
          </div>
          <div className="flex flex-wrap items-stretch gap-2">
            <label className={`flex cursor-pointer items-center gap-2 rounded-2xl bg-gradient-to-r from-violet-500 to-cyan-500 px-4 py-3 text-sm font-medium text-white shadow-lg shadow-violet-500/20 hover:brightness-110 ${!ready ? "pointer-events-none opacity-50" : ""}`}>
              <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2.2"><path d="M12 5v14M5 12h14" strokeLinecap="round" /></svg>
              Add photos
              <input type="file" multiple accept="image/*" className="hidden" onChange={(e) => { if (e.target.files) addFiles(e.target.files); e.target.value = ""; }} />
            </label>
            <label className={`flex cursor-pointer items-center gap-2 rounded-2xl border border-white/10 px-4 py-3 text-sm text-zinc-200 hover:bg-white/5 ${!ready ? "pointer-events-none opacity-50" : ""}`}>
              Folder
              <input type="file" multiple className="hidden" {...({ webkitdirectory: "" } as Record<string, string>)} onChange={(e) => { if (e.target.files) addFiles(e.target.files); e.target.value = ""; }} />
            </label>
          </div>
        </section>

        {/* privacy */}
        <p className="mt-3 flex items-center gap-2 text-xs text-zinc-500">
          <svg viewBox="0 0 24 24" className="h-3.5 w-3.5 text-emerald-400" fill="none" stroke="currentColor" strokeWidth="2"><path d="M12 3 5 6v6c0 4 3 7.5 7 9 4-1.5 7-5 7-9V6l-7-3Z" /></svg>
          Private by design: your photos never leave this device. Embeddings and thumbnails are cached in IndexedDB on your machine; the only network traffic is the one‑time model download.
          {userCount > 0 && <button onClick={clearUser} className="ml-1 underline decoration-dotted hover:text-zinc-300">Clear my {userCount} photos</button>}
        </p>

        {/* toolbar */}
        <section className="mt-8 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex rounded-xl border border-white/10 p-1">
              {(["grid", "map"] as const).map((v) => (
                <button key={v} onClick={() => setView(v)} className={`rounded-lg px-3 py-1.5 text-sm capitalize ${view === v ? "bg-white/10 text-white" : "text-zinc-400 hover:text-zinc-200"}`}>
                  {v === "grid" ? "Gallery" : "Embedding map"}
                </button>
              ))}
            </div>
            {active && (
              <div className="flex items-center gap-2 rounded-xl border border-violet-400/30 bg-violet-500/10 px-3 py-1.5 text-sm text-violet-100">
                {active.kind === "text" && <>Results for “{active.text}”</>}
                {active.kind === "similar" && (
                  <>
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={items.get(active.id)?.url} alt="" className="h-6 w-6 rounded object-cover" /> Similar to this photo
                  </>
                )}
                {active.kind === "image" && (
                  <>
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={active.url} alt="" className="h-6 w-6 rounded object-cover" /> Matches for your image
                  </>
                )}
                <button aria-label="Clear search" onClick={() => { setHits(null); setActive(null); setQuery(""); }} className="ml-1 text-violet-300 hover:text-white">✕</button>
              </div>
            )}
          </div>
          <button onClick={runBench} disabled={!ready || phase === "indexing" || benching} className="rounded-xl border border-white/10 px-3 py-1.5 text-xs text-zinc-300 hover:bg-white/5 disabled:opacity-40">
            {benching ? "Benchmarking…" : "Run benchmark"}
          </button>
        </section>

        {bench && (
          <div className="mt-3 grid gap-2 rounded-2xl border border-white/10 bg-zinc-900/40 p-4 text-sm sm:grid-cols-4">
            <Stat label="Text → vector (p50)" value={`${bench.textEmbedP50.toFixed(1)} ms`} />
            <Stat label={`Search ${bench.n} photos (p50)`} value={`${bench.searchP50.toFixed(3)} ms`} />
            <Stat label="Search 10k photos (p50)" value={`${bench.search10kP50.toFixed(2)} ms`} />
            <Stat label="Indexing throughput" value={stats ? `${stats.ips.toFixed(1)} img/s` : "–"} />
          </div>
        )}

        {/* tag chips */}
        {!hits && tagCounts.length > 0 && view === "grid" && (
          <div className="mt-4 flex flex-wrap gap-1.5">
            <span className="mr-1 self-center text-xs text-zinc-500">Auto‑tags (zero‑shot):</span>
            {tagCounts.slice(0, 20).map(([t, n]) => (
              <button
                key={t}
                onClick={() => setTagFilter(tagFilter === t ? null : t)}
                className={`flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs transition ${tagFilter === t ? "border-white/40 bg-white/10 text-white" : "border-white/10 text-zinc-400 hover:text-zinc-200"}`}
              >
                <span className="h-1.5 w-1.5 rounded-full" style={{ background: colorFor(t) }} />
                {t} <span className="text-zinc-500">{n}</span>
              </button>
            ))}
          </div>
        )}

        {/* content */}
        <section className="mt-5">
          {view === "map" ? (
            xy ? (
              <EmbeddingMap points={mapPoints} method={mapMethod} onMethod={setMapMethod} onPick={findSimilar} busy={projecting} projectMs={xy.ms} />
            ) : (
              <div className="grid h-80 place-items-center rounded-2xl border border-white/10 text-sm text-zinc-500">{phase === "indexing" ? "Map appears when indexing finishes…" : "Projecting embeddings…"}</div>
            )
          ) : shown.length === 0 ? (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
              {Array.from({ length: 10 }).map((_, i) => <div key={i} className="aspect-[3/2] animate-pulse rounded-xl bg-white/[0.04]" />)}
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
              {shown.map(({ item, score }, rank) => (
                <figure key={item.id} className="group relative overflow-hidden rounded-xl border border-white/5 bg-zinc-900">
                  <button onClick={() => setDetail(item.id)} className="block w-full" aria-label={`Open ${item.name}`}>
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={item.url} alt={item.tags.map((t) => t.label).join(", ") || item.name} loading="lazy" className="aspect-[3/2] w-full object-cover transition duration-300 group-hover:scale-[1.03]" />
                  </button>
                  {score !== undefined && (
                    <div className="absolute left-2 top-2 flex items-center gap-1.5 rounded-md bg-black/70 px-1.5 py-0.5 font-mono text-[11px] text-white backdrop-blur">
                      <span className="text-zinc-400">#{rank + 1}</span>
                      {score.toFixed(3)}
                    </div>
                  )}
                  {item.source === "user" && <div className="absolute right-2 top-2 rounded-md bg-emerald-500/80 px-1.5 py-0.5 text-[10px] font-medium text-white">yours</div>}
                  {score !== undefined && (
                    <div className="absolute inset-x-0 bottom-0 h-1 bg-black/40">
                      <div className="h-full bg-gradient-to-r from-violet-500 to-cyan-400" style={{ width: `${Math.max(4, ((score - bottomScore) / (topScore - bottomScore || 1)) * 100)}%` }} />
                    </div>
                  )}
                  <figcaption className="pointer-events-none absolute inset-x-0 bottom-0 flex items-end justify-between gap-2 bg-gradient-to-t from-black/85 to-transparent p-2 pt-8 opacity-0 transition group-hover:opacity-100">
                    <div className="flex flex-wrap gap-1">
                      {item.tags.slice(0, 2).map((t) => <span key={t.label} className="rounded bg-white/15 px-1.5 py-0.5 text-[10px] text-white">{t.label}</span>)}
                    </div>
                    <button onClick={() => findSimilar(item.id)} className="pointer-events-auto shrink-0 rounded-md bg-white px-2 py-1 text-[11px] font-medium text-zinc-900 hover:bg-violet-100">Find similar</button>
                  </figcaption>
                </figure>
              ))}
            </div>
          )}
        </section>

        {/* how it works */}
        <section className="mt-16 grid gap-4 md:grid-cols-3">
          {[
            ["1 · Embed", "Each photo is shrunk to 224px and passed through CLIP ViT‑B/32's vision tower in a Web Worker, producing a 512‑d unit vector. Vectors + thumbnails are cached in IndexedDB."],
            ["2 · Query", "Your text goes through CLIP's text tower into the same 512‑d space. Because CLIP was trained to align images with captions, “sunset over water” lands near photos of sunsets over water."],
            ["3 · Rank", "Cosine similarity against every vector (a dot product, since vectors are normalised) with a min‑heap top‑k. Exact search over 10k photos takes ~10 ms in plain TypeScript."],
          ].map(([t, d]) => (
            <div key={t} className="rounded-2xl border border-white/10 bg-zinc-900/30 p-5">
              <h3 className="text-sm font-semibold text-white">{t}</h3>
              <p className="mt-2 text-sm leading-relaxed text-zinc-400">{d}</p>
            </div>
          ))}
        </section>

        <footer className="mt-12 border-t border-white/5 pt-6 text-xs text-zinc-500">
          Demo photos from <a className="underline" href="https://unsplash.com" target="_blank" rel="noreferrer">Unsplash</a> (Unsplash License) via Lorem Picsum; photographer credit on each photo. Model: <a className="underline" href="https://huggingface.co/Xenova/clip-vit-base-patch32" target="_blank" rel="noreferrer">Xenova/clip-vit-base-patch32</a> (OpenAI CLIP, MIT) with transformers.js.
        </footer>
      </main>

      {/* detail modal */}
      {detailItem && (
        <div className="fixed inset-0 z-50 grid place-items-center bg-black/80 p-4 backdrop-blur-sm" onClick={() => setDetail(null)}>
          <div className="w-full max-w-3xl overflow-hidden rounded-2xl border border-white/10 bg-zinc-900" onClick={(e) => e.stopPropagation()}>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={detailItem.url} alt="" className="max-h-[65vh] w-full bg-black object-contain" />
            <div className="flex flex-wrap items-center justify-between gap-3 p-4">
              <div>
                <div className="text-sm text-white">
                  {detailItem.sourceUrl ? (
                    <a href={detailItem.sourceUrl} target="_blank" rel="noreferrer" className="hover:underline">Photo by {detailItem.author} on Unsplash</a>
                  ) : (
                    detailItem.name
                  )}
                </div>
                <div className="mt-1.5 flex flex-wrap gap-1.5">
                  {detailItem.tags.map((t) => (
                    <span key={t.label} className="rounded-full border border-white/10 px-2 py-0.5 text-xs text-zinc-300">
                      {t.label} <span className="font-mono text-zinc-500">{Math.round(t.p * 100)}%</span>
                    </span>
                  ))}
                </div>
              </div>
              <div className="flex gap-2">
                <button onClick={() => findSimilar(detailItem.id)} className="rounded-lg bg-white px-3 py-1.5 text-sm font-medium text-zinc-900">Find similar</button>
                <button onClick={() => setDetail(null)} className="rounded-lg border border-white/10 px-3 py-1.5 text-sm text-zinc-300">Close</button>
              </div>
            </div>
          </div>
        </div>
      )}

      {dragOver && (
        <div className="pointer-events-none fixed inset-0 z-40 grid place-items-center border-4 border-dashed border-violet-400/70 bg-violet-950/60 text-xl font-medium text-white">
          Drop photos to index them locally
        </div>
      )}
    </div>
  );
}

function Stat({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div title={hint}>
      <div className="text-[11px] uppercase tracking-wide text-zinc-500">{label}</div>
      <div className="font-mono text-zinc-100">{value}</div>
      {hint && <div className="text-[10px] text-zinc-500">{hint}</div>}
    </div>
  );
}
