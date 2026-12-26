"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, LayoutGroup, MotionConfig, motion } from "motion/react";
import { toast } from "sonner";
import {
  Cpu, FolderOpen, Gauge, ImageIcon, ImagePlus, Images, Map as MapIcon, Search, ShieldCheck, Sparkles, Timer, X, Zap,
} from "lucide-react";
import { ClipClient, type Device, type LoadProgress } from "@/lib/clip-client";
import { cache, type StoredItem } from "@/lib/db";
import { EXAMPLE_QUERIES, LABELS, prompt } from "@/lib/labels";
import { VectorIndex, pca2d, rescale2d, softmax, type Hit } from "@/lib/vector";
import credits from "@/lib/demo-credits.json";
import EmbeddingMap, { colorFor, type MapPoint } from "./EmbeddingMap";
import { Lightbox, Masonry, MasonrySkeleton, type Entry, type GalleryItem, type Tag } from "./Gallery";
import { Bouncy, CountUp, Reveal, SplitWords, springs } from "./motion-kit";

const MODEL = "clip-vit-base-patch32:v2"; // bump when demo assets or preprocessing change
const DIM = 512;
const BATCH = 8;
const TOP_K = 30;

type Phase = "boot" | "model" | "indexing" | "ready" | "error";
type QueryInfo = { kind: "text"; text: string } | { kind: "similar"; id: string } | { kind: "image"; url: string };
type Latency = { embedMs: number; searchMs: number; n: number };
type IndexStats = { done: number; total: number; cached: number; startedAt: number; ips: number; inferIps: number };
type Bench = { textEmbedP50: number; searchP50: number; search10kP50: number; n: number };
type DeviceInfo = { device: Device; dtype: string; ms: number; threads?: number };

const demoCredits = credits as { id: string; src: string; author: string; source: string; w: number; h: number }[];
const median = (a: number[]) => {
  const s = [...a].sort((x, y) => x - y);
  return s.length ? s[Math.floor(s.length / 2)] : 0;
};
const isImage = (f: File) => /^image\/(jpeg|png|webp|gif|bmp|avif)$/i.test(f.type) || /\.(jpe?g|png|webp|gif|bmp|avif)$/i.test(f.name);

async function celebrate() {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const confetti = (await import("canvas-confetti")).default;
  const colors = ["#a78bfa", "#22d3ee", "#f472b6", "#ffffff"];
  confetti({ particleCount: 90, spread: 75, startVelocity: 38, origin: { y: 0.75 }, colors, scalar: 0.9, disableForReducedMotion: true });
}

export default function Lens() {
  const client = useRef<ClipClient | null>(null);
  const index = useRef(new VectorIndex(DIM, 512));
  const labelVecs = useRef<Float32Array[] | null>(null);
  const queue = useRef<Promise<void>>(Promise.resolve());
  const inputRef = useRef<HTMLInputElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);

  const [phase, setPhase] = useState<Phase>("boot");
  const [error, setError] = useState<string | null>(null);
  const [device, setDevice] = useState<DeviceInfo | null>(null);
  const [dl, setDl] = useState<Record<string, LoadProgress>>({});
  const [items, setItems] = useState<Map<string, GalleryItem>>(new Map());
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
  const [detail, setDetail] = useState<{ id: string; rect: DOMRect | null } | null>(null);
  const [version, setVersion] = useState(0);
  const [focused, setFocused] = useState(false);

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

  /** Embed images in batches, update index/cache/UI and measure throughput. */
  const indexBlobs = useCallback(
    (jobs: { id: string; source: "demo" | "user"; name: string; url?: string; aspect?: number; getBlob: () => Promise<Blob>; extra?: Partial<GalleryItem> }[]) => {
      const run = async () => {
        const c = client.current!;
        const todo = jobs.filter((j) => !index.current.has(j.id));
        const cachedCount = jobs.length - todo.length;
        if (!todo.length) return;
        setPhase("indexing");
        const startedAt = performance.now();
        let inferTotal = 0;
        let done = 0;
        let added = 0;
        setStats({ done: 0, total: todo.length, cached: cachedCount, startedAt, ips: 0, inferIps: 0 });
        for (let b = 0; b < todo.length; b += BATCH) {
          const batch = todo.slice(b, b + BATCH);
          const blobs = await Promise.all(batch.map((j) => j.getBlob().catch(() => null)));
          const valid = batch.map((j, i) => ({ j, blob: blobs[i] })).filter((x) => x.blob) as { j: (typeof batch)[number]; blob: Blob }[];
          const { results, inferMs } = await c.embedImages(valid.map(({ j, blob }) => ({ id: j.id, blob, thumb: j.source === "user" })));
          inferTotal += inferMs;
          const toStore: StoredItem[] = [];
          const newItems: GalleryItem[] = [];
          results.forEach((r, i) => {
            if (!r.vec) return;
            const { j } = valid[i];
            index.current.add(j.id, r.vec);
            const url = j.url ?? (r.thumb ? URL.createObjectURL(r.thumb) : "");
            const aspect = j.aspect ?? (r.width && r.height ? r.width / r.height : 1.5);
            newItems.push({ id: j.id, source: j.source, name: j.name, url, aspect, tags: tagsFor(r.vec), ...j.extra });
            toStore.push({ key: `${MODEL}:${j.id}`, id: j.id, source: j.source, name: j.name, vec: r.vec, thumb: r.thumb ?? null, width: r.width, height: r.height, addedAt: Date.now() });
          });
          added += newItems.length;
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
        const secs = (performance.now() - startedAt) / 1000;
        const isUser = jobs[0]?.source === "user";
        toast.success(isUser ? `Indexed ${added} of your photos` : `Demo gallery ready: ${added} photos`, {
          description: `${secs.toFixed(1)} s · ${(done / secs).toFixed(1)} img/s, all on this device`,
        });
        if (isUser && added > 0) celebrate();
      };
      queue.current = queue.current.then(run).catch((e) => {
        setError(String(e?.message ?? e));
        setPhase("error");
        toast.error("Indexing failed", { description: String(e?.message ?? e) });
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
        if (!cancelled)
          toast(`CLIP ready on ${info.device === "webgpu" ? "WebGPU" : `WASM ×${info.threads ?? 1}`}`, {
            description: `Loaded in ${(info.ms / 1000).toFixed(1)} s`,
            icon: <Zap className="h-4 w-4 text-violet-300" />,
          });

        const restored: GalleryItem[] = [];
        for (const s of stored) {
          if (!s.key.startsWith(MODEL + ":")) continue;
          const demo = demoCredits.find((d) => `demo:${d.id}` === s.id);
          if (s.source === "demo" && !demo) continue;
          index.current.add(s.id, s.vec);
          restored.push({
            id: s.id,
            source: s.source,
            name: s.name,
            url: demo ? demo.src : s.thumb ? URL.createObjectURL(s.thumb) : "",
            aspect: demo ? demo.w / demo.h : s.width && s.height ? s.width / s.height : 1.5,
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
            aspect: d.w / d.h,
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
      const all = Array.from(files);
      const list = all.filter(isImage);
      if (!client.current) return;
      if (!list.length) {
        toast.warning("No images found", { description: "Lens reads JPEG, PNG, WebP, GIF, BMP and AVIF." });
        return;
      }
      toast(`Indexing ${list.length} photo${list.length > 1 ? "s" : ""} locally`, {
        description: all.length > list.length ? `${all.length - list.length} non-image files skipped` : "Nothing is uploaded.",
        icon: <ImagePlus className="h-4 w-4 text-cyan-300" />,
      });
      setHits(null);
      setActive(null);
      setQuery("");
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
    try {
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
    } catch (e) {
      toast.error("Search failed", { description: String((e as Error)?.message ?? e) });
    }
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

  const scrollToContent = () => contentRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });

  const findSimilar = useCallback(
    (id: string) => {
      const v = index.current.get(id);
      if (!v) return;
      setTagFilter(null);
      setQuery("");
      setDetail(null);
      runSearch({ kind: "similar", id }, async () => ({ vec: v, ms: 0 }), id);
      setTimeout(scrollToContent, 50);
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
      setTimeout(scrollToContent, 50);
    },
    [runSearch],
  );

  const clearSearch = () => {
    setHits(null);
    setActive(null);
    setAllScores(null);
    setQuery("");
  };

  // search as you type (debounced); results reshuffle with spring layout transitions
  useEffect(() => {
    if (!query.trim()) return;
    const h = setTimeout(() => searchText(query), 280);
    return () => clearTimeout(h);
  }, [query, searchText]);

  // 2D projection, recomputed when the index changes or the method switches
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
    toast.success("Benchmark complete", { description: `query ${b.textEmbedP50.toFixed(1)} ms · 10k search ${b.search10kP50.toFixed(1)} ms`, icon: <Gauge className="h-4 w-4 text-emerald-300" /> });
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

  const shown: Entry[] = useMemo(() => {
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

  const openDetail = useCallback((id: string, rect: DOMRect) => setDetail({ id, rect }), []);

  const stepDetail = useCallback(
    (dir: 1 | -1) => {
      setDetail((d) => {
        if (!d || !shown.length) return d;
        const i = shown.findIndex((e) => e.item.id === d.id);
        const next = shown[(i + dir + shown.length) % shown.length];
        return { id: next.item.id, rect: null };
      });
    },
    [shown],
  );

  const totalBytes = Object.values(dl).reduce((s, p) => s + (p.total || 0), 0);
  const loadedBytes = Object.values(dl).reduce((s, p) => s + (p.status === "done" ? p.total || 0 : p.loaded || 0), 0);
  const modelPct = totalBytes ? Math.min(100, (loadedBytes / totalBytes) * 100) : 0;
  const userCount = all.filter((i) => i.source === "user").length;
  const ready = phase === "ready" || phase === "indexing";
  const loadingModel = phase === "boot" || phase === "model";
  const detailItem = detail ? items.get(detail.id) ?? null : null;
  const detailScore = detail && hits ? hits.find((h) => h.id === detail.id)?.score : undefined;
  const backendLabel = device ? (device.device === "webgpu" ? "WebGPU" : `WASM ×${device.threads ?? 1}`) : "…";

  return (
    <MotionConfig reducedMotion="user">
      <div
        className="relative min-h-screen overflow-x-clip"
        onDragOver={(e) => {
          e.preventDefault();
          if (ready) setDragOver(true);
        }}
        onDragLeave={(e) => {
          if (e.currentTarget === e.target || !e.relatedTarget) setDragOver(false);
        }}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          addFiles(e.dataTransfer.files);
        }}
      >
        <div className="aurora" aria-hidden>
          <span />
          <span />
          <span />
        </div>

        {/* ---------- nav ---------- */}
        <motion.header
          initial={{ y: -30, opacity: 0 }}
          animate={{ y: 0, opacity: 1 }}
          transition={springs.soft}
          className="sticky top-3 z-40 mx-auto mt-3 flex max-w-7xl items-center justify-between gap-3 px-3 sm:px-6"
        >
          <div className="glass flex w-full items-center justify-between rounded-2xl !bg-[#0d0b16]/[0.93] px-3 py-2 sm:px-4">
            <a href="#" className="flex items-center gap-2.5">
              <motion.div
                whileHover={{ rotate: -12, scale: 1.08 }}
                transition={springs.bouncy}
                className="grid h-9 w-9 place-items-center rounded-xl bg-gradient-to-br from-violet-500 to-cyan-400 shadow-lg shadow-violet-500/40"
              >
                <Search className="h-4.5 w-4.5 text-white" strokeWidth={2.6} />
              </motion.div>
              <div className="leading-tight">
                <div className="font-display text-xl text-white">Lens</div>
                <div className="hidden text-[11px] text-zinc-400 sm:block">semantic photo search</div>
              </div>
            </a>
            <nav className="flex items-center gap-1 text-sm sm:gap-2">
              <StatusPill phase={phase} label={backendLabel} />
              <a href="#how" className="hidden rounded-lg px-3 py-1.5 text-zinc-300 transition hover:bg-white/5 hover:text-white md:block">How it works</a>
              <motion.a
                whileHover={{ y: -1 }}
                whileTap={{ scale: 0.95 }}
                href="https://github.com/Zazathorat/lens"
                target="_blank"
                rel="noreferrer"
                className="flex items-center gap-2 rounded-lg border border-white/10 px-3 py-1.5 text-zinc-200 hover:bg-white/5"
              >
                <GitHubIcon />
                <span className="hidden sm:inline">GitHub</span>
              </motion.a>
            </nav>
          </div>
        </motion.header>

        <main className="mx-auto max-w-7xl px-3 pb-28 sm:px-6">
          {/* ---------- hero ---------- */}
          <section className="pb-8 pt-14 text-center sm:pt-20">
            <motion.div
              initial={{ opacity: 0, y: 10, scale: 0.9 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              transition={{ ...springs.bouncy, delay: 0.1 }}
              className="mx-auto mb-6 inline-flex items-center gap-2 rounded-full border border-violet-400/25 bg-violet-500/10 px-3 py-1 text-xs text-violet-200"
            >
              <Sparkles className="h-3.5 w-3.5" /> CLIP · WebGPU · 100% on‑device
            </motion.div>
            <h1 className="mx-auto max-w-4xl font-display text-[2.9rem] leading-[1.02] tracking-tight text-white sm:text-7xl md:text-[5.2rem]" style={{ perspective: 600 }}>
              <SplitWords text="Search your photos" delay={0.15} />
              <br />
              <SplitWords
                text="by meaning."
                delay={0.4}
                wordClassName={(w) => (w.startsWith("meaning") ? "italic shimmer-text pr-2" : undefined)}
              />
            </h1>
            <motion.p
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ ...springs.soft, delay: 0.7 }}
              className="mx-auto mt-5 max-w-xl text-balance text-sm text-zinc-400 sm:text-base"
            >
              Type what you remember, drop in a reference photo, or explore a map of your library. The AI runs in your browser, so your photos never leave your device.
            </motion.p>

            {/* search */}
            <motion.form
              initial={{ opacity: 0, y: 20, scale: 0.96 }}
              animate={{ opacity: 1, y: 0, scale: focused ? 1.02 : 1 }}
              transition={{ ...springs.bouncy, delay: focused ? 0 : 0.8 }}
              onSubmit={(e) => {
                e.preventDefault();
                searchText(query);
                inputRef.current?.blur();
                scrollToContent();
              }}
              className={`glass mx-auto mt-8 flex max-w-2xl items-center gap-2 rounded-2xl p-2 transition-shadow duration-300 ${focused ? "shadow-[0_0_0_1px_rgba(167,139,250,0.5),0_0_60px_-10px_rgba(139,92,246,0.6)]" : ""}`}
            >
              <Search className="ml-2 h-5 w-5 shrink-0 text-zinc-400" />
              <input
                ref={inputRef}
                value={query}
                onFocus={() => setFocused(true)}
                onBlur={() => setFocused(false)}
                onChange={(e) => {
                  setQuery(e.target.value);
                  if (!e.target.value) clearSearch();
                }}
                placeholder={ready ? "a dog on the grass…" : "Warming up the model…"}
                disabled={!ready}
                aria-label="Search photos"
                className="min-w-0 flex-1 bg-transparent px-1 py-2.5 text-base text-white placeholder:text-zinc-500 focus:outline-none disabled:opacity-60 sm:text-lg"
              />
              <AnimatePresence>
                {query && (
                  <motion.button
                    type="button"
                    aria-label="Clear"
                    initial={{ scale: 0, opacity: 0 }}
                    animate={{ scale: 1, opacity: 1 }}
                    exit={{ scale: 0, opacity: 0 }}
                    transition={springs.bouncy}
                    onClick={clearSearch}
                    className="grid h-7 w-7 place-items-center rounded-full bg-white/10 text-zinc-300 hover:bg-white/20"
                  >
                    <X className="h-3.5 w-3.5" />
                  </motion.button>
                )}
              </AnimatePresence>
              <motion.label
                whileHover={{ y: -1, scale: 1.03 }}
                whileTap={{ scale: 0.94 }}
                transition={springs.bouncy}
                title="Search with an image"
                className={`flex cursor-pointer items-center gap-1.5 rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-sm text-zinc-200 hover:bg-white/10 ${!ready ? "pointer-events-none opacity-40" : ""}`}
              >
                <ImageIcon className="h-4 w-4" />
                <span className="hidden sm:inline">Image</span>
                <input type="file" accept="image/*" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) searchByImage(f); e.target.value = ""; }} />
              </motion.label>
            </motion.form>

            <motion.div
              className="mx-auto mt-4 flex max-w-3xl flex-wrap justify-center gap-2"
              initial="hidden"
              animate="show"
              variants={{ show: { transition: { staggerChildren: 0.05, delayChildren: 0.95 } } }}
            >
              {EXAMPLE_QUERIES.map((q) => (
                <motion.button
                  key={q}
                  variants={{ hidden: { opacity: 0, y: 12, scale: 0.9 }, show: { opacity: 1, y: 0, scale: 1, transition: springs.bouncy } }}
                  whileHover={{ y: -2, scale: 1.05 }}
                  whileTap={{ scale: 0.93 }}
                  disabled={!ready}
                  onClick={() => {
                    setQuery(q);
                    searchText(q);
                    scrollToContent();
                  }}
                  className={`rounded-full border px-3 py-1 text-xs transition-colors disabled:opacity-40 ${active?.kind === "text" && active.text === q ? "border-violet-400/60 bg-violet-500/20 text-white" : "border-white/10 bg-white/[0.04] text-zinc-300 hover:border-violet-400/50 hover:text-white"}`}
                >
                  {q}
                </motion.button>
              ))}
            </motion.div>

            {/* CTAs */}
            <motion.div
              initial={{ opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ ...springs.soft, delay: 1.2 }}
              className="mt-8 flex flex-wrap items-center justify-center gap-3"
            >
              <motion.label
                whileHover={{ y: -3, scale: 1.04 }}
                whileTap={{ scale: 0.94 }}
                transition={springs.bouncy}
                className={`glow-ring flex cursor-pointer items-center gap-2 rounded-2xl bg-gradient-to-r from-violet-600 to-cyan-600 px-5 py-3 text-sm font-semibold text-white shadow-[0_10px_40px_-10px_rgba(139,92,246,0.8)] ${!ready ? "pointer-events-none opacity-50" : ""}`}
              >
                <ImagePlus className="h-4 w-4" /> Add your photos
                <input type="file" multiple accept="image/*" className="hidden" onChange={(e) => { if (e.target.files) addFiles(e.target.files); e.target.value = ""; }} />
              </motion.label>
              <motion.label
                whileHover={{ y: -3, scale: 1.04 }}
                whileTap={{ scale: 0.94 }}
                transition={springs.bouncy}
                className={`glass flex cursor-pointer items-center gap-2 rounded-2xl px-5 py-3 text-sm font-medium text-zinc-100 ${!ready ? "pointer-events-none opacity-50" : ""}`}
              >
                <FolderOpen className="h-4 w-4" /> Pick a folder
                <input type="file" multiple className="hidden" {...({ webkitdirectory: "" } as Record<string, string>)} onChange={(e) => { if (e.target.files) addFiles(e.target.files); e.target.value = ""; }} />
              </motion.label>
              <Bouncy
                onClick={() => {
                  setView("map");
                  scrollToContent();
                }}
                className="flex items-center gap-2 rounded-2xl px-4 py-3 text-sm font-medium text-zinc-300 hover:text-white"
              >
                <MapIcon className="h-4 w-4" /> Explore the map
              </Bouncy>
            </motion.div>
            <motion.p
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 1.4 }}
              className="mx-auto mt-4 flex max-w-xl items-center justify-center gap-1.5 text-xs text-zinc-500"
            >
              <ShieldCheck className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
              Nothing is uploaded. Embeddings are cached in IndexedDB on this device. Drag & drop works too.
            </motion.p>
          </section>

          {/* ---------- model loading / error ---------- */}
          <AnimatePresence mode="popLayout">
            {loadingModel && (
              <motion.section
                key="loading"
                initial={{ opacity: 0, y: 20, scale: 0.97 }}
                animate={{ opacity: 1, y: 0, scale: 1 }}
                exit={{ opacity: 0, y: -10, scale: 0.97 }}
                transition={springs.soft}
                className="glass mx-auto max-w-2xl rounded-3xl p-5"
              >
                <div className="flex items-center justify-between text-sm">
                  <span className="flex items-center gap-2 text-zinc-100">
                    <motion.span animate={{ rotate: 360 }} transition={{ duration: 1.2, repeat: Infinity, ease: "linear" }} className="inline-block h-4 w-4 rounded-full border-2 border-violet-400 border-t-transparent" />
                    {totalBytes ? "Downloading CLIP (one-time, then cached)" : "Starting the ML worker…"}
                  </span>
                  <span className="font-mono text-xs text-zinc-400">{totalBytes ? `${(loadedBytes / 1e6).toFixed(0)} / ${(totalBytes / 1e6).toFixed(0)} MB` : ""}</span>
                </div>
                <div className="mt-3 h-2 overflow-hidden rounded-full bg-white/5">
                  <motion.div
                    className="h-full rounded-full bg-gradient-to-r from-violet-500 via-fuchsia-400 to-cyan-400"
                    animate={{ width: `${Math.max(3, modelPct)}%` }}
                    transition={springs.soft}
                  />
                </div>
                <div className="mt-3 grid grid-cols-3 gap-2 text-[11px] text-zinc-400">
                  {["Download weights", "Compile on GPU", "Index 56 demo photos"].map((s, i) => (
                    <div key={s} className={`flex items-center gap-1.5 ${i === 0 ? "text-zinc-200" : ""}`}>
                      <span className={`h-1.5 w-1.5 rounded-full ${i === 0 ? "bg-violet-400" : "bg-white/20"}`} /> {s}
                    </div>
                  ))}
                </div>
              </motion.section>
            )}
            {phase === "error" && (
              <motion.section
                key="error"
                initial={{ opacity: 0, scale: 0.95 }}
                animate={{ opacity: 1, scale: 1 }}
                transition={springs.bouncy}
                className="glass mx-auto max-w-2xl rounded-3xl border-rose-400/30 p-6 text-center"
              >
                <div className="mx-auto mb-3 grid h-11 w-11 place-items-center rounded-full bg-rose-500/15 text-rose-300">!</div>
                <h2 className="font-display text-2xl text-white">The model couldn’t start</h2>
                <p className="mx-auto mt-1 max-w-md text-sm text-zinc-400">{error}</p>
                <div className="mt-4 flex justify-center gap-2">
                  <Bouncy onClick={() => location.reload()} className="rounded-xl bg-white px-4 py-2 text-sm font-medium text-zinc-900">Try again</Bouncy>
                  <Bouncy onClick={() => (window.location.search = "?device=wasm")} className="rounded-xl border border-white/15 px-4 py-2 text-sm text-zinc-200">Use CPU mode</Bouncy>
                </div>
              </motion.section>
            )}
          </AnimatePresence>

          {/* ---------- stats ---------- */}
          {!loadingModel && phase !== "error" && (
            <motion.section
              className="grid grid-cols-2 gap-3 lg:grid-cols-4"
              initial="hidden"
              animate="show"
              variants={{ show: { transition: { staggerChildren: 0.07 } } }}
            >
              <StatCard icon={<Images className="h-4 w-4" />} label="Photos indexed" hint={userCount ? `${userCount} yours` : "56 demo photos"}>
                <CountUp value={all.length} />
              </StatCard>
              <StatCard icon={<Zap className="h-4 w-4" />} label={phase === "indexing" ? "Indexing now" : "Indexing speed"} hint={stats ? `model only ${stats.inferIps.toFixed(1)} img/s` : "restored from cache"}>
                {stats ? <CountUp value={stats.ips} decimals={1} suffix=" img/s" /> : "cached"}
              </StatCard>
              <StatCard icon={<Timer className="h-4 w-4" />} label="Last query" hint={latency ? `embed ${latency.embedMs.toFixed(0)} + search ${latency.searchMs.toFixed(2)} ms` : "try a search"}>
                {latency ? <CountUp value={latency.embedMs + latency.searchMs} decimals={0} suffix=" ms" /> : "–"}
              </StatCard>
              <StatCard icon={<Cpu className="h-4 w-4" />} label="Backend" hint={device ? `ready in ${(device.ms / 1000).toFixed(1)} s` : ""}>
                <span>{backendLabel}</span> <span className="text-sm text-zinc-500">{device?.dtype}</span>
              </StatCard>
            </motion.section>
          )}

          {/* ---------- toolbar ---------- */}
          <div ref={contentRef} className="scroll-mt-24" />
          <section className="mt-8 flex flex-wrap items-center justify-between gap-3">
            <LayoutGroup>
              <div className="flex flex-wrap items-center gap-3">
                <div className="glass relative flex rounded-2xl p-1">
                  {(["grid", "map"] as const).map((v) => (
                    <button key={v} onClick={() => setView(v)} className="relative flex items-center gap-1.5 rounded-xl px-3.5 py-1.5 text-sm">
                      {view === v && <motion.span layoutId="view-pill" className="absolute inset-0 rounded-xl bg-white/12 shadow-inner" style={{ background: "rgba(255,255,255,0.1)" }} transition={springs.snappy} />}
                      <span className={`relative flex items-center gap-1.5 ${view === v ? "text-white" : "text-zinc-400 hover:text-zinc-200"}`}>
                        {v === "grid" ? <Images className="h-4 w-4" /> : <MapIcon className="h-4 w-4" />}
                        {v === "grid" ? "Gallery" : "Embedding map"}
                      </span>
                    </button>
                  ))}
                </div>
                <AnimatePresence mode="popLayout">
                  {active && (
                    <motion.div
                      layout
                      key={active.kind === "text" ? "t" : active.kind === "similar" ? `s${active.id}` : "i"}
                      initial={{ opacity: 0, scale: 0.8, x: -10 }}
                      animate={{ opacity: 1, scale: 1, x: 0 }}
                      exit={{ opacity: 0, scale: 0.8 }}
                      transition={springs.bouncy}
                      className="flex items-center gap-2 rounded-2xl border border-violet-400/30 bg-violet-500/15 py-1.5 pl-2 pr-2 text-sm text-violet-100 shadow-[0_0_30px_-8px_rgba(139,92,246,0.6)]"
                    >
                      {active.kind === "text" && <><Search className="h-3.5 w-3.5" /> “{active.text}”</>}
                      {active.kind === "similar" && (
                        <>
                          {/* eslint-disable-next-line @next/next/no-img-element */}
                          <img src={items.get(active.id)?.url} alt="" className="h-6 w-6 rounded-md object-cover" /> Similar to this
                        </>
                      )}
                      {active.kind === "image" && (
                        <>
                          {/* eslint-disable-next-line @next/next/no-img-element */}
                          <img src={active.url} alt="" className="h-6 w-6 rounded-md object-cover" /> Matches for your image
                        </>
                      )}
                      <button aria-label="Clear search" onClick={clearSearch} className="grid h-5 w-5 place-items-center rounded-full text-violet-300 hover:bg-white/10 hover:text-white">
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            </LayoutGroup>
            <Bouncy onClick={runBench} disabled={!ready || phase === "indexing" || benching} className="glass flex items-center gap-2 rounded-xl px-3.5 py-2 text-xs text-zinc-200 disabled:opacity-40">
              <Gauge className={`h-3.5 w-3.5 ${benching ? "animate-spin" : ""}`} /> {benching ? "Benchmarking…" : "Run benchmark"}
            </Bouncy>
          </section>

          <AnimatePresence>
            {bench && (
              <motion.div
                initial={{ opacity: 0, height: 0, y: -10 }}
                animate={{ opacity: 1, height: "auto", y: 0 }}
                exit={{ opacity: 0, height: 0 }}
                transition={springs.soft}
                className="overflow-hidden"
              >
                <div className="glass mt-3 grid grid-cols-2 gap-4 rounded-2xl p-4 text-sm sm:grid-cols-4">
                  <MiniStat label="Text → vector (p50)"><CountUp value={bench.textEmbedP50} decimals={1} suffix=" ms" /></MiniStat>
                  <MiniStat label={`Search ${bench.n} photos (p50)`}><CountUp value={bench.searchP50} decimals={3} suffix=" ms" /></MiniStat>
                  <MiniStat label="Search 10k photos (p50)"><CountUp value={bench.search10kP50} decimals={2} suffix=" ms" /></MiniStat>
                  <MiniStat label="Indexing throughput">{stats ? <CountUp value={stats.ips} decimals={1} suffix=" img/s" /> : "–"}</MiniStat>
                </div>
              </motion.div>
            )}
          </AnimatePresence>

          {/* tags */}
          <AnimatePresence>
            {!hits && tagCounts.length > 0 && view === "grid" && (
              <motion.div
                initial="hidden"
                animate="show"
                exit={{ opacity: 0, height: 0 }}
                variants={{ show: { transition: { staggerChildren: 0.02 } } }}
                className="mt-4 flex flex-wrap items-center gap-1.5"
              >
                <span className="mr-1 text-xs text-zinc-500">Auto-tags (zero-shot):</span>
                {tagCounts.slice(0, 22).map(([t, n]) => (
                  <motion.button
                    key={t}
                    variants={{ hidden: { opacity: 0, scale: 0.8 }, show: { opacity: 1, scale: 1, transition: springs.bouncy } }}
                    whileHover={{ y: -2 }}
                    whileTap={{ scale: 0.92 }}
                    onClick={() => setTagFilter(tagFilter === t ? null : t)}
                    className={`flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs transition-colors ${tagFilter === t ? "border-white/40 bg-white/15 text-white" : "border-white/10 bg-white/[0.03] text-zinc-400 hover:text-zinc-100"}`}
                  >
                    <span className="h-1.5 w-1.5 rounded-full" style={{ background: colorFor(t), boxShadow: `0 0 8px ${colorFor(t)}` }} />
                    {t} <span className="text-zinc-500">{n}</span>
                  </motion.button>
                ))}
              </motion.div>
            )}
          </AnimatePresence>

          {/* ---------- content ---------- */}
          <section className="mt-5 min-h-[420px]">
            <AnimatePresence mode="wait">
              {view === "map" ? (
                <motion.div key="map" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }} transition={springs.soft}>
                  {xy ? (
                    <EmbeddingMap points={mapPoints} method={mapMethod} onMethod={setMapMethod} onPick={(id) => findSimilar(id)} busy={projecting} projectMs={xy.ms} />
                  ) : (
                    <div className="glass grid h-96 place-items-center rounded-3xl text-sm text-zinc-400">
                      <div className="flex flex-col items-center gap-3">
                        <motion.div animate={{ scale: [1, 1.15, 1], opacity: [0.6, 1, 0.6] }} transition={{ duration: 1.6, repeat: Infinity }}>
                          <MapIcon className="h-8 w-8 text-violet-300" />
                        </motion.div>
                        {phase === "indexing" ? "The map appears when indexing finishes…" : loadingModel ? "Waiting for the model…" : "Projecting 512-d vectors to 2D…"}
                      </div>
                    </div>
                  )}
                </motion.div>
              ) : (
                <motion.div key="grid" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.2 }}>
                  {shown.length === 0 ? (
                    tagFilter ? (
                      <EmptyState onReset={() => setTagFilter(null)} />
                    ) : (
                      <MasonrySkeleton />
                    )
                  ) : (
                    <Masonry entries={shown} onOpen={openDetail} onSimilar={findSimilar} />
                  )}
                </motion.div>
              )}
            </AnimatePresence>
          </section>

          {userCount > 0 && (
            <div className="mt-6 text-center text-xs text-zinc-500">
              <button onClick={clearUser} className="underline decoration-dotted hover:text-zinc-300">Remove my {userCount} photos from this browser</button>
            </div>
          )}

          {/* ---------- how it works ---------- */}
          <section id="how" className="scroll-mt-24 pt-24">
            <Reveal>
              <h2 className="text-center font-display text-4xl text-white sm:text-5xl">How it works</h2>
              <p className="mx-auto mt-2 max-w-lg text-center text-sm text-zinc-400">Three small ideas, no server.</p>
            </Reveal>
            <div className="mt-10 grid gap-4 md:grid-cols-3">
              {[
                { icon: <Images className="h-5 w-5" />, t: "Embed", d: "Each photo is shrunk to 224 px and passed through CLIP ViT-B/32’s vision tower in a Web Worker on your GPU, producing a 512-d vector. Vectors and thumbnails are cached in IndexedDB." },
                { icon: <Sparkles className="h-5 w-5" />, t: "Query", d: "Your words go through CLIP’s text tower into the same 512-d space. CLIP learned from 400M image–caption pairs, so “palm trees on a beach” lands right next to photos of palm trees on a beach." },
                { icon: <Zap className="h-5 w-5" />, t: "Rank", d: "Cosine similarity against every vector: one dot product per photo, plus a min-heap for the top k. Exact search over 10,000 photos takes about 7 ms in plain TypeScript, so no vector database is needed." },
              ].map((c, i) => (
                <Reveal key={c.t} delay={i * 0.1}>
                  <motion.div whileHover={{ y: -6 }} transition={springs.bouncy} className="glass h-full rounded-3xl p-6">
                    <div className="mb-4 grid h-10 w-10 place-items-center rounded-xl bg-gradient-to-br from-violet-500/30 to-cyan-400/20 text-violet-200">{c.icon}</div>
                    <div className="text-xs font-medium uppercase tracking-widest text-zinc-500">0{i + 1}</div>
                    <h3 className="mt-1 font-display text-2xl text-white">{c.t}</h3>
                    <p className="mt-2 text-sm leading-relaxed text-zinc-400">{c.d}</p>
                  </motion.div>
                </Reveal>
              ))}
            </div>
          </section>

          <footer className="mt-20 border-t border-white/5 pt-6 text-center text-xs text-zinc-500">
            Demo photos from <a className="underline" href="https://unsplash.com" target="_blank" rel="noreferrer">Unsplash</a> (Unsplash License) via Lorem Picsum, with the photographer credited on each photo. Model:{" "}
            <a className="underline" href="https://huggingface.co/Xenova/clip-vit-base-patch32" target="_blank" rel="noreferrer">Xenova/clip-vit-base-patch32</a> (OpenAI CLIP, MIT) via transformers.js.
          </footer>
        </main>

        {/* floating indexing pill */}
        <AnimatePresence>
          {phase === "indexing" && stats && (
            <motion.div
              initial={{ y: 80, opacity: 0, x: "-50%" }}
              animate={{ y: 0, opacity: 1, x: "-50%" }}
              exit={{ y: 80, opacity: 0, x: "-50%" }}
              transition={springs.bouncy}
              className="glass fixed bottom-5 left-1/2 z-40 w-[min(92vw,420px)] rounded-2xl px-4 py-3"
              role="status"
            >
              <div className="flex items-center justify-between text-xs">
                <span className="flex items-center gap-2 text-zinc-100">
                  <motion.span animate={{ scale: [1, 1.4, 1] }} transition={{ duration: 1, repeat: Infinity }} className="h-2 w-2 rounded-full bg-cyan-400 shadow-[0_0_10px_#22d3ee]" />
                  Embedding {stats.done}/{stats.total}
                  {stats.cached ? <span className="text-zinc-500">· {stats.cached} cached</span> : null}
                </span>
                <span className="font-mono text-zinc-300">{stats.ips.toFixed(1)} img/s</span>
              </div>
              <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-white/10">
                <motion.div className="h-full rounded-full bg-gradient-to-r from-violet-500 to-cyan-400" animate={{ width: `${(stats.done / stats.total) * 100}%` }} transition={springs.soft} />
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        <Lightbox
          item={detailItem}
          origin={detail?.rect ?? null}
          score={detailScore}
          onClose={() => setDetail(null)}
          onSimilar={findSimilar}
          onStep={stepDetail}
        />

        <AnimatePresence>
          {dragOver && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="pointer-events-none fixed inset-0 z-50 grid place-items-center bg-violet-950/70 backdrop-blur-md"
            >
              <motion.div
                initial={{ scale: 0.8, y: 20 }}
                animate={{ scale: 1, y: 0 }}
                transition={springs.bouncy}
                className="flex flex-col items-center gap-3 rounded-3xl border-2 border-dashed border-violet-300/70 px-14 py-12 text-white"
              >
                <motion.div animate={{ y: [0, -8, 0] }} transition={{ duration: 1.2, repeat: Infinity }}>
                  <ImagePlus className="h-10 w-10 text-violet-200" />
                </motion.div>
                <div className="font-display text-3xl">Drop to index locally</div>
                <div className="text-sm text-violet-200/80">Your photos stay on this device</div>
              </motion.div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </MotionConfig>
  );
}

function StatusPill({ phase, label }: { phase: Phase; label: string }) {
  const map: Record<Phase, { text: string; color: string }> = {
    boot: { text: "starting", color: "#a1a1aa" },
    model: { text: "loading model", color: "#fbbf24" },
    indexing: { text: "indexing", color: "#22d3ee" },
    ready: { text: label, color: "#34d399" },
    error: { text: "error", color: "#fb7185" },
  };
  const s = map[phase];
  return (
    <motion.div layout transition={springs.snappy} className="flex items-center gap-2 rounded-full border border-white/10 bg-black/20 px-2.5 py-1 text-xs text-zinc-300">
      <span className="relative flex h-2 w-2">
        <motion.span
          className="absolute inline-flex h-full w-full rounded-full"
          style={{ background: s.color }}
          animate={{ scale: [1, 2.2], opacity: [0.7, 0] }}
          transition={{ duration: 1.4, repeat: Infinity }}
        />
        <span className="relative inline-flex h-2 w-2 rounded-full" style={{ background: s.color }} />
      </span>
      <AnimatePresence mode="wait">
        <motion.span key={s.text} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -6 }} transition={{ duration: 0.15 }}>
          {s.text}
        </motion.span>
      </AnimatePresence>
    </motion.div>
  );
}

function StatCard({ icon, label, hint, children }: { icon: React.ReactNode; label: string; hint?: string; children: React.ReactNode }) {
  return (
    <motion.div
      variants={{ hidden: { opacity: 0, y: 20, scale: 0.95 }, show: { opacity: 1, y: 0, scale: 1, transition: springs.bouncy } }}
      whileHover={{ y: -4 }}
      className="glass group relative overflow-hidden rounded-2xl p-4"
    >
      <div className="pointer-events-none absolute -right-6 -top-6 h-20 w-20 rounded-full bg-violet-500/20 blur-2xl transition-opacity group-hover:opacity-100 sm:opacity-60" />
      <div className="flex items-center gap-2 text-[11px] uppercase tracking-wider text-zinc-500">
        <span className="text-violet-300">{icon}</span>
        {label}
      </div>
      <div className="mt-1.5 font-mono text-xl text-white sm:text-2xl">{children}</div>
      {hint && <div className="mt-0.5 truncate text-[11px] text-zinc-500">{hint}</div>}
    </motion.div>
  );
}

function MiniStat({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div>
      <div className="text-[11px] uppercase tracking-wide text-zinc-500">{label}</div>
      <div className="font-mono text-lg text-white">{children}</div>
    </div>
  );
}

function EmptyState({ onReset }: { onReset: () => void }) {
  return (
    <motion.div initial={{ opacity: 0, scale: 0.95 }} animate={{ opacity: 1, scale: 1 }} transition={springs.bouncy} className="glass mx-auto max-w-md rounded-3xl p-8 text-center">
      <Search className="mx-auto h-8 w-8 text-zinc-500" />
      <h3 className="mt-3 font-display text-2xl text-white">Nothing here</h3>
      <p className="mt-1 text-sm text-zinc-400">No photos carry that tag.</p>
      <Bouncy onClick={onReset} className="mt-4 rounded-xl bg-white px-4 py-2 text-sm font-medium text-zinc-900">Show everything</Bouncy>
    </motion.div>
  );
}

function GitHubIcon() {
  return (
    <svg viewBox="0 0 24 24" className="h-4 w-4" fill="currentColor" aria-hidden>
      <path d="M12 .5a11.5 11.5 0 0 0-3.64 22.4c.58.1.79-.25.79-.56v-2c-3.2.7-3.88-1.37-3.88-1.37-.53-1.33-1.28-1.69-1.28-1.69-1.05-.72.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.7 1.26 3.36.96.1-.75.4-1.26.73-1.55-2.55-.29-5.24-1.28-5.24-5.68 0-1.26.45-2.28 1.19-3.09-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.77 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.81 1.19 1.83 1.19 3.09 0 4.41-2.69 5.38-5.25 5.67.41.36.78 1.06.78 2.14v3.17c0 .31.21.67.8.56A11.5 11.5 0 0 0 12 .5Z" />
    </svg>
  );
}
