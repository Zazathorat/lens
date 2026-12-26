"use client";

import { AnimatePresence, motion } from "motion/react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Minus, Plus, RotateCcw } from "lucide-react";
import { Bouncy, springs } from "./motion-kit";

export type MapPoint = {
  id: string;
  x: number; // [-1, 1]
  y: number; // [-1, 1]
  url: string;
  tag?: string;
  score?: number; // when a query is active
};

type Props = {
  points: MapPoint[];
  method: "umap" | "pca";
  onMethod: (m: "umap" | "pca") => void;
  onPick: (id: string) => void;
  busy?: boolean;
  projectMs?: number;
};

const PALETTE = ["#a78bfa", "#22d3ee", "#f472b6", "#34d399", "#fbbf24", "#60a5fa", "#fb7185", "#c084fc", "#2dd4bf", "#f97316"];

export function colorFor(tag: string | undefined): string {
  if (!tag) return "#71717a";
  let h = 0;
  for (let i = 0; i < tag.length; i++) h = (h * 31 + tag.charCodeAt(i)) >>> 0;
  return PALETTE[h % PALETTE.length];
}

type View = { scale: number; tx: number; ty: number };
type Anim = { x: number; y: number; s: number; a: number }; // per-point animated state

/**
 * Canvas map. Everything is driven by one requestAnimationFrame loop that only runs while
 * something is still moving: the view eases toward its target (smooth zoom/pan), and points
 * glide to new coordinates when the projection changes or a query re-weights them.
 */
export default function EmbeddingMap({ points, method, onMethod, onPick, busy, projectMs }: Props) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const imgs = useRef(new Map<string, HTMLImageElement>());
  const target = useRef<View>({ scale: 1, tx: 0, ty: 0 });
  const cur = useRef<View>({ scale: 1, tx: 0, ty: 0 });
  const anim = useRef(new Map<string, Anim>());
  const raf = useRef<number | null>(null);
  const tickRef = useRef<() => void>(() => {});
  const drag = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  const pts = useRef<MapPoint[]>(points);
  const hoverId = useRef<string | null>(null);
  const sizeRef = useRef({ w: 800, h: 560 });
  const reduce = useRef(false);
  const [hover, setHover] = useState<{ p: MapPoint; x: number; y: number } | null>(null);
  const [size, setSize] = useState({ w: 800, h: 560 });

  useEffect(() => {
    reduce.current = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  }, []);

  const baseSize = () => Math.max(22, Math.min(46, 720 / Math.sqrt(pts.current.length + 1)));

  const goals = useCallback(() => {
    const list = pts.current;
    const hasQ = list.some((p) => p.score !== undefined);
    let lo = Infinity, hi = -Infinity;
    if (hasQ) for (const p of list) { lo = Math.min(lo, p.score!); hi = Math.max(hi, p.score!); }
    const m = new Map<string, Anim>();
    for (const p of list) {
      const rel = hasQ ? (p.score! - lo) / (hi - lo || 1) : 1;
      m.set(p.id, { x: p.x, y: p.y, s: hasQ ? 0.6 + 0.85 * rel : 1, a: hasQ ? 0.15 + 0.85 * rel * rel : 1 });
    }
    return m;
  }, []);

  const toScreen = useCallback((x: number, y: number, v: View = cur.current) => {
    const { w, h } = sizeRef.current;
    const r = Math.min(w, h) / 2 - 44;
    return { sx: w / 2 + x * r * v.scale + v.tx, sy: h / 2 + y * r * v.scale + v.ty };
  }, []);

  const draw = useCallback(() => {
    const c = canvas.current;
    if (!c) return;
    const { w, h } = sizeRef.current;
    const ctx = c.getContext("2d")!;
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const v = cur.current;
    // dotted grid that moves with the view
    ctx.fillStyle = "rgba(255,255,255,0.07)";
    const step = 36 * v.scale;
    const ox = ((w / 2 + v.tx) % step + step) % step;
    const oy = ((h / 2 + v.ty) % step + step) % step;
    if (step > 10) for (let gx = ox; gx < w; gx += step) for (let gy = oy; gy < h; gy += step) ctx.fillRect(gx, gy, 1.2, 1.2);

    const base = baseSize() * Math.sqrt(v.scale);
    const order = [...pts.current].sort((a, b) => (anim.current.get(a.id)?.s ?? 1) - (anim.current.get(b.id)?.s ?? 1));
    for (const p of order) {
      const st = anim.current.get(p.id);
      if (!st) continue;
      const { sx, sy } = toScreen(st.x, st.y, v);
      const hovered = hoverId.current === p.id;
      const s = base * st.s * (hovered ? 1.25 : 1);
      if (sx < -s || sy < -s || sx > w + s || sy > h + s) continue;
      const im = imgs.current.get(p.id);
      ctx.globalAlpha = hovered ? 1 : st.a;
      const col = colorFor(p.tag);
      if (st.s > 1.05 || hovered) {
        ctx.shadowColor = hovered ? "#ffffff" : col;
        ctx.shadowBlur = hovered ? 22 : 14 * (st.s - 1) * 3;
      }
      ctx.save();
      ctx.beginPath();
      ctx.roundRect(sx - s / 2, sy - s / 2, s, s, 7);
      ctx.clip();
      if (im && im.complete && im.naturalWidth) {
        const k = Math.max(s / im.naturalWidth, s / im.naturalHeight);
        const dw = im.naturalWidth * k, dh = im.naturalHeight * k;
        ctx.drawImage(im, sx - dw / 2, sy - dh / 2, dw, dh);
      } else {
        ctx.fillStyle = "#27272a";
        ctx.fillRect(sx - s / 2, sy - s / 2, s, s);
      }
      ctx.restore();
      ctx.shadowBlur = 0;
      ctx.lineWidth = hovered ? 2.5 : 1.75;
      ctx.strokeStyle = hovered ? "#fff" : col;
      ctx.beginPath();
      ctx.roundRect(sx - s / 2, sy - s / 2, s, s, 7);
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
  }, [toScreen]);

  /** Advance the view + points toward their goals; keep looping until settled. */
  const tick = useCallback(() => {
    raf.current = null;
    const k = reduce.current ? 1 : 0.2;
    const v = cur.current, t = target.current;
    v.scale += (t.scale - v.scale) * k;
    v.tx += (t.tx - v.tx) * k;
    v.ty += (t.ty - v.ty) * k;
    let moving = Math.abs(t.scale - v.scale) > 0.001 || Math.abs(t.tx - v.tx) > 0.2 || Math.abs(t.ty - v.ty) > 0.2;
    const g = goals();
    const kp = reduce.current ? 1 : 0.12;
    for (const [id, goal] of g) {
      const st = anim.current.get(id);
      if (!st) {
        anim.current.set(id, reduce.current ? { ...goal } : { x: goal.x * 0.2, y: goal.y * 0.2, s: 0.01, a: 0 });
        moving = true;
        continue;
      }
      st.x += (goal.x - st.x) * kp;
      st.y += (goal.y - st.y) * kp;
      st.s += (goal.s - st.s) * kp;
      st.a += (goal.a - st.a) * kp;
      if (Math.abs(goal.x - st.x) + Math.abs(goal.y - st.y) + Math.abs(goal.s - st.s) + Math.abs(goal.a - st.a) > 0.002) moving = true;
    }
    for (const id of [...anim.current.keys()]) if (!g.has(id)) anim.current.delete(id);
    draw();
    if (moving) raf.current = requestAnimationFrame(() => tickRef.current());
  }, [draw, goals]);
  useEffect(() => {
    tickRef.current = tick;
  }, [tick]);

  const kick = useCallback(() => {
    if (raf.current === null) raf.current = requestAnimationFrame(() => tickRef.current());
  }, []);

  useEffect(() => () => { if (raf.current !== null) cancelAnimationFrame(raf.current); }, []);

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => {
      const w = e.contentRect.width;
      const h = Math.max(380, Math.min(680, w * 0.62));
      setSize({ w, h });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    sizeRef.current = size;
    const c = canvas.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = size.w * dpr;
    c.height = size.h * dpr;
    draw();
  }, [size, draw]);

  useEffect(() => {
    pts.current = points;
    for (const p of points) {
      if (!imgs.current.has(p.id)) {
        const im = new Image();
        im.decoding = "async";
        im.src = p.url;
        im.onload = kick;
        imgs.current.set(p.id, im);
      }
    }
    kick();
  }, [points, kick]);

  const zoomAt = (mx: number, my: number, factor: number) => {
    const t = target.current;
    const { w, h } = sizeRef.current;
    const ns = Math.min(8, Math.max(0.5, t.scale * factor));
    const kk = ns / t.scale;
    t.tx = mx - w / 2 - (mx - w / 2 - t.tx) * kk;
    t.ty = my - h / 2 - (my - h / 2 - t.ty) * kk;
    t.scale = ns;
    kick();
  };
  const zoomRef = useRef(zoomAt);
  useEffect(() => {
    zoomRef.current = zoomAt;
  });

  // ctrl/⌘ + wheel or trackpad pinch zooms; a plain wheel keeps scrolling the page.
  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      const r = c.getBoundingClientRect();
      zoomRef.current(e.clientX - r.left, e.clientY - r.top, Math.exp(-e.deltaY * 0.004));
    };
    c.addEventListener("wheel", onWheel, { passive: false });
    return () => c.removeEventListener("wheel", onWheel);
  }, []);

  const hitTest = (mx: number, my: number): MapPoint | null => {
    const base = baseSize() * Math.sqrt(cur.current.scale);
    let best: MapPoint | null = null;
    let bestD = Infinity;
    for (const p of pts.current) {
      const st = anim.current.get(p.id);
      if (!st) continue;
      const { sx, sy } = toScreen(st.x, st.y);
      const d = Math.max(Math.abs(sx - mx), Math.abs(sy - my));
      if (d < (base * st.s) / 2 && d < bestD) { best = p; bestD = d; }
    }
    return best;
  };

  const local = (e: { clientX: number; clientY: number }) => {
    const r = canvas.current!.getBoundingClientRect();
    return { mx: e.clientX - r.left, my: e.clientY - r.top };
  };

  const legend = Array.from(new Set(points.map((p) => p.tag).filter(Boolean))) as string[];
  const hasQuery = points.some((p) => p.score !== undefined);

  return (
    <div className="glass rounded-3xl p-3 sm:p-5">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="font-display text-2xl text-white">Embedding map</h3>
          <p className="text-xs text-zinc-400">
            Every photo placed by its 512‑d CLIP vector, squashed to 2D. Similar photos land together.
            {hasQuery && " Brighter and bigger means closer to your query."}
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs">
          <AnimatePresence mode="wait">
            {busy ? (
              <motion.span key="busy" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="text-zinc-400">projecting…</motion.span>
            ) : projectMs !== undefined ? (
              <motion.span key="ms" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="font-mono text-zinc-500">{projectMs.toFixed(0)} ms</motion.span>
            ) : null}
          </AnimatePresence>
          <div className="relative flex rounded-full border border-white/10 bg-black/20 p-0.5">
            {(["umap", "pca"] as const).map((m) => (
              <button key={m} onClick={() => onMethod(m)} className="relative rounded-full px-3 py-1 font-medium uppercase tracking-wide">
                {method === m && <motion.span layoutId="method-pill" className="absolute inset-0 rounded-full bg-white/15" transition={springs.snappy} />}
                <span className={`relative ${method === m ? "text-white" : "text-zinc-400"}`}>{m}</span>
              </button>
            ))}
          </div>
        </div>
      </div>
      <div ref={wrap} className="relative w-full overflow-hidden rounded-2xl border border-white/5 bg-black/40" style={{ height: size.h }}>
        <canvas
          ref={canvas}
          style={{ width: size.w, height: size.h, touchAction: "none" }}
          className="cursor-grab active:cursor-grabbing"
          onPointerDown={(e) => {
            drag.current = { x: e.clientX, y: e.clientY, moved: false };
            (e.target as HTMLElement).setPointerCapture(e.pointerId);
          }}
          onPointerMove={(e) => {
            const d = drag.current;
            if (d) {
              const dx = e.clientX - d.x, dy = e.clientY - d.y;
              if (Math.abs(dx) + Math.abs(dy) > 3) d.moved = true;
              // pan moves both target and current so dragging feels 1:1
              target.current.tx += dx;
              target.current.ty += dy;
              cur.current.tx += dx;
              cur.current.ty += dy;
              d.x = e.clientX;
              d.y = e.clientY;
              if (hoverId.current) { hoverId.current = null; setHover(null); }
              kick();
              return;
            }
            const { mx, my } = local(e);
            const h = hitTest(mx, my);
            if ((h?.id ?? null) !== hoverId.current) {
              hoverId.current = h?.id ?? null;
              kick();
            }
            if (h) {
              const st = anim.current.get(h.id)!;
              const { sx, sy } = toScreen(st.x, st.y);
              setHover({ p: h, x: sx, y: sy });
            } else setHover(null);
          }}
          onPointerUp={(e) => {
            const d = drag.current;
            drag.current = null;
            if (d && !d.moved) {
              const { mx, my } = local(e);
              const p = hitTest(mx, my);
              if (p) onPick(p.id);
            }
          }}
          onPointerLeave={() => {
            hoverId.current = null;
            setHover(null);
            kick();
          }}
        />
        <div className="absolute right-3 top-3 flex flex-col gap-1.5">
          <Bouncy aria-label="Zoom in" onClick={() => zoomAt(size.w / 2, size.h / 2, 1.5)} className="glass grid h-8 w-8 place-items-center rounded-full text-zinc-100"><Plus className="h-4 w-4" /></Bouncy>
          <Bouncy aria-label="Zoom out" onClick={() => zoomAt(size.w / 2, size.h / 2, 1 / 1.5)} className="glass grid h-8 w-8 place-items-center rounded-full text-zinc-100"><Minus className="h-4 w-4" /></Bouncy>
          <Bouncy aria-label="Reset view" onClick={() => { target.current = { scale: 1, tx: 0, ty: 0 }; kick(); }} className="glass grid h-8 w-8 place-items-center rounded-full text-zinc-100"><RotateCcw className="h-3.5 w-3.5" /></Bouncy>
        </div>
        <AnimatePresence>
          {hover && (
            <motion.div
              key="hover"
              className="pointer-events-none absolute left-0 top-0 z-10 w-48 overflow-hidden rounded-xl border border-white/15 bg-zinc-900/90 shadow-2xl backdrop-blur"
              initial={{ opacity: 0, scale: 0.85, x: Math.min(hover.x + 20, size.w - 200), y: Math.max(8, Math.min(hover.y - 70, size.h - 170)) }}
              animate={{ opacity: 1, scale: 1, x: Math.min(hover.x + 20, size.w - 200), y: Math.max(8, Math.min(hover.y - 70, size.h - 170)) }}
              exit={{ opacity: 0, scale: 0.9, transition: { duration: 0.12 } }}
              transition={springs.snappy}
            >
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={hover.p.url} alt="" className="h-32 w-full object-cover" />
              <div className="flex items-center justify-between px-2.5 py-1.5 text-[11px] text-zinc-300">
                <span className="flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full" style={{ background: colorFor(hover.p.tag) }} />
                  {hover.p.tag ?? "untagged"}
                </span>
                {hover.p.score !== undefined && <span className="font-mono text-violet-300">{hover.p.score.toFixed(3)}</span>}
              </div>
            </motion.div>
          )}
        </AnimatePresence>
        <div className="pointer-events-none absolute bottom-2 left-3 text-[11px] text-zinc-500">drag to pan · ctrl + scroll, pinch or +/− to zoom · click a photo for similar ones</div>
      </div>
      {legend.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-x-3 gap-y-1">
          {legend.slice(0, 20).map((t) => (
            <span key={t} className="flex items-center gap-1.5 text-[11px] text-zinc-400">
              <span className="h-2 w-2 rounded-sm" style={{ background: colorFor(t) }} />
              {t}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
