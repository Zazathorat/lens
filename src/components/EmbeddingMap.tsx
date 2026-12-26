"use client";

import { useEffect, useRef, useState } from "react";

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

export default function EmbeddingMap({ points, method, onMethod, onPick, busy, projectMs }: Props) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const imgs = useRef(new Map<string, HTMLImageElement>());
  const view = useRef({ scale: 1, tx: 0, ty: 0 });
  const drag = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  const [hover, setHover] = useState<MapPoint | null>(null);
  const [hoverPos, setHoverPos] = useState({ x: 0, y: 0 });
  const [size, setSize] = useState({ w: 800, h: 560 });
  const [tick, setTick] = useState(0);

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setSize({ w: e.contentRect.width, h: Math.max(420, Math.min(720, e.contentRect.width * 0.62)) }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    for (const p of points) {
      if (!imgs.current.has(p.id)) {
        const im = new Image();
        im.decoding = "async";
        im.src = p.url;
        im.onload = () => setTick((t) => t + 1);
        imgs.current.set(p.id, im);
      }
    }
  }, [points]);

  const hasQuery = points.some((p) => p.score !== undefined);
  const scores = points.map((p) => p.score ?? 0);
  const maxS = Math.max(...scores, 1e-6);
  const minS = Math.min(...scores);

  const toScreen = (p: { x: number; y: number }) => {
    const { scale, tx, ty } = view.current;
    const pad = 46;
    const r = Math.min(size.w, size.h) / 2 - pad;
    return { sx: size.w / 2 + (p.x * r) * scale + tx, sy: size.h / 2 + (p.y * r) * scale + ty };
  };

  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = size.w * dpr;
    c.height = size.h * dpr;
    const ctx = c.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size.w, size.h);
    // grid
    ctx.strokeStyle = "rgba(255,255,255,0.04)";
    ctx.lineWidth = 1;
    for (let gx = 0; gx < size.w; gx += 40) { ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, size.h); ctx.stroke(); }
    for (let gy = 0; gy < size.h; gy += 40) { ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(size.w, gy); ctx.stroke(); }

    const base = Math.max(22, Math.min(44, 700 / Math.sqrt(points.length + 1))) * Math.sqrt(view.current.scale);
    const order = [...points].sort((a, b) => (a.score ?? 0) - (b.score ?? 0));
    for (const p of order) {
      const { sx, sy } = toScreen(p);
      const rel = hasQuery ? (p.score! - minS) / (maxS - minS || 1) : 1;
      const s = hasQuery ? base * (0.65 + 0.75 * rel) : base;
      const im = imgs.current.get(p.id);
      ctx.globalAlpha = hasQuery ? 0.18 + 0.82 * rel ** 2 : 1;
      ctx.save();
      ctx.beginPath();
      ctx.roundRect(sx - s / 2, sy - s / 2, s, s, 6);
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
      ctx.lineWidth = hover?.id === p.id ? 3 : 2;
      ctx.strokeStyle = hover?.id === p.id ? "#fff" : colorFor(p.tag);
      ctx.beginPath();
      ctx.roundRect(sx - s / 2, sy - s / 2, s, s, 6);
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
  }, [points, size, tick, hover, hasQuery, maxS, minS]); // eslint-disable-line react-hooks/exhaustive-deps

  const hitTest = (mx: number, my: number): MapPoint | null => {
    const base = Math.max(22, Math.min(44, 700 / Math.sqrt(points.length + 1))) * Math.sqrt(view.current.scale);
    let best: MapPoint | null = null;
    let bestD = Infinity;
    for (const p of points) {
      const { sx, sy } = toScreen(p);
      const d = Math.max(Math.abs(sx - mx), Math.abs(sy - my));
      if (d < base / 2 && d < bestD) { best = p; bestD = d; }
    }
    return best;
  };

  const local = (e: { clientX: number; clientY: number }) => {
    const r = canvas.current!.getBoundingClientRect();
    return { mx: e.clientX - r.left, my: e.clientY - r.top };
  };

  const zoomAt = (mx: number, my: number, factor: number) => {
    const v = view.current;
    const ns = Math.min(8, Math.max(0.5, v.scale * factor));
    const k = ns / v.scale;
    v.tx = mx - size.w / 2 - (mx - size.w / 2 - v.tx) * k;
    v.ty = my - size.h / 2 - (my - size.h / 2 - v.ty) * k;
    v.scale = ns;
    setTick((t) => t + 1);
  };

  // ctrl/⌘ + wheel (and trackpad pinch) zooms; a plain wheel keeps scrolling the page.
  const zoomRef = useRef(zoomAt);
  useEffect(() => {
    zoomRef.current = zoomAt;
  });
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

  const legend = Array.from(new Set(points.map((p) => p.tag).filter(Boolean))) as string[];

  return (
    <div className="rounded-2xl border border-white/10 bg-zinc-900/40 p-3 sm:p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-zinc-100">Embedding map</h3>
          <p className="text-xs text-zinc-400">
            Every photo placed by its 512‑d CLIP vector, squashed to 2D. Similar photos land together.
            {hasQuery && " Brighter + bigger = closer to your query."}
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs">
          {busy ? <span className="text-zinc-400">projecting…</span> : projectMs !== undefined && <span className="text-zinc-500">{projectMs.toFixed(0)} ms</span>}
          <div className="flex rounded-lg border border-white/10 p-0.5">
            {(["umap", "pca"] as const).map((m) => (
              <button
                key={m}
                onClick={() => onMethod(m)}
                className={`rounded-md px-2.5 py-1 font-medium uppercase tracking-wide ${method === m ? "bg-white/10 text-white" : "text-zinc-400 hover:text-zinc-200"}`}
              >
                {m}
              </button>
            ))}
          </div>
          <button
            onClick={() => { view.current = { scale: 1, tx: 0, ty: 0 }; setTick((t) => t + 1); }}
            className="rounded-lg border border-white/10 px-2.5 py-1 text-zinc-300 hover:bg-white/5"
          >
            Reset view
          </button>
        </div>
      </div>
      <div ref={wrap} className="relative w-full overflow-hidden rounded-xl bg-zinc-950" style={{ height: size.h }}>
        <canvas
          ref={canvas}
          style={{ width: size.w, height: size.h, touchAction: "none" }}
          className="cursor-grab active:cursor-grabbing"
          onPointerDown={(e) => { drag.current = { x: e.clientX, y: e.clientY, moved: false }; (e.target as HTMLElement).setPointerCapture(e.pointerId); }}
          onPointerMove={(e) => {
            const d = drag.current;
            if (d) {
              const dx = e.clientX - d.x, dy = e.clientY - d.y;
              if (Math.abs(dx) + Math.abs(dy) > 3) d.moved = true;
              view.current.tx += dx;
              view.current.ty += dy;
              d.x = e.clientX;
              d.y = e.clientY;
              setTick((t) => t + 1);
              return;
            }
            const { mx, my } = local(e);
            const h = hitTest(mx, my);
            setHover(h);
            if (h) {
              const { sx, sy } = toScreen(h);
              setHoverPos({ x: sx, y: sy });
            }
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
          onPointerLeave={() => setHover(null)}
        />
        <div className="absolute right-2 top-2 flex flex-col overflow-hidden rounded-lg border border-white/10 bg-zinc-900/80 text-zinc-200">
          <button aria-label="Zoom in" onClick={() => zoomAt(size.w / 2, size.h / 2, 1.4)} className="px-2.5 py-1 hover:bg-white/10">+</button>
          <button aria-label="Zoom out" onClick={() => zoomAt(size.w / 2, size.h / 2, 1 / 1.4)} className="border-t border-white/10 px-2.5 py-1 hover:bg-white/10">−</button>
        </div>
        {hover && (
          <div
            className="pointer-events-none absolute z-10 w-44 overflow-hidden rounded-lg border border-white/15 bg-zinc-900 shadow-2xl"
            style={{ left: Math.min(hoverPos.x + 18, size.w - 186), top: Math.max(8, Math.min(hoverPos.y - 60, size.h - 150)) }}
          >
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={hover.url} alt="" className="h-28 w-full object-cover" />
            <div className="flex items-center justify-between px-2 py-1 text-[11px] text-zinc-300">
              <span>{hover.tag ?? "untagged"}</span>
              {hover.score !== undefined && <span className="font-mono text-violet-300">{hover.score.toFixed(3)}</span>}
            </div>
          </div>
        )}
        <div className="pointer-events-none absolute bottom-2 left-2 text-[11px] text-zinc-500">ctrl + scroll or +/− to zoom · drag to pan · click a photo to find similar</div>
      </div>
      {legend.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-x-3 gap-y-1">
          {legend.slice(0, 18).map((t) => (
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
