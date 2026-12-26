"use client";

import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { ArrowLeft, ArrowRight, ExternalLink, Sparkles, X } from "lucide-react";
import { Skeleton } from "@/components/ui/skeleton";
import { Bouncy, springs } from "./motion-kit";
import { colorFor } from "./EmbeddingMap";

export type Tag = { label: string; p: number };
export type GalleryItem = {
  id: string;
  source: "demo" | "user";
  name: string;
  url: string;
  aspect: number; // width / height
  tags: Tag[];
  author?: string;
  sourceUrl?: string;
};
export type Entry = { item: GalleryItem; score?: number };

function useWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [w, setW] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    setW(el.clientWidth);
    const ro = new ResizeObserver(([e]) => setW(e.contentRect.width));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}

function columnsFor(w: number) {
  if (w < 560) return { cols: 2, gap: 8 };
  if (w < 900) return { cols: 3, gap: 12 };
  if (w < 1180) return { cols: 4, gap: 14 };
  return { cols: 5, gap: 14 };
}

/** Shortest-column masonry; positions are plain numbers so cards can spring between them. */
function layout(entries: Entry[], w: number) {
  const { cols, gap } = columnsFor(w);
  const colW = Math.max(1, (w - gap * (cols - 1)) / cols);
  const heights = new Array(cols).fill(0);
  const pos = entries.map((e) => {
    let c = 0;
    for (let i = 1; i < cols; i++) if (heights[i] < heights[c] - 1) c = i;
    const h = colW / Math.min(2.4, Math.max(0.55, e.item.aspect || 1.5));
    const p = { x: c * (colW + gap), y: heights[c], h };
    heights[c] += h + gap;
    return p;
  });
  return { pos, colW, height: Math.max(0, ...heights) - gap };
}

export function ScoreBadge({ score, rel, rank }: { score: number; rel: number; rank: number }) {
  const hue = 190 + rel * 95; // cyan → violet/pink as similarity rises
  const color = `hsl(${hue} 95% 68%)`;
  const glow = `0 0 ${6 + rel * 20}px hsl(${hue} 95% 60% / ${0.25 + rel * 0.55})`;
  return (
    <motion.div
      initial={{ scale: 0.4, opacity: 0 }}
      animate={rank === 0 ? { scale: 1, opacity: 1, boxShadow: [glow, `0 0 28px hsl(${hue} 95% 60% / 0.9)`, glow] } : { scale: 1, opacity: 1, boxShadow: glow }}
      transition={rank === 0 ? { ...springs.bouncy, boxShadow: { duration: 2.2, repeat: Infinity, ease: "easeInOut" } } : springs.bouncy}
      className="pointer-events-none absolute left-2 top-2 flex items-center gap-1.5 rounded-full border bg-black/60 px-2 py-0.5 font-mono text-[11px] text-white backdrop-blur-md"
      style={{ borderColor: `hsl(${hue} 90% 65% / 0.6)` }}
    >
      <span className="text-white/50">#{rank + 1}</span>
      <span style={{ color }}>{score.toFixed(3)}</span>
    </motion.div>
  );
}

export const Masonry = memo(function Masonry({
  entries,
  onOpen,
  onSimilar,
}: {
  entries: Entry[];
  onOpen: (id: string, rect: DOMRect) => void;
  onSimilar: (id: string) => void;
}) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const reduce = useReducedMotion();
  const { pos, colW, height } = useMemo(() => layout(entries, w || 1000), [entries, w]);
  const scores = entries.map((e) => e.score).filter((s): s is number => s !== undefined);
  const hi = Math.max(...scores, 0);
  const lo = Math.min(...scores, hi);

  return (
    <div ref={ref} className="relative w-full" style={{ height }}>
      {w > 0 && (
        <AnimatePresence initial>
          {entries.map((e, i) => {
            const p = pos[i];
            const rel = e.score !== undefined ? (e.score - lo) / (hi - lo || 1) : 0;
            return (
              <motion.div
                key={e.item.id}
                className="absolute left-0 top-0"
                style={{ width: colW, height: p.h }}
                initial={reduce ? false : { opacity: 0, scale: 0.85, x: p.x, y: p.y + 40 }}
                animate={{ opacity: 1, scale: 1, x: p.x, y: p.y }}
                exit={{ opacity: 0, scale: 0.8, transition: { duration: 0.18 } }}
                transition={{ ...springs.layout, delay: reduce ? 0 : Math.min(i * 0.018, 0.45) }}
              >
                <motion.figure
                  whileHover={{ y: -5, scale: 1.025 }}
                  whileTap={{ scale: 0.97 }}
                  transition={springs.bouncy}
                  className="group relative h-full w-full cursor-zoom-in overflow-hidden rounded-xl border border-white/[0.06] bg-zinc-900 shadow-lg shadow-black/30 transition-shadow duration-300 hover:shadow-2xl hover:shadow-violet-500/20"
                  onClick={(ev) => onOpen(e.item.id, (ev.currentTarget as HTMLElement).getBoundingClientRect())}
                >
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={e.item.url}
                    alt={e.item.tags.map((t) => t.label).join(", ") || e.item.name}
                    loading="lazy"
                    draggable={false}
                    className="h-full w-full object-cover transition duration-500 group-hover:scale-[1.06]"
                  />
                  {e.score !== undefined && <ScoreBadge score={e.score} rel={rel} rank={i} />}
                  {e.item.source === "user" && (
                    <div className="absolute right-2 top-2 rounded-full bg-emerald-500/85 px-2 py-0.5 text-[10px] font-medium text-white shadow-lg shadow-emerald-500/30">yours</div>
                  )}
                  {e.score !== undefined && (
                    <div className="absolute inset-x-0 bottom-0 h-[3px] bg-black/40">
                      <motion.div
                        className="h-full bg-gradient-to-r from-cyan-400 via-violet-500 to-fuchsia-400"
                        initial={{ width: 0 }}
                        animate={{ width: `${Math.max(5, rel * 100)}%` }}
                        transition={springs.soft}
                      />
                    </div>
                  )}
                  <figcaption className="absolute inset-x-0 bottom-0 flex translate-y-2 items-end justify-between gap-2 bg-gradient-to-t from-black/85 via-black/40 to-transparent p-2 pt-10 opacity-0 transition duration-300 group-hover:translate-y-0 group-hover:opacity-100">
                    <div className="flex min-w-0 flex-wrap gap-1">
                      {e.item.tags.slice(0, 2).map((t) => (
                        <span key={t.label} className="flex items-center gap-1 rounded-full bg-white/15 px-1.5 py-0.5 text-[10px] text-white backdrop-blur">
                          <span className="h-1.5 w-1.5 rounded-full" style={{ background: colorFor(t.label) }} />
                          {t.label}
                        </span>
                      ))}
                    </div>
                    <Bouncy
                      onClick={(ev) => {
                        ev.stopPropagation();
                        onSimilar(e.item.id);
                      }}
                      className="flex shrink-0 items-center gap-1 rounded-full bg-white px-2.5 py-1 text-[11px] font-medium text-zinc-900 shadow-lg"
                    >
                      <Sparkles className="h-3 w-3" /> Similar
                    </Bouncy>
                  </figcaption>
                </motion.figure>
              </motion.div>
            );
          })}
        </AnimatePresence>
      )}
    </div>
  );
});

const SKELETON_ASPECTS = [1.5, 0.75, 1.33, 1.5, 1, 1.78, 1.5, 0.8, 1.5, 1.33, 1.2, 1.5, 0.7, 1.6, 1.5];

export function MasonrySkeleton() {
  const [ref, w] = useWidth<HTMLDivElement>();
  const fake = SKELETON_ASPECTS.map((a, i) => ({ item: { id: String(i), aspect: a } as GalleryItem }));
  const { pos, colW, height } = layout(fake, w || 1000);
  return (
    <div ref={ref} className="relative w-full" style={{ height }} aria-busy="true" aria-label="Loading photos">
      {pos.map((p, i) => (
        <motion.div
          key={i}
          className="absolute left-0 top-0"
          style={{ width: colW, height: p.h, x: p.x, y: p.y }}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: i * 0.04 }}
        >
          <Skeleton className="relative h-full w-full overflow-hidden rounded-xl bg-white/[0.04]">
            <motion.div
              className="absolute inset-0 -translate-x-full bg-gradient-to-r from-transparent via-white/[0.06] to-transparent"
              animate={{ x: ["-100%", "100%"] }}
              transition={{ duration: 1.6, repeat: Infinity, ease: "easeInOut", delay: (i % 5) * 0.12 }}
            />
          </Skeleton>
        </motion.div>
      ))}
    </div>
  );
}

/** Spring-zoom lightbox that grows out of the clicked card. */
export function Lightbox({
  item,
  origin,
  score,
  onClose,
  onSimilar,
  onStep,
}: {
  item: GalleryItem | null;
  origin: DOMRect | null;
  score?: number;
  onClose: () => void;
  onSimilar: (id: string) => void;
  onStep: (dir: 1 | -1) => void;
}) {
  useEffect(() => {
    if (!item) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      if (e.key === "ArrowRight") onStep(1);
      if (e.key === "ArrowLeft") onStep(-1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [item, onClose, onStep]);

  const from =
    origin && typeof window !== "undefined"
      ? { x: origin.left + origin.width / 2 - window.innerWidth / 2, y: origin.top + origin.height / 2 - window.innerHeight / 2, scale: 0.35 }
      : { x: 0, y: 40, scale: 0.8 };

  return (
    <AnimatePresence>
      {item && (
        <motion.div
          key="lightbox"
          className="fixed inset-0 z-50 grid place-items-center p-3 sm:p-8"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          onClick={onClose}
          role="dialog"
          aria-modal="true"
          aria-label={item.name}
        >
          <motion.div className="absolute inset-0 bg-black/85" />
          <motion.div
            key={item.id}
            className="relative w-full max-w-4xl overflow-hidden rounded-3xl border border-white/10 bg-zinc-900 shadow-2xl shadow-violet-950/50"
            initial={{ opacity: 0, ...from }}
            animate={{ opacity: 1, x: 0, y: 0, scale: 1 }}
            exit={{ opacity: 0, scale: 0.9, y: 20, transition: { duration: 0.18 } }}
            transition={springs.bouncy}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="relative bg-black">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={item.url} alt={item.tags.map((t) => t.label).join(", ")} className="mx-auto max-h-[62vh] w-full object-contain" />
              {score !== undefined && (
                <div className="absolute left-3 top-3 rounded-full border border-violet-400/50 bg-black/60 px-2.5 py-1 font-mono text-xs text-violet-200 shadow-[0_0_20px_rgba(139,92,246,0.5)] backdrop-blur">
                  similarity {score.toFixed(3)}
                </div>
              )}
              <Bouncy aria-label="Close" onClick={onClose} className="absolute right-3 top-3 grid h-9 w-9 place-items-center rounded-full bg-black/60 text-white backdrop-blur">
                <X className="h-4 w-4" />
              </Bouncy>
              <Bouncy aria-label="Previous photo" onClick={() => onStep(-1)} className="absolute left-3 top-1/2 grid h-10 w-10 -translate-y-1/2 place-items-center rounded-full bg-black/50 text-white backdrop-blur">
                <ArrowLeft className="h-4 w-4" />
              </Bouncy>
              <Bouncy aria-label="Next photo" onClick={() => onStep(1)} className="absolute right-3 top-1/2 grid h-10 w-10 -translate-y-1/2 place-items-center rounded-full bg-black/50 text-white backdrop-blur">
                <ArrowRight className="h-4 w-4" />
              </Bouncy>
            </div>
            <div className="flex flex-col gap-4 p-4 sm:flex-row sm:items-end sm:justify-between sm:p-5">
              <div className="min-w-0 flex-1">
                <div className="truncate text-sm text-white">
                  {item.sourceUrl ? (
                    <a href={item.sourceUrl} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 hover:underline">
                      Photo by {item.author} on Unsplash <ExternalLink className="h-3 w-3" />
                    </a>
                  ) : (
                    item.name
                  )}
                </div>
                <div className="mt-3 space-y-1.5">
                  {item.tags.map((t, i) => (
                    <div key={t.label} className="flex items-center gap-2 text-xs">
                      <span className="w-28 truncate text-zinc-300">{t.label}</span>
                      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-white/10 sm:max-w-56">
                        <motion.div
                          className="h-full rounded-full"
                          style={{ background: colorFor(t.label) }}
                          initial={{ width: 0 }}
                          animate={{ width: `${Math.round(t.p * 100)}%` }}
                          transition={{ ...springs.soft, delay: 0.15 + i * 0.08 }}
                        />
                      </div>
                      <span className="w-9 text-right font-mono text-zinc-500">{Math.round(t.p * 100)}%</span>
                    </div>
                  ))}
                  {item.tags.length === 0 && <span className="text-xs text-zinc-500">No confident tags</span>}
                </div>
              </div>
              <Bouncy
                onClick={() => onSimilar(item.id)}
                className="flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-violet-500 to-cyan-500 px-4 py-2.5 text-sm font-medium text-white shadow-lg shadow-violet-500/30"
              >
                <Sparkles className="h-4 w-4" /> Find similar photos
              </Bouncy>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
