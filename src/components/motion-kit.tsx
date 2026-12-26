"use client";

import { animate, motion, useInView, useReducedMotion, type HTMLMotionProps } from "motion/react";
import { useEffect, useRef, type ReactNode } from "react";

/** Shared spring presets so every interaction feels like the same physical system. */
export const springs = {
  bouncy: { type: "spring", stiffness: 420, damping: 22, mass: 0.8 },
  snappy: { type: "spring", stiffness: 520, damping: 34 },
  soft: { type: "spring", stiffness: 180, damping: 24 },
  layout: { type: "spring", stiffness: 300, damping: 30, mass: 0.9 },
} as const;

/** A button with hover lift and press squish. */
export function Bouncy({ children, className, ...props }: HTMLMotionProps<"button">) {
  return (
    <motion.button
      whileHover={{ y: -2, scale: 1.03 }}
      whileTap={{ scale: 0.94, y: 0 }}
      transition={springs.bouncy}
      className={className}
      {...props}
    >
      {children}
    </motion.button>
  );
}

/** Fade + rise into view once, with optional stagger index. */
export function Reveal({ children, className, delay = 0, y = 24 }: { children: ReactNode; className?: string; delay?: number; y?: number }) {
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { once: true, margin: "-60px" });
  return (
    <motion.div
      ref={ref}
      className={className}
      initial={{ opacity: 0, y, filter: "blur(6px)" }}
      animate={inView ? { opacity: 1, y: 0, filter: "blur(0px)" } : undefined}
      transition={{ ...springs.soft, delay }}
    >
      {children}
    </motion.div>
  );
}

/** Number that counts up to its value with an ease-out. */
export function CountUp({ value, decimals = 0, suffix = "", className }: { value: number; decimals?: number; suffix?: string; className?: string }) {
  const ref = useRef<HTMLSpanElement>(null);
  const prev = useRef(0);
  const reduce = useReducedMotion();
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const fmt = (v: number) => `${v.toFixed(decimals)}${suffix}`;
    if (reduce || !Number.isFinite(value)) {
      el.textContent = fmt(value);
      prev.current = value;
      return;
    }
    const controls = animate(prev.current, value, {
      duration: 0.9,
      ease: [0.16, 1, 0.3, 1],
      onUpdate: (v) => (el.textContent = fmt(v)),
    });
    prev.current = value;
    return () => controls.stop();
  }, [value, decimals, suffix, reduce]);
  return <span ref={ref} className={className}>{`${(0).toFixed(decimals)}${suffix}`}</span>;
}

/** Headline whose words spring in one after another. */
export function SplitWords({ text, className, wordClassName, delay = 0 }: { text: string; className?: string; wordClassName?: (w: string, i: number) => string | undefined; delay?: number }) {
  const words = text.split(" ");
  return (
    <span className={className}>
      {words.map((w, i) => (
        <motion.span
          key={i}
          className={`inline-block will-change-transform ${wordClassName?.(w, i) ?? ""}`}
          initial={{ opacity: 0, y: 28, rotateX: -40, filter: "blur(8px)" }}
          animate={{ opacity: 1, y: 0, rotateX: 0, filter: "blur(0px)" }}
          transition={{ ...springs.bouncy, delay: delay + i * 0.07 }}
        >
          {w}
          {i < words.length - 1 ? " " : ""}
        </motion.span>
      ))}
    </span>
  );
}
