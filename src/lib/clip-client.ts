"use client";
/* eslint-disable @typescript-eslint/no-explicit-any -- worker messages are untyped JSON */

export type Device = "webgpu" | "wasm";
export type ImageItem = { id: string; blob: Blob; thumb?: boolean };
export type ImageResult = {
  id: string;
  vec?: Float32Array;
  thumb?: Blob | null;
  width?: number;
  height?: number;
  error?: string;
};
export type LoadProgress = { file: string; loaded: number; total: number; status: string };

type Pending = { resolve: (v: any) => void; reject: (e: Error) => void };

/** Promise wrapper around the CLIP Web Worker (public/clip-worker.js). */
export class ClipClient {
  private worker: Worker;
  private pending = new Map<number, Pending>();
  private seq = 0;
  private onProgress?: (p: LoadProgress) => void;
  private readyPromise?: Promise<{ device: Device; dtype: string; ms: number; threads?: number }>;

  constructor() {
    this.worker = new Worker("/clip-worker.js", { type: "module" });
    this.worker.onmessage = (e: MessageEvent) => this.handle(e.data);
    this.worker.onerror = (e: ErrorEvent) => {
      const err = new Error(e.message || "The ML worker failed to start (network blocked or browser unsupported).");
      for (const p of this.pending.values()) p.reject(err);
      this.pending.clear();
    };
  }

  private handle(msg: any) {
    if (msg.type === "progress") {
      this.onProgress?.(msg);
      return;
    }
    const key = msg.type === "ready" || (msg.type === "error" && msg.reqId === undefined) ? -1 : msg.reqId;
    const p = this.pending.get(key);
    if (!p) return;
    this.pending.delete(key);
    if (msg.type === "error") p.reject(new Error(msg.message));
    else p.resolve(msg);
  }

  private call<T>(payload: Record<string, unknown>, transfer: Transferable[] = []): Promise<T> {
    const reqId = ++this.seq;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(reqId, { resolve, reject });
      this.worker.postMessage({ ...payload, reqId }, transfer);
    });
  }

  load(onProgress?: (p: LoadProgress) => void, device?: Device) {
    this.onProgress = onProgress;
    if (!this.readyPromise) {
      this.readyPromise = new Promise((resolve, reject) => {
        this.pending.set(-1, { resolve, reject });
        this.worker.postMessage({ type: "load", device });
      });
    }
    return this.readyPromise;
  }

  async embedText(texts: string[]): Promise<{ vecs: Float32Array[]; ms: number }> {
    return this.call({ type: "embedText", texts });
  }

  async embedImages(items: ImageItem[]): Promise<{ results: ImageResult[]; decodeMs: number; inferMs: number }> {
    return this.call({ type: "embedImages", items });
  }

  async project(data: Float32Array, n: number, dim: number, method: "umap" | "pca") {
    return this.call<{ xy: Float32Array | null; ms: number }>({ type: "project", data, n, dim, method });
  }

  terminate() {
    this.worker.terminate();
  }
}
