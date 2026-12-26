/**
 * Tiny, dependency-free vector math for semantic search.
 * All CLIP embeddings are L2-normalised on insert, so cosine similarity
 * reduces to a dot product over a flat Float32Array (cache friendly).
 */

export type Hit = { id: string; score: number };

export function l2norm(v: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  return Math.sqrt(s);
}

export function normalize(v: ArrayLike<number>): Float32Array {
  const out = new Float32Array(v.length);
  const n = l2norm(v) || 1;
  for (let i = 0; i < v.length; i++) out[i] = v[i] / n;
  return out;
}

export function dot(a: ArrayLike<number>, b: ArrayLike<number>, bOffset = 0): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[bOffset + i];
  return s;
}

export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const d = l2norm(a) * l2norm(b);
  return d === 0 ? 0 : dot(a, b) / d;
}

/** Indices of the k largest scores, highest first. O(n log k) with a min-heap. */
export function topK(scores: ArrayLike<number>, k: number, skip?: (i: number) => boolean): number[] {
  if (k <= 0) return [];
  const heap: number[] = []; // min-heap of indices keyed by score
  const less = (x: number, y: number) => scores[heap[x]] < scores[heap[y]];
  const swap = (x: number, y: number) => {
    const t = heap[x];
    heap[x] = heap[y];
    heap[y] = t;
  };
  const up = (i: number) => {
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!less(i, p)) break;
      swap(i, p);
      i = p;
    }
  };
  const down = (i: number) => {
    for (;;) {
      const l = 2 * i + 1;
      const r = l + 1;
      let m = i;
      if (l < heap.length && less(l, m)) m = l;
      if (r < heap.length && less(r, m)) m = r;
      if (m === i) break;
      swap(i, m);
      i = m;
    }
  };
  for (let i = 0; i < scores.length; i++) {
    if (skip && skip(i)) continue;
    if (Number.isNaN(scores[i])) continue;
    if (heap.length < k) {
      heap.push(i);
      up(heap.length - 1);
    } else if (scores[i] > scores[heap[0]]) {
      heap[0] = i;
      down(0);
    }
  }
  return heap.sort((a, b) => scores[b] - scores[a] || a - b);
}

export function softmax(logits: ArrayLike<number>, temperature = 1): Float32Array {
  const out = new Float32Array(logits.length);
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) max = Math.max(max, logits[i] / temperature);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    out[i] = Math.exp(logits[i] / temperature - max);
    sum += out[i];
  }
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

/** Brute-force exact cosine index over normalised vectors stored in one flat buffer. */
export class VectorIndex {
  readonly dim: number;
  private buf: Float32Array;
  private ids: string[] = [];
  private pos = new Map<string, number>();

  constructor(dim: number, capacity = 256) {
    this.dim = dim;
    this.buf = new Float32Array(dim * Math.max(1, capacity));
  }

  get size(): number {
    return this.ids.length;
  }

  has(id: string): boolean {
    return this.pos.has(id);
  }

  /** Insert or replace. The vector is normalised on the way in. */
  add(id: string, vec: ArrayLike<number>): void {
    if (vec.length !== this.dim) throw new Error(`expected dim ${this.dim}, got ${vec.length}`);
    const v = normalize(vec);
    let row = this.pos.get(id);
    if (row === undefined) {
      row = this.ids.length;
      if ((row + 1) * this.dim > this.buf.length) {
        const next = new Float32Array(this.buf.length * 2);
        next.set(this.buf);
        this.buf = next;
      }
      this.ids.push(id);
      this.pos.set(id, row);
    }
    this.buf.set(v, row * this.dim);
  }

  get(id: string): Float32Array | undefined {
    const row = this.pos.get(id);
    if (row === undefined) return undefined;
    return this.buf.slice(row * this.dim, (row + 1) * this.dim);
  }

  /** Cosine similarity of query against every row. */
  scores(query: ArrayLike<number>): Float32Array {
    const q = normalize(query);
    const n = this.ids.length;
    const out = new Float32Array(n);
    const d = this.dim;
    const b = this.buf;
    for (let r = 0; r < n; r++) {
      let s = 0;
      const o = r * d;
      for (let i = 0; i < d; i++) s += q[i] * b[o + i];
      out[r] = s;
    }
    return out;
  }

  search(query: ArrayLike<number>, k = 10, exclude?: Set<string>): Hit[] {
    const s = this.scores(query);
    const idx = topK(s, k, exclude ? (i) => exclude.has(this.ids[i]) : undefined);
    return idx.map((i) => ({ id: this.ids[i], score: s[i] }));
  }

  /** Copy of the packed rows, for projection (PCA/UMAP) or export. */
  matrix(): { ids: string[]; data: Float32Array } {
    return { ids: [...this.ids], data: this.buf.slice(0, this.ids.length * this.dim) };
  }
}

/**
 * Project n×dim rows to 2D with PCA (power iteration + deflation).
 * Returns a Float32Array of length 2n, centred and scaled to [-1, 1].
 */
export function pca2d(data: Float32Array, n: number, dim: number, iters = 60): Float32Array {
  const out = new Float32Array(n * 2);
  if (n === 0) return out;
  const mean = new Float64Array(dim);
  for (let r = 0; r < n; r++) for (let i = 0; i < dim; i++) mean[i] += data[r * dim + i] / n;
  const X = new Float64Array(n * dim);
  for (let r = 0; r < n; r++) for (let i = 0; i < dim; i++) X[r * dim + i] = data[r * dim + i] - mean[i];

  const comps: Float64Array[] = [];
  for (let c = 0; c < 2; c++) {
    // deterministic start vector
    let v = new Float64Array(dim);
    for (let i = 0; i < dim; i++) v[i] = Math.sin(i * 12.9898 + c * 78.233) + 1e-3;
    for (let it = 0; it < iters; it++) {
      // w = Xᵀ X v
      const xv = new Float64Array(n);
      for (let r = 0; r < n; r++) {
        let s = 0;
        for (let i = 0; i < dim; i++) s += X[r * dim + i] * v[i];
        xv[r] = s;
      }
      const w = new Float64Array(dim);
      for (let r = 0; r < n; r++) for (let i = 0; i < dim; i++) w[i] += X[r * dim + i] * xv[r];
      for (const p of comps) {
        let pr = 0;
        for (let i = 0; i < dim; i++) pr += w[i] * p[i];
        for (let i = 0; i < dim; i++) w[i] -= pr * p[i];
      }
      let nrm = 0;
      for (let i = 0; i < dim; i++) nrm += w[i] * w[i];
      nrm = Math.sqrt(nrm);
      if (nrm < 1e-12) break;
      for (let i = 0; i < dim; i++) w[i] /= nrm;
      v = w;
    }
    comps.push(v);
  }
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < 2; c++) {
      let s = 0;
      for (let i = 0; i < dim; i++) s += X[r * dim + i] * comps[c][i];
      out[r * 2 + c] = s;
    }
  }
  return rescale2d(out);
}

/** Centre a 2n point cloud and scale it uniformly into [-1, 1]. */
export function rescale2d(pts: Float32Array): Float32Array {
  const n = pts.length / 2;
  if (n === 0) return pts;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (let r = 0; r < n; r++) {
    minX = Math.min(minX, pts[2 * r]);
    maxX = Math.max(maxX, pts[2 * r]);
    minY = Math.min(minY, pts[2 * r + 1]);
    maxY = Math.max(maxY, pts[2 * r + 1]);
  }
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const half = Math.max(maxX - minX, maxY - minY) / 2 || 1;
  const out = new Float32Array(pts.length);
  for (let r = 0; r < n; r++) {
    out[2 * r] = (pts[2 * r] - cx) / half;
    out[2 * r + 1] = (pts[2 * r + 1] - cy) / half;
  }
  return out;
}
