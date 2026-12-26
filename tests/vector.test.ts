import { test } from "node:test";
import assert from "node:assert/strict";
import { VectorIndex, cosine, normalize, pca2d, softmax, topK, l2norm } from "../src/lib/vector.ts";

// deterministic PRNG so tests never flake
function rng(seed: number) {
  return () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 2 ** 32 - 0.5;
  };
}
const rand = rng(42);
const randVec = (d: number) => Float32Array.from({ length: d }, rand);

test("normalize gives unit length and keeps direction", () => {
  const v = normalize([3, 4]);
  assert.ok(Math.abs(l2norm(v) - 1) < 1e-6);
  assert.ok(Math.abs(v[0] - 0.6) < 1e-6 && Math.abs(v[1] - 0.8) < 1e-6);
});

test("normalize handles the zero vector without NaN", () => {
  const v = normalize([0, 0, 0]);
  assert.deepEqual([...v], [0, 0, 0]);
});

test("cosine: identical=1, orthogonal=0, opposite=-1, scale invariant", () => {
  assert.ok(Math.abs(cosine([1, 2, 3], [2, 4, 6]) - 1) < 1e-9);
  assert.equal(cosine([1, 0], [0, 5]), 0);
  assert.ok(Math.abs(cosine([1, 1], [-1, -1]) + 1) < 1e-9);
});

test("topK returns the k largest indices in descending order", () => {
  const s = [0.1, 0.9, 0.3, 0.7, 0.5];
  assert.deepEqual(topK(s, 3), [1, 3, 4]);
  assert.deepEqual(topK(s, 10), [1, 3, 4, 2, 0]);
  assert.deepEqual(topK(s, 0), []);
});

test("topK honours the skip predicate and ignores NaN", () => {
  assert.deepEqual(topK([0.9, NaN, 0.5, 0.8], 2, (i) => i === 0), [3, 2]);
});

test("topK matches a full sort on random data", () => {
  const s = Array.from({ length: 2000 }, rand);
  const expected = s.map((v, i) => [v, i] as const).sort((a, b) => b[0] - a[0]).slice(0, 25).map((x) => x[1]);
  assert.deepEqual(topK(s, 25), expected);
});

test("VectorIndex finds the exact nearest neighbour (brute-force oracle)", () => {
  const dim = 512;
  const idx = new VectorIndex(dim, 4); // small capacity forces growth
  const vecs: Float32Array[] = [];
  for (let i = 0; i < 300; i++) {
    const v = randVec(dim);
    vecs.push(v);
    idx.add(`img${i}`, v);
  }
  assert.equal(idx.size, 300);
  for (let t = 0; t < 20; t++) {
    const q = randVec(dim);
    let best = -1, bestScore = -Infinity;
    vecs.forEach((v, i) => {
      const c = cosine(q, v);
      if (c > bestScore) { bestScore = c; best = i; }
    });
    const [hit] = idx.search(q, 1);
    assert.equal(hit.id, `img${best}`);
    assert.ok(Math.abs(hit.score - bestScore) < 1e-5);
  }
});

test("VectorIndex: a stored vector is its own top hit with score≈1, exclude works", () => {
  const idx = new VectorIndex(8);
  for (let i = 0; i < 10; i++) idx.add(String(i), randVec(8));
  const q = idx.get("7")!;
  const [self] = idx.search(q, 1);
  assert.equal(self.id, "7");
  assert.ok(Math.abs(self.score - 1) < 1e-5);
  const hits = idx.search(q, 3, new Set(["7"]));
  assert.ok(hits.every((h) => h.id !== "7"));
  assert.equal(hits.length, 3);
  assert.ok(hits[0].score >= hits[1].score && hits[1].score >= hits[2].score);
});

test("VectorIndex.add replaces an existing id instead of duplicating", () => {
  const idx = new VectorIndex(2);
  idx.add("a", [1, 0]);
  idx.add("a", [0, 1]);
  assert.equal(idx.size, 1);
  assert.deepEqual([...idx.get("a")!], [0, 1]);
});

test("VectorIndex rejects wrong dimensionality", () => {
  const idx = new VectorIndex(4);
  assert.throws(() => idx.add("x", [1, 2, 3]));
});

test("softmax sums to 1 and sharpens with low temperature", () => {
  const p = softmax([1, 2, 3]);
  assert.ok(Math.abs(p.reduce((a, b) => a + b, 0) - 1) < 1e-6);
  const sharp = softmax([1, 2, 3], 0.01);
  assert.ok(sharp[2] > 0.999);
});

test("pca2d separates two clusters along the first component", () => {
  const dim = 64, n = 40;
  const a = randVec(dim), b = randVec(dim);
  const data = new Float32Array(n * dim);
  for (let r = 0; r < n; r++) {
    const c = r < n / 2 ? a : b;
    for (let i = 0; i < dim; i++) data[r * dim + i] = c[i] * 3 + rand() * 0.1;
  }
  const xy = pca2d(data, n, dim);
  assert.equal(xy.length, n * 2);
  for (const v of xy) assert.ok(v >= -1.0001 && v <= 1.0001);
  const xs = Array.from({ length: n }, (_, r) => xy[2 * r]);
  const left = xs.slice(0, n / 2), right = xs.slice(n / 2);
  const sepOk = Math.max(...left) < Math.min(...right) || Math.min(...left) > Math.max(...right);
  assert.ok(sepOk, "clusters should not overlap on PC1");
});

test("search over 10k × 512 stays fast (perf smoke test)", () => {
  const dim = 512, n = 10_000;
  const idx = new VectorIndex(dim, n);
  for (let i = 0; i < n; i++) idx.add(String(i), randVec(dim));
  const q = randVec(dim);
  idx.search(q, 20); // warm-up
  const t0 = performance.now();
  const runs = 20;
  for (let i = 0; i < runs; i++) idx.search(q, 20);
  const ms = (performance.now() - t0) / runs;
  console.log(`  brute-force top-20 over ${n} x ${dim}: ${ms.toFixed(2)} ms/query`);
  assert.ok(ms < 200);
});
