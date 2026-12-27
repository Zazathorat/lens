<div align="center">

# 🔍 Lens

**Search your photos by meaning, not filenames. 100% in the browser.**

### [▶ Live demo: lens-search-dun.vercel.app](https://lens-search-dun.vercel.app)

Drop in a folder of photos, then type *“a dog on the grass”* or *“palm trees on a beach”*, search with a reference image, or explore an interactive map of your library. CLIP runs on your GPU via WebGPU. No server, no API keys, and **your photos never leave your device.**

![Next.js](https://img.shields.io/badge/Next.js-16-000?logo=nextdotjs)
![TypeScript](https://img.shields.io/badge/TypeScript-5-3178c6?logo=typescript&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind-4-38bdf8?logo=tailwindcss&logoColor=white)
![Motion](https://img.shields.io/badge/Motion-springs-fff?logo=framer&logoColor=black)
![shadcn/ui](https://img.shields.io/badge/shadcn%2Fui-components-111)
![transformers.js](https://img.shields.io/badge/🤗_transformers.js-4.3-ffcc4d)
![WebGPU](https://img.shields.io/badge/WebGPU-fp16-6d28d9)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-Web-005ced?logo=onnx&logoColor=white)
![IndexedDB](https://img.shields.io/badge/IndexedDB-cache-0f766e)
![Vercel](https://img.shields.io/badge/Vercel-deployed-000?logo=vercel)
[![CI](https://github.com/Zazathorat/lens/actions/workflows/ci.yml/badge.svg)](https://github.com/Zazathorat/lens/actions/workflows/ci.yml)

</div>

## Demo

![Typing a query reshuffles the masonry gallery with spring animations; the lightbox zooms out of a card](docs/demo.gif)

| Search as you type, with glowing similarity scores | Embedding map (UMAP): clusters form on their own |
| --- | --- |
| ![Search results for "palm trees on a beach"](docs/search.jpg) | ![2D UMAP embedding map](docs/map.jpg) |
| **Spring-zoom lightbox with zero-shot tag confidence** | **Mobile (390 px)** |
| ![Lightbox](docs/lightbox.jpg) | <img src="docs/mobile.jpg" alt="Mobile layout" width="300"> |

## Features

- **Natural-language search.** Type what you remember; results are ranked by cosine similarity with the score on every card.
- **Search by image.** Upload a reference photo, or hit **Find similar** on any result or on any point of the map.
- **Zero-shot auto-tagging.** Every photo is scored against 53 labels (“beach”, “dog”, “laptop”…) with no training; click a tag to filter.
- **Interactive embedding map.** 512-d CLIP vectors projected to 2D with **UMAP** or **PCA**. Pan, zoom, hover to preview, and watch a query light up its neighbourhood.
- **Indexing you can watch.** Live progress bar with images/sec, plus a built-in **Run benchmark** button.
- **Instant demo.** 56 Unsplash-licensed photos ship with the app, so visitors can try it right away.
- **Persistent and private.** Embeddings and thumbnails live in IndexedDB on your machine; reloads restore the library in 3–5 s without re-embedding.
- **Works without WebGPU.** Falls back to multithreaded WASM (cross-origin isolated with COOP/COEP) automatically.

### Design and motion

- **Motion everywhere, on springs.** Built with [Motion](https://motion.dev). The headline springs in word by word, sections stagger in, buttons lift on hover and squish on press, and stat numbers count up.
- **Masonry that reshuffles as you type.** A shortest-column masonry layout with absolutely positioned cards, so each result springs to its new slot when the ranking changes. Only transforms are animated.
- **Glowing similarity badges.** Colour and glow scale with relative score; the #1 result pulses.
- **Spring-zoom lightbox** that grows out of the clicked card, with keyboard navigation (← → Esc) and animated tag-confidence bars.
- **Smooth embedding map.** A single `requestAnimationFrame` loop eases zoom and pan and glides points when you switch UMAP ↔ PCA. It sleeps when nothing moves.
- **Premium dark theme.** Glassmorphism cards, a drifting aurora background (transform-only), shadcn/ui primitives, Geist plus *Instrument Serif* display type, toasts (sonner), and confetti when your own photos finish indexing.
- **Polished states.** Skeleton masonry with a shimmer, a model-download card with progress, a floating indexing pill with live img/s, and empty and error states with recovery actions.
- **Accessible motion.** `prefers-reduced-motion` disables the aurora, shimmer, confetti and spring transitions (`MotionConfig reducedMotion="user"`). Verified in an emulated reduced-motion browser.

## How it works

```mermaid
flowchart LR
  subgraph Main["Main thread (React / Next.js)"]
    UI["Search bar · gallery · map"]
    IDX["VectorIndex<br/>flat Float32Array<br/>dot product + min-heap top-k"]
    DB[("IndexedDB<br/>vectors + thumbnails")]
  end
  subgraph Worker["Web Worker"]
    TJS["transformers.js 4"]
    V["CLIP ViT-B/32<br/>vision tower"]
    T["CLIP text tower"]
    U["UMAP projection"]
  end
  GPU[["WebGPU fp16<br/>(fallback: WASM q8 × threads)"]]
  HF[("Hugging Face Hub<br/>model weights, cached once")]

  Photos["Your photos / demo set"] -->|Blob| TJS
  UI -->|query text| T
  TJS --> V & T
  V & T --- GPU
  HF -.->|first visit only| TJS
  V -->|512-d unit vectors| IDX
  T -->|512-d query vector| IDX
  IDX <--> DB
  IDX -->|ranked hits + scores| UI
  IDX -->|matrix| U -->|2D points| UI
```

1. **Embed.** Each photo is decoded and shrunk to a 224 px short edge in the worker (`createImageBitmap` + `OffscreenCanvas`), then CLIP’s vision tower turns it into a 512-d vector. Vectors are L2-normalised and cached in IndexedDB with a WebP thumbnail.
2. **Query.** Text goes through CLIP’s text tower into the *same* 512-d space. CLIP was trained contrastively on 400M image–caption pairs, so “palm trees on a beach” lands near photos of palm trees on a beach.
3. **Rank.** Because every vector is unit length, cosine similarity is a single dot product. `VectorIndex` stores all rows in one contiguous `Float32Array` and keeps the best *k* with a min-heap (O(n log k)). Exact brute-force search over 10,000 photos takes ~7 ms, so an ANN index isn’t needed at personal-library scale.
4. **Tag.** Each image vector is compared with the 53 label prompts (`"a photo of {label}"`), scaled by CLIP’s logit scale (100) and softmaxed. Tags above a confidence threshold are shown.
5. **Map.** The packed matrix is projected to 2D with UMAP (in the worker) or a hand-written PCA (power iteration with deflation), then drawn on a `<canvas>` with thumbnails.

## Performance (measured)

Measured on the production build in Chrome 156 on Windows 11, with an NVIDIA RTX 40-series (Lovelace) GPU and a 12-thread CPU. Each figure comes from the in-app **Run benchmark** button (p50 over 12 queries) or the live indexing counter, on a cold IndexedDB with the 56-photo demo set.

| Metric | WebGPU (fp16) | WASM (q8, 8 threads) |
| --- | --- | --- |
| **Indexing throughput**, end to end (fetch + decode + resize + CLIP) | **29–41 img/s** (3 runs) | **5.1 img/s** |
| CLIP vision model only | 37–53 img/s | 5.5 img/s |
| Text query → vector (p50) | 18 ms | 9.6 ms |
| Search 56 photos (p50) | 0.08–0.2 ms | 0.1 ms |
| Search 10,000 photos (p50, synthetic 512-d) | 6.1–7.2 ms | 6.9 ms |
| **Query latency**, typed text → ranked results | **~15–20 ms** | ~10 ms |
| Model ready, warm (browser cache) | 2.8–4.7 s | 4.4 s |
| UMAP projection of 56 photos | 199 ms | n/a |

- Enabling cross-origin isolation (COOP `same-origin` + COEP `credentialless`) let ONNX Runtime use WASM threads: CPU indexing went from **1.7 → 5.1 img/s (3×)**.
- The tiny text tower is actually faster on the multithreaded CPU than on the GPU, because GPU dispatch overhead dominates for a single short sequence.
- First visit downloads the CLIP weights once (≈300 MB fp16 for WebGPU). After that they’re served from the browser cache.
- Unit tests (Node’s built-in runner) also time brute-force top-20 over 10k × 512 at **~10 ms/query**.

Try `?device=wasm` to force the CPU path.

### Animation frame times (measured)

Recorded with a `requestAnimationFrame` probe while a puppeteer script drove the production build in Chrome 156 on the same machine (raw data in [`docs/frame-timing.json`](docs/frame-timing.json)):

| Interaction | Avg fps | p95 frame time | Frames > 33 ms |
| --- | --- | --- | --- |
| Typing a query (results reshuffle live) | 110 | 16.0 ms | 5 of 464 |
| Switching queries (30 cards spring to new slots) | 112 | 15.8 ms | 2 of 373 |
| Opening the lightbox | 70 | 23.3 ms | 1 of 88 |
| Map zoom (eased) | 123 | 8.5 ms | 0 |
| Map pan | 125 | 8.4 ms | 0 |

Two changes got here: memoising the masonry, so keystrokes don't re-render 56 cards, and dropping a stacked double `backdrop-filter` from the lightbox. Before them, the slowest frame while typing was 388 ms; after, it was 79 ms. Throughout these runs there was at most one main-thread long task over 50 ms per run.

## Run locally

```bash
git clone https://github.com/Zazathorat/lens && cd lens
npm install
npm run dev        # http://localhost:3000
npm test           # vector-search unit tests (node --test, zero extra deps)
npm run typecheck && npm run lint
```

No environment variables or API keys are needed. The model loads from the Hugging Face Hub and transformers.js from jsDelivr, both straight into the browser.

## Tests

`tests/vector.test.ts` has 13 tests covering normalisation, cosine edge cases (zero vector, scale invariance), heap top-k against a full sort on 2,000 random scores, exact nearest neighbour against a brute-force oracle over 300 × 512-d vectors (with buffer growth), self-match ≈ 1.0, exclusion, upserts, dimension checks, softmax temperature, PCA cluster separation and a 10k-vector performance smoke test. CI runs lint, typecheck and tests on every push.

## Project structure

```
public/clip-worker.js        CLIP + UMAP in a module Web Worker (transformers.js from CDN)
src/lib/vector.ts            VectorIndex, cosine, heap top-k, softmax, PCA (dependency-free)
src/lib/clip-client.ts       Promise wrapper around the worker
src/lib/db.ts                IndexedDB cache for vectors + thumbnails
src/lib/labels.ts            zero-shot label vocabulary + example queries
src/components/Lens.tsx      app: indexing pipeline, search, tags, benchmark, page layout
src/components/Gallery.tsx   spring masonry, glowing score badges, lightbox, skeletons
src/components/EmbeddingMap.tsx  canvas map: rAF-eased pan/zoom, gliding points, hover previews
src/components/motion-kit.tsx    shared springs, Bouncy button, Reveal, CountUp, SplitWords
src/components/ui/           shadcn/ui primitives (button, badge, skeleton, sonner, tooltip)
tests/vector.test.ts         unit tests
```

## Credits

- Demo photos: [Unsplash](https://unsplash.com) photographers under the Unsplash License, served via [Lorem Picsum](https://picsum.photos). Each photo’s author and source link appear in the app (click a photo) and in `src/lib/demo-credits.json`.
- Model: [Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32), an ONNX export of OpenAI CLIP ViT-B/32.
- [transformers.js](https://github.com/huggingface/transformers.js), [ONNX Runtime Web](https://onnxruntime.ai) and [umap-js](https://github.com/PAIR-code/umap-js).

## License

MIT
