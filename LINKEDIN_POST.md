# LinkedIn post (ready to paste)

I built Lens 🔍, a photo search engine that understands what's *in* your pictures, and it runs entirely in your browser.

Type "a dog on the grass" or "palm trees on a beach" and it finds matching photos, even when they're named IMG_4821.jpg. You can also search with a reference image, click "find similar" on any result, and explore a 2D map where photos cluster by meaning on their own (pets in one corner, desk setups in another, beaches in a third).

How it works:
• OpenAI's CLIP model runs on the GPU via WebGPU (transformers.js + ONNX Runtime), inside a Web Worker so the UI never freezes
• Images and text are embedded into the same 512-dimensional space, and search is cosine similarity with a min-heap top-k
• Zero-shot auto-tagging against 53 labels, with no training data at all
• Embeddings are cached in IndexedDB, so a reload restores your library in seconds
• UMAP / PCA projection draws the interactive embedding map
• Spring physics everywhere (Motion): results reshuffle live as you type, at a measured p95 frame time of 16 ms

The numbers I measured:
⚡ 29–41 images/sec indexing on WebGPU
⚡ ~15–20 ms from typing a query to ranked results
⚡ ~7 ms to search a 10,000-photo library, exact, with no vector database
⚡ 3× faster CPU fallback after enabling cross-origin isolation for multithreaded WASM

And the part I care about most: 🔒 your photos never leave your device. No server, no API keys, no uploads, and hosting costs $0.

Biggest lesson: at personal-library scale, a well-laid-out Float32Array and a dot product beat reaching for a vector DB. Measure before you add infrastructure.

🔗 Live demo: https://lens-search-dun.vercel.app
💻 Code: https://github.com/Zazathorat/lens

I'm looking for software engineering / ML engineering internships. If your team works on applied ML, search or web performance, I'd love to connect!

#MachineLearning #WebGPU #ComputerVision #CLIP #NextJS #TypeScript #OpenToWork #Internship

---

# Resume bullets

- **Built Lens, a privacy-first semantic photo search engine** that runs OpenAI CLIP entirely in the browser (transformers.js, WebGPU, Web Workers, Next.js/TypeScript), indexing **29–41 images/sec** and returning text-to-image results in **~15–20 ms** with zero server or API cost.
- **Engineered a dependency-free vector search core** (contiguous Float32Array, unit-norm dot products, O(n log k) heap top-k) that searches **10,000 embeddings in ~7 ms** with exact results, backed by an IndexedDB cache and **13 unit tests** in CI.
- **Tripled CPU-fallback throughput (1.7 → 5.1 img/s)** by enabling cross-origin isolation for multithreaded WASM, and shipped zero-shot auto-tagging (53 labels) plus an interactive UMAP/PCA embedding map rendered on canvas.
