# TileGGUF — a faster, lower-RAM access structure for GGUF models

Working draft, 2026-12-18. Not implemented or benchmarked yet.

## The honest starting point

Reordering bytes alone cannot make a dense model dramatically faster.
Decode is memory-bandwidth bound: each token streams most of the weights
from RAM/VRAM. A new structure only wins big if it does at least one of:

1. **Touches fewer bytes per token** (sparsity, mixed precision, two-stage heads)
2. **Amortizes one weight pass over several tokens** (speculative decoding)
3. **Keeps the hot bytes in faster memory** (VRAM / cache / pinned RAM)
4. **Streams the rest perfectly** (sequential, prefetchable, no page-fault stalls)

TileGGUF is a converted sidecar format (`.ggt`) built from an existing GGUF,
plus a runtime scheduler. It does not require retraining the model.

## Core idea: neuron-cluster tiles

In a transformer, the FFN is roughly two-thirds of the weights, but for any
single token many FFN neurons contribute almost nothing. GGUF stores gate,
up, and down as three separate dense matrices, so skipping neurons still
touches scattered rows/columns in three places.

TileGGUF instead:

- **Permutes FFN neurons** by co-activation, measured on local calibration
  prompts. Reordering gate/up rows and down columns consistently is
  mathematically the same network (only float summation order changes).
- **Groups neurons into tiles** (starting point: 64–256 neurons/tile).
  Each tile stores its gate slice, up slice, and down slice contiguously,
  in execution order, so one tile = one sequential read.
- **Stores a cheap screening sketch per tile** (1–2 bit gate approximation
  or a low-rank predictor) so the runtime can estimate tile importance
  *before* loading the full tile.
- **Selects a per-layer tile budget** adaptively: sensitive layers keep
  more tiles, robust layers skip aggressively. An exact mode (all tiles)
  remains available as fallback and for quality comparison.

Illustrative math for an 8B Q4 model (~4.9 GB): FFN ≈ 70% of bytes.
Skipping 70% of FFN work cuts bytes/token to roughly 45% of dense
(≈2.2x bandwidth headroom); skipping 85% reaches roughly 34% (≈2.9x),
before predictor overhead. These are upper bounds to test, not claims —
SwiGLU models have softer sparsity than ReLU models, so quality must be
measured per model.

## Supporting structures

- **Hot/cold placement:** frequently used tiles are pinned in VRAM or RAM;
  cold tiles stay memory-mapped or on NVMe behind an explicit cache budget
  (e.g. "run this 30B model in 6 GB RSS"), prefetched with io_uring /
  madvise while the current layer computes (double buffering).
- **Mixed precision by hotness:** hot tiles at Q4/Q5, cold tiles at Q2/Q3,
  optionally as base plane + residual plane so a selected cold tile can be
  refined only when it matters.
- **SIMD-friendly layout inside tiles:** scales/mins separated from packed
  nibbles (structure-of-arrays), blocks interleaved by thread shard and
  SIMD lane, 64 B cache-line alignment inside tiles, 4 KB alignment for
  cold tiles so page-in is clean. Each thread reads its own contiguous
  shard — no false sharing, NUMA-local where possible.
- **Attention:** QKV fused and interleaved by head; KV cache paged and
  quantized (Q8/Q4) with per-head sensitivity, since long context can
  rival the weights themselves.
- **LM head two-stage search:** vocabulary rows clustered offline; score
  cluster centroids first, then exact rows only in top clusters. The head
  is a full vocab×hidden matvec every token, so this is real bytes saved.
  Input embedding stays row-on-demand (only one row is ever needed).
- **Speculative-ready batching:** tiles laid out so verifying k draft
  tokens reuses one weight pass as a small matrix-matrix product instead
  of k matrix-vector passes.

## File layout sketch

```
header            magic, version, source GGUF hash, architecture, flags
manifest          tokenizer/config reference, calibration profile id
layer directory   per-layer offsets, tile counts, sensitivity/budget table
tile directory    offset, length, hotness, precision, checksum per tile
screening plane   per-tile gate sketches / predictor weights
hot region        pinned tiles, execution order, huge-page friendly
cold region       mmap/NVMe tiles, 4 KB aligned, prefetch-ordered
kv/head metadata  head cluster centroids, KV paging parameters
```

## Prototype plan (measure at every step)

0. **Baseline:** llama.cpp on the target machine/model — decode tok/s,
   prefill tok/s, RSS, page faults, bytes read per token.
1. **Repack-only converter:** same math, tiled/thread-sharded layout.
   Proves layout gains and the converter; expect modest (5–30%), not magic.
2. **Oracle sparsity test:** skip FFN tiles using true activations.
   This gives the speed/quality upper bound before building a predictor.
3. **Predictor + screening plane:** replace the oracle; measure how much
   of the oracle gain survives and what perplexity/task quality costs.
4. **Hot/cold cache with RAM budget:** cap RSS, stream cold tiles,
   measure on models larger than RAM.
5. **KV paging + two-stage LM head**, then speculative verification.

Practical route: fork ggml/llama.cpp for kernels, tokenizer, and model
support; write the converter and benchmark harness in Rust. Writing a
whole engine from scratch first would waste months re-solving solved
problems.

## Validation rules

- Report bytes/token and RSS alongside tok/s — speed without those is noise.
- Quality: perplexity delta plus a small fixed task set, exact mode vs
  sparse mode, per model. No silent quality loss.
- Ablations: layout only / oracle / predictor / hot-cold, separately.
- Compare against tuned llama.cpp (Q4_K_M, flash attention, right thread
  count), not against default settings.

## Open decisions

- Target first: CPU-only desktop, Android, or CPU+small GPU?
- Priority: more tok/s, lower RAM, or running bigger-than-RAM models?
- Exact output required, or is a measured small quality loss acceptable?
- First model/architecture to support (suggest one small Llama/Qwen GGUF).

## Unified tiers: CPU + GPU + RAM + SSD combined (Hamza, 2026-12-18)

Not separate CPU/GPU worlds and not layer offload where one side
idles. One scheduler places tiles by hotness across VRAM, pinned RAM,
and SSD streaming cache, based on *available* memory at runtime with
headroom against swapping. GPU and CPU compute their own tiles in
parallel; shares balance by tier bandwidth. Reads are parallel:
multiple IO threads fetch SSD tile misses concurrently and prefetch
while compute runs — serial reads waste the device queue depth.
Goal: maximum efficiency from the whole machine at once.

Prototype v0.1 implements the probe, GGUF inspector, planner,
benchmark tool, and localhost GUI in Rust (zero dependencies).
Experiment conclusions that changed defaults are in
`experiments/RESULTS.md`: auto-tune compute threads, 4 IO threads,
128-neuron tiles, and cache sized to the hot core or it thrashes.
