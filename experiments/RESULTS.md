# TileGGUF experiment results (v0.1 prototype)

Date: 2026-12-18. Machine: shared VM, 4 vCPU (AVX-512), 7.8 GiB RAM,
no GPU. Timings are medians of 3 runs; a shared VM is noisy, so treat
absolute numbers as directional and ratios as the signal. The "SSD"
tier reads a temp file that the OS page-caches, so streaming numbers
show cache/parallel-read behavior, not cold NVMe bandwidth. The FFN is
synthetic with a power-law neuron-importance profile: this proves the
structure/kernel, not real-model quality.

Reproduce: `python3 experiments/run_experiments.py` (raw data in
`experiments/raw.json`).

## 1. Keep fraction: speed vs error tradeoff

hidden 1024, intermediate 4096, tile 128 neurons, 4 threads.

| keep | speedup vs dense | rel. error | bytes/token |
|------|------------------|------------|-------------|
| 10%  | 7.66x | 0.371 | 9% |
| 20%  | 3.43x | 0.292 | 19% |
| 30%  | 3.38x | 0.236 | 31% |
| 40%  | 2.48x | 0.195 | 41% |
| 50%  | 1.57x | 0.177 | 50% |
| 70%  | 1.28x | 0.122 | 69% |
| 100% | 0.86x | 0.000 | 100% |

Conclusion: bytes avoided convert to speed roughly proportionally,
confirming decode is bandwidth-bound and tile skipping attacks the
right term. Static hot-tile selection alone leaves large error; the
next build step is the per-token screening predictor, judged against
this curve. Keep=100% being slower than dense shows selection/thread
chunking overhead is real and must stay small.

## 2. Compute threads: more is not always faster

keep 30%: 1 thread dense 13.93 ms / tile 4.29 ms; 2 threads 9.19 /
3.19 ms; 4 threads 9.29 / 3.61 ms.

Conclusion: on this 4-vCPU shared VM, 2 threads beat 4. The runtime
must auto-tune thread count on the actual machine instead of assuming
cores = speed. Implemented: `tilegguf bench --threads 0` auto-tunes.

## 3. Tile size: 64–128 neurons is the sweet spot

keep 30%: tile 32 → 1.77x, 64 → 3.40x, 128 → 3.00x, 256 → 2.30x,
512 → 2.71x (error 0.236–0.259 across sizes).

Conclusion: very small tiles drown in selection/scheduling overhead;
very large tiles waste bytes on cold neurons inside a selected tile.
Default stays 128, 64 worth testing on real models.

## 4. Parallel SSD reads beat serial reads

Bigger synthetic model (hidden 2048, intermediate 8192), 1 MB cache
forcing misses, 8.40 MB IO/token:

| io-threads | stream ms/token |
|------------|-----------------|
| 1 (serial) | 16.97 |
| 2 | 18.44 |
| 4 | 13.27 |
| 8 | 14.84 |

Conclusion: parallel reads (4 IO threads) cut streaming time ~22%
vs serial, even with page-cached reads; 8 threads regress from CPU
contention with compute threads. Default io-threads = 4. On cold
NVMe the latency-hiding win should be larger; verify on real hardware.

## 5. SSD cache must hold the hot core, or it thrashes completely

Same bigger model, selected working set ≈ 19 tiles, hot core ≈ 15
tiles ≈ 6.6 MB:

| cache | IO/token | hits | misses |
|-------|----------|------|--------|
| 0.5–2 MB | 8.40 MB | 0 | 380 |
| 4 MB | 6.19 MB | 100 | 280 |
| 8 MB | 2.21 MB | 280 | 100 |
| 16 MB | 1.77 MB | 300 | 80 |

Conclusion: below the hot-core working set the LRU cache gets zero
hits — every token evicts what the next token needs. Cache sizing is
not a smooth knob; it is a cliff. The planner must size the RAM cache
to the hot core first, and the benchmark now warns on thrash
(`cache_thrash` in the report).

## Build decisions taken from these results

1. Auto-tune compute threads (`--threads 0`); never assume core count.
2. Default io-threads 4 for parallel SSD tile reads.
3. Default tile size 128 neurons (64 as alternate to test on real GGUF).
4. Cache-thrash detection + warning; planner reserves hot-core RAM first.
5. Next: screening predictor to beat the static-selection error curve,
   then real-GGUF conversion + perplexity measurement. GPU kernel and
   CPU/GPU tile split need Hamza's GPU machine to validate — the
   planner already computes the unified split.

## 6. Real model: converter + oracle (Qwen2.5-0.5B-Instruct Q4_K_M)

Converter validated on a real GGUF: 24 layers, hidden 896,
intermediate 4864, gate/up Q5_0, down Q6_K. FFN source 206.12 MiB ->
.ggt tiles 168.33 MiB, requantization (to uniform Q4_0) rel. error
0.1007. Conversion took ~7 s on the VM. Note FFN is only 44.5% of
this small model (embedding + LM head dominate at 151936 vocab), so
FFN tile gains cap out lower on small-vocab-heavy models.

Oracle tile-skip error on real weights (64 embedding+ffn_norm inputs,
layer 11, tile 128): keep 30% -> static 0.720 / oracle 0.684;
keep 50% -> 0.566 / 0.527; keep 70% -> 0.415 / 0.360. Near-zero
activations only ~2.7%. Smaller tiles help oracle selection
(tile 32, keep 50%: oracle 0.442 vs 0.527 at tile 128).

**Conclusion: aggressive tile skipping is NOT free on dense SwiGLU
models.** Unlike the synthetic power-law FFN, real contributions are
spread across neurons; skipping 50-70% destroys FFN output accuracy
at layer level. This changes the build order:

1. Cold tiles should drop to a low-precision base plane (Q2/Q1)
   that is always computed, instead of being skipped to zero;
   residual refinement only for selected tiles.
2. Moderate skipping (keep 70-90%) + screening predictor, judged by
   perplexity, not layer error alone (residual stream absorbs some).
3. MoE models are the natural fit for aggressive skipping: experts
   are already sparse by routing.
4. Unified tiers, parallel reads, thread auto-tuning and speculative
   decoding remain safe wins regardless of sparsity.

Gaussian inputs and embedding inputs gave similar curves, so this is
a property of the weights, not the input distribution. Final judge
must be end-to-end perplexity with a real forward pass.

## 7. Cold base plane: measured, rejected for dense SwiGLU

Mixed precision simulation (hot tiles Q4_0, cold tiles always computed
at Q2/Q1 base plane), Coder 1.5B layer 14, embedding inputs:

| scheme | bytes | rel. error |
|---|---:|---:|
| skip keep 70% (static) | 70% | 0.366 |
| hot 30% + cold Q2 | 68.9% | 0.520 |
| hot 50% + cold Q1 | 66.7% | 0.531 |
| hot 70% + cold Q2 | 86.7% | 0.350 |
| all Q2 | 55.6% | 0.673 |

At equal bytes, naive low-precision cold tiles are WORSE than
skipping them: gate/up quantization errors multiply through SiLU.
MSE-optimal scale search made it worse again (clips important large
weights). Decision: do not build the format on this scheme for dense
models. Approximation must be judged by perplexity, and the lossless
path (unified tiers, parallel Q4 tile kernel, MoE expert caching,
speculative decoding) carries no quality risk.

`tilegguf run` now executes real converted FFN tiles directly on Q4_0
bytes, tiles split across threads: Coder 1.5B FFN-only 620 MiB/token.
On the shared VM (1.5 CPU quota) this is compute-bound (~750 ms/token
with target-cpu=native); Hamza's 8-thread machine should be several
times faster — his synthetic bench already ran 727 vs VM 267 tok/s.

Hamza's machine baseline (8 threads, AVX2): Coder FFN keep-100%
245.38 ms/token, keep-70% 178.04 ms/token with the scalar kernel —
compute-bound (2.5 GB/s effective), not bandwidth-bound. AVX2+FMA
kernel added after this measurement: ~2x on the VM (752 -> 382
ms/token); re-measure on his machine.

Kernel A/B on Hamza's machine: int8 maddubs 136.78 ms/token vs f32
AVX2 135.17 (both slower than the earlier 121.19 run — machine load
variance; kernels are tied). Transposed-down v2 layout (all-int8
dots) measured slower on VM (441 vs 392 ms/token): down rows become
short 128-wide dots with high per-dot overhead. v1 remains default;
v2 is opt-in via `convert --v2` for experimentation. Next kernel
lever is a persistent thread pool (currently spawning threads per
layer) and down-axpy optimization.

## 8. Read-Once Tile Streaming (new technique, 2026-12-18)

Hamza asked for a new technique to make reading faster. Diagnosis:
at 620 MiB/token and ~4-5 GB/s effective, we are not DRAM-bound;
we are locality- and compute-bound. Three combined changes:

1. **Interleaved neuron triplets (format v3)**: gate/up/down rows of
   one neuron stored contiguously, so each thread reads one
   sequential stream instead of three regions 110-220 KiB apart.
   VM interleaved A/B: v1 400.8 -> v3 341.8 ms/token (~15%).
   Oracle curve unchanged (same weights, new order).
2. **Persistent worker pool**: threads spawn once, barrier per
   layer, instead of spawning per layer (~11 ms/token at 28x8).
3. **Multi-token tile reuse (`run --batch N`)**: read each tile once,
   compute N token inputs against it (speculative verification /
   prompt batches). VM per-token: batch1 398, batch2 369, batch4
   330, batch8 302 ms/token. Bytes/token divide by batch.

Rejected after measurement: software prefetch + striped tile
assignment (385.6 vs 368.6 ms/token both-off on VM; opt-in via
TILEGGUF_PREFETCH=1 / TILEGGUF_STRIPE=1), entropy coding of nibbles
(only 3.75 bits/nibble = 6.2% saving, decode cost not worth it),
transposed-down v2 (short-dot overhead; Hamza interleaved A/B:
v1 154.2 vs v2 173.6 ms/token on Kubuntu).

Next: make v3 default if Hamza's Kubuntu confirms, then full
forward pass so batch reuse applies to real speculative decoding.

Kubuntu confirmation (Hamza, interleaved repeat 5): v1 median
159.6 ms/token, v3 median 138.4 ms/token (~13% faster). Batch 4 on
Kubuntu: 138.5 ms/token, no per-token gain there (compute-bound
down axpy dominates; batch reuse still cuts bytes/token 4x for
SSD-streamed models). v3 is now the default convert format;
--v1/--v2 remain for experiments.

## 9. Full forward pass + generation (2026-12-18)

`tilegguf generate model.gguf model.ggt --chat --prompt "..."` runs
the whole Qwen2 model: BPE tokenizer from GGUF metadata, attention
with KV cache + NEOX RoPE, FFN from .ggt tiles, LM head (separate
output.weight when present, tied embedding otherwise), greedy
decoding. Non-FFN matrices are requantized to Q8_0 at load with
int8 maddubs matvecs (scalar f16 matvec was ~15x slower).

First end-to-end test caught a real bug the FFN-only runner could
not: the v3 converter wrote down rows in the v2 transposed section
instead of the triplet slots (oracle keep-100% is self-referential,
so it never showed). Fixed, with a v1-vs-v3 matrix regression test.
Any .ggt converted with --v3 before this fix must be reconverted;
the v3 speed measurements remain valid (same bytes/layout).

Qwen2.5-0.5B-Instruct + v3 tiles on the shared VM: coherent chat
("What is the capital of France?" -> "Paris"), ~5 tok/s including
prompt processing. Hamza's Kubuntu number pending.

Kubuntu confirmation (Hamza, Qwen2.5-Coder-1.5B, 128 tokens):
3.82 tok/s with Q8 LM head -> 4.44 tok/s after Q4 LM head
(profile ms/token: attention 59.8, FFN 141.2, LM head 23.9).
Q4 attention vs Q8 attention, alternating A/B run by Dash over
SSH on the same machine: Q4 71.5/72.7 vs Q8 74.4/74.3 ms/token
attention, so Q4 stays default (TILEGGUF_ATTN=q8 restores Q8).
Single runs across time drift with machine load/thermal state;
only interleaved A/B numbers decide defaults.

Fused QKV dispatch (prepared, Kubuntu A/B pending): Q/K/V share
one input, so they now run as one parallel dispatch over the
concatenated row space with the input quantized once, instead of
three scoped spawns (K/V are only kv_heads*head_dim rows, so
their spawns were mostly overhead). Same row dots; unit test
proves fused == separate for Q4 and Q8 with uneven rows.
TILEGGUF_FUSE_QKV=0 restores the old path. Shared-VM alternating
A/B (0.5B, attention ms/token): unfused 30.5/38.0, fused
18.3/33.6 — directionally better both pairs, VM noise too large
to quote a percentage; Kubuntu interleaved A/B decides.

## 10. Dynamic activation sparsity + RAM (2026-12-18, Hamza Kubuntu)

Machine: i5-8350U 4c/8t, RAM bandwidth 17.2 GB/s measured, FFN
achieves ~3.6 GB/s -> compute/layout-bound, not DRAM-bound.
Threads 8 best; int8/f32 kernel tied; prefetch no win; fused QKV
tied on Kubuntu (kept, fewer dispatches).

TILEGGUF_SKIP_A=<t> skips the down axpy when |activation| < t:
- FFN ms/token interleaved: t=0: 159.1/158.8, t=0.05: 142.1/138.1,
  t=0.1: ~128.9, t=0.2: ~116.1
- Perplexity (68-token Rust text, generate --ppl): t=0: 4.395,
  0.05: 4.404 (+0.2%), 0.1: 4.697, 0.2: 5.948, 0.3: 9.876
- Generated text identical at 0.05, coherent at 0.1/0.2.
Conclusion: 0.05 is a near-free ~12% FFN win; higher thresholds
trade real quality. Default remains 0 until a bigger perplexity
set confirms 0.05.

RAM: peak RSS generating with Coder 1.5B + tiles was 2.10 GB,
dominated by transient f32 dequantization of the embedding at
load. Row-streaming load (dequantize per row into Q8/Q4) cut
peak to 1.19 GB. Steady state approx: tiles 620 MiB + embedding
Q8 249 MB + LM head Q4 124 MB + attention Q4 ~83 MB + tokenizer.

## 11. Grouped down-axpy + fused gate/up (2026-12-18, Kubuntu)

Grouped down-axpy (TILEGGUF_GROUP, default now 8): neurons in a
group share one load/store pass over the output vector instead of
re-reading/re-writing it per neuron. Kubuntu interleaved pairs
(load avg ~2.4-3.1, noisy): group1 216.8/213.9 vs group8
204.0/214.8/184.7 ms/token; group8 won every pair (~6-14%).
VM was tied. Fused gate+up dot (TILEGGUF_FUSE_GU=1, shared
quantized-input loads) was inconclusive under load; stays opt-in.

Note: a Linux kernel module would not raise RAM bandwidth —
17.2 GB/s was measured from userspace; the wall is CPU math per
byte in our compute kernel, not OS access. Hamza set the CPU
governor to performance and vm.swappiness=10 for steadier runs.

## 12. Skip-a perplexity on 496 tokens + GPU access (2026-12-18)

Mixed prose+code text, Coder 1.5B + v3 tiles, Kubuntu:
skip_a 0: 5.7516, 0.03: 5.7545 (+0.05%), 0.05: 5.9072 (+2.7%),
0.07: 5.9657, 0.1: 6.2302. The earlier 68-token set flattered
0.05; on 496 tokens 0.03 is the near-free point. Default
TILEGGUF_SKIP_A is now 0.03 (env still overrides; 0 disables).

GPU: Hamza added dash to render+video groups; Vulkan now sees
Intel UHD Graphics 620 (KBL GT2) integrated GPU. It shares RAM
bandwidth, so unified CPU+GPU value is parallel compute, not
extra bandwidth. Vulkan compute benchmark is next.

## 13. Skip-a speed + first GPU numbers (2026-12-18, Kubuntu)

Skip-a interleaved (load avg ~5.2, repeat 5): 0.03 median
156.7/157.5 vs 0 median 171.4/171.4 ms/token FFN = ~8.5%
faster for +0.05% perplexity. Default 0.03 confirmed.

Vulkan compute backend (src/gpu.rs, zero deps, dlopen
libvulkan, embedded SPIR-V) + `gpu-bench`:
- Thread-per-row Q4 matvec on UHD 620: 8960x1536 2.91 ms
  (2.66 GB/s), 1536x8960 2.89 ms, 151936x1536 45.3 ms
  (2.90 GB/s).
- Workgroup-per-row + shared input cache: 0.44-0.75 GB/s,
  much worse (occupancy), rejected; outputs matched.
CPU FFN effective ~5.2 GB/s still beats naive GPU kernel;
GPU value needs a better kernel (vectorized loads/unpack)
running in parallel with CPU, sharing RAM bandwidth.

## 14. Tile size sweep (2026-12-18, Kubuntu interleaved)

FFN ms/token, repeat 5, tokens 50: tile128 169.8 vs tile64
170.5 (tied); tile64 170.9 vs tile256 180.6. Default tile 128
stays; 256 is worse, 64 gives nothing at keep-100% (its oracle
error advantage only matters when skipping tiles).

## 15. GPU packed kernel breakthrough (2026-12-18, UHD 620)

Repacked layout (u32 per 8 nibbles + separate f16 scales,
vec4 input loads, dot products) vs naive Q4_0-block shader,
50 iters, two runs:
- 8960x1536: packed 0.96-1.03 ms (7.5-8.1 GB/s) vs q4 3.2 ms
- 1536x8960: packed 1.02-1.13 ms (6.8-7.6 GB/s) vs q4 2.9 ms
- 151936x1536 (LM head): packed 10.0-10.1 ms (13.0 GB/s)
  vs q4 44.6 ms; CPU LM head was ~24 ms/token.

The iGPU now beats CPU effective bandwidth (~5.2 GB/s) on
matvec shapes. Next: persistent GPU buffers + unified
CPU+GPU split (all resources together, per Hamza's goal).

## 16. GPU integration first end-to-end (2026-12-18, Kubuntu)

Persistent packed matrices (TILEGGUF_GPU=1), interleaved
60-token generation, Coder 1.5B:
- CPU: 5.14/5.04 tok/s (attn 38-39, FFN 132-135, head 24-25)
- GPU LM head only: 5.09 tok/s (head 18.9 ms; bench was
  10 ms, dispatch + logits copy adds the rest)
- GPU full FFN+head: 3.97/3.98 tok/s (FFN 199-200 ms vs
  CPU 132-135). Bench shapes repeat one matrix (cache-hot);
  streaming 28 layers of distinct weights drops GPU to
  ~3.3 GB/s effective, below CPU ~4.9 GB/s.

Conclusion: full GPU offload loses on this iGPU; the win is
unified split - GPU and CPU computing different neuron tiles
in parallel (next step). GPU path stays opt-in.

Bug found en route: VkPhysicalDeviceProperties limits field
needs 8-byte alignment ([u64;63] not [u8;504]); wrong size
let the driver write past the struct and corrupt the stack,
segfaulting release builds only.

## 17. Unified CPU+GPU split (2026-12-18, Kubuntu)

GPU computes first fraction of neuron tiles (gate+up queued
async on two slots), CPU computes remaining tiles in parallel,
outputs summed. Interleaved 40-token generation under load:
- CPU only: FFN 198-200 ms/token, 3.53-3.57 tok/s
- Split 0.70 GPU: FFN 151-154, 4.69-4.82 tok/s
- Split 0.85 GPU: FFN 139-141, 5.08-5.14 tok/s (best)
- Split 0.92: FFN 156; split 1.0 (GPU only, async): FFN 142

Combined beats either alone: FFN -30% vs CPU, total profile
~196 vs ~280 ms/token. Default split 0.85 when TILEGGUF_GPU=1.

## 18. Attention GPU split rejected (2026-12-18)

Same split for Q/K/V/O: attention 66.2 ms/token vs 30.4-30.5
CPU. Four small dispatches per layer (112/token) - dispatch
overhead swamps the small matrices. TILEGGUF_GPU_ATTN=1 keeps
it available for bigger models/GPUs; default off.

## 19. Combined default + speculative prototype (2026-12-18)

Combined CPU+GPU is now default when a real Vulkan GPU exists
(CPU software devices rejected; TILEGGUF_GPU=0 forces CPU).
VM fallback verified (no GPU -> CPU, correct output).

Prompt-lookup speculative decoding (TILEGGUF_SPEC=1, greedy):
n-gram proposals verified with batched forward (GPU batch
shader reads FFN/head weights once per batch, KV rollback on
rejection). Correctness: identical greedy output vs no-spec
on VM; Coder code prompt proposed 16, accepted 11.
Speed: no gain measured (3.04-3.05 vs 3.07 tok/s interleaved
under thermal drift) - proposals are rare in non-repetitive
text and attention still scales per verified token. Kept
opt-in; a cheap draft model is the missing piece.

## 20. QKV pool dispatch (2026-12-18)

Fused QKV still spawned scoped threads per layer; moved to
persistent pool. CPU-only interleaved: attention 56.8-57.0
vs 72.4-73.1 ms/token pool-off (-22%). Note machine clocks
were low during measurement (1.5-1.7 GHz, Chrome active);
relative A/B is the signal.

## 21. GPU argmax LM head (2026-12-18)

Greedy path: GPU matvec + argmax reduction shader, no 152k
logits copy/scan. Interleaved: lm_head 18.8-19.0 vs 24.9
ms/token without (-24%). TILEGGUF_ARGMAX=0 disables.

## 22. FFN sub-profile + CPU down share rejected (2026-12-18)

Per layer (split 0.85): submit 0.4ms, CPU share 1.85ms,
GPU gate/up wait 2.8ms, activation 0.1ms, GPU down 2.8ms.
CPU helping down rows (40/60%) made FFN worse (231-234 vs
227 ms/token): shared RAM bandwidth contention. Opt-in
TILEGGUF_GPU_DOWN_CPU, default 0. TILEGGUF_PROFILE_FFN=1
prints the sub-profile.

## 23. mlock RAM pinning blocked by limit (2026-12-18)

TILEGGUF_MLOCK=1: RLIMIT_MEMLOCK hard limit 8MB on the
Kubuntu machine, mlockall(FUTURE) breaks allocations.
Guarded: pin only when limit >2GB, else print the sudo
prlimit/setcap command for the machine owner.

## 24. Draft-model speculative rejected on this hardware (2026-12-18)

Qwen2.5-0.5B draft for Coder-1.5B main, propose 4:
acceptance 39/84 (46%), ~2.9 tokens/verify round, but
2.31 tok/s vs ~3.3 normal. Draft alone is ~100ms/token
(9.7 GPU / 10.2 CPU tok/s): 152k vocab head + FFN make
the "small" draft too expensive vs main ~300ms/token
under current clocks. Kept opt-in --draft/--draft-ggt;
needs a much cheaper draft (head-pruned or layer-skip)
to win here.

## 25. GPU shader variants rejected (2026-12-18)

packed-ls128 and packed-r2 (2 rows/thread) both slower
than packed ls256 on all shapes (e.g. 8960x1536: 7.64 vs
7.06 vs 4.46 GB/s), samples identical. Current packed
kernel stays. Clean-clock combined benchmark same day:
5.10 tok/s, profile attention 26 / FFN 155 / head 15
ms/token.

## 26. Split re-tune at clean clocks (2026-12-18)

Earlier 0.85 optimum was measured under load/low clocks.
Interleaved clean-clock sweep: 0.85 -> 5.09-5.12 tok/s,
0.70 -> 5.48-5.58, 0.60 -> 5.74-5.83, 0.55 -> 5.73-5.75,
0.50 -> 5.71-5.99, 0.40 -> 5.38-5.64. Default split now
0.55. FFN 157 -> ~130 ms/token.

## 27. Clean-clock knob confirmation (2026-12-18)

Threads 8 best (5.77-5.91 vs 6:5.62, 4:5.13 tok/s).
Skip-a 0.05 only ~1.5% FFN faster than 0.03, keep 0.03
for perplexity. Fused gate+up still worse (FFN 129.6-131.7
vs 128.0-129.5). Group 8 confirmed over 4.

## 28. Combined gate+up dispatch (2026-12-18)

Gate+up uploaded as one matrix, one GPU dispatch/layer
instead of two submits/waits. Interleaved old/new binary:
FFN 145.6-156.9 -> 142.0-151.5 ms/token (~-5ms), total
tok/s slightly up despite drift.

## 29. Attention sub-profile + pair matvec (2026-12-18)

Attention split: QKV 15.9, scores 3.3, O 12.0 ms/token.
MatQ4 matvec now processes row pairs sharing quantized
input loads: O 11.9-12.1 vs 12.0-13.0 interleaved.

## 30. QKV pair + prefetch rejected (2026-12-18)

Pair-row QKV: qkv 18.2-18.8 vs 15.4 ms/token, reverted
(pair kept for O/head matvec only). TILEGGUF_PREFETCH=1
in combined mode: FFN 150.9-161.3 vs 138.5-149.4, worse.

## 31. Scalar correction in int8 Q4 dot (2026-12-18)

-8*sum correction accumulated as scalar, subtracted once
instead of vector set+add per block (single + pair kernels).
Kubuntu interleaved old/new: FFN 207.1-208.9 -> 202.4-203.1
ms/token (~-2.3%, 3/3 pairs) under heavy load drift.

## 32. Split auto-tune opt-in (2026-12-18)

Load-time calibration (CPU layer time vs GPU head
bandwidth, derated) picked 0.50 then 0.64 under load —
unstable, no win vs fixed 0.55 (FFN 219-221 vs 212).
Auto-tune kept opt-in TILEGGUF_SPLIT_AUTO=1.

## 33. f16 fast path: huge win, split re-tune (2026-12-18)

f16_to_f32 normal path used 2f32.powi + division per
32-weight block. Bit-trick exact replacement (exhaustive
65536-value test). Kubuntu: combined 5.64-5.86 -> 6.52-6.55
tok/s at split 0.55, attention 31-33 -> 16 ms/token.
CPU-only 3.58 -> 8.44 tok/s (FFN 195.7 -> 81.7, head
37.2 -> 12.6). Output identical. CPU now much faster, so
split optimum moved: 0.55 -> 0.10 (9.23-9.42 tok/s,
FFN ~73-78). Default split now 0.10.

## 7B calibration fix (2026-12-19)
Qwen2.5-7B Q4_K_M interleaved: CPU-only FFN 391-406 ms/token (1.94-2.01 tok/s under load) vs combined GPU split 0.10 FFN 319-320 (2.49-2.50). Split 0.20/0.30 flat. Head-only calibration wrongly disabled GPU for large FFN; now auto-disable only when FFN <100MB/layer. Skip-a ppl on 53 tokens: 0=10.69, 0.03=11.05, 0.06=12.46 — do not raise skip-a.

## v2 tile512 down (2026-12-19, Hamza laptop interleaved CPU-only)
v3 FFN 490.6/471.9 vs v2-t512 464.6/452.8 ms/token (wins both pairs, ~4-5%); combined v2 split 0.10 FFN 382.2, 2.13 tok/s under load. Projection of 3.1+ tok/s did NOT materialize on i5-8350U; keep v2 support, v3 remains default.

## 2026-12-19 Residual-Tile Byte-Budget kill experiment + prompt-lookup default
- RTB sim (rtb-sim, Coder 1.5B, layers 0/7/14/21/27, 16 embedding inputs): base2+residual2 tile selection at 3.0bpw fetched rel.err ~0.51 vs static 3-bit ~0.44; RTB needs 3.4bpw to match. KILLED - naive 2-bit base too damaged, same physics as Q1/Q2 base failure.
- Static all-3bit quality gate (proactive sim): +22% ppl for -22% FFN bytes; up-only 3bit +5.3% ppl / -14.8% FFN bytes. All-3bit not built.
- Prompt-lookup speculative now default-on (greedy, TILEGGUF_SPEC=0 disables), propose 7, CPU tile-reuse batch FFN (ffn_tiles_batch, skip-a matched so output identical). 7B interleaved: spec 2.34/2.27 vs base 2.19 tok/s (proposed 7 accepted 4, repeat-heavy prompt); VM Coder identical output +13%.
- Split sweep 7B v2 (2026-12-19): 0.05 FFN 298.9/334.9, 0.10 FFN 324.3/326.0 interleaved; default split 0.10 -> 0.05.

## Q3_K direct tiles v4 (2026-12-20)
- Qwen2.5-7B Q3_K_M gate/up raw Q3_K in tiles, down transposed Q4 (v2 layout), tile512. Coherent generation verified.
- Kernel: scalar FFN ~2000ms/token -> int8 maddubs pair kernel (gate+up share input loads; micro-bench 22.7ms/2 matrices vs q4 41.7ms single-thread, load-affected) + transposed down dot (axpy down was ~50ms/layer).
- Interleaved A/B under load 5-6: v4 FFN 625/613ms, 1.29/1.32 tok/s vs v2 Q4_K_M FFN 514ms, 1.52 tok/s. Q3_K unpack compute outweighs -16% FFN bytes on i5-8350U; v4 wins on size (2.6G tiles vs 3.0G), not speed here. GPU split disabled for v4 (extraction assumes Q4).
