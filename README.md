# TileGGUF

**Maximum efficiency from the whole machine at once** — CPU, GPU, RAM
and SSD combined in one adaptive scheduler, instead of separate worlds
where one side idles while the other works.

Normal GGUF inference is memory-bandwidth bound: every token re-reads
most of the model. TileGGUF attacks that directly:

- **Neuron-cluster tiles** — FFN neurons that activate together are
  stored contiguously (gate+up+down in one tile), so the runtime can
  skip cold tiles and touch far fewer bytes per token.
- **Adaptive residency** — placement depends on *available* VRAM/RAM
  right now: hottest tiles in VRAM, next in pinned RAM, cold tiles
  streamed from SSD through a bounded cache. Always with headroom, so
  the machine never swaps.
- **Unified compute** — GPU and CPU compute their own tiles in
  parallel; work share is balanced by tier bandwidth, not by layer
  offload where one side waits.
- **Parallel reads** — SSD tile misses are read by several IO threads
  at once, prefetched while compute runs, instead of serial reads.

## Prototype status (v0.1)

Working now, in Rust with zero dependencies:

- Hardware probe: CPU threads/SIMD, RAM total/available, GPU (via
  `nvidia-smi` or `TILEGGUF_VRAM_MB` override), storage, measured RAM
  bandwidth calibration.
- Real GGUF v2/v3 inspector: metadata, tensor directory, per-role
  byte shares (FFN/attention/embedding/LM head).
- Unified placement planner with tok/s estimates (dense vs tile-skip).
- Built-in benchmark tool: synthetic Q4_0 FFN tiles comparing
  dense-RAM vs tile-RAM vs tile-stream-SSD, with cache hit/miss and
  IO accounting, parallel IO threads, thread auto-tuning, and
  cache-thrash warnings.
- Localhost browser GUI with live probe, planner sliders, and the
  benchmark. Planner auto-fills from available RAM / free VRAM and
  refreshes live; CPU name/cores and AMD/Intel/NVIDIA GPUs are probed
  automatically (manual slider override always available).
- Real GGUF -> .ggt FFN tile converter (dequantizes F32/F16/BF16/
  Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K, importance-ordered tiles,
  requant error report, live progress bar in CLI and GUI) plus an oracle runner measuring tile-skip
  error on real weights with embedding-derived inputs.

Not yet: screening predictor, GPU kernel, full forward pass /
perplexity validation. Real-model oracle results show aggressive
tile skipping is not free on dense SwiGLU models — see
`experiments/RESULTS.md` section 6 for the revised build order
(low-precision cold base plane, moderate skipping, MoE fit).
See `DESIGN.md`.

## Run

```sh
cargo build --release

./target/release/tilegguf probe --calibrate
./target/release/tilegguf inspect model.gguf
./target/release/tilegguf plan --model-gb 4.9 --vram-gb 8 --ram-gb 16
./target/release/tilegguf bench --keep 0.3 --threads 0   # 0 = auto-tune
./target/release/tilegguf convert model.gguf model.ggt --tile 128
./target/release/tilegguf oracle model.ggt --layer 11 --embeddings model.gguf
./target/release/tilegguf run model.ggt --tokens 20   # real FFN tile execution
./target/release/tilegguf generate model.gguf model.ggt --chat --prompt "Hello" --tokens 64  # real generation, FFN from tiles
./target/release/tilegguf run model-v3.ggt --tokens 40 --batch 4  # read-once reuse
./target/release/tilegguf gui --port 8787                # http://127.0.0.1:8787
./target/release/tilegguf demo
```

## Experiments

`python3 experiments/run_experiments.py` reruns the sweeps;
conclusions in `experiments/RESULTS.md`. Headlines from the first run
(shared 4-vCPU VM, synthetic FFN): keeping 30% of FFN tiles gave
~3.4x speedup at 31% of the bytes; parallel SSD reads (4 IO threads)
beat serial by ~22%; an SSD cache smaller than the hot-core working
set thrashes to zero hits — cache sizing is a cliff, not a knob.

## License

Apache License 2.0 — see [LICENSE](LICENSE). Copyright 2026 Muhammad Hamza Mushtaq (mhmdeve).

MIT OR Apache-2.0
