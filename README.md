# TileGGUF

**Maximum efficiency from the whole machine at once** — CPU, GPU, RAM
and SSD combined in one adaptive scheduler, instead of separate worlds
where one side idles while the other works.

Normal GGUF inference is memory-bandwidth bound: every token re-reads
most of the model. TileGGUF attacks that directly:

- **Neuron-cluster tiles** — FFN neurons are importance-ordered and
  stored contiguously (gate+up+down interleaved triplets, v3), so one
  sequential stream per thread feeds the kernels and cold tiles can be
  skipped to touch fewer bytes per token.
- **Unified compute** — GPU and CPU compute their own FFN tiles in
  parallel (Vulkan packed-Q4 kernel + AVX2 int8 maddubs kernels), work
  share balanced by measured tier speed, not layer offload.
- **Adaptive residency** — placement depends on *available* VRAM/RAM
  right now, always with headroom so the machine never swaps.
- **Parallel reads** — SSD tile misses are read by several IO threads
  at once, prefetched while compute runs, instead of serial reads.
- **Dynamic sparsity** — down-projection is skipped for tiny
  activations (`|a| < 0.03` default: ~8.5% faster FFN, +0.05%
  perplexity on the test model).

Zero external dependencies. Pure Rust + dlopen'd Vulkan on Linux.

## Screenshots

Chat GUI (localhost, streaming tokens, code blocks with copy button):

![TileGGUF chat GUI](docs/screenshots/chat-gui.png)

Terminal generation with profile:

![TileGGUF terminal](docs/screenshots/terminal.png)

## Quick start

```sh
git clone https://github.com/mhmdeve/TileGGUF
cd TileGGUF
cargo build --release
```

### Chat GUI (easiest)

```sh
./target/release/tilegguf gui --port 8787 --model ~/your-model.gguf
# open http://127.0.0.1:8787/
```

- `--model` is optional: pick a discovered `.gguf` from the dropdown
  in **⚙ Settings** (sidebar), or paste a path, then **Load model**.
- First load auto-converts the GGUF to tiles and caches them in
  `~/.tilegguf/models/`; settings (last model, CPU/GPU, temperature,
  max tokens) are saved in `~/.tilegguf/config.json`. Later loads
  reuse the cache — no reconverting unless the source file changes.
  Override the save dir with `TILEGGUF_HOME=/path`.
- Replies stream token by token with a **Stop** button; code blocks
  render with a language header and **Copy code** button; markdown
  lists/headings/tables render properly.
- Old chats are listed in the sidebar (saved in `~/.tilegguf/chats/`),
  searchable, renameable (double-click), exportable and deletable.
  History is sent as context. Last used model auto-loads on startup.
- Compute selector: **CPU only** or **CPU + GPU**. On integrated
  GPUs CPU-only can be faster — try both.

### CLI generation

```sh
# Convert GGUF FFN weights to tiles (once)
./target/release/tilegguf convert model.gguf model.ggt --tile 128

# Chat generation
./target/release/tilegguf generate model.gguf model.ggt \
  --chat --prompt "Write a Rust function to reverse a string" --tokens 60

# CPU only, with per-section profile
TILEGGUF_GPU=0 TILEGGUF_PROFILE=1 ./target/release/tilegguf generate \
  model.gguf model.ggt --chat --prompt "Hello" --tokens 60

# Sampling
./target/release/tilegguf generate model.gguf model.ggt \
  --chat --prompt "Write a haiku" --tokens 64 --temp 0.7
```

### Other commands

```sh
./target/release/tilegguf probe --calibrate     # hardware + RAM bandwidth
./target/release/tilegguf inspect model.gguf    # GGUF metadata/tensors
./target/release/tilegguf plan --model-gb 4.9 --vram-gb 8 --ram-gb 16
./target/release/tilegguf bench --keep 0.3 --threads 0   # 0 = auto-tune
./target/release/tilegguf oracle model.ggt --layer 11 --embeddings model.gguf
./target/release/tilegguf run model.ggt --tokens 20      # FFN tile execution
./target/release/tilegguf gpu-bench                      # Vulkan kernel bench
./target/release/tilegguf demo
```

## Performance (measured)

Qwen2.5-Coder-1.5B Q4_K_M on Intel i5-8350U + UHD 620, 22.85 GiB RAM:

| Mode | tok/s | attention | FFN | LM head |
|---|---|---|---|---|
| CPU only | **13.68** | 16.2 ms | 48.9 ms | 7.8 ms |
| CPU+GPU split 0.10 | 11.18 | 16.0 ms | 56.4 ms | 17.0 ms |

Key wins, in order of impact: f16 scale bit-trick (CPU FFN
196 → 82 ms/token), v3 interleaved triplets (~13–15%), grouped
down-axpy, dynamic activation sparsity, fused QKV on a persistent
worker pool, packed-Q4 Vulkan kernel (7.5–13 GB/s bench), GPU argmax
LM head. Full experiment log with interleaved A/B medians:
[`experiments/RESULTS.md`](experiments/RESULTS.md).

Timings drift with machine load/clocks — compare with interleaved
runs, not single numbers.

## Tuning (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `TILEGGUF_GPU=0` | on | Force CPU only |
| `TILEGGUF_GPU_FORCE=1` | off | Keep GPU even if CPU wins calibration |
| `TILEGGUF_GPU_SPLIT` | `0.10` | GPU share of FFN tiles |
| `TILEGGUF_SPLIT_AUTO=1` | off | Load-time split calibration |
| `TILEGGUF_SKIP_A` | `0.03` | Activation sparsity threshold (`0` = off) |
| `TILEGGUF_GROUP` | `8` | Grouped down-axpy width |
| `TILEGGUF_PROFILE=1` | off | Print attention/FFN/head ms/token |
| `TILEGGUF_ARGMAX=0` | on | Disable GPU argmax greedy head |
| `TILEGGUF_SPEC=1` | off | Prompt-lookup speculative decoding |
| `TILEGGUF_MLOCK=1` | off | Pin model pages in RAM (needs raised memlock limit) |
| `TILEGGUF_HOME` | `~/.tilegguf` | GUI save dir (cache + config) |

## How it works

1. **Convert**: FFN gate/up/down are dequantized, neurons sorted by
   importance `||down|| · (||gate|| + ||up||) / 2`, requantized to
   Q4_0 and written as v3 interleaved triplets (gate row, up row,
   down row contiguous per neuron) in a `.ggt` sidecar.
2. **Load**: attention + LM head requantized to Q4_0, embedding kept
   Q8_0, row-streaming load (peak RAM ~1.19 GB for the 1.5B model).
   GPU share of FFN tiles is repacked for the Vulkan kernel.
3. **Generate**: Qwen2 forward pass (RMSNorm, GQA, NEOX RoPE, KV
   cache), FFN split across CPU threads + GPU in parallel, greedy
   via GPU argmax or CPU head, optional temperature sampling.

Supported GGUF dequantizers: F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/
Q4_K/Q5_K/Q6_K. Architectures: Qwen2 and Llama family (SmolLM2 verified); `.ggt` is an
FFN sidecar, generation still needs the source GGUF.

Design notes: [`DESIGN.md`](DESIGN.md). Experiments:
`python3 experiments/run_experiments.py`, conclusions in
[`experiments/RESULTS.md`](experiments/RESULTS.md).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
Copyright 2026 Muhammad Hamza Mushtaq (mhmdeve).
