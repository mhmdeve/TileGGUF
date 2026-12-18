#!/usr/bin/env python3
"""TileGGUF experiment sweeps. Runs the built-in benchmark tool with
different parameters and records median results to raw.json."""
import json, statistics, subprocess, sys
BIN = "./target/release/tilegguf"

def bench(**kw):
    args = [BIN, "bench", "--json"]
    for k, v in kw.items():
        args += [f"--{k.replace('_','-')}", str(v)]
    out = subprocess.run(args, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)

def median_bench(reps=3, **kw):
    runs = [bench(**kw) for _ in range(reps)]
    rows = {}
    for mode in ["dense-ram", "tile-ram", "tile-stream-ssd"]:
        ms = [next(r for r in run["rows"] if r["mode"] == mode)["ms_per_token"] for run in runs]
        rows[mode] = statistics.median(ms)
    tile = next(r for r in runs[0]["rows"] if r["mode"] == "tile-ram")
    stream = next(r for r in runs[0]["rows"] if r["mode"] == "tile-stream-ssd")
    return {
        "params": kw,
        "dense_ms": rows["dense-ram"],
        "tile_ms": rows["tile-ram"],
        "stream_ms": rows["tile-stream-ssd"],
        "speedup": rows["dense-ram"] / rows["tile-ram"],
        "rel_error": tile["rel_error"],
        "bytes_ratio": tile["bytes_per_token"] / runs[0]["model_bytes"],
        "io_bytes_per_token": stream["io_bytes_per_token"],
        "cache_hits": stream["cache_hits"],
        "cache_misses": stream["cache_misses"],
    }

results = {}

print("== keep-fraction sweep (hidden 1024, inter 4096, tile 128, threads 4) ==")
results["keep"] = []
for keep in [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]:
    r = median_bench(keep=keep, tokens=30)
    results["keep"].append(r)
    print(f"keep {keep:.1f}  speedup {r['speedup']:.2f}x  rel_err {r['rel_error']:.4f}  bytes {r['bytes_ratio']*100:.0f}%")

print("\n== thread sweep (keep 0.3) ==")
results["threads"] = []
for threads in [1, 2, 4]:
    r = median_bench(keep=0.3, tokens=30, threads=threads)
    results["threads"].append(r)
    print(f"threads {threads}  dense {r['dense_ms']:.2f}ms  tile {r['tile_ms']:.2f}ms")

print("\n== tile-size sweep (keep 0.3) ==")
results["tile_size"] = []
for tile in [32, 64, 128, 256, 512]:
    r = median_bench(keep=0.3, tokens=30, tile=tile)
    results["tile_size"].append(r)
    print(f"tile {tile:4d}  speedup {r['speedup']:.2f}x  rel_err {r['rel_error']:.4f}  stream {r['stream_ms']:.2f}ms")

print("\n== parallel vs serial SSD reads (bigger model, tiny cache forces misses) ==")
results["io_threads"] = []
for io in [1, 2, 4, 8]:
    r = median_bench(hidden=2048, intermediate=8192, keep=0.3, tokens=20,
                     cache_mb=1, io_threads=io)
    results["io_threads"].append(r)
    print(f"io-threads {io}  stream {r['stream_ms']:.2f}ms  io/token {r['io_bytes_per_token']/1e6:.2f}MB  misses {r['cache_misses']}")

print("\n== SSD cache-size sweep (bigger model, io-threads 4) ==")
results["cache"] = []
for cache_mb in [0.5, 1, 2, 4, 8, 16]:
    r = median_bench(hidden=2048, intermediate=8192, keep=0.3, tokens=20,
                     cache_mb=cache_mb, io_threads=4)
    results["cache"].append(r)
    print(f"cache {cache_mb:5.1f}MB  stream {r['stream_ms']:.2f}ms  io/token {r['io_bytes_per_token']/1e6:.2f}MB  hits {r['cache_hits']} misses {r['cache_misses']}")

with open("experiments/raw.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nwrote experiments/raw.json")
