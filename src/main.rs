//! TileGGUF prototype CLI.
//!
//! Goal: maximum efficiency from the whole machine at once — CPU, GPU,
//! RAM and SSD combined in one adaptive scheduler, instead of separate
//! worlds where one side idles while the other works.
//!
//! Commands:
//!   tilegguf probe [--calibrate]     hardware: CPU/SIMD, RAM, GPU, SSD
//!   tilegguf inspect <model.gguf>    real GGUF tensor/role sizes
//!   tilegguf plan [options]          unified placement + tok/s estimate
//!   tilegguf bench [options]         built-in benchmark tool
//!   tilegguf gui [--port 8787] [--model model.gguf]       localhost browser GUI
//!   tilegguf demo                    probe + example plans + quick bench

mod bench;
mod converter;
mod dequant;
mod engine;
mod gguf;
#[cfg(target_os = "linux")]
mod gpu;
mod gui;
mod hw;
mod plan;
mod pool;

use bench::{run_bench, BenchConfig};
use hw::{calibrate_ram_bandwidth, fmt_bytes, probe};
use plan::{plan, PlanInput};
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("demo");
    let rest = &args[args.len().min(1)..];
    match cmd {
        "probe" => cmd_probe(rest),
        "inspect" => cmd_inspect(rest),
        "plan" => cmd_plan(rest),
        "bench" => cmd_bench(rest),
        "convert" => cmd_convert(rest),
        "oracle" => cmd_oracle(rest),
        "rtb-sim" => cmd_rtb_sim(rest),
        "run" => cmd_run(rest),
        "generate" => cmd_generate(rest),
        "gpu-bench" => cmd_gpu_bench(rest),
        "gui" => {
            let port = flag(rest, "--port", 8787.0) as u16;
            let model = rest
                .iter()
                .position(|a| a == "--model")
                .and_then(|i| rest.get(i + 1))
                .cloned()
                .or_else(|| rest.iter().find(|a| a.ends_with(".gguf")).cloned());
            if let Err(e) = gui::serve(port, model) {
                eprintln!("GUI failed: {e}");
                std::process::exit(1);
            }
        }
        "demo" => {
            cmd_probe(&[]);
            println!();
            cmd_plan(&[]);
            println!();
            cmd_bench(&[]);
        }
        "-h" | "--help" | "help" => print_help(),
        other => {
            eprintln!("unknown command: {other}\n");
            print_help();
            std::process::exit(2);
        }
    }
}

fn print_help() {
    println!(
        "TileGGUF — unified CPU/GPU/RAM/SSD access structure for GGUF models\n\n\
         USAGE:\n  tilegguf probe [--calibrate]\n  tilegguf inspect <model.gguf>\n  \
         tilegguf plan [--model-gb 4.9] [--kv-gb 1] [--vram-gb 8] [--ram-gb 16]\n                \
         [--gpu-bw 300] [--ram-bw 40] [--ssd-bw 5] [--skip 0.7]\n  \
         tilegguf bench [--hidden 1024] [--intermediate 4096] [--tile 128]\n                 \
         [--tokens 30] [--keep 0.3] [--threads 4] [--io-threads 4]\n                 \
         [--cache-mb 2] [--json]\n  tilegguf convert <model.gguf> <out.ggt> [--tile 128] [--no-sort]\n  \
         tilegguf oracle <model.ggt> [--layer 0] [--inputs 32] [--embeddings model.gguf]
  tilegguf run <model.ggt> [--tokens 20] [--threads 0] [--keep 1.0]\n  tilegguf generate <model.gguf> [model.ggt] --prompt <text> [--tokens 64] [--chat]\n  tilegguf gui [--port 8787]\n  tilegguf demo"
    );
}

fn flag(args: &[String], name: &str, default: f64) -> f64 {
    let mut iter = args.iter();
    while let Some(a) = iter.next() {
        if a == name {
            if let Some(v) = iter.next() {
                if let Ok(parsed) = v.parse::<f64>() {
                    return parsed;
                }
            }
        }
        if let Some(v) = a.strip_prefix(&format!("{name}=")) {
            if let Ok(parsed) = v.parse::<f64>() {
                return parsed;
            }
        }
    }
    default
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn cmd_probe(args: &[String]) {
    let hw = probe();
    println!("== Hardware ==");
    println!("CPU              : {}", hw.cpu_name);
    println!(
        "CPU cores        : {} physical / {} threads",
        hw.cpu_physical_cores, hw.cpu_threads
    );
    println!("SIMD             : {}", hw.simd.join(", "));
    println!("RAM total        : {}", fmt_bytes(hw.ram_total));
    println!("RAM available    : {}", fmt_bytes(hw.ram_available));
    println!("Storage free     : {}", fmt_bytes(hw.storage_free));
    if hw.gpus.is_empty() {
        println!("GPU              : none detected (set TILEGGUF_VRAM_MB to simulate)");
    } else {
        for g in &hw.gpus {
            println!(
                "GPU              : {} (VRAM free {} / {})",
                g.name,
                fmt_bytes(g.vram_free),
                fmt_bytes(g.vram_total)
            );
        }
    }
    if has_flag(args, "--calibrate") {
        let bw = calibrate_ram_bandwidth(hw.cpu_threads);
        println!("RAM bandwidth    : {bw:.1} GB/s measured (streaming read)");
        println!("                   CPU decode ceiling ≈ bandwidth / model size");
    }
}

fn cmd_inspect(args: &[String]) {
    let Some(path) = args.first() else {
        eprintln!("usage: tilegguf inspect <model.gguf>");
        std::process::exit(2);
    };
    match gguf::parse(Path::new(path)) {
        Ok(g) => {
            println!("== GGUF v{} ==", g.version);
            if let Some(v) = g.meta("general.name") {
                println!("name             : {v}");
            }
            if let Some(v) = g.meta("general.architecture") {
                println!("architecture     : {v}");
            }
            println!("tensors          : {}", g.tensors.len());
            println!("file size        : {}", fmt_bytes(g.file_size));
            println!("tensor bytes     : {}", fmt_bytes(g.total_tensor_bytes()));
            println!("alignment        : {}", g.alignment);
            println!("data starts at   : {}", g.data_start);
            let total = g.total_tensor_bytes().max(1) as f64;
            for role in ["ffn", "attention", "embedding", "lm_head", "norm", "other"] {
                let bytes = g.role_bytes(role);
                if bytes > 0 {
                    println!(
                        "  {role:<12} {:>10}  ({:.1}%)",
                        fmt_bytes(bytes),
                        bytes as f64 / total * 100.0
                    );
                }
            }
            let mut largest: Vec<_> = g.tensors.iter().collect();
            largest.sort_by_key(|t| std::cmp::Reverse(t.bytes().unwrap_or(0)));
            println!("largest tensors:");
            for t in largest.iter().take(8) {
                println!(
                    "  {:<40} {:<8} {:?} {} @{}",
                    t.name,
                    t.type_name(),
                    t.dims,
                    t.bytes().map(fmt_bytes).unwrap_or_else(|| "?".into()),
                    t.offset
                );
            }
            let ffn = g.role_bytes("ffn") as f64 / total;
            println!(
                "\nPlanner hint: --model-gb {:.2} --ffn {:.2}",
                g.total_tensor_bytes() as f64 / 1e9,
                ffn
            );
        }
        Err(e) => {
            eprintln!("inspect failed: {e}");
            std::process::exit(1);
        }
    }
}

fn cmd_plan(args: &[String]) {
    let hw = probe();
    let probed_vram: u64 = hw.gpus.iter().map(|g| g.vram_free).sum();
    let vram_gb = flag(args, "--vram-gb", -1.0);
    let ram_gb = flag(args, "--ram-gb", 0.0);
    let input = PlanInput {
        model_bytes: (flag(args, "--model-gb", 4.9) * 1e9) as u64,
        kv_bytes: (flag(args, "--kv-gb", 1.0) * 1e9) as u64,
        ffn_fraction: flag(args, "--ffn", 0.7),
        ram_available: if ram_gb > 0.0 {
            (ram_gb * 1024.0 * 1024.0 * 1024.0) as u64
        } else {
            hw.ram_available
        },
        vram_free: if vram_gb >= 0.0 {
            (vram_gb * 1e9) as u64
        } else {
            probed_vram
        },
        gpu_bandwidth_gbs: flag(args, "--gpu-bw", 300.0),
        ram_bandwidth_gbs: flag(args, "--ram-bw", 40.0),
        ssd_bandwidth_gbs: flag(args, "--ssd-bw", 5.0),
    };
    let skip = flag(args, "--skip", 0.7);
    let p = plan(&input, skip);
    println!("== Unified placement plan ==");
    println!("mode             : {}", p.mode.label());
    println!("GPU VRAM tiles   : {}", fmt_bytes(p.gpu_bytes));
    println!("RAM tiles        : {}", fmt_bytes(p.ram_bytes));
    println!("SSD streamed     : {}", fmt_bytes(p.ssd_bytes));
    println!(
        "RAM reserved     : {} (headroom + KV)",
        fmt_bytes(p.ram_reserved)
    );
    println!(
        "work share       : GPU {:.0}% / CPU {:.0}% (parallel, not separate)",
        p.gpu_work_share * 100.0,
        p.cpu_work_share * 100.0
    );
    println!("est. tok/s dense : {:.1}", p.est_tok_s_dense);
    println!(
        "est. tok/s tile  : {:.1}  (skip {:.0}% of FFN bytes)",
        p.est_tok_s_tile,
        skip * 100.0
    );
    for note in &p.notes {
        println!("- {note}");
    }
    println!(
        "- Reads are parallel across tiers and IO threads; SSD tiles prefetch while compute runs."
    );
}

/// Experiment conclusion: thread count past the physical-core sweet spot
/// stops helping (shared VM: 2 beat 4). So `--threads 0` auto-tunes by
/// timing a short bench at several thread counts and keeping the best.
fn auto_tune_threads(mut cfg: BenchConfig) -> BenchConfig {
    let max = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut best = (f64::MAX, 1usize);
    for threads in [1, 2, 4, 8, 16] {
        if threads > max * 2 {
            break;
        }
        let trial = BenchConfig {
            threads,
            tokens: cfg.tokens.min(10),
            ..cfg.clone()
        };
        let report = run_bench(&trial);
        let tile_ms = report
            .rows
            .get(1)
            .map(|r| r.ms_per_token)
            .unwrap_or(f64::MAX);
        eprintln!("auto-tune: threads {threads} -> tile {tile_ms:.2} ms/token");
        if tile_ms < best.0 {
            best = (tile_ms, threads);
        }
    }
    cfg.threads = best.1;
    eprintln!("auto-tune: chose {} threads", best.1);
    cfg
}

fn cmd_bench(args: &[String]) {
    let cfg = BenchConfig {
        hidden: flag(args, "--hidden", 1024.0) as usize,
        intermediate: flag(args, "--intermediate", 4096.0) as usize,
        tile_neurons: flag(args, "--tile", 128.0) as usize,
        tokens: flag(args, "--tokens", 30.0) as usize,
        keep_fraction: flag(args, "--keep", 0.3),
        threads: flag(args, "--threads", 4.0) as usize,
        io_threads: flag(args, "--io-threads", 4.0) as usize,
        cache_bytes: (flag(args, "--cache-mb", 2.0) * 1024.0 * 1024.0) as u64,
    };
    let cfg = if cfg.threads == 0 {
        auto_tune_threads(cfg)
    } else {
        cfg
    };
    let report = run_bench(&cfg);
    if has_flag(args, "--json") {
        let rows: Vec<String> = report
            .rows
            .iter()
            .map(|r| {
                format!(
                    "{{\"mode\":\"{}\",\"ms_per_token\":{:.3},\"tok_s\":{:.2},\"bytes_per_token\":{},\"io_bytes_per_token\":{},\"cache_hits\":{},\"cache_misses\":{},\"rel_error\":{:.4}}}",
                    r.mode, r.ms_per_token, r.tok_s, r.bytes_per_token,
                    r.io_bytes_per_token, r.cache_hits, r.cache_misses, r.rel_error
                )
            })
            .collect();
        println!(
            "{{\"hidden\":{},\"tiles\":{},\"tile_bytes\":{},\"model_bytes\":{},\"pinned_ram\":{},\"rows\":[{}]}}",
            report.config.hidden,
            report.tiles,
            report.tile_bytes,
            report.model_bytes,
            report.pinned_ram,
            rows.join(",")
        );
        return;
    }
    println!("== Benchmark (synthetic FFN, Q4_0 tiles) ==");
    println!(
        "hidden {} · intermediate {} · {} tiles × {} · model {} · keep {:.0}% · threads {} · io-threads {} · cache {}",
        cfg.hidden,
        cfg.intermediate,
        report.tiles,
        fmt_bytes(report.tile_bytes as u64),
        fmt_bytes(report.model_bytes),
        cfg.keep_fraction * 100.0,
        cfg.threads,
        cfg.io_threads,
        fmt_bytes(cfg.cache_bytes)
    );
    println!(
        "RAM pinned (mlock): {}",
        if report.pinned_ram {
            "yes"
        } else {
            "no (limit/permission — still RAM resident)"
        }
    );
    println!(
        "{:<16} {:>10} {:>9} {:>13} {:>13} {:>10}",
        "mode", "ms/token", "tok/s", "bytes/token", "SSD IO/token", "rel.err"
    );
    for r in &report.rows {
        println!(
            "{:<16} {:>10.2} {:>9.1} {:>13} {:>13} {:>10.4}",
            r.mode,
            r.ms_per_token,
            r.tok_s,
            fmt_bytes(r.bytes_per_token),
            fmt_bytes(r.io_bytes_per_token),
            r.rel_error
        );
    }
    if let (Some(dense), Some(tile)) = (report.rows.first(), report.rows.get(1)) {
        if tile.ms_per_token > 0.0 {
            println!(
                "tile-ram speedup vs dense: {:.2}x (bytes/token {:.0}% of dense)",
                dense.ms_per_token / tile.ms_per_token,
                tile.bytes_per_token as f64 / dense.bytes_per_token as f64 * 100.0
            );
        }
    }
    if report.cache_thrash {
        println!(
            "WARNING: SSD cache {} < hot-core working set {} — cache thrashes, every selected tile re-reads from SSD. Raise --cache-mb.",
            fmt_bytes(cfg.cache_bytes),
            fmt_bytes(report.hot_core_bytes)
        );
    }
    println!("Note: synthetic power-law FFN — structure proof, not model quality.");
}

fn cmd_convert(args: &[String]) {
    let (Some(src), Some(dst)) = (args.first(), args.get(1)) else {
        eprintln!("usage: tilegguf convert <model.gguf> <out.ggt> [--tile 128] [--no-sort]");
        std::process::exit(2);
    };
    let tile = flag(args, "--tile", 128.0) as usize;
    let sort = !has_flag(args, "--no-sort");
    let started = std::time::Instant::now();
    let mut show_progress = |done: usize, total: usize| {
        let pct = if total == 0 { 100 } else { done * 100 / total };
        let filled = pct * 30 / 100;
        let bar: String = "#".repeat(filled) + &"-".repeat(30 - filled);
        let eta = if done > 0 && done < total {
            let per = started.elapsed().as_secs_f64() / done as f64;
            format!(" ETA {:.0}s", per * (total - done) as f64)
        } else {
            String::new()
        };
        eprint!(
            "\rConverting [{bar}] {pct}%  layer {done}/{total}  {:.1}s{eta}   ",
            started.elapsed().as_secs_f64()
        );
        use std::io::Write;
        let _ = std::io::stderr().flush();
        if done == total {
            eprintln!();
        }
    };
    match converter::convert(
        Path::new(src),
        Path::new(dst),
        tile,
        sort,
        // v3 interleaved triplets is the default (confirmed faster
        // on VM and Hamza's Kubuntu); --v1/--v2 for experiments.
        if args.iter().any(|a| a == "--v1") {
            1
        } else if args.iter().any(|a| a == "--v2") {
            2
        } else if args.iter().any(|a| a == "--v4") {
            4
        } else {
            3
        },
        &mut show_progress,
    ) {
        Ok(r) => {
            println!("== Converted FFN -> tiles ==");
            println!("layers           : {}", r.layers);
            println!("hidden           : {}", r.hidden);
            println!("intermediate     : {}", r.intermediate);
            println!(
                "tiles/layer      : {} ({} neurons/tile)",
                r.tiles_per_layer, tile
            );
            println!("sorted by importance: {}", r.sorted_by_importance);
            println!("source FFN bytes : {}", fmt_bytes(r.source_ffn_bytes));
            println!(".ggt file bytes  : {}", fmt_bytes(r.ggt_bytes));
            println!("requant rel.error: {:.4}", r.requant_rel_error);
            println!("written          : {dst}");
        }
        Err(e) => {
            eprintln!("convert failed: {e}");
            std::process::exit(1);
        }
    }
}

fn cmd_oracle(args: &[String]) {
    let Some(path) = args.first() else {
        eprintln!(
            "usage: tilegguf oracle <model.ggt> [--layer 0] [--inputs 32] [--embeddings model.gguf]
  tilegguf run <model.ggt> [--tokens 20] [--threads 0] [--keep 1.0]"
        );
        std::process::exit(2);
    };
    let ggt = match converter::open_ggt(Path::new(path)) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("open .ggt failed: {e}");
            std::process::exit(1);
        }
    };
    let layer = flag(args, "--layer", 0.0) as u32;
    let inputs = flag(args, "--inputs", 32.0) as usize;
    let keeps = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0];
    // --embeddings <model.gguf>: realistic inputs from token embeddings
    // through ffn_norm. Default Gaussian inputs hide true sparsity.
    let emb_path = args
        .iter()
        .position(|a| a == "--embeddings")
        .and_then(|i| args.get(i + 1));
    let input_vectors = match emb_path {
        Some(p) => match converter::embedding_inputs(Path::new(p), layer, inputs, ggt.hidden) {
            Ok(v) => {
                println!("input source     : token embeddings + ffn_norm (real manifold)");
                v
            }
            Err(e) => {
                eprintln!("embedding inputs failed: {e}");
                std::process::exit(1);
            }
        },
        None => {
            println!("input source     : Gaussian (uniform activation; use --embeddings for realistic sparsity)");
            converter::gaussian_inputs(ggt.hidden, inputs)
        }
    };
    println!(
        "manifest         : {}",
        &ggt.manifest[..ggt.manifest.len().min(160)]
    );
    match converter::oracle(&ggt, layer, &input_vectors, &keeps) {
        Ok(report) => {
            println!(
                "== Oracle tile-skip measurement: layer {} ({} inputs, hidden {}, intermediate {}, tile {}) ==",
                report.layer, report.inputs, ggt.hidden, ggt.intermediate, ggt.tile_neurons
            );
            println!(
                "near-zero activations (<1% of mean |a|): {:.1}%",
                report.near_zero_fraction * 100.0
            );
            println!(
                "{:>6} {:>14} {:>14} {:>12}",
                "keep", "static err", "oracle err", "bytes ratio"
            );
            for row in &report.rows {
                println!(
                    "{:>5.0}% {:>14.4} {:>14.4} {:>11.0}%",
                    row.keep_fraction * 100.0,
                    row.static_rel_error,
                    row.oracle_rel_error,
                    row.bytes_ratio * 100.0
                );
            }
            println!("static = hottest tiles by importance order; oracle = true per-token contribution (upper bound).");
            let mixed_inputs = &input_vectors[..input_vectors.len().min(16)];
            match converter::mixed_precision(
                &ggt,
                layer,
                mixed_inputs,
                &[0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0],
            ) {
                Ok(rows) => {
                    println!("\nmixed precision (hot Q4_0 + cold base plane, always computed):");
                    println!("  hot    cold   bytes ratio   rel. error");
                    for r in rows {
                        println!(
                            "  {:>4.0}%   Q{}        {:>5.1}%       {:.4}",
                            r.hot_fraction * 100.0,
                            r.cold_bits,
                            r.bytes_ratio * 100.0,
                            r.rel_error
                        );
                    }
                }
                Err(e) => eprintln!("mixed precision failed: {e}"),
            }
        }
        Err(e) => {
            eprintln!("oracle failed: {e}");
            std::process::exit(1);
        }
    }
}

fn cmd_run(args: &[String]) {
    // One or more .ggt files; with several, repeats interleave them
    // (A B A B ...) so machine-load drift hits both equally.
    let paths: Vec<&String> = args.iter().take_while(|a| !a.starts_with("--")).collect();
    if paths.is_empty() {
        eprintln!("usage: tilegguf run <model.ggt> [other.ggt] [--tokens 20] [--threads 0] [--keep 1.0] [--repeat 1]");
        std::process::exit(2);
    }
    let tokens = flag(args, "--tokens", 20.0) as usize;
    let mut threads = flag(args, "--threads", 0.0) as usize;
    if threads == 0 {
        threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
    }
    let keep = flag(args, "--keep", 1.0);
    let repeat = (flag(args, "--repeat", 1.0) as usize).max(1);
    let batch = (flag(args, "--batch", 1.0) as usize).max(1);
    let mut models = Vec::new();
    for path in &paths {
        match converter::open_ggt(Path::new(path)) {
            Ok(g) => models.push((path.to_string(), g)),
            Err(e) => {
                eprintln!("open failed for {path}: {e}");
                std::process::exit(1);
            }
        }
    }
    let mut all_reports: Vec<Vec<converter::RunReport>> =
        models.iter().map(|_| Vec::new()).collect();
    for _ in 0..repeat {
        for (i, (_, ggt)) in models.iter().enumerate() {
            match if batch > 1 {
                converter::run_ffn_batch(ggt, tokens, threads, keep, batch)
            } else {
                converter::run_ffn(ggt, tokens, threads, keep)
            } {
                Ok(r) => all_reports[i].push(r),
                Err(e) => {
                    eprintln!("run failed: {e}");
                    std::process::exit(1);
                }
            }
        }
    }
    for ((path, ggt), reports) in models.iter().zip(all_reports.iter_mut()) {
        reports.sort_by(|a, b| a.ms_per_token.partial_cmp(&b.ms_per_token).unwrap());
        let r = &reports[reports.len() / 2];
        println!(
            "{} (format v{}): {} layers, {} tokens, {} threads, keep {:.0}%, batch {}",
            path,
            ggt.version,
            r.layers,
            r.tokens,
            r.threads,
            r.keep_fraction * 100.0,
            batch
        );
        println!("ms/token (FFN only) : {:.2}", r.ms_per_token);
        println!("FFN tok/s           : {:.1}", 1000.0 / r.ms_per_token);
        println!("bytes/token         : {}", fmt_bytes(r.bytes_per_token));
        if repeat > 1 {
            let all: Vec<String> = reports
                .iter()
                .map(|x| format!("{:.1}", x.ms_per_token))
                .collect();
            println!("runs ms/token: {} (median shown above)", all.join(", "));
        }
    }
    println!("Note: attention/embedding/LM head not included.");
}

fn cmd_generate(args: &[String]) {
    // Pin model pages in RAM (no paging/TLB churn) on request.
    if std::env::var("TILEGGUF_MLOCK").is_ok_and(|v| v == "1") {
        #[cfg(target_os = "linux")]
        unsafe {
            extern "C" {
                fn mlockall(flags: i32) -> i32;
            }
            // RLIMIT_MEMLOCK is often 8MB; mlockall(FUTURE)
            // then kills allocations. Only pin when the limit
            // can hold the model.
            let limit_ok = std::fs::read_to_string("/proc/self/limits")
                .map(|t| {
                    t.lines()
                        .find(|l| l.starts_with("Max locked memory"))
                        .and_then(|l| l.split_whitespace().nth(3))
                        .map(|v| v == "unlimited" || v.parse::<u64>().unwrap_or(0) > 2_000_000_000)
                        .unwrap_or(false)
                })
                .unwrap_or(false);
            if !limit_ok {
                eprintln!(
                    "mlock skipped: locked-memory limit too small; raise with: sudo prlimit --memlock=unlimited --pid $$ (or setcap cap_ipc_lock+ep on the binary)"
                );
            } else if mlockall(1 | 2) != 0 {
                eprintln!("mlockall failed; continuing unpinned");
            } else {
                eprintln!("model pages pinned in RAM (mlockall)");
            }
        }
    }
    let paths: Vec<&String> = args.iter().take_while(|a| !a.starts_with("--")).collect();
    if paths.is_empty() {
        eprintln!("usage: tilegguf generate <model.gguf> [model.ggt] --prompt \"text\" [--tokens 64] [--chat]");
        std::process::exit(2);
    }
    let prompt = args
        .iter()
        .position(|a| a == "--prompt")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| "Hello".to_string());
    let max_tokens = flag(args, "--tokens", 64.0) as usize;
    let mut threads = flag(args, "--threads", 0.0) as usize;
    if threads == 0 {
        threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
    }
    let started = std::time::Instant::now();
    let model = match engine::Model::load(
        Path::new(paths[0]),
        paths.get(1).map(|p| Path::new(p.as_str())),
        threads,
    ) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("load failed: {e}");
            std::process::exit(1);
        }
    };
    eprintln!("loaded in {:.1}s", started.elapsed().as_secs_f64());
    let mut ids = Vec::new();
    if args.iter().any(|a| a == "--chat") {
        if let Some(im_start) = model.tokenizer.special_id("<|im_start|>") {
            ids.push(im_start);
            ids.extend(model.tokenizer.encode("user\n"));
            ids.extend(model.tokenizer.encode(&prompt));
            if let Some(im_end) = model.tokenizer.special_id("<|im_end|>") {
                ids.push(im_end);
            }
            ids.extend(model.tokenizer.encode("\n"));
            ids.push(im_start);
            ids.extend(model.tokenizer.encode("assistant\n"));
        } else {
            ids = model.tokenizer.encode(&prompt);
        }
    } else {
        ids = model.tokenizer.encode(&prompt);
    }
    eprintln!("prompt tokens: {}", ids.len());
    if args.iter().any(|a| a == "--ppl") {
        let ppl = model.perplexity(&ids);
        println!("perplexity: {ppl:.4} over {} tokens", ids.len());
        return;
    }
    print!("{prompt}");
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let gen_started = std::time::Instant::now();
    let mut count = 0usize;
    let temperature = flag(args, "--temp", 0.0) as f32;
    let draft_path = args
        .iter()
        .position(|a| a == "--draft")
        .and_then(|i| args.get(i + 1));
    let draft_ggt = args
        .iter()
        .position(|a| a == "--draft-ggt")
        .and_then(|i| args.get(i + 1));
    let generated = if let Some(draft_path) = draft_path {
        let draft = engine::Model::load(
            Path::new(draft_path),
            draft_ggt.map(|p| Path::new(p.as_str())),
            threads,
        )
        .unwrap_or_else(|e| {
            eprintln!("draft load failed: {e}");
            std::process::exit(1);
        });
        model.generate_draft(&draft, &ids, max_tokens, |token| {
            count += 1;
            print!("{}", model.tokenizer.decode(&[token]));
            let _ = std::io::stdout().flush();
        })
    } else {
        model.generate(&ids, max_tokens, temperature, |token| {
            count += 1;
            print!("{}", model.tokenizer.decode(&[token]));
            let _ = std::io::stdout().flush();
        })
    };
    println!();
    let elapsed = gen_started.elapsed().as_secs_f64();
    eprintln!(
        "generated {} tokens in {:.1}s ({:.2} tok/s incl. prompt)",
        generated.len(),
        elapsed,
        (ids.len() + generated.len()) as f64 / elapsed
    );
    let _ = count;
    if std::env::var("TILEGGUF_PROFILE").is_ok_and(|v| v == "1") {
        use std::sync::atomic::Ordering;
        let total = (ids.len() + generated.len()) as f64;
        eprintln!(
            "profile ms/token: attention {:.1}, ffn {:.1}, lm_head {:.1}",
            engine::PROFILE_ATTN_NS.load(Ordering::Relaxed) as f64 / 1e6 / total,
            engine::PROFILE_FFN_NS.load(Ordering::Relaxed) as f64 / 1e6 / total,
            engine::PROFILE_HEAD_NS.load(Ordering::Relaxed) as f64 / 1e6 / total,
        );
        eprintln!(
            "attn sub ms/token: qkv {:.1}, scores {:.1}, o {:.1}",
            engine::PROFILE_QKV_NS.load(Ordering::Relaxed) as f64 / 1e6 / total,
            engine::PROFILE_SCORES_NS.load(Ordering::Relaxed) as f64 / 1e6 / total,
            engine::PROFILE_O_NS.load(Ordering::Relaxed) as f64 / 1e6 / total,
        );
    }
}

fn cmd_gpu_bench(_args: &[String]) {
    #[cfg(target_os = "linux")]
    {
        match gpu::Gpu::open() {
            Ok(g) => {
                println!("GPU: {}", g.device_name);
                for (rows, cols) in [(8960usize, 1536usize), (1536, 8960), (151936, 1536)] {
                    for (label, result) in [
                        ("q4", g.bench_q4_matvec(rows, cols, 50)),
                        ("packed", g.bench_q4_matvec_packed(rows, cols, 50)),
                        ("packed-ls128", g.bench_packed_variant(rows, cols, 50, 1)),
                        ("packed-r2", g.bench_packed_variant(rows, cols, 50, 2)),
                    ] {
                        match result {
                            Ok((ms, sample)) => {
                                let bytes = rows * (cols / 32 * 18);
                                println!(
                                "{label} matvec {rows}x{cols}: {ms:.3} ms ({:.2} GB/s) sample {:?}",
                                bytes as f64 / ms / 1e6,
                                &sample[..4.min(sample.len())]
                            );
                            }
                            Err(e) => println!("gpu bench {label} {rows}x{cols} failed: {e}"),
                        }
                    }
                }
            }
            Err(e) => println!("GPU unavailable: {e}"),
        }
    }
    #[cfg(not(target_os = "linux"))]
    println!("gpu-bench is Linux-only for now");
}

fn cmd_rtb_sim(args: &[String]) {
    let (Some(ggt_path), Some(gguf_path)) = (args.first(), args.get(1)) else {
        eprintln!("usage: tilegguf rtb-sim <model.ggt> <model.gguf> [--inputs 16]");
        std::process::exit(2);
    };
    let ggt = converter::open_ggt(Path::new(ggt_path)).expect("open ggt");
    let inputs_n = flag(args, "--inputs", 16.0) as usize;
    for layer in [0u32, 7, 14, 21, 27] {
        if layer as usize >= ggt.layers.len() { continue; }
        let inputs = converter::embedding_inputs(Path::new(gguf_path), layer, inputs_n, ggt.hidden)
            .expect("embedding inputs");
        let rows = converter::rtb_sim(&ggt, layer, &inputs).expect("rtb sim");
        println!("layer {layer}: fetched_bpw  rtb_rel_err  static3_rel_err(at 3.0bpw)");
        for (bpw, rtb, s3) in rows {
            println!("  {bpw:.2}        {rtb:.4}       {s3:.4}");
        }
    }
}
