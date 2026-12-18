//! Hardware probe: CPU, RAM, GPU, SSD.
//!
//! The whole point of TileGGUF is that placement adapts to what the
//! machine actually has available right now, so probing is a first-class
//! part of the runtime, not an afterthought.

use std::process::Command;

#[derive(Debug, Clone)]
pub struct Gpu {
    pub name: String,
    pub vram_total: u64,
    pub vram_free: u64,
}

#[derive(Debug, Clone)]
pub struct Hardware {
    pub cpu_threads: usize,
    pub simd: Vec<String>,
    pub ram_total: u64,
    pub ram_available: u64,
    pub gpus: Vec<Gpu>,
    pub storage_free: u64,
}

pub fn probe() -> Hardware {
    let cpu_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let (ram_total, ram_available) = probe_ram();
    Hardware {
        cpu_threads,
        simd: probe_simd(),
        ram_total,
        ram_available,
        gpus: probe_gpus(),
        storage_free: probe_storage_free(),
    }
}

fn probe_ram() -> (u64, u64) {
    // Linux: /proc/meminfo. MemAvailable is the number that matters for
    // placement: memory usable without swapping.
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        let mut total = 0u64;
        let mut available = 0u64;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                total = parse_kb(rest);
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                available = parse_kb(rest);
            }
        }
        if total > 0 {
            return (total, if available > 0 { available } else { total / 2 });
        }
    }
    (0, 0)
}

fn parse_kb(s: &str) -> u64 {
    s.split_whitespace()
        .next()
        .and_then(|n| n.parse::<u64>().ok())
        .map(|kb| kb * 1024)
        .unwrap_or(0)
}

fn probe_simd() -> Vec<String> {
    let mut out = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            out.push("AVX-512".to_string());
        }
        if std::is_x86_feature_detected!("avx2") {
            out.push("AVX2".to_string());
        }
        if std::is_x86_feature_detected!("fma") {
            out.push("FMA".to_string());
        }
        if std::is_x86_feature_detected!("f16c") {
            out.push("F16C".to_string());
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            out.push("NEON".to_string());
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            out.push("DOTPROD".to_string());
        }
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            out.push("I8MM".to_string());
        }
    }
    if out.is_empty() {
        out.push("scalar".to_string());
    }
    out
}

fn probe_gpus() -> Vec<Gpu> {
    let mut gpus = Vec::new();
    // NVIDIA via nvidia-smi (direct device access path in the full runtime
    // is CUDA/Vulkan; probing through the vendor tool is the portable way
    // to learn name + free VRAM without linking a GPU SDK).
    if let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        if out.status.success() {
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                let parts: Vec<&str> = line.split(',').map(|p| p.trim()).collect();
                if parts.len() == 3 {
                    let total_mb: u64 = parts[1].parse().unwrap_or(0);
                    let free_mb: u64 = parts[2].parse().unwrap_or(0);
                    gpus.push(Gpu {
                        name: parts[0].to_string(),
                        vram_total: total_mb * 1024 * 1024,
                        vram_free: free_mb * 1024 * 1024,
                    });
                }
            }
        }
    }
    // Manual override for planning/testing on machines where the GPU is
    // not visible to this process (containers, VMs, other vendors).
    if gpus.is_empty() {
        if let Ok(v) = std::env::var("TILEGGUF_VRAM_MB") {
            if let Ok(mb) = v.parse::<u64>() {
                if mb > 0 {
                    gpus.push(Gpu {
                        name: "manual-override (TILEGGUF_VRAM_MB)".to_string(),
                        vram_total: mb * 1024 * 1024,
                        vram_free: mb * 1024 * 1024,
                    });
                }
            }
        }
    }
    gpus
}

fn probe_storage_free() -> u64 {
    if let Ok(out) = Command::new("df").args(["-kP", "."]).output() {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Some(line) = text.lines().nth(1) {
                let cols: Vec<&str> = line.split_whitespace().collect();
                if cols.len() >= 4 {
                    if let Ok(kb) = cols[3].parse::<u64>() {
                        return kb * 1024;
                    }
                }
            }
        }
    }
    0
}

/// Measure effective RAM read bandwidth with a simple streaming sum.
/// This is the number that caps CPU decode tok/s, so the planner uses a
/// measured value instead of a datasheet guess when available.
pub fn calibrate_ram_bandwidth(threads: usize) -> f64 {
    let size = 64 * 1024 * 1024usize; // 64 MiB, well above L3 on most CPUs
    let buf: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
    let threads = threads.max(1);
    let chunk = size / threads;
    let rounds = 8;
    let start = std::time::Instant::now();
    let total: u64 = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for t in 0..threads {
            let slice = &buf[t * chunk..(t + 1) * chunk];
            handles.push(scope.spawn(move || {
                let mut acc = 0u64;
                for _ in 0..rounds {
                    for chunk in slice.chunks_exact(8) {
                        acc = acc.wrapping_add(u64::from_le_bytes(chunk.try_into().unwrap()));
                    }
                }
                acc
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });
    std::hint::black_box(total);
    let bytes = (chunk * threads * rounds) as f64;
    bytes / start.elapsed().as_secs_f64() / 1e9 // GB/s
}

pub fn fmt_bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = n as f64;
    let mut u = 0;
    while v >= 1024.0 && u < UNITS.len() - 1 {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 {
        format!("{n} B")
    } else {
        format!("{v:.2} {}", UNITS[u])
    }
}
