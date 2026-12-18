//! Built-in benchmark tool.
//!
//! Synthetic FFN layer with Q4_0-quantized gate/up/down matrices stored
//! as neuron tiles, with a power-law neuron-importance profile (hot
//! neurons contribute most, like real models). It compares:
//!
//! - `dense-ram`   : every tile computed, all resident in RAM
//! - `tile-ram`    : only selected hot/rotating tiles, resident in RAM
//! - `tile-stream` : selected tiles through a bounded cache backed by a
//!                   file (SSD tier), counting hits/misses/IO bytes
//!
//! This is a structure/kernel benchmark, not a model-quality claim:
//! real quality must be measured on a real GGUF with perplexity/tasks.

use std::collections::{HashMap, VecDeque};
use std::io::{Seek, SeekFrom, Write};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct BenchConfig {
    pub hidden: usize,
    pub intermediate: usize,
    pub tile_neurons: usize,
    pub tokens: usize,
    pub keep_fraction: f64,
    pub threads: usize,
    pub cache_bytes: u64,
    pub io_threads: usize,
}

impl Default for BenchConfig {
    fn default() -> Self {
        BenchConfig {
            hidden: 1024,
            intermediate: 4096,
            tile_neurons: 128,
            tokens: 30,
            keep_fraction: 0.3,
            threads: 4,
            cache_bytes: 2 * 1024 * 1024,
            io_threads: 4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BenchRow {
    pub mode: String,
    pub ms_per_token: f64,
    pub tok_s: f64,
    pub bytes_per_token: u64,
    pub io_bytes_per_token: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub rel_error: f64,
}

#[derive(Debug, Clone)]
pub struct BenchReport {
    pub config: BenchConfig,
    pub tiles: usize,
    pub tile_bytes: usize,
    pub model_bytes: u64,
    pub pinned_ram: bool,
    pub hot_core_bytes: u64,
    pub cache_thrash: bool,
    pub rows: Vec<BenchRow>,
}

// ---------- deterministic RNG ----------
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        // Irwin–Hall approximation, plenty for a synthetic benchmark.
        (0..6).map(|_| self.unit()).sum::<f32>() - 3.0
    }
}

// ---------- Q4_0 blocks (same layout as GGUF: f16 scale + 32 nibbles) ----------
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 112;
    let frac = bits & 0x7fffff;
    if exp >= 31 {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        return sign;
    }
    sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as f32;
    if exp == 0 {
        sign * (frac / 1024.0) * 2f32.powi(-14)
    } else if exp == 31 {
        sign * f32::INFINITY
    } else {
        sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15)
    }
}

fn quantize_q4_0(values: &[f32], out: &mut [u8]) {
    debug_assert_eq!(values.len(), 32);
    debug_assert_eq!(out.len(), 18);
    let max_abs = values.iter().fold(0f32, |m, v| m.max(v.abs()));
    let d = if max_abs == 0.0 { 1.0 } else { max_abs / 7.0 };
    out[0..2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
    for j in 0..16 {
        let q0 = ((values[j] / d).round() as i32 + 8).clamp(0, 15) as u8;
        let q1 = ((values[j + 16] / d).round() as i32 + 8).clamp(0, 15) as u8;
        out[2 + j] = q0 | (q1 << 4);
    }
}

#[inline]
fn dot_q4_0_row(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0f32;
    for (b, block) in row.chunks_exact(18).enumerate() {
        let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let base = b * 32;
        for j in 0..16 {
            let byte = block[2 + j];
            let q0 = (byte & 0x0f) as i32 - 8;
            let q1 = (byte >> 4) as i32 - 8;
            acc += d * (q0 as f32 * x[base + j] + q1 as f32 * x[base + j + 16]);
        }
    }
    acc
}

#[inline]
fn axpy_q4_0_row(row: &[u8], a: f32, out: &mut [f32]) {
    for (b, block) in row.chunks_exact(18).enumerate() {
        let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]])) * a;
        let base = b * 32;
        for j in 0..16 {
            let byte = block[2 + j];
            out[base + j] += d * ((byte & 0x0f) as i32 - 8) as f32;
            out[base + j + 16] += d * ((byte >> 4) as i32 - 8) as f32;
        }
    }
}

// ---------- tile layout: gate | up | down, each neuron-major ----------
struct Layout {
    hidden: usize,
    neurons_per_tile: usize,
    row_bytes: usize,
    section_bytes: usize,
    tile_bytes: usize,
}

impl Layout {
    fn new(hidden: usize, neurons_per_tile: usize) -> Layout {
        let row_bytes = hidden / 32 * 18;
        let section_bytes = neurons_per_tile * row_bytes;
        Layout {
            hidden,
            neurons_per_tile,
            row_bytes,
            section_bytes,
            tile_bytes: section_bytes * 3,
        }
    }
}

fn generate_tiles(cfg: &BenchConfig, layout: &Layout) -> Vec<Vec<u8>> {
    let tiles = cfg.intermediate / cfg.tile_neurons;
    let mut rng = Rng(0x9e3779b97f4a7c15);
    let gate_scale = 1.2 / (cfg.hidden as f32).sqrt();
    let mut out = Vec::with_capacity(tiles);
    let mut values = vec![0f32; 32];
    for t in 0..tiles {
        let mut data = vec![0u8; layout.tile_bytes];
        for n in 0..layout.neurons_per_tile {
            let rank = t * layout.neurons_per_tile + n;
            // Power-law importance: hot neurons (low rank) dominate.
            let importance = ((rank + 1) as f32).powf(-0.65);
            for section in 0..3 {
                let scale = match section {
                    2 => 0.9 * importance / (cfg.intermediate as f32).sqrt() * 8.0,
                    _ => gate_scale,
                };
                let row_start = section * layout.section_bytes + n * layout.row_bytes;
                for b in 0..layout.hidden / 32 {
                    for v in values.iter_mut() {
                        *v = rng.normal() * scale;
                    }
                    let start = row_start + b * 18;
                    quantize_q4_0(&values, &mut data[start..start + 18]);
                }
            }
        }
        out.push(data);
    }
    out
}

fn compute_tile(data: &[u8], layout: &Layout, x: &[f32], out: &mut [f32]) {
    for n in 0..layout.neurons_per_tile {
        let gate_row = &data[n * layout.row_bytes..(n + 1) * layout.row_bytes];
        let up_start = layout.section_bytes + n * layout.row_bytes;
        let up_row = &data[up_start..up_start + layout.row_bytes];
        let g = dot_q4_0_row(gate_row, x);
        let u = dot_q4_0_row(up_row, x);
        let a = g / (1.0 + (-g).exp()) * u; // SiLU(gate) * up
        if a != 0.0 {
            let down_start = 2 * layout.section_bytes + n * layout.row_bytes;
            axpy_q4_0_row(&data[down_start..down_start + layout.row_bytes], a, out);
        }
    }
}

fn compute_selected(
    tiles: &[Arc<Vec<u8>>],
    selected: &[usize],
    layout: &Layout,
    x: &[f32],
    threads: usize,
) -> Vec<f32> {
    let threads = threads.max(1).min(selected.len().max(1));
    if threads == 1 {
        let mut out = vec![0f32; layout.hidden];
        for &i in selected {
            compute_tile(&tiles[i], layout, x, &mut out);
        }
        return out;
    }
    let chunk = selected.len().div_ceil(threads);
    let partials: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for part in selected.chunks(chunk) {
            handles.push(scope.spawn(move || {
                let mut out = vec![0f32; layout.hidden];
                for &i in part {
                    compute_tile(&tiles[i], layout, x, &mut out);
                }
                out
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = vec![0f32; layout.hidden];
    for p in partials {
        for (o, v) in out.iter_mut().zip(p) {
            *o += v;
        }
    }
    out
}

/// Per-token tile selection: a stable hot core plus a rotating slice of
/// colder tiles, mimicking profile drift across tokens.
fn select_tiles(total: usize, keep_fraction: f64, token: usize) -> Vec<usize> {
    let keep = ((total as f64 * keep_fraction).round() as usize).clamp(1, total);
    if keep >= total {
        return (0..total).collect();
    }
    let hot_core = (keep * 4 / 5).max(1);
    let rotating = keep - hot_core;
    let mut selected: Vec<usize> = (0..hot_core).collect();
    if rotating > 0 && total > hot_core {
        let cold_span = total - hot_core;
        let start = hot_core + (token * rotating) % cold_span;
        for i in 0..rotating {
            selected.push(hot_core + (start - hot_core + i) % cold_span);
        }
    }
    selected
}

fn rel_error(a: &[f32], b: &[f32]) -> f64 {
    let diff: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
        .sum();
    let norm: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    if norm == 0.0 {
        0.0
    } else {
        (diff / norm).sqrt()
    }
}

#[cfg(unix)]
fn try_pin_ram(tiles: &[Arc<Vec<u8>>]) -> bool {
    extern "C" {
        fn mlock(addr: *const std::ffi::c_void, len: usize) -> i32;
    }
    let mut ok = true;
    for t in tiles {
        let rc = unsafe { mlock(t.as_ptr() as *const std::ffi::c_void, t.len()) };
        if rc != 0 {
            ok = false;
        }
    }
    ok
}
#[cfg(not(unix))]
fn try_pin_ram(_tiles: &[Arc<Vec<u8>>]) -> bool {
    false
}

// ---------- SSD tier: bounded LRU tile cache over a file ----------
struct TileCache {
    path: std::path::PathBuf,
    file: std::fs::File,
    tile_bytes: usize,
    budget: u64,
    map: HashMap<usize, Arc<Vec<u8>>>,
    order: VecDeque<usize>,
    resident: u64,
    hits: u64,
    misses: u64,
    io_bytes: u64,
}

impl TileCache {
    #[allow(dead_code)]
    fn get(&mut self, index: usize) -> Arc<Vec<u8>> {
        if let Some(tile) = self.map.get(&index) {
            self.hits += 1;
            let tile = tile.clone();
            self.order.retain(|&i| i != index);
            self.order.push_back(index);
            return tile;
        }
        self.misses += 1;
        let mut buf = vec![0u8; self.tile_bytes];
        self.file
            .seek(SeekFrom::Start((index * self.tile_bytes) as u64))
            .expect("seek tile file");
        std::io::Read::read_exact(&mut self.file, &mut buf).expect("read tile");
        self.io_bytes += self.tile_bytes as u64;
        let tile = Arc::new(buf);
        // Evict LRU until the new tile fits the RAM budget.
        while self.resident + self.tile_bytes as u64 > self.budget {
            match self.order.pop_front() {
                Some(evict) => {
                    if self.map.remove(&evict).is_some() {
                        self.resident -= self.tile_bytes as u64;
                    }
                }
                None => break,
            }
        }
        if (self.tile_bytes as u64) <= self.budget {
            self.map.insert(index, tile.clone());
            self.order.push_back(index);
            self.resident += self.tile_bytes as u64;
        }
        tile
    }

    /// Load many tiles at once: cache hits are instant, misses are read
    /// from SSD in parallel by several IO threads instead of one serial
    /// read after another. Parallel reads hide latency and use the
    /// device queue depth; they cannot exceed the SSD's own bandwidth.
    fn get_many(&mut self, indices: &[usize], io_threads: usize) -> Vec<Arc<Vec<u8>>> {
        let mut result: Vec<Option<Arc<Vec<u8>>>> = vec![None; indices.len()];
        let mut misses: Vec<(usize, usize)> = Vec::new(); // (position, tile index)
        for (pos, &index) in indices.iter().enumerate() {
            if let Some(tile) = self.map.get(&index) {
                self.hits += 1;
                result[pos] = Some(tile.clone());
                self.order.retain(|&i| i != index);
                self.order.push_back(index);
            } else {
                misses.push((pos, index));
            }
        }
        if !misses.is_empty() {
            self.misses += misses.len() as u64;
            self.io_bytes += misses.len() as u64 * self.tile_bytes as u64;
            let threads = io_threads.max(1).min(misses.len());
            let chunk = misses.len().div_ceil(threads);
            let path = self.path.clone();
            let tile_bytes = self.tile_bytes;
            let loaded: Vec<(usize, usize, Vec<u8>)> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for part in misses.chunks(chunk) {
                    let path = path.clone();
                    handles.push(scope.spawn(move || {
                        let mut file = std::fs::File::open(&path).expect("open tile file");
                        part.iter()
                            .map(|&(pos, index)| {
                                let mut buf = vec![0u8; tile_bytes];
                                file.seek(SeekFrom::Start((index * tile_bytes) as u64))
                                    .expect("seek tile");
                                std::io::Read::read_exact(&mut file, &mut buf).expect("read tile");
                                (pos, index, buf)
                            })
                            .collect::<Vec<_>>()
                    }));
                }
                handles
                    .into_iter()
                    .flat_map(|h| h.join().unwrap())
                    .collect()
            });
            for (pos, index, buf) in loaded {
                let tile = Arc::new(buf);
                result[pos] = Some(tile.clone());
                while self.resident + self.tile_bytes as u64 > self.budget {
                    match self.order.pop_front() {
                        Some(evict) => {
                            if self.map.remove(&evict).is_some() {
                                self.resident -= self.tile_bytes as u64;
                            }
                        }
                        None => break,
                    }
                }
                if (self.tile_bytes as u64) <= self.budget && !self.map.contains_key(&index) {
                    self.map.insert(index, tile);
                    self.order.push_back(index);
                    self.resident += self.tile_bytes as u64;
                }
            }
        }
        result.into_iter().map(|t| t.unwrap()).collect()
    }
}

pub fn run_bench(cfg: &BenchConfig) -> BenchReport {
    assert!(cfg.hidden % 32 == 0, "hidden must be a multiple of 32");
    assert!(
        cfg.intermediate % cfg.tile_neurons == 0,
        "intermediate must be a multiple of tile_neurons"
    );
    let layout = Layout::new(cfg.hidden, cfg.tile_neurons);
    let raw_tiles = generate_tiles(cfg, &layout);
    let total_tiles = raw_tiles.len();
    let model_bytes = (total_tiles * layout.tile_bytes) as u64;
    let tiles: Vec<Arc<Vec<u8>>> = raw_tiles.into_iter().map(Arc::new).collect();
    let pinned_ram = try_pin_ram(&tiles);

    // Deterministic per-token inputs.
    let mut rng = Rng(0x12345678abcdef);
    let inputs: Vec<Vec<f32>> = (0..cfg.tokens + 3)
        .map(|_| (0..cfg.hidden).map(|_| rng.normal() * 0.6).collect())
        .collect();

    let all: Vec<usize> = (0..total_tiles).collect();
    let reference = compute_selected(&tiles, &all, &layout, &inputs[0], 1);

    let mut rows = Vec::new();

    // --- dense, RAM resident ---
    let start = Instant::now();
    let mut sink = 0f32;
    for x in inputs.iter().skip(3) {
        sink += compute_selected(&tiles, &all, &layout, x, cfg.threads)[0];
    }
    let dense_ms = start.elapsed().as_secs_f64() * 1000.0 / cfg.tokens as f64;
    rows.push(BenchRow {
        mode: "dense-ram".into(),
        ms_per_token: dense_ms,
        tok_s: 1000.0 / dense_ms,
        bytes_per_token: model_bytes,
        io_bytes_per_token: 0,
        cache_hits: 0,
        cache_misses: 0,
        rel_error: 0.0,
    });

    // --- tile-selected, RAM resident ---
    let sel0 = select_tiles(total_tiles, cfg.keep_fraction, 0);
    let tile_out = compute_selected(&tiles, &sel0, &layout, &inputs[0], 1);
    let tile_err = rel_error(&tile_out, &reference);
    let start = Instant::now();
    for (t, x) in inputs.iter().skip(3).enumerate() {
        let sel = select_tiles(total_tiles, cfg.keep_fraction, t);
        sink += compute_selected(&tiles, &sel, &layout, x, cfg.threads)[0];
    }
    let tile_ms = start.elapsed().as_secs_f64() * 1000.0 / cfg.tokens as f64;
    rows.push(BenchRow {
        mode: "tile-ram".into(),
        ms_per_token: tile_ms,
        tok_s: 1000.0 / tile_ms,
        bytes_per_token: (sel0.len() * layout.tile_bytes) as u64,
        io_bytes_per_token: 0,
        cache_hits: 0,
        cache_misses: 0,
        rel_error: tile_err,
    });

    // --- tile-selected, SSD streaming through bounded RAM cache ---
    static BENCH_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = BENCH_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("tilegguf-bench-{}-{}.bin", std::process::id(), seq));
    {
        let mut f = std::fs::File::create(&path).expect("create tile file");
        for t in &tiles {
            f.write_all(t).expect("write tile file");
        }
    }
    let mut cache = TileCache {
        path: path.clone(),
        file: std::fs::File::open(&path).expect("open tile file"),
        tile_bytes: layout.tile_bytes,
        budget: cfg.cache_bytes,
        map: HashMap::new(),
        order: VecDeque::new(),
        resident: 0,
        hits: 0,
        misses: 0,
        io_bytes: 0,
    };
    // Warmup tokens fill the hot core of the cache (not timed/counted).
    for (t, x) in inputs.iter().take(3).enumerate() {
        let sel = select_tiles(total_tiles, cfg.keep_fraction, t);
        let loaded: Vec<Arc<Vec<u8>>> = cache.get_many(&sel, cfg.io_threads);
        let idx: Vec<usize> = (0..loaded.len()).collect();
        sink += compute_selected(&loaded, &idx, &layout, x, cfg.threads)[0];
    }
    cache.hits = 0;
    cache.misses = 0;
    cache.io_bytes = 0;
    let start = Instant::now();
    for (t, x) in inputs.iter().skip(3).enumerate() {
        let sel = select_tiles(total_tiles, cfg.keep_fraction, t + 3);
        let loaded: Vec<Arc<Vec<u8>>> = cache.get_many(&sel, cfg.io_threads);
        let idx: Vec<usize> = (0..loaded.len()).collect();
        sink += compute_selected(&loaded, &idx, &layout, x, cfg.threads)[0];
    }
    let stream_ms = start.elapsed().as_secs_f64() * 1000.0 / cfg.tokens as f64;
    rows.push(BenchRow {
        mode: "tile-stream-ssd".into(),
        ms_per_token: stream_ms,
        tok_s: 1000.0 / stream_ms,
        bytes_per_token: (sel0.len() * layout.tile_bytes) as u64,
        io_bytes_per_token: cache.io_bytes / cfg.tokens as u64,
        cache_hits: cache.hits,
        cache_misses: cache.misses,
        rel_error: tile_err,
    });
    let _ = std::fs::remove_file(&path);
    std::hint::black_box(sink);

    let hot_core_tiles = {
        let keep =
            ((total_tiles as f64 * cfg.keep_fraction).round() as usize).clamp(1, total_tiles);
        (keep * 4 / 5).max(1)
    };
    let hot_core_bytes = (hot_core_tiles * layout.tile_bytes) as u64;
    BenchReport {
        config: cfg.clone(),
        hot_core_bytes,
        cache_thrash: cfg.cache_bytes < hot_core_bytes,
        tiles: total_tiles,
        tile_bytes: layout.tile_bytes,
        model_bytes,
        pinned_ram,
        rows,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small(keep: f64) -> BenchConfig {
        BenchConfig {
            hidden: 256,
            intermediate: 1024,
            tile_neurons: 128,
            tokens: 5,
            keep_fraction: keep,
            threads: 2,
            cache_bytes: 512 * 1024,
            io_threads: 2,
        }
    }

    #[test]
    fn keep_all_tiles_matches_dense() {
        let report = run_bench(&small(1.0));
        let tile = &report.rows[1];
        assert!(tile.rel_error < 1e-5, "rel_error={}", tile.rel_error);
        assert_eq!(tile.bytes_per_token, report.rows[0].bytes_per_token);
    }

    #[test]
    fn keeping_more_tiles_reduces_error_and_bytes() {
        let low = run_bench(&small(0.25));
        let high = run_bench(&small(0.75));
        assert!(high.rows[1].rel_error < low.rows[1].rel_error);
        assert!(low.rows[1].bytes_per_token < low.rows[0].bytes_per_token);
        // Streaming mode must respect that IO only happens on misses.
        let stream = &low.rows[2];
        assert_eq!(
            stream.io_bytes_per_token,
            stream.cache_misses * low.tile_bytes as u64 / 5
        );
    }
}
