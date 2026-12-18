//! Adaptive unified placement planner.
//!
//! One scheduler over all four tiers — GPU VRAM, system RAM, SSD —
//! instead of separate CPU/GPU worlds where one side idles.
//!
//! Rules:
//! - Placement depends on *available* memory right now, never totals.
//! - Always leave headroom: filling RAM to the brim means swapping,
//!   which is slower than streaming cold tiles from SSD on purpose.
//! - Hottest tiles go to the fastest tier that has room.
//! - Tiers compute in parallel on their own tiles, so time per token
//!   is set by the slowest tier's share, and shares are balanced
//!   against each tier's bandwidth.

#[derive(Debug, Clone)]
pub struct PlanInput {
    pub model_bytes: u64,
    pub kv_bytes: u64,
    /// Fraction of model bytes that are FFN (tile-skippable). ~0.7 typical.
    pub ffn_fraction: f64,
    pub ram_available: u64,
    pub vram_free: u64,
    pub gpu_bandwidth_gbs: f64,
    pub ram_bandwidth_gbs: f64,
    pub ssd_bandwidth_gbs: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Mode {
    /// Everything in VRAM; CPU handles sampling/predictor only.
    FullGpu,
    /// GPU + RAM compute together in parallel on their own tiles.
    UnifiedGpuCpu,
    /// Everything pinned in RAM; CPU compute.
    FullRam,
    /// Hot tiles in RAM, cold tiles streamed from SSD through a cache.
    RamSsdStream,
    /// All tiers at once: GPU + RAM compute, SSD feeds cold tiles.
    UnifiedAllTiers,
}

impl Mode {
    pub fn label(&self) -> &'static str {
        match self {
            Mode::FullGpu => "Full GPU (VRAM resident)",
            Mode::UnifiedGpuCpu => "Unified GPU+CPU (VRAM+RAM)",
            Mode::FullRam => "Full RAM (CPU, pinned)",
            Mode::RamSsdStream => "RAM + SSD streaming (CPU)",
            Mode::UnifiedAllTiers => "Unified GPU+CPU+RAM+SSD",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Placement {
    pub mode: Mode,
    pub gpu_bytes: u64,
    pub ram_bytes: u64,
    pub ssd_bytes: u64,
    pub ram_reserved: u64,
    /// Share of per-token work each compute side carries (0.0..=1.0).
    pub gpu_work_share: f64,
    pub cpu_work_share: f64,
    pub est_tok_s_dense: f64,
    /// Estimated tok/s when tile skipping removes `skip` of FFN bytes.
    pub est_tok_s_tile: f64,
    pub notes: Vec<String>,
}

pub fn plan(input: &PlanInput, tile_skip_fraction: f64) -> Placement {
    let mut notes = Vec::new();

    // Headroom: keep the OS and other apps alive. Reserve the larger of
    // 1 GiB or 15% of available RAM, plus the KV cache.
    let reserve = (input.ram_available / 100 * 15).max(1 << 30);
    let usable_ram = input
        .ram_available
        .saturating_sub(reserve)
        .saturating_sub(input.kv_bytes);
    // VRAM: keep 8% free for activations/context.
    let usable_vram = input.vram_free / 100 * 92;

    let mut remaining = input.model_bytes;
    let gpu_bytes = remaining.min(usable_vram);
    remaining -= gpu_bytes;
    let ram_bytes = remaining.min(usable_ram);
    remaining -= ram_bytes;
    let ssd_bytes = remaining;

    if gpu_bytes > 0 && ssd_bytes == 0 && ram_bytes == 0 {
        notes.push("Model fits VRAM: pin it there, CPU only predicts/samples.".into());
    }
    if gpu_bytes > 0 && ram_bytes > 0 && ssd_bytes == 0 {
        notes.push(
            "GPU and CPU compute their own tiles in parallel — neither waits for the other.".into(),
        );
    }
    if ssd_bytes > 0 {
        notes.push(
            "Cold tiles stream from SSD through a bounded RAM cache; hot tiles stay resident."
                .into(),
        );
    }
    if input.vram_free == 0 {
        notes.push(
            "No GPU detected: CPU+RAM(+SSD) path. Set TILEGGUF_VRAM_MB to plan with one.".into(),
        );
    }
    notes.push(format!(
        "Reserved {} RAM headroom + KV cache so the machine never swaps.",
        crate::hw::fmt_bytes(reserve + input.kv_bytes)
    ));

    let mode = match (gpu_bytes > 0, ram_bytes > 0, ssd_bytes > 0) {
        (true, false, false) => Mode::FullGpu,
        (true, true, false) => Mode::UnifiedGpuCpu,
        (false, _, false) => Mode::FullRam,
        (false, _, true) => Mode::RamSsdStream,
        (true, _, true) => Mode::UnifiedAllTiers,
    };

    // Time per token: tiers work in parallel, slowest share dominates.
    // SSD bytes must cross into RAM (or VRAM) before compute, so they
    // add a streaming term on top of the compute tiers they feed.
    let t_gpu = secs(gpu_bytes, input.gpu_bandwidth_gbs);
    let t_cpu = secs(ram_bytes, input.ram_bandwidth_gbs);
    let t_ssd = secs(ssd_bytes, input.ssd_bandwidth_gbs);
    let t_dense = t_gpu.max(t_cpu) + t_ssd;

    // Tile skipping removes a fraction of FFN bytes from every tier.
    // SSD-resident tiles also benefit from the RAM cache: only cache
    // misses cross the SSD each token (assumed 20% miss rate on the
    // selected cold set; the benchmark measures the real rate).
    let kept = 1.0 - input.ffn_fraction.clamp(0.0, 1.0) * tile_skip_fraction.clamp(0.0, 1.0);
    let t_tile = t_gpu.max(t_cpu) * kept + t_ssd * kept * 0.2;

    let total_work = gpu_bytes + ram_bytes + ssd_bytes;
    let gpu_work_share = if total_work > 0 {
        gpu_bytes as f64 / total_work as f64
    } else {
        0.0
    };

    Placement {
        mode,
        gpu_bytes,
        ram_bytes,
        ssd_bytes,
        ram_reserved: reserve + input.kv_bytes,
        gpu_work_share,
        cpu_work_share: 1.0 - gpu_work_share,
        est_tok_s_dense: if t_dense > 0.0 { 1.0 / t_dense } else { 0.0 },
        est_tok_s_tile: if t_tile > 0.0 { 1.0 / t_tile } else { 0.0 },
        notes,
    }
}

fn secs(bytes: u64, gbs: f64) -> f64 {
    if bytes == 0 || gbs <= 0.0 {
        0.0
    } else {
        bytes as f64 / (gbs * 1e9)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn base() -> PlanInput {
        PlanInput {
            model_bytes: 5 * GIB,
            kv_bytes: 1 * GIB,
            ffn_fraction: 0.7,
            ram_available: 16 * GIB,
            vram_free: 0,
            gpu_bandwidth_gbs: 300.0,
            ram_bandwidth_gbs: 40.0,
            ssd_bandwidth_gbs: 5.0,
        }
    }

    #[test]
    fn fits_in_ram() {
        let p = plan(&base(), 0.7);
        assert_eq!(p.mode, Mode::FullRam);
        assert_eq!(p.ram_bytes, 5 * GIB);
        assert_eq!(p.ssd_bytes, 0);
    }

    #[test]
    fn unified_gpu_cpu_split() {
        let mut input = base();
        input.vram_free = 4 * GIB; // usable ~3.68 GiB of 5 GiB model
        let p = plan(&input, 0.7);
        assert_eq!(p.mode, Mode::UnifiedGpuCpu);
        assert!(p.gpu_bytes > 0 && p.ram_bytes > 0);
        assert_eq!(p.gpu_bytes + p.ram_bytes, 5 * GIB);
        assert!(p.gpu_work_share > 0.5);
    }

    #[test]
    fn bigger_than_ram_streams_from_ssd() {
        let mut input = base();
        input.model_bytes = 40 * GIB;
        input.ram_available = 12 * GIB;
        let p = plan(&input, 0.7);
        assert_eq!(p.mode, Mode::RamSsdStream);
        assert!(p.ssd_bytes > 0);
        // Never plan to use all available RAM: headroom is kept.
        assert!(p.ram_bytes + p.ram_reserved <= input.ram_available);
    }

    #[test]
    fn tile_skip_speeds_up_estimate() {
        let p = plan(&base(), 0.7);
        assert!(p.est_tok_s_tile > p.est_tok_s_dense * 1.8);
    }
}
