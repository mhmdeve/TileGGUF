//! Real GGUF -> TileGGUF (.ggt) converter + oracle measurement.
//!
//! v1 converts the FFN tensors of every layer (gate/up/down) into
//! neuron tiles: dequantize -> order neurons by static importance
//! (down-column norm x gate/up row norms, hottest first) -> requantize
//! to uniform Q4_0 tiles (gate|up|down contiguous per tile).
//! Non-FFN tensors stay in the source GGUF for now (sidecar format);
//! the manifest records exactly what was converted and the requant
//! error paid for the uniform tile format.
//!
//! The oracle runner then measures, on real weights, the question the
//! whole project depends on: how much FFN error does skipping cold
//! tiles cost, with static hot selection vs oracle (true-activation)
//! selection?

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::dequant::{dequantize, quantize_q4_0};
use crate::gguf::{self, TensorInfo};

#[derive(Debug, Clone)]
pub struct LayerDir {
    pub layer: u32,
    pub tiles: u32,
    pub offset: u64,
    pub tile_bytes: u32,
}

#[derive(Debug, Clone)]
pub struct GgtFile {
    pub version: u32,
    pub hidden: usize,
    pub intermediate: usize,
    pub tile_neurons: usize,
    pub manifest: String,
    pub layers: Vec<LayerDir>,
    pub path: std::path::PathBuf,
}

#[derive(Debug)]
pub struct ConvertReport {
    pub layers: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub tiles_per_layer: usize,
    pub source_ffn_bytes: u64,
    pub ggt_bytes: u64,
    pub requant_rel_error: f64,
    pub sorted_by_importance: bool,
}

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn read_tensor(path: &Path, data_start: u64, t: &TensorInfo) -> io::Result<Vec<u8>> {
    let bytes = t
        .bytes()
        .ok_or_else(|| invalid(format!("unknown size for tensor {}", t.name)))?;
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(data_start + t.offset))?;
    let mut buf = vec![0u8; bytes as usize];
    f.read_exact(&mut buf)?;
    Ok(buf)
}

/// Read gate/up/down in parallel (separate file handles, IO threads) —
/// serial reads waste the SSD queue depth.
fn read_ffn_parallel(
    path: &Path,
    data_start: u64,
    gate: &TensorInfo,
    up: &TensorInfo,
    down: &TensorInfo,
) -> io::Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    std::thread::scope(|scope| {
        let g = scope.spawn(|| read_tensor(path, data_start, gate));
        let u = scope.spawn(|| read_tensor(path, data_start, up));
        let d = scope.spawn(|| read_tensor(path, data_start, down));
        Ok((g.join().unwrap()?, u.join().unwrap()?, d.join().unwrap()?))
    })
}

/// `progress(layers_done, layers_total)` is called at start and after
/// every converted layer so CLI/GUI can show a live progress bar
/// instead of a silent wait.
pub fn convert(
    gguf_path: &Path,
    out_path: &Path,
    tile_neurons: usize,
    sort_importance: bool,
    version: u32,
    progress: &mut dyn FnMut(usize, usize),
) -> io::Result<ConvertReport> {
    let g = gguf::parse(gguf_path)?;
    // Discover FFN layers.
    let mut layer_ids: Vec<u32> = Vec::new();
    for t in &g.tensors {
        if let Some(rest) = t.name.strip_prefix("blk.") {
            if let Some((id, _)) = rest.split_once('.') {
                if let Ok(id) = id.parse::<u32>() {
                    if t.name.ends_with("ffn_gate.weight") && !layer_ids.contains(&id) {
                        layer_ids.push(id);
                    }
                }
            }
        }
    }
    layer_ids.sort_unstable();
    if layer_ids.is_empty() {
        return Err(invalid("no blk.*.ffn_gate.weight tensors found".into()));
    }
    let find = |name: &str| -> io::Result<&TensorInfo> {
        g.tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| invalid(format!("missing tensor {name}")))
    };

    let first_gate = find(&format!("blk.{}.ffn_gate.weight", layer_ids[0]))?;
    if first_gate.dims.len() != 2 {
        return Err(invalid("ffn_gate is not 2D".into()));
    }
    let hidden = first_gate.dims[0] as usize;
    let intermediate = first_gate.dims[1] as usize;
    if hidden % 32 != 0 {
        return Err(invalid(format!(
            "hidden {hidden} not multiple of 32 (Q4_0 tile rows)"
        )));
    }
    if tile_neurons % 32 != 0 {
        return Err(invalid(format!(
            "tile neurons {tile_neurons} not multiple of 32 (v2 transposed down blocks)"
        )));
    }
    let tiles_per_layer = intermediate.div_ceil(tile_neurons);
    let padded_intermediate = tiles_per_layer * tile_neurons;
    let row_bytes = hidden / 32 * 18;
    let q3_row_bytes = hidden / 256 * 110;
    if version == 4 && hidden % 256 != 0 {
        return Err(invalid("v4 Q3_K tiles need hidden multiple of 256".into()));
    }
    let tile_bytes = if version == 4 {
        // gate/up Q3_K slots + transposed Q4 down section
        // [hidden][tile_neurons], same down layout as v2.
        tile_neurons * 2 * q3_row_bytes + hidden * (tile_neurons / 32 * 18)
    } else {
        tile_neurons * row_bytes * 3
    };

    let mut layer_blobs: Vec<Vec<u8>> = Vec::new();
    let mut source_ffn_bytes = 0u64;
    let mut err_num = 0f64;
    let mut err_den = 0f64;
    let mut layer_meta: Vec<String> = Vec::new();

    progress(0, layer_ids.len());
    for (layer_idx, &layer) in layer_ids.iter().enumerate() {
        let gate_t = find(&format!("blk.{layer}.ffn_gate.weight"))?;
        let up_t = find(&format!("blk.{layer}.ffn_up.weight"))?;
        let down_t = find(&format!("blk.{layer}.ffn_down.weight"))?;
        if gate_t.dims != [hidden as u64, intermediate as u64]
            || up_t.dims != gate_t.dims
            || down_t.dims != [intermediate as u64, hidden as u64]
        {
            return Err(invalid(format!(
                "layer {layer} FFN shapes inconsistent: gate {:?} up {:?} down {:?}",
                gate_t.dims, up_t.dims, down_t.dims
            )));
        }
        source_ffn_bytes +=
            gate_t.bytes().unwrap_or(0) + up_t.bytes().unwrap_or(0) + down_t.bytes().unwrap_or(0);

        let (gate_raw, up_raw, down_raw) =
            read_ffn_parallel(gguf_path, g.data_start, gate_t, up_t, down_t)?;
        let elems = hidden * intermediate;
        let gate = dequantize(gate_t.ggml_type, &gate_raw, elems).ok_or_else(|| {
            invalid(format!(
                "unsupported gate type {} ({})",
                gate_t.ggml_type,
                gate_t.type_name()
            ))
        })?;
        let up = dequantize(up_t.ggml_type, &up_raw, elems).ok_or_else(|| {
            invalid(format!(
                "unsupported up type {} ({})",
                up_t.ggml_type,
                up_t.type_name()
            ))
        })?;
        // down is [intermediate, hidden] in ggml dims: row = output,
        // contiguous over intermediate. Neuron i column is strided.
        let down = dequantize(down_t.ggml_type, &down_raw, elems).ok_or_else(|| {
            invalid(format!(
                "unsupported down type {} ({})",
                down_t.ggml_type,
                down_t.type_name()
            ))
        })?;

        // Static importance per neuron.
        let mut order: Vec<usize> = (0..intermediate).collect();
        if sort_importance {
            let mut importance = vec![0f32; intermediate];
            for i in 0..intermediate {
                let gate_norm: f32 = gate[i * hidden..(i + 1) * hidden]
                    .iter()
                    .map(|v| v * v)
                    .sum::<f32>()
                    .sqrt();
                let up_norm: f32 = up[i * hidden..(i + 1) * hidden]
                    .iter()
                    .map(|v| v * v)
                    .sum::<f32>()
                    .sqrt();
                let mut down_sq = 0f32;
                for h in 0..hidden {
                    let v = down[h * intermediate + i];
                    down_sq += v * v;
                }
                importance[i] = down_sq.sqrt() * (gate_norm + up_norm) * 0.5;
            }
            order.sort_by(|&a, &b| {
                importance[b]
                    .partial_cmp(&importance[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }

        // Build tiles: gate rows, up rows, down columns (transposed),
        // all neuron-major, requantized Q4_0.
        let mut blob = vec![0u8; tiles_per_layer * tile_bytes];
        let mut values = vec![0f32; hidden];
        for (pos, &neuron) in order.iter().enumerate() {
            let tile = pos / tile_neurons;
            let slot = pos % tile_neurons;
            let tile_base = tile * tile_bytes;
            if version == 4 {
                // gate/up copied raw Q3_K (no requant), down Q4_0 below
                if gate_t.ggml_type != 11 || up_t.ggml_type != 11 {
                    return Err(invalid("v4 needs Q3_K gate/up source tensors".into()));
                }
                let slot_bytes = 2 * q3_row_bytes;
                let dst = tile_base + slot * slot_bytes;
                blob[dst..dst+q3_row_bytes].copy_from_slice(&gate_raw[neuron*q3_row_bytes..(neuron+1)*q3_row_bytes]);
                blob[dst+q3_row_bytes..dst+2*q3_row_bytes].copy_from_slice(&up_raw[neuron*q3_row_bytes..(neuron+1)*q3_row_bytes]);
                continue;
            }
            // gate + up sections
            for (section, matrix) in [(0usize, &gate), (1usize, &up)] {
                let row = &matrix[neuron * hidden..(neuron + 1) * hidden];
                // v3 interleaved triplets: gate/up/down rows of one
                // neuron contiguous, one sequential stream per thread.
                let start = if version == 3 {
                    tile_base + slot * 3 * row_bytes + section * row_bytes
                } else {
                    tile_base + section * tile_neurons * row_bytes + slot * row_bytes
                };
                requant_row(
                    row,
                    &mut blob[start..start + row_bytes],
                    &mut err_num,
                    &mut err_den,
                );
            }
        }
        if version == 2 || version == 4 {
            // v2/v4 down section transposed: per tile, hidden rows each
            // holding tile_neurons values, so runtime down is also an
            // int8 dot product (out[h] = dot(a_tile, down_row)) instead
            // of f32 axpy scatter.
            let down_row_bytes = tile_neurons / 32 * 18;
            let mut down_values = vec![0f32; tile_neurons];
            for tile in 0..tiles_per_layer {
                for h in 0..hidden {
                    for slot in 0..tile_neurons {
                        let pos = tile * tile_neurons + slot;
                        down_values[slot] = if pos < intermediate {
                            down[h * intermediate + order[pos]]
                        } else {
                            0.0
                        };
                    }
                    let down_base = if version == 4 {
                        tile_neurons * 2 * q3_row_bytes
                    } else {
                        2 * tile_neurons * row_bytes
                    };
                    let start = tile * tile_bytes + down_base + h * down_row_bytes;
                    requant_row(
                        &down_values,
                        &mut blob[start..start + down_row_bytes],
                        &mut err_num,
                        &mut err_den,
                    );
                }
            }
        } else {
            // v1 down section neuron-major (default; measured faster
            // than v2 short-dot down on VM and Hamza-class CPUs).
            for (pos, &neuron) in order.iter().enumerate() {
                let tile = pos / tile_neurons;
                let slot = pos % tile_neurons;
                for h in 0..hidden {
                    values[h] = down[h * intermediate + neuron];
                }
                let start = if version == 4 {
                    tile * tile_bytes + slot * (2 * q3_row_bytes + row_bytes) + 2 * q3_row_bytes
                } else if version == 3 {
                    tile * tile_bytes + slot * 3 * row_bytes + 2 * row_bytes
                } else {
                    tile * tile_bytes + 2 * tile_neurons * row_bytes + slot * row_bytes
                };
                requant_row(
                    &values,
                    &mut blob[start..start + row_bytes],
                    &mut err_num,
                    &mut err_den,
                );
            }
        }
        let _ = padded_intermediate;
        layer_meta.push(format!(
            "{{\"layer\":{layer},\"gate\":\"{}\",\"up\":\"{}\",\"down\":\"{}\"}}",
            gate_t.type_name(),
            up_t.type_name(),
            down_t.type_name()
        ));
        layer_blobs.push(blob);
        progress(layer_idx + 1, layer_ids.len());
    }

    let manifest = format!(
        "{{\"format\":\"tilegguf\",\"version\":{version},\"down_layout\":\"{}\",\"source_name\":\"{}\",\"architecture\":\"{}\",\"hidden\":{hidden},\"intermediate\":{intermediate},\"tile_neurons\":{tile_neurons},\"sorted_by_importance\":{sort_importance},\"tile_quant\":\"Q4_0\",\"layers\":[{}]}}",
        if version == 2 { "transposed" } else if version == 3 { "interleaved-triplets" } else { "neuron-major" },
        g.meta("general.name").unwrap_or("").replace('"', "'"),
        g.meta("general.architecture").unwrap_or(""),
        layer_meta.join(",")
    );

    // Header + manifest + directory + tile data.
    let header_len = 4 + 4 * 6 + manifest.len(); // magic + 5 fields + manifest_len
    let dir_len = layer_ids.len() * (4 + 4 + 8 + 4 + 4);
    let data_offset = (header_len + dir_len) as u64;
    let mut out = File::create(out_path)?;
    out.write_all(b"TGGT")?;
    for v in [
        version,
        hidden as u32,
        intermediate as u32,
        tile_neurons as u32,
        layer_ids.len() as u32,
    ] {
        out.write_all(&v.to_le_bytes())?;
    }
    out.write_all(&(manifest.len() as u32).to_le_bytes())?;
    out.write_all(manifest.as_bytes())?;
    for (i, &layer) in layer_ids.iter().enumerate() {
        out.write_all(&layer.to_le_bytes())?;
        out.write_all(&(tiles_per_layer as u32).to_le_bytes())?;
        out.write_all(&(data_offset + (i * tiles_per_layer * tile_bytes) as u64).to_le_bytes())?;
        out.write_all(&(tile_bytes as u32).to_le_bytes())?;
        out.write_all(&0u32.to_le_bytes())?;
    }
    for blob in &layer_blobs {
        out.write_all(blob)?;
    }
    let ggt_bytes = out.metadata()?.len();

    Ok(ConvertReport {
        layers: layer_ids.len(),
        hidden,
        intermediate,
        tiles_per_layer,
        source_ffn_bytes,
        ggt_bytes,
        requant_rel_error: if err_den > 0.0 {
            (err_num / err_den).sqrt()
        } else {
            0.0
        },
        sorted_by_importance: sort_importance,
    })
}

fn requant_row(row: &[f32], out: &mut [u8], err_num: &mut f64, err_den: &mut f64) {
    for (b, chunk) in row.chunks_exact(32).enumerate() {
        quantize_q4_0(chunk, &mut out[b * 18..b * 18 + 18]);
    }
    // Measure requant error against the original dequantized row.
    let back = dequantize(2, out, row.len()).unwrap_or_default();
    for (a, b) in row.iter().zip(&back) {
        *err_num += (*a as f64 - *b as f64).powi(2);
        *err_den += (*a as f64).powi(2);
    }
}

pub fn open_ggt(path: &Path) -> io::Result<GgtFile> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)?;
    if &magic != b"TGGT" {
        return Err(invalid("not a .ggt file (bad magic)".into()));
    }
    let read_u32 = |f: &mut File| -> io::Result<u32> {
        let mut b = [0u8; 4];
        f.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    };
    let version = read_u32(&mut f)?;
    if !(1..=4).contains(&version) {
        return Err(invalid(format!("unsupported .ggt version {version}")));
    }
    let hidden = read_u32(&mut f)? as usize;
    let intermediate = read_u32(&mut f)? as usize;
    let tile_neurons = read_u32(&mut f)? as usize;
    let layer_count = read_u32(&mut f)? as usize;
    let manifest_len = read_u32(&mut f)? as usize;
    let mut manifest_raw = vec![0u8; manifest_len];
    f.read_exact(&mut manifest_raw)?;
    let manifest = String::from_utf8_lossy(&manifest_raw).into_owned();
    let mut layers = Vec::with_capacity(layer_count);
    for _ in 0..layer_count {
        let layer = read_u32(&mut f)?;
        let tiles = read_u32(&mut f)?;
        let mut b = [0u8; 8];
        f.read_exact(&mut b)?;
        let offset = u64::from_le_bytes(b);
        let tile_bytes = read_u32(&mut f)?;
        let _reserved = read_u32(&mut f)?;
        layers.push(LayerDir {
            layer,
            tiles,
            offset,
            tile_bytes,
        });
    }
    Ok(GgtFile {
        version,
        hidden,
        intermediate,
        tile_neurons,
        manifest,
        layers,
        path: path.to_path_buf(),
    })
}

/// Dequantized FFN of one layer, neuron-major (tile order).
pub struct LayerFfn {
    pub gate: Vec<f32>, // [padded_intermediate][hidden]
    pub up: Vec<f32>,
    pub down: Vec<f32>, // [padded_intermediate][hidden]
    pub padded_intermediate: usize,
}

pub fn load_layer(ggt: &GgtFile, layer: u32) -> io::Result<LayerFfn> {
    let dir = ggt
        .layers
        .iter()
        .find(|l| l.layer == layer)
        .ok_or_else(|| invalid(format!("layer {layer} not in .ggt")))?;
    let mut f = File::open(&ggt.path)?;
    f.seek(SeekFrom::Start(dir.offset))?;
    let mut raw = vec![0u8; dir.tiles as usize * dir.tile_bytes as usize];
    f.read_exact(&mut raw)?;

    let padded = dir.tiles as usize * ggt.tile_neurons;
    let row_bytes = ggt.hidden / 32 * 18;
    let section = ggt.tile_neurons * row_bytes;
    let mut matrices = [
        vec![0f32; padded * ggt.hidden],
        vec![0f32; padded * ggt.hidden],
        vec![0f32; padded * ggt.hidden],
    ];
    for t in 0..dir.tiles as usize {
        for section_idx in 0..2 {
            for slot in 0..ggt.tile_neurons {
                let start = if ggt.version == 3 {
                    t * dir.tile_bytes as usize + slot * 3 * row_bytes + section_idx * row_bytes
                } else {
                    t * dir.tile_bytes as usize + section_idx * section + slot * row_bytes
                };
                let row =
                    dequantize(2, &raw[start..start + row_bytes], ggt.hidden).unwrap_or_default();
                let neuron = t * ggt.tile_neurons + slot;
                matrices[section_idx][neuron * ggt.hidden..(neuron + 1) * ggt.hidden]
                    .copy_from_slice(&row);
            }
        }
    }
    if ggt.version == 1 || ggt.version == 3 {
        for t in 0..dir.tiles as usize {
            for slot in 0..ggt.tile_neurons {
                let start = if ggt.version == 3 {
                    t * dir.tile_bytes as usize + slot * 3 * row_bytes + 2 * row_bytes
                } else {
                    t * dir.tile_bytes as usize + 2 * section + slot * row_bytes
                };
                let row =
                    dequantize(2, &raw[start..start + row_bytes], ggt.hidden).unwrap_or_default();
                let neuron = t * ggt.tile_neurons + slot;
                matrices[2][neuron * ggt.hidden..(neuron + 1) * ggt.hidden].copy_from_slice(&row);
            }
        }
    } else {
        // v2 transposed down: hidden rows of tile_neurons values.
        let down_row_bytes = ggt.tile_neurons / 32 * 18;
        for t in 0..dir.tiles as usize {
            for h in 0..ggt.hidden {
                let start = t * dir.tile_bytes as usize + 2 * section + h * down_row_bytes;
                let row = dequantize(2, &raw[start..start + down_row_bytes], ggt.tile_neurons)
                    .unwrap_or_default();
                for slot in 0..ggt.tile_neurons {
                    let neuron = t * ggt.tile_neurons + slot;
                    matrices[2][neuron * ggt.hidden + h] = row[slot];
                }
            }
        }
    }
    let [gate, up, down] = matrices;
    Ok(LayerFfn {
        gate,
        up,
        down,
        padded_intermediate: padded,
    })
}

#[derive(Debug, Clone)]
pub struct OracleRow {
    pub keep_fraction: f64,
    pub static_rel_error: f64,
    pub oracle_rel_error: f64,
    pub bytes_ratio: f64,
}

#[derive(Debug)]
pub struct OracleReport {
    pub layer: u32,
    pub inputs: usize,
    pub rows: Vec<OracleRow>,
    /// Mean fraction of neurons whose |activation| is below 1% of the
    /// mean |activation| — a sparsity indicator on real weights.
    pub near_zero_fraction: f64,
}

pub fn gaussian_inputs(hidden: usize, count: usize) -> Vec<Vec<f32>> {
    let mut state = 0x2545f4914f6cdd1du64;
    let mut next_normal = move || {
        let mut sum = 0f32;
        for _ in 0..6 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            sum += (state >> 40) as f32 / (1u64 << 24) as f32;
        }
        sum - 3.0
    };
    (0..count)
        .map(|_| (0..hidden).map(|_| next_normal()).collect())
        .collect()
}

/// Realistic FFN inputs from the model's own token embeddings, passed
/// through the layer's RMSNorm (ffn_norm) exactly as the network does.
/// Gaussian inputs activate every neuron uniformly and hide the true
/// sparsity structure; embedding inputs lie on the model's manifold.
pub fn embedding_inputs(
    gguf_path: &Path,
    layer: u32,
    count: usize,
    hidden: usize,
) -> io::Result<Vec<Vec<f32>>> {
    let g = gguf::parse(gguf_path)?;
    let embd = g
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .ok_or_else(|| invalid("no token_embd.weight".into()))?;
    if embd.dims.len() != 2 || embd.dims[0] as usize != hidden {
        return Err(invalid(format!(
            "token_embd dims {:?} do not match hidden {hidden}",
            embd.dims
        )));
    }
    let vocab = embd.dims[1] as usize;
    let total_bytes = embd
        .bytes()
        .ok_or_else(|| invalid("embd size unknown".into()))?;
    let row_bytes = (total_bytes as usize) / vocab;
    let norm_name = format!("blk.{layer}.ffn_norm.weight");
    let norm_t = g
        .tensors
        .iter()
        .find(|t| t.name == norm_name)
        .ok_or_else(|| invalid(format!("missing {norm_name}")))?;
    let norm_raw = read_tensor(gguf_path, g.data_start, norm_t)?;
    let norm_w = dequantize(norm_t.ggml_type, &norm_raw, hidden)
        .ok_or_else(|| invalid("unsupported ffn_norm type".into()))?;

    let mut f = File::open(gguf_path)?;
    let mut inputs = Vec::with_capacity(count);
    for i in 0..count {
        let row = (i * 7919 + 104729) % vocab;
        f.seek(SeekFrom::Start(
            g.data_start + embd.offset + (row * row_bytes) as u64,
        ))?;
        let mut raw = vec![0u8; row_bytes];
        f.read_exact(&mut raw)?;
        let x = dequantize(embd.ggml_type, &raw, hidden)
            .ok_or_else(|| invalid(format!("unsupported embedding type {}", embd.type_name())))?;
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / hidden as f32 + 1e-6).sqrt();
        inputs.push(x.iter().zip(&norm_w).map(|(v, w)| v / rms * w).collect());
    }
    Ok(inputs)
}

/// Measure tile-skip error on real FFN weights. Static = hottest
/// tiles by converted order; oracle = tiles ranked by true per-token
/// contribution |a_i| * ||down_i||.
pub fn oracle(
    ggt: &GgtFile,
    layer: u32,
    input_vectors: &[Vec<f32>],
    keeps: &[f64],
) -> io::Result<OracleReport> {
    let inputs = input_vectors.len();
    let ffn = load_layer(ggt, layer)?;
    let hidden = ggt.hidden;
    let padded = ffn.padded_intermediate;
    let tiles = padded / ggt.tile_neurons;

    let down_norms: Vec<f32> = (0..padded)
        .map(|i| {
            ffn.down[i * hidden..(i + 1) * hidden]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                .sqrt()
        })
        .collect();

    let mut static_err = vec![0f64; keeps.len()];
    let mut oracle_err = vec![0f64; keeps.len()];
    let mut near_zero_total = 0f64;

    for x in input_vectors {
        // Activations for every neuron.
        let mut a = vec![0f32; padded];
        for i in 0..padded {
            let g: f32 = ffn.gate[i * hidden..(i + 1) * hidden]
                .iter()
                .zip(x)
                .map(|(w, v)| w * v)
                .sum();
            let u: f32 = ffn.up[i * hidden..(i + 1) * hidden]
                .iter()
                .zip(x)
                .map(|(w, v)| w * v)
                .sum();
            a[i] = g / (1.0 + (-g).exp()) * u;
        }
        let mean_abs = a.iter().map(|v| v.abs()).sum::<f32>() / padded as f32;
        near_zero_total +=
            a.iter().filter(|v| v.abs() < 0.01 * mean_abs).count() as f64 / padded as f64;

        let dense = apply_down(&ffn, &a, hidden, None);
        // Oracle tile scores.
        let mut tile_scores: Vec<(usize, f32)> = (0..tiles)
            .map(|t| {
                let score: f32 = (0..ggt.tile_neurons)
                    .map(|s| {
                        let i = t * ggt.tile_neurons + s;
                        a[i].abs() * down_norms[i]
                    })
                    .sum();
                (t, score)
            })
            .collect();
        tile_scores.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));

        for (ki, &keep) in keeps.iter().enumerate() {
            let keep_tiles = ((tiles as f64 * keep).round() as usize).clamp(1, tiles);
            let static_set: Vec<bool> = (0..tiles).map(|t| t < keep_tiles).collect();
            let mut oracle_set = vec![false; tiles];
            for &(t, _) in tile_scores.iter().take(keep_tiles) {
                oracle_set[t] = true;
            }
            static_err[ki] += rel_error(
                &apply_down(&ffn, &a, hidden, Some((&static_set, ggt.tile_neurons))),
                &dense,
            );
            oracle_err[ki] += rel_error(
                &apply_down(&ffn, &a, hidden, Some((&oracle_set, ggt.tile_neurons))),
                &dense,
            );
        }
    }

    Ok(OracleReport {
        layer,
        inputs,
        rows: keeps
            .iter()
            .enumerate()
            .map(|(i, &keep)| OracleRow {
                keep_fraction: keep,
                static_rel_error: static_err[i] / inputs as f64,
                oracle_rel_error: oracle_err[i] / inputs as f64,
                bytes_ratio: keep,
            })
            .collect(),
        near_zero_fraction: near_zero_total / inputs as f64,
    })
}

fn apply_down(
    ffn: &LayerFfn,
    a: &[f32],
    hidden: usize,
    tile_set: Option<(&[bool], usize)>,
) -> Vec<f32> {
    let mut out = vec![0f32; hidden];
    for (i, &act) in a.iter().enumerate() {
        if act == 0.0 {
            continue;
        }
        if let Some((set, tile_neurons)) = tile_set {
            if !set[i / tile_neurons] {
                continue;
            }
        }
        let row = &ffn.down[i * hidden..(i + 1) * hidden];
        for h in 0..hidden {
            out[h] += act * row[h];
        }
    }
    out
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a tiny synthetic GGUF with one F32 FFN layer.
    fn synthetic_gguf(path: &Path) {
        let hidden = 64usize;
        let intermediate = 128usize;
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&3u64.to_le_bytes()); // tensors
        b.extend_from_slice(&1u64.to_le_bytes()); // kv
        let key = b"general.architecture";
        b.extend_from_slice(&(key.len() as u64).to_le_bytes());
        b.extend_from_slice(key);
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&5u64.to_le_bytes());
        b.extend_from_slice(b"llama");
        let tensors = [
            (
                "blk.0.ffn_gate.weight",
                [hidden as u64, intermediate as u64],
            ),
            ("blk.0.ffn_up.weight", [hidden as u64, intermediate as u64]),
            (
                "blk.0.ffn_down.weight",
                [intermediate as u64, hidden as u64],
            ),
        ];
        let tensor_bytes = (hidden * intermediate * 4) as u64;
        for (i, (name, dims)) in tensors.iter().enumerate() {
            b.extend_from_slice(&(name.len() as u64).to_le_bytes());
            b.extend_from_slice(name.as_bytes());
            b.extend_from_slice(&2u32.to_le_bytes());
            b.extend_from_slice(&dims[0].to_le_bytes());
            b.extend_from_slice(&dims[1].to_le_bytes());
            b.extend_from_slice(&0u32.to_le_bytes()); // F32
            b.extend_from_slice(&(i as u64 * tensor_bytes).to_le_bytes());
        }
        while b.len() % 32 != 0 {
            b.push(0);
        }
        // Deterministic pseudo-random weights, importance decaying by neuron.
        let mut state = 42u64;
        let mut rand = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        };
        for t in 0..3 {
            for idx in 0..hidden * intermediate {
                let neuron = if t < 2 {
                    idx / hidden
                } else {
                    idx % intermediate
                };
                let scale = 0.1 / (1.0 + neuron as f32 * 0.05);
                b.extend_from_slice(&(rand() * scale).to_le_bytes());
            }
        }
        std::fs::write(path, b).unwrap();
    }

    #[test]
    fn q8_dot_close_to_f32_dot() {
        let hidden = 256;
        let mut row = vec![0u8; hidden / 32 * 18];
        let mut state = 0x87654321u32;
        for b in row.iter_mut() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (state >> 24) as u8;
        }
        for block in row.chunks_exact_mut(18) {
            block[0..2].copy_from_slice(&crate::dequant::f32_to_f16(0.05).to_le_bytes());
        }
        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
            .collect();
        let exact = q4_dot_scalar(&row, &x);
        let q8 = q4_dot_q8(&row, &Q8Input::quantize(&x));
        assert!(
            (exact - q8).abs() < 0.02 * exact.abs().max(1.0),
            "exact {exact} q8 {q8}"
        );
    }

    #[test]
    fn q4_kernel_matches_scalar() {
        // Random-ish Q4_0 row (hidden 128) + input; SIMD path must
        // agree with scalar dot and axpy.
        let hidden = 128;
        let mut row = vec![0u8; hidden / 32 * 18];
        let mut state = 0x12345678u32;
        for b in row.iter_mut() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (state >> 24) as u8;
        }
        for block in row.chunks_exact_mut(18) {
            block[0..2].copy_from_slice(&crate::dequant::f32_to_f16(0.05).to_le_bytes());
        }
        let x: Vec<f32> = (0..hidden).map(|i| (i as f32 - 64.0) / 32.0).collect();
        let fast = q4_dot(&row, &x);
        let slow = q4_dot_scalar(&row, &x);
        assert!((fast - slow).abs() < 1e-3, "dot {fast} vs {slow}");
        let mut out = vec![0f32; hidden];
        q4_axpy(&row, 2.0, &mut out);
        let deq = crate::dequant::dequantize(2, &row, hidden).unwrap();
        for h in 0..hidden {
            assert!((out[h] - 2.0 * deq[h]).abs() < 1e-4, "axpy[{h}]");
        }
    }

    #[test]
    fn convert_and_oracle_synthetic() {
        let dir = std::env::temp_dir().join(format!("tilegguf-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let gguf_path = dir.join("tiny.gguf");
        let ggt_path = dir.join("tiny.ggt");
        synthetic_gguf(&gguf_path);
        let report = convert(&gguf_path, &ggt_path, 64, true, 1, &mut |_, _| {}).unwrap();
        assert_eq!(report.layers, 1);
        assert_eq!(report.hidden, 64);
        assert_eq!(report.intermediate, 128);
        assert_eq!(report.tiles_per_layer, 2);
        assert!(report.requant_rel_error < 0.2);

        let ggt = open_ggt(&ggt_path).unwrap();
        assert_eq!(ggt.layers.len(), 1);
        let oracle = oracle(&ggt, 0, &gaussian_inputs(64, 8), &[0.5, 1.0]).unwrap();
        // Keeping everything must be exact against the converted tiles.
        assert!(
            oracle.rows[1].static_rel_error < 1e-6,
            "static keep-all err {}",
            oracle.rows[1].static_rel_error
        );
        assert!(oracle.rows[1].oracle_rel_error < 1e-6);
        // Oracle selection never worse than static at same keep.
        assert!(oracle.rows[0].oracle_rel_error <= oracle.rows[0].static_rel_error + 1e-9);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v2_ffn_matches_brute_force() {
        // v2 engine path (ffn_tiles_single) vs brute force over the
        // dequantized matrices from load_layer. Catches transposed
        // down layout mismatches that oracle keep-100% cannot.
        let dir = std::env::temp_dir().join(format!("tilegguf-test-v2ffn-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let gguf_path = dir.join("tiny.gguf");
        synthetic_gguf(&gguf_path);
        for tile in [64usize, 128] {
            let ggt_path = dir.join(format!("tiny-v2-{tile}.ggt"));
            convert(&gguf_path, &ggt_path, tile, true, 2, &mut |_, _| {}).unwrap();
            let ggt = open_ggt(&ggt_path).unwrap();
            let layer = load_layer(&ggt, 0).unwrap();
            let hidden = ggt.hidden;
            let x: Vec<f32> = (0..hidden).map(|i| ((i % 17) as f32 - 8.0) / 8.0).collect();
            let raw = {
                use std::io::{Read, Seek, SeekFrom};
                let mut f = std::fs::File::open(&ggt_path).unwrap();
                f.seek(SeekFrom::Start(ggt.layers[0].offset)).unwrap();
                let mut raw =
                    vec![0u8; ggt.layers[0].tiles as usize * ggt.layers[0].tile_bytes as usize];
                f.read_exact(&mut raw).unwrap();
                raw
            };
            let got = ffn_tiles_single(
                &raw,
                &x,
                hidden,
                ggt.tile_neurons,
                ggt.layers[0].tiles as usize,
                2,
                2,
            );
            let mut want = vec![0f32; hidden];
            for n in 0..layer.padded_intermediate {
                let g: f32 = layer.gate[n * hidden..(n + 1) * hidden]
                    .iter()
                    .zip(&x)
                    .map(|(a, b)| a * b)
                    .sum();
                let u: f32 = layer.up[n * hidden..(n + 1) * hidden]
                    .iter()
                    .zip(&x)
                    .map(|(a, b)| a * b)
                    .sum();
                let a = g / (1.0 + (-g).exp()) * u;
                for h in 0..hidden {
                    want[h] += a * layer.down[n * hidden + h];
                }
            }
            let num: f32 = got.iter().zip(&want).map(|(a, b)| (a - b) * (a - b)).sum();
            let den: f32 = want.iter().map(|v| v * v).sum();
            assert!(
                den > 0.0 && (num / den).sqrt() < 0.05,
                "tile {tile} rel err {}",
                (num / den).sqrt()
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v3_triplets_match_v1_matrices() {
        // Regression: v3 down rows must land in the triplet slots,
        // not the v2 transposed section (engine generation caught
        // this; oracle keep-100% is self-referential and did not).
        let dir = std::env::temp_dir().join(format!("tilegguf-test-v3-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let gguf_path = dir.join("tiny.gguf");
        synthetic_gguf(&gguf_path);
        let v1_path = dir.join("tiny-v1.ggt");
        let v3_path = dir.join("tiny-v3.ggt");
        convert(&gguf_path, &v1_path, 64, true, 1, &mut |_, _| {}).unwrap();
        convert(&gguf_path, &v3_path, 64, true, 3, &mut |_, _| {}).unwrap();
        let a = load_layer(&open_ggt(&v1_path).unwrap(), 0).unwrap();
        let b = load_layer(&open_ggt(&v3_path).unwrap(), 0).unwrap();
        for (name, x, y) in [
            ("gate", &a.gate, &b.gate),
            ("up", &a.up, &b.up),
            ("down", &a.down, &b.down),
        ] {
            let max_diff = x.iter().zip(y).fold(0f32, |m, (u, v)| m.max((u - v).abs()));
            assert!(max_diff < 1e-6, "{name} max diff {max_diff}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn q3k_q8_dot_matches_scalar() {
        // Deterministic pseudo-random Q3_K row (4 blocks) + input.
        let mut row = vec![0u8; 4 * 110];
        let mut state = 0x12345678u32;
        for byte in row.iter_mut() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *byte = (state >> 24) as u8;
        }
        for b in 0..4 {
            // d = 0.01 in f16-ish range: use 1.0 scaled down via bits
            row[b * 110 + 108] = 0x00;
            row[b * 110 + 109] = 0x2c; // f16 ~0.0009765625*16=0.015625
        }
        let x: Vec<f32> = (0..1024)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
            .collect();
        let exact = q3k_dot(&row, &x);
        let fast = q3k_dot_q8(&row, &Q8Input::quantize(&x));
        let rel = (exact - fast).abs() / exact.abs().max(1e-6);
        assert!(rel < 0.02, "exact {exact} fast {fast} rel {rel}");
    }

    #[test]
    #[ignore]
    fn bench_q3k_vs_q4_dot() {
        let hidden = 3584usize;
        let rows = 18944usize;
        let mut q3 = vec![0u8; rows * (hidden / 256 * 110)];
        let mut q4 = vec![0u8; rows * (hidden / 32 * 18)];
        let mut state = 0x87654321u32;
        for byte in q3.iter_mut().chain(q4.iter_mut()) {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *byte = (state >> 24) as u8;
        }
        let x: Vec<f32> = (0..hidden).map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0).collect();
        let xq = Q8Input::quantize(&x);
        for (name, f) in [
            ("q3k", &q3k_dot_q8 as &dyn Fn(&[u8], &Q8Input) -> f32),
            ("q4", &q4_dot_q8 as &dyn Fn(&[u8], &Q8Input) -> f32),
        ] {
            let row_bytes = if name == "q3k" { hidden / 256 * 110 } else { hidden / 32 * 18 };
            let started = std::time::Instant::now();
            let mut acc = 0f32;
            for r in 0..rows {
                acc += f(&if name == "q3k" { &q3 } else { &q4 }[r * row_bytes..(r + 1) * row_bytes], &xq);
            }
            eprintln!("{name}: {:.2} ms/layer-matrix acc={acc}", started.elapsed().as_secs_f64() * 1e3);
        }
        let row_bytes = hidden / 256 * 110;
        let started = std::time::Instant::now();
        let mut acc = 0f32;
        for r in (0..rows).step_by(2) {
            let (g, u) = q3k_dot_q8_pair(
                &q3[r * row_bytes..(r + 1) * row_bytes],
                &q3[(r + 1) * row_bytes..(r + 2) * row_bytes],
                &xq,
            );
            acc += g + u;
        }
        eprintln!("q3k-pair: {:.2} ms/2-layer-matrices acc={acc}", started.elapsed().as_secs_f64() * 1e3);
        // Full v4 FFN layer, synthetic raw tiles.
        let tile_neurons = 128usize;
        let tiles = rows.div_ceil(tile_neurons);
        let tile_bytes = tile_neurons * 2 * (hidden / 256 * 110) + hidden * (tile_neurons / 32 * 18);
        let mut raw = vec![0u8; tiles * tile_bytes];
        for byte in raw.iter_mut() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *byte = (state >> 24) as u8;
        }
        for threads in [1usize, 8] {
            let started = std::time::Instant::now();
            let mut acc = 0f32;
            for _ in 0..3 {
                let out = ffn_tiles_range(&raw, &x, hidden, tile_neurons, 0, tiles, threads, 4);
                acc += out[0];
            }
            eprintln!(
                "v4-ffn threads={threads}: {:.2} ms/layer acc={acc}",
                started.elapsed().as_secs_f64() * 1e3 / 3.0
            );
        }
    }
}

#[derive(Debug, Clone)]
pub struct MixedRow {
    pub hot_fraction: f64,
    pub cold_bits: u8,
    pub bytes_ratio: f64,
    pub rel_error: f64,
}

/// Mixed-precision base-plane measurement: hottest tiles stay Q4_0,
/// cold tiles drop to a Q2/Q1 base plane that is always computed
/// (instead of skipped to zero). Compare bytes_ratio/rel_error with
/// the tile-skip table at the same bytes.
pub fn mixed_precision(
    ggt: &GgtFile,
    layer: u32,
    input_vectors: &[Vec<f32>],
    hot_fractions: &[f64],
) -> io::Result<Vec<MixedRow>> {
    use crate::dequant::simulate_base;
    let ffn = load_layer(ggt, layer)?;
    let hidden = ggt.hidden;
    let padded = ffn.padded_intermediate;
    let mut rows = Vec::new();

    let activations = |gate: &[f32], up: &[f32], x: &[f32]| -> Vec<f32> {
        (0..padded)
            .map(|i| {
                let g: f32 = gate[i * hidden..(i + 1) * hidden]
                    .iter()
                    .zip(x)
                    .map(|(w, v)| w * v)
                    .sum();
                let u: f32 = up[i * hidden..(i + 1) * hidden]
                    .iter()
                    .zip(x)
                    .map(|(w, v)| w * v)
                    .sum();
                g / (1.0 + (-g).exp()) * u
            })
            .collect()
    };

    for bits in [2u8, 1u8] {
        let gate_b = simulate_base(&ffn.gate, hidden, bits);
        let up_b = simulate_base(&ffn.up, hidden, bits);
        let down_b = simulate_base(&ffn.down, hidden, bits);
        let block_bytes = if bits == 2 { 10.0 } else { 6.0 };
        let mut err_sum = vec![0f64; hot_fractions.len()];

        for x in input_vectors {
            let a_exact = activations(&ffn.gate, &ffn.up, x);
            let a_base = activations(&gate_b, &up_b, x);
            let dense = apply_down(&ffn, &a_exact, hidden, None);
            // Start from all-cold output, then promote neurons to exact
            // in importance order as hot_fraction grows.
            let mut out = vec![0f32; hidden];
            for i in 0..padded {
                if a_base[i] != 0.0 {
                    for h in 0..hidden {
                        out[h] += a_base[i] * down_b[i * hidden + h];
                    }
                }
            }
            let mut promoted = 0usize;
            for (fi, &hot) in hot_fractions.iter().enumerate() {
                let target = (padded as f64 * hot).round() as usize;
                while promoted < target {
                    let i = promoted;
                    for h in 0..hidden {
                        out[h] += a_exact[i] * ffn.down[i * hidden + h]
                            - a_base[i] * down_b[i * hidden + h];
                    }
                    promoted += 1;
                }
                err_sum[fi] += rel_error(&dense, &out);
            }
        }
        for (fi, &hot) in hot_fractions.iter().enumerate() {
            rows.push(MixedRow {
                hot_fraction: hot,
                cold_bits: bits,
                bytes_ratio: (hot * 18.0 + (1.0 - hot) * block_bytes) / 18.0,
                rel_error: err_sum[fi] / input_vectors.len() as f64,
            });
        }
    }
    Ok(rows)
}

#[derive(Debug)]
pub struct RunReport {
    pub tokens: usize,
    pub layers: usize,
    pub threads: usize,
    pub keep_fraction: f64,
    pub ms_per_token: f64,
    pub bytes_per_token: u64,
}

/// Real FFN execution directly on Q4_0 tile bytes (no f32 expansion —
/// streaming dequantized weights would multiply memory traffic ~3.5x).
/// Every layer per token, tiles split across threads. Lossless unless
/// keep_fraction < 1 (static importance order). Attention/embedding/
/// LM head excluded; this measures the FFN share TileGGUF controls.
pub fn run_ffn(
    ggt: &GgtFile,
    tokens: usize,
    threads: usize,
    keep_fraction: f64,
) -> io::Result<RunReport> {
    let hidden = ggt.hidden;
    // Load raw tile bytes for all layers once (page-cache resident).
    let mut f = File::open(&ggt.path)?;
    let mut layer_raw: Vec<Vec<u8>> = Vec::new();
    for dir in &ggt.layers {
        f.seek(SeekFrom::Start(dir.offset))?;
        let mut raw = vec![0u8; dir.tiles as usize * dir.tile_bytes as usize];
        f.read_exact(&mut raw)?;
        layer_raw.push(raw);
    }
    let tiles_per_layer = ggt.layers[0].tiles as usize;
    let keep_tiles =
        ((tiles_per_layer as f64 * keep_fraction).round() as usize).clamp(1, tiles_per_layer);
    let tile_bytes = ggt.layers[0].tile_bytes as u64;
    let bytes_per_token = tile_bytes * keep_tiles as u64 * layer_raw.len() as u64;

    let mut x = gaussian_inputs(hidden, 1).remove(0);
    let started = std::time::Instant::now();
    if ggt.version != 2 && threads > 1 {
        // Persistent worker pool: spawning threads per layer costs
        // ~11 ms/token at 28 layers x 8 threads.
        let _ = ffn_v1_pooled(
            &layer_raw,
            x,
            hidden,
            ggt.tile_neurons,
            keep_tiles,
            threads,
            tokens,
            ggt.version,
        );
        let elapsed = started.elapsed().as_secs_f64();
        return Ok(RunReport {
            tokens,
            layers: layer_raw.len(),
            threads,
            keep_fraction,
            ms_per_token: elapsed * 1000.0 / tokens as f64,
            bytes_per_token,
        });
    }
    for _ in 0..tokens {
        for raw in &layer_raw {
            let out = if ggt.version >= 2 {
                ffn_v2_range(raw, &x, hidden, ggt.tile_neurons, 0, keep_tiles, threads)
            } else {
                ffn_q4_parallel(raw, &x, hidden, ggt.tile_neurons, keep_tiles, threads)
            };
            for h in 0..hidden {
                x[h] += out[h];
            }
            let rms = (x.iter().map(|v| v * v).sum::<f32>() / hidden as f32 + 1e-6).sqrt();
            for v in x.iter_mut() {
                *v /= rms;
            }
        }
    }
    let elapsed = started.elapsed().as_secs_f64();
    Ok(RunReport {
        tokens,
        layers: layer_raw.len(),
        threads,
        keep_fraction,
        ms_per_token: elapsed * 1000.0 / tokens as f64,
        bytes_per_token,
    })
}

/// Q4_0 row dot product: sum over 32-blocks of d * sum((q-8) * x).
/// AVX2+FMA path when available (Hamza's machine: 245 ms/token scalar
/// FFN on Coder 1.5B — compute-bound nibble unpacking, not bandwidth).
#[inline]
fn q4_dot(row: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { q4_dot_avx2(row, x) };
        }
    }
    q4_dot_scalar(row, x)
}

#[inline]
fn q4_dot_scalar(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0f32;
    for (b, block) in row.chunks_exact(18).enumerate() {
        let d = crate::dequant::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let xb = &x[b * 32..b * 32 + 32];
        let mut sum = 0f32;
        for j in 0..16 {
            sum += ((block[2 + j] & 0x0f) as f32 - 8.0) * xb[j];
            sum += ((block[2 + j] >> 4) as f32 - 8.0) * xb[j + 16];
        }
        acc += d * sum;
    }
    acc
}

fn ffn_q4_parallel(
    raw: &[u8],
    x: &[f32],
    hidden: usize,
    tile_neurons: usize,
    keep_tiles: usize,
    threads: usize,
) -> Vec<f32> {
    let row_bytes = hidden / 32 * 18;
    let section = tile_neurons * row_bytes;
    let tile_bytes = section * 3;
    // Quantize the input once per layer to int8 blocks; gate/up dots
    // then run as integer maddubs instead of f32 FMA unpacking.
    let q8x = Q8Input::quantize(x);
    let q8x = &q8x;
    let threads = threads.max(1).min(keep_tiles.max(1));
    let chunk = keep_tiles.div_ceil(threads);
    let partials: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let start_tile = t * chunk;
                let end_tile = ((t + 1) * chunk).min(keep_tiles);
                scope.spawn(move || {
                    let mut out = vec![0f32; hidden];
                    for tile in start_tile..end_tile {
                        let base = tile * tile_bytes;
                        for slot in 0..tile_neurons {
                            let gate_row =
                                &raw[base + slot * row_bytes..base + (slot + 1) * row_bytes];
                            let up_row = &raw[base + section + slot * row_bytes
                                ..base + section + (slot + 1) * row_bytes];
                            // TILEGGUF_KERNEL=f32 selects the f32 AVX2
                            // dot for A/B comparison with int8.
                            let (g, u) = if use_f32_kernel() {
                                (q4_dot(gate_row, x), q4_dot(up_row, x))
                            } else {
                                (q4_dot_q8(gate_row, q8x), q4_dot_q8(up_row, q8x))
                            };
                            let a = g / (1.0 + (-g).exp()) * u;
                            if a == 0.0 {
                                continue;
                            }
                            let down_row = &raw[base + 2 * section + slot * row_bytes
                                ..base + 2 * section + (slot + 1) * row_bytes];
                            q4_axpy(down_row, a, &mut out);
                        }
                    }
                    out
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = vec![0f32; hidden];
    for p in partials {
        for h in 0..hidden {
            out[h] += p[h];
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn unpack_nibbles_avx2(block: &[u8]) -> [std::arch::x86_64::__m256; 4] {
    use std::arch::x86_64::*;
    // 16 packed bytes -> low nibbles (weights 0..16), high (16..32),
    // each as two __m256 of 8 f32 values (q - 8).
    let packed = _mm_loadu_si128(block.as_ptr().add(2) as *const __m128i);
    let mask = _mm_set1_epi8(0x0f);
    let lo = _mm_and_si128(packed, mask);
    let hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
    let eight = _mm256_set1_ps(8.0);
    let cvt = |v: __m128i| -> [__m256; 2] {
        let g0 = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(v));
        let g1 = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(v, 4)));
        let g2 = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(v, 8)));
        let g3 = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(v, 12)));
        let a = _mm256_insertf128_ps(_mm256_castps128_ps256(g0), g1, 1);
        let b = _mm256_insertf128_ps(_mm256_castps128_ps256(g2), g3, 1);
        [_mm256_sub_ps(a, eight), _mm256_sub_ps(b, eight)]
    };
    let [l0, l1] = cvt(lo);
    let [h0, h1] = cvt(hi);
    [l0, l1, h0, h1]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4_dot_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    for (b, block) in row.chunks_exact(18).enumerate() {
        let d = crate::dequant::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let qs = unpack_nibbles_avx2(block);
        let xb = x.as_ptr().add(b * 32);
        let mut block_acc = _mm256_setzero_ps();
        for i in 0..4 {
            let xv = _mm256_loadu_ps(xb.add(i * 8));
            block_acc = _mm256_fmadd_ps(qs[i], xv, block_acc);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), block_acc, acc);
    }
    // Horizontal sum.
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehl_ps(sum, sum);
    let sums = _mm_add_ps(sum, shuf);
    let shuf2 = _mm_shuffle_ps(sums, sums, 1);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4_axpy_avx2(row: &[u8], scale_a: f32, out: &mut [f32]) {
    use std::arch::x86_64::*;
    for (b, block) in row.chunks_exact(18).enumerate() {
        let d = crate::dequant::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let scale = _mm256_set1_ps(scale_a * d);
        let qs = unpack_nibbles_avx2(block);
        let ob = out.as_mut_ptr().add(b * 32);
        for i in 0..4 {
            let ov = _mm256_loadu_ps(ob.add(i * 8));
            let nv = _mm256_fmadd_ps(scale, qs[i], ov);
            _mm256_storeu_ps(ob.add(i * 8), nv);
        }
    }
}

#[inline]
fn q4_axpy(row: &[u8], a: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { q4_axpy_avx2(row, a, out) };
            return;
        }
    }
    for (b, block) in row.chunks_exact(18).enumerate() {
        let d = crate::dequant::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let scale = a * d;
        for j in 0..16 {
            out[b * 32 + j] += scale * ((block[2 + j] & 0x0f) as f32 - 8.0);
            out[b * 32 + j + 16] += scale * ((block[2 + j] >> 4) as f32 - 8.0);
        }
    }
}

fn group_size() -> usize {
    static GROUP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GROUP.get_or_init(|| {
        std::env::var("TILEGGUF_GROUP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8)
            .clamp(1, 8)
    })
}

/// Down axpy for a group of neurons sharing one load/store pass over
/// `out` (per-neuron axpy re-reads and re-writes the whole output
/// vector for every neuron: gigabytes of cache traffic per token).
fn q4_axpy_group(rows: &[&[u8]], scales: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { q4_axpy_group_avx2(rows, scales, out) };
            return;
        }
    }
    for (row, a) in rows.iter().zip(scales) {
        q4_axpy(row, *a, out);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4_axpy_group_avx2(rows: &[&[u8]], scales: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let blocks = rows[0].len() / 18;
    for b in 0..blocks {
        let ob = out.as_mut_ptr().add(b * 32);
        let mut acc = [
            _mm256_loadu_ps(ob),
            _mm256_loadu_ps(ob.add(8)),
            _mm256_loadu_ps(ob.add(16)),
            _mm256_loadu_ps(ob.add(24)),
        ];
        for (row, a) in rows.iter().zip(scales) {
            let block = &row[b * 18..b * 18 + 18];
            let d = crate::dequant::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let scale = _mm256_set1_ps(a * d);
            let qs = unpack_nibbles_avx2(block);
            for i in 0..4 {
                acc[i] = _mm256_fmadd_ps(scale, qs[i], acc[i]);
            }
        }
        for i in 0..4 {
            _mm256_storeu_ps(ob.add(i * 8), acc[i]);
        }
    }
}

/// Input quantized to int8 per 32-block (Q8_0 style) for integer
/// dot products against Q4_0 weights, llama.cpp-style.
#[derive(Clone)]
pub struct Q8Input {
    values: Vec<i8>,
    scales: Vec<f32>,
    sums: Vec<i32>,
    sums16: Vec<i32>,
}

impl Q8Input {
    pub fn quantize(x: &[f32]) -> Self {
        let blocks = x.len() / 32;
        let mut values = vec![0i8; x.len()];
        let mut scales = vec![0f32; blocks];
        let mut sums = vec![0i32; blocks];
        let mut sums16 = vec![0i32; x.len() / 16];
        for b in 0..blocks {
            let chunk = &x[b * 32..b * 32 + 32];
            let max_abs = chunk.iter().fold(0f32, |m, v| m.max(v.abs()));
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            scales[b] = scale;
            let mut sum = 0i32;
            for i in 0..32 {
                let q = (chunk[i] / scale).round().clamp(-127.0, 127.0) as i8;
                values[b * 32 + i] = q;
                sum += q as i32;
                sums16[b * 2 + i / 16] += q as i32;
            }
            sums[b] = sum;
        }
        Q8Input {
            values,
            scales,
            sums,
            sums16,
        }
    }
}

#[inline]
fn fuse_gu_enabled() -> bool {
    static FUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FUSE.get_or_init(|| std::env::var("TILEGGUF_FUSE_GU").is_ok_and(|v| v == "1"))
}

/// Gate+up dots sharing quantized-input loads (experiment:
/// TILEGGUF_FUSE_GU=1).
pub fn q4_dot_q8_pair(gate: &[u8], up: &[u8], x: &Q8Input) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { q4_dot_q8_pair_avx2(gate, up, x) };
        }
    }
    (q4_dot_q8_scalar(gate, x), q4_dot_q8_scalar(up, x))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4_dot_q8_pair_avx2(gate: &[u8], up: &[u8], x: &Q8Input) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mask = _mm_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc_g = _mm256_setzero_ps();
    let mut acc_u = _mm256_setzero_ps();
    let mut corr_g = 0f32;
    let mut corr_u = 0f32;
    let blocks = gate.len() / 18;
    for b in 0..blocks {
        let xq = _mm256_loadu_si256(x.values.as_ptr().add(b * 32) as *const __m256i);
        for (row, acc, corr) in [
            (gate, &mut acc_g, &mut corr_g),
            (up, &mut acc_u, &mut corr_u),
        ] {
            let block = &row[b * 18..b * 18 + 18];
            let d = crate::dequant::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let packed = _mm_loadu_si128(block.as_ptr().add(2) as *const __m128i);
            let lo = _mm_and_si128(packed, mask);
            let hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
            let w = _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1);
            let pairs = _mm256_maddubs_epi16(w, xq);
            let quads = _mm256_madd_epi16(pairs, ones16);
            let scale = _mm256_set1_ps(d * x.scales[b]);
            *acc = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(quads), *acc);
            *corr += d * x.scales[b] * x.sums[b] as f32;
        }
    }
    let reduce = |acc: __m256| -> f32 {
        let hi = _mm256_extractf128_ps(acc, 1);
        let lo = _mm256_castps256_ps128(acc);
        let sum = _mm_add_ps(lo, hi);
        let shuf = _mm_movehl_ps(sum, sum);
        let sums = _mm_add_ps(sum, shuf);
        let shuf2 = _mm_shuffle_ps(sums, sums, 1);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    };
    (reduce(acc_g) - 8.0 * corr_g, reduce(acc_u) - 8.0 * corr_u)
}

pub fn q4_dot_q8(row: &[u8], x: &Q8Input) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { q4_dot_q8_avx2(row, x) };
        }
    }
    q4_dot_q8_scalar(row, x)
}

#[inline]
fn q4_dot_q8_scalar(row: &[u8], x: &Q8Input) -> f32 {
    let mut acc = 0f32;
    for (b, block) in row.chunks_exact(18).enumerate() {
        let d = crate::dequant::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let mut sum = 0i32;
        for j in 0..16 {
            sum += (block[2 + j] & 0x0f) as i32 * x.values[b * 32 + j] as i32;
            sum += (block[2 + j] >> 4) as i32 * x.values[b * 32 + j + 16] as i32;
        }
        acc += d * x.scales[b] * (sum - 8 * x.sums[b]) as f32;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4_dot_q8_avx2(row: &[u8], x: &Q8Input) -> f32 {
    use std::arch::x86_64::*;
    let mask = _mm_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);
    // Accumulate scaled block sums in f32 lanes; one horizontal
    // reduction at the end instead of per block.
    let mut acc = _mm256_setzero_ps();
    let mut corr = 0f32;
    for (b, block) in row.chunks_exact(18).enumerate() {
        let d = crate::dequant::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let packed = _mm_loadu_si128(block.as_ptr().add(2) as *const __m128i);
        let lo = _mm_and_si128(packed, mask);
        let hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
        let w = _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1);
        let xq = _mm256_loadu_si256(x.values.as_ptr().add(b * 32) as *const __m256i);
        let pairs = _mm256_maddubs_epi16(w, xq);
        let quads = _mm256_madd_epi16(pairs, ones16);
        let scale = _mm256_set1_ps(d * x.scales[b]);
        acc = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(quads), acc);
        // -8*sum(xq) correction accumulated scalar; one subtract at
        // the end instead of a vector set+add per block.
        corr += d * x.scales[b] * x.sums[b] as f32;
    }
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehl_ps(sum, sum);
    let sums = _mm_add_ps(sum, shuf);
    let shuf2 = _mm_shuffle_ps(sums, sums, 1);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2)) - 8.0 * corr
}

fn use_f32_kernel() -> bool {
    static F32: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F32.get_or_init(|| std::env::var("TILEGGUF_KERNEL").is_ok_and(|v| v == "f32"))
}

/// v2 FFN over a tile range: gate/up int8 dots -> activations, then
/// down as int8 dots over transposed down rows. All three matrices
/// use the same maddubs kernel; the v1/v3 down axpy instead unpacks
/// nibbles to f32 (unpack_nibbles_avx2), which is compute-bound at
/// 7B shape (hidden 3584): synthetic interleaved bench, 2 layers,
/// 4 threads, x86-64-v3 build: v3/tile128 23.4-26.4 ms/token vs
/// v2/tile512 13.9-14.5 ms/token for the same 218.5 MiB/token.
/// Tile size matters: the down dot length is tile_neurons, so
/// tile 128 barely beats v3 while 512 amortizes the reduction.
/// Uses the persistent pool (engine calls this per layer per token;
/// scoped spawns would cost 2 spawns x layers x threads).
#[allow(clippy::too_many_arguments)]
fn ffn_v2_range(
    raw: &[u8],
    x: &[f32],
    hidden: usize,
    tile_neurons: usize,
    tile_start: usize,
    tile_end: usize,
    threads: usize,
) -> Vec<f32> {
    let row_bytes = hidden / 32 * 18;
    let section = tile_neurons * row_bytes;
    let tile_bytes = section * 3;
    let tiles = tile_end.saturating_sub(tile_start);
    if tiles == 0 {
        return vec![0f32; hidden];
    }
    let q8x = Q8Input::quantize(x);
    let threads = threads.max(1).min(tiles);
    let chunk_tiles = tiles.div_ceil(threads);

    // Phase 1: activations per neuron in range, tiles across pool.
    let mut a = vec![0f32; tiles * tile_neurons];
    {
        let a_ptr = SyncPtrF32(a.as_mut_ptr());
        crate::pool::parallel(threads, &|worker| {
            let start = worker * chunk_tiles;
            let end = (start + chunk_tiles).min(tiles);
            for t in start..end {
                let base = (tile_start + t) * tile_bytes;
                for slot in 0..tile_neurons {
                    let gate_row = &raw[base + slot * row_bytes..base + (slot + 1) * row_bytes];
                    let up_row = &raw[base + section + slot * row_bytes
                        ..base + section + (slot + 1) * row_bytes];
                    let g = q4_dot_q8(gate_row, &q8x);
                    let u = q4_dot_q8(up_row, &q8x);
                    // SAFETY: workers write disjoint tile ranges.
                    unsafe {
                        *a_ptr.get().add(t * tile_neurons + slot) = g / (1.0 + (-g).exp()) * u;
                    }
                }
            }
        });
    }

    // Quantize activations per tile for down dots. Tiny activations
    // quantize to ~0 here, which replaces the v1/v3 skip-a down
    // skip (weights are still read; the kernel is the saving).
    let q8a: Vec<Q8Input> = (0..tiles)
        .map(|t| Q8Input::quantize(&a[t * tile_neurons..(t + 1) * tile_neurons]))
        .collect();
    let down_row_bytes = tile_neurons / 32 * 18;

    // Phase 2: tiles across pool, each worker accumulating a partial
    // output from its tiles' down rows, then reduce.
    let partials: Vec<std::sync::Mutex<Vec<f32>>> = (0..threads)
        .map(|_| std::sync::Mutex::new(vec![0f32; hidden]))
        .collect();
    crate::pool::parallel(threads, &|worker| {
        let start = worker * chunk_tiles;
        let end = (start + chunk_tiles).min(tiles);
        if start >= end {
            return;
        }
        let mut part = vec![0f32; hidden];
        for t in start..end {
            let base = (tile_start + t) * tile_bytes + 2 * section;
            for h in 0..hidden {
                let off = base + h * down_row_bytes;
                part[h] += q4_dot_q8(&raw[off..off + down_row_bytes], &q8a[t]);
            }
        }
        *partials[worker].lock().unwrap() = part;
    });
    let mut out = vec![0f32; hidden];
    for part in partials {
        let part = part.into_inner().unwrap();
        for h in 0..hidden {
            out[h] += part[h];
        }
    }
    out
}

struct SyncPtrF32(*mut f32);
// SAFETY: only used with disjoint per-worker index ranges, and the
// pool barrier guarantees completion before the buffer is read.
unsafe impl Sync for SyncPtrF32 {}
impl SyncPtrF32 {
    fn get(&self) -> *mut f32 {
        self.0
    }
}

/// Compute one tile range of a v1 FFN layer into a partial output.
fn ffn_q4_chunk(
    raw: &[u8],
    x: &[f32],
    hidden: usize,
    tile_neurons: usize,
    start_tile: usize,
    end_tile: usize,
    stride: usize,
    version: u32,
) -> Vec<f32> {
    let row_bytes = hidden / 32 * 18;
    let section = tile_neurons * row_bytes;
    let tile_bytes = section * 3;
    let q8x = Q8Input::quantize(x);
    let mut out = vec![0f32; hidden];
    let mut tile = start_tile;
    while tile < end_tile {
        let base = tile * tile_bytes;
        // Prefetch-striped reading: pull the next tile's first rows
        // into cache while computing this one, hiding DRAM latency.
        if prefetch_enabled() && tile + stride < end_tile {
            prefetch_tile(raw, (tile + stride) * tile_bytes, tile_bytes);
        }
        let group = group_size();
        let mut slot = 0;
        while slot < tile_neurons {
            let group_end = (slot + group).min(tile_neurons);
            let mut rows: Vec<&[u8]> = Vec::with_capacity(group);
            let mut scales: Vec<f32> = Vec::with_capacity(group);
            for s in slot..group_end {
                let (gate_off, up_off, down_off) = if version == 3 {
                    (
                        base + s * 3 * row_bytes,
                        base + s * 3 * row_bytes + row_bytes,
                        base + s * 3 * row_bytes + 2 * row_bytes,
                    )
                } else {
                    (
                        base + s * row_bytes,
                        base + section + s * row_bytes,
                        base + 2 * section + s * row_bytes,
                    )
                };
                let gate_row = &raw[gate_off..gate_off + row_bytes];
                let up_row = &raw[up_off..up_off + row_bytes];
                let (g, u) = if use_f32_kernel() {
                    (q4_dot(gate_row, x), q4_dot(up_row, x))
                } else if fuse_gu_enabled() {
                    q4_dot_q8_pair(gate_row, up_row, &q8x)
                } else {
                    (q4_dot_q8(gate_row, &q8x), q4_dot_q8(up_row, &q8x))
                };
                let a = g / (1.0 + (-g).exp()) * u;
                // Dynamic sparsity: TILEGGUF_SKIP_A=<threshold> skips
                // the down axpy for tiny activations (default 0.03).
                if a == 0.0 || a.abs() < skip_a_threshold() {
                    continue;
                }
                rows.push(&raw[down_off..down_off + row_bytes]);
                scales.push(a);
            }
            if !rows.is_empty() {
                q4_axpy_group(&rows, &scales, &mut out);
            }
            slot = group_end;
        }
        tile += stride;
    }
    out
}

fn skip_a_threshold() -> f32 {
    static THRESHOLD: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        std::env::var("TILEGGUF_SKIP_A")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.03)
    })
}

fn prefetch_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TILEGGUF_PREFETCH").is_ok_and(|v| v == "1"))
}

fn stripe_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TILEGGUF_STRIPE").is_ok_and(|v| v == "1"))
}

#[inline]
fn prefetch_tile(raw: &[u8], offset: usize, tile_bytes: usize) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        // Prefetch the whole next tile, one cache line at a time.
        let mut i = 0;
        while i < tile_bytes {
            _mm_prefetch(raw.as_ptr().add(offset + i) as *const i8, _MM_HINT_T0);
            i += 64;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (raw, offset, tile_bytes);
    }
}

/// v1 FFN over all layers/tokens with a persistent worker pool:
/// threads spawn once, synchronize with a barrier per layer.
fn ffn_v1_pooled(
    layer_raw: &[Vec<u8>],
    x_init: Vec<f32>,
    hidden: usize,
    tile_neurons: usize,
    keep_tiles: usize,
    threads: usize,
    tokens: usize,
    version: u32,
) -> Vec<f32> {
    use std::sync::{Barrier, Mutex};
    let threads = threads.max(1).min(keep_tiles.max(1));
    let chunk = keep_tiles.div_ceil(threads);
    let x = Mutex::new(x_init);
    let partials: Vec<Mutex<Vec<f32>>> = (0..threads)
        .map(|_| Mutex::new(vec![0f32; hidden]))
        .collect();
    let barrier = Barrier::new(threads);

    std::thread::scope(|scope| {
        for t in 0..threads {
            let x = &x;
            let partials = &partials;
            let barrier = &barrier;
            scope.spawn(move || {
                // Striped: worker t takes tiles t, t+threads, ... so
                // threads stream from different memory regions instead
                // of contending on adjacent pages.
                let (start_tile, end_tile, stride) = if stripe_enabled() {
                    (t, keep_tiles, threads)
                } else {
                    (t * chunk, ((t + 1) * chunk).min(keep_tiles), 1)
                };
                for _ in 0..tokens {
                    for raw in layer_raw {
                        let x_snapshot = x.lock().unwrap().clone();
                        let part = if start_tile < end_tile {
                            ffn_q4_chunk(
                                raw,
                                &x_snapshot,
                                hidden,
                                tile_neurons,
                                start_tile,
                                end_tile,
                                stride,
                                version,
                            )
                        } else {
                            vec![0f32; hidden]
                        };
                        *partials[t].lock().unwrap() = part;
                        barrier.wait();
                        if t == 0 {
                            let mut xv = x.lock().unwrap();
                            for p in partials.iter() {
                                let p = p.lock().unwrap();
                                for h in 0..hidden {
                                    xv[h] += p[h];
                                }
                            }
                            let rms = (xv.iter().map(|v| v * v).sum::<f32>() / hidden as f32
                                + 1e-6)
                                .sqrt();
                            for v in xv.iter_mut() {
                                *v /= rms;
                            }
                        }
                        barrier.wait();
                    }
                }
            });
        }
    });
    x.into_inner().unwrap()
}

/// Multi-token tile reuse: process `batch` token inputs together so
/// each weight tile is read from DRAM once and reused for every token
/// in the batch (speculative-decoding verification / prompt batches).
/// Returns ms per token equivalent via RunReport in run_ffn_batch.
fn ffn_q4_chunk_batch(
    raw: &[u8],
    xs: &[Vec<f32>],
    hidden: usize,
    tile_neurons: usize,
    start_tile: usize,
    end_tile: usize,
    version: u32,
) -> Vec<Vec<f32>> {
    let row_bytes = hidden / 32 * 18;
    let section = tile_neurons * row_bytes;
    let tile_bytes = section * 3;
    let q8xs: Vec<Q8Input> = xs.iter().map(|x| Q8Input::quantize(x)).collect();
    let mut outs = vec![vec![0f32; hidden]; xs.len()];
    for tile in start_tile..end_tile {
        let base = tile * tile_bytes;
        for slot in 0..tile_neurons {
            let (gate_off, up_off, down_off) = if version == 3 {
                (
                    base + slot * 3 * row_bytes,
                    base + slot * 3 * row_bytes + row_bytes,
                    base + slot * 3 * row_bytes + 2 * row_bytes,
                )
            } else {
                (
                    base + slot * row_bytes,
                    base + section + slot * row_bytes,
                    base + 2 * section + slot * row_bytes,
                )
            };
            let gate_row = &raw[gate_off..gate_off + row_bytes];
            let up_row = &raw[up_off..up_off + row_bytes];
            let down_row = &raw[down_off..down_off + row_bytes];
            for b in 0..xs.len() {
                let g = q4_dot_q8(gate_row, &q8xs[b]);
                let u = q4_dot_q8(up_row, &q8xs[b]);
                let a = g / (1.0 + (-g).exp()) * u;
                if a.abs() >= skip_a_threshold() {
                    q4_axpy(down_row, a, &mut outs[b]);
                }
            }
        }
    }
    outs
}

pub fn run_ffn_batch(
    ggt: &GgtFile,
    tokens: usize,
    threads: usize,
    keep_fraction: f64,
    batch: usize,
) -> io::Result<RunReport> {
    use std::sync::{Barrier, Mutex};
    let hidden = ggt.hidden;
    let mut f = File::open(&ggt.path)?;
    let mut layer_raw: Vec<Vec<u8>> = Vec::new();
    for dir in &ggt.layers {
        f.seek(SeekFrom::Start(dir.offset))?;
        let mut raw = vec![0u8; dir.tiles as usize * dir.tile_bytes as usize];
        f.read_exact(&mut raw)?;
        layer_raw.push(raw);
    }
    let tiles_per_layer = ggt.layers[0].tiles as usize;
    let keep_tiles =
        ((tiles_per_layer as f64 * keep_fraction).round() as usize).clamp(1, tiles_per_layer);
    let bytes_per_token =
        ggt.layers[0].tile_bytes as u64 * keep_tiles as u64 * layer_raw.len() as u64;
    let batch = batch.max(1);
    let threads = threads.max(1).min(keep_tiles.max(1));
    let chunk = keep_tiles.div_ceil(threads);
    let xs = Mutex::new(gaussian_inputs(hidden, batch));
    let partials: Vec<Mutex<Vec<Vec<f32>>>> = (0..threads)
        .map(|_| Mutex::new(vec![vec![0f32; hidden]; batch]))
        .collect();
    let barrier = Barrier::new(threads);
    let steps = tokens.div_ceil(batch);
    let started = std::time::Instant::now();
    std::thread::scope(|scope| {
        for t in 0..threads {
            let xs = &xs;
            let partials = &partials;
            let barrier = &barrier;
            let layer_raw = &layer_raw;
            scope.spawn(move || {
                let start_tile = t * chunk;
                let end_tile = ((t + 1) * chunk).min(keep_tiles);
                for _ in 0..steps {
                    for raw in layer_raw {
                        let xs_snapshot = xs.lock().unwrap().clone();
                        let part = if start_tile < end_tile {
                            ffn_q4_chunk_batch(
                                raw,
                                &xs_snapshot,
                                hidden,
                                ggt.tile_neurons,
                                start_tile,
                                end_tile,
                                ggt.version,
                            )
                        } else {
                            vec![vec![0f32; hidden]; batch]
                        };
                        *partials[t].lock().unwrap() = part;
                        barrier.wait();
                        if t == 0 {
                            let mut xv = xs.lock().unwrap();
                            for p in partials.iter() {
                                let p = p.lock().unwrap();
                                for b in 0..batch {
                                    for h in 0..hidden {
                                        xv[b][h] += p[b][h];
                                    }
                                }
                            }
                            for b in 0..batch {
                                let rms = (xv[b].iter().map(|v| v * v).sum::<f32>()
                                    / hidden as f32
                                    + 1e-6)
                                    .sqrt();
                                for v in xv[b].iter_mut() {
                                    *v /= rms;
                                }
                            }
                        }
                        barrier.wait();
                    }
                }
            });
        }
    });
    let elapsed = started.elapsed().as_secs_f64();
    Ok(RunReport {
        tokens: steps * batch,
        layers: layer_raw.len(),
        threads,
        keep_fraction,
        ms_per_token: elapsed * 1000.0 / (steps * batch) as f64,
        bytes_per_token: bytes_per_token / batch as u64,
    })
}

/// Single-token FFN over one layer's tiles (engine use), tiles split
/// across threads. Supports v1/v3 layouts.
pub fn ffn_tiles_single(
    raw: &[u8],
    x: &[f32],
    hidden: usize,
    tile_neurons: usize,
    tiles: usize,
    threads: usize,
    version: u32,
) -> Vec<f32> {
    ffn_tiles_range(raw, x, hidden, tile_neurons, 0, tiles, threads, version)
}


/// Batched FFN over one layer's tiles: tile bytes are read once and
/// applied to every position (speculative verification). This is the
/// CPU tile-reuse path; per-position calls would re-read all tiles.
pub fn ffn_tiles_batch(
    raw: &[u8],
    xs: &[Vec<f32>],
    hidden: usize,
    tile_neurons: usize,
    tiles: usize,
    threads: usize,
    version: u32,
) -> Vec<Vec<f32>> {
    if xs.len() == 1 || version == 2 {
        return xs.iter().map(|x| ffn_tiles_single(raw, x, hidden, tile_neurons, tiles, threads, version)).collect();
    }
    let threads = threads.max(1).min(tiles.max(1));
    let chunk = tiles.div_ceil(threads);
    let partials: Vec<std::sync::Mutex<Vec<Vec<f32>>>> = (0..threads)
        .map(|_| std::sync::Mutex::new(vec![vec![0f32; hidden]; xs.len()]))
        .collect();
    crate::pool::parallel(threads, &|t| {
        let start = t * chunk;
        let end = ((t + 1) * chunk).min(tiles);
        if start < end {
            *partials[t].lock().unwrap() =
                ffn_q4_chunk_batch(raw, xs, hidden, tile_neurons, start, end, version);
        }
    });
    let mut out = vec![vec![0f32; hidden]; xs.len()];
    for p in partials {
        let p = p.into_inner().unwrap();
        for (b, part) in p.iter().enumerate() {
            for h in 0..hidden { out[b][h] += part[h]; }
        }
    }
    out
}

/// FFN over a tile sub-range (CPU share of the unified split).
#[allow(clippy::too_many_arguments)]
pub fn ffn_tiles_range(
    raw: &[u8],
    x: &[f32],
    hidden: usize,
    tile_neurons: usize,
    tile_start: usize,
    tile_end: usize,
    threads: usize,
    version: u32,
) -> Vec<f32> {
    let tiles = tile_end.saturating_sub(tile_start);
    if tiles == 0 {
        return vec![0f32; hidden];
    }
    if version == 2 {
        return ffn_v2_range(raw, x, hidden, tile_neurons, tile_start, tile_end, threads);
    }
    if version == 4 {
        return ffn_v4_range(raw, x, hidden, tile_neurons, tile_start, tile_end, threads);
    }
    let threads = threads.max(1).min(tiles);
    let chunk = tiles.div_ceil(threads);
    let partials: Vec<std::sync::Mutex<Vec<f32>>> = (0..threads)
        .map(|_| std::sync::Mutex::new(vec![0f32; hidden]))
        .collect();
    crate::pool::parallel(threads, &|t| {
        let start = tile_start + t * chunk;
        let end = (tile_start + (t + 1) * chunk).min(tile_end);
        if start < end {
            *partials[t].lock().unwrap() =
                ffn_q4_chunk(raw, x, hidden, tile_neurons, start, end, 1, version);
        }
    });
    let partials: Vec<Vec<f32>> = partials
        .into_iter()
        .map(|p| p.into_inner().unwrap())
        .collect();
    let mut out = vec![0f32; hidden];
    for p in partials {
        for h in 0..hidden {
            out[h] += p[h];
        }
    }
    out
}


fn q3k_dot(row: &[u8], x: &[f32]) -> f32 {
    // Scalar Q3_K dot, no allocation. SIMD version after correctness
    // is proven on a real Q3_K model.
    let mut total = 0f32;
    for (b, block) in row.chunks_exact(110).enumerate() {
        let hm = &block[0..32];
        let qs = &block[32..96];
        let d = crate::dequant::f16_to_f32(u16::from_le_bytes([block[108], block[109]]));
        let mut aux = [0u32; 4];
        for i in 0..3 {
            aux[i] = u32::from_le_bytes(block[96 + i*4..100 + i*4].try_into().unwrap());
        }
        let tmp = aux[2];
        let (km1, km2) = (0x03030303u32, 0x0f0f0f0fu32);
        aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
        aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
        aux[0] = (aux[0] & km2) | (((tmp >> 0) & km1) << 4);
        aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
        let mut scales = [0i8; 16];
        for i in 0..4 { for j in 0..4 { scales[i*4+j] = (aux[i] >> (j*8)) as u8 as i8; } }
        let xb = &x[b*256..b*256+256];
        let mut is = 0usize;
        let mut m = 1u8;
        for n in 0..2 {
            let q = &qs[n*32..n*32+32];
            let mut shift = 0;
            for j in 0..4 {
                for half in 0..2 {
                    let dl = d * (scales[is] as f32 - 32.0);
                    is += 1;
                    for l in 0..16 {
                        let v = ((q[half*16+l] >> shift) & 3) as i32
                            - if hm[half*16+l] & m != 0 { 0 } else { 4 };
                        total += dl * v as f32 * xb[n*128 + j*32 + half*16 + l];
                    }
                }
                shift += 2;
                m <<= 1;
            }
        }
    }
    total
}

fn q3k_scales(block: &[u8]) -> [i8; 16] {
    let mut aux = [0u32; 4];
    for i in 0..3 {
        aux[i] = u32::from_le_bytes(block[96 + i * 4..100 + i * 4].try_into().unwrap());
    }
    let tmp = aux[2];
    let (km1, km2) = (0x03030303u32, 0x0f0f0f0fu32);
    aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
    aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
    aux[0] = (aux[0] & km2) | (((tmp >> 0) & km1) << 4);
    aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
    let mut scales = [0i8; 16];
    for i in 0..4 {
        for j in 0..4 {
            scales[i * 4 + j] = (aux[i] >> (j * 8)) as u8 as i8;
        }
    }
    scales
}

/// Q3_K dot against int8-quantized input. Weight value is
/// q2 - 4 + 4*hmask_bit, so the unsigned byte w = q2 + 4*hmask_bit
/// (0..=7) goes through maddubs and -4*sum(xq) is corrected scalar,
/// same trick as the Q4 kernel's -8 correction.
fn q3k_dot_q8_pair(gate: &[u8], up: &[u8], x: &Q8Input) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { q3k_dot_q8_pair_avx2(gate, up, x) };
        }
    }
    (q3k_dot_q8_scalar(gate, x), q3k_dot_q8_scalar(up, x))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q3k_dot_q8_pair_avx2(gate: &[u8], up: &[u8], x: &Q8Input) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mask3 = _mm256_set1_epi8(3);
    let four = _mm256_set1_epi8(4);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(), _mm256_setzero_ps()];
    let mut corr = [0f32, 0f32];
    for (b, (gblock, ublock)) in gate
        .chunks_exact(110)
        .zip(up.chunks_exact(110))
        .enumerate()
    {
        let blocks = [gblock, ublock];
        let ds = [
            crate::dequant::f16_to_f32(u16::from_le_bytes([gblock[108], gblock[109]])),
            crate::dequant::f16_to_f32(u16::from_le_bytes([ublock[108], ublock[109]])),
        ];
        let scales = [q3k_scales(gblock), q3k_scales(ublock)];
        let hms = [
            _mm256_loadu_si256(gblock.as_ptr() as *const __m256i),
            _mm256_loadu_si256(ublock.as_ptr() as *const __m256i),
        ];
        for p in 0..8 {
            let (n, j) = (p / 4, p % 4);
            let m = _mm256_set1_epi8(1i8 << (n * 4 + j));
            let xoff = b * 256 + n * 128 + j * 32;
            let xq = _mm256_loadu_si256(x.values.as_ptr().add(xoff) as *const __m256i);
            let xs = x.scales[xoff / 32];
            for r in 0..2 {
                let qs = _mm256_loadu_si256(blocks[r].as_ptr().add(32 + n * 32) as *const __m256i);
                let shifted = match j {
                    0 => qs,
                    1 => _mm256_srli_epi16(qs, 2),
                    2 => _mm256_srli_epi16(qs, 4),
                    _ => _mm256_srli_epi16(qs, 6),
                };
                let q2 = _mm256_and_si256(shifted, mask3);
                let h4 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hms[r], m), m), four);
                let w = _mm256_add_epi8(q2, h4);
                let pairs = _mm256_maddubs_epi16(w, xq);
                let quads = _mm256_madd_epi16(pairs, ones16);
                let dl0 = ds[r] * (scales[r][p * 2] as f32 - 32.0) * xs;
                let dl1 = ds[r] * (scales[r][p * 2 + 1] as f32 - 32.0) * xs;
                let scale_vec = _mm256_insertf128_ps(
                    _mm256_castps128_ps256(_mm_set1_ps(dl0)),
                    _mm_set1_ps(dl1),
                    1,
                );
                acc[r] = _mm256_fmadd_ps(scale_vec, _mm256_cvtepi32_ps(quads), acc[r]);
                corr[r] += 4.0
                    * (dl0 * x.sums16[xoff / 16] as f32
                        + dl1 * x.sums16[xoff / 16 + 1] as f32);
            }
        }
    }
    let reduce = |a: __m256| -> f32 {
        let sum = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        let sums = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
        _mm_cvtss_f32(_mm_add_ss(sums, _mm_shuffle_ps(sums, sums, 1)))
    };
    (reduce(acc[0]) - corr[0], reduce(acc[1]) - corr[1])
}

fn q3k_dot_q8(row: &[u8], x: &Q8Input) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { q3k_dot_q8_avx2(row, x) };
        }
    }
    q3k_dot_q8_scalar(row, x)
}

fn q3k_dot_q8_scalar(row: &[u8], x: &Q8Input) -> f32 {
    let mut total = 0f32;
    for (b, block) in row.chunks_exact(110).enumerate() {
        let hm = &block[0..32];
        let qs = &block[32..96];
        let d = crate::dequant::f16_to_f32(u16::from_le_bytes([block[108], block[109]]));
        let scales = q3k_scales(block);
        for s in 0..16 {
            let (n, j, half) = (s / 8, (s % 8) / 2, s % 2);
            let shift = 2 * j;
            let m = 1u8 << (n * 4 + j);
            let xoff = b * 256 + n * 128 + j * 32 + half * 16;
            let mut sum = 0i32;
            for l in 0..16 {
                let w = ((qs[n * 32 + half * 16 + l] >> shift) & 3) as i32
                    + if hm[half * 16 + l] & m != 0 { 4 } else { 0 };
                sum += w * x.values[xoff + l] as i32;
            }
            let dl = d * (scales[s] as f32 - 32.0);
            total += dl * x.scales[xoff / 32] * (sum - 4 * x.sums16[xoff / 16]) as f32;
        }
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q3k_dot_q8_avx2(row: &[u8], x: &Q8Input) -> f32 {
    use std::arch::x86_64::*;
    // Two 16-weight sub-blocks at a time: qs/hmask/x are all
    // contiguous 32-byte spans, low 128 bits = first sub-block,
    // high 128 = second. Per-half scales go in the f32 lane
    // vector; one horizontal reduction per row at the end.
    let mask3 = _mm256_set1_epi8(3);
    let four = _mm256_set1_epi8(4);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    let mut corr = 0f32;
    for (b, block) in row.chunks_exact(110).enumerate() {
        let d = crate::dequant::f16_to_f32(u16::from_le_bytes([block[108], block[109]]));
        let scales = q3k_scales(block);
        let hm = _mm256_loadu_si256(block.as_ptr() as *const __m256i);
        for p in 0..8 {
            let (n, j) = (p / 4, p % 4);
            let m = _mm256_set1_epi8(1i8 << (n * 4 + j));
            let qs = _mm256_loadu_si256(block.as_ptr().add(32 + n * 32) as *const __m256i);
            let shifted = match j {
                0 => qs,
                1 => _mm256_srli_epi16(qs, 2),
                2 => _mm256_srli_epi16(qs, 4),
                _ => _mm256_srli_epi16(qs, 6),
            };
            let q2 = _mm256_and_si256(shifted, mask3);
            let h4 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, m), m), four);
            let w = _mm256_add_epi8(q2, h4);
            let xoff = b * 256 + n * 128 + j * 32;
            let xq = _mm256_loadu_si256(x.values.as_ptr().add(xoff) as *const __m256i);
            let pairs = _mm256_maddubs_epi16(w, xq);
            let quads = _mm256_madd_epi16(pairs, ones16);
            let xs = x.scales[xoff / 32];
            let dl0 = d * (scales[p * 2] as f32 - 32.0) * xs;
            let dl1 = d * (scales[p * 2 + 1] as f32 - 32.0) * xs;
            let scale_vec = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_set1_ps(dl0)),
                _mm_set1_ps(dl1),
                1,
            );
            acc = _mm256_fmadd_ps(scale_vec, _mm256_cvtepi32_ps(quads), acc);
            corr += 4.0 * (dl0 * x.sums16[xoff / 16] as f32
                + dl1 * x.sums16[xoff / 16 + 1] as f32);
        }
    }
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehl_ps(sum, sum);
    let sums = _mm_add_ps(sum, shuf);
    _mm_cvtss_f32(_mm_add_ss(sums, _mm_shuffle_ps(sums, sums, 1))) - corr
}

/// v4: gate/up raw Q3_K rows, down Q4_0 rows, interleaved per neuron.
fn ffn_v4_range(raw: &[u8], x: &[f32], hidden: usize, tile_neurons: usize, tile_start: usize, tile_end: usize, threads: usize) -> Vec<f32> {
    // Layout per tile: gate/up Q3_K slots, then transposed Q4 down
    // section [hidden][tile_neurons] (v2 down layout). Down as int8
    // dot, not f32 axpy: axpy measured ~50ms/layer single-thread.
    let q3 = hidden / 256 * 110;
    let down_row_bytes = tile_neurons / 32 * 18;
    let tile_bytes = tile_neurons * 2 * q3 + hidden * down_row_bytes;
    let tiles = tile_end.saturating_sub(tile_start);
    if tiles == 0 { return vec![0f32; hidden]; }
    let xq = Q8Input::quantize(x);
    let threads = threads.max(1).min(tiles);
    let chunk = tiles.div_ceil(threads);
    let mut a = vec![0f32; tiles * tile_neurons];
    {
        let a_ptr = SyncPtrF32(a.as_mut_ptr());
        crate::pool::parallel(threads, &|worker| {
            let start = worker * chunk;
            let end = (start + chunk).min(tiles);
            for t in start..end {
                let base = (tile_start + t) * tile_bytes;
                for slot in 0..tile_neurons {
                    let sb = base + slot * 2 * q3;
                    let (g, u) = q3k_dot_q8_pair(&raw[sb..sb+q3], &raw[sb+q3..sb+2*q3], &xq);
                    unsafe { *a_ptr.get().add(t * tile_neurons + slot) = g / (1.0 + (-g).exp()) * u; }
                }
            }
        });
    }
    let q8a: Vec<Q8Input> = (0..tiles)
        .map(|t| Q8Input::quantize(&a[t * tile_neurons..(t + 1) * tile_neurons]))
        .collect();
    let partials: Vec<std::sync::Mutex<Vec<f32>>> = (0..threads)
        .map(|_| std::sync::Mutex::new(vec![0f32; hidden])).collect();
    crate::pool::parallel(threads, &|worker| {
        let start = worker * chunk;
        let end = (start + chunk).min(tiles);
        let mut part = vec![0f32; hidden];
        for t in start..end {
            let base = (tile_start + t) * tile_bytes + tile_neurons * 2 * q3;
            for h in 0..hidden {
                let off = base + h * down_row_bytes;
                part[h] += q4_dot_q8(&raw[off..off + down_row_bytes], &q8a[t]);
            }
        }
        *partials[worker].lock().unwrap() = part;
    });
    let mut out = vec![0f32; hidden];
    for part in partials {
        let part = part.into_inner().unwrap();
        for h in 0..hidden { out[h] += part[h]; }
    }
    out
}

// ---- Residual-Tile Byte-Budget kill experiment (simulation only) ----
// Base 2-bit + residual 2-bit slices, 128-col input tiles, per-token
// selection by residual_norm * ||x_tile||. Compared at equal fetched
// bpw against static 3-bit quantization of the same matrices.
fn quant_sim(matrix: &[f32], row_len: usize, bits: u32) -> Vec<f32> {
    let levels = (1i32 << bits) as f32;
    let mut out = vec![0f32; matrix.len()];
    for (src, dst) in matrix.chunks_exact(row_len).zip(out.chunks_exact_mut(row_len)) {
        for (s, d) in src.chunks(32).zip(dst.chunks_mut(32)) {
            let max = s.iter().fold(0f32, |m, v| m.max(v.abs()));
            if max == 0.0 { continue; }
            let scale = max / (levels / 2.0 - 0.5);
            for (v, o) in s.iter().zip(d.iter_mut()) {
                let q = (v / scale).round().clamp(-levels / 2.0, levels / 2.0 - 1.0);
                *o = q * scale;
            }
        }
    }
    out
}

pub fn rtb_sim(ggt: &GgtFile, layer: u32, inputs: &[Vec<f32>]) -> io::Result<Vec<(f64, f64, f64)>> {
    let ffn = load_layer(ggt, layer)?;
    let hidden = ggt.hidden;
    let padded = ffn.padded_intermediate;
    let tile = 128usize;
    // base+residual for gate/up/down; static3 for comparison
    let split = |m: &[f32]| {
        let base = quant_sim(m, hidden, 2);
        let resid_src: Vec<f32> = m.iter().zip(&base).map(|(a, b)| a - b).collect();
        let resid = quant_sim(&resid_src, hidden, 2);
        (base, resid)
    };
    let (gate_b, gate_r) = split(&ffn.gate);
    let (up_b, up_r) = split(&ffn.up);
    let (down_b, down_r) = split(&ffn.down);
    let gate3 = quant_sim(&ffn.gate, hidden, 3);
    let up3 = quant_sim(&ffn.up, hidden, 3);
    let down3 = quant_sim(&ffn.down, hidden, 3);
    // residual tile norms: gate/up tiles over input cols; down tiles over neuron blocks
    let in_tiles = hidden / tile;
    let down_tiles = padded / tile;
    let tile_norm = |r: &[f32], rows: usize, t: usize| -> f32 {
        let mut s = 0f64;
        for i in 0..rows {
            for c in t * tile..(t + 1) * tile {
                let v = r[i * hidden + c] as f64;
                s += v * v;
            }
        }
        s.sqrt() as f32
    };
    let gu_norms: Vec<f32> = (0..in_tiles)
        .map(|t| tile_norm(&gate_r, padded, t) + tile_norm(&up_r, padded, t))
        .collect();
    let down_norms: Vec<f32> = (0..down_tiles)
        .map(|t| {
            let mut s = 0f64;
            for i in t * tile..(t + 1) * tile {
                for h in 0..hidden {
                    let v = down_r[i * hidden + h] as f64;
                    s += v * v;
                }
            }
            s.sqrt() as f32
        })
        .collect();

    let fracs = [0.0f64, 0.15, 0.3, 0.5, 0.7, 1.0];
    let mut rtb_err = vec![0f64; fracs.len()];
    let mut static3_err = 0f64;
    let silu = |g: f32| g / (1.0 + (-g).exp());

    for x in inputs {
        // exact
        let mut a_exact = vec![0f32; padded];
        for i in 0..padded {
            let g: f32 = ffn.gate[i*hidden..(i+1)*hidden].iter().zip(x).map(|(w,v)| w*v).sum();
            let u: f32 = ffn.up[i*hidden..(i+1)*hidden].iter().zip(x).map(|(w,v)| w*v).sum();
            a_exact[i] = silu(g) * u;
        }
        let dense = apply_down(&ffn, &a_exact, hidden, None);
        // static 3-bit
        {
            let mut a = vec![0f32; padded];
            for i in 0..padded {
                let g: f32 = gate3[i*hidden..(i+1)*hidden].iter().zip(x).map(|(w,v)| w*v).sum();
                let u: f32 = up3[i*hidden..(i+1)*hidden].iter().zip(x).map(|(w,v)| w*v).sum();
                a[i] = silu(g) * u;
            }
            let mut out = vec![0f32; hidden];
            for i in 0..padded { for h in 0..hidden { out[h] += a[i] * down3[i*hidden+h]; } }
            static3_err += rel_error(&dense, &out);
        }
        // RTB scores
        let x_norms: Vec<f32> = (0..in_tiles).map(|t| {
            x[t*tile..(t+1)*tile].iter().map(|v| v*v).sum::<f32>().sqrt()
        }).collect();
        let mut gu_order: Vec<usize> = (0..in_tiles).collect();
        gu_order.sort_by(|&a, &b| (gu_norms[b]*x_norms[b]).partial_cmp(&(gu_norms[a]*x_norms[a])).unwrap());
        // base gate/up partials per tile
        let mut g_base = vec![0f32; padded];
        let mut u_base = vec![0f32; padded];
        for i in 0..padded {
            g_base[i] = gate_b[i*hidden..(i+1)*hidden].iter().zip(x).map(|(w,v)| w*v).sum();
            u_base[i] = up_b[i*hidden..(i+1)*hidden].iter().zip(x).map(|(w,v)| w*v).sum();
        }
        for (fi, &frac) in fracs.iter().enumerate() {
            let keep_gu = (in_tiles as f64 * frac).round() as usize;
            let mut g = g_base.clone();
            let mut u = u_base.clone();
            for &t in gu_order.iter().take(keep_gu) {
                for i in 0..padded {
                    for c in t*tile..(t+1)*tile {
                        g[i] += gate_r[i*hidden+c] * x[c];
                        u[i] += up_r[i*hidden+c] * x[c];
                    }
                }
            }
            let a: Vec<f32> = (0..padded).map(|i| silu(g[i]) * u[i]).collect();
            // down: base + selected residual neuron-blocks
            let a_norms: Vec<f32> = (0..down_tiles).map(|t| {
                a[t*tile..(t+1)*tile].iter().map(|v| v*v).sum::<f32>().sqrt()
            }).collect();
            let mut d_order: Vec<usize> = (0..down_tiles).collect();
            d_order.sort_by(|&p, &q| (down_norms[q]*a_norms[q]).partial_cmp(&(down_norms[p]*a_norms[p])).unwrap());
            let keep_d = (down_tiles as f64 * frac).round() as usize;
            let mut sel = vec![false; down_tiles];
            for &t in d_order.iter().take(keep_d) { sel[t] = true; }
            let mut out = vec![0f32; hidden];
            for i in 0..padded {
                for h in 0..hidden {
                    let w = down_b[i*hidden+h] + if sel[i/tile] { down_r[i*hidden+h] } else { 0.0 };
                    out[h] += a[i] * w;
                }
            }
            rtb_err[fi] += rel_error(&dense, &out);
        }
    }
    let n = inputs.len() as f64;
    Ok(fracs.iter().enumerate().map(|(i, &f)| {
        (2.0 + 2.0 * f, rtb_err[i] / n, static3_err / n)
    }).collect())
}
