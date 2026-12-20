//! Full Qwen2 forward pass: tokenizer (BPE from GGUF metadata),
//! attention with KV cache + RoPE, FFN (from .ggt tiles when given,
//! else dequantized GGUF weights), tied-embedding LM head, greedy
//! generation. First correctness-focused version; speed work follows
//! the same measurement loop as the FFN kernel.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use crate::converter::{self, GgtFile};
use crate::dequant::{dequantize, f16_to_f32, f32_to_f16, quantize_q4_0};
use crate::gguf::{self, GgufFile, TensorInfo};

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

// ---------- Tokenizer (GPT2-style byte BPE, Qwen2 vocab) ----------

pub struct Tokenizer {
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    merge_ranks: HashMap<(String, String), u32>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    pub eos_id: u32,
}

impl Tokenizer {
    pub fn from_gguf(g: &GgufFile) -> Self {
        let tokens = g.tokenizer_tokens.clone();
        let token_to_id = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let mut merge_ranks = HashMap::new();
        for (rank, merge) in g.tokenizer_merges.iter().enumerate() {
            if let Some((a, b)) = merge.split_once(' ') {
                merge_ranks.insert((a.to_string(), b.to_string()), rank as u32);
            }
        }
        // GPT2 byte->unicode mapping.
        let mut byte_encoder = ['\0'; 256];
        let mut byte_decoder = HashMap::new();
        let mut n = 0u32;
        for b in 0..256u32 {
            let printable =
                (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
            let c = if printable {
                char::from_u32(b).unwrap()
            } else {
                let c = char::from_u32(256 + n).unwrap();
                n += 1;
                c
            };
            byte_encoder[b as usize] = c;
            byte_decoder.insert(c, b as u8);
        }
        let eos_id = g
            .meta("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.parse().ok())
            .unwrap_or(151645);
        Tokenizer {
            tokens,
            token_to_id,
            merge_ranks,
            byte_encoder,
            byte_decoder,
            eos_id,
        }
    }

    pub fn special_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    fn bpe(&self, word: &str) -> Vec<String> {
        let mut parts: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        if parts.len() <= 1 {
            return parts;
        }
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..parts.len() - 1 {
                if let Some(&rank) = self
                    .merge_ranks
                    .get(&(parts[i].clone(), parts[i + 1].clone()))
                {
                    if best.is_none_or(|(r, _)| rank < r) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", parts[i], parts[i + 1]);
            parts.splice(i..i + 2, [merged]);
            if parts.len() == 1 {
                break;
            }
        }
        parts
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        for chunk in pretokenize(text) {
            let encoded: String = chunk
                .bytes()
                .map(|b| self.byte_encoder[b as usize])
                .collect();
            for piece in self.bpe(&encoded) {
                if let Some(&id) = self.token_to_id.get(&piece) {
                    ids.push(id);
                } else {
                    // Fallback: single bytes.
                    for c in piece.chars() {
                        if let Some(&id) = self.token_to_id.get(&c.to_string()) {
                            ids.push(id);
                        }
                    }
                }
            }
        }
        ids
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(token) = self.tokens.get(id as usize) {
                if token.starts_with("<|") && token.ends_with("|>") {
                    bytes.extend_from_slice(token.as_bytes());
                } else {
                    for c in token.chars() {
                        if let Some(&b) = self.byte_decoder.get(&c) {
                            bytes.push(b);
                        }
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Approximate Qwen2 pre-tokenization: contractions, words with
/// leading space, numbers (1-3 digits), punctuation runs, whitespace.
fn pretokenize(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut chunks = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let start = i;
        // Leading spaces attach to the following word/punct (max 1
        // space for words in GPT2 pattern; keep simple: attach all
        // but leave trailing whitespace run separate if at end).
        let mut spaces = 0;
        while i < chars.len() && chars[i] == ' ' {
            spaces += 1;
            i += 1;
        }
        if i >= chars.len() {
            chunks.push(chars[start..i].iter().collect());
            break;
        }
        if spaces > 1 {
            // Extra spaces form their own chunk(s); keep one attached.
            chunks.push(" ".repeat(spaces - 1));
        }
        let c = chars[i];
        if c.is_alphabetic() || c == '_' {
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
        } else if c.is_ascii_digit() {
            let mut count = 0;
            while i < chars.len() && chars[i].is_ascii_digit() && count < 3 {
                i += 1;
                count += 1;
            }
        } else if c.is_whitespace() {
            while i < chars.len() && chars[i].is_whitespace() && chars[i] != ' ' {
                i += 1;
            }
        } else {
            while i < chars.len()
                && !chars[i].is_alphanumeric()
                && !chars[i].is_whitespace()
                && chars[i] != '_'
            {
                i += 1;
            }
        }
        let chunk_start = if spaces > 1 {
            start + spaces - 1
        } else {
            start
        };
        chunks.push(chars[chunk_start..i].iter().collect());
    }
    chunks
        .into_iter()
        .filter(|c: &String| !c.is_empty())
        .collect()
}

// ---------- Model ----------

/// Row-major matrix quantized to Q8_0 blocks (34 bytes / 32 weights):
/// half the bytes of f16 and int8 maddubs dots instead of scalar
/// f16 conversion, which dominated the first engine version.
#[derive(Clone, Copy)]
struct SyncPtr(*mut f32);
// SAFETY: used only with disjoint per-worker ranges.
unsafe impl Sync for SyncPtr {}
unsafe impl Send for SyncPtr {}

impl SyncPtr {
    fn get(&self) -> *mut f32 {
        self.0
    }
}

struct Mat {
    rows: usize,
    cols: usize,
    data: Vec<u8>, // rows * (cols/32) * 34
    block_sums: Vec<i32>,
}

impl Mat {
    #[cfg(test)]
    fn from_f32(rows: usize, cols: usize, values: &[f32]) -> Mat {
        Mat::from_rows(rows, cols, |r| values[r * cols..(r + 1) * cols].to_vec())
    }

    /// Row-streaming constructor: avoids materializing the whole
    /// dequantized f32 matrix (embedding alone was ~933 MB transient).
    fn from_rows(rows: usize, cols: usize, mut row_fn: impl FnMut(usize) -> Vec<f32>) -> Mat {
        assert_eq!(cols % 32, 0);
        let blocks = cols / 32;
        let mut data = vec![0u8; rows * blocks * 34];
        let mut block_sums = vec![0i32; rows * blocks];
        for r in 0..rows {
            let row_values = row_fn(r);
            for b in 0..blocks {
                let chunk = &row_values[b * 32..(b + 1) * 32];
                let amax = chunk.iter().fold(0f32, |m, v| m.max(v.abs()));
                let d = amax / 127.0;
                let off = (r * blocks + b) * 34;
                data[off..off + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                let mut sum = 0i32;
                for j in 0..32 {
                    let q = if d > 0.0 {
                        (chunk[j] / d).round().clamp(-127.0, 127.0) as i8
                    } else {
                        0
                    };
                    data[off + 2 + j] = q as u8;
                    sum += q as i32;
                }
                block_sums[r * blocks + b] = sum;
            }
        }
        Mat {
            rows,
            cols,
            data,
            block_sums,
        }
    }

    fn row_f32(&self, row: usize) -> Vec<f32> {
        let blocks = self.cols / 32;
        let mut out = vec![0f32; self.cols];
        for b in 0..blocks {
            let off = (row * blocks + b) * 34;
            let d = f16_to_f32(u16::from_le_bytes([self.data[off], self.data[off + 1]]));
            for j in 0..32 {
                out[b * 32 + j] = self.data[off + 2 + j] as i8 as f32 * d;
            }
        }
        out
    }

    fn quantize_input(x: &[f32]) -> (Vec<u8>, Vec<f32>) {
        // u8 biased by +128 for maddubs (unsigned x signed),
        // correction -128 * sum(wq) per block.
        let blocks = x.len() / 32;
        let mut xq = vec![0u8; x.len()];
        let mut xscales = vec![0f32; blocks];
        for b in 0..blocks {
            let chunk = &x[b * 32..(b + 1) * 32];
            let amax = chunk.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            xscales[b] = d;
            for j in 0..32 {
                let q = if d > 0.0 {
                    (chunk[j] / d).round().clamp(-127.0, 127.0) as i32
                } else {
                    0
                };
                xq[b * 32 + j] = (q + 128) as u8;
            }
        }
        (xq, xscales)
    }

    fn matvec(&self, x: &[f32], threads: usize) -> Vec<f32> {
        let blocks = self.cols / 32;
        let (xq, xscales) = Self::quantize_input(x);
        let mut out = vec![0f32; self.rows];
        let chunk_rows = self.rows.div_ceil(threads.max(1));
        let out_ptr = SyncPtr(out.as_mut_ptr());
        crate::pool::parallel(threads, &|worker| {
            let start = worker * chunk_rows;
            let end = (start + chunk_rows).min(self.rows);
            for row in start..end {
                // SAFETY: each worker writes a disjoint row range.
                unsafe {
                    *out_ptr.get().add(row) =
                        q8_row_dot(&self.data, &self.block_sums, row, blocks, &xq, &xscales);
                }
            }
        });
        out
    }
}

/// Q4_0 matrix for the LM head: half the bytes of Q8_0, and the
/// head is the single biggest matvec per token (vocab x hidden).
struct MatQ4 {
    rows: usize,
    cols: usize,
    data: Vec<u8>,
}

impl MatQ4 {
    #[cfg(test)]
    fn from_f32(rows: usize, cols: usize, values: &[f32]) -> MatQ4 {
        MatQ4::from_rows(rows, cols, |r| values[r * cols..(r + 1) * cols].to_vec())
    }

    fn from_rows(rows: usize, cols: usize, mut row_fn: impl FnMut(usize) -> Vec<f32>) -> MatQ4 {
        let row_bytes = cols / 32 * 18;
        let mut data = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            let row_values = row_fn(r);
            for b in 0..cols / 32 {
                quantize_q4_0(
                    &row_values[b * 32..(b + 1) * 32],
                    &mut data[r * row_bytes + b * 18..r * row_bytes + (b + 1) * 18],
                );
            }
        }
        MatQ4 { rows, cols, data }
    }

    /// Repack Q4_0 blocks into GPU packed layout: sequential
    /// nibbles (u32 per 8 values) + separate f16 scales.
    fn to_packed(&self) -> (Vec<u8>, Vec<u16>) {
        let blocks = self.cols / 32;
        let row_bytes = blocks * 18;
        let mut packed = vec![0u8; self.rows * self.cols / 2];
        let mut scales = vec![0u16; self.rows * blocks];
        for r in 0..self.rows {
            for b in 0..blocks {
                let off = r * row_bytes + b * 18;
                scales[r * blocks + b] = u16::from_le_bytes([self.data[off], self.data[off + 1]]);
                // Q4_0 byte j holds values j (low) and j+16 (high).
                for j in 0..16 {
                    let byte = self.data[off + 2 + j];
                    let base = r * (self.cols / 2) + b * 16;
                    packed[base + j / 2] |= (byte & 0x0f) << ((j % 2) * 4);
                    packed[base + 8 + j / 2] |= (byte >> 4) << ((j % 2) * 4);
                }
            }
        }
        (packed, scales)
    }

    fn matvec_rows(&self, x: &[f32], start: usize, end: usize, threads: usize) -> Vec<f32> {
        let q8x = converter::Q8Input::quantize(x);
        let row_bytes = self.cols / 32 * 18;
        let count = end.saturating_sub(start);
        let mut out = vec![0f32; count];
        if count == 0 {
            return out;
        }
        let chunk_rows = count.div_ceil(threads.max(1));
        let out_ptr = SyncPtr(out.as_mut_ptr());
        crate::pool::parallel(threads, &|worker| {
            let s = start + worker * chunk_rows;
            let e = (s + chunk_rows).min(end);
            let mut row = s;
            while row < e {
                // SAFETY: disjoint row ranges per worker.
                unsafe {
                    if row + 1 < e {
                        let (a, b) = converter::q4_dot_q8_pair(
                            &self.data[row * row_bytes..(row + 1) * row_bytes],
                            &self.data[(row + 1) * row_bytes..(row + 2) * row_bytes],
                            &q8x,
                        );
                        *out_ptr.get().add(row - start) = a;
                        *out_ptr.get().add(row + 1 - start) = b;
                        row += 2;
                    } else {
                        *out_ptr.get().add(row - start) = converter::q4_dot_q8(
                            &self.data[row * row_bytes..(row + 1) * row_bytes],
                            &q8x,
                        );
                        row += 1;
                    }
                }
            }
        });
        out
    }

    fn matvec(&self, x: &[f32], threads: usize) -> Vec<f32> {
        let q8x = converter::Q8Input::quantize(x);
        let row_bytes = self.cols / 32 * 18;
        let mut out = vec![0f32; self.rows];
        let chunk_rows = self.rows.div_ceil(threads.max(1));
        let out_ptr = SyncPtr(out.as_mut_ptr());
        crate::pool::parallel(threads, &|worker| {
            let start = worker * chunk_rows;
            let end = (start + chunk_rows).min(self.rows);
            let mut row = start;
            while row < end {
                // SAFETY: each worker writes a disjoint row range.
                unsafe {
                    if row + 1 < end {
                        let (a, b) = converter::q4_dot_q8_pair(
                            &self.data[row * row_bytes..(row + 1) * row_bytes],
                            &self.data[(row + 1) * row_bytes..(row + 2) * row_bytes],
                            &q8x,
                        );
                        *out_ptr.get().add(row) = a;
                        *out_ptr.get().add(row + 1) = b;
                        row += 2;
                    } else {
                        *out_ptr.get().add(row) = converter::q4_dot_q8(
                            &self.data[row * row_bytes..(row + 1) * row_bytes],
                            &q8x,
                        );
                        row += 1;
                    }
                }
            }
        });
        out
    }
}

fn q8_row_dot(
    data: &[u8],
    block_sums: &[i32],
    row: usize,
    blocks: usize,
    xq: &[u8],
    xscales: &[f32],
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { q8_row_dot_avx2(data, block_sums, row, blocks, xq, xscales) };
        }
    }
    let mut acc = 0f32;
    for b in 0..blocks {
        let off = (row * blocks + b) * 34;
        let d = f16_to_f32(u16::from_le_bytes([data[off], data[off + 1]]));
        let mut sum = 0i32;
        for j in 0..32 {
            sum += xq[b * 32 + j] as i32 * data[off + 2 + j] as i8 as i32;
        }
        acc += d * xscales[b] * (sum - 128 * block_sums[row * blocks + b]) as f32;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q8_row_dot_avx2(
    data: &[u8],
    block_sums: &[i32],
    row: usize,
    blocks: usize,
    xq: &[u8],
    xscales: &[f32],
) -> f32 {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    for b in 0..blocks {
        let off = (row * blocks + b) * 34;
        let d = f16_to_f32(u16::from_le_bytes([data[off], data[off + 1]]));
        let w = _mm256_loadu_si256(data.as_ptr().add(off + 2) as *const __m256i);
        let x = _mm256_loadu_si256(xq.as_ptr().add(b * 32) as *const __m256i);
        let pairs = _mm256_maddubs_epi16(x, w);
        let quads = _mm256_madd_epi16(pairs, ones16);
        let scale = d * xscales[b];
        acc = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(quads), acc);
        acc = _mm256_add_ps(
            acc,
            _mm256_set_ps(
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                -128.0 * scale * block_sums[row * blocks + b] as f32,
            ),
        );
    }
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehl_ps(sum, sum);
    let sums = _mm_add_ps(sum, shuf);
    let shuf2 = _mm_shuffle_ps(sums, sums, 1);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

enum AttnMat {
    Q4(MatQ4),
    Q8(Mat),
}

impl AttnMat {
    fn matvec(&self, x: &[f32], threads: usize) -> Vec<f32> {
        match self {
            AttnMat::Q4(m) => m.matvec(x, threads),
            AttnMat::Q8(m) => m.matvec(x, threads),
        }
    }
}

/// Q, K and V share one input, so run them as a single parallel
/// dispatch over the concatenated row space instead of three
/// scoped spawns that each re-quantize the same input. K/V are
/// small (kv_heads * head_dim rows), so their separate spawns
/// were mostly overhead. Same row dots, same results.
/// TILEGGUF_FUSE_QKV=0 restores the three-dispatch path for A/B.
fn matvec_qkv(
    wq: &AttnMat,
    wk: &AttnMat,
    wv: &AttnMat,
    x: &[f32],
    threads: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    if std::env::var("TILEGGUF_FUSE_QKV").is_ok_and(|v| v == "0") {
        return (
            wq.matvec(x, threads),
            wk.matvec(x, threads),
            wv.matvec(x, threads),
        );
    }
    matvec_qkv_fused(wq, wk, wv, x, threads)
}

fn matvec_qkv_fused(
    wq: &AttnMat,
    wk: &AttnMat,
    wv: &AttnMat,
    x: &[f32],
    threads: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    match (wq, wk, wv) {
        (AttnMat::Q4(q), AttnMat::Q4(k), AttnMat::Q4(v)) => {
            let q8x = converter::Q8Input::quantize(x);
            let mats = [q, k, v];
            let total = q.rows + k.rows + v.rows;
            let mut out = vec![0f32; total];
            let chunk = total.div_ceil(threads.max(1));
            let out_ptr = SyncPtr(out.as_mut_ptr());
            crate::pool::parallel(threads, &|worker| {
                let start = worker * chunk;
                let end = (start + chunk).min(total);
                for global in start..end {
                    let (mat, row) = if global < mats[0].rows {
                        (mats[0], global)
                    } else if global < mats[0].rows + mats[1].rows {
                        (mats[1], global - mats[0].rows)
                    } else {
                        (mats[2], global - mats[0].rows - mats[1].rows)
                    };
                    let row_bytes = mat.cols / 32 * 18;
                    // SAFETY: disjoint row ranges per worker.
                    unsafe {
                        *out_ptr.get().add(global) = converter::q4_dot_q8(
                            &mat.data[row * row_bytes..(row + 1) * row_bytes],
                            &q8x,
                        );
                    }
                }
            });
            let v_out = out.split_off(q.rows + k.rows);
            let k_out = out.split_off(q.rows);
            (out, k_out, v_out)
        }
        (AttnMat::Q8(q), AttnMat::Q8(k), AttnMat::Q8(v)) => {
            let (xq, xscales) = Mat::quantize_input(x);
            let mats = [q, k, v];
            let total = q.rows + k.rows + v.rows;
            let mut out = vec![0f32; total];
            let chunk = total.div_ceil(threads.max(1));
            let out_ptr = SyncPtr(out.as_mut_ptr());
            crate::pool::parallel(threads, &|worker| {
                let start = worker * chunk;
                let end = (start + chunk).min(total);
                for global in start..end {
                    let (mat, row) = if global < mats[0].rows {
                        (mats[0], global)
                    } else if global < mats[0].rows + mats[1].rows {
                        (mats[1], global - mats[0].rows)
                    } else {
                        (mats[2], global - mats[0].rows - mats[1].rows)
                    };
                    // SAFETY: disjoint row ranges per worker.
                    unsafe {
                        *out_ptr.get().add(global) = q8_row_dot(
                            &mat.data,
                            &mat.block_sums,
                            row,
                            mat.cols / 32,
                            &xq,
                            &xscales,
                        );
                    }
                }
            });
            let v_out = out.split_off(q.rows + k.rows);
            let k_out = out.split_off(q.rows);
            (out, k_out, v_out)
        }
        _ => (
            wq.matvec(x, threads),
            wk.matvec(x, threads),
            wv.matvec(x, threads),
        ),
    }
}

struct Layer {
    attn_norm: Vec<f32>,
    wq: AttnMat,
    wk: AttnMat,
    wv: AttnMat,
    wo: AttnMat,
    bq: Vec<f32>,
    bk: Vec<f32>,
    bv: Vec<f32>,
    ffn_norm: Vec<f32>,
    // FFN from GGUF when no .ggt supplied.
    ffn: Option<(Mat, Mat, Mat)>,
}

pub static PROFILE_ATTN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROFILE_FFN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROFILE_QKV_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROFILE_SCORES_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROFILE_O_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROFILE_HEAD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn profile_add(counter: &std::sync::atomic::AtomicU64, started: std::time::Instant) {
    if std::env::var("TILEGGUF_PROFILE").is_ok_and(|v| v == "1") {
        counter.fetch_add(
            started.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

static STOP_REQUESTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn request_stop() {
    STOP_REQUESTED.store(true, std::sync::atomic::Ordering::Relaxed);
}

pub fn reset_stop() {
    STOP_REQUESTED.store(false, std::sync::atomic::Ordering::Relaxed);
}

fn stop_requested() -> bool {
    STOP_REQUESTED.load(std::sync::atomic::Ordering::Relaxed)
}

pub struct Model {
    pub tokenizer: Tokenizer,
    hidden: usize,
    layers: Vec<Layer>,
    kv_heads: usize,
    heads: usize,
    head_dim: usize,
    rope_base: f32,
    rms_eps: f32,
    embedding: Mat,
    lm_head: MatQ4,
    output_norm: Vec<f32>,
    ggt: Option<(GgtFile, Vec<Vec<u8>>)>,
    threads: usize,
    #[cfg(target_os = "linux")]
    gpu: Option<std::sync::Mutex<Box<crate::gpu::GpuMatvec>>>,
    #[cfg(target_os = "linux")]
    gpu_head: Option<usize>,
    #[cfg(target_os = "linux")]
    gpu_ffn: Option<Vec<(usize, usize, usize, usize)>>,
    #[cfg(target_os = "linux")]
    gpu_down_cpu: Option<Vec<MatQ4>>,
    // Per layer: [(matrix id, gpu rows); 4] for Q, K, V, O.
    #[cfg(target_os = "linux")]
    gpu_attn: Option<Vec<[(usize, usize); 4]>>,
}

fn read_tensor_raw(path: &Path, g: &GgufFile, t: &TensorInfo) -> io::Result<Vec<u8>> {
    let bytes = t
        .bytes()
        .ok_or_else(|| invalid(format!("tensor {} size unknown", t.name)))?;
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(g.data_start + t.offset))?;
    let mut raw = vec![0u8; bytes as usize];
    f.read_exact(&mut raw)?;
    Ok(raw)
}

impl Model {
    pub fn load(gguf_path: &Path, ggt_path: Option<&Path>, threads: usize) -> io::Result<Model> {
        let g = gguf::parse(gguf_path)?;
        let arch = g.meta("general.architecture").unwrap_or("");
        if !matches!(arch, "qwen2" | "llama") {
            return Err(invalid(format!(
                "engine supports qwen2/llama for now, got {arch}"
            )));
        }
        let p = arch; // metadata prefix
        let meta_usize =
            |key: &str, default: usize| g.meta(key).and_then(|v| v.parse().ok()).unwrap_or(default);
        let hidden = meta_usize(&format!("{p}.embedding_length"), 0);
        let layer_count = meta_usize(&format!("{p}.block_count"), 0);
        let heads = meta_usize(&format!("{p}.attention.head_count"), 0);
        let kv_heads = meta_usize(&format!("{p}.attention.head_count_kv"), heads);
        let head_dim = meta_usize(
            &format!("{p}.attention.key_length"),
            if heads > 0 { hidden / heads } else { 0 },
        );
        let rope_base: f32 = g
            .meta("qwen2.rope.freq_base")
            .and_then(|v| v.parse().ok())
            .unwrap_or(10000.0);
        let rms_eps: f32 = g
            .meta("qwen2.attention.layer_norm_rms_epsilon")
            .and_then(|v| v.parse().ok())
            .unwrap_or(1e-6);

        let find = |name: &str| -> io::Result<&TensorInfo> {
            g.tensors
                .iter()
                .find(|t| t.name == name)
                .ok_or_else(|| invalid(format!("missing tensor {name}")))
        };
        let load_vec = |name: &str| -> io::Result<Vec<f32>> {
            let t = find(name)?;
            let raw = read_tensor_raw(gguf_path, &g, t)?;
            dequantize(t.ggml_type, &raw, t.elements() as usize)
                .ok_or_else(|| invalid(format!("unsupported type for {name}")))
        };
        // GGUF dims are [cols, rows]; matrix row r is contiguous.
        // Stream rows through dequantization to keep peak RAM low.
        let load_rows = |name: &str| -> io::Result<(usize, usize, Vec<u8>, u32, usize)> {
            let t = find(name)?;
            if t.dims.len() != 2 {
                return Err(invalid(format!("{name} not 2D")));
            }
            let cols = t.dims[0] as usize;
            let rows = t.dims[1] as usize;
            let raw = read_tensor_raw(gguf_path, &g, t)?;
            let row_bytes = raw.len() / rows.max(1);
            Ok((rows, cols, raw, t.ggml_type, row_bytes))
        };
        let dequant_row = |raw: &[u8], ty: u32, cols: usize, row_bytes: usize, r: usize| {
            dequantize(ty, &raw[r * row_bytes..(r + 1) * row_bytes], cols).unwrap_or_default()
        };
        // TILEGGUF_ATTN=q8 restores Q8 attention for A/B testing.
        let attn_q8 = std::env::var("TILEGGUF_ATTN").is_ok_and(|v| v == "q8");
        let load_mat_q4 = |name: &str| -> io::Result<AttnMat> {
            let (rows, cols, raw, ty, row_bytes) = load_rows(name)?;
            Ok(if attn_q8 {
                AttnMat::Q8(Mat::from_rows(rows, cols, |r| {
                    dequant_row(&raw, ty, cols, row_bytes, r)
                }))
            } else {
                AttnMat::Q4(MatQ4::from_rows(rows, cols, |r| {
                    dequant_row(&raw, ty, cols, row_bytes, r)
                }))
            })
        };
        let load_mat = |name: &str| -> io::Result<Mat> {
            let (rows, cols, raw, ty, row_bytes) = load_rows(name)?;
            Ok(Mat::from_rows(rows, cols, |r| {
                dequant_row(&raw, ty, cols, row_bytes, r)
            }))
        };

        // Embedding stays Q8 for row lookup; LM head is Q4 (half
        // the bytes on the biggest per-token matvec). Some Qwen2
        // models (0.5B) have a separate output.weight; others
        // (1.5B) tie the head to the embedding.
        let (emb_rows, emb_cols, emb_raw, emb_ty, emb_row_bytes) = load_rows("token_embd.weight")?;
        let embedding = Mat::from_rows(emb_rows, emb_cols, |r| {
            dequant_row(&emb_raw, emb_ty, emb_cols, emb_row_bytes, r)
        });
        let lm_head = if g.tensors.iter().any(|t| t.name == "output.weight") {
            let (r, c, raw, ty, row_bytes) = load_rows("output.weight")?;
            MatQ4::from_rows(r, c, |row| dequant_row(&raw, ty, c, row_bytes, row))
        } else {
            MatQ4::from_rows(emb_rows, emb_cols, |r| {
                dequant_row(&emb_raw, emb_ty, emb_cols, emb_row_bytes, r)
            })
        };
        drop(emb_raw);
        let output_norm = load_vec("output_norm.weight")?;

        let ggt = match ggt_path {
            Some(p) => {
                let file = converter::open_ggt(p)?;
                let mut f = File::open(p)?;
                let mut raws = Vec::new();
                for dir in &file.layers {
                    f.seek(SeekFrom::Start(dir.offset))?;
                    let mut raw = vec![0u8; dir.tiles as usize * dir.tile_bytes as usize];
                    f.read_exact(&mut raw)?;
                    raws.push(raw);
                }
                Some((file, raws))
            }
            None => None,
        };

        let mut layers = Vec::with_capacity(layer_count);
        for i in 0..layer_count {
            let ffn = if ggt.is_none() {
                Some((
                    load_mat(&format!("blk.{i}.ffn_gate.weight"))?,
                    load_mat(&format!("blk.{i}.ffn_up.weight"))?,
                    load_mat(&format!("blk.{i}.ffn_down.weight"))?,
                ))
            } else {
                None
            };
            layers.push(Layer {
                attn_norm: load_vec(&format!("blk.{i}.attn_norm.weight"))?,
                wq: load_mat_q4(&format!("blk.{i}.attn_q.weight"))?,
                wk: load_mat_q4(&format!("blk.{i}.attn_k.weight"))?,
                wv: load_mat_q4(&format!("blk.{i}.attn_v.weight"))?,
                wo: load_mat_q4(&format!("blk.{i}.attn_output.weight"))?,
                bq: load_vec(&format!("blk.{i}.attn_q.bias")).unwrap_or_default(),
                bk: load_vec(&format!("blk.{i}.attn_k.bias")).unwrap_or_default(),
                bv: load_vec(&format!("blk.{i}.attn_v.bias")).unwrap_or_default(),
                ffn_norm: load_vec(&format!("blk.{i}.ffn_norm.weight"))?,
                ffn,
            });
        }

        #[cfg(target_os = "linux")]
        let (gpu, gpu_head, gpu_ffn, gpu_attn, gpu_down_cpu) =
            build_gpu(&lm_head, &ggt, hidden, &layers, threads);
        Ok(Model {
            tokenizer: Tokenizer::from_gguf(&g),
            hidden,
            layers,
            kv_heads,
            heads,
            head_dim,
            rope_base,
            rms_eps,
            embedding,
            lm_head,
            output_norm,
            ggt,
            threads: threads.max(1),
            #[cfg(target_os = "linux")]
            gpu,
            #[cfg(target_os = "linux")]
            gpu_head,
            #[cfg(target_os = "linux")]
            gpu_ffn,
            #[cfg(target_os = "linux")]
            gpu_down_cpu,
            #[cfg(target_os = "linux")]
            gpu_attn,
        })
    }

    fn rms_norm(&self, x: &[f32], weight: &[f32]) -> Vec<f32> {
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + self.rms_eps).sqrt();
        x.iter().zip(weight).map(|(v, w)| v / rms * w).collect()
    }

    fn apply_rope(&self, vec: &mut [f32], pos: usize, heads: usize) {
        if std::env::var("TILEGGUF_ROPE").is_ok_and(|v| v == "adjacent") {
            for h in 0..heads {
                let base = h * self.head_dim;
                for i in 0..self.head_dim / 2 {
                    let freq = 1.0 / self.rope_base.powf(2.0 * i as f32 / self.head_dim as f32);
                    let angle = pos as f32 * freq;
                    let (sin, cos) = angle.sin_cos();
                    let x0 = vec[base + 2 * i];
                    let x1 = vec[base + 2 * i + 1];
                    vec[base + 2 * i] = x0 * cos - x1 * sin;
                    vec[base + 2 * i + 1] = x0 * sin + x1 * cos;
                }
            }
            return;
        }
        // NEOX style: rotate pairs (i, i + head_dim/2).
        let half = self.head_dim / 2;
        for h in 0..heads {
            let base = h * self.head_dim;
            for i in 0..half {
                let freq = 1.0 / self.rope_base.powf(2.0 * i as f32 / self.head_dim as f32);
                let angle = pos as f32 * freq;
                let (sin, cos) = angle.sin_cos();
                let x0 = vec[base + i];
                let x1 = vec[base + i + half];
                vec[base + i] = x0 * cos - x1 * sin;
                vec[base + i + half] = x0 * sin + x1 * cos;
            }
        }
    }

    /// One forward step; kv cache grows by one position.
    pub fn forward(&self, token: u32, pos: usize, kv: &mut KvCache) -> Vec<f32> {
        let h = self.forward_hidden(token, pos, kv);
        let head_started = std::time::Instant::now();
        let logits = self
            .gpu_head_forward(&h)
            .unwrap_or_else(|| self.lm_head.matvec(&h, self.threads));
        profile_add(&PROFILE_HEAD_NS, head_started);
        logits
    }

    /// Forward up to the normed hidden state (before LM head).
    pub fn forward_hidden(&self, token: u32, pos: usize, kv: &mut KvCache) -> Vec<f32> {
        let hidden = self.hidden;
        let mut x: Vec<f32> = self.embedding.row_f32(token as usize);

        for (li, layer) in self.layers.iter().enumerate() {
            let attn_started = std::time::Instant::now();
            // Attention block.
            let h = self.rms_norm(&x, &layer.attn_norm);
            let qkv_started = std::time::Instant::now();
            let (mut q, mut k, mut v) = self
                .gpu_qkv_forward(li, layer, &h)
                .unwrap_or_else(|| matvec_qkv(&layer.wq, &layer.wk, &layer.wv, &h, self.threads));
            for (dst, b) in q.iter_mut().zip(&layer.bq) {
                *dst += b;
            }
            for (dst, b) in k.iter_mut().zip(&layer.bk) {
                *dst += b;
            }
            for (dst, b) in v.iter_mut().zip(&layer.bv) {
                *dst += b;
            }
            self.apply_rope(&mut q, pos, self.heads);
            self.apply_rope(&mut k, pos, self.kv_heads);
            kv.push(li, &k, &v);
            profile_add(&PROFILE_QKV_NS, qkv_started);
            let scores_started = std::time::Instant::now();

            let group = self.heads / self.kv_heads;
            let scale = 1.0 / (self.head_dim as f32).sqrt();
            let mut attn_out = vec![0f32; hidden];
            for head in 0..self.heads {
                let kv_head = head / group;
                let q_head = &q[head * self.head_dim..(head + 1) * self.head_dim];
                let seq = kv.len(li);
                let mut scores = vec![0f32; seq];
                for t in 0..seq {
                    let k_vec = kv.k(li, t, kv_head, self.head_dim);
                    scores[t] = q_head.iter().zip(k_vec).map(|(a, b)| a * b).sum::<f32>() * scale;
                }
                let max = scores.iter().fold(f32::MIN, |m, s| m.max(*s));
                let mut sum = 0f32;
                for s in scores.iter_mut() {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                for s in scores.iter_mut() {
                    *s /= sum;
                }
                for t in 0..seq {
                    let v_vec = kv.v(li, t, kv_head, self.head_dim);
                    for d in 0..self.head_dim {
                        attn_out[head * self.head_dim + d] += scores[t] * v_vec[d];
                    }
                }
            }
            profile_add(&PROFILE_SCORES_NS, scores_started);
            let o_started = std::time::Instant::now();
            let projected = self
                .gpu_o_forward(li, layer, &attn_out)
                .unwrap_or_else(|| layer.wo.matvec(&attn_out, self.threads));
            for i in 0..hidden {
                x[i] += projected[i];
            }
            profile_add(&PROFILE_O_NS, o_started);

            profile_add(&PROFILE_ATTN_NS, attn_started);
            let ffn_started = std::time::Instant::now();
            // FFN block.
            let h = self.rms_norm(&x, &layer.ffn_norm);
            let ffn_out = if let Some(out) = self.gpu_ffn_forward(li, &h) {
                out
            } else if let Some((ggt, raws)) = &self.ggt {
                converter::ffn_tiles_single(
                    &raws[li],
                    &h,
                    hidden,
                    ggt.tile_neurons,
                    ggt.layers[li].tiles as usize,
                    self.threads,
                    ggt.version,
                )
            } else {
                let (gate, up, down) = layer.ffn.as_ref().unwrap();
                let g = gate.matvec(&h, self.threads);
                let u = up.matvec(&h, self.threads);
                let a: Vec<f32> = g
                    .iter()
                    .zip(&u)
                    .map(|(gv, uv)| gv / (1.0 + (-gv).exp()) * uv)
                    .collect();
                // down dims [intermediate, hidden]: rows=hidden.
                down.matvec(&a, self.threads)
            };
            for i in 0..hidden {
                x[i] += ffn_out[i];
            }
            profile_add(&PROFILE_FFN_NS, ffn_started);
        }

        self.rms_norm(&x, &self.output_norm)
    }

    #[cfg(target_os = "linux")]
    fn gpu_head_argmax(&self, h: &[f32]) -> Option<u32> {
        let (gpu, id) = (self.gpu.as_ref()?, self.gpu_head?);
        let head_started = std::time::Instant::now();
        let out = gpu.lock().unwrap().matvec_argmax(id, h).ok();
        profile_add(&PROFILE_HEAD_NS, head_started);
        out
    }

    #[cfg(not(target_os = "linux"))]
    fn gpu_head_argmax(&self, _h: &[f32]) -> Option<u32> {
        None
    }

    #[cfg(target_os = "linux")]
    fn gpu_qkv_forward(
        &self,
        layer_idx: usize,
        layer: &Layer,
        h: &[f32],
    ) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let gpu = self.gpu.as_ref()?;
        let ids = self.gpu_attn.as_ref()?[layer_idx];
        let (wq, wk, wv) = match (&layer.wq, &layer.wk, &layer.wv) {
            (AttnMat::Q4(q), AttnMat::Q4(k), AttnMat::Q4(v)) => (q, k, v),
            _ => return None,
        };
        let mut gpu = gpu.lock().unwrap();
        gpu.submit(0, ids[0].0, h).ok()?;
        gpu.submit(1, ids[1].0, h).ok()?;
        // CPU remainder rows while GPU works.
        let mut q_tail = wq.matvec_rows(h, ids[0].1, wq.rows, self.threads);
        let mut k_tail = wk.matvec_rows(h, ids[1].1, wk.rows, self.threads);
        let mut v_tail = wv.matvec_rows(h, ids[2].1, wv.rows, self.threads);
        let mut q = vec![0f32; ids[0].1];
        let mut k = vec![0f32; ids[1].1];
        let mut v = vec![0f32; ids[2].1];
        gpu.wait(0, &mut q).ok()?;
        gpu.wait(1, &mut k).ok()?;
        gpu.matvec(ids[2].0, h, &mut v).ok()?;
        q.append(&mut q_tail);
        k.append(&mut k_tail);
        v.append(&mut v_tail);
        Some((q, k, v))
    }

    #[cfg(not(target_os = "linux"))]
    fn gpu_qkv_forward(
        &self,
        _layer_idx: usize,
        _layer: &Layer,
        _h: &[f32],
    ) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        None
    }

    #[cfg(target_os = "linux")]
    fn gpu_o_forward(&self, layer_idx: usize, layer: &Layer, x: &[f32]) -> Option<Vec<f32>> {
        let gpu = self.gpu.as_ref()?;
        let ids = self.gpu_attn.as_ref()?[layer_idx];
        let wo = match &layer.wo {
            AttnMat::Q4(m) => m,
            _ => return None,
        };
        let mut gpu = gpu.lock().unwrap();
        gpu.submit(0, ids[3].0, x).ok()?;
        let mut tail = wo.matvec_rows(x, ids[3].1, wo.rows, self.threads);
        let mut out = vec![0f32; ids[3].1];
        gpu.wait(0, &mut out).ok()?;
        out.append(&mut tail);
        Some(out)
    }

    #[cfg(not(target_os = "linux"))]
    fn gpu_o_forward(&self, _layer_idx: usize, _layer: &Layer, _x: &[f32]) -> Option<Vec<f32>> {
        None
    }

    #[cfg(target_os = "linux")]
    fn gpu_head_forward(&self, h: &[f32]) -> Option<Vec<f32>> {
        let (gpu, id) = (self.gpu.as_ref()?, self.gpu_head?);
        let mut logits = vec![0f32; self.lm_head.rows];
        gpu.lock().unwrap().matvec(id, h, &mut logits).ok()?;
        Some(logits)
    }

    #[cfg(not(target_os = "linux"))]
    fn gpu_head_forward(&self, _h: &[f32]) -> Option<Vec<f32>> {
        None
    }

    #[cfg(target_os = "linux")]
    fn gpu_ffn_forward(&self, layer: usize, h: &[f32]) -> Option<Vec<f32>> {
        let gpu = self.gpu.as_ref()?;
        let (gate_id, up_id, down_id, gpu_neurons) = self.gpu_ffn.as_ref()?[layer];
        let (ggt, raws) = self.ggt.as_ref()?;
        let mut gu = vec![0f32; gpu_neurons * 2];
        let mut out = vec![0f32; self.hidden];
        let mut gpu = gpu.lock().unwrap();
        // Queue GPU gate+up, then compute the CPU tile share
        // while the GPU works: unified CPU+GPU in parallel.
        let t0 = std::time::Instant::now();
        let _ = up_id;
        gpu.submit(0, gate_id, h).ok()?;
        let t_submit = t0.elapsed();
        let gpu_tiles = gpu_neurons / ggt.tile_neurons;
        let cpu_out = converter::ffn_tiles_range(
            &raws[layer],
            h,
            self.hidden,
            ggt.tile_neurons,
            gpu_tiles,
            ggt.layers[layer].tiles as usize,
            self.threads,
            ggt.version,
        );
        let t_cpu = t0.elapsed();
        gpu.wait(0, &mut gu).ok()?;
        let (g, u) = gu.split_at(gpu_neurons);
        let t_wait = t0.elapsed();
        let skip_a: f32 = std::env::var("TILEGGUF_SKIP_A")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.03);
        let a: Vec<f32> = g
            .iter()
            .zip(u)
            .map(|(gv, uv)| {
                let act = gv / (1.0 + (-gv).exp()) * uv;
                if act.abs() < skip_a {
                    0.0
                } else {
                    act
                }
            })
            .collect();
        let t_act = t0.elapsed();
        // CPU helps with down-projection rows while GPU runs its
        // share: CPU was idle during GPU down.
        let down_cpu_frac: f32 = std::env::var("TILEGGUF_GPU_DOWN_CPU")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0);
        let hidden = out.len();
        let gpu_rows = ((hidden as f32) * (1.0 - down_cpu_frac.clamp(0.0, 0.9))) as usize;
        if gpu_rows < hidden {
            if let Some(down_cpu) = self.gpu_down_cpu.as_ref().map(|v| &v[layer]) {
                gpu.submit_rows(0, down_id, &a, gpu_rows).ok()?;
                let tail = down_cpu.matvec_rows(&a, gpu_rows, hidden, self.threads);
                gpu.wait(0, &mut out[..gpu_rows]).ok()?;
                out[gpu_rows..].copy_from_slice(&tail);
            } else {
                gpu.matvec(down_id, &a, &mut out).ok()?;
            }
        } else {
            gpu.matvec(down_id, &a, &mut out).ok()?;
        }
        if std::env::var("TILEGGUF_PROFILE_FFN").is_ok_and(|v| v == "1") {
            eprintln!(
                "ffn layer {layer}: submit {:.2}ms cpu+queue {:.2}ms wait {:.2}ms act {:.2}ms down {:.2}ms",
                t_submit.as_secs_f64() * 1e3,
                (t_cpu - t_submit).as_secs_f64() * 1e3,
                (t_wait - t_cpu).as_secs_f64() * 1e3,
                (t_act - t_wait).as_secs_f64() * 1e3,
                (t0.elapsed() - t_act).as_secs_f64() * 1e3,
            );
        }
        for (o, c) in out.iter_mut().zip(&cpu_out) {
            *o += c;
        }
        Some(out)
    }

    #[cfg(not(target_os = "linux"))]
    fn gpu_ffn_forward(&self, _layer: usize, _h: &[f32]) -> Option<Vec<f32>> {
        None
    }

    /// Batched forward for speculative verification: attention
    /// runs per token (KV appends in order), FFN and LM head
    /// read their weights once for the whole batch on GPU.
    pub fn forward_batch(&self, tokens: &[u32], pos: usize, kv: &mut KvCache) -> Vec<Vec<f32>> {
        let hidden = self.hidden;
        let batch = tokens.len();
        let mut xs: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| self.embedding.row_f32(t as usize))
            .collect();
        for (li, layer) in self.layers.iter().enumerate() {
            // Attention per token.
            for (i, x) in xs.iter_mut().enumerate() {
                let h = self.rms_norm(x, &layer.attn_norm);
                let (mut q, mut k, mut v) =
                    matvec_qkv(&layer.wq, &layer.wk, &layer.wv, &h, self.threads);
                for (dst, b) in q.iter_mut().zip(&layer.bq) {
                    *dst += b;
                }
                for (dst, b) in k.iter_mut().zip(&layer.bk) {
                    *dst += b;
                }
                for (dst, b) in v.iter_mut().zip(&layer.bv) {
                    *dst += b;
                }
                self.apply_rope(&mut q, pos + i, self.heads);
                self.apply_rope(&mut k, pos + i, self.kv_heads);
                kv.push(li, &k, &v);
                let group = self.heads / self.kv_heads;
                let scale = 1.0 / (self.head_dim as f32).sqrt();
                let mut attn_out = vec![0f32; hidden];
                for head in 0..self.heads {
                    let kv_head = head / group;
                    let q_head = &q[head * self.head_dim..(head + 1) * self.head_dim];
                    let seq = kv.len(li);
                    let mut scores = vec![0f32; seq];
                    for t in 0..seq {
                        let k_vec = kv.k(li, t, kv_head, self.head_dim);
                        scores[t] =
                            q_head.iter().zip(k_vec).map(|(a, b)| a * b).sum::<f32>() * scale;
                    }
                    let max = scores.iter().fold(f32::MIN, |m, s| m.max(*s));
                    let mut sum = 0f32;
                    for sc in scores.iter_mut() {
                        *sc = (*sc - max).exp();
                        sum += *sc;
                    }
                    for sc in scores.iter_mut() {
                        *sc /= sum;
                    }
                    for t in 0..seq {
                        let v_vec = kv.v(li, t, kv_head, self.head_dim);
                        for d in 0..self.head_dim {
                            attn_out[head * self.head_dim + d] += scores[t] * v_vec[d];
                        }
                    }
                }
                let projected = layer.wo.matvec(&attn_out, self.threads);
                for j in 0..hidden {
                    x[j] += projected[j];
                }
            }
            // FFN batch.
            let hs: Vec<Vec<f32>> = xs
                .iter()
                .map(|x| self.rms_norm(x, &layer.ffn_norm))
                .collect();
            let outs = self.gpu_ffn_batch(li, &hs).unwrap_or_else(|| {
                if let Some((ggt, raws)) = &self.ggt {
                    return converter::ffn_tiles_batch(
                        &raws[li],
                        &hs,
                        hidden,
                        ggt.tile_neurons,
                        ggt.layers[li].tiles as usize,
                        self.threads,
                        ggt.version,
                    );
                }
                hs.iter()
                    .map(|h| {
                        if false {
                            unreachable!()
                        } else {
                            let (gate, up, down) = layer.ffn.as_ref().unwrap();
                            let g = gate.matvec(h, self.threads);
                            let u = up.matvec(h, self.threads);
                            let a: Vec<f32> = g
                                .iter()
                                .zip(&u)
                                .map(|(gv, uv)| gv / (1.0 + (-gv).exp()) * uv)
                                .collect();
                            down.matvec(&a, self.threads)
                        }
                    })
                    .collect()
            });
            for (x, out) in xs.iter_mut().zip(&outs) {
                for j in 0..hidden {
                    x[j] += out[j];
                }
            }
            let _ = batch;
        }
        let hs: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| self.rms_norm(x, &self.output_norm))
            .collect();
        self.gpu_head_batch(&hs).unwrap_or_else(|| {
            hs.iter()
                .map(|h| self.lm_head.matvec(h, self.threads))
                .collect()
        })
    }

    #[cfg(target_os = "linux")]
    fn gpu_ffn_batch(&self, layer: usize, hs: &[Vec<f32>]) -> Option<Vec<Vec<f32>>> {
        let gpu = self.gpu.as_ref()?;
        let (gate_id, up_id, down_id, gpu_neurons) = self.gpu_ffn.as_ref()?[layer];
        let (ggt, raws) = self.ggt.as_ref()?;
        let batch = hs.len();
        let flat: Vec<f32> = hs.iter().flat_map(|h| h.iter().copied()).collect();
        let mut gu = vec![0f32; batch * gpu_neurons * 2];
        let mut out = vec![0f32; batch * self.hidden];
        let mut gpu = gpu.lock().unwrap();
        let _ = up_id;
        gpu.matvec_batch(gate_id, &flat, &mut gu, batch).ok()?;
        let skip_a: f32 = std::env::var("TILEGGUF_SKIP_A")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.03);
        let mut a = vec![0f32; batch * gpu_neurons];
        for t in 0..batch {
            let (g, u) = gu[t * gpu_neurons * 2..(t + 1) * gpu_neurons * 2].split_at(gpu_neurons);
            for i in 0..gpu_neurons {
                let act = g[i] / (1.0 + (-g[i]).exp()) * u[i];
                a[t * gpu_neurons + i] = if act.abs() < skip_a { 0.0 } else { act };
            }
        }
        gpu.matvec_batch(down_id, &a, &mut out, batch).ok()?;
        drop(gpu);
        let gpu_tiles = gpu_neurons / ggt.tile_neurons;
        let mut outs: Vec<Vec<f32>> = out.chunks(self.hidden).map(|c| c.to_vec()).collect();
        for (i, h) in hs.iter().enumerate() {
            let cpu_out = converter::ffn_tiles_range(
                &raws[layer],
                h,
                self.hidden,
                ggt.tile_neurons,
                gpu_tiles,
                ggt.layers[layer].tiles as usize,
                self.threads,
                ggt.version,
            );
            for (o, c) in outs[i].iter_mut().zip(&cpu_out) {
                *o += c;
            }
        }
        Some(outs)
    }

    #[cfg(not(target_os = "linux"))]
    fn gpu_ffn_batch(&self, _layer: usize, _hs: &[Vec<f32>]) -> Option<Vec<Vec<f32>>> {
        None
    }

    #[cfg(target_os = "linux")]
    fn gpu_head_batch(&self, hs: &[Vec<f32>]) -> Option<Vec<Vec<f32>>> {
        let (gpu, id) = (self.gpu.as_ref()?, self.gpu_head?);
        let batch = hs.len();
        let flat: Vec<f32> = hs.iter().flat_map(|h| h.iter().copied()).collect();
        let mut out = vec![0f32; batch * self.lm_head.rows];
        gpu.lock()
            .unwrap()
            .matvec_batch(id, &flat, &mut out, batch)
            .ok()?;
        Some(out.chunks(self.lm_head.rows).map(|c| c.to_vec()).collect())
    }

    #[cfg(not(target_os = "linux"))]
    fn gpu_head_batch(&self, _hs: &[Vec<f32>]) -> Option<Vec<Vec<f32>>> {
        None
    }

    /// Perplexity of `ids` under the model (teacher forcing).
    pub fn perplexity(&self, ids: &[u32]) -> f64 {
        let mut kv = KvCache::new(self.layers.len(), self.kv_heads * self.head_dim);
        let mut nll = 0f64;
        let mut count = 0usize;
        for (pos, &token) in ids.iter().enumerate() {
            let logits = self.forward(token, pos, &mut kv);
            if pos + 1 < ids.len() {
                let target = ids[pos + 1] as usize;
                let max = logits.iter().fold(f32::MIN, |m, v| m.max(*v));
                let sum: f64 = logits.iter().map(|v| (*v - max).exp() as f64).sum();
                nll += -((logits[target] - max) as f64 - sum.ln());
                count += 1;
            }
        }
        (nll / count.max(1) as f64).exp()
    }

    pub fn generate(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        temperature: f32,
        mut on_token: impl FnMut(u32),
    ) -> Vec<u32> {
        // Greedy fast path: GPU LM head + argmax, no logits copy.
        if temperature == 0.0
            && !std::env::var("TILEGGUF_SPEC").is_ok_and(|v| v == "1")
            && !std::env::var("TILEGGUF_ARGMAX").is_ok_and(|v| v == "0")
        {
            let mut kv = KvCache::new(self.layers.len(), self.kv_heads * self.head_dim);
            let mut hidden = Vec::new();
            for (pos, &token) in prompt_ids.iter().enumerate() {
                hidden = self.forward_hidden(token, pos, &mut kv);
            }
            if let Some(mut next) = self.gpu_head_argmax(&hidden) {
                let mut generated = Vec::new();
                let mut pos = prompt_ids.len();
                while generated.len() < max_tokens {
                    if next == self.tokenizer.eos_id {
                        break;
                    }
                    generated.push(next);
                    on_token(next);
                    if stop_requested() || generated.len() >= max_tokens {
                        break;
                    }
                    hidden = self.forward_hidden(next, pos, &mut kv);
                    pos += 1;
                    match self.gpu_head_argmax(&hidden) {
                        Some(n) => next = n,
                        None => break,
                    }
                }
                return generated;
            }
        }
        let mut kv = KvCache::new(self.layers.len(), self.kv_heads * self.head_dim);
        let mut logits = Vec::new();
        for (pos, &token) in prompt_ids.iter().enumerate() {
            logits = self.forward(token, pos, &mut kv);
        }
        let mut generated = Vec::new();
        let mut pos = prompt_ids.len();
        let spec = temperature == 0.0 && !std::env::var("TILEGGUF_SPEC").is_ok_and(|v| v == "0");
        let (mut spec_proposed, mut spec_accepted) = (0usize, 0usize);
        while generated.len() < max_tokens {
            let next = if temperature > 0.0 {
                sample_top_k(&logits, temperature, 40)
            } else {
                argmax(&logits).unwrap_or(self.tokenizer.eos_id)
            };
            if next == self.tokenizer.eos_id {
                break;
            }
            generated.push(next);
            on_token(next);
            if stop_requested() || generated.len() >= max_tokens {
                break;
            }
            // Prompt-lookup speculative decoding (greedy): propose
            // continuation from an earlier n-gram match in the
            // history, verify token by token. Accepted drafts and
            // the bonus token share verification forwards; a
            // rejected draft was never forwarded, so no KV
            // rollback is needed.
            let proposal = if spec {
                let mut history: Vec<u32> = prompt_ids.to_vec();
                history.extend_from_slice(&generated);
                prompt_lookup(&history, 7)
            } else {
                Vec::new()
            };
            if proposal.is_empty() {
                logits = self.forward(next, pos, &mut kv);
                pos += 1;
            } else {
                // Batched verification: one forward_batch over
                // [next, draft...] reads FFN/head weights once.
                spec_proposed += proposal.len();
                let mut batch_tokens = vec![next];
                batch_tokens.extend_from_slice(&proposal);
                let batch_logits = self.forward_batch(&batch_tokens, pos, &mut kv);
                let mut accepted = 0usize;
                for (i, draft) in proposal.iter().enumerate() {
                    if generated.len() >= max_tokens {
                        break;
                    }
                    let predicted = argmax(&batch_logits[i]).unwrap_or(self.tokenizer.eos_id);
                    if predicted != *draft {
                        break;
                    }
                    accepted += 1;
                    spec_accepted += 1;
                    generated.push(*draft);
                    on_token(*draft);
                    if *draft == self.tokenizer.eos_id {
                        break;
                    }
                }
                // Roll back KV for rejected draft positions.
                kv.truncate(pos + 1 + accepted);
                logits = batch_logits[accepted].clone();
                pos += 1 + accepted;
            }
        }
        if spec {
            eprintln!("speculative: proposed {spec_proposed}, accepted {spec_accepted}");
        }
        generated
    }
    /// Draft-model speculative decoding (greedy). Draft proposes
    /// up to 4 tokens; main verifies in one batched forward.
    /// Output is identical to main-model greedy.
    pub fn generate_draft(
        &self,
        draft: &Model,
        prompt_ids: &[u32],
        max_tokens: usize,
        mut on_token: impl FnMut(u32),
    ) -> Vec<u32> {
        let mut kv = KvCache::new(self.layers.len(), self.kv_heads * self.head_dim);
        let mut draft_kv = KvCache::new(draft.layers.len(), draft.kv_heads * draft.head_dim);
        let mut logits = Vec::new();
        for (pos, &token) in prompt_ids.iter().enumerate() {
            logits = self.forward(token, pos, &mut kv);
            draft.forward(token, pos, &mut draft_kv);
        }
        let mut generated = Vec::new();
        let mut pos = prompt_ids.len();
        let (mut proposed, mut accepted_total) = (0usize, 0usize);
        let mut next = argmax(&logits).unwrap_or(self.tokenizer.eos_id);
        while generated.len() < max_tokens {
            if next == self.tokenizer.eos_id {
                break;
            }
            generated.push(next);
            on_token(next);
            if generated.len() >= max_tokens {
                break;
            }
            // Draft proposes from `next` at position pos.
            let mut proposal = Vec::new();
            let mut dlogits = draft.forward(next, pos, &mut draft_kv);
            for i in 0..4 {
                let d = argmax(&dlogits).unwrap_or(draft.tokenizer.eos_id);
                proposal.push(d);
                if i < 3 {
                    dlogits = draft.forward(d, pos + 1 + i, &mut draft_kv);
                }
            }
            proposed += proposal.len();
            let mut batch_tokens = vec![next];
            batch_tokens.extend_from_slice(&proposal);
            let batch_logits = self.forward_batch(&batch_tokens, pos, &mut kv);
            let mut accepted = 0usize;
            for (i, d) in proposal.iter().enumerate() {
                if generated.len() >= max_tokens {
                    break;
                }
                let predicted = argmax(&batch_logits[i]).unwrap_or(self.tokenizer.eos_id);
                if predicted != *d {
                    break;
                }
                accepted += 1;
                accepted_total += 1;
                if *d == self.tokenizer.eos_id {
                    break;
                }
                generated.push(*d);
                on_token(*d);
            }
            kv.truncate(pos + 1 + accepted);
            draft_kv.truncate(pos + 1 + accepted);
            next = argmax(&batch_logits[accepted]).unwrap_or(self.tokenizer.eos_id);
            pos += 1 + accepted;
        }
        eprintln!("draft speculative: proposed {proposed}, accepted {accepted_total}");
        generated
    }
}

pub struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    kv_dim: usize,
}

impl KvCache {
    fn new(layers: usize, kv_dim: usize) -> Self {
        KvCache {
            k: vec![Vec::new(); layers],
            v: vec![Vec::new(); layers],
            kv_dim,
        }
    }
    fn push(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        self.k[layer].extend_from_slice(k);
        self.v[layer].extend_from_slice(v);
    }
    fn truncate(&mut self, len: usize) {
        for layer in 0..self.k.len() {
            self.k[layer].truncate(len * self.kv_dim);
            self.v[layer].truncate(len * self.kv_dim);
        }
    }
    fn len(&self, layer: usize) -> usize {
        self.k[layer].len() / self.kv_dim
    }
    fn k(&self, layer: usize, t: usize, head: usize, head_dim: usize) -> &[f32] {
        let start = t * self.kv_dim + head * head_dim;
        &self.k[layer][start..start + head_dim]
    }
    fn v(&self, layer: usize, t: usize, head: usize, head_dim: usize) -> &[f32] {
        let start = t * self.kv_dim + head * head_dim;
        &self.v[layer][start..start + head_dim]
    }
}

fn argmax(logits: &[f32]) -> Option<u32> {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i as u32)
}

/// Prompt lookup: find the most recent earlier occurrence of
/// the last 3 history tokens and propose what followed it.
fn prompt_lookup(history: &[u32], max_propose: usize) -> Vec<u32> {
    let n = 3;
    if history.len() < n + 1 {
        return Vec::new();
    }
    let suffix = &history[history.len() - n..];
    // Search backwards, excluding the suffix occurrence itself.
    for start in (0..history.len() - n).rev() {
        if &history[start..start + n] == suffix {
            let from = start + n;
            let to = (from + max_propose).min(history.len());
            if from < to {
                return history[from..to].to_vec();
            }
            return Vec::new();
        }
    }
    Vec::new()
}

fn sample_top_k(logits: &[f32], temperature: f32, top_k: usize) -> u32 {
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    let k = top_k.min(indexed.len());
    indexed.select_nth_unstable_by(k - 1, |a, b| b.1.partial_cmp(&a.1).unwrap());
    indexed.truncate(k);
    let max = indexed.iter().fold(f32::MIN, |m, (_, v)| m.max(*v));
    let mut weights: Vec<f32> = indexed
        .iter()
        .map(|(_, v)| ((v - max) / temperature).exp())
        .collect();
    let sum: f32 = weights.iter().sum();
    for w in weights.iter_mut() {
        *w /= sum;
    }
    // xorshift rng seeded from time; sampling only.
    use std::sync::atomic::{AtomicU64, Ordering};
    static STATE: AtomicU64 = AtomicU64::new(0);
    let mut state = STATE.load(Ordering::Relaxed);
    if state == 0 {
        state = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9e3779b97f4a7c15)
            | 1;
    }
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    STATE.store(state, Ordering::Relaxed);
    let mut r = (state >> 11) as f64 / (1u64 << 53) as f64;
    for (i, w) in weights.iter().enumerate() {
        r -= *w as f64;
        if r <= 0.0 {
            return indexed[i].0 as u32;
        }
    }
    indexed[0].0 as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(rows: usize, cols: usize, seed: f32) -> Vec<f32> {
        (0..rows * cols)
            .map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.5)
            .collect()
    }

    #[test]
    fn fused_qkv_matches_separate_matvecs() {
        let cols = 64;
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.11).cos()).collect();
        for q8 in [false, true] {
            let make = |rows: usize, seed: f32| {
                let vals = values(rows, cols, seed);
                if q8 {
                    AttnMat::Q8(Mat::from_f32(rows, cols, &vals))
                } else {
                    AttnMat::Q4(MatQ4::from_f32(rows, cols, &vals))
                }
            };
            // Uneven rows so thread chunks cross matrix borders.
            let (wq, wk, wv) = (make(37, 1.0), make(5, 2.0), make(19, 3.0));
            let (q, k, v) = matvec_qkv_fused(&wq, &wk, &wv, &x, 4);
            assert_eq!(q, wq.matvec(&x, 4));
            assert_eq!(k, wk.matvec(&x, 4));
            assert_eq!(v, wv.matvec(&x, 4));
        }
    }

    #[test]
    fn prompt_lookup_proposes_continuation() {
        let history = vec![1, 2, 3, 4, 5, 6, 1, 2, 3];
        assert_eq!(prompt_lookup(&history, 7), vec![4, 5, 6, 1, 2, 3]);
        assert!(prompt_lookup(&[9, 9, 9], 4).is_empty());
        assert!(prompt_lookup(&[1, 2, 3, 4], 4).is_empty());
    }

    #[test]
    fn packed_layout_matches_q4_matvec() {
        let (rows, cols) = (13, 96);
        let vals = values(rows, cols, 7.0);
        let m = MatQ4::from_f32(rows, cols, &vals);
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.07).sin()).collect();
        let (packed, scales) = m.to_packed();
        // Scalar packed matvec, same math as the GPU shader.
        let mut y = vec![0f32; rows];
        for r in 0..rows {
            for b in 0..cols / 32 {
                let d = f16_to_f32(scales[r * (cols / 32) + b]);
                let mut acc = 0f32;
                for j in 0..32 {
                    let byte = packed[r * (cols / 2) + b * 16 + j / 2];
                    let q = if j % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                    acc += (q as f32 - 8.0) * x[b * 32 + j];
                }
                y[r] += d * acc;
            }
        }
        let cpu = m.matvec(&x, 1);
        for (a, b) in y.iter().zip(&cpu) {
            assert!((a - b).abs() < 0.05, "packed {a} vs cpu {b}");
        }
    }
}

/// Build GPU packed matrices when TILEGGUF_GPU=1 (Linux/Vulkan).
/// TILEGGUF_GPU_HEAD=0 / TILEGGUF_GPU_FFN=0 disable parts.
/// Any failure falls back to CPU silently (reported on stderr).
#[cfg(target_os = "linux")]
#[inline(never)]
fn build_gpu(
    lm_head: &MatQ4,
    ggt: &Option<(GgtFile, Vec<Vec<u8>>)>,
    hidden: usize,
    layers: &[Layer],
    threads: usize,
) -> (
    Option<std::sync::Mutex<Box<crate::gpu::GpuMatvec>>>,
    Option<usize>,
    Option<Vec<(usize, usize, usize, usize)>>,
    Option<Vec<[(usize, usize); 4]>>,
    Option<Vec<MatQ4>>,
) {
    // Combined CPU+GPU is the default when a real GPU exists;
    // TILEGGUF_GPU=0 forces CPU only.
    if std::env::var("TILEGGUF_GPU").is_ok_and(|v| v == "0") {
        return (None, None, None, None, None);
    }
    let want_head = !std::env::var("TILEGGUF_GPU_HEAD").is_ok_and(|v| v == "0");
    let want_ffn = !std::env::var("TILEGGUF_GPU_FFN").is_ok_and(|v| v == "0") && ggt.is_some();
    let intermediate = ggt.as_ref().map(|(g, _)| g.intermediate).unwrap_or(0);
    let max_rows = lm_head.rows.max(intermediate).max(hidden);
    let max_cols = intermediate.max(hidden);
    let layer_count = ggt.as_ref().map(|(g, _)| g.layers.len()).unwrap_or(0);
    let mut gpu = match crate::gpu::GpuMatvec::new(
        max_rows,
        max_cols,
        1 + layer_count * 3 + layers.len() * 4,
    ) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("GPU unavailable ({e}); using CPU");
            return (None, None, None, None, None);
        }
    };
    eprintln!("GPU backend: {}", gpu.device_name());
    let mut head_id = None;
    if want_head {
        let (packed, scales) = lm_head.to_packed();
        match gpu.upload(lm_head.rows, lm_head.cols, &packed, &scales) {
            Ok(id) => head_id = Some(id),
            Err(e) => eprintln!("GPU LM head upload failed ({e}); CPU head"),
        }
    }
    // Auto-calibration: if CPU LM head beats GPU head clearly
    // (typical iGPU after f16 fix), GPU dispatch is overhead —
    // run CPU only. Override with TILEGGUF_GPU_FORCE=1 or an
    // explicit TILEGGUF_GPU_SPLIT.
    if head_id.is_some()
        && !std::env::var("TILEGGUF_GPU_FORCE").is_ok_and(|v| v == "1")
        && std::env::var("TILEGGUF_GPU_SPLIT").is_err()
    {
        let x: Vec<f32> = (0..hidden).map(|i| ((i % 13) as f32 - 6.0) / 6.0).collect();
        let cpu_started = std::time::Instant::now();
        for _ in 0..3 {
            let _ = lm_head.matvec(&x, threads);
        }
        let cpu_head_ms = cpu_started.elapsed().as_secs_f64() * 1e3 / 3.0;
        let gpu_head_ms = head_id.and_then(|id| {
            let mut y = vec![0f32; lm_head.rows];
            gpu.matvec(id, &x, &mut y).ok()?;
            let started = std::time::Instant::now();
            for _ in 0..5 {
                gpu.matvec(id, &x, &mut y).ok()?;
            }
            Some(started.elapsed().as_secs_f64() * 1e3 / 5.0)
        });
        if let Some(gpu_ms) = gpu_head_ms {
            eprintln!("calibration: cpu head {cpu_head_ms:.2}ms vs gpu head {gpu_ms:.2}ms");
            // Large FFN models still win from GPU share even when
            // CPU head is faster (7B: FFN 319 vs 391-406 ms/token
            // combined vs CPU-only, interleaved 2026-12-19).
            let ffn_mb = (3 * intermediate * hidden / 2) as f64 / 1e6;
            if cpu_head_ms < gpu_ms && ffn_mb < 100.0 {
                eprintln!("CPU wins calibration; GPU disabled (TILEGGUF_GPU_FORCE=1 to override)");
                return (None, None, None, None, None);
            }
        }
    }
    let mut ffn_ids = None;
    let mut down_cpu_ids = None;
    if want_ffn {
        // Unified split: GPU computes the first fraction of
        // neuron tiles, CPU the rest, in parallel.
        let (file, raws) = ggt.as_ref().unwrap();
        // Auto-tune split: time one full CPU FFN layer vs GPU
        // matvec bandwidth (LM head), balance the two sides.
        // TILEGGUF_GPU_SPLIT overrides; auto-tune is opt-in
        // (TILEGGUF_SPLIT_AUTO=1, load timing is unstable),
        // fixed 0.05 default otherwise (7B interleaved sweep 2026-12-19: FFN ~317 vs ~325ms at 0.10).
        // v4 gate/up are raw Q3_K, not Q4 rows: GPU extraction
        // below assumes Q4 layout, so v4 runs CPU-only for now.
        let split: f32 = if file.version == 4 {
            0.0
        } else {
            match std::env::var("TILEGGUF_GPU_SPLIT")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            Some(v) => v,
            None if !std::env::var("TILEGGUF_SPLIT_AUTO").is_ok_and(|v| v == "1") => 0.05,
            None => {
                let x: Vec<f32> = (0..hidden).map(|i| ((i % 13) as f32 - 6.0) / 6.0).collect();
                let cpu_started = std::time::Instant::now();
                for _ in 0..3 {
                    let _ = converter::ffn_tiles_single(
                        &raws[0],
                        &x,
                        hidden,
                        file.tile_neurons,
                        file.layers[0].tiles as usize,
                        threads,
                        file.version,
                    );
                }
                let cpu_ms = cpu_started.elapsed().as_secs_f64() * 1e3 / 3.0;
                // GPU bandwidth from LM head matvec timing.
                let gpu_ms = head_id.and_then(|id| {
                    let mut y = vec![0f32; lm_head.rows];
                    gpu.matvec(id, &x, &mut y).ok()?;
                    let started = std::time::Instant::now();
                    for _ in 0..5 {
                        gpu.matvec(id, &x, &mut y).ok()?;
                    }
                    Some(started.elapsed().as_secs_f64() * 1e3 / 5.0)
                });
                match gpu_ms {
                    Some(head_ms) if head_ms > 0.0 => {
                        let head_bytes = (lm_head.rows * lm_head.cols / 2) as f64;
                        let gpu_bw = head_bytes / head_ms; // bytes/ms
                        let ffn_bytes = (3 * intermediate * hidden / 2) as f64;
                        // Streaming distinct weights is slower than
                        // cache-hot head bench; derate GPU by 0.55.
                        let gpu_ffn_ms = ffn_bytes / (gpu_bw * 0.55);
                        let tuned = (cpu_ms / (cpu_ms + gpu_ffn_ms)) as f32;
                        eprintln!(
                            "split auto-tune: cpu layer {cpu_ms:.2}ms, gpu ffn est {gpu_ffn_ms:.2}ms"
                        );
                        tuned.clamp(0.05, 0.80)
                    }
                    _ => 0.05,
                }
            }
            }
        };
        eprintln!("GPU/CPU FFN split: GPU {split:.2}");
        let row_bytes = hidden / 32 * 18;
        let mut ids = Vec::with_capacity(layer_count);
        let mut down_cpu = Vec::with_capacity(layer_count);
        let mut ok = true;
        for (li, raw) in raws.iter().enumerate() {
            let tiles = file.layers[li].tiles as usize;
            let gpu_tiles = ((tiles as f32 * split).round() as usize).min(tiles);
            let gpu_neurons = (gpu_tiles * file.tile_neurons).min(intermediate);
            // Gate/up rows in sorted-neuron order from tiles.
            let extract = |section: usize| -> MatQ4 {
                let mut data = vec![0u8; gpu_neurons * row_bytes];
                for neuron in 0..gpu_neurons {
                    let tile = neuron / file.tile_neurons;
                    let slot = neuron % file.tile_neurons;
                    let start = if file.version == 3 {
                        tile * file.layers[li].tile_bytes as usize
                            + slot * 3 * row_bytes
                            + section * row_bytes
                    } else {
                        tile * file.layers[li].tile_bytes as usize
                            + section * file.tile_neurons * row_bytes
                            + slot * row_bytes
                    };
                    data[neuron * row_bytes..(neuron + 1) * row_bytes]
                        .copy_from_slice(&raw[start..start + row_bytes]);
                }
                MatQ4 {
                    rows: gpu_neurons,
                    cols: hidden,
                    data,
                }
            };
            let gate = extract(0);
            let up = extract(1);
            // Down: transpose [intermediate][hidden] neuron rows
            // into [hidden][intermediate] and requantize Q4.
            let mut down_t = vec![0f32; hidden * gpu_neurons];
            if file.version == 2 {
                // v2 down section is already transposed per tile:
                // [hidden][tile_neurons] Q4 rows. Dequantize each
                // row into the matching down_t slice.
                let section = file.tile_neurons * row_bytes;
                let down_row_bytes = file.tile_neurons / 32 * 18;
                for h in 0..hidden {
                    for tile in 0..gpu_tiles {
                        let start = tile * file.layers[li].tile_bytes as usize
                            + 2 * section
                            + h * down_row_bytes;
                        let row =
                            dequantize(2, &raw[start..start + down_row_bytes], file.tile_neurons)
                                .unwrap_or_default();
                        let dst = h * gpu_neurons + tile * file.tile_neurons;
                        down_t[dst..dst + file.tile_neurons].copy_from_slice(&row);
                    }
                }
            }
            for neuron in 0..gpu_neurons {
                if file.version == 2 {
                    break;
                }
                let tile = neuron / file.tile_neurons;
                let slot = neuron % file.tile_neurons;
                let start = if file.version == 3 {
                    tile * file.layers[li].tile_bytes as usize
                        + slot * 3 * row_bytes
                        + 2 * row_bytes
                } else {
                    tile * file.layers[li].tile_bytes as usize
                        + 2 * file.tile_neurons * row_bytes
                        + slot * row_bytes
                };
                let row = dequantize(2, &raw[start..start + row_bytes], hidden).unwrap_or_default();
                for (h, v) in row.iter().enumerate() {
                    down_t[h * gpu_neurons + neuron] = *v;
                }
            }
            let down = MatQ4::from_rows(hidden, gpu_neurons, |r| {
                down_t[r * gpu_neurons..(r + 1) * gpu_neurons].to_vec()
            });
            let upload = |gpu: &mut crate::gpu::GpuMatvec, m: &MatQ4| {
                let (packed, scales) = m.to_packed();
                gpu.upload(m.rows, m.cols, &packed, &scales)
            };
            // Gate+up as one combined matrix: one dispatch
            // instead of two submits/waits per layer.
            let mut combined_data = gate.data.clone();
            combined_data.extend_from_slice(&up.data);
            let combined = MatQ4 {
                rows: gpu_neurons * 2,
                cols: hidden,
                data: combined_data,
            };
            match (upload(&mut gpu, &combined), upload(&mut gpu, &down)) {
                (Ok(a), Ok(c)) => {
                    ids.push((a, a, c, gpu_neurons));
                    down_cpu.push(down);
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            ffn_ids = Some(ids);
            down_cpu_ids = Some(down_cpu);
        } else {
            eprintln!("GPU FFN upload failed; CPU FFN");
        }
    }
    // Attention Q/K/V/O split (same fraction as FFN).
    let mut attn_ids = None;
    if std::env::var("TILEGGUF_GPU_ATTN").is_ok_and(|v| v == "1") {
        let split: f32 = std::env::var("TILEGGUF_GPU_SPLIT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.55);
        let mut all = Vec::with_capacity(layers.len());
        let mut ok = true;
        for layer in layers {
            let mut ids = [(0usize, 0usize); 4];
            for (i, mat) in [&layer.wq, &layer.wk, &layer.wv, &layer.wo]
                .into_iter()
                .enumerate()
            {
                let m = match mat {
                    AttnMat::Q4(m) => m,
                    AttnMat::Q8(_) => {
                        ok = false;
                        break;
                    }
                };
                let gpu_rows = ((m.rows as f32 * split).round() as usize).min(m.rows);
                let row_bytes = m.cols / 32 * 18;
                let sub = MatQ4 {
                    rows: gpu_rows,
                    cols: m.cols,
                    data: m.data[..gpu_rows * row_bytes].to_vec(),
                };
                let (packed, scales) = sub.to_packed();
                match gpu.upload(gpu_rows, m.cols, &packed, &scales) {
                    Ok(id) => ids[i] = (id, gpu_rows),
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                break;
            }
            all.push(ids);
        }
        if ok && !all.is_empty() {
            attn_ids = Some(all);
        }
    }
    if head_id.is_none() && ffn_ids.is_none() && attn_ids.is_none() {
        return (None, None, None, None, None);
    }
    (
        Some(std::sync::Mutex::new(Box::new(gpu))),
        head_id,
        ffn_ids,
        attn_ids,
        down_cpu_ids,
    )
}
