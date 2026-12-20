//! Dequantizers for GGUF tensor types the converter supports.
//!
//! Layouts follow ggml's block formats. K-quant super-blocks hold 256
//! weights; Q4_0/Q8_0 blocks hold 32.

use crate::gguf::type_layout;

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    // Fast path for normal values (every real weight scale): rebias
    // the exponent and shift the mantissa, no powi/division. This
    // runs once per 32-weight block in the hottest dot kernels.
    let exp = (h >> 10) & 0x1f;
    if exp != 0 && exp != 31 {
        let bits =
            ((h as u32 & 0x8000) << 16) | (((exp as u32) + 112) << 23) | ((h as u32 & 0x3ff) << 13);
        return f32::from_bits(bits);
    }
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let frac = (h & 0x3ff) as f32;
    if exp == 0 {
        sign * (frac / 1024.0) * 2f32.powi(-14)
    } else if frac == 0.0 {
        sign * f32::INFINITY
    } else {
        f32::NAN
    }
}

pub fn f32_to_f16(v: f32) -> u16 {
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

/// Dequantize a whole tensor. Returns None for unsupported types.
pub fn dequantize(ggml_type: u32, data: &[u8], elements: usize) -> Option<Vec<f32>> {
    let (block_elems, block_bytes) = type_layout(ggml_type)?;
    let (block_elems, block_bytes) = (block_elems as usize, block_bytes as usize);
    if elements % block_elems != 0 || data.len() < elements / block_elems * block_bytes {
        return None;
    }
    let mut out = vec![0f32; elements];
    match ggml_type {
        0 => {
            // F32
            for (i, chunk) in data.chunks_exact(4).take(elements).enumerate() {
                out[i] = f32::from_le_bytes(chunk.try_into().unwrap());
            }
        }
        1 => {
            // F16
            for (i, chunk) in data.chunks_exact(2).take(elements).enumerate() {
                out[i] = f16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap()));
            }
        }
        30 => {
            // BF16
            for (i, chunk) in data.chunks_exact(2).take(elements).enumerate() {
                let bits = (u16::from_le_bytes(chunk.try_into().unwrap()) as u32) << 16;
                out[i] = f32::from_bits(bits);
            }
        }
        2 => dequant_q4_0(data, &mut out),
        3 => dequant_q4_1(data, &mut out),
        6 => dequant_q5_0(data, &mut out),
        7 => dequant_q5_1(data, &mut out),
        8 => dequant_q8_0(data, &mut out),
        11 => dequant_q3_k(data, &mut out),
        12 => dequant_q4_k(data, &mut out),
        13 => dequant_q5_k(data, &mut out),
        14 => dequant_q6_k(data, &mut out),
        _ => return None,
    }
    Some(out)
}

fn dequant_q4_0(data: &[u8], out: &mut [f32]) {
    for (b, block) in data.chunks_exact(18).enumerate() {
        if b * 32 >= out.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for j in 0..16 {
            let byte = block[2 + j];
            out[b * 32 + j] = d * ((byte & 0x0f) as i32 - 8) as f32;
            out[b * 32 + j + 16] = d * ((byte >> 4) as i32 - 8) as f32;
        }
    }
}

fn dequant_q8_0(data: &[u8], out: &mut [f32]) {
    for (b, block) in data.chunks_exact(34).enumerate() {
        if b * 32 >= out.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for j in 0..32 {
            out[b * 32 + j] = d * block[2 + j] as i8 as f32;
        }
    }
}

/// ggml get_scale_min_k4: unpack 6-bit scale/min pairs for sub-block j.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}


fn dequant_q3_k(data: &[u8], out: &mut [f32]) {
    // block_q3_K: hmask(32) qs(64) scales(12) d(2) = 110 bytes / 256
    for (b, block) in data.chunks_exact(110).enumerate() {
        if b * 256 >= out.len() { break; }
        let hm = &block[0..32];
        let qs = &block[32..96];
        let d = f16_to_f32(u16::from_le_bytes([block[108], block[109]]));
        // unpack 12 scale bytes into 16 signed bytes (ggml aux shuffle)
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
        for i in 0..4 {
            for j in 0..4 {
                scales[i*4+j] = (aux[i] >> (j*8)) as u8 as i8;
            }
        }
        let y = &mut out[b*256..b*256+256];
        let mut is = 0usize;
        let mut m = 1u8;
        for n in 0..2 {
            let q = &qs[n*32..n*32+32];
            let mut shift = 0;
            for _j in 0..4 {
                let dl = d * (scales[is] as f32 - 32.0);
                for l in 0..16 {
                    let v = ((q[l] >> shift) & 3) as i32 - if hm[l] & m != 0 { 0 } else { 4 };
                    y[n*128 + _j*32 + l] = dl * v as f32;
                }
                is += 1;
                let dl = d * (scales[is] as f32 - 32.0);
                for l in 0..16 {
                    let v = ((q[l+16] >> shift) & 3) as i32 - if hm[l+16] & m != 0 { 0 } else { 4 };
                    y[n*128 + _j*32 + 16 + l] = dl * v as f32;
                }
                is += 1;
                shift += 2;
                m <<= 1;
            }
        }
    }
}

fn dequant_q4_k(data: &[u8], out: &mut [f32]) {
    // block_q4_K: d(2) dmin(2) scales(12) qs(128) = 144 bytes / 256 weights
    for (b, block) in data.chunks_exact(144).enumerate() {
        if b * 256 >= out.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales = &block[4..16];
        let qs = &block[16..144];
        let y = &mut out[b * 256..b * 256 + 256];
        let mut is = 0;
        for chunk in 0..4 {
            let (sc1, m1) = scale_min_k4(is, scales);
            let (sc2, m2) = scale_min_k4(is + 1, scales);
            let (d1, min1) = (d * sc1 as f32, dmin * m1 as f32);
            let (d2, min2) = (d * sc2 as f32, dmin * m2 as f32);
            let q = &qs[chunk * 32..chunk * 32 + 32];
            for l in 0..32 {
                y[chunk * 64 + l] = d1 * (q[l] & 0x0f) as f32 - min1;
                y[chunk * 64 + l + 32] = d2 * (q[l] >> 4) as f32 - min2;
            }
            is += 2;
        }
    }
}

fn dequant_q5_k(data: &[u8], out: &mut [f32]) {
    // block_q5_K: d(2) dmin(2) scales(12) qh(32) qs(128) = 176 bytes
    for (b, block) in data.chunks_exact(176).enumerate() {
        if b * 256 >= out.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales = &block[4..16];
        let qh = &block[16..48];
        let qs = &block[48..176];
        let y = &mut out[b * 256..b * 256 + 256];
        let mut is = 0;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for chunk in 0..4 {
            let (sc1, m1) = scale_min_k4(is, scales);
            let (sc2, m2) = scale_min_k4(is + 1, scales);
            let (d1, min1) = (d * sc1 as f32, dmin * m1 as f32);
            let (d2, min2) = (d * sc2 as f32, dmin * m2 as f32);
            let q = &qs[chunk * 32..chunk * 32 + 32];
            for l in 0..32 {
                let hi1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                let hi2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                y[chunk * 64 + l] = d1 * ((q[l] & 0x0f) as i32 + hi1) as f32 - min1;
                y[chunk * 64 + l + 32] = d2 * ((q[l] >> 4) as i32 + hi2) as f32 - min2;
            }
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

fn dequant_q6_k(data: &[u8], out: &mut [f32]) {
    // block_q6_K: ql(128) qh(64) scales(16 i8) d(2) = 210 bytes / 256
    for (b, block) in data.chunks_exact(210).enumerate() {
        if b * 256 >= out.len() {
            break;
        }
        let ql = &block[0..128];
        let qh = &block[128..192];
        let scales = &block[192..208];
        let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
        let y = &mut out[b * 256..b * 256 + 256];
        for n in 0..2 {
            let ql = &ql[n * 64..n * 64 + 64];
            let qh = &qh[n * 32..n * 32 + 32];
            let sc = &scales[n * 8..n * 8 + 8];
            let y = &mut y[n * 128..n * 128 + 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                y[l] = d * sc[is] as i8 as f32 * q1 as f32;
                y[l + 32] = d * sc[is + 2] as i8 as f32 * q2 as f32;
                y[l + 64] = d * sc[is + 4] as i8 as f32 * q3 as f32;
                y[l + 96] = d * sc[is + 6] as i8 as f32 * q4 as f32;
            }
        }
    }
}

/// Quantize 32 values into one Q4_0 block (tile storage format).
pub fn quantize_q4_0(values: &[f32], out: &mut [u8]) {
    debug_assert_eq!(values.len(), 32);
    debug_assert_eq!(out.len(), 18);
    let max_abs = values.iter().fold(0f32, |m, v| m.max(v.abs()));
    let d = if max_abs == 0.0 { 1.0 } else { max_abs / 7.0 };
    out[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
    for j in 0..16 {
        let q0 = ((values[j] / d).round() as i32 + 8).clamp(0, 15) as u8;
        let q1 = ((values[j + 16] / d).round() as i32 + 8).clamp(0, 15) as u8;
        out[2 + j] = q0 | (q1 << 4);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_fast_path_matches_reference_all_values() {
        for h in 0..=u16::MAX {
            let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
            let exp = ((h >> 10) & 0x1f) as i32;
            let frac = (h & 0x3ff) as f32;
            let want = if exp == 0 {
                sign * (frac / 1024.0) * 2f32.powi(-14)
            } else if exp == 31 {
                if frac == 0.0 {
                    sign * f32::INFINITY
                } else {
                    f32::NAN
                }
            } else {
                sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15)
            };
            let got = f16_to_f32(h);
            assert!(
                got == want || (got.is_nan() && want.is_nan()),
                "h={h:#06x} got={got} want={want}"
            );
        }
    }

    #[test]
    fn q8_0_roundtrip_values() {
        let mut block = vec![0u8; 34];
        block[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        for j in 0..32 {
            block[2 + j] = (j as i32 - 16) as i8 as u8;
        }
        let out = dequantize(8, &block, 32).unwrap();
        assert_eq!(out[0], -8.0);
        assert_eq!(out[16], 0.0);
        assert_eq!(out[31], 7.5);
    }

    #[test]
    fn q4_k_known_block() {
        // d=1, dmin=0, all sub-block scales=1, mins=0, qs nibbles = 3 / 5.
        let mut block = vec![0u8; 144];
        block[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        // scales: j<4 -> q[j]&63 = 1 ; j>=4 uses q[j+4] low nibble etc.
        // Set q[0..4]=1 (scales 0-3), q[4..8]=0 (mins 0-3),
        // q[8..12]=0x11 (scales 4-7 low nibble=1, mins 4-7 high nibble=1 -> but dmin=0)
        for i in 0..4 {
            block[4 + i] = 1;
        }
        for i in 8..12 {
            block[4 + i] = 0x11;
        }
        for i in 16..144 {
            block[i] = 0x53; // low nibble 3, high nibble 5
        }
        let out = dequantize(12, &block, 256).unwrap();
        assert!(out[0..32].iter().all(|&v| v == 3.0), "{:?}", &out[0..4]);
        assert!(out[32..64].iter().all(|&v| v == 5.0));
        assert!(out[64..96].iter().all(|&v| v == 3.0));
        assert!(out[224..256].iter().all(|&v| v == 5.0));
    }

    #[test]
    fn q6_k_known_block() {
        // d=1, all scales=1, ql/qh zero -> q = -32 everywhere.
        let mut block = vec![0u8; 210];
        for i in 192..208 {
            block[i] = 1;
        }
        block[208..210].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        let out = dequantize(14, &block, 256).unwrap();
        assert!(out.iter().all(|&v| v == -32.0));
    }

    #[test]
    fn q5_0_known_block() {
        // d=1, qh=0, qs nibbles 3/5 -> values 3-16=-13, 5-16=-11.
        let mut block = vec![0u8; 22];
        block[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        for i in 6..22 {
            block[i] = 0x53;
        }
        let out = dequantize(6, &block, 32).unwrap();
        assert!(out[0..16].iter().all(|&v| v == -13.0));
        assert!(out[16..32].iter().all(|&v| v == -11.0));
        // Set high bit for element 0 and element 16: qh bits 0 and 16.
        block[2..6].copy_from_slice(&(1u32 | (1u32 << 16)).to_le_bytes());
        let out = dequantize(6, &block, 32).unwrap();
        assert_eq!(out[0], 3.0); // (3|16)-16
        assert_eq!(out[16], 5.0); // (5|16)-16
    }

    #[test]
    fn base_plane_quantizers_roundtrip() {
        let row: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) / 16.0).collect();
        let q2 = simulate_base(&row, 64, 2);
        let q1 = simulate_base(&row, 64, 1);
        let err = |a: &[f32]| -> f32 {
            (a.iter()
                .zip(&row)
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f32>()
                / row.iter().map(|y| y * y).sum::<f32>())
            .sqrt()
        };
        assert!(err(&q2) < err(&q1), "q2 {} q1 {}", err(&q2), err(&q1));
        assert!(err(&q2) < 0.35, "q2 err {}", err(&q2));
    }

    #[test]
    fn q4_0_quantize_dequantize_close() {
        let values: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.01).collect();
        let mut block = vec![0u8; 18];
        quantize_q4_0(&values, &mut block);
        let out = dequantize(2, &block, 32).unwrap();
        for (a, b) in values.iter().zip(&out) {
            assert!((a - b).abs() < 0.02, "{a} vs {b}");
        }
    }
}

fn dequant_q4_1(data: &[u8], out: &mut [f32]) {
    // block_q4_1: d(2) m(2) qs(16) = 20 bytes / 32 weights
    for (b, block) in data.chunks_exact(20).enumerate() {
        if b * 32 >= out.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let m = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        for j in 0..16 {
            out[b * 32 + j] = d * (block[4 + j] & 0x0f) as f32 + m;
            out[b * 32 + j + 16] = d * (block[4 + j] >> 4) as f32 + m;
        }
    }
}

fn q5_high_bits(block: &[u8], qh_offset: usize, j: usize) -> (i32, i32) {
    let qh = u32::from_le_bytes(block[qh_offset..qh_offset + 4].try_into().unwrap());
    let xh0 = (((qh >> j) << 4) & 0x10) as i32;
    let xh1 = ((qh >> (j + 12)) & 0x10) as i32;
    (xh0, xh1)
}

fn dequant_q5_0(data: &[u8], out: &mut [f32]) {
    // block_q5_0: d(2) qh(4) qs(16) = 22 bytes / 32 weights
    for (b, block) in data.chunks_exact(22).enumerate() {
        if b * 32 >= out.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for j in 0..16 {
            let (xh0, xh1) = q5_high_bits(block, 2, j);
            out[b * 32 + j] = d * (((block[6 + j] & 0x0f) as i32 | xh0) - 16) as f32;
            out[b * 32 + j + 16] = d * (((block[6 + j] >> 4) as i32 | xh1) - 16) as f32;
        }
    }
}

fn dequant_q5_1(data: &[u8], out: &mut [f32]) {
    // block_q5_1: d(2) m(2) qh(4) qs(16) = 24 bytes / 32 weights
    for (b, block) in data.chunks_exact(24).enumerate() {
        if b * 32 >= out.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let m = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        for j in 0..16 {
            let (xh0, xh1) = q5_high_bits(block, 4, j);
            out[b * 32 + j] = d * ((block[8 + j] & 0x0f) as i32 | xh0) as f32 + m;
            out[b * 32 + j + 16] = d * ((block[8 + j] >> 4) as i32 | xh1) as f32 + m;
        }
    }
}

/// TileGGUF base-plane quantizers (cold tiles always computed cheaply
/// instead of skipped to zero).
/// Q2 base: per 32 weights, f16 scale + 2-bit levels {-1.5,-0.5,0.5,1.5}*d
/// = 10 bytes/32 (vs Q4_0 18). Q1 base: f16 scale + sign bits = 6 bytes/32.
pub fn quantize_q2_base(row: &[f32], out: &mut [u8]) {
    debug_assert_eq!(row.len() % 32, 0);
    for (b, chunk) in row.chunks_exact(32).enumerate() {
        let max_abs = chunk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = if max_abs > 0.0 { max_abs / 1.5 } else { 1.0 };
        let block = &mut out[b * 10..b * 10 + 10];
        block[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for i in 0..8 {
            let mut byte = 0u8;
            for j in 0..4 {
                let v = chunk[i * 4 + j] / d;
                let code = if v < -1.0 {
                    0
                } else if v < 0.0 {
                    1
                } else if v < 1.0 {
                    2
                } else {
                    3
                };
                byte |= code << (j * 2);
            }
            block[2 + i] = byte;
        }
    }
}

pub fn dequant_q2_base(data: &[u8], out: &mut [f32]) {
    for (b, block) in data.chunks_exact(10).enumerate() {
        if b * 32 >= out.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for i in 0..8 {
            for j in 0..4 {
                let code = (block[2 + i] >> (j * 2)) & 3;
                out[b * 32 + i * 4 + j] = (code as f32 - 1.5) * d;
            }
        }
    }
}

pub fn quantize_q1_base(row: &[f32], out: &mut [u8]) {
    debug_assert_eq!(row.len() % 32, 0);
    for (b, chunk) in row.chunks_exact(32).enumerate() {
        let mean_abs = chunk.iter().map(|v| v.abs()).sum::<f32>() / 32.0;
        let d = if mean_abs > 0.0 { mean_abs } else { 1.0 };
        let block = &mut out[b * 6..b * 6 + 6];
        block[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for i in 0..4 {
            let mut byte = 0u8;
            for j in 0..8 {
                if chunk[i * 8 + j] >= 0.0 {
                    byte |= 1 << j;
                }
            }
            block[2 + i] = byte;
        }
    }
}

pub fn dequant_q1_base(data: &[u8], out: &mut [f32]) {
    for (b, block) in data.chunks_exact(6).enumerate() {
        if b * 32 >= out.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for i in 0..4 {
            for j in 0..8 {
                out[b * 32 + i * 8 + j] = if (block[2 + i] >> j) & 1 == 1 { d } else { -d };
            }
        }
    }
}

/// Simulate base-plane quantization of a whole matrix (quantize +
/// dequantize rows), for mixed-precision oracle measurement.
pub fn simulate_base(matrix: &[f32], hidden: usize, bits: u8) -> Vec<f32> {
    let block_bytes = if bits == 2 { 10 } else { 6 };
    let row_bytes = hidden / 32 * block_bytes;
    let mut out = vec![0f32; matrix.len()];
    let mut buf = vec![0u8; row_bytes];
    for (src, dst) in matrix
        .chunks_exact(hidden)
        .zip(out.chunks_exact_mut(hidden))
    {
        if bits == 2 {
            quantize_q2_base(src, &mut buf);
            dequant_q2_base(&buf, dst);
        } else {
            quantize_q1_base(src, &mut buf);
            dequant_q1_base(&buf, dst);
        }
    }
    out
}
