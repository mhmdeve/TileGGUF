//! Minimal GGUF v2/v3 reader: header, metadata, tensor directory.
//!
//! Enough to inspect a real model and feed the placement planner with
//! true tensor sizes (especially the FFN share, which tile skipping
//! attacks). Tensor data itself is not loaded here.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}

impl TensorInfo {
    pub fn elements(&self) -> u64 {
        self.dims.iter().product()
    }
    pub fn bytes(&self) -> Option<u64> {
        let (block, type_size) = type_layout(self.ggml_type)?;
        let elems = self.elements();
        if elems % block != 0 {
            return None;
        }
        Some(elems / block * type_size)
    }
    pub fn type_name(&self) -> &'static str {
        type_name(self.ggml_type)
    }
    /// Which part of the transformer this tensor belongs to, by name.
    pub fn role(&self) -> &'static str {
        let n = &self.name;
        if n.contains("ffn_gate") || n.contains("ffn_up") || n.contains("ffn_down") {
            "ffn"
        } else if n.contains("attn_") {
            "attention"
        } else if n.contains("token_embd") {
            "embedding"
        } else if n.contains("output") {
            "lm_head"
        } else if n.contains("norm") {
            "norm"
        } else {
            "other"
        }
    }
}

#[derive(Debug)]
pub struct GgufFile {
    pub version: u32,
    pub metadata: Vec<(String, String)>,
    pub tokenizer_tokens: Vec<String>,
    pub tokenizer_merges: Vec<String>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    pub data_start: u64,
    pub file_size: u64,
}

impl GgufFile {
    pub fn meta(&self, key: &str) -> Option<&str> {
        self.metadata
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.iter().filter_map(|t| t.bytes()).sum()
    }
    pub fn role_bytes(&self, role: &str) -> u64 {
        self.tensors
            .iter()
            .filter(|t| t.role() == role)
            .filter_map(|t| t.bytes())
            .sum()
    }
}

/// (elements per block, bytes per block) for known ggml types.
pub fn type_layout(t: u32) -> Option<(u64, u64)> {
    Some(match t {
        0 => (1, 4),      // F32
        1 => (1, 2),      // F16
        2 => (32, 18),    // Q4_0
        3 => (32, 20),    // Q4_1
        6 => (32, 22),    // Q5_0
        7 => (32, 24),    // Q5_1
        8 => (32, 34),    // Q8_0
        9 => (32, 36),    // Q8_1
        10 => (256, 84),  // Q2_K
        11 => (256, 110), // Q3_K
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        15 => (256, 292), // Q8_K
        16 => (256, 66),  // IQ2_XXS
        17 => (256, 74),  // IQ2_XS
        18 => (256, 50),  // IQ3_XXS
        19 => (256, 50),  // IQ1_S
        20 => (32, 18),   // IQ4_NL
        21 => (256, 110), // IQ3_S
        22 => (256, 82),  // IQ2_S
        23 => (256, 136), // IQ4_XS
        24 => (1, 1),     // I8
        25 => (1, 2),     // I16
        26 => (1, 4),     // I32
        27 => (1, 8),     // I64
        28 => (1, 8),     // F64
        29 => (256, 56),  // IQ1_M
        30 => (1, 2),     // BF16
        _ => return None,
    })
}

pub fn type_name(t: u32) -> &'static str {
    match t {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        _ => "UNKNOWN",
    }
}

struct Reader<R: Read + Seek> {
    inner: R,
    pos: u64,
}

impl<R: Read + Seek> Reader<R> {
    fn bytes(&mut self, n: usize) -> io::Result<Vec<u8>> {
        let mut buf = vec![0u8; n];
        self.inner.read_exact(&mut buf)?;
        self.pos += n as u64;
        Ok(buf)
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.bytes(1)?[0])
    }
    fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> io::Result<i64> {
        Ok(self.u64()? as i64)
    }
    fn f32(&mut self) -> io::Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> io::Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn string(&mut self) -> io::Result<String> {
        let len = self.u64()? as usize;
        if len > 64 * 1024 * 1024 {
            return Err(invalid("string too long"));
        }
        let raw = self.bytes(len)?;
        Ok(String::from_utf8_lossy(&raw).into_owned())
    }
    fn skip(&mut self, n: u64) -> io::Result<()> {
        self.inner.seek(SeekFrom::Current(n as i64))?;
        self.pos += n;
        Ok(())
    }
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

/// Read one metadata value; returns a display string for scalars/strings,
/// and a short summary for arrays (tokenizer vocab can be huge).
fn read_value<R: Read + Seek>(
    r: &mut Reader<R>,
    value_type: u32,
    capture: Option<&mut Vec<String>>,
) -> io::Result<String> {
    Ok(match value_type {
        0 => r.u8()?.to_string(),
        1 => (r.u8()? as i8).to_string(),
        2 => r.u16()?.to_string(),
        3 => (r.u16()? as i16).to_string(),
        4 => r.u32()?.to_string(),
        5 => (r.u32()? as i32).to_string(),
        6 => r.f32()?.to_string(),
        7 => (r.u8()? != 0).to_string(),
        8 => r.string()?,
        9 => {
            let elem_type = r.u32()?;
            let len = r.u64()?;
            if let Some(out) = capture {
                out.reserve(len as usize);
                for _ in 0..len {
                    out.push(r.string()?);
                }
            } else {
                for _ in 0..len {
                    skip_value(r, elem_type)?;
                }
            }
            format!("[array of {len}]")
        }
        10 => r.u64()?.to_string(),
        11 => r.i64()?.to_string(),
        12 => r.f64()?.to_string(),
        other => return Err(invalid(&format!("unknown metadata type {other}"))),
    })
}

fn skip_value<R: Read + Seek>(r: &mut Reader<R>, value_type: u32) -> io::Result<()> {
    match value_type {
        0 | 1 | 7 => r.skip(1),
        2 | 3 => r.skip(2),
        4 | 5 | 6 => r.skip(4),
        10 | 11 | 12 => r.skip(8),
        8 => {
            let len = r.u64()?;
            r.skip(len)
        }
        9 => {
            let elem_type = r.u32()?;
            let len = r.u64()?;
            for _ in 0..len {
                skip_value(r, elem_type)?;
            }
            Ok(())
        }
        other => Err(invalid(&format!("unknown metadata type {other}"))),
    }
}

pub fn parse(path: &Path) -> io::Result<GgufFile> {
    let file = File::open(path)?;
    let file_size = file.metadata()?.len();
    parse_reader(file, file_size)
}

pub fn parse_reader<R: Read + Seek>(inner: R, file_size: u64) -> io::Result<GgufFile> {
    let mut r = Reader { inner, pos: 0 };
    let magic = r.bytes(4)?;
    if &magic != b"GGUF" {
        return Err(invalid("not a GGUF file (bad magic)"));
    }
    let version = r.u32()?;
    if version != 2 && version != 3 {
        return Err(invalid(&format!(
            "unsupported GGUF version {version} (prototype reads v2/v3)"
        )));
    }
    let tensor_count = r.u64()?;
    let kv_count = r.u64()?;

    let mut metadata = Vec::new();
    let mut alignment = 32u64;
    let mut tokenizer_tokens = Vec::new();
    let mut tokenizer_merges = Vec::new();
    for _ in 0..kv_count {
        let key = r.string()?;
        let value_type = r.u32()?;
        let capture = match key.as_str() {
            "tokenizer.ggml.tokens" => Some(&mut tokenizer_tokens),
            "tokenizer.ggml.merges" => Some(&mut tokenizer_merges),
            _ => None,
        };
        let value = read_value(&mut r, value_type, capture)?;
        if key == "general.alignment" {
            alignment = value.parse().unwrap_or(32);
        }
        metadata.push((key, value));
    }

    let mut tensors = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = r.string()?;
        let n_dims = r.u32()?;
        if n_dims > 8 {
            return Err(invalid("tensor with too many dimensions"));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(r.u64()?);
        }
        let ggml_type = r.u32()?;
        let offset = r.u64()?;
        tensors.push(TensorInfo {
            name,
            dims,
            ggml_type,
            offset,
        });
    }

    let data_start = align_up(r.pos, alignment);
    Ok(GgufFile {
        version,
        metadata,
        tokenizer_tokens,
        tokenizer_merges,
        tensors,
        alignment,
        data_start,
        file_size,
    })
}

fn align_up(v: u64, alignment: u64) -> u64 {
    if alignment == 0 {
        v
    } else {
        v.div_ceil(alignment) * alignment
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn build_synthetic_gguf() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes()); // version
        b.extend_from_slice(&2u64.to_le_bytes()); // tensors
        b.extend_from_slice(&2u64.to_le_bytes()); // kv pairs
                                                  // kv: general.architecture = "llama"
        let key = b"general.architecture";
        b.extend_from_slice(&(key.len() as u64).to_le_bytes());
        b.extend_from_slice(key);
        b.extend_from_slice(&8u32.to_le_bytes()); // string
        b.extend_from_slice(&5u64.to_le_bytes());
        b.extend_from_slice(b"llama");
        // kv: llama.block_count = 32 (u32)
        let key = b"llama.block_count";
        b.extend_from_slice(&(key.len() as u64).to_le_bytes());
        b.extend_from_slice(key);
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&32u32.to_le_bytes());
        // tensor 1: blk.0.ffn_gate.weight Q4_K [4096, 14336]
        let name = b"blk.0.ffn_gate.weight";
        b.extend_from_slice(&(name.len() as u64).to_le_bytes());
        b.extend_from_slice(name);
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&4096u64.to_le_bytes());
        b.extend_from_slice(&14336u64.to_le_bytes());
        b.extend_from_slice(&12u32.to_le_bytes()); // Q4_K
        b.extend_from_slice(&0u64.to_le_bytes());
        // tensor 2: token_embd.weight F16 [4096, 128256]
        let name = b"token_embd.weight";
        b.extend_from_slice(&(name.len() as u64).to_le_bytes());
        b.extend_from_slice(name);
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&4096u64.to_le_bytes());
        b.extend_from_slice(&128256u64.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes()); // F16
        b.extend_from_slice(&1024u64.to_le_bytes());
        b
    }

    #[test]
    fn parses_synthetic_gguf() {
        let raw = build_synthetic_gguf();
        let size = raw.len() as u64;
        let g = parse_reader(Cursor::new(raw), size).unwrap();
        assert_eq!(g.version, 3);
        assert_eq!(g.meta("general.architecture"), Some("llama"));
        assert_eq!(g.meta("llama.block_count"), Some("32"));
        assert_eq!(g.tensors.len(), 2);
        let gate = &g.tensors[0];
        assert_eq!(gate.role(), "ffn");
        assert_eq!(gate.elements(), 4096 * 14336);
        // Q4_K: 144 bytes per 256 weights
        assert_eq!(gate.bytes(), Some(4096 * 14336 / 256 * 144));
        assert_eq!(g.tensors[1].role(), "embedding");
        assert_eq!(g.data_start % 32, 0);
    }

    #[test]
    fn rejects_bad_magic() {
        let raw = b"NOPE123456789012".to_vec();
        assert!(parse_reader(Cursor::new(raw), 16).is_err());
    }
}
