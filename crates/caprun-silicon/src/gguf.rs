use memmap2::Mmap;
use rayon::prelude::*;
use serde::Serialize;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

#[derive(Clone, Debug, Serialize)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub type_name: String,
    pub rel_offset: u64,
    pub abs_offset: usize,
    pub byte_len: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct GgufMetadata {
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
    pub alignment: usize,
    pub data_offset: usize,
    pub file_bytes: usize,
    pub architecture: String,
    pub model_name: String,
    pub context_length: Option<u64>,
    pub embedding_length: Option<u64>,
    pub block_count: Option<u64>,
    pub head_count: Option<u64>,
    pub head_count_kv: Option<u64>,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub vocab_size: usize,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub type_histogram: BTreeMap<String, usize>,
}

pub struct MappedGguf {
    mmap: Mmap,
    pub meta: GgufMetadata,
    pub tensors: Vec<TensorInfo>,
    pub vocab: Vec<String>,
}

impl MappedGguf {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("Failed to open GGUF {}: {e}", path.display()))?;
        // SAFETY: Read-only zero-copy mapping of an immutable local GGUF model file.
        let mmap = unsafe { Mmap::map(&file).map_err(|e| format!("mmap failed: {e}"))? };
        let buf = &mmap[..];

        if buf.len() < 24 || &buf[0..4] != GGUF_MAGIC {
            return Err("Not a valid GGUF file (missing 'GGUF' magic)".into());
        }

        let mut cur = 4usize;
        let version = read_u32(buf, &mut cur)?;
        if version < 2 || version > 3 {
            return Err(format!("Unsupported GGUF version {version} (expected 2 or 3)"));
        }
        let tensor_count = read_u64(buf, &mut cur)?;
        let kv_count = read_u64(buf, &mut cur)?;

        let mut alignment: usize = 32;
        let mut architecture = String::from("unknown");
        let mut model_name = String::from("unnamed");
        let mut context_length = None;
        let mut embedding_length = None;
        let mut block_count = None;
        let mut head_count = None;
        let mut head_count_kv = None;
        let mut rope_freq_base = 500_000.0f32;
        let mut rms_eps = 1e-5f32;
        let mut vocab: Vec<String> = Vec::new();
        let mut bos_token_id = 128000u32;
        let mut eos_token_id = 128001u32;

        for _ in 0..kv_count {
            let key = read_str(buf, &mut cur)?;
            let vtype = read_u32(buf, &mut cur)?;
            match (key.as_str(), vtype) {
                ("general.alignment", 4) => alignment = read_u32(buf, &mut cur)?.max(1) as usize,
                ("general.alignment", 10) => alignment = read_u64(buf, &mut cur)?.max(1) as usize,
                ("general.architecture", 8) => architecture = read_str(buf, &mut cur)?,
                ("general.name", 8) => model_name = read_str(buf, &mut cur)?,
                ("tokenizer.ggml.bos_token_id", 4) => bos_token_id = read_u32(buf, &mut cur)?,
                ("tokenizer.ggml.eos_token_id", 4) => eos_token_id = read_u32(buf, &mut cur)?,
                ("tokenizer.ggml.tokens", 9) => {
                    let elem_type = read_u32(buf, &mut cur)?;
                    let count = read_u64(buf, &mut cur)? as usize;
                    if elem_type == 8 {
                        vocab.reserve(count.min(256_000));
                        for _ in 0..count {
                            vocab.push(read_str(buf, &mut cur)?);
                        }
                    } else {
                        for _ in 0..count {
                            skip_value(buf, &mut cur, elem_type)?;
                        }
                    }
                }
                (k, 4) if k.ends_with(".context_length") => context_length = Some(read_u32(buf, &mut cur)? as u64),
                (k, 10) if k.ends_with(".context_length") => context_length = Some(read_u64(buf, &mut cur)?),
                (k, 4) if k.ends_with(".embedding_length") => embedding_length = Some(read_u32(buf, &mut cur)? as u64),
                (k, 10) if k.ends_with(".embedding_length") => embedding_length = Some(read_u64(buf, &mut cur)?),
                (k, 4) if k.ends_with(".block_count") => block_count = Some(read_u32(buf, &mut cur)? as u64),
                (k, 10) if k.ends_with(".block_count") => block_count = Some(read_u64(buf, &mut cur)?),
                (k, 4) if k.ends_with(".attention.head_count") => head_count = Some(read_u32(buf, &mut cur)? as u64),
                (k, 4) if k.ends_with(".attention.head_count_kv") => head_count_kv = Some(read_u32(buf, &mut cur)? as u64),
                (k, 6) if k.ends_with(".rope.freq_base") => rope_freq_base = read_f32(buf, &mut cur)?,
                (k, 6) if k.ends_with(".attention.layer_norm_rms_epsilon") => rms_eps = read_f32(buf, &mut cur)?,
                _ => skip_value(buf, &mut cur, vtype)?,
            }
        }

        let mut raw_tensors = Vec::with_capacity(tensor_count.min(4096) as usize);
        let mut type_histogram: BTreeMap<String, usize> = BTreeMap::new();

        for _ in 0..tensor_count {
            let name = read_str(buf, &mut cur)?;
            let n_dims = read_u32(buf, &mut cur)? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(read_u64(buf, &mut cur)?);
            }
            let ggml_type = read_u32(buf, &mut cur)?;
            let rel_offset = read_u64(buf, &mut cur)?;
            let type_name = ggml_type_name(ggml_type).to_string();
            *type_histogram.entry(type_name.clone()).or_insert(0) += 1;

            raw_tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                type_name,
                rel_offset,
                abs_offset: 0,
                byte_len: 0,
            });
        }

        let data_offset = align_up(cur, alignment);
        let file_bytes = buf.len();

        for t in &mut raw_tensors {
            let abs = data_offset.saturating_add(t.rel_offset as usize);
            t.abs_offset = abs;
            let elems: usize = t.dims.iter().fold(1usize, |acc, &d| acc.saturating_mul(d as usize));
            t.byte_len = estimate_tensor_bytes(t.ggml_type, elems)
                .unwrap_or_else(|| file_bytes.saturating_sub(abs));
        }

        let vocab_size = vocab.len();
        Ok(Self {
            mmap,
            meta: GgufMetadata {
                version,
                tensor_count,
                kv_count,
                alignment,
                data_offset,
                file_bytes,
                architecture,
                model_name,
                context_length,
                embedding_length,
                block_count,
                head_count,
                head_count_kv,
                rope_freq_base,
                rms_eps,
                vocab_size,
                bos_token_id,
                eos_token_id,
                type_histogram,
            },
            tensors: raw_tensors,
            vocab,
        })
    }

    pub fn first_ternary_tensor(&self) -> Option<&TensorInfo> {
        self.tensors
            .iter()
            .find(|t| (t.ggml_type == 36 || t.ggml_type == 35) && t.dims.len() == 2)
    }

    pub fn tensor_by_name(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn tensor_slice(&self, t: &TensorInfo) -> Result<&[u8], String> {
        let end = t.abs_offset.checked_add(t.byte_len).ok_or("Tensor offset overflow")?;
        if end > self.mmap.len() {
            return Err(format!(
                "Tensor '{}' out of bounds ({}..{} > {})",
                t.name, t.abs_offset, end, self.mmap.len()
            ));
        }
        Ok(&self.mmap[t.abs_offset..end])
    }

    pub fn read_1d_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let t = self
            .tensor_by_name(name)
            .ok_or_else(|| format!("Missing tensor '{name}'"))?;
        let slice = self.tensor_slice(t)?;
        let n = t.dims.iter().fold(1usize, |a, &d| a * d as usize);
        match t.ggml_type {
            0 => Ok((0..n)
                .map(|i| f32::from_le_bytes(slice[i * 4..i * 4 + 4].try_into().unwrap()))
                .collect()),
            1 => Ok((0..n)
                .map(|i| f16_to_f32(u16::from_le_bytes([slice[i * 2], slice[i * 2 + 1]])))
                .collect()),
            30 => Ok((0..n)
                .map(|i| bf16_to_f32(u16::from_le_bytes([slice[i * 2], slice[i * 2 + 1]])))
                .collect()),
            other => Err(format!("Unsupported 1D tensor type {other} for '{name}'")),
        }
    }

    pub fn embed_row(&self, t: &TensorInfo, token_id: usize, out: &mut [f32]) -> Result<(), String> {
        let dim = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        if token_id >= rows || out.len() != dim {
            return Err(format!("Embedding lookup out of range: tok={token_id}, rows={rows}"));
        }
        let slice = self.tensor_slice(t)?;
        match t.ggml_type {
            0 => {
                let base = token_id * dim * 4;
                for i in 0..dim {
                    out[i] = f32::from_le_bytes(slice[base + i * 4..base + i * 4 + 4].try_into().unwrap());
                }
            }
            1 => {
                let base = token_id * dim * 2;
                for i in 0..dim {
                    out[i] = f16_to_f32(u16::from_le_bytes([slice[base + i * 2], slice[base + i * 2 + 1]]));
                }
            }
            30 => {
                let base = token_id * dim * 2;
                for i in 0..dim {
                    out[i] = bf16_to_f32(u16::from_le_bytes([slice[base + i * 2], slice[base + i * 2 + 1]]));
                }
            }
            8 => {
                let blocks = dim.div_ceil(32);
                let row_off = token_id * blocks * 34;
                for b in 0..blocks {
                    let bo = row_off + b * 34;
                    let d = f16_to_f32(u16::from_le_bytes([slice[bo], slice[bo + 1]]));
                    for j in 0..32 {
                        let idx = b * 32 + j;
                        if idx < dim {
                            out[idx] = (slice[bo + 2 + j] as i8) as f32 * d;
                        }
                    }
                }
            }
            other => return Err(format!("Unsupported embedding type {other} ({})", t.type_name)),
        }
        Ok(())
    }

    pub fn matvec_dense_f32(&self, t: &TensorInfo, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        if x.len() != cols || out.len() != rows {
            return Err("Dense matvec shape mismatch".into());
        }
        let slice = self.tensor_slice(t)?;
        match t.ggml_type {
            0 => {
                out.par_iter_mut().enumerate().for_each(|(r, slot)| {
                    let base = r * cols * 4;
                    let mut sum = 0.0f32;
                    for c in 0..cols {
                        let w = f32::from_le_bytes(slice[base + c * 4..base + c * 4 + 4].try_into().unwrap());
                        sum += w * x[c];
                    }
                    *slot = sum;
                });
            }
            1 => {
                out.par_iter_mut().enumerate().for_each(|(r, slot)| {
                    let base = r * cols * 2;
                    let mut sum = 0.0f32;
                    for c in 0..cols {
                        let w = f16_to_f32(u16::from_le_bytes([slice[base + c * 2], slice[base + c * 2 + 1]]));
                        sum += w * x[c];
                    }
                    *slot = sum;
                });
            }
            30 => {
                out.par_iter_mut().enumerate().for_each(|(r, slot)| {
                    let base = r * cols * 2;
                    let mut sum = 0.0f32;
                    for c in 0..cols {
                        let w = bf16_to_f32(u16::from_le_bytes([slice[base + c * 2], slice[base + c * 2 + 1]]));
                        sum += w * x[c];
                    }
                    *slot = sum;
                });
            }
            8 => {
                let blocks = cols.div_ceil(32);
                out.par_iter_mut().enumerate().for_each(|(r, slot)| {
                    let row_off = r * blocks * 34;
                    let mut sum = 0.0f32;
                    for b in 0..blocks {
                        let bo = row_off + b * 34;
                        let d = f16_to_f32(u16::from_le_bytes([slice[bo], slice[bo + 1]]));
                        let mut bsum = 0.0f32;
                        for j in 0..32 {
                            let idx = b * 32 + j;
                            if idx < cols {
                                bsum += (slice[bo + 2 + j] as i8) as f32 * x[idx];
                            }
                        }
                        sum += bsum * d;
                    }
                    *slot = sum;
                });
            }
            other => return Err(format!("Unsupported dense matvec type {other}")),
        }
        Ok(())
    }

    /// Multi-core (rayon) zero-copy SIMD ternary matvec using verified 128/32 I2_S interleaving.
    pub fn matvec_ternary_i8(&self, t: &TensorInfo, input: &[i8], out: &mut [f32]) -> Result<(f64, f32), String> {
        self.matvec_ternary_impl(t, input, out, true, true)
    }

    /// Single-thread scalar reference kernel for apples-to-apples benchmarking.
    pub fn matvec_ternary_i8_scalar(&self, t: &TensorInfo, input: &[i8], out: &mut [f32]) -> Result<(f64, f32), String> {
        self.matvec_ternary_impl(t, input, out, false, false)
    }

    fn matvec_ternary_impl(
        &self,
        t: &TensorInfo,
        input: &[i8],
        out: &mut [f32],
        use_simd: bool,
        parallel: bool,
    ) -> Result<(f64, f32), String> {
        if t.dims.len() != 2 {
            return Err(format!("Expected 2D tensor, got {:?}", t.dims));
        }
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        if input.len() != cols || out.len() != rows {
            return Err(format!("Shape mismatch: tensor=[{cols},{rows}], in={}, out={}", input.len(), out.len()));
        }
        let slice = self.tensor_slice(t)?;

        match t.ggml_type {
            36 => {
                // Microsoft BitNet I2_S (QK_I2_S = 128):
                // 32-byte blocks where byte p holds {p, 32+p, 64+p, 96+p} at shifts 6, 4, 2, 0.
                let packed_row = cols.div_ceil(4);
                let packed_total = rows * packed_row;
                let scale = if slice.len() >= packed_total + 4 {
                    f32::from_le_bytes(slice[packed_total..packed_total + 4].try_into().unwrap())
                } else {
                    1.0
                };
                let run_row = |(r, slot): (usize, &mut f32)| {
                    let row_bytes = &slice[r * packed_row..(r + 1) * packed_row];
                    let acc = if use_simd {
                        dot_i2s_128_simd(row_bytes, input, cols)
                    } else {
                        dot_i2s_128_scalar(row_bytes, input, cols)
                    };
                    *slot = (acc as f32) * scale;
                };
                if parallel {
                    out.par_iter_mut().enumerate().for_each(run_row);
                } else {
                    out.iter_mut().enumerate().for_each(run_row);
                }
                let sum_out: f64 = out.iter().map(|&v| v as f64).sum();
                Ok((sum_out, scale))
            }
            35 => {
                // Mainline llama.cpp TQ2_0: 66 bytes per 256 weights (64 bytes qs + 2 bytes f16 scale d)
                let blocks_per_row = cols.div_ceil(256);
                let row_bytes_len = blocks_per_row * 66;
                let run_row = |(r, slot): (usize, &mut f32)| {
                    let row_slice = &slice[r * row_bytes_len..(r + 1) * row_bytes_len];
                    let mut row_f32 = 0.0f32;
                    for blk in 0..blocks_per_row {
                        let bslice = &row_slice[blk * 66..(blk + 1) * 66];
                        let d = f16_to_f32(u16::from_le_bytes([bslice[64], bslice[65]]));
                        let base_c = blk * 256;
                        let block_cols = (cols - base_c).min(256);
                        let acc = dot_tq2_0_scalar(&bslice[0..64], &input[base_c..base_c + block_cols], block_cols);
                        row_f32 += (acc as f32) * d;
                    }
                    *slot = row_f32;
                };
                if parallel {
                    out.par_iter_mut().enumerate().for_each(run_row);
                } else {
                    out.iter_mut().enumerate().for_each(run_row);
                }
                let sum_out: f64 = out.iter().map(|&v| v as f64).sum();
                Ok((sum_out, 1.0))
            }
            other => Err(format!("Tensor '{}' uses unsupported type {} ({})", t.name, other, t.type_name)),
        }
    }
}

// ==================== VERIFIED 128/32 I2_S SIMD KERNELS (AVX2 & NEON) ====================

pub fn active_simd_backend() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return "x86_64-AVX2-I2S128+Rayon";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return "aarch64-NEON-I2S128+Rayon";
    }
    "scalar-I2S128+Rayon"
}

#[inline]
pub fn dot_i2s_128_simd(packed: &[u8], input: &[i8], cols: usize) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { dot_i2s_128_avx2(packed, input, cols) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { dot_i2s_128_neon(packed, input, cols) };
    }
    dot_i2s_128_scalar(packed, input, cols)
}

/// Scalar reference for Microsoft BitNet I2_S (QK_I2_S = 128):
/// Within each 32-byte block, byte p (0..32) holds weights {p, 32+p, 64+p, 96+p} at shifts 6, 4, 2, 0.
#[inline]
pub fn dot_i2s_128_scalar(packed: &[u8], input: &[i8], cols: usize) -> i32 {
    let mut acc: i32 = 0;
    let mut b_off = 0usize;
    let mut c = 0usize;

    while c + 128 <= cols && b_off + 32 <= packed.len() {
        let blk = &packed[b_off..b_off + 32];
        for p in 0..32 {
            let byte = blk[p];
            let q0 = ((byte >> 6) & 0b11) as i32 - 1;
            let q1 = ((byte >> 4) & 0b11) as i32 - 1;
            let q2 = ((byte >> 2) & 0b11) as i32 - 1;
            let q3 = (byte & 0b11) as i32 - 1;
            acc += q0 * (input[c + p] as i32);
            acc += q1 * (input[c + 32 + p] as i32);
            acc += q2 * (input[c + 64 + p] as i32);
            acc += q3 * (input[c + 96 + p] as i32);
        }
        b_off += 32;
        c += 128;
    }

    // Tail (if cols is not a multiple of 128)
    let rem = cols - c;
    if rem > 0 {
        let group_stride = rem.div_ceil(4);
        for p in 0..group_stride {
            if b_off + p >= packed.len() { break; }
            let byte = packed[b_off + p];
            for g in 0..4 {
                let idx = c + g * group_stride + p;
                if idx < cols {
                    let q = ((byte >> (6 - 2 * g)) & 0b11) as i32 - 1;
                    acc += q * (input[idx] as i32);
                }
            }
        }
    }
    acc
}

/// Zero-shuffle x86_64 AVX2 I2_S kernel:
/// Because I2_S packs {p, 32+p, 64+p, 96+p} into byte p at shifts {6, 4, 2, 0},
/// each shifted 32-byte register aligns directly with a contiguous 32-byte input load!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i2s_128_avx2(packed: &[u8], input: &[i8], cols: usize) -> i32 {
    use std::arch::x86_64::*;

    let mask3 = _mm256_set1_epi8(0x03);
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();

    let mut b_off = 0usize;
    let mut c = 0usize;
    let p_ptr = packed.as_ptr();
    let in_ptr = input.as_ptr();

    while c + 128 <= cols && b_off + 32 <= packed.len() {
        let pb = _mm256_loadu_si256(p_ptr.add(b_off) as *const __m256i);

        let w0 = _mm256_and_si256(_mm256_srli_epi16(pb, 6), mask3);
        let w1 = _mm256_and_si256(_mm256_srli_epi16(pb, 4), mask3);
        let w2 = _mm256_and_si256(_mm256_srli_epi16(pb, 2), mask3);
        let w3 = _mm256_and_si256(pb, mask3);

        let x0 = _mm256_loadu_si256(in_ptr.add(c) as *const __m256i);
        let x1 = _mm256_loadu_si256(in_ptr.add(c + 32) as *const __m256i);
        let x2 = _mm256_loadu_si256(in_ptr.add(c + 64) as *const __m256i);
        let x3 = _mm256_loadu_si256(in_ptr.add(c + 96) as *const __m256i);

        let p0 = _mm256_sub_epi16(_mm256_maddubs_epi16(w0, x0), _mm256_maddubs_epi16(ones_u8, x0));
        let p1 = _mm256_sub_epi16(_mm256_maddubs_epi16(w1, x1), _mm256_maddubs_epi16(ones_u8, x1));
        let p2 = _mm256_sub_epi16(_mm256_maddubs_epi16(w2, x2), _mm256_maddubs_epi16(ones_u8, x2));
        let p3 = _mm256_sub_epi16(_mm256_maddubs_epi16(w3, x3), _mm256_maddubs_epi16(ones_u8, x3));

        let p0123 = _mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p0123, ones_i16));

        b_off += 32;
        c += 128;
    }

    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    let mut total: i32 = lanes.iter().sum();

    if c < cols {
        total += dot_i2s_128_scalar(&packed[b_off..], &input[c..], cols - c);
    }
    total
}

/// Verified aarch64 NEON I2_S 128/32 kernel (processes two 16-byte halves per 32-byte block).
#[cfg(target_arch = "aarch64")]
unsafe fn dot_i2s_128_neon(packed: &[u8], input: &[i8], cols: usize) -> i32 {
    use std::arch::aarch64::*;

    let mask3 = vdupq_n_u8(0x03);
    let ones_s8 = vdupq_n_s8(1);
    let mut acc = vdupq_n_s32(0);

    let mut b_off = 0usize;
    let mut c = 0usize;
    let p_ptr = packed.as_ptr();
    let in_ptr = input.as_ptr();

    while c + 128 <= cols && b_off + 32 <= packed.len() {
        for half in [0usize, 16usize] {
            let pb = vld1q_u8(p_ptr.add(b_off + half));
            let q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(pb, 6), mask3)), ones_s8);
            let q1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(pb, 4), mask3)), ones_s8);
            let q2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(pb, 2), mask3)), ones_s8);
            let q3 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pb, mask3)), ones_s8);

            let x0 = vld1q_s8(in_ptr.add(c + half));
            let x1 = vld1q_s8(in_ptr.add(c + 32 + half));
            let x2 = vld1q_s8(in_ptr.add(c + 64 + half));
            let x3 = vld1q_s8(in_ptr.add(c + 96 + half));

            let mut p_lo = vmull_s8(vget_low_s8(q0), vget_low_s8(x0));
            p_lo = vmlal_s8(p_lo, vget_low_s8(q1), vget_low_s8(x1));
            p_lo = vmlal_s8(p_lo, vget_low_s8(q2), vget_low_s8(x2));
            p_lo = vmlal_s8(p_lo, vget_low_s8(q3), vget_low_s8(x3));

            let mut p_hi = vmull_high_s8(q0, x0);
            p_hi = vmlal_high_s8(p_hi, q1, x1);
            p_hi = vmlal_high_s8(p_hi, q2, x2);
            p_hi = vmlal_high_s8(p_hi, q3, x3);

            acc = vpadalq_s16(acc, p_lo);
            acc = vpadalq_s16(acc, p_hi);
        }
        b_off += 32;
        c += 128;
    }

    let mut total = vaddvq_s32(acc);
    if c < cols {
        total += dot_i2s_128_scalar(&packed[b_off..], &input[c..], cols - c);
    }
    total
}

#[inline]
fn dot_tq2_0_scalar(qs: &[u8], input: &[i8], cols: usize) -> i32 {
    let mut acc: i32 = 0;
    for half in 0..2 {
        let base_c = half * 128;
        let base_b = half * 32;
        for g in 0..4 {
            let shift = g * 2;
            for p in 0..32 {
                let idx = base_c + g * 32 + p;
                if idx < cols {
                    let q = ((qs[base_b + p] >> shift) & 0b11) as i32 - 1;
                    acc += q * (input[idx] as i32);
                }
            }
        }
    }
    acc
}

// ==================== DEMO GGUF GENERATOR & HELPERS ====================

pub fn generate_demo_bitnet_gguf(path: &Path, cols: usize, rows: usize) -> Result<usize, String> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    let mut hdr = Vec::new();
    hdr.extend_from_slice(GGUF_MAGIC);
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&1u64.to_le_bytes());
    hdr.extend_from_slice(&5u64.to_le_bytes());

    write_kv_str(&mut hdr, "general.architecture", "bitnet-b1.58");
    write_kv_str(&mut hdr, "general.name", "BitNet-b1.58-2B-4T-Demo-I2_S");
    write_kv_u32(&mut hdr, "bitnet-b1.58.context_length", 4096);
    write_kv_u32(&mut hdr, "bitnet-b1.58.embedding_length", cols as u32);
    write_kv_u32(&mut hdr, "bitnet-b1.58.block_count", 30);

    write_gguf_str(&mut hdr, "blk.0.ffn_down.weight");
    hdr.extend_from_slice(&2u32.to_le_bytes());
    hdr.extend_from_slice(&(cols as u64).to_le_bytes());
    hdr.extend_from_slice(&(rows as u64).to_le_bytes());
    hdr.extend_from_slice(&36u32.to_le_bytes());
    hdr.extend_from_slice(&0u64.to_le_bytes());

    let aligned = align_up(hdr.len(), 32);
    hdr.resize(aligned, 0);

    let mut f = File::create(path).map_err(|e| format!("create demo gguf: {e}"))?;
    f.write_all(&hdr).map_err(|e| e.to_string())?;

    let packed_row = cols.div_ceil(4);
    let mut row_buf = vec![0u8; packed_row];
    let mut state: u64 = 0x517C_C1B7_2722_0A95;
    for _ in 0..rows {
        for slot in &mut row_buf {
            let mut b = 0u8;
            for k in 0..4 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let code = (state % 3) as u8;
                b |= code << (6 - k * 2);
            }
            *slot = b;
        }
        f.write_all(&row_buf).map_err(|e| e.to_string())?;
    }
    let mut trailer = [0u8; 32];
    trailer[0..4].copy_from_slice(&0.6178638f32.to_le_bytes());
    f.write_all(&trailer).map_err(|e| e.to_string())?;

    Ok(aligned + rows * packed_row + 32)
}

fn ggml_type_name(id: u32) -> &'static str {
    match id {
        0 => "F32", 1 => "F16", 2 => "Q4_0", 3 => "Q4_1", 6 => "Q5_0", 7 => "Q5_1",
        8 => "Q8_0", 9 => "Q8_1", 10 => "Q2_K", 11 => "Q3_K", 12 => "Q4_K", 13 => "Q5_K",
        14 => "Q6_K", 30 => "BF16", 34 => "TQ1_0", 35 => "TQ2_0", 36 => "I2_S", _ => "OTHER",
    }
}

fn estimate_tensor_bytes(ggml_type: u32, elems: usize) -> Option<usize> {
    match ggml_type {
        0 => Some(elems * 4),
        1 | 30 => Some(elems * 2),
        2 => Some(elems.div_ceil(32) * 18),
        8 => Some(elems.div_ceil(32) * 34),
        34 => Some(elems.div_ceil(256) * 54),
        35 => Some(elems.div_ceil(256) * 66),
        36 => Some(elems.div_ceil(4) + 32),
        _ => None,
    }
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    let f_bits = if exp == 0 {
        if frac == 0 { sign } else {
            let mut e = 127 - 14;
            let mut f = frac;
            while (f & 0x0400) == 0 { f <<= 1; e -= 1; }
            sign | (e << 23) | ((f & 0x03FF) << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(f_bits)
}

pub fn bf16_to_f32(bits: u16) -> f32 { f32::from_bits((bits as u32) << 16) }

fn align_up(v: usize, align: usize) -> usize {
    if align <= 1 { return v; }
    (v + align - 1) & !(align - 1)
}

fn read_u32(buf: &[u8], cur: &mut usize) -> Result<u32, String> {
    if *cur + 4 > buf.len() { return Err("Unexpected EOF reading u32".into()); }
    let v = u32::from_le_bytes(buf[*cur..*cur + 4].try_into().unwrap());
    *cur += 4;
    Ok(v)
}

fn read_f32(buf: &[u8], cur: &mut usize) -> Result<f32, String> {
    if *cur + 4 > buf.len() { return Err("Unexpected EOF reading f32".into()); }
    let v = f32::from_le_bytes(buf[*cur..*cur + 4].try_into().unwrap());
    *cur += 4;
    Ok(v)
}

fn read_u64(buf: &[u8], cur: &mut usize) -> Result<u64, String> {
    if *cur + 8 > buf.len() { return Err("Unexpected EOF reading u64".into()); }
    let v = u64::from_le_bytes(buf[*cur..*cur + 8].try_into().unwrap());
    *cur += 8;
    Ok(v)
}

fn read_str(buf: &[u8], cur: &mut usize) -> Result<String, String> {
    let len = read_u64(buf, cur)? as usize;
    if *cur + len > buf.len() { return Err("Unexpected EOF reading GGUF string".into()); }
    let s = String::from_utf8_lossy(&buf[*cur..*cur + len]).to_string();
    *cur += len;
    Ok(s)
}

fn skip_value(buf: &[u8], cur: &mut usize, vtype: u32) -> Result<(), String> {
    let scalar_len = match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    };
    if let Some(n) = scalar_len {
        if *cur + n > buf.len() { return Err("Unexpected EOF skipping scalar".into()); }
        *cur += n;
        return Ok(());
    }
    match vtype {
        8 => { let _ = read_str(buf, cur)?; Ok(()) }
        9 => {
            let elem_type = read_u32(buf, cur)?;
            let count = read_u64(buf, cur)?;
            for _ in 0..count { skip_value(buf, cur, elem_type)?; }
            Ok(())
        }
        other => Err(format!("Unknown GGUF metadata value type {other}")),
    }
}

fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    write_gguf_str(buf, k);
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(buf, v);
}

fn write_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    write_gguf_str(buf, k);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i2s_128_simd_matches_scalar_exact() {
        for &cols in &[128usize, 256, 2560, 6912] {
            let packed_len = cols.div_ceil(4);
            let mut state: u64 = 0xCAFE_BABE_1234_5678 ^ (cols as u64);
            let mut packed = vec![0u8; packed_len];
            for slot in &mut packed {
                let mut b = 0u8;
                for k in 0..4 {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    b |= ((state % 3) as u8) << (6 - k * 2);
                }
                *slot = b;
            }
            let input: Vec<i8> = (0..cols)
                .map(|i| match i % 5 {
                    0 => i8::MIN,
                    1 => i8::MAX,
                    _ => ((i as i32 * 37) % 255 - 128) as i8,
                })
                .collect();

            let s = dot_i2s_128_scalar(&packed, &input, cols);
            let v = dot_i2s_128_simd(&packed, &input, cols);
            assert_eq!(s, v, "I2_S 128/32 SIMD mismatch for cols={cols} ({})", active_simd_backend());
        }
    }
}
