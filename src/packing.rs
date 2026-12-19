//! # Packing activations into 8-bit blocks (the fast mode)
//!
//! The exact mode multiplies float32 activations by the dequantised weights. The fast mode does this instead:
//! before a product with quantised weights, each row of activations is packed into blocks of 8-bit integers with
//! one scale per block, and the product sums integer products block by block. The weights decide the packing:
//!
//! ```text
//!   Q4_0, Q5_0, Q8_0 weights (and the other    ->  Q8_0: blocks of 32, an f16 scale     quantize_row_q8_0 ("ref")
//!     32-value formats of VEC_DOT_TYPE)
//!   Q2_K to Q6_K weights (and the IQ and TQ     ->  Q8_K: blocks of 256, an f32 scale    quantize_row_q8_K
//!     formats)
//!   BF16 weights                               ->  each value rounded to bfloat16       round_bf16
//!   F32, F16 weights                           ->  nothing: the exact product
//!   Q4_1, Q5_1 weights                         ->  Q8_1: Q8_0's blocks and scale, and each        quantize_row_q8_1 ("ref")
//!                                                   block's f16 sum s
//! ```
//!
//! This file packs the activations, and keeps the packed rows of a product together with the block sums the products
//! read ([`PackedRows`]). The products are [`crate::packed`]. A GPU kernel that packs activations must give these bytes
//! (tenslib's CUDA kernels are tested against this file), and its products "sum integer products per block and scale by
//! the weight's and the row's block scales in float32" as [`crate::packed`] does.
//!
//! For Q8_0 and Q8_1 the reference packing (multiply by 1 / d, round half away from zero) is the one used, on every
//! device.

// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c quantize_row_q8_0_ref, quantize_row_q8_K_ref (ggml-cpu's
// quantize_row_q8_0 and quantize_row_q8_K). llama.cpp's AVX2 build multiplies by 127 / max and rounds half to even,
// so its packed bytes can differ in the last step on that machine.

use crate::dtype::DTypeId;

/// How the activations are packed for a product with weights of one format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Packing {
    /// Blocks of 32 with an f16 scale: for Q4_0, Q5_0, Q8_0 and the other 32-value formats.
    Q8_0,
    /// Blocks of 256 with an f32 scale: for the K, IQ and TQ formats.
    Q8K,
    /// Q8_0's blocks of 32 and their f16 scale, with each block's sum `s` (the f16 form of the sum of its values times
    /// the unrounded scale): for Q4_1 and Q5_1, whose minimums multiply it.
    Q8_1,
}

impl Packing {
    /// Values per block.
    pub fn block(self) -> usize {
        match self {
            Packing::Q8_0 | Packing::Q8_1 => Q8_0_BLOCK,
            Packing::Q8K => Q8_K_BLOCK,
        }
    }
}

/// The packing of the activations of a product with `dtype` weights, where it is Q8_0, Q8_K or Q8_1.
///
/// By the weights' format: "Q1_0", "Q2_0", "Q4_0",
/// "Q5_0", "Q8_0", "MXFP4", "NVFP4", "IQ4_NL" give "Q8_0"; "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
/// "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "TQ1_0", "TQ2_0" give
/// "Q8_K"; "Q4_1" and "Q5_1" give "Q8_1". `None` for every other type: F32, F16 and F8_E4M3 pack nothing, BF16
/// rounds instead ([`round_bf16`]), and Q8_1 and Q8_K are packing types, never weights.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-cpu/ggml-cpu.c type_traits_cpu[...].vec_dot_type
pub fn vec_dot_packing(dtype: DTypeId) -> Option<Packing> {
    use DTypeId::*;
    match dtype {
        GgmlQ1_0 | GgmlQ2_0 | GgmlQ4_0 | GgmlQ5_0 | GgmlQ8_0 | GgmlMxfp4 | GgmlNvfp4 | GgmlIq4Nl => Some(Packing::Q8_0),
        GgmlQ2K | GgmlQ3K | GgmlQ4K | GgmlQ5K | GgmlQ6K | GgmlIq1S | GgmlIq1M | GgmlIq2Xxs | GgmlIq2Xs | GgmlIq2S
        | GgmlIq3Xxs | GgmlIq3S | GgmlIq4Xs | GgmlTq1_0 | GgmlTq2_0 => Some(Packing::Q8K),
        GgmlQ4_1 | GgmlQ5_1 => Some(Packing::Q8_1),
        _ => None,
    }
}

/// Each value rounded to bfloat16 and widened back: what the fast mode does to the activations of a product with
/// BF16 weights (their packing is BF16 itself).
///
/// On the float32 bits `b`: "if (b &
/// 0x7FFFFFFF) > 0x7F800000: out.append((b >> 16) | 64) else: out.append(((b + 0x7FFF + ((b >> 16) & 1)) >>
/// 16) & 0xFFFF)": to nearest, ties to even, a NaN made quiet. The GPU's `round_bf16` (forward.cu) is the
/// same formula.
pub fn round_bf16(x: &[f32]) -> Vec<f32> {
    let pack = |b: u32| {
        if b & 0x7FFF_FFFF > 0x7F80_0000 { (b >> 16) | 64 } else { ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) & 0xFFFF }
    };
    x.iter().map(|&v| f32::from_bits(pack(v.to_bits()) << 16)).collect()
}

/// Values per Q8_0 block.
pub const Q8_0_BLOCK: usize = 32;
/// Values per Q8_K block.
pub const Q8_K_BLOCK: usize = 256;

/// One row packed as Q8_0: per block of 32, the scale (the f32 value of its f16 form, which is what the
/// dot product reads back) and 32 values.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedQ8_0 {
    /// One per block.
    pub d: Vec<f32>,
    /// `Q8_0_BLOCK` per block.
    pub qs: Vec<i8>,
}

/// One row packed as Q8_K: per block of 256, an f32 scale and 256 values.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedQ8K {
    /// One per block.
    pub d: Vec<f32>,
    /// `Q8_K_BLOCK` per block.
    pub qs: Vec<i8>,
}

/// C's `roundf`: half away from zero.
fn round_half_away(x: f32) -> f32 {
    x.round()
}

/// `quantize_row_q8_0` ("ref"): `x.len()` must be a multiple of 32.
///
/// The reference packing, where each step is one float32 operation:
/// `amax = max(abs(v)); d = fl32(amax / 127.0); idv = fl32(1.0 / d) if d else 0.0;
/// qs = [round_half_away(fl32(v * idv))]; out (f16round(d), qs)`.
///
/// # Panics
///
/// If `x.len()` is not a multiple of 32.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c quantize_row_q8_0_ref
pub fn quantize_row_q8_0(x: &[f32]) -> PackedQ8_0 {
    assert!(x.len().is_multiple_of(Q8_0_BLOCK), "Q8_0 packs whole blocks of 32");
    let blocks = x.len() / Q8_0_BLOCK;
    let mut out = PackedQ8_0 { d: Vec::with_capacity(blocks), qs: Vec::with_capacity(x.len()) };
    for blk in x.as_chunks::<Q8_0_BLOCK>().0 {
        let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let idv = if d != 0.0 { 1.0 / d } else { 0.0 };
        // The values are within +-127 after the rounding, so the cast does not saturate.
        out.qs.extend(blk.iter().map(|&v| round_half_away(v * idv) as i8));
        out.d.push(half::f16::from_f32(d).to_f32());
    }
    out
}

/// `quantize_row_q8_K`: `x.len()` must be a multiple of 256.
///
/// The reference packing: the first element of largest magnitude `mx`
/// (with its sign); with `amax == 0` a zero block; else `iscale = fl32(-127.0 / mx)`,
/// `qs = [min(127, round_half_even(fl32(iscale * v)))]` and `d = fl32(1.0 / iscale)`, stored as f32.
///
/// # Panics
///
/// If `x.len()` is not a multiple of 256.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c quantize_row_q8_K_ref
pub fn quantize_row_q8_k(x: &[f32]) -> PackedQ8K {
    assert!(x.len().is_multiple_of(Q8_K_BLOCK), "Q8_K packs whole blocks of 256");
    let blocks = x.len() / Q8_K_BLOCK;
    let mut out = PackedQ8K { d: Vec::with_capacity(blocks), qs: Vec::with_capacity(x.len()) };
    for blk in x.as_chunks::<Q8_K_BLOCK>().0 {
        let (mut amax, mut mx) = (0.0f32, 0.0f32);
        for &v in blk {
            if v.abs() > amax {
                amax = v.abs();
                mx = v;
            }
        }
        if amax == 0.0 {
            out.d.push(0.0);
            out.qs.extend(std::iter::repeat_n(0i8, Q8_K_BLOCK));
            continue;
        }
        let iscale = -127.0 / mx;
        // round_half_even, then min(127, ...): -iscale * mx is 127, so only rounding can reach 128.
        out.qs.extend(blk.iter().map(|&v| (iscale * v).round_ties_even().min(127.0) as i8));
        out.d.push(1.0 / iscale);
    }
    out
}

/// One row packed as Q8_1: Q8_0's scales and values, and per block its sum `s`.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedQ8_1 {
    /// One per block: the f32 value of the scale's f16 form, as Q8_0's.
    pub d: Vec<f32>,
    /// One per block: the f32 value of the f16 form of `fl32(sum * d)`, `sum` the block's 32 values added as
    /// integers and `d` the unrounded scale.
    pub s: Vec<f32>,
    /// `Q8_0_BLOCK` per block.
    pub qs: Vec<i8>,
}

/// `quantize_row_q8_1` ("ref"): `x.len()` must be a multiple of 32.
///
/// [`quantize_row_q8_0`]'s values and scale (the same steps, the same bytes), and per block `s = f16round(fl32(sum *
/// d))`, with `sum` the integer sum of the block's 32 values and `d = fl32(amax / 127.0)` before its rounding to f16.
///
/// # Panics
///
/// If `x.len()` is not a multiple of 32.
// UPSTREAM llama.cpp a9d9b7e28652 ggml/src/ggml-quants.c quantize_row_q8_1_ref
pub fn quantize_row_q8_1(x: &[f32]) -> PackedQ8_1 {
    let p = quantize_row_q8_0(x);
    q8_1_from(x, p)
}

/// Q8_1 from the Q8_0 packing of `x`: the block sums added.
fn q8_1_from(x: &[f32], p: PackedQ8_0) -> PackedQ8_1 {
    let s = x
        .as_chunks::<Q8_0_BLOCK>()
        .0
        .iter()
        .zip(p.qs.as_chunks::<Q8_0_BLOCK>().0)
        .map(|(blk, qs)| {
            let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let sum: i32 = qs.iter().map(|&q| i32::from(q)).sum();
            half::f16::from_f32(sum as f32 * d).to_f32()
        })
        .collect();
    PackedQ8_1 { d: p.d, s, qs: p.qs }
}

/// [`quantize_row_q8_0`], with AVX2 where the CPU has it: the same bytes (`the_fast_packing_is_the_reference`).
fn pack_q8_0(x: &[f32]) -> PackedQ8_0 {
    #[cfg(target_arch = "x86_64")]
    if x86::available() {
        // SAFETY: the CPU has AVX2 and F16C (just checked).
        return unsafe { x86::quantize_row_q8_0(x) };
    }
    quantize_row_q8_0(x)
}

/// [`quantize_row_q8_k`], with AVX2 where the CPU has it: the same bytes.
fn pack_q8_k(x: &[f32]) -> PackedQ8K {
    #[cfg(target_arch = "x86_64")]
    if x86::available() {
        // SAFETY: the CPU has AVX2 (just checked).
        return unsafe { x86::quantize_row_q8_k(x) };
    }
    quantize_row_q8_k(x)
}

/// The packing with AVX2. Each step is the reference's, so the bytes are the same: the same f32
/// operations, eight values at a time; rounding half away from zero is the truncation plus one step
/// away from zero where the dropped fraction is a half or more (exact for every f32); and Rust's
/// saturating conversion to i8 is a clamp to [-128, 127] with NaN made 0.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::sync::OnceLock;

    use super::{PackedQ8_0, PackedQ8K, Q8_0_BLOCK, Q8_K_BLOCK};

    /// Whether this CPU has AVX2 and F16C.
    pub(super) fn available() -> bool {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c"))
    }

    /// The eight values of `x` from `at`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn load(x: &[f32], at: usize) -> __m256 {
        let v: &[f32; 8] = x[at..at + 8].try_into().expect("8 values");
        // SAFETY: `v` is 8 readable f32; the load needs no alignment.
        unsafe { _mm256_loadu_ps(v.as_ptr()) }
    }

    /// `|v|`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn abs(v: __m256) -> __m256 {
        _mm256_andnot_ps(_mm256_set1_ps(-0.0), v)
    }

    /// The largest of the eight lanes; NaN lanes never win, as in the reference's `max`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn max_of(v: __m256) -> f32 {
        let mut lanes = [0.0f32; 8];
        // SAFETY: `lanes` is 8 writable f32; the store needs no alignment.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), v) };
        lanes.iter().fold(0.0f32, |m, &v| m.max(v))
    }

    /// Rust's `v as i8` of eight rounded values: NaN becomes 0, the rest are clamped to [-128, 127].
    #[inline]
    #[target_feature(enable = "avx2")]
    fn to_i32(v: __m256) -> __m256i {
        let v = _mm256_and_ps(v, _mm256_cmp_ps::<_CMP_ORD_Q>(v, v));
        _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(v, _mm256_set1_ps(-128.0)), _mm256_set1_ps(127.0)))
    }

    /// Four registers of eight 32-bit values in [-128, 127], as 32 bytes in order.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn to_bytes(v: [__m256i; 4]) -> [i8; 32] {
        // The packing instructions work within 128-bit halves; the permutation puts the 8 groups of 4 back in order.
        let lo = _mm256_packs_epi32(v[0], v[1]);
        let hi = _mm256_packs_epi32(v[2], v[3]);
        let bytes = _mm256_packs_epi16(lo, hi);
        let ordered = _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        let mut out = [0i8; 32];
        // SAFETY: `out` is 32 writable bytes; the store needs no alignment.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), ordered) };
        out
    }

    /// [`super::quantize_row_q8_0`].
    #[target_feature(enable = "avx2,f16c")]
    pub(super) fn quantize_row_q8_0(x: &[f32]) -> PackedQ8_0 {
        assert!(x.len().is_multiple_of(Q8_0_BLOCK), "Q8_0 packs whole blocks of 32");
        let blocks = x.len() / Q8_0_BLOCK;
        let mut out = PackedQ8_0 { d: Vec::with_capacity(blocks), qs: Vec::with_capacity(x.len()) };
        for b in 0..blocks {
            // Plain arrays and loops, never `array::map`: see `packed`'s x86 module.
            let mut v = [_mm256_setzero_ps(); 4];
            for (k, v) in v.iter_mut().enumerate() {
                *v = load(x, Q8_0_BLOCK * b + 8 * k);
            }
            // A NaN lane keeps the running maximum (the second operand), as the reference ignores NaN.
            let most = v.iter().fold(_mm256_setzero_ps(), |most, &v| _mm256_max_ps(abs(v), most));
            let amax = max_of(most);
            let d = amax / 127.0;
            let idv = _mm256_set1_ps(if d != 0.0 { 1.0 / d } else { 0.0 });
            let (sign, half, one) = (_mm256_set1_ps(-0.0), _mm256_set1_ps(0.5), _mm256_set1_ps(1.0));
            let mut q = [_mm256_setzero_si256(); 4];
            for (q, &v) in q.iter_mut().zip(&v) {
                let s = _mm256_mul_ps(v, idv);
                // roundf: the truncation, then one more step away from zero for a fraction of a half or more.
                let t = _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(s);
                let up = _mm256_cmp_ps::<_CMP_GE_OQ>(abs(_mm256_sub_ps(s, t)), half);
                let step = _mm256_or_ps(_mm256_and_ps(s, sign), one);
                *q = to_i32(_mm256_add_ps(t, _mm256_and_ps(up, step)));
            }
            out.qs.extend_from_slice(&to_bytes(q));
            out.d.push(half::f16::from_f32(d).to_f32());
        }
        out
    }

    /// [`super::quantize_row_q8_k`].
    #[target_feature(enable = "avx2")]
    pub(super) fn quantize_row_q8_k(x: &[f32]) -> PackedQ8K {
        assert!(x.len().is_multiple_of(Q8_K_BLOCK), "Q8_K packs whole blocks of 256");
        let blocks = x.len() / Q8_K_BLOCK;
        let mut out = PackedQ8K { d: Vec::with_capacity(blocks), qs: Vec::with_capacity(x.len()) };
        for b in 0..blocks {
            let blk = &x[Q8_K_BLOCK * b..Q8_K_BLOCK * (b + 1)];
            let mut most = _mm256_setzero_ps();
            for k in 0..32 {
                most = _mm256_max_ps(abs(load(blk, 8 * k)), most);
            }
            let amax = max_of(most);
            if amax == 0.0 {
                out.d.push(0.0);
                out.qs.extend(std::iter::repeat_n(0i8, Q8_K_BLOCK));
                continue;
            }
            // The first value of that magnitude, with its sign.
            let mx = *blk.iter().find(|v| v.abs() == amax).expect("amax is one of the magnitudes");
            let iscale = -127.0 / mx;
            let scale = _mm256_set1_ps(iscale);
            for k in 0..8 {
                let mut q = [_mm256_setzero_si256(); 4];
                for (j, q) in q.iter_mut().enumerate() {
                    let s = _mm256_mul_ps(scale, load(blk, 32 * k + 8 * j));
                    let rounded = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(s);
                    // min(127, ...) first, as the reference: NaN gives 127 there too.
                    *q = to_i32(_mm256_min_ps(rounded, _mm256_set1_ps(127.0)));
                }
                out.qs.extend_from_slice(&to_bytes(q));
            }
            out.d.push(1.0 / iscale);
        }
        out
    }
}

/// One row's part of [`PackedRows`]: its values, scales, sums and Q8_1's block sums.
type PackedRow = (Vec<i8>, Vec<f32>, Vec<i16>, Vec<f32>);

/// The `n` rows of activations of one product, packed (`n * cols` values, row after row), with the sums
/// of packed values that the products take whole.
///
/// The sums are those of the packed integers, so they are exact: for Q8_0 and Q8_1, one per block (its 32 values,
/// which Q4_0's and Q5_0's offsets of 8 and 16 multiply); for Q8_K, per block of 256, the 16 sums of 16
/// values (GGUF's `bsums`, for Q6_K's offset of 32) and then the 8 sums of 32 (for the minimums of Q4_K and
/// Q5_K), 24 in all. Q8_1 also keeps its own block sums `s` in float ([`PackedRows::q8_1_sums`]), which Q4_1's and
/// Q5_1's minimums multiply.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedRows {
    packing: Packing,
    n: usize,
    cols: usize,
    qs: Vec<i8>,
    /// One scale per block, row after row.
    d: Vec<f32>,
    /// [`Self::SUMS_Q8_0`] or [`Self::SUMS_Q8K`] per block, row after row.
    sums: Vec<i16>,
    /// Q8_1's `s`, one per block, row after row; empty for the other packings.
    s: Vec<f32>,
}

impl PackedRows {
    /// Sums per Q8_0 block.
    pub const SUMS_Q8_0: usize = 1;
    /// Sums per Q8_K block: 16 of 16 values, then 8 of 32.
    pub const SUMS_Q8K: usize = 24;

    /// Packs the `n` rows of `cols` values of `x`, on the pool's threads when there are several rows.
    ///
    /// # Panics
    ///
    /// If `cols` is not a whole number of the packing's blocks, or `x` does not hold `n` rows.
    pub fn pack(x: &[f32], n: usize, cols: usize, packing: Packing) -> Self {
        let block = packing.block();
        assert!(cols.is_multiple_of(block), "rows of {cols} values cannot be packed in blocks of {block}");
        assert_eq!(x.len(), n * cols, "the activations are not {n} rows of {cols}");
        let pack_row = |row: &[f32]| -> PackedRow {
            let (qs, d, s) = match packing {
                Packing::Q8_0 => {
                    let p = pack_q8_0(row);
                    (p.qs, p.d, Vec::new())
                }
                Packing::Q8K => {
                    let p = pack_q8_k(row);
                    (p.qs, p.d, Vec::new())
                }
                Packing::Q8_1 => {
                    let p = q8_1_from(row, pack_q8_0(row));
                    (p.qs, p.d, p.s)
                }
            };
            let sum = |values: &[i8]| values.iter().map(|&q| i16::from(q)).sum::<i16>();
            let mut sums = Vec::with_capacity(cols / block * Self::sums_per_block(packing));
            for blk in qs.chunks_exact(block) {
                match packing {
                    Packing::Q8_0 | Packing::Q8_1 => sums.push(sum(blk)),
                    Packing::Q8K => {
                        sums.extend(blk.as_chunks::<16>().0.iter().map(|run| sum(run)));
                        sums.extend(blk.as_chunks::<32>().0.iter().map(|run| sum(run)));
                    }
                }
            }
            (qs, d, sums, s)
        };
        let mut rows: Vec<Option<PackedRow>> = vec![None; n];
        if n == 1 {
            rows[0] = Some(pack_row(x));
        } else {
            super::pool::global().for_each_chunk_mut(&mut rows, 1, |t, slot| {
                slot[0] = Some(pack_row(&x[t * cols..(t + 1) * cols]));
            });
        }
        let mut packed = PackedRows {
            packing,
            n,
            cols,
            qs: Vec::with_capacity(n * cols),
            d: Vec::with_capacity(n * cols / block),
            sums: Vec::with_capacity(n * cols / block * Self::sums_per_block(packing)),
            s: Vec::new(),
        };
        for (qs, d, sums, s) in rows.into_iter().flatten() {
            packed.qs.extend_from_slice(&qs);
            packed.d.extend_from_slice(&d);
            packed.sums.extend_from_slice(&sums);
            packed.s.extend_from_slice(&s);
        }
        packed
    }

    fn sums_per_block(packing: Packing) -> usize {
        match packing {
            Packing::Q8_0 | Packing::Q8_1 => Self::SUMS_Q8_0,
            Packing::Q8K => Self::SUMS_Q8K,
        }
    }

    /// The packing.
    pub fn packing(&self) -> Packing {
        self.packing
    }

    /// Rows (tokens).
    pub fn n(&self) -> usize {
        self.n
    }

    /// Values per row.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Row `t`: its packed values, its block scales and its sums.
    pub fn row(&self, t: usize) -> (&[i8], &[f32], &[i16]) {
        let blocks = self.cols / self.packing.block();
        let sums = blocks * Self::sums_per_block(self.packing);
        (
            &self.qs[t * self.cols..(t + 1) * self.cols],
            &self.d[t * blocks..(t + 1) * blocks],
            &self.sums[t * sums..(t + 1) * sums],
        )
    }

    /// Row `t`'s Q8_1 block sums `s` (one per block); empty for the other packings.
    pub fn q8_1_sums(&self, t: usize) -> &[f32] {
        if self.packing != Packing::Q8_1 {
            return &[];
        }
        let blocks = self.cols / Q8_0_BLOCK;
        &self.s[t * blocks..(t + 1) * blocks]
    }

    /// What the packed rows stand for, `d * q` for each value in f32 (the dequantisation of Q8_0, Q8_1 and Q8_K
    /// in `dtypes`), row after row.
    pub fn values(&self) -> Vec<f32> {
        let block = self.packing.block();
        self.qs
            .chunks_exact(block)
            .zip(&self.d)
            .flat_map(|(qs, &d)| qs.iter().map(move |&q| d * f32::from(q)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_packs_as_the_spec_says() {
        // amax 2.54: d = 0.02, values v / d rounded half away from zero.
        let mut x = vec![0.0f32; 32];
        x[0] = 2.54;
        x[1] = -1.27;
        x[2] = 0.01; // 0.5 steps: rounds away from zero
        let p = quantize_row_q8_0(&x);
        let idv = 1.0 / (2.54f32 / 127.0);
        assert_eq!(p.qs[0], 127);
        assert_eq!(p.qs[1], (-1.27f32 * idv).round() as i8);
        assert_eq!(p.qs[2], (0.01f32 * idv).round() as i8);
        assert_eq!(p.d[0], half::f16::from_f32(2.54f32 / 127.0).to_f32());
        // A zero block.
        let z = quantize_row_q8_0(&[0.0; 32]);
        assert!(z.qs.iter().all(|&q| q == 0) && z.d[0] == 0.0);
    }

    /// The AVX2 packing gives the reference's bytes and scales, also for the values where rounding and
    /// conversion are delicate: halves, zeros, infinities, NaN, subnormal and huge values.
    #[test]
    fn the_fast_packing_is_the_reference() {
        let mut state = 5u64;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let special =
            [0.0, -0.0, 0.5, -0.5, 1.5, -2.5, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1e-40, -3e-39, 1e30];
        for round in 0..200 {
            let x: Vec<f32> = (0..512)
                .map(|i| match (round % 4, next() % 16) {
                    // A block of zeros, and blocks that are all tiny.
                    (0, _) if i < 256 => 0.0,
                    (1, _) => (next() % 1000) as f32 * 1e-42,
                    (_, 0) => special[next() as usize % special.len()],
                    // Values that land on halves after scaling by 127 / 127.
                    (2, k) => (k as f32 - 8.0) * 0.5,
                    _ => (next() as f32 / u32::MAX as f32 - 0.5) * 8.0,
                })
                .collect();
            let bits = |d: &[f32]| d.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let (fast, reference) = (pack_q8_0(&x), quantize_row_q8_0(&x));
            assert_eq!((&fast.qs, bits(&fast.d)), (&reference.qs, bits(&reference.d)), "Q8_0, round {round}");
            let (fast, reference) = (pack_q8_k(&x), quantize_row_q8_k(&x));
            assert_eq!((&fast.qs, bits(&fast.d)), (&reference.qs, bits(&reference.d)), "Q8_K, round {round}");
        }
    }

    /// `round_bf16` is `dtype`'s rounding to bfloat16 (the `half` crate's: to nearest, ties to even), NaN
    /// included: two readings of one rounding agree on every pattern of the low 16 bits.
    #[test]
    fn bf16_rounding_is_conv_001() {
        let values: Vec<f32> = (0u32..1 << 16)
            .flat_map(|low| {
                [0x3F80_0000 | low, 0xC2F0_0000 | low, 0x7F7F_0000 | low, 0x7F80_0000 | low, 0xFF80_0000 | low]
            })
            .map(f32::from_bits)
            .collect();
        for (v, r) in values.iter().zip(round_bf16(&values)) {
            let want = crate::dtype::f32_to_bf16_bits(*v);
            assert_eq!(r.to_bits() >> 16, u32::from(want), "{:#010x}", v.to_bits());
        }
    }

    #[test]
    fn q8_k_packs_as_the_spec_says() {
        let mut x = vec![0.0f32; 256];
        x[3] = -2.0; // the first of largest magnitude, with its sign: iscale = -127 / -2 = 63.5
        x[7] = 2.0; // 127, which min(127, ...) keeps
        x[9] = 1.0; // 63.5: half to even, 64
        x[10] = 0.5; // 31.75 -> 32
        let p = quantize_row_q8_k(&x);
        assert_eq!((p.qs[3], p.qs[7], p.qs[9], p.qs[10]), (-127, 127, 64, 32));
        assert_eq!(p.d[0], 1.0 / (-127.0f32 / -2.0));
        let z = quantize_row_q8_k(&[0.0; 256]);
        assert!(z.qs.iter().all(|&q| q == 0) && z.d[0] == 0.0);
    }
}
