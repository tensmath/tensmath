//! # Writing GGUF's block formats
//!
//! The other direction of the decoders: float32 values to the bytes of a block. Each function takes one block's
//! values and returns its bytes: for those values, byte for byte the bytes the format's reference encoder writes
//! without an importance matrix.
//!
//! | file | formats |
//! |---|---|
//! | this one | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0, Q2_0 |
//! | [`kquants`] | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, with the scale searches they share (`search`) |
//! | [`iquants`] | IQ4_NL, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_S, with the grid search the last three share (`grids`) |
//!
//! ## How the code relates to the reference quantisers
//!
//! Each type's encoder transcribes the format's reference quantiser with no importance matrix, and writes every
//! float operation as one float32 operation in the C source's order; `search.rs` holds the searches several types
//! share, and the helpers here the rounding. The functions keep the reference's variable names. A float32
//! operation in Rust is that IEEE operation, and Rust never fuses `a * b + c` into one rounding; neither does the
//! reference's build for x86-64 without FMA instructions.
//!
//! The helpers, as the reference defines them:
//!
//! ```text
//!   pack_f16(v)       the float16 nearest v, ties to even                           crate::dtype::f32_to_f16_bits
//!   f16round(v)       that float16 as a float32                                      [`f16round`]
//!   nearest_int(v)    the float32 sum v + 12582912 read as an integer: half to even  [`nearest_int`]
//!   round_half_away   C roundf / lroundf                                             f32::round
//!   int_trunc(v)      the C (int) cast: toward zero                                  `as i32`
//! ```
//!
//! Values that are not numbers or are infinite give whatever bytes the arithmetic makes: no result is defined for
//! them, and nothing here panics on them.
//!
//! ## With an importance matrix
//!
//! The quantisers that take one (`quantize_<type>(..., quant_weights)`, what llama-quantize writes with `--imatrix`)
//! are written for Q2_K to Q6_K, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ2_XXS, IQ2_XS, IQ1_S and IQ1_M ([`kquants`],
//! [`iquants`]: `<type>_weighted`), IQ4_NL, and Q4_0, Q4_1,
//! Q5_0, Q5_1 (here: `<type>_weighted`, which take their row's `sigma2`, [`row_sigma2`]);
//! [`quantize_weighted_into`](super::quantize_weighted_into) writes whole rows with them.
//!
//! ## What is not written
//!
//! IQ2_XXS, IQ2_XS and IQ1_S without an importance matrix: the reference has no quantiser for them without one. IQ1_M
//! has one (`iquants::iq1_m`, weights x^2). [`can_quantize`](super::can_quantize) and
//! [`can_quantize_weighted`](super::can_quantize_weighted) say which formats are (Q2_0 with one is [`correct`](super::correct)'s).

// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c quantize_row_<type>_ref: the encoders. pack_f16 is
// GGML_FP32_TO_FP16. The build compared with is libggml-base for x86-64 without FMA instructions, which contracts no
// a * b + c.

// The encoders index arrays with loop counters to stay line for line with ggml's C code (see quant/mod.rs).
#![allow(clippy::needless_range_loop)]

pub mod iquants;
pub mod kquants;
mod search;

use crate::dtype::f32_to_f16_bits;
use crate::generated::ggml_tables::KVALUES_FP4;
use crate::quant::small::{e8m0_half, ue4m3_half};

/// `pack_f16(v)`: the two little-endian bytes of the float16 nearest `v`.
#[inline]
fn pack_f16(v: f32) -> [u8; 2] {
    f32_to_f16_bits(v).to_le_bytes()
}

/// `f16round(v)`: `v` rounded to float16 and back, the value a block's stored scale decodes to.
#[inline]
fn f16round(v: f32) -> f32 {
    crate::quant::codes::half_to_f32(f32_to_f16_bits(v))
}

/// `nearest_int(v)`: the reference's rounding to an integer, by adding 1.5 * 2^23 in float32 and reading the low
/// mantissa bits. It rounds half to even, for |v| up to 4194303 (the reference asserts that bound; beyond it the
/// result is the low bits, here as there).
#[inline]
fn nearest_int(fval: f32) -> i32 {
    let val = fval + 12_582_912.0;
    (val.to_bits() & 0x007F_FFFF) as i32 - 0x0040_0000
}

/// `round_half_away(v)`: C's `lroundf`, as an integer (a value beyond i32 saturates, which no block reaches).
#[inline]
fn round_half_away(v: f32) -> i32 {
    v.round() as i32
}

/// C's `MAX(a, b)`, `a > b ? a : b`: unlike `f32::max`, it keeps the comparison's answer for a NaN.
#[inline]
fn c_max(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// `clamp(v, lo, hi)`: `max(lo, min(hi, v))`.
#[inline]
fn clamp(v: i32, lo: i32, hi: i32) -> i32 {
    lo.max(hi.min(v))
}

/// The first value of largest magnitude and that magnitude: the `if amax < abs(v): amax = abs(v); mx = v` loop of
/// several of the reference quantisers (strictly larger, so the first of equal magnitudes wins).
#[inline]
fn first_largest(x: &[f32]) -> (f32, f32) {
    let (mut amax, mut max) = (0.0f32, 0.0f32);
    for &v in x {
        if amax < v.abs() {
            amax = v.abs();
            max = v;
        }
    }
    (amax, max)
}

/// The C cast `(int8_t)` of a float: toward zero, then the low eight bits. The quantisers only cast values in range.
#[inline]
fn trunc_i8(v: f32) -> i8 {
    (v as i32) as i8
}

/// Q4_0, 32 values to 18 bytes: `d = mx / -8` for the value `mx` of largest magnitude, each value
/// `min(15, (int8_t)(x / d + 8.5))`, element j in the low nibble of byte j and j + 16 in the high one.
///
/// The reference quantiser for Q4_0.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c quantize_row_q4_0_ref
pub fn q4_0(x: &[f32; 32]) -> [u8; 18] {
    let (_, mx) = first_largest(x);
    let d = mx / -8.0;
    let idd = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut b = [0u8; 18];
    b[..2].copy_from_slice(&pack_f16(d));
    for j in 0..16 {
        let a = trunc_i8(x[j] * idd + 8.5).min(15);
        let c = trunc_i8(x[j + 16] * idd + 8.5).min(15);
        b[2 + j] = (a as u8) | ((c as u8) << 4);
    }
    b
}

/// The smallest and largest of `x`, from `FLT_MAX` and `-FLT_MAX` (the Q4_1 and Q5_1 quantisers' loop).
#[inline]
fn min_max(x: &[f32]) -> (f32, f32) {
    let (mut mn, mut mx) = (f32::MAX, -f32::MAX);
    for &v in x {
        if v < mn {
            mn = v;
        }
        if v > mx {
            mx = v;
        }
    }
    (mn, mx)
}

/// Q4_1, 32 values to 20 bytes: `d = (max - min) / 15`, the minimum stored too, each value
/// `min(15, (int8_t)((x - min) / d + 0.5))`.
///
/// The reference quantiser for Q4_1.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c quantize_row_q4_1_ref
pub fn q4_1(x: &[f32; 32]) -> [u8; 20] {
    let (mn, mx) = min_max(x);
    let d = (mx - mn) / 15.0;
    let idd = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut b = [0u8; 20];
    b[..2].copy_from_slice(&pack_f16(d));
    b[2..4].copy_from_slice(&pack_f16(mn));
    for j in 0..16 {
        let a = trunc_i8((x[j] - mn) * idd + 0.5).min(15);
        let c = trunc_i8((x[j + 16] - mn) * idd + 0.5).min(15);
        b[4 + j] = (a as u8) | ((c as u8) << 4);
    }
    b
}

/// Q5_0, 32 values to 22 bytes: as Q4_0 with `d = mx / -16` and five bits, `min(31, (int8_t)(x / d + 16.5))`; bit 4
/// of element j goes to bit j of `qh`.
///
/// The reference quantiser for Q5_0.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c quantize_row_q5_0_ref
pub fn q5_0(x: &[f32; 32]) -> [u8; 22] {
    let (_, mx) = first_largest(x);
    let d = mx / -16.0;
    let idd = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut b = [0u8; 22];
    let mut qh = 0u32;
    b[..2].copy_from_slice(&pack_f16(d));
    for j in 0..16 {
        let a = trunc_i8(x[j] * idd + 16.5).min(31) as u8;
        let c = trunc_i8(x[j + 16] * idd + 16.5).min(31) as u8;
        b[6 + j] = (a & 0x0F) | ((c & 0x0F) << 4);
        qh |= u32::from((a & 0x10) >> 4) << j;
        qh |= u32::from((c & 0x10) >> 4) << (j + 16);
    }
    b[2..6].copy_from_slice(&qh.to_le_bytes());
    b
}

/// Q5_1, 32 values to 24 bytes: as Q4_1 with `d = (max - min) / 31` and five bits, `(uint8_t)((x - min) / d +
/// 0.5)` with no clamp.
///
/// The reference quantiser for Q5_1.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c quantize_row_q5_1_ref
pub fn q5_1(x: &[f32; 32]) -> [u8; 24] {
    let (mn, mx) = min_max(x);
    let d = (mx - mn) / 31.0;
    let idd = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut b = [0u8; 24];
    let mut qh = 0u32;
    b[..2].copy_from_slice(&pack_f16(d));
    b[2..4].copy_from_slice(&pack_f16(mn));
    for j in 0..16 {
        // The C (uint8_t) cast: toward zero, the low eight bits.
        let a = (((x[j] - mn) * idd + 0.5) as i32) as u8;
        let c = (((x[j + 16] - mn) * idd + 0.5) as i32) as u8;
        b[8 + j] = (a & 0x0F) | ((c & 0x0F) << 4);
        qh |= u32::from((a & 0x10) >> 4) << j;
        qh |= u32::from((c & 0x10) >> 4) << (j + 16);
    }
    b[4..8].copy_from_slice(&qh.to_le_bytes());
    b
}

/// Q8_0, 32 values to 34 bytes: [`crate::quant::legacy::quantize_q8_0`], the same quantiser.
pub fn q8_0(x: &[f32; 32]) -> [u8; 34] {
    crate::quant::legacy::quantize_q8_0(x)
}

/// The largest magnitude of `x` by C's `MAX(d, |v|)` from 0 (TQ1_0 and TQ2_0).
#[inline]
fn amax_c(x: &[f32]) -> f32 {
    x.iter().fold(0.0f32, |d, v| c_max(d, v.abs()))
}

/// TQ1_0, 256 values to 54 bytes: each value's trit `lroundf(x / amax) + 1`, five a byte in `qs` (bytes 0..31 the
/// elements m + 32 n, bytes 32..47 the elements 160 + m + 16 n) and four a byte in `qh` (the elements 240 + j + 4 m,
/// shifted up one trit), each byte the base-3 number, first trit most significant, stored as `ceil(q * 256 / 243)`;
/// then `d = amax`.
///
/// The reference quantiser for TQ1_0.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c quantize_row_tq1_0_ref
pub fn tq1_0(x: &[f32; 256]) -> [u8; 54] {
    let d = amax_c(x);
    let idd = if d != 0.0 { 1.0 / d } else { 0.0 };
    let t = |i: usize| round_half_away(x[i] * idd) + 1;
    // The fixed-point byte of a base-3 number q of five trits: q * 256 / 243, rounded up.
    let byte = |q: i32| ((q * 256 + 242) / 243) as u8;
    let mut b = [0u8; 54];
    for m in 0..32 {
        let q = (0..5).fold(0, |q, n| q * 3 + t(m + n * 32));
        b[m] = byte(q);
    }
    for m in 0..16 {
        let q = (0..5).fold(0, |q, n| q * 3 + t(160 + m + n * 16));
        b[32 + m] = byte(q);
    }
    for j in 0..4 {
        let q = (0..4).fold(0, |q, m| q * 3 + t(240 + j + m * 4));
        b[48 + j] = byte(q * 3);
    }
    b[52..54].copy_from_slice(&pack_f16(d));
    b
}

/// TQ2_0, 256 values to 66 bytes: `q = lroundf(x / amax) + 1`, four a byte (element m + 32 n of each 128 in bits 2 n of
/// byte m), then `d = amax`.
///
/// The reference quantiser for TQ2_0.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c quantize_row_tq2_0_ref
pub fn tq2_0(x: &[f32; 256]) -> [u8; 66] {
    let d = amax_c(x);
    let idd = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut b = [0u8; 66];
    for j in [0, 32] {
        let base = (j / 32) * 128;
        for m in 0..32 {
            let mut q = 0u8;
            for n in 0..4 {
                q += (((round_half_away(x[base + m + n * 32] * idd) + 1) & 3) as u8) << (2 * n);
            }
            b[j + m] = q;
        }
    }
    b[64..66].copy_from_slice(&pack_f16(d));
    b
}

/// The first index `i` of least float32 error `|KVALUES_FP4[i] * d - v|` (MXFP4 and NVFP4; the reference's
/// `best_index_mxfp4`).
#[inline]
fn best_fp4(v: f32, d: f32) -> u8 {
    let err = |i: usize| (f32::from(KVALUES_FP4[i]) * d - v).abs();
    let (mut bi, mut be) = (0, err(0));
    for i in 1..16 {
        let e = err(i);
        if e < be {
            bi = i;
            be = e;
        }
    }
    bi as u8
}

/// MXFP4, 32 values to 17 bytes: the E8M0 exponent `e = floor(log2(amax)) - 2 + 127` (0 when amax is 0), then each
/// value the FP4 code nearest it at that scale (`best_fp4`).
///
/// The reference quantiser for MXFP4. Its `log2f` is the C
/// library's, and only an amax just below a power of two can be given another exponent by a `log2f` that rounds
/// otherwise; here it is [`crate::math::log2`], rounded once from float64, which is the correctly rounded value the
/// comparisons with the reference were made with.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c quantize_row_mxfp4_ref
pub fn mxfp4(x: &[f32; 32]) -> [u8; 17] {
    let amax = x.iter().fold(0.0f32, |a, v| if a < v.abs() { v.abs() } else { a });
    // The C conversion to uint8_t: toward zero, then the low eight bits.
    let e = if amax > 0.0 { ((crate::math::log2(amax).floor() - 2.0 + 127.0) as i32) as u8 } else { 0 };
    let d = e8m0_half(e);
    let mut b = [0u8; 17];
    b[0] = e;
    for j in 0..16 {
        b[1 + j] = best_fp4(x[j], d) | (best_fp4(x[j + 16], d) << 4);
    }
    b
}

/// A positive scale as UE4M3: the float32's top three mantissa bits plus its rounding bit (no ties to even), values
/// above 448 saturating to 0x7E, and below the smallest normal `(int)(v * 512 + 0.5)`.
// As ggml's ggml_fp32_to_ue4m3.
fn to_ue4m3(v: f32) -> u8 {
    // `not v > 0`: zero, negatives and NaN.
    if v.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return 0;
    }
    let v = if v > 448.0 { 448.0 } else { v };
    let bits = v.to_bits();
    let mut ex = ((bits >> 23) & 0xFF) as i32 - 127 + 7;
    let mut man = ((bits >> 20) & 7) as i32;
    if ex <= 0 {
        let man = (v * 512.0 + 0.5) as i32;
        return if man < 1 { 0 } else { man.min(7) as u8 };
    }
    if ex >= 15 {
        return 0x7E;
    }
    man += ((bits >> 19) & 1) as i32;
    if man > 7 {
        man = 0;
        ex += 1;
        if ex >= 15 {
            return 0x7E;
        }
    }
    ((ex << 3) | man) as u8
}

/// NVFP4, 64 values to 36 bytes: four sub-blocks of 16, each with the UE4M3 scale of `amax / 6` (`to_ue4m3`) and its
/// values the FP4 codes nearest them at that scale; sub-block s fills `qs[8 s .. 8 s + 8]`, element j in the low
/// nibble and j + 8 in the high one.
///
/// The reference quantiser for NVFP4.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c quantize_row_nvfp4_ref
pub fn nvfp4(x: &[f32; 64]) -> [u8; 36] {
    let mut b = [0u8; 36];
    for s in 0..4 {
        let xb = &x[16 * s..16 * s + 16];
        let amax = xb.iter().fold(0.0f32, |a, v| if a < v.abs() { v.abs() } else { a });
        let u = to_ue4m3(amax / 6.0);
        b[s] = u;
        let d = ue4m3_half(u);
        for j in 0..8 {
            b[4 + 8 * s + j] = best_fp4(xb[j], d) | (best_fp4(xb[8 + j], d) << 4);
        }
    }
    b
}

/// Q1_0, 128 values to 18 bytes: `d` = the sum of |x| in order, over 128; bit j set where `x[j] >= 0` (so for -0.0
/// too).
///
/// The reference quantiser for Q1_0.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c quantize_row_q1_0_ref
pub fn q1_0(x: &[f32; 128]) -> [u8; 18] {
    let s = x.iter().fold(0.0f32, |s, v| s + v.abs());
    let d = s / 128.0;
    let mut b = [0u8; 18];
    b[..2].copy_from_slice(&pack_f16(d));
    for (j, &v) in x.iter().enumerate() {
        if v >= 0.0 {
            b[2 + j / 8] |= 1 << (j % 8);
        }
    }
    b
}

/// Q2_0, 64 values to 18 bytes: `d = amax`, each value `clamp(roundf(x / d) + 1, 0, 3)`, four a byte from bit 0.
///
/// The reference quantiser for Q2_0.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c quantize_row_q2_0_ref
pub fn q2_0(x: &[f32; 64]) -> [u8; 18] {
    let d = x.iter().fold(0.0f32, |d, v| if v.abs() > d { v.abs() } else { d });
    let idd = if d > 0.0 { 1.0 / d } else { 0.0 };
    let mut b = [0u8; 18];
    b[..2].copy_from_slice(&pack_f16(d));
    for (j, &v) in x.iter().enumerate() {
        let q = clamp(round_half_away(v * idd) + 1, 0, 3) as u8;
        b[2 + j / 4] |= q << ((j % 4) * 2);
    }
    b
}

/// One block format's encoder, over a block's values and its bytes, both exactly the block's size.
pub(crate) type EncodeFn = fn(values: &[f32], block: &mut [u8]);

/// Wraps a fixed-size encoder as an [`EncodeFn`].
macro_rules! sized {
    ($f:path, $n:literal) => {
        |values: &[f32], block: &mut [u8]| {
            let values: &[f32; $n] = values.try_into().expect("a block's values");
            block.copy_from_slice(&$f(values));
        }
    };
}

// ---- the legacy formats with an importance matrix ----------------------------------------------------------------
//
// `quantize_q4_0` / `q4_1` / `q5_0` / `q5_1(..., quant_weights)`: each block's weights are `qw * sqrtf(sigma2 + x^2)`
// with the whole row's `sigma2` ([`row_sigma2`]), so a block cannot be written without its row. No level is found
// again from the stored float16 values.
// UPSTREAM llama.cpp a9d9b7e28652 ggml/src/ggml-quants.c quantize_row_q4_0_impl .. quantize_row_q5_1_impl

/// A row's `sigma2` for the legacy formats' weights: the float32 sum of `x^2` over the row, in order, over its length.
pub fn row_sigma2(row: &[f32]) -> f32 {
    let mut s2 = 0.0f32;
    for &v in row {
        s2 += v * v;
    }
    s2 / row.len() as f32
}

/// `qw * sqrtf(sigma2 + x^2)` for a block of 32.
fn legacy_weights(x: &[f32; 32], qw: &[f32; 32], sigma2: f32) -> [f32; 32] {
    std::array::from_fn(|j| qw[j] * (sigma2 + x[j] * x[j]).sqrt())
}

/// The low nibbles of 32 levels, element j and j + 16 in byte j.
fn nibbles(levels: &[i32; 32]) -> [u8; 16] {
    std::array::from_fn(|j| ((levels[j] & 0xF) | ((levels[j + 16] & 0xF) << 4)) as u8)
}

/// The fifth bits of 32 levels as one little-endian word, element j at bit j.
fn fifth_bits(levels: &[i32; 32]) -> [u8; 4] {
    let mut qh = 0u32;
    for j in 0..32 {
        qh |= (((levels[j] & 0x10) >> 4) as u32) << j;
    }
    qh.to_le_bytes()
}

/// Q4_0 with an importance matrix: `make_qx_quants(32, 8)` with the weights, levels 0..15, `d` its scale.
pub fn q4_0_weighted(x: &[f32; 32], qw: &[f32; 32], sigma2: f32) -> [u8; 18] {
    let w = legacy_weights(x, qw, sigma2);
    let mut levels = [0i32; 32];
    let d = search::make_qx_quants_weighted(8, x, &w, &mut levels);
    let mut b = [0u8; 18];
    b[..2].copy_from_slice(&pack_f16(d));
    b[2..].copy_from_slice(&nibbles(&levels));
    b
}

/// Q4_1 with an importance matrix: `make_qkx3_quants(32, 15, -0.9, 0.05, 36 steps)` with the weights; `m` minus its
/// minimum.
pub fn q4_1_weighted(x: &[f32; 32], qw: &[f32; 32], sigma2: f32) -> [u8; 20] {
    let w = legacy_weights(x, qw, sigma2);
    let mut levels = [0i32; 32];
    let (d, the_min) = search::make_qkx3_quants(15, x, &w, search::FM09, search::F005, 36, &mut levels);
    let mut b = [0u8; 20];
    b[..2].copy_from_slice(&pack_f16(d));
    b[2..4].copy_from_slice(&pack_f16(-the_min));
    b[4..].copy_from_slice(&nibbles(&levels));
    b
}

/// Q5_0 with an importance matrix: `make_qx_quants(32, 16)` with the weights, levels 0..31, `d` its scale.
pub fn q5_0_weighted(x: &[f32; 32], qw: &[f32; 32], sigma2: f32) -> [u8; 22] {
    let w = legacy_weights(x, qw, sigma2);
    let mut levels = [0i32; 32];
    let d = search::make_qx_quants_weighted(16, x, &w, &mut levels);
    let mut b = [0u8; 22];
    b[..2].copy_from_slice(&pack_f16(d));
    b[2..6].copy_from_slice(&fifth_bits(&levels));
    b[6..].copy_from_slice(&nibbles(&levels));
    b
}

/// Q5_1 with an importance matrix: `make_qkx3_quants(32, 31, -0.9, 0.05, 36 steps)` with the weights; `m` minus its
/// minimum.
pub fn q5_1_weighted(x: &[f32; 32], qw: &[f32; 32], sigma2: f32) -> [u8; 24] {
    let w = legacy_weights(x, qw, sigma2);
    let mut levels = [0i32; 32];
    let (d, the_min) = search::make_qkx3_quants(31, x, &w, search::FM09, search::F005, 36, &mut levels);
    let mut b = [0u8; 24];
    b[..2].copy_from_slice(&pack_f16(d));
    b[2..4].copy_from_slice(&pack_f16(-the_min));
    b[4..8].copy_from_slice(&fifth_bits(&levels));
    b[8..].copy_from_slice(&nibbles(&levels));
    b
}

/// The encoder of `dtype`, with the values and bytes of its block, or `None` if it is not written here.
pub(crate) fn encoder(dtype: crate::dtype::DTypeId) -> Option<(usize, usize, EncodeFn)> {
    use crate::dtype::DTypeId::*;
    Some(match dtype {
        GgmlQ4_0 => (32, 18, sized!(q4_0, 32)),
        GgmlQ4_1 => (32, 20, sized!(q4_1, 32)),
        GgmlQ5_0 => (32, 22, sized!(q5_0, 32)),
        GgmlQ5_1 => (32, 24, sized!(q5_1, 32)),
        GgmlQ8_0 => (32, 34, sized!(q8_0, 32)),
        GgmlQ2K => (256, 84, sized!(kquants::q2_k, 256)),
        GgmlQ3K => (256, 110, sized!(kquants::q3_k, 256)),
        GgmlQ4K => (256, 144, sized!(kquants::q4_k, 256)),
        GgmlQ5K => (256, 176, sized!(kquants::q5_k, 256)),
        GgmlQ6K => (256, 210, sized!(kquants::q6_k, 256)),
        GgmlIq2S => (256, 82, sized!(iquants::iq2_s, 256)),
        GgmlIq1M => (256, 56, sized!(iquants::iq1_m, 256)),
        GgmlIq3Xxs => (256, 98, sized!(iquants::iq3_xxs, 256)),
        GgmlIq3S => (256, 110, sized!(iquants::iq3_s, 256)),
        GgmlIq4Nl => (32, 18, sized!(iquants::iq4_nl, 32)),
        GgmlIq4Xs => (256, 136, sized!(iquants::iq4_xs, 256)),
        GgmlTq1_0 => (256, 54, sized!(tq1_0, 256)),
        GgmlTq2_0 => (256, 66, sized!(tq2_0, 256)),
        GgmlMxfp4 => (32, 17, sized!(mxfp4, 32)),
        GgmlNvfp4 => (64, 36, sized!(nvfp4, 64)),
        GgmlQ1_0 => (128, 18, sized!(q1_0, 128)),
        GgmlQ2_0 => (64, 18, sized!(q2_0, 64)),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_int_rounds_half_to_even() {
        assert_eq!([0.5, 1.5, 2.5, -0.5, -1.5, 2.4999998].map(nearest_int), [0, 2, 2, 0, -2, 2]);
        assert_eq!(nearest_int(4_194_303.0), 4_194_303);
        assert_eq!(nearest_int(-4_194_303.0), -4_194_303);
    }

    #[test]
    fn ue4m3_rounds_up_from_the_rounding_bit_and_saturates() {
        // 1.0625 = 1 + 1/16: mantissa 000, rounding bit 1, so up to 1.125 (0x39), not to the even 0x38.
        assert_eq!(to_ue4m3(1.0625), 0x39);
        assert_eq!(to_ue4m3(1.0), 0x38);
        assert_eq!((to_ue4m3(448.0), to_ue4m3(1e9)), (0x7E, 0x7E));
        assert_eq!((to_ue4m3(0.0), to_ue4m3(-1.0), to_ue4m3(f32::NAN)), (0, 0, 0));
        // Below the smallest normal, 2^-6: in steps of 2^-9.
        assert_eq!(to_ue4m3(3.0 / 512.0), 3);
    }
}
