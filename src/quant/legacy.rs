//! # The legacy formats: 32-element blocks
//!
//! Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 and Q8_1. Each block holds 32 elements with one scale `d`, and the
//! `_1` variants also hold an offset `m` (so a value is `q * d + m` rather than `q * d`).
//!
//! Each type's block struct and its dequantisation, as the format defines them. Each function below transcribes the
//! format's reference dequantiser; the definition is written out in its doc comment.
//!
//! ## Nibble order
//!
//! In the 4-bit formats each byte holds two values. The **low** nibble of byte `j` is element `j`, and
//! the **high** nibble is element `j + 16`. Elements are not interleaved pairwise.

// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-common.h (the block structs), ggml/src/ggml-quants.c dequantize_row_*

use super::{f16_at, i8_at, u32_at};

/// Q4_0: 18 bytes, `f16 d; u8 qs[16]`. Element = `(nibble - 8) * d`.
///
/// ```text
///   y[j]      = ((qs[j] & 0x0F) - 8) * d
///   y[j + 16] = ((qs[j] >> 4)   - 8) * d
/// ```
// `inline(always)`: `fast.rs` compiles this body again inside a loop built for wider vector instructions.
#[inline(always)]
pub fn dequant_q4_0(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let qs = &b[2..18];
    for j in 0..16 {
        y[j] = (i32::from(qs[j] & 0x0F) - 8) as f32 * d;
        y[j + 16] = (i32::from(qs[j] >> 4) - 8) as f32 * d;
    }
}

/// Q4_1: 20 bytes, `f16 d; f16 m; u8 qs[16]`. Element = `nibble * d + m`.
pub fn dequant_q4_1(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let m = f16_at(b, 2);
    let qs = &b[4..20];
    for j in 0..16 {
        y[j] = f32::from(qs[j] & 0x0F) * d + m;
        y[j + 16] = f32::from(qs[j] >> 4) * d + m;
    }
}

/// Q5_0: 22 bytes, `f16 d; u8 qh[4]; u8 qs[16]`. Each element has 4 low bits in `qs` (as in Q4_0) and
/// a fifth, high bit in the 32-bit word `qh`: bit `j` for element `j`, bit `j + 16` for element
/// `j + 16`. Element = `(5-bit value - 16) * d`.
///
/// ```text
///   xh0 = ((qh >> j) << 4) & 0x10          bit j of qh, moved to bit 4
///   xh1 = (qh >> (j + 12)) & 0x10          bit j+16 of qh, moved to bit 4
///   y[j]      = (((qs[j] & 0x0F) | xh0) - 16) * d
///   y[j + 16] = (((qs[j] >> 4)   | xh1) - 16) * d
/// ```
// `inline(always)`: `fast.rs` compiles this body again inside a loop built for wider vector instructions.
#[inline(always)]
pub fn dequant_q5_0(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let qh = u32_at(b, 2);
    let qs = &b[6..22];
    for j in 0..16 {
        let xh0 = ((qh >> j) << 4) & 0x10;
        let xh1 = (qh >> (j + 12)) & 0x10;
        y[j] = ((u32::from(qs[j] & 0x0F) | xh0) as i32 - 16) as f32 * d;
        y[j + 16] = ((u32::from(qs[j] >> 4) | xh1) as i32 - 16) as f32 * d;
    }
}

/// Q5_1: 24 bytes, `f16 d; f16 m; u8 qh[4]; u8 qs[16]`. As Q5_0 for the bits, then
/// `5-bit value * d + m`.
pub fn dequant_q5_1(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let m = f16_at(b, 2);
    let qh = u32_at(b, 4);
    let qs = &b[8..24];
    for j in 0..16 {
        let xh0 = ((qh >> j) << 4) & 0x10;
        let xh1 = (qh >> (j + 12)) & 0x10;
        y[j] = (u32::from(qs[j] & 0x0F) | xh0) as f32 * d + m;
        y[j + 16] = (u32::from(qs[j] >> 4) | xh1) as f32 * d + m;
    }
}

/// Q8_0: 34 bytes, `f16 d; i8 qs[32]`. Element = `qs[j] * d`.
// `inline(always)`: `fast.rs` compiles this body again inside a loop built for wider vector instructions.
#[inline(always)]
pub fn dequant_q8_0(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    for (j, out) in y.iter_mut().enumerate().take(32) {
        *out = f32::from(i8_at(b, 2 + j)) * d;
    }
}

/// Q8_1: 36 bytes, `f16 d; f16 s; i8 qs[32]`, where `s = d * sum(qs)` is a precomputed sum used by
/// dot products and not needed to dequantise. Element = `qs[j] * d`.
///
/// Q8_1 is an intermediate format for activations: its layout here is derived from the reference `block_q8_1` and its
/// quantiser, as nothing documents it on its own. It should never appear in a model file;
/// the GGUF reader warns if it does.
pub fn dequant_q8_1(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    for (j, out) in y.iter_mut().enumerate().take(32) {
        *out = f32::from(i8_at(b, 4 + j)) * d;
    }
}

/// Quantises 32 f32 values to one Q8_0 block (34 bytes). The inverse of [`dequant_q8_0`], up to
/// rounding.
///
/// The reference quantiser, which a writer of Q8_0 follows:
///
/// ```text
///   amax  = max |x|
///   d     = amax / 127              in f32
///   id    = 1 / d                   in f32 (0 when d is 0)
///   qs[j] = roundf(x[j] * id)       roundf rounds half AWAY from zero
///   store d as f16 (round to nearest even), then qs
/// ```
///
/// Two details matter for getting the reference's exact bytes. The value rounded is the f32 product
/// `x[j] * id`, already rounded to f32, not the exact real product. And the rounding is C's `roundf`
/// (Rust's [`f32::round`]), not `floor(v + 0.5)`, which gives 1 for 0.49999997, and not round-half-even,
/// which gives 2 for 2.5. `test-vectors/rounding.json` has a block that tells the three apart.
///
/// `packing` uses this to quantise activations for Q8_0 dot products; it does not write model files.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c quantize_row_q8_0_ref
pub fn quantize_q8_0(x: &[f32; 32]) -> [u8; 34] {
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut block = [0u8; 34];
    block[0..2].copy_from_slice(&crate::dtype::f32_to_f16_bits(d).to_le_bytes());
    for (j, &v) in x.iter().enumerate() {
        // The product is at most 127 in magnitude, so the cast to i8 cannot overflow.
        block[2 + j] = ((v * id).round() as i8) as u8;
    }
    block
}
