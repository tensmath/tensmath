//! # The fast mode's products on the CPU
//!
//! In the fast mode ([`crate::linear::Precision::Fast`]) a product with quantised weights reads its
//! activations packed into 8-bit blocks ([`PackedRows`]). Within a block the products are integers and
//! their sum is exact; only the block scales are applied in float32. This file computes those products on
//! the CPU, for the formats model files are made of:
//!
//! ```text
//!   x (f32) --PackedRows::pack--> int8 values, one scale per block, block sums
//!                                        |  read by every product of x with weights of that packing
//!   weight rows: Q4_0, Q5_0, Q8_0, ------+--> products --> out[r * n + t]
//!                MXFP4, NVFP4, IQ4_NL (Q8_0 packing),
//!                Q4_1, Q5_1 (Q8_1),
//!                Q4_K, Q5_K, Q6_K, Q2_K,
//!                Q3_K, IQ4_XS, the IQ3, IQ2,
//!                IQ1 and TQ formats (Q8_K)
//! ```
//!
//! ## The definition
//!
//! The products sum integer products per block and scale them by the weight's and the row's block scales in float32,
//! and this file fixes the order of those sums. For one weight row and one packed row `a` with block scales `da`: `y`
//! starts at 0 and takes the blocks in order; `fma(p, q, r)` is `p * q + r` rounded once; the integer sums `I` and `M`
//! become f32 rounded to nearest, which is exact below 2^24, so always for a block of 32.
//!
//! ```text
//!   Q4_0, Q5_0, Q8_0, each block of 32:   I = sum w*a   w = q - 8, q - 16, q: the weight over its scale dw
//!   MXFP4, each block of 32:                            w = KVALUES_FP4[q], dw = e8m0_half(e)
//!   IQ4_NL, each block of 32:                           w = KVALUES_IQ4NL[q], dw = d
//!   Q2_0, each half (32 values) of a block of 64:       w = q - 1, dw = d for both halves
//!   NVFP4, each sub-block of 16:                        w = KVALUES_FP4[q], dw = ue4m3_half(d[s]), and da the
//!                                                       scale of the packed block of 32 that holds the sub-block
//!                                         y = fma(dw * da, I, y)
//!   Q4_1, Q5_1, each block of 32:         I = sum q*a   q the code (0 to 15, 0 to 31), the weight being dw q + mw
//!                                         y = fma(dw * da, I, fma(mw, sa, y))   sa the packed block's Q8_1 sum
//!   Q4_K, Q5_K, each block of 256:        I = sum over the 8 sub-blocks s of sc[s] * sum q*a
//!                                         M = sum over s of m[s] * sum a
//!                                         y = fma(da, fma(d, I, -(dmin * M)), y)
//!   Q6_K, each block of 256:              I = sum over the 16 sub-blocks s of sc[s] * sum (q - 32)*a
//!   Q3_K, each block of 256:              I = sum over the 16 sub-blocks s of (sc[s] - 32) * sum w*a
//!                                                     w = q - 4 where the high bit is clear, else q
//!   Q2_K, each block of 256:              I = sum over the 16 sub-blocks s of sc[s] * sum q*a
//!                                         M = sum over s of m[s] * sum a
//!                                         y = fma(da, fma(d, I, -(dmin * M)), y)
//!   IQ4_XS, each block of 256:            I = sum over the 8 sub-blocks s of 32 of (ls[s] - 32) * sum w*a
//!                                                     w = KVALUES_IQ4NL[q]
//!                                         y = fma(d * da, I, y)
//!   IQ3, IQ2 and IQ1, each block of 256:  the same, I = sum over sub-blocks of 16 or 32 of sc * sum w*a, with
//!                                         integer scales and values and the factor in d:
//!     IQ2_XXS:   sc = 2 ls + 1 per 32,  w = grid * sign,       d / 8   (the dequantiser's d (0.5 + ls) 0.25)
//!     IQ2_XS, IQ2_S: sc = 2 ls + 1 per 16, w = grid * sign,    d / 8
//!     IQ3_XXS:   sc = 2 ls + 1 per 32,  w = grid * sign,       d / 4   (d (0.5 + ls) 0.5)
//!     IQ3_S:     sc = 2 ls + 1 per 32,  w = grid * sign,       d
//!     IQ1_S, IQ1_M: sc = 2 ls + 1 per 32 or 16, w = 8 grid +- 1, d / 8  (dl (grid +- 1/8))
//!                                         each the dequantiser's values exactly: a power of two moved into d
//!   TQ1_0, TQ2_0, each block of 256:      the same with every sc 1 and w the trit (-1, 0, 1)
//! ```
//!
//! A GPU kernel can follow this definition too: tenslib's tensor-core products (its `kernels/cuda/mma.cu`, 16 tokens
//! or more) do and give the same bits. Its products for fewer tokens add the same terms in an order of their own,
//! so there the two devices differ in the last bits.
//!
//! DECISION: as with the exact mode's dot product (`dot.rs`), every implementation returns the bits of
//! [`product_reference`], and the tests demand it. The fast mode then gives the same results on every
//! CPU, and a prompt gives the bits of its tokens taken one at a time.
//!
//! The order in which one output's float32 per-block results are added is not fixed by the formats; K may be
//! summed in pieces cut at block boundaries, which a runtime should choose from the shape alone, not from the device,
//! and add in a fixed order. This library adds a row's blocks in order, one piece: a choice from the shape alone, the
//! same on every device, which rules out splitting K by the device's multiprocessors (stream-K): the fixed order
//! costs a GPU kernel that follows it the last partly empty round on matrices of few row tiles (measured on
//! tenslib's, 2026-11-29).
//!
//! ## How it is fast
//!
//! With AVX2, eight weight rows are decoded together into 8-bit codes and transposed, so that one 32-byte
//! register holds four consecutive codes of each of the eight rows, a row per 4-byte lane. Four packed
//! activations, the same for every row, fill every lane of a second register, and one instruction
//! (`vpmaddubsw`) multiplies the 32 pairs and adds neighbours: each lane then holds sums of its own row,
//! and nothing is ever added across lanes.
//!
//! ```text
//!   lane:        0              1                    7
//!   codes:   row 0: q0 .. q3   row 1: q0 .. q3  ...  row 7: q0 .. q3     decoded once per eight rows
//!   packed:  a0 .. a3          a0 .. a3         ...  a0 .. a3            four values of one token
//!   vpmaddubsw, then adds:  sum q*a of row 0, of row 1, ..., of row 7
//! ```
//!
//! A row's sums stay in 16 bits for as many steps as cannot overflow (eight with 4-bit codes, four with
//! 5-bit, two with 6-bit), then are widened by `vpmaddwd`, which also multiplies by a K format's
//! sub-block scale. The decoded rows serve four tokens at a time.
//!
//! One token has no other tokens to share the decoding and the transposition with, so it goes another
//! way: each row's block is decoded into a register in element order and multiplied with the packed
//! block, the same for every row, and the eight rows' sums are added across lanes once per block
//! (`sum_lanes`). Nothing is stored between the two steps. Both ways give the same integers, and so the
//! same bits.
//!
//! With NEON (AArch64, `arm`) the same six formats are computed, the same integers another way: one token with
//! each row's block decoded in registers and multiplied sixteen values an instruction (SDOT, or widening multiplies
//! on a CPU without it); several tokens, where the CPU has the 8-bit matrix instruction (SMMLA), four rows against
//! four tokens at a time, the loops cut to stay in the caches (`arm::tiles`).
//!
//! ## Not covered
//!
//! - Decoding in registers for Q2_K, Q3_K and the IQ and TQ formats but IQ4_NL. A row of theirs is decoded to
//!   signed bytes by `quant::codes`. For several tokens those bytes are laid out as Q6_K's codes are and multiplied
//!   by its kernel (`x86::scaled16`, with an offset that makes them unsigned, Q2_K's minimums, or IQ4_XS's values
//!   signed; `arm::tiles`), at about three quarters of the speed of the formats decoded in registers: 64 tokens
//!   against 2048 x 2048 weights on an i7-10700K, 8 threads, 19-26 billion products a second by the plain
//!   definition, 310-420 so, Q4_K 490; an M6 14-98, 480-560, 620. For one token `signed` decodes a block and sums
//!   its products at once with the CPU's vector instructions, limited by the decoding: on the i7-10700K 86-100
//!   billion products a second for Q2_K, Q3_K, IQ4_XS and the TQ formats and 33-49 for the IQ1, IQ2 and IQ3
//!   formats, whose values are looked up in tables (Q4_K 132; all were 20-40 while a row was decoded first); on the
//!   M6 127-228 and 48-94 (Q4_K 176). IQ4_NL and MXFP4, whose blocks of 32 look 4-bit
//!   codes up in a table of signed bytes, are computed as Q8_0's signed values are (one token against 2048 x 2048
//!   MXFP4 weights on the i7-10700K: 12 -> 94 billion products a second; 64 tokens 121 -> 264; an M6 59 -> 167 and
//!   137 -> 460).
//! - The 8-bit matrix instruction (NEON's SMMLA) for Q4_1 and Q5_1: several tokens take the dot-product way.
//! - x86-64 without AVX2 and FMA, and other processors: [`product_reference`], correct and slow.

use super::packing::{PackedRows, Packing};
use crate::dtype::DTypeId;
use crate::quant::codes::{Q2Block, Signed16, q2_block, signed16_decoder};
use crate::quant::kquants::scale_min_k4;
use crate::quant::{f16_at, u32_at};

/// The formats that have integer products here, and the packing each reads.
pub fn kernel_packing(dtype: DTypeId) -> Option<Packing> {
    match dtype {
        DTypeId::GgmlQ4_0
        | DTypeId::GgmlQ5_0
        | DTypeId::GgmlQ8_0
        | DTypeId::GgmlMxfp4
        | DTypeId::GgmlNvfp4
        | DTypeId::GgmlIq4Nl
        | DTypeId::GgmlQ2_0 => Some(Packing::Q8_0),
        DTypeId::GgmlQ4K
        | DTypeId::GgmlQ5K
        | DTypeId::GgmlQ6K
        | DTypeId::GgmlQ3K
        | DTypeId::GgmlIq4Xs
        | DTypeId::GgmlQ2K
        | DTypeId::GgmlIq2Xxs
        | DTypeId::GgmlIq2Xs
        | DTypeId::GgmlIq2S
        | DTypeId::GgmlIq3Xxs
        | DTypeId::GgmlIq3S
        | DTypeId::GgmlIq1S
        | DTypeId::GgmlIq1M
        | DTypeId::GgmlTq1_0
        | DTypeId::GgmlTq2_0 => Some(Packing::Q8K),
        DTypeId::GgmlQ4_1 | DTypeId::GgmlQ5_1 => Some(Packing::Q8_1),
        _ => None,
    }
}

/// Bytes of one block, for the formats of [`kernel_packing`].
fn block_bytes(dtype: DTypeId) -> usize {
    match dtype {
        DTypeId::GgmlQ4_0 => 18,
        DTypeId::GgmlQ5_0 => 22,
        DTypeId::GgmlQ4_1 => 20,
        DTypeId::GgmlQ5_1 => 24,
        DTypeId::GgmlQ8_0 => 34,
        DTypeId::GgmlMxfp4 => 17,
        DTypeId::GgmlNvfp4 => 36,
        DTypeId::GgmlQ2_0 => 18,
        DTypeId::GgmlQ4K => 144,
        DTypeId::GgmlQ5K => 176,
        DTypeId::GgmlQ6K => 210,
        DTypeId::GgmlQ3K => 110,
        DTypeId::GgmlIq4Nl => 18,
        DTypeId::GgmlIq4Xs => 136,
        DTypeId::GgmlQ2K => 84,
        DTypeId::GgmlIq2Xxs => 66,
        DTypeId::GgmlIq2Xs => 74,
        DTypeId::GgmlIq2S => 82,
        DTypeId::GgmlIq3Xxs => 98,
        DTypeId::GgmlIq3S => 110,
        DTypeId::GgmlIq1S => 50,
        DTypeId::GgmlIq1M => 56,
        DTypeId::GgmlTq1_0 => 54,
        DTypeId::GgmlTq2_0 => 66,
        _ => unreachable!("no integer products for {dtype:?}"),
    }
}

/// Values of one stored block, for the formats of [`kernel_packing`]: the packing's block, but 64 for NVFP4 (two
/// packed blocks of 32).
fn block_values(dtype: DTypeId) -> usize {
    if matches!(dtype, DTypeId::GgmlNvfp4 | DTypeId::GgmlQ2_0) {
        64
    } else {
        kernel_packing(dtype).expect("a format with integer products").block()
    }
}

/// `out[r * n + t]` = [`product_reference`] of weight row `r` with packed row `t` of `input`, for every
/// row of `bytes` (rows of `row_bytes` bytes) and every row of `input` (`n` of them).
///
/// # Panics
///
/// If `dtype` has no integer products here or reads another packing, a weight row is not `input.cols()`
/// values, or `out` is not one value per row and token.
pub fn products(dtype: DTypeId, bytes: &[u8], row_bytes: usize, input: &PackedRows, out: &mut [f32]) {
    let packing = kernel_packing(dtype).expect("a format with integer products");
    assert_eq!(packing, input.packing(), "{dtype:?} reads the {packing:?} packing");
    assert_eq!(row_bytes, input.cols() / block_values(dtype) * block_bytes(dtype), "a row of {} values", input.cols());
    let rows = bytes.len() / row_bytes.max(1);
    assert!(rows * row_bytes == bytes.len() && out.len() == rows * input.n(), "one value per row and token");
    // A kernel of the format's own, or for several tokens one of the layouts those kernels take.
    #[cfg(target_arch = "x86_64")]
    if x86::available() && (x86::covers(dtype) || (input.n() > 1 && x86::prompt_layout(dtype).is_some())) {
        // SAFETY: the CPU has AVX2 and FMA (just checked); the sizes are those checked above.
        unsafe { x86::products(dtype, bytes, row_bytes, input, out) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if arm::covers(dtype) && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: the CPU has NEON (just checked); the sizes are those checked above.
        unsafe { arm::products(dtype, bytes, row_bytes, input, out) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if input.n() > 1 && arm::prompt_covers(dtype) && std::arch::is_aarch64_feature_detected!("i8mm") {
        // SAFETY: the CPU has NEON and the 8-bit matrix instructions (just checked; the second implies the first);
        // the sizes are those checked above.
        unsafe { arm::prompt_products(dtype, bytes, row_bytes, input, out) };
        return;
    }
    // One token with a format decoded through `quant::codes`: a block decoded and multiplied at once (`signed`).
    if signed::one_token(dtype, bytes, row_bytes, input, out) {
        return;
    }
    if signed::covers(dtype) {
        // What is left of those formats, on a CPU with none of the kernels above: each row decoded once to signed
        // bytes, then every token (`signed`).
        let n = input.n();
        let mut decoded = signed::Row::new(dtype);
        for (r, row) in bytes.chunks_exact(row_bytes).enumerate() {
            decoded.decode(row);
            decoded.products(input, &mut out[r * n..(r + 1) * n]);
        }
        return;
    }
    let n = input.n();
    for (r, row) in bytes.chunks_exact(row_bytes).enumerate() {
        for t in 0..n {
            out[r * n + t] = product_reference(dtype, row, input, t);
        }
    }
}

/// The fast product of one weight row (`row`, whole blocks of `dtype`) with packed row `t` of `input`, by
/// the definition in the module header.
///
/// # Panics
///
/// As for [`products`].
pub fn product_reference(dtype: DTypeId, row: &[u8], input: &PackedRows, t: usize) -> f32 {
    let (a, da, _) = input.row(t);
    let mut y = 0.0f32;
    match dtype {
        DTypeId::GgmlQ4_1 | DTypeId::GgmlQ5_1 => {
            let sa = input.q8_1_sums(t);
            for (b, blk) in row.chunks_exact(block_bytes(dtype)).enumerate() {
                let (dw, mw, q) = min_block(dtype, blk);
                let i: i32 = q.iter().zip(&a[32 * b..32 * b + 32]).map(|(&q, &a)| q * i32::from(a)).sum();
                y = (dw * da[b]).mul_add(i as f32, mw.mul_add(sa[b], y));
            }
        }
        DTypeId::GgmlQ4_0 | DTypeId::GgmlQ5_0 | DTypeId::GgmlQ8_0 | DTypeId::GgmlMxfp4 | DTypeId::GgmlIq4Nl => {
            let blocks: Vec<(f32, [i32; 32])> =
                row.chunks_exact(block_bytes(dtype)).map(|b| legacy_block(dtype, b)).collect();
            return legacy_product(&blocks, input, t);
        }
        DTypeId::GgmlQ2_0 => {
            let blocks: Vec<(f32, [i32; 32])> = row.as_chunks::<18>().0.iter().flat_map(|b| q2_0_halves(b)).collect();
            return legacy_product(&blocks, input, t);
        }
        DTypeId::GgmlQ4K | DTypeId::GgmlQ5K => {
            for (b, blk) in row.chunks_exact(block_bytes(dtype)).enumerate() {
                let (d, dmin, sc, m, q) = k4_block(dtype, blk);
                let a = &a[256 * b..256 * b + 256];
                let (mut i, mut mins) = (0i32, 0i32);
                for s in 0..8 {
                    let span = 32 * s..32 * s + 32;
                    let dot: i32 = q[span.clone()].iter().zip(&a[span.clone()]).map(|(&q, &a)| q * i32::from(a)).sum();
                    let sum: i32 = a[span].iter().map(|&a| i32::from(a)).sum();
                    i += sc[s] * dot;
                    mins += m[s] * sum;
                }
                y = da[b].mul_add(d.mul_add(i as f32, -(dmin * mins as f32)), y);
            }
        }
        DTypeId::GgmlQ6K => {
            for (b, blk) in row.chunks_exact(block_bytes(dtype)).enumerate() {
                let (d, sc, q) = q6_block(blk);
                let a = &a[256 * b..256 * b + 256];
                let mut i = 0i32;
                for (s, &scale) in sc.iter().enumerate() {
                    let span = 16 * s..16 * s + 16;
                    let dot: i32 = q[span.clone()].iter().zip(&a[span]).map(|(&q, &a)| (q - 32) * i32::from(a)).sum();
                    i += scale * dot;
                }
                y = (d * da[b]).mul_add(i as f32, y);
            }
        }
        DTypeId::GgmlQ2K => {
            let blocks: Vec<Q2Block> = row.chunks_exact(block_bytes(dtype)).map(q2_block).collect();
            return q2_product(&blocks, input, t);
        }
        DTypeId::GgmlNvfp4 => {
            for (b, blk) in row.chunks_exact(block_bytes(dtype)).enumerate() {
                let (d, w) = crate::quant::codes::nvfp4_block(blk);
                for (s, &dw) in d.iter().enumerate() {
                    let span = 64 * b + 16 * s..64 * b + 16 * s + 16;
                    let i: i32 =
                        w[16 * s..16 * s + 16].iter().zip(&a[span]).map(|(&w, &a)| i32::from(w) * i32::from(a)).sum();
                    y = (dw * da[2 * b + s / 2]).mul_add(i as f32, y);
                }
            }
        }
        DTypeId::GgmlQ3K
        | DTypeId::GgmlIq4Xs
        | DTypeId::GgmlIq2Xxs
        | DTypeId::GgmlIq2Xs
        | DTypeId::GgmlIq2S
        | DTypeId::GgmlIq3Xxs
        | DTypeId::GgmlIq3S
        | DTypeId::GgmlIq1S
        | DTypeId::GgmlIq1M
        | DTypeId::GgmlTq1_0
        | DTypeId::GgmlTq2_0 => {
            let decode = signed16_decoder(dtype).expect("a signed16 format");
            let blocks: Vec<Signed16> = row.chunks_exact(block_bytes(dtype)).map(decode).collect();
            return signed16_product(&blocks, input, t);
        }
        _ => unreachable!("no integer products for {dtype:?}"),
    }
    y
}

/// The fast product of a row of 32-value blocks (`(dw, w)`, [`legacy_block`]) with packed row `t`: per block
/// `I = sum w*a`, then `y = fma(dw * da, I, y)`.
fn legacy_product(blocks: &[(f32, [i32; 32])], input: &PackedRows, t: usize) -> f32 {
    let (a, da, _) = input.row(t);
    let mut y = 0.0f32;
    for (b, (dw, w)) in blocks.iter().enumerate() {
        let i: i32 = w.iter().zip(&a[32 * b..32 * b + 32]).map(|(&w, &a)| w * i32::from(a)).sum();
        y = (dw * da[b]).mul_add(i as f32, y);
    }
    y
}

/// The fast product of a row of Q2_K blocks with packed row `t`: per block `I = sum over s of sc[s] * sum q*a` and
/// `M = sum over s of m[s] * sum a` (sub-blocks of 16), then `y = fma(da, fma(d, I, -(dmin * M)), y)`, as Q4_K's.
fn q2_product(blocks: &[Q2Block], input: &PackedRows, t: usize) -> f32 {
    let (a, da, _) = input.row(t);
    let mut y = 0.0f32;
    for (b, (d, dmin, sc, m, q)) in blocks.iter().enumerate() {
        let a = &a[256 * b..256 * b + 256];
        let (mut i, mut mins) = (0i32, 0i32);
        for s in 0..16 {
            let span = 16 * s..16 * s + 16;
            let dot: i32 =
                q[span.clone()].iter().zip(&a[span.clone()]).map(|(&q, &a)| i32::from(q) * i32::from(a)).sum();
            let sum: i32 = a[span].iter().map(|&a| i32::from(a)).sum();
            i += sc[s] * dot;
            mins += m[s] * sum;
        }
        y = da[b].mul_add(d.mul_add(i as f32, -(dmin * mins as f32)), y);
    }
    y
}

/// The fast product of a row of [`Signed16`] blocks with packed row `t`: per block `I = sum over s of sc[s] * sum
/// w*a`, then `y = fma(d * da, I, y)`, as Q6_K's.
fn signed16_product(blocks: &[Signed16], input: &PackedRows, t: usize) -> f32 {
    let (a, da, _) = input.row(t);
    let mut y = 0.0f32;
    for (b, (d, sc, w)) in blocks.iter().enumerate() {
        let a = &a[256 * b..256 * b + 256];
        let mut i = 0i32;
        for (s, &scale) in sc.iter().enumerate() {
            let span = 16 * s..16 * s + 16;
            let dot: i32 = w[span.clone()].iter().zip(&a[span]).map(|(&w, &a)| i32::from(w) * i32::from(a)).sum();
            i += scale * dot;
        }
        y = (d * da[b]).mul_add(i as f32, y);
    }
    y
}

/// A Q2_0 block (`quant::small::dequant_q2_0`: 18 bytes, `f16 d; u8 qs[16]`, value j is
/// `((qs[j / 4] >> 2 (j % 4)) & 3) - 1` times d) as the two runs of 32 values that the Q8_0 packing's blocks meet,
/// each with the block's scale: `w` from -1 to 2.
fn q2_0_halves(b: &[u8]) -> [(f32, [i32; 32]); 2] {
    let d = f16_at(b, 0);
    let half = |h: usize| {
        let mut w = [0i32; 32];
        for (j, w) in w.iter_mut().enumerate() {
            *w = i32::from((b[2 + 8 * h + j / 4] >> (2 * (j % 4))) & 3) - 1;
        }
        (d, w)
    };
    [half(0), half(1)]
}

/// A block of Q4_0, Q5_0 or Q8_0 as integers: its scale `dw`, and each value over that scale (`w` in the
/// module header), in element order.
///
/// The Q4_0, Q5_0, Q8_0 layout (as `quant::legacy` reads them): Q4_0
/// `((qs[j] & 0x0F) - 8) * d` for element j and `((qs[j] >> 4) - 8) * d` for j + 16; Q5_0 the same with the
/// fifth bits `qh` bit j and bit j + 16, minus 16; Q8_0 `qs[j] * d`. MXFP4 (`quant::small`):
/// `KVALUES_FP4[qs[j] & 0x0F] * e8m0_half(e)` for element j and the high nibble for j + 16, so `w` is the
/// table value and `dw` the half scale. IQ4_NL (`quant::iquants::dequant_iq4_nl`): the same with
/// KVALUES_IQ4NL and the f16 scale `d`.
fn legacy_block(dtype: DTypeId, b: &[u8]) -> (f32, [i32; 32]) {
    let mut w = [0i32; 32];
    match dtype {
        DTypeId::GgmlMxfp4 => {
            use crate::generated::ggml_tables::KVALUES_FP4;
            for j in 0..16 {
                w[j] = i32::from(KVALUES_FP4[usize::from(b[1 + j] & 0x0F)]);
                w[j + 16] = i32::from(KVALUES_FP4[usize::from(b[1 + j] >> 4)]);
            }
            return (crate::quant::small::e8m0_half(b[0]), w);
        }
        DTypeId::GgmlIq4Nl => {
            use crate::generated::ggml_tables::KVALUES_IQ4NL;
            for j in 0..16 {
                w[j] = i32::from(KVALUES_IQ4NL[usize::from(b[2 + j] & 0x0F)]);
                w[j + 16] = i32::from(KVALUES_IQ4NL[usize::from(b[2 + j] >> 4)]);
            }
        }
        DTypeId::GgmlQ4_0 => {
            for j in 0..16 {
                w[j] = i32::from(b[2 + j] & 0x0F) - 8;
                w[j + 16] = i32::from(b[2 + j] >> 4) - 8;
            }
        }
        DTypeId::GgmlQ5_0 => {
            let qh = u32_at(b, 2);
            for j in 0..16 {
                w[j] = (u32::from(b[6 + j] & 0x0F) | (((qh >> j) & 1) << 4)) as i32 - 16;
                w[j + 16] = (u32::from(b[6 + j] >> 4) | (((qh >> (j + 16)) & 1) << 4)) as i32 - 16;
            }
        }
        DTypeId::GgmlQ8_0 => {
            for (j, v) in w.iter_mut().enumerate() {
                *v = i32::from(b[2 + j] as i8);
            }
        }
        _ => unreachable!("not a 32-value format with integer products"),
    }
    (f16_at(b, 0), w)
}

/// A block of Q4_1 or Q5_1 as integers: its scale `dw`, its minimum `mw`, and its codes in element order, value j
/// being `dw * q[j] + mw`.
///
/// The Q4_1, Q5_1 layout (as `quant::legacy` reads them): the f16 `d` and `m`, then Q4_1 16 code bytes,
/// `qs[j] & 0x0F` for element j and `qs[j] >> 4` for j + 16; Q5_1 the 32 fifth bits `qh` (bit j and bit j + 16)
/// before its 16 code bytes.
pub(crate) fn min_block(dtype: DTypeId, b: &[u8]) -> (f32, f32, [i32; 32]) {
    let mut q = [0i32; 32];
    match dtype {
        DTypeId::GgmlQ4_1 => {
            for j in 0..16 {
                q[j] = i32::from(b[4 + j] & 0x0F);
                q[j + 16] = i32::from(b[4 + j] >> 4);
            }
        }
        DTypeId::GgmlQ5_1 => {
            let qh = u32_at(b, 4);
            for j in 0..16 {
                q[j] = (u32::from(b[8 + j] & 0x0F) | (((qh >> j) & 1) << 4)) as i32;
                q[j + 16] = (u32::from(b[8 + j] >> 4) | (((qh >> (j + 16)) & 1) << 4)) as i32;
            }
        }
        _ => unreachable!("not a 32-value format with minimums"),
    }
    (f16_at(b, 0), f16_at(b, 2), q)
}

/// A block of Q4_K or Q5_K as integers: `d`, `dmin`, the 8 sub-block scales and minimums, and the 256
/// codes in element order, value i being `d * sc[i / 32] * q[i] - dmin * m[i / 32]`.
///
/// The Q4_K, Q5_K layout (as `quant::kquants` reads them): bytes `qs[32 j +
/// l]` hold element `64 j + l` (low nibble, sub-block 2 j) and `64 j + 32 + l` (high nibble, 2 j + 1);
/// Q5_K's fifth bit of those elements is bit 2 j, and 2 j + 1, of `qh[l]`.
#[allow(clippy::type_complexity)]
fn k4_block(dtype: DTypeId, b: &[u8]) -> (f32, f32, [i32; 8], [i32; 8], [i32; 256]) {
    let (qs, qh) = match dtype {
        DTypeId::GgmlQ4K => (&b[16..144], None),
        DTypeId::GgmlQ5K => (&b[48..176], Some(&b[16..48])),
        _ => unreachable!("not Q4_K or Q5_K"),
    };
    let fifth = |l: usize, s: usize| qh.map_or(0, |qh: &[u8]| i32::from((qh[l] >> s) & 1) << 4);
    let mut q = [0i32; 256];
    for j in 0..4 {
        for l in 0..32 {
            q[64 * j + l] = i32::from(qs[32 * j + l] & 0x0F) | fifth(l, 2 * j);
            q[64 * j + 32 + l] = i32::from(qs[32 * j + l] >> 4) | fifth(l, 2 * j + 1);
        }
    }
    let scales: [(u8, u8); 8] = std::array::from_fn(|s| scale_min_k4(s, &b[4..16]));
    (f16_at(b, 0), f16_at(b, 2), scales.map(|(sc, _)| i32::from(sc)), scales.map(|(_, m)| i32::from(m)), q)
}

/// A block of Q6_K as integers: `d`, the 16 sub-block scales, and the 256 codes (0 to 63) in element order,
/// value i being `d * sc[i / 16] * (q[i] - 32)`.
///
/// The Q6_K layout (as `quant::kquants` reads it): in half h, element `128 h + l`
/// is `ql[64 h + l] & 0xF | (qh[32 h + l] & 3) << 4`, `+ 32` the same from `ql[64 h + l + 32]` with `qh`
/// bits 2 and 3, `+ 64` the high nibble of `ql[64 h + l]` with bits 4 and 5, `+ 96` the high nibble of
/// `ql[64 h + l + 32]` with bits 6 and 7; scales `i8` at 192, `d` at 208.
fn q6_block(b: &[u8]) -> (f32, [i32; 16], [i32; 256]) {
    let (ql, qh) = (&b[0..128], &b[128..192]);
    let mut q = [0i32; 256];
    for h in 0..2 {
        for l in 0..32 {
            let (lo, hi, bits) = (ql[64 * h + l], ql[64 * h + l + 32], qh[32 * h + l]);
            q[128 * h + l] = i32::from((lo & 0x0F) | ((bits & 3) << 4));
            q[128 * h + l + 32] = i32::from((hi & 0x0F) | (((bits >> 2) & 3) << 4));
            q[128 * h + l + 64] = i32::from((lo >> 4) | (((bits >> 4) & 3) << 4));
            q[128 * h + l + 96] = i32::from((hi >> 4) | (((bits >> 6) & 3) << 4));
        }
    }
    let sc: [i32; 16] = std::array::from_fn(|s| i32::from(b[192 + s] as i8));
    (f16_at(b, 208), sc, q)
}

#[cfg(target_arch = "aarch64")]
mod arm;
mod signed;

/// The AVX2 products: see "How it is fast" in the module header.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::cell::RefCell;
    use std::sync::OnceLock;

    use super::{PackedRows, block_bytes, f16_at, scale_min_k4};
    use crate::dtype::DTypeId;

    /// Whether this CPU has AVX2, FMA and F16C.
    pub(super) fn available() -> bool {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| {
            is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")
        })
    }

    /// Whether [`products`] computes `dtype`: the formats with a kernel here.
    pub(super) fn covers(dtype: DTypeId) -> bool {
        matches!(
            dtype,
            DTypeId::GgmlQ4_0
                | DTypeId::GgmlQ5_0
                | DTypeId::GgmlQ4_1
                | DTypeId::GgmlQ5_1
                | DTypeId::GgmlQ8_0
                | DTypeId::GgmlQ4K
                | DTypeId::GgmlQ5K
                | DTypeId::GgmlQ6K
                | DTypeId::GgmlIq4Nl
                | DTypeId::GgmlMxfp4
                | DTypeId::GgmlNvfp4
                | DTypeId::GgmlQ2_0
        )
    }

    /// Weight rows decoded together, one per 4-byte lane of a register.
    const ROWS: usize = 8;

    /// `[e(0), e(1), ..., e(7)]`, written out in place.
    ///
    /// The kernels build their arrays of eight with this and with plain loops, never with `array::map` or
    /// `array::from_fn`. Those generic functions do not carry this module's target features; when the
    /// compiler leaves one out of line, every element becomes a call that passes its registers through
    /// memory. Measured: the one-token Q5_0 product took 0.06 ms in one build and 0.29 ms in another (with
    /// another feature of the program enabled), the same code inlined differently.
    macro_rules! rows8 {
        (|$r:ident| $e:expr) => {
            [
                { let $r = 0usize; $e },
                { let $r = 1usize; $e },
                { let $r = 2usize; $e },
                { let $r = 3usize; $e },
                { let $r = 4usize; $e },
                { let $r = 5usize; $e },
                { let $r = 6usize; $e },
                { let $r = 7usize; $e },
            ]
        };
    }

    /// Eight weight rows, decoded for the products.
    #[derive(Default)]
    struct Group {
        /// Per run of 32 values of a row, 8 registers: lane r of register k holds codes 4 k .. 4 k + 3 of
        /// row r (Q8_0's signed values; the other formats' codes, 0 to 15, 31 or 63).
        codes: Vec<__m256i>,
        /// Per block, the rows' scales: `dw`, or a K format's `d`.
        d: Vec<__m256>,
        /// Per block of Q4_K and Q5_K, the rows' `dmin`; of Q4_1 and Q5_1, their minimums `mw`.
        dmin: Vec<__m256>,
        /// Per sub-block of a K format, the rows' scales, each twice as two 16-bit values (for vpmaddwd).
        sc: Vec<__m256i>,
        /// Per block, 16-bit pairs of values of sub-blocks 2 p and 2 p + 1: Q4_K's and Q5_K's minimums (4
        /// registers), Q6_K's scales (8 registers).
        pairs: Vec<__m256i>,
    }

    thread_local! {
        /// Each thread's decoded rows, kept so that memory is not allocated for every call.
        static GROUP: RefCell<Group> = RefCell::new(Group::default());
    }

    /// [`super::products`].
    ///
    /// # Safety
    ///
    /// The CPU must have AVX2, FMA and F16C, and the sizes must be those [`super::products`] checks.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn products(dtype: DTypeId, bytes: &[u8], row_bytes: usize, input: &PackedRows, out: &mut [f32]) {
        let n = input.n();
        let rows = bytes.len() / row_bytes;
        // The lanes of a last group short of eight rows decode a row of zeros, and are not stored.
        let zero = if rows.is_multiple_of(ROWS) { Vec::new() } else { vec![0u8; row_bytes] };
        if n == 1 {
            for (first, out) in (0..rows).step_by(ROWS).zip(out.chunks_mut(ROWS)) {
                // The next group's rows asked for now, a cache line at a time, while this group is computed.
                // The kernel reads eight rows side by side, block by block: eight short streams the
                // processor's own prefetcher does not follow, so without this a thread waited on memory
                // (Qwen3-30B-A3B's experts, 8 threads: 24 GB/s of weights, 30 with it, plain reads 30).
                let next =
                    ((first + ROWS) * row_bytes).min(bytes.len())..((first + 2 * ROWS) * row_bytes).min(bytes.len());
                for at in next.step_by(64) {
                    // SAFETY: `at` is inside `bytes`; a prefetch reads nothing into the program.
                    unsafe { _mm_prefetch::<_MM_HINT_T0>(bytes.as_ptr().add(at).cast()) };
                }
                let group: [&[u8]; ROWS] = rows8!(|r| match first + r < rows {
                    true => &bytes[(first + r) * row_bytes..(first + r + 1) * row_bytes],
                    false => &zero[..],
                });
                let y = match dtype {
                    DTypeId::GgmlQ4_0 => one_legacy::<18, 8>(group, input),
                    DTypeId::GgmlQ5_0 => one_legacy::<22, 16>(group, input),
                    DTypeId::GgmlQ4_1 => one_min::<false>(group, input),
                    DTypeId::GgmlQ5_1 => one_min::<true>(group, input),
                    DTypeId::GgmlQ8_0 => one_legacy::<34, 0>(group, input),
                    DTypeId::GgmlIq4Nl => one_table::<false>(group, input),
                    DTypeId::GgmlMxfp4 => one_table::<true>(group, input),
                    DTypeId::GgmlNvfp4 => one_nvfp4(group, input),
                    DTypeId::GgmlQ2_0 => one_q2_0(group, input),
                    DTypeId::GgmlQ4K => one_k4::<false>(group, input),
                    DTypeId::GgmlQ5K => one_k4::<true>(group, input),
                    DTypeId::GgmlQ6K => one_q6(group, input),
                    _ => unreachable!("no integer products for {dtype:?}"),
                };
                let mut lanes = [0.0f32; ROWS];
                // SAFETY: `lanes` is 8 writable f32; the store needs no alignment.
                unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), y) };
                out.copy_from_slice(&lanes[..out.len()]);
            }
            return;
        }
        GROUP.with_borrow_mut(|g| {
            for first in (0..rows).step_by(ROWS) {
                let count = (rows - first).min(ROWS);
                let group: [&[u8]; ROWS] = rows8!(|r| match r < count {
                    true => &bytes[(first + r) * row_bytes..(first + r + 1) * row_bytes],
                    false => &zero[..],
                });
                g.decode(dtype, group);
                let mut t = 0;
                while t < n {
                    let take = (n - t).min(4);
                    let mut y = [[0.0f32; ROWS]; 4];
                    match take {
                        4 => store(tokens::<4>(dtype, g, input, t), &mut y),
                        3 => store(tokens::<3>(dtype, g, input, t), &mut y),
                        2 => store(tokens::<2>(dtype, g, input, t), &mut y),
                        _ => store(tokens::<1>(dtype, g, input, t), &mut y),
                    }
                    for (r, product) in out[first * n..].chunks_mut(n).take(count).enumerate() {
                        for (i, y) in y.iter().take(take).enumerate() {
                            product[t + i] = y[r];
                        }
                    }
                    t += take;
                }
            }
        });
    }

    /// The registers of `T` tokens' products into `y`, a row per lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn store<const T: usize>(v: [__m256; T], y: &mut [[f32; ROWS]; 4]) {
        for (v, y) in v.iter().zip(y.iter_mut()) {
            // SAFETY: `y` is 8 writable f32; the store needs no alignment.
            unsafe { _mm256_storeu_ps(y.as_mut_ptr(), *v) };
        }
    }

    /// The products of the decoded rows with packed rows `t0 .. t0 + T` of `input`.
    #[target_feature(enable = "avx2,fma")]
    fn tokens<const T: usize>(dtype: DTypeId, g: &Group, input: &PackedRows, t0: usize) -> [__m256; T] {
        match dtype {
            DTypeId::GgmlQ4_0 => legacy::<T, 8, 8, false>(g, input, t0),
            DTypeId::GgmlQ5_0 => legacy::<T, 4, 16, false>(g, input, t0),
            DTypeId::GgmlQ4_1 => legacy_min::<T, 8>(g, input, t0),
            DTypeId::GgmlQ5_1 => legacy_min::<T, 4>(g, input, t0),
            // The table formats' values are signed bytes, as Q8_0's are.
            DTypeId::GgmlQ8_0 | DTypeId::GgmlIq4Nl | DTypeId::GgmlMxfp4 => legacy::<T, 1, 0, true>(g, input, t0),
            DTypeId::GgmlNvfp4 => nvfp4::<T>(g, input, t0),
            // Codes 0 to 3, the value the code less 1: Q4_0's way with an offset of 1.
            DTypeId::GgmlQ2_0 => legacy::<T, 8, 1, false>(g, input, t0),
            DTypeId::GgmlQ4K => k4::<T, 8>(g, input, t0),
            DTypeId::GgmlQ5K => k4::<T, 4>(g, input, t0),
            DTypeId::GgmlQ6K => scaled16::<T, 2, 5, false, false>(g, input, t0),
            _ => match prompt_layout(dtype) {
                Some(Layout::Mins) => scaled16::<T, 2, 0, true, false>(g, input, t0),
                Some(Layout::Offset32) => scaled16::<T, 2, 5, false, false>(g, input, t0),
                Some(Layout::Offset64) => scaled16::<T, 1, 6, false, false>(g, input, t0),
                Some(Layout::Signed) => scaled16::<T, 1, 0, false, true>(g, input, t0),
                None => unreachable!("no integer products for {dtype:?}"),
            },
        }
    }

    /// Four packed values of `a` from `at`, in every 4-byte lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn spread(a: &[i8; 32], at: usize) -> __m256i {
        assert!(at <= 28);
        // SAFETY: `at + 4 <= 32` bytes of `a` are readable; the read needs no alignment.
        _mm256_set1_epi32(unsafe { a.as_ptr().add(at).cast::<i32>().read_unaligned() })
    }

    /// `len` values of row `a` from `at`, as an array of 32 (one run of the codes).
    #[inline]
    fn run(a: &[i8], at: usize) -> &[i8; 32] {
        a[at..at + 32].try_into().expect("32 values")
    }

    /// Two 16-bit values in one 32-bit lane, `lo` first: what `vpmaddwd` pairs with a pair of the codes'
    /// sums.
    #[inline]
    fn pair(lo: i16, hi: i16) -> i32 {
        (u32::from(lo as u16) | (u32::from(hi as u16) << 16)) as i32
    }

    /// The 32-value formats: per block, the integer sum of each row (8 steps of four values, kept in 16 bits
    /// for `STEPS` of them, or widened at once for Q8_0's signed values), minus `OFFSET` times the packed
    /// block's sum, then `y = fma(dw * da, I, y)`.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    fn legacy<const T: usize, const STEPS: usize, const OFFSET: i32, const SIGNED: bool>(
        g: &Group,
        input: &PackedRows,
        t0: usize,
    ) -> [__m256; T] {
        let mut rows: [(&[i8], &[f32], &[i16]); T] = [(&[], &[], &[]); T];
        for (i, row) in rows.iter_mut().enumerate() {
            *row = input.row(t0 + i);
        }
        let ones = _mm256_set1_epi16(1);
        let mut y = [_mm256_setzero_ps(); T];
        for b in 0..input.cols() / 32 {
            let codes: &[__m256i; 8] = g.codes[8 * b..8 * b + 8].try_into().expect("8 registers");
            let mut a: [&[i8; 32]; T] = [&[0; 32]; T];
            for i in 0..T {
                a[i] = run(rows[i].0, 32 * b);
            }
            let mut sums = [_mm256_setzero_si256(); T];
            if SIGNED {
                // |w| times a with w's sign: products of up to 128 * 127 fill 16 bits after one pair.
                for (k, &w) in codes.iter().enumerate() {
                    let aw = _mm256_abs_epi8(w);
                    for i in 0..T {
                        let p = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(spread(a[i], 4 * k), w));
                        sums[i] = _mm256_add_epi32(sums[i], _mm256_madd_epi16(p, ones));
                    }
                }
            } else {
                for (p, part) in codes.as_chunks::<STEPS>().0.iter().enumerate() {
                    let mut short = [_mm256_setzero_si256(); T];
                    for (j, &w) in part.iter().enumerate() {
                        let k = p * STEPS + j;
                        for i in 0..T {
                            short[i] = _mm256_add_epi16(short[i], _mm256_maddubs_epi16(w, spread(a[i], 4 * k)));
                        }
                    }
                    for i in 0..T {
                        sums[i] = _mm256_add_epi32(sums[i], _mm256_madd_epi16(short[i], ones));
                    }
                }
            }
            for i in 0..T {
                let (_, da, block_sums) = rows[i];
                let mut sum = sums[i];
                if OFFSET != 0 {
                    sum = _mm256_sub_epi32(sum, _mm256_set1_epi32(OFFSET * i32::from(block_sums[b])));
                }
                let s = _mm256_mul_ps(g.d[b], _mm256_set1_ps(da[b]));
                y[i] = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(sum), y[i]);
            }
        }
        y
    }

    /// Q4_1 and Q5_1: per block, the integer sum of each row's codes times the packed values, as [`legacy`] takes it
    /// for Q4_0 and Q5_0 (kept in 16 bits for `STEPS` steps of four values), then `y = fma(dw * da, I, fma(mw, sa,
    /// y))` with the row's minimum `mw` (`Group::dmin`) and the packed block's Q8_1 sum `sa`.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    fn legacy_min<const T: usize, const STEPS: usize>(g: &Group, input: &PackedRows, t0: usize) -> [__m256; T] {
        let mut rows: [(&[i8], &[f32], &[f32]); T] = [(&[], &[], &[]); T];
        for (i, row) in rows.iter_mut().enumerate() {
            let (a, da, _) = input.row(t0 + i);
            *row = (a, da, input.q8_1_sums(t0 + i));
        }
        let ones = _mm256_set1_epi16(1);
        let mut y = [_mm256_setzero_ps(); T];
        for b in 0..input.cols() / 32 {
            let codes: &[__m256i; 8] = g.codes[8 * b..8 * b + 8].try_into().expect("8 registers");
            let mut a: [&[i8; 32]; T] = [&[0; 32]; T];
            for i in 0..T {
                a[i] = run(rows[i].0, 32 * b);
            }
            let mut sums = [_mm256_setzero_si256(); T];
            for (p, part) in codes.as_chunks::<STEPS>().0.iter().enumerate() {
                let mut short = [_mm256_setzero_si256(); T];
                for (j, &w) in part.iter().enumerate() {
                    let k = p * STEPS + j;
                    for i in 0..T {
                        short[i] = _mm256_add_epi16(short[i], _mm256_maddubs_epi16(w, spread(a[i], 4 * k)));
                    }
                }
                for i in 0..T {
                    sums[i] = _mm256_add_epi32(sums[i], _mm256_madd_epi16(short[i], ones));
                }
            }
            for i in 0..T {
                let (_, da, sa) = rows[i];
                let s = _mm256_mul_ps(g.d[b], _mm256_set1_ps(da[b]));
                let with_min = _mm256_fmadd_ps(g.dmin[b], _mm256_set1_ps(sa[b]), y[i]);
                y[i] = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(sums[i]), with_min);
            }
        }
        y
    }

    /// NVFP4: per packed block of 32, two sub-blocks of 16, each row's integer sum of each (the decoded codes' first
    /// four steps of four values, then the last four: a row's lane holds its values in order), then
    /// `y = fma(dw * da, I, y)` for the first sub-block and then the second, with each sub-block's scales.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    fn nvfp4<const T: usize>(g: &Group, input: &PackedRows, t0: usize) -> [__m256; T] {
        let mut rows: [(&[i8], &[f32], &[i16]); T] = [(&[], &[], &[]); T];
        for (i, row) in rows.iter_mut().enumerate() {
            *row = input.row(t0 + i);
        }
        let ones = _mm256_set1_epi16(1);
        let mut y = [_mm256_setzero_ps(); T];
        for b in 0..input.cols() / 32 {
            let codes: &[__m256i; 8] = g.codes[8 * b..8 * b + 8].try_into().expect("8 registers");
            let mut a: [&[i8; 32]; T] = [&[0; 32]; T];
            for i in 0..T {
                a[i] = run(rows[i].0, 32 * b);
            }
            for (half, part) in codes.as_chunks::<4>().0.iter().enumerate() {
                let mut sums = [_mm256_setzero_si256(); T];
                for (j, &w) in part.iter().enumerate() {
                    let aw = _mm256_abs_epi8(w);
                    for i in 0..T {
                        let p = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(spread(a[i], 16 * half + 4 * j), w));
                        sums[i] = _mm256_add_epi32(sums[i], _mm256_madd_epi16(p, ones));
                    }
                }
                for i in 0..T {
                    let s = _mm256_mul_ps(g.d[2 * b + half], _mm256_set1_ps(rows[i].1[b]));
                    y[i] = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(sums[i]), y[i]);
                }
            }
        }
        y
    }

    /// The 32 codes of run `half` of an NVFP4 block (values 32 half .. 32 half + 32, its sub-blocks 2 half and
    /// 2 half + 1), a code a byte in value order: each sub-block's eight bytes give its values 0..8 from their low
    /// nibbles and 8..16 from their high ones (`quant::codes::nvfp4_block`).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn nvfp4_codes(blk: &[u8], half: usize) -> __m256i {
        let bytes: &[u8; 16] = blk[4 + 16 * half..20 + 16 * half].try_into().expect("16 bytes");
        // SAFETY: `bytes` is 16 readable bytes; the load needs no alignment.
        let x = unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) };
        let low = _mm_set1_epi8(0x0F);
        let (lo, hi) = (_mm_and_si128(x, low), _mm_and_si128(_mm_srli_epi16::<4>(x), low));
        _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi))
    }

    /// The eight rows' scales of sub-block `s` of an NVFP4 block: `quant::small::ue4m3_half` of each row's byte,
    /// in a register. With e the byte's bits 3..6 and m its bits 0..2: m * 2^-10 when e is 0, else
    /// (8 + m) * 2^(e - 11), the power of two built from its bits; 0 for the bytes 0 and 0x7F. Each step is exact,
    /// so these are `ue4m3_half`'s bits.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn nvfp4_scales(blk: [&[u8]; ROWS], s: usize) -> __m256 {
        let bytes = rows8!(|r| i32::from(blk[r][s]));
        // SAFETY: `bytes` is 8 readable i32; the load needs no alignment.
        let x = unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) };
        let e = _mm256_and_si256(_mm256_srli_epi32::<3>(x), _mm256_set1_epi32(15));
        let m = _mm256_and_si256(x, _mm256_set1_epi32(7));
        let power = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(e, _mm256_set1_epi32(116))));
        let normal = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(m, _mm256_set1_epi32(8))), power);
        let small = _mm256_mul_ps(_mm256_cvtepi32_ps(m), _mm256_set1_ps(1.0 / 1024.0));
        let value = _mm256_blendv_ps(normal, small, _mm256_castsi256_ps(_mm256_cmpeq_epi32(e, _mm256_setzero_si256())));
        let none = _mm256_castsi256_ps(_mm256_cmpeq_epi32(x, _mm256_set1_epi32(0x7F)));
        _mm256_andnot_ps(none, value)
    }

    /// One token with eight rows of NVFP4: per packed block of 32, each row's 32 values looked up from its codes in
    /// a register and multiplied with the packed block; the first 16 products' sum is in the low half of the
    /// register and the last 16's in the high half, so two rounds of horizontal adds give each row's two sums in
    /// lanes of their own; then `y = fma(dw * da, I, y)` for the first sub-block and then the second.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn one_nvfp4(rows: [&[u8]; ROWS], input: &PackedRows) -> __m256 {
        use crate::generated::ggml_tables::KVALUES_FP4;
        let (a, da, _) = input.row(0);
        let ones = _mm256_set1_epi16(1);
        let mut y = _mm256_setzero_ps();
        for b in 0..input.cols() / 32 {
            let blk: [&[u8]; ROWS] = rows8!(|r| &rows[r][(b / 2) * 36..(b / 2 + 1) * 36]);
            let half = b % 2;
            let a = run(a, 32 * b);
            // SAFETY: `a` is 32 readable bytes; the load needs no alignment.
            let a = unsafe { _mm256_loadu_si256(a.as_ptr().cast()) };
            let p = rows8!(|r| {
                let w = table_values(&KVALUES_FP4, nvfp4_codes(blk[r], half));
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(a, w)), ones)
            });
            // [first 16 of rows 0..4 | last 16 of rows 0..4], the same for rows 4..8.
            let q0 = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]), _mm256_hadd_epi32(p[2], p[3]));
            let q1 = _mm256_hadd_epi32(_mm256_hadd_epi32(p[4], p[5]), _mm256_hadd_epi32(p[6], p[7]));
            let first = _mm256_permute2x128_si256::<0x20>(q0, q1);
            let second = _mm256_permute2x128_si256::<0x31>(q0, q1);
            let da = _mm256_set1_ps(da[b]);
            y = _mm256_fmadd_ps(_mm256_mul_ps(nvfp4_scales(blk, 2 * half), da), _mm256_cvtepi32_ps(first), y);
            y = _mm256_fmadd_ps(_mm256_mul_ps(nvfp4_scales(blk, 2 * half + 1), da), _mm256_cvtepi32_ps(second), y);
        }
        y
    }

    /// Q4_K and Q5_K: per sub-block, the rows' sums of q*a (16 bits for `STEPS` steps) times the sub-block's
    /// scale; per block the minimums' term from the packed sums of 32, then
    /// `y = fma(da, fma(d, I, -(dmin * M)), y)`.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    fn k4<const T: usize, const STEPS: usize>(g: &Group, input: &PackedRows, t0: usize) -> [__m256; T] {
        let mut rows: [(&[i8], &[f32], &[i16]); T] = [(&[], &[], &[]); T];
        for (i, row) in rows.iter_mut().enumerate() {
            *row = input.row(t0 + i);
        }
        let mut y = [_mm256_setzero_ps(); T];
        for b in 0..input.cols() / 256 {
            let mut sums = [_mm256_setzero_si256(); T];
            for s in 0..8 {
                let at = 8 * (8 * b + s);
                let codes: &[__m256i; 8] = g.codes[at..at + 8].try_into().expect("8 registers");
                let mut a: [&[i8; 32]; T] = [&[0; 32]; T];
                for i in 0..T {
                    a[i] = run(rows[i].0, 256 * b + 32 * s);
                }
                let sc = g.sc[8 * b + s];
                for (p, part) in codes.as_chunks::<STEPS>().0.iter().enumerate() {
                    let mut short = [_mm256_setzero_si256(); T];
                    for (j, &w) in part.iter().enumerate() {
                        let k = p * STEPS + j;
                        for i in 0..T {
                            short[i] = _mm256_add_epi16(short[i], _mm256_maddubs_epi16(w, spread(a[i], 4 * k)));
                        }
                    }
                    for i in 0..T {
                        sums[i] = _mm256_add_epi32(sums[i], _mm256_madd_epi16(short[i], sc));
                    }
                }
            }
            for i in 0..T {
                let (_, da, block_sums) = rows[i];
                // The 8 sums of 32 follow the 16 sums of 16 (`PackedRows`).
                let of32 = &block_sums[PackedRows::SUMS_Q8K * b + 16..PackedRows::SUMS_Q8K * (b + 1)];
                let mut mins = _mm256_setzero_si256();
                for p in 0..4 {
                    let both = _mm256_set1_epi32(pair(of32[2 * p], of32[2 * p + 1]));
                    mins = _mm256_add_epi32(mins, _mm256_madd_epi16(g.pairs[4 * b + p], both));
                }
                let mins = _mm256_mul_ps(g.dmin[b], _mm256_cvtepi32_ps(mins));
                let term = _mm256_fmsub_ps(g.d[b], _mm256_cvtepi32_ps(sums[i]), mins);
                y[i] = _mm256_fmadd_ps(_mm256_set1_ps(da[b]), term, y[i]);
            }
        }
        y
    }

    /// The formats of 256 values in 16 sub-blocks of 16 with integer scales, their values held as unsigned codes
    /// `q = w + 2^SHIFT` (Q6_K's own codes, with `SHIFT` 5): per sub-block, the rows' sums of q*a (`STEPS` steps
    /// of four values in 16 bits at a time: two while a code is at most 64, one while it is at most 128) times its
    /// scale; per block `2^SHIFT` times the scaled packed sums of 16 taken off, which leaves `I = sum sc * sum
    /// w*a`, then `y = fma(d * da, I, y)`.
    ///
    /// With `MINS` (Q2_K, whose codes are its values, `SHIFT` unused) the second sum is the minimums' instead of
    /// an offset's, `M = sum m * sum a`, and `y = fma(da, fma(d, I, -(dmin * M)), y)`. With `SIGNED` (IQ4_XS,
    /// whose table values use the whole of a signed byte) the codes are the values themselves, multiplied as Q8_0's
    /// are in [`legacy`], one step at a time, and nothing is taken off.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    fn scaled16<const T: usize, const STEPS: usize, const SHIFT: i32, const MINS: bool, const SIGNED: bool>(
        g: &Group,
        input: &PackedRows,
        t0: usize,
    ) -> [__m256; T] {
        let mut rows: [(&[i8], &[f32], &[i16]); T] = [(&[], &[], &[]); T];
        for (i, row) in rows.iter_mut().enumerate() {
            *row = input.row(t0 + i);
        }
        let mut y = [_mm256_setzero_ps(); T];
        for b in 0..input.cols() / 256 {
            let mut sums = [_mm256_setzero_si256(); T];
            for c in 0..8 {
                let at = 8 * (8 * b + c);
                let codes: &[__m256i; 8] = g.codes[at..at + 8].try_into().expect("8 registers");
                let mut a: [&[i8; 32]; T] = [&[0; 32]; T];
                for i in 0..T {
                    a[i] = run(rows[i].0, 256 * b + 32 * c);
                }
                for (p, part) in codes.as_chunks::<STEPS>().0.iter().enumerate() {
                    // Steps 0 to 3 are sub-block 2 c, 4 to 7 sub-block 2 c + 1.
                    let sc = g.sc[16 * b + 2 * c + p * STEPS / 4];
                    let mut short = [_mm256_setzero_si256(); T];
                    for (j, &w) in part.iter().enumerate() {
                        let k = STEPS * p + j;
                        if SIGNED {
                            // |w| times a with w's sign: a pair of products of up to 127 * 127 fills 16 bits.
                            let aw = _mm256_abs_epi8(w);
                            for i in 0..T {
                                let pairs = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(spread(a[i], 4 * k), w));
                                short[i] = _mm256_add_epi16(short[i], pairs);
                            }
                        } else {
                            for i in 0..T {
                                short[i] = _mm256_add_epi16(short[i], _mm256_maddubs_epi16(w, spread(a[i], 4 * k)));
                            }
                        }
                    }
                    for i in 0..T {
                        sums[i] = _mm256_add_epi32(sums[i], _mm256_madd_epi16(short[i], sc));
                    }
                }
            }
            for i in 0..T {
                let (_, da, block_sums) = rows[i];
                if SIGNED {
                    // Signed values need no offset taken off.
                    let s = _mm256_mul_ps(g.d[b], _mm256_set1_ps(da[b]));
                    y[i] = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(sums[i]), y[i]);
                    continue;
                }
                let of16 = &block_sums[PackedRows::SUMS_Q8K * b..PackedRows::SUMS_Q8K * b + 16];
                // The packed sums of 16 times the rows' scales of those sub-blocks (or their minimums).
                let mut second = _mm256_setzero_si256();
                for p in 0..8 {
                    let both = _mm256_set1_epi32(pair(of16[2 * p], of16[2 * p + 1]));
                    second = _mm256_add_epi32(second, _mm256_madd_epi16(g.pairs[8 * b + p], both));
                }
                y[i] = if MINS {
                    let offset = _mm256_mul_ps(g.dmin[b], _mm256_cvtepi32_ps(second));
                    let inner = _mm256_fmsub_ps(g.d[b], _mm256_cvtepi32_ps(sums[i]), offset);
                    _mm256_fmadd_ps(_mm256_set1_ps(da[b]), inner, y[i])
                } else {
                    let sum = _mm256_sub_epi32(sums[i], _mm256_sll_epi32(second, _mm_cvtsi32_si128(SHIFT)));
                    let s = _mm256_mul_ps(g.d[b], _mm256_set1_ps(da[b]));
                    _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(sum), y[i])
                };
            }
        }
        y
    }

    /// How a format decoded through `quant::codes` is laid out for [`scaled16`], for the products of several
    /// tokens.
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(super) enum Layout {
        /// Q2_K: its codes, 0 to 3, with minimums in place of an offset.
        Mins,
        /// Values from -32 to 31 as codes `w + 32`: Q3_K (-4 to 3), TQ1_0 and TQ2_0 (-1 to 1), IQ1_S and IQ1_M (-9
        /// to 9).
        Offset32,
        /// Values within 63 as codes `w + 64`: the IQ2 and IQ3 formats (their grids' range is checked when
        /// `quant::codes` is compiled).
        Offset64,
        /// The values themselves, signed: IQ4_XS, whose table runs from -127 to 113.
        Signed,
    }

    /// The layout of `dtype` for several tokens, if it is one of those formats.
    pub(super) fn prompt_layout(dtype: DTypeId) -> Option<Layout> {
        match dtype {
            DTypeId::GgmlQ2K => Some(Layout::Mins),
            DTypeId::GgmlQ3K | DTypeId::GgmlTq1_0 | DTypeId::GgmlTq2_0 | DTypeId::GgmlIq1S | DTypeId::GgmlIq1M => {
                Some(Layout::Offset32)
            }
            DTypeId::GgmlIq2Xxs | DTypeId::GgmlIq2Xs | DTypeId::GgmlIq2S | DTypeId::GgmlIq3Xxs | DTypeId::GgmlIq3S => {
                Some(Layout::Offset64)
            }
            DTypeId::GgmlIq4Xs => Some(Layout::Signed),
            _ => None,
        }
    }

    /// The sums of eight registers' eight 32-bit lanes: lane r of the result is the sum of the lanes of
    /// `p[r]`. Integer additions, so their order does not matter.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn sum_lanes(p: [__m256i; ROWS]) -> __m256i {
        let t0 = _mm256_hadd_epi32(p[0], p[1]);
        let t1 = _mm256_hadd_epi32(p[2], p[3]);
        let t2 = _mm256_hadd_epi32(p[4], p[5]);
        let t3 = _mm256_hadd_epi32(p[6], p[7]);
        // Lanes 0 to 3 of each half: rows 0 to 3 (u0) and 4 to 7 (u1), the low half of each register's
        // lanes in the low half, the high in the high.
        let (u0, u1) = (_mm256_hadd_epi32(t0, t1), _mm256_hadd_epi32(t2, t3));
        _mm256_add_epi32(_mm256_permute2x128_si256::<0x20>(u0, u1), _mm256_permute2x128_si256::<0x31>(u0, u1))
    }

    /// The eight f16 values at byte `at` of each of `blocks`, as f32 (exactly, by F16C).
    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    fn halves(blocks: [&[u8]; ROWS], at: usize) -> __m256 {
        let h = rows8!(|r| u16::from_le_bytes([blocks[r][at], blocks[r][at + 1]]) as i16);
        _mm256_cvtph_ps(_mm_setr_epi16(h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]))
    }

    /// The 16 bytes of `b` from `at` as 32 four-bit codes, the low nibbles then the high ones (as
    /// [`nibbles`]), from one load into both halves and a shift of the upper half.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn nibbles_wide(b: &[u8], at: usize) -> __m256i {
        let bytes: &[u8; 16] = b[at..at + 16].try_into().expect("16 bytes");
        // SAFETY: `bytes` is 16 readable bytes; the load needs no alignment.
        let both = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) });
        let shifted = _mm256_srlv_epi64(both, _mm256_setr_epi64x(0, 0, 4, 4));
        _mm256_and_si256(shifted, _mm256_set1_epi8(0x0F))
    }

    /// The entries of a table of 16 signed bytes for 32 four-bit codes (a code a byte).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn table_values(table: &[i8; 16], codes: __m256i) -> __m256i {
        // SAFETY: `table` is 16 readable bytes; the load needs no alignment.
        let table = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(table.as_ptr().cast()) });
        _mm256_shuffle_epi8(table, codes)
    }

    /// The table, the byte of a block where its 16 code bytes start, and the block's bytes, of the two formats that
    /// look 4-bit codes up: MXFP4 (`MXFP4`), or IQ4_NL.
    #[inline]
    fn table_format<const MXFP4: bool>() -> (&'static [i8; 16], usize, usize) {
        use crate::generated::ggml_tables::{KVALUES_FP4, KVALUES_IQ4NL};
        if MXFP4 { (&KVALUES_FP4, 1, 17) } else { (&KVALUES_IQ4NL, 2, 18) }
    }

    /// The eight rows' scales of a block of a table format: MXFP4's `e8m0_half` of its first byte, IQ4_NL's f16.
    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    fn table_scales<const MXFP4: bool>(blk: [&[u8]; ROWS]) -> __m256 {
        if MXFP4 { lanes_ps(rows8!(|r| crate::quant::small::e8m0_half(blk[r][0]))) } else { halves(blk, 0) }
    }

    /// One token with eight rows of IQ4_NL or MXFP4: as [`one_legacy`] for Q8_0's signed values, each row's 32
    /// values looked up from its codes in a register (`quant::codes::iq4nl_block`, `mxfp4_block`: the low
    /// nibbles are values 0..16, the high ones 16..32).
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn one_table<const MXFP4: bool>(rows: [&[u8]; ROWS], input: &PackedRows) -> __m256 {
        let (table, at, bytes) = table_format::<MXFP4>();
        let (a, da, _) = input.row(0);
        let ones = _mm256_set1_epi16(1);
        let mut y = _mm256_setzero_ps();
        for b in 0..input.cols() / 32 {
            let blk: [&[u8]; ROWS] = rows8!(|r| &rows[r][b * bytes..(b + 1) * bytes]);
            let a = run(a, 32 * b);
            // SAFETY: `a` is 32 readable bytes; the load needs no alignment.
            let a = unsafe { _mm256_loadu_si256(a.as_ptr().cast()) };
            let p = rows8!(|r| {
                let w = table_values(table, nibbles_wide(blk[r], at));
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(a, w)), ones)
            });
            let s = _mm256_mul_ps(table_scales::<MXFP4>(blk), _mm256_set1_ps(da[b]));
            y = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(sum_lanes(p)), y);
        }
        y
    }

    /// The 8 bytes of `b` from `at` as 32 two-bit codes in element order (Q2_0's: value j in bits 2 (j % 4) of byte
    /// j / 4): each byte widened to a 32-bit lane and three copies shifted into its other bytes, so that byte k of
    /// the lane holds bits 2 k and 2 k + 1 (the copies only reach bits the mask clears).
    // UPSTREAM llama.cpp a9d9b7e28652 ggml/src/ggml-cpu/arch/x86/quants.c q2_0_unpack_32_avx2
    #[inline]
    #[target_feature(enable = "avx2")]
    fn q2_codes(b: &[u8], at: usize) -> __m256i {
        let bytes: &[u8; 8] = b[at..at + 8].try_into().expect("8 bytes");
        // SAFETY: `bytes` is 8 readable bytes; the load needs no alignment.
        let v = _mm256_cvtepu8_epi32(unsafe { _mm_loadl_epi64(bytes.as_ptr().cast()) });
        let v = _mm256_or_si256(v, _mm256_slli_epi32::<12>(v));
        let v = _mm256_or_si256(v, _mm256_slli_epi32::<6>(v));
        _mm256_and_si256(v, _mm256_set1_epi32(0x0303_0303))
    }

    /// One token with eight rows of Q2_0: each half block's codes decoded into a register ([`q2_codes`]) and
    /// multiplied with the packed block, the eight rows' sums added across lanes, less the packed block's sum (the
    /// value is the code less 1), then `y = fma(dw * da, I, y)` as [`one_legacy`] does for each run of 32.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn one_q2_0(rows: [&[u8]; ROWS], input: &PackedRows) -> __m256 {
        let (a, da, block_sums) = input.row(0);
        let ones = _mm256_set1_epi16(1);
        let mut y = _mm256_setzero_ps();
        for b in 0..input.cols() / 64 {
            let blk: [&[u8]; ROWS] = rows8!(|r| &rows[r][b * 18..(b + 1) * 18]);
            let dw = halves(blk, 0);
            for h in 0..2 {
                let k = 2 * b + h;
                let a = run(a, 32 * k);
                // SAFETY: `a` is 32 readable bytes; the load needs no alignment.
                let a = unsafe { _mm256_loadu_si256(a.as_ptr().cast()) };
                let p = rows8!(|r| _mm256_madd_epi16(_mm256_maddubs_epi16(q2_codes(blk[r], 2 + 8 * h), a), ones));
                let sum = _mm256_sub_epi32(sum_lanes(p), _mm256_set1_epi32(i32::from(block_sums[k])));
                let s = _mm256_mul_ps(dw, _mm256_set1_ps(da[k]));
                y = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(sum), y);
            }
        }
        y
    }

    /// One token with eight rows of a 32-value format (`BYTES` per block; `OFFSET` 8 for Q4_0, 16 for Q5_0,
    /// 0 for Q8_0's signed values): each row's block decoded into a register and multiplied with the packed
    /// block, the eight rows' sums added across lanes, then `y = fma(dw * da, I, y)` as [`legacy`] does.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn one_legacy<const BYTES: usize, const OFFSET: i32>(rows: [&[u8]; ROWS], input: &PackedRows) -> __m256 {
        let (a, da, block_sums) = input.row(0);
        let ones = _mm256_set1_epi16(1);
        let mut y = _mm256_setzero_ps();
        for b in 0..input.cols() / 32 {
            let blk: [&[u8]; ROWS] = rows8!(|r| &rows[r][b * BYTES..(b + 1) * BYTES]);
            let a = run(a, 32 * b);
            // SAFETY: `a` is 32 readable bytes; the load needs no alignment.
            let a = unsafe { _mm256_loadu_si256(a.as_ptr().cast()) };
            let p = rows8!(|r| match BYTES {
                18 => _mm256_madd_epi16(_mm256_maddubs_epi16(nibbles_wide(blk[r], 2), a), ones),
                22 => {
                    let codes = _mm256_or_si256(nibbles_wide(blk[r], 6), fifth_bits(super::u32_at(blk[r], 2)));
                    _mm256_madd_epi16(_mm256_maddubs_epi16(codes, a), ones)
                }
                _ => {
                    let w = load32(blk[r], 2);
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(a, w)), ones)
                }
            });
            let mut sum = sum_lanes(p);
            if OFFSET != 0 {
                sum = _mm256_sub_epi32(sum, _mm256_set1_epi32(OFFSET * i32::from(block_sums[b])));
            }
            let s = _mm256_mul_ps(halves(blk, 0), _mm256_set1_ps(da[b]));
            y = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(sum), y);
        }
        y
    }

    /// One token with eight rows of Q4_1 (`FIVE` false) or Q5_1: each row's block decoded into a register of codes
    /// and multiplied with the packed block, the eight rows' sums added across lanes, then [`legacy_min`]'s float
    /// steps.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn one_min<const FIVE: bool>(rows: [&[u8]; ROWS], input: &PackedRows) -> __m256 {
        let bytes = if FIVE { 24 } else { 20 };
        let (a, da, _) = input.row(0);
        let sa = input.q8_1_sums(0);
        let ones = _mm256_set1_epi16(1);
        let mut y = _mm256_setzero_ps();
        for b in 0..input.cols() / 32 {
            let blk: [&[u8]; ROWS] = rows8!(|r| &rows[r][b * bytes..(b + 1) * bytes]);
            let a = run(a, 32 * b);
            // SAFETY: `a` is 32 readable bytes; the load needs no alignment.
            let a = unsafe { _mm256_loadu_si256(a.as_ptr().cast()) };
            let p = rows8!(|r| {
                let codes = if FIVE {
                    _mm256_or_si256(nibbles_wide(blk[r], 8), fifth_bits(super::u32_at(blk[r], 4)))
                } else {
                    nibbles_wide(blk[r], 4)
                };
                _mm256_madd_epi16(_mm256_maddubs_epi16(codes, a), ones)
            });
            let sum = sum_lanes(p);
            let s = _mm256_mul_ps(halves(blk, 0), _mm256_set1_ps(da[b]));
            let with_min = _mm256_fmadd_ps(halves(blk, 2), _mm256_set1_ps(sa[b]), y);
            y = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(sum), with_min);
        }
        y
    }

    /// The scales and minimums of a Q4_K or Q5_K block (its 12 bytes from 4), as sixteen 16-bit values:
    /// the 8 scales, then the 8 minimums. The same bits as `scale_min_k4` for each sub-block, taken four at
    /// a time from the three 32-bit words.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn scales_and_mins(blk: &[u8]) -> __m256i {
        let word = |at: usize| u32::from_le_bytes([blk[at], blk[at + 1], blk[at + 2], blk[at + 3]]);
        let (u0, u1, u2) = (word(4), word(8), word(12));
        let sc_low = u0 & 0x3F3F_3F3F;
        let m_low = u1 & 0x3F3F_3F3F;
        let sc_high = (u2 & 0x0F0F_0F0F) | (((u0 >> 6) & 0x0303_0303) << 4);
        let m_high = ((u2 >> 4) & 0x0F0F_0F0F) | (((u1 >> 6) & 0x0303_0303) << 4);
        _mm256_cvtepu8_epi16(_mm_setr_epi32(sc_low as i32, sc_high as i32, m_low as i32, m_high as i32))
    }

    /// One token with eight rows of Q4_K (`FIVE` false) or Q5_K: per row and block, each sub-block's sums
    /// of q*a times its scale (vpmaddwd with the scale in every 16-bit lane) and the minimums' sum against
    /// the packed sums of 32; the eight rows' sums added across lanes, then [`k4`]'s float steps.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn one_k4<const FIVE: bool>(rows: [&[u8]; ROWS], input: &PackedRows) -> __m256 {
        let (bytes, qs) = if FIVE { (176, 48) } else { (144, 16) };
        let (a, da, block_sums) = input.row(0);
        let low = _mm256_set1_epi8(0x0F);
        let mut y = _mm256_setzero_ps();
        for b in 0..input.cols() / 256 {
            let blk: [&[u8]; ROWS] = rows8!(|r| &rows[r][b * bytes..(b + 1) * bytes]);
            // SAFETY: `run` is 32 readable bytes; the load needs no alignment.
            let a: [__m256i; 8] = rows8!(|s| unsafe { _mm256_loadu_si256(run(a, 256 * b + 32 * s).as_ptr().cast()) });
            let of32 = &block_sums[PackedRows::SUMS_Q8K * b + 16..PackedRows::SUMS_Q8K * (b + 1)];
            // SAFETY: `of32` is 8 readable i16; the load needs no alignment.
            let of32 = unsafe { _mm_loadu_si128(of32.as_ptr().cast()) };
            let mut mins = [_mm256_setzero_si256(); ROWS];
            let sums = rows8!(|r| {
                let both = scales_and_mins(blk[r]);
                // The scales in both halves, then each one spread over a whole register.
                let scales = _mm256_permute4x64_epi64::<0x44>(both);
                mins[r] = _mm256_zextsi128_si256(_mm_madd_epi16(_mm256_extracti128_si256::<1>(both), of32));
                let qh = if FIVE { load32(blk[r], 16) } else { _mm256_setzero_si256() };
                let mut sum = _mm256_setzero_si256();
                for j in 0..4 {
                    let raw = load32(blk[r], qs + 32 * j);
                    let (mut lo, mut hi) =
                        (_mm256_and_si256(raw, low), _mm256_and_si256(_mm256_srli_epi16::<4>(raw), low));
                    if FIVE {
                        lo = _mm256_or_si256(lo, bit_of_each(qh, 2 * j));
                        hi = _mm256_or_si256(hi, bit_of_each(qh, 2 * j + 1));
                    }
                    for (s, codes) in [(2 * j, lo), (2 * j + 1, hi)] {
                        let spread = _mm256_shuffle_epi8(scales, SCALE_OF[s]);
                        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(codes, a[s]), spread));
                    }
                }
                sum
            });
            let (sum, mins) = (sum_lanes(sums), sum_lanes(mins));
            let mins = _mm256_mul_ps(halves(blk, 2), _mm256_cvtepi32_ps(mins));
            let term = _mm256_fmsub_ps(halves(blk, 0), _mm256_cvtepi32_ps(sum), mins);
            y = _mm256_fmadd_ps(_mm256_set1_ps(da[b]), term, y);
        }
        y
    }

    /// For `vpshufb` on sixteen 16-bit values held twice: 16-bit value s in every 16-bit lane (s < 8).
    const SCALE_OF: [__m256i; 8] = {
        let mut out = [[0u8; 32]; 8];
        let mut s = 0;
        while s < 8 {
            let mut i = 0;
            while i < 32 {
                out[s][i] = (2 * s + i % 2) as u8;
                i += 1;
            }
            s += 1;
        }
        // SAFETY: [u8; 32] and __m256i have the same size, and every bit pattern is a valid __m256i.
        unsafe { std::mem::transmute::<[[u8; 32]; 8], [__m256i; 8]>(out) }
    };

    /// For `vpshufb` on sixteen 8-bit scales: scale 2 m in the low eight bytes and 2 m + 1 in the high
    /// eight (m < 8), each a byte; widened to 16 bits, the factors of a run of 32 Q6_K values.
    const SCALE_PAIR: [__m128i; 8] = {
        let mut out = [[0u8; 16]; 8];
        let mut m = 0;
        while m < 8 {
            let mut i = 0;
            while i < 16 {
                out[m][i] = (2 * m + i / 8) as u8;
                i += 1;
            }
            m += 1;
        }
        // SAFETY: [u8; 16] and __m128i have the same size, and every bit pattern is a valid __m128i.
        unsafe { std::mem::transmute::<[[u8; 16]; 8], [__m128i; 8]>(out) }
    };

    /// One token with eight rows of Q6_K: per row and block, each run of 32 values' sums of q*a times
    /// the scales of its two sub-blocks, less 32 times the scaled packed sums of 16; the eight rows' sums
    /// added across lanes, then [`q6`]'s float step.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn one_q6(rows: [&[u8]; ROWS], input: &PackedRows) -> __m256 {
        let (a, da, block_sums) = input.row(0);
        let (low, two) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(3));
        let mut y = _mm256_setzero_ps();
        for b in 0..input.cols() / 256 {
            let blk: [&[u8]; ROWS] = rows8!(|r| &rows[r][b * 210..(b + 1) * 210]);
            // SAFETY: `run` is 32 readable bytes; the load needs no alignment.
            let a: [__m256i; 8] = rows8!(|c| unsafe { _mm256_loadu_si256(run(a, 256 * b + 32 * c).as_ptr().cast()) });
            let of16 = &block_sums[PackedRows::SUMS_Q8K * b..PackedRows::SUMS_Q8K * b + 16];
            // SAFETY: `of16` is 16 readable i16; the load needs no alignment.
            let of16 = unsafe { _mm256_loadu_si256(of16.as_ptr().cast()) };
            let sums = rows8!(|r| {
                let blk = blk[r];
                let scale_bytes: &[u8; 16] = blk[192..208].try_into().expect("16 scales");
                // SAFETY: `scale_bytes` is 16 readable bytes; the load needs no alignment.
                let scales = unsafe { _mm_loadu_si128(scale_bytes.as_ptr().cast()) };
                let high = |v: __m256i| _mm256_slli_epi16::<4>(_mm256_and_si256(v, two));
                // 32 times the scales against the packed sums of 16, taken off as (q - 32) asks.
                let offset = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scales), of16);
                let mut sum = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32::<5>(offset));
                for h in 0..2 {
                    let (lo, hi, bits) = (load32(blk, 64 * h), load32(blk, 64 * h + 32), load32(blk, 128 + 32 * h));
                    let codes = [
                        _mm256_or_si256(_mm256_and_si256(lo, low), high(bits)),
                        _mm256_or_si256(_mm256_and_si256(hi, low), high(_mm256_srli_epi16::<2>(bits))),
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(lo), low),
                            high(_mm256_srli_epi16::<4>(bits)),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(hi), low),
                            high(_mm256_srli_epi16::<6>(bits)),
                        ),
                    ];
                    for (g, codes) in codes.into_iter().enumerate() {
                        let c = 4 * h + g;
                        let factors = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, SCALE_PAIR[c]));
                        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(codes, a[c]), factors));
                    }
                }
                sum
            });
            let s = _mm256_mul_ps(halves(blk, 208), _mm256_set1_ps(da[b]));
            y = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(sum_lanes(sums)), y);
        }
        y
    }

    /// Eight registers of 32 bytes, as rows of eight 4-byte lanes, transposed: lane r of result k is lane k
    /// of `r[r]`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose(r: [__m256i; 8]) -> [__m256i; 8] {
        let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
        let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
        let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
        let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
        let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
        let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
        let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
        let t7 = _mm256_unpackhi_epi32(r[6], r[7]);
        let u0 = _mm256_unpacklo_epi64(t0, t2);
        let u1 = _mm256_unpackhi_epi64(t0, t2);
        let u2 = _mm256_unpacklo_epi64(t1, t3);
        let u3 = _mm256_unpackhi_epi64(t1, t3);
        let u4 = _mm256_unpacklo_epi64(t4, t6);
        let u5 = _mm256_unpackhi_epi64(t4, t6);
        let u6 = _mm256_unpacklo_epi64(t5, t7);
        let u7 = _mm256_unpackhi_epi64(t5, t7);
        [
            _mm256_permute2x128_si256::<0x20>(u0, u4),
            _mm256_permute2x128_si256::<0x20>(u1, u5),
            _mm256_permute2x128_si256::<0x20>(u2, u6),
            _mm256_permute2x128_si256::<0x20>(u3, u7),
            _mm256_permute2x128_si256::<0x31>(u0, u4),
            _mm256_permute2x128_si256::<0x31>(u1, u5),
            _mm256_permute2x128_si256::<0x31>(u2, u6),
            _mm256_permute2x128_si256::<0x31>(u3, u7),
        ]
    }

    /// 32 bytes of `b` from `at`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn load32(b: &[u8], at: usize) -> __m256i {
        let bytes: &[u8; 32] = b[at..at + 32].try_into().expect("32 bytes");
        // SAFETY: `bytes` is 32 readable bytes; the load needs no alignment.
        unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) }
    }

    /// The 16 bytes of `b` from `at` as 32 four-bit codes: the low nibbles, then the high ones.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn nibbles(b: &[u8], at: usize) -> __m256i {
        let bytes: &[u8; 16] = b[at..at + 16].try_into().expect("16 bytes");
        // SAFETY: `bytes` is 16 readable bytes; the load needs no alignment.
        let raw = unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) };
        let low = _mm_set1_epi8(0x0F);
        _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(raw), low), _mm_and_si128(raw, low))
    }

    /// Byte j is 16 when bit j of `bits` is set, else 0.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn fifth_bits(bits: u32) -> __m256i {
        let spread = _mm256_shuffle_epi8(
            _mm256_set1_epi32(bits as i32),
            _mm256_setr_epi8(
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
            ),
        );
        let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
        _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(spread, bit), bit), _mm256_set1_epi8(16))
    }

    /// Byte j is 16 when bit `s` of byte j of `qh` is set, else 0.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn bit_of_each(qh: __m256i, s: usize) -> __m256i {
        let bit = _mm256_set1_epi8((1u8 << s) as i8);
        _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bit), bit), _mm256_set1_epi8(16))
    }

    /// Eight values, a row per lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn lanes_ps(v: [f32; ROWS]) -> __m256 {
        // SAFETY: `v` is 8 readable f32; the load needs no alignment.
        unsafe { _mm256_loadu_ps(v.as_ptr()) }
    }

    /// Eight 32-bit values, a row per lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn lanes(v: [i32; ROWS]) -> __m256i {
        // SAFETY: `v` is 32 readable bytes; the load needs no alignment.
        unsafe { _mm256_loadu_si256(v.as_ptr().cast()) }
    }

    impl Group {
        /// Decodes eight weight rows of `dtype` (whole blocks, all of one length).
        #[target_feature(enable = "avx2")]
        fn decode(&mut self, dtype: DTypeId, rows: [&[u8]; ROWS]) {
            self.codes.clear();
            self.d.clear();
            self.dmin.clear();
            self.sc.clear();
            self.pairs.clear();
            let bytes = block_bytes(dtype);
            for b in 0..rows[0].len() / bytes {
                let blk: [&[u8]; ROWS] = rows8!(|r| &rows[r][b * bytes..(b + 1) * bytes]);
                match dtype {
                    DTypeId::GgmlQ4_0 | DTypeId::GgmlQ5_0 | DTypeId::GgmlQ8_0 => {
                        let codes = rows8!(|r| match dtype {
                            DTypeId::GgmlQ4_0 => nibbles(blk[r], 2),
                            DTypeId::GgmlQ5_0 =>
                                _mm256_or_si256(nibbles(blk[r], 6), fifth_bits(super::u32_at(blk[r], 2))),
                            _ => load32(blk[r], 2),
                        });
                        self.codes.extend(transpose(codes));
                        self.d.push(lanes_ps(rows8!(|r| f16_at(blk[r], 0))));
                    }
                    DTypeId::GgmlQ4_1 | DTypeId::GgmlQ5_1 => {
                        let codes = rows8!(|r| match dtype {
                            DTypeId::GgmlQ4_1 => nibbles(blk[r], 4),
                            _ => _mm256_or_si256(nibbles(blk[r], 8), fifth_bits(super::u32_at(blk[r], 4))),
                        });
                        self.codes.extend(transpose(codes));
                        self.d.push(lanes_ps(rows8!(|r| f16_at(blk[r], 0))));
                        self.dmin.push(lanes_ps(rows8!(|r| f16_at(blk[r], 2))));
                    }
                    DTypeId::GgmlIq4Nl => {
                        let (table, at, _) = table_format::<false>();
                        self.codes.extend(transpose(rows8!(|r| table_values(table, nibbles(blk[r], at)))));
                        self.d.push(lanes_ps(rows8!(|r| f16_at(blk[r], 0))));
                    }
                    DTypeId::GgmlMxfp4 => {
                        let (table, at, _) = table_format::<true>();
                        self.codes.extend(transpose(rows8!(|r| table_values(table, nibbles(blk[r], at)))));
                        self.d.push(lanes_ps(rows8!(|r| crate::quant::small::e8m0_half(blk[r][0]))));
                    }
                    DTypeId::GgmlQ2_0 => {
                        // Two runs of 32 values, each with the block's scale.
                        for half in 0..2 {
                            self.codes.extend(transpose(rows8!(|r| q2_codes(blk[r], 2 + 8 * half))));
                            self.d.push(lanes_ps(rows8!(|r| f16_at(blk[r], 0))));
                        }
                    }
                    DTypeId::GgmlNvfp4 => {
                        use crate::generated::ggml_tables::KVALUES_FP4;
                        // Two runs of 32 values, each with the scales of its two sub-blocks.
                        for half in 0..2 {
                            self.codes
                                .extend(transpose(rows8!(|r| table_values(&KVALUES_FP4, nvfp4_codes(blk[r], half)))));
                            self.d.push(nvfp4_scales(blk, 2 * half));
                            self.d.push(nvfp4_scales(blk, 2 * half + 1));
                        }
                    }
                    DTypeId::GgmlQ4K | DTypeId::GgmlQ5K => {
                        let five = dtype == DTypeId::GgmlQ5K;
                        let qs = if five { 48 } else { 16 };
                        // runs[s][r]: sub-block s of row r.
                        let mut runs = [[_mm256_setzero_si256(); ROWS]; 8];
                        for (r, b) in blk.iter().enumerate() {
                            let qh = if five { load32(b, 16) } else { _mm256_setzero_si256() };
                            for j in 0..4 {
                                let raw = load32(b, qs + 32 * j);
                                let low = _mm256_set1_epi8(0x0F);
                                let (mut lo, mut hi) =
                                    (_mm256_and_si256(raw, low), _mm256_and_si256(_mm256_srli_epi16::<4>(raw), low));
                                if five {
                                    lo = _mm256_or_si256(lo, bit_of_each(qh, 2 * j));
                                    hi = _mm256_or_si256(hi, bit_of_each(qh, 2 * j + 1));
                                }
                                (runs[2 * j][r], runs[2 * j + 1][r]) = (lo, hi);
                            }
                        }
                        for run in runs {
                            self.codes.extend(transpose(run));
                        }
                        self.d.push(lanes_ps(rows8!(|r| f16_at(blk[r], 0))));
                        self.dmin.push(lanes_ps(rows8!(|r| f16_at(blk[r], 2))));
                        let scales: [[(u8, u8); 8]; ROWS] = rows8!(|r| rows8!(|s| scale_min_k4(s, &blk[r][4..16])));
                        // `s` picks the same sub-block from every row's scales, inside `rows8!`.
                        #[allow(clippy::needless_range_loop)]
                        for s in 0..8 {
                            self.sc.push(lanes(rows8!(|r| pair(i16::from(scales[r][s].0), i16::from(scales[r][s].0)))));
                        }
                        for p in 0..4 {
                            let (lo, hi) = (2 * p, 2 * p + 1);
                            self.pairs
                                .push(lanes(rows8!(|r| pair(i16::from(scales[r][lo].1), i16::from(scales[r][hi].1)))));
                        }
                    }
                    DTypeId::GgmlQ6K => {
                        let mut runs = [[_mm256_setzero_si256(); ROWS]; 8];
                        let low = _mm256_set1_epi8(0x0F);
                        let two = _mm256_set1_epi8(3);
                        for (r, b) in blk.iter().enumerate() {
                            for h in 0..2 {
                                let (lo, hi, bits) =
                                    (load32(b, 64 * h), load32(b, 64 * h + 32), load32(b, 128 + 32 * h));
                                let high = |v: __m256i| _mm256_slli_epi16::<4>(_mm256_and_si256(v, two));
                                runs[4 * h][r] = _mm256_or_si256(_mm256_and_si256(lo, low), high(bits));
                                runs[4 * h + 1][r] =
                                    _mm256_or_si256(_mm256_and_si256(hi, low), high(_mm256_srli_epi16::<2>(bits)));
                                runs[4 * h + 2][r] = _mm256_or_si256(
                                    _mm256_and_si256(_mm256_srli_epi16::<4>(lo), low),
                                    high(_mm256_srli_epi16::<4>(bits)),
                                );
                                runs[4 * h + 3][r] = _mm256_or_si256(
                                    _mm256_and_si256(_mm256_srli_epi16::<4>(hi), low),
                                    high(_mm256_srli_epi16::<6>(bits)),
                                );
                            }
                        }
                        for run in runs {
                            self.codes.extend(transpose(run));
                        }
                        self.d.push(lanes_ps(rows8!(|r| f16_at(blk[r], 208))));
                        let mut sc = [[0i16; 16]; ROWS];
                        for (r, sc) in sc.iter_mut().enumerate() {
                            for (s, v) in sc.iter_mut().enumerate() {
                                *v = i16::from(blk[r][192 + s] as i8);
                            }
                        }
                        // `s` picks the same sub-block from every row's scales, inside `rows8!`.
                        #[allow(clippy::needless_range_loop)]
                        for s in 0..16 {
                            self.sc.push(lanes(rows8!(|r| pair(sc[r][s], sc[r][s]))));
                        }
                        for p in 0..8 {
                            self.pairs.push(lanes(rows8!(|r| pair(sc[r][2 * p], sc[r][2 * p + 1]))));
                        }
                    }
                    _ => {
                        // The formats of `quant::codes`: each row's block by its plain decoder, its values made
                        // unsigned codes by the format's offset, then laid out as Q6_K's are.
                        let offset = match prompt_layout(dtype).expect("a format laid out for several tokens") {
                            Layout::Mins | Layout::Signed => 0u8,
                            Layout::Offset32 => 32,
                            Layout::Offset64 => 64,
                        };
                        let mut codes = [[0u8; 256]; ROWS];
                        let (mut d, mut dmin) = ([0.0f32; ROWS], [0.0f32; ROWS]);
                        // The sub-blocks' scales, and what the second sum of a block multiplies: the scales again
                        // (for the offset), or Q2_K's minimums.
                        let (mut sc, mut second) = ([[0i16; 16]; ROWS], [[0i16; 16]; ROWS]);
                        for r in 0..ROWS {
                            let (scales, values) = if dtype == DTypeId::GgmlQ2K {
                                let (block_d, block_dmin, scales, mins, q) = crate::quant::codes::q2_block(blk[r]);
                                (d[r], dmin[r]) = (block_d, block_dmin);
                                for s in 0..16 {
                                    second[r][s] = mins[s] as i16;
                                }
                                (scales, q)
                            } else {
                                let (block_d, scales, w) = crate::quant::codes::signed16(dtype, blk[r]);
                                d[r] = block_d;
                                for s in 0..16 {
                                    second[r][s] = scales[s] as i16;
                                }
                                (scales, w)
                            };
                            for s in 0..16 {
                                sc[r][s] = scales[s] as i16;
                            }
                            for (code, &w) in codes[r].iter_mut().zip(&values) {
                                *code = (w as u8).wrapping_add(offset);
                            }
                        }
                        for c in 0..8 {
                            self.codes.extend(transpose(rows8!(|r| load32(&codes[r], 32 * c))));
                        }
                        self.d.push(lanes_ps(d));
                        if dtype == DTypeId::GgmlQ2K {
                            self.dmin.push(lanes_ps(dmin));
                        }
                        // `s` picks the same sub-block from every row's scales, inside `rows8!`.
                        #[allow(clippy::needless_range_loop)]
                        for s in 0..16 {
                            self.sc.push(lanes(rows8!(|r| pair(sc[r][s], sc[r][s]))));
                        }
                        for p in 0..8 {
                            self.pairs.push(lanes(rows8!(|r| pair(second[r][2 * p], second[r][2 * p + 1]))));
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic generator, so that failures reproduce.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }

        /// Uniform in [-1, 1).
        fn float(&mut self) -> f32 {
            self.next() as f32 / (1u64 << 30) as f32 - 1.0
        }
    }

    /// `rows` random rows of `cols` values of `dtype`: random bytes with finite, modest block scales.
    fn random_rows(dtype: DTypeId, rows: usize, cols: usize, rng: &mut Lcg) -> Vec<u8> {
        let blocks = rows * cols / block_values(dtype);
        let mut bytes: Vec<u8> = (0..blocks * block_bytes(dtype)).map(|_| rng.next() as u8).collect();
        let half = |v: f32| crate::dtype::f32_to_f16_bits(v).to_le_bytes();
        for blk in bytes.chunks_exact_mut(block_bytes(dtype)) {
            if dtype == DTypeId::GgmlMxfp4 {
                // The E8M0 scale byte: 2^(e - 128), near 2^-8 here.
                blk[0] = 116 + (rng.next() % 8) as u8;
                continue;
            }
            if dtype == DTypeId::GgmlNvfp4 {
                // The four UE4M3 scale bytes: any byte. Each is a finite scale of at most 240, so the random bytes
                // already meet the subnormal codes, the two that give 0 (0 and 0x7F) and the top bit the format
                // ignores, which the vector kernels handle apart.
                continue;
            }
            if dtype == DTypeId::GgmlIq1M {
                // d is the top four bits of the four scale words (bytes 48..56): its exponent from the top two
                // bits of byte 53 and the high nibble of byte 55; 0b01110, a half and up.
                blk[53] = (blk[53] & 0x3F) | 0x80;
                blk[55] = (blk[55] & 0x0F) | 0x30;
                continue;
            }
            let at: &[usize] = match dtype {
                DTypeId::GgmlQ4K | DTypeId::GgmlQ5K | DTypeId::GgmlQ4_1 | DTypeId::GgmlQ5_1 => &[0, 2],
                DTypeId::GgmlQ6K => &[208],
                DTypeId::GgmlQ3K => &[108],
                DTypeId::GgmlQ2K => &[80, 82],
                DTypeId::GgmlTq1_0 => &[52],
                DTypeId::GgmlTq2_0 => &[64],
                _ => &[0],
            };
            for &o in at {
                blk[o..o + 2].copy_from_slice(&half(rng.float() * 0.1));
            }
        }
        bytes
    }

    const FORMATS: [DTypeId; 24] = [
        DTypeId::GgmlQ4_0,
        DTypeId::GgmlQ5_0,
        DTypeId::GgmlQ4_1,
        DTypeId::GgmlQ5_1,
        DTypeId::GgmlQ8_0,
        DTypeId::GgmlQ4K,
        DTypeId::GgmlQ5K,
        DTypeId::GgmlQ6K,
        DTypeId::GgmlMxfp4,
        DTypeId::GgmlNvfp4,
        DTypeId::GgmlQ3K,
        DTypeId::GgmlIq4Nl,
        DTypeId::GgmlIq4Xs,
        DTypeId::GgmlQ2K,
        DTypeId::GgmlIq2Xxs,
        DTypeId::GgmlIq2Xs,
        DTypeId::GgmlIq2S,
        DTypeId::GgmlIq3Xxs,
        DTypeId::GgmlIq3S,
        DTypeId::GgmlIq1S,
        DTypeId::GgmlIq1M,
        DTypeId::GgmlTq1_0,
        DTypeId::GgmlTq2_0,
        DTypeId::GgmlQ2_0,
    ];

    /// The integer decoders give back the reference dequantiser's values (`quant`), bit for bit, computed
    /// as the reference computes them: so the bit layouts here are the formats' own.
    #[test]
    fn the_integer_decoders_read_the_reference_values() {
        let mut rng = Lcg(7);
        for dtype in FORMATS {
            let cols = block_values(dtype);
            let bytes = random_rows(dtype, 1, cols, &mut rng);
            let mut want = Vec::new();
            crate::quant::dequantize_into(dtype, &bytes, &mut want).unwrap();
            let got: Vec<f32> = match dtype {
                DTypeId::GgmlQ4_0 | DTypeId::GgmlQ5_0 | DTypeId::GgmlQ8_0 | DTypeId::GgmlMxfp4 | DTypeId::GgmlIq4Nl => {
                    let (d, w) = legacy_block(dtype, &bytes);
                    w.iter().map(|&w| w as f32 * d).collect()
                }
                DTypeId::GgmlNvfp4 => {
                    let (d, w) = crate::quant::codes::nvfp4_block(&bytes);
                    (0..64).map(|i| f32::from(w[i]) * d[i / 16]).collect()
                }
                DTypeId::GgmlQ2_0 => {
                    q2_0_halves(&bytes).iter().flat_map(|(d, w)| w.iter().map(move |&w| w as f32 * d)).collect()
                }
                DTypeId::GgmlQ4_1 | DTypeId::GgmlQ5_1 => {
                    let (d, m, q) = min_block(dtype, &bytes);
                    q.iter().map(|&q| q as f32 * d + m).collect()
                }
                DTypeId::GgmlQ4K | DTypeId::GgmlQ5K => {
                    let (d, dmin, sc, m, q) = k4_block(dtype, &bytes);
                    (0..256).map(|i| d * sc[i / 32] as f32 * q[i] as f32 - dmin * m[i / 32] as f32).collect()
                }
                DTypeId::GgmlQ2K => {
                    let (d, dmin, sc, m, q) = q2_block(&bytes);
                    (0..256).map(|i| d * sc[i / 16] as f32 * q[i] as f32 - dmin * m[i / 16] as f32).collect()
                }
                DTypeId::GgmlQ3K
                | DTypeId::GgmlIq4Xs
                | DTypeId::GgmlIq2Xxs
                | DTypeId::GgmlIq2Xs
                | DTypeId::GgmlIq2S
                | DTypeId::GgmlIq3Xxs
                | DTypeId::GgmlIq3S
                | DTypeId::GgmlIq1S
                | DTypeId::GgmlIq1M
                | DTypeId::GgmlTq1_0
                | DTypeId::GgmlTq2_0 => {
                    let (d, sc, w) = signed16_decoder(dtype).unwrap()(&bytes);
                    (0..256).map(|i| d * sc[i / 16] as f32 * w[i] as f32).collect()
                }
                _ => {
                    let (d, sc, q) = q6_block(&bytes);
                    (0..256).map(|i| d * sc[i / 16] as f32 * (q[i] - 32) as f32).collect()
                }
            };
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&want), "{dtype:?}");
        }
    }

    /// The products against their definition in float64: the dequantised weights times the
    /// values the packed activations stand for. Only the float32 roundings separate the two.
    #[test]
    fn products_are_the_packed_product() {
        let mut rng = Lcg(11);
        for dtype in FORMATS {
            let packing = kernel_packing(dtype).unwrap();
            let (rows, cols, n) = (11, 2 * packing.block().max(256), 5);
            let bytes = random_rows(dtype, rows, cols, &mut rng);
            let x: Vec<f32> = (0..n * cols).map(|_| rng.float()).collect();
            let input = PackedRows::pack(&x, n, cols, packing);
            let mut out = vec![0.0f32; rows * n];
            products(dtype, &bytes, bytes.len() / rows, &input, &mut out);
            let mut w = Vec::new();
            crate::quant::dequantize_into(dtype, &bytes, &mut w).unwrap();
            let a = input.values();
            let largest = (0..rows * n)
                .map(|i| {
                    let (r, t) = (i / n, i % n);
                    (0..cols).map(|c| f64::from(w[r * cols + c]) * f64::from(a[t * cols + c])).sum::<f64>().abs()
                })
                .fold(0.0f64, f64::max);
            // Q4_1 and Q5_1: the minimum's term multiplies the packed block's sum `s`, which Q8_1 holds in f16, not
            // the sum of the values the packed block stands for.
            let with_min = |r: usize, t: usize| -> f64 {
                let row = &bytes[r * (bytes.len() / rows)..(r + 1) * (bytes.len() / rows)];
                let (qa, da, _) = input.row(t);
                let sa = input.q8_1_sums(t);
                row.chunks_exact(block_bytes(dtype))
                    .enumerate()
                    .map(|(b, blk)| {
                        let (dw, mw, q) = min_block(dtype, blk);
                        let i: i64 =
                            q.iter().zip(&qa[32 * b..32 * b + 32]).map(|(&q, &a)| i64::from(q) * i64::from(a)).sum();
                        f64::from(dw) * f64::from(da[b]) * i as f64 + f64::from(mw) * f64::from(sa[b])
                    })
                    .sum()
            };
            let minimums = matches!(dtype, DTypeId::GgmlQ4_1 | DTypeId::GgmlQ5_1);
            for r in 0..rows {
                for t in 0..n {
                    let want: f64 = if minimums {
                        with_min(r, t)
                    } else {
                        (0..cols).map(|c| f64::from(w[r * cols + c]) * f64::from(a[t * cols + c])).sum()
                    };
                    let got = f64::from(out[r * n + t]);
                    assert!((got - want).abs() <= 1e-6 * largest, "{dtype:?} row {r} token {t}: {got} against {want}");
                }
            }
        }
    }

    /// Every implementation gives the reference's bits, for any number of rows (not only whole groups of
    /// eight) and tokens (not only whole groups of four), and a token's products do not depend on the
    /// tokens beside it.
    /// Both of AArch64's variants, the one with the dot-product instruction and the one without, whichever this
    /// CPU would choose: each the reference, bit for bit.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn both_neon_variants_are_the_reference() {
        let mut rng = Lcg(11);
        // Several tokens (each row decoded once) and one (decoded in registers); then more rows, tokens and values
        // than the matrix kernel takes together (`arm::tiles`), none of them a whole number of its fours.
        let shapes = [(7, 5, 2 * 256), (7, 1, 2 * 256), (67, 35, 9 * 256), (6, 2, 5 * 256), (5, 3, 256)];
        for (dtype, (rows, n, cols)) in
            FORMATS.into_iter().filter(|&d| arm::covers(d)).flat_map(|d| shapes.map(|shape| (d, shape)))
        {
            let packing = kernel_packing(dtype).unwrap();
            let bytes = random_rows(dtype, rows, cols, &mut rng);
            let row_bytes = bytes.len() / rows;
            let x: Vec<f32> = (0..n * cols).map(|i| rng.float() * if i % 7 == 0 { 30.0 } else { 1.0 }).collect();
            let input = PackedRows::pack(&x, n, cols, packing);
            let want: Vec<u32> = bytes
                .chunks_exact(row_bytes)
                .flat_map(|row| (0..n).map(|t| product_reference(dtype, row, &input, t).to_bits()).collect::<Vec<_>>())
                .collect();
            let bits = |out: &[f32]| out.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let mut out = vec![0.0f32; rows * n];
            // SAFETY: every AArch64 CPU these tests run on has NEON.
            unsafe { arm::products_neon(dtype, &bytes, row_bytes, &input, &mut out) };
            assert_eq!(bits(&out), want, "{dtype:?}, {n} tokens, without the dot-product instruction");
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                out.fill(0.0);
                // SAFETY: the CPU has the dot-product instructions (just checked).
                unsafe { arm::products_dotprod(dtype, &bytes, row_bytes, &input, &mut out) };
                assert_eq!(bits(&out), want, "{dtype:?}, {n} tokens, with the dot-product instruction");
            }
            // The matrix kernel does not take Q4_1 and Q5_1 (`arm::products` sends them the dot-product way).
            let minimums = matches!(dtype, DTypeId::GgmlQ4_1 | DTypeId::GgmlQ5_1);
            if std::arch::is_aarch64_feature_detected!("i8mm") && !minimums {
                out.fill(0.0);
                // SAFETY: the CPU has the matrix instructions (just checked).
                unsafe { arm::tiles::products(dtype, &bytes, row_bytes, &input, &mut out) };
                assert_eq!(bits(&out), want, "{dtype:?}, {n} tokens, with the matrix instruction");
            }
        }
    }

    #[test]
    fn products_are_the_reference_bit_for_bit() {
        let mut rng = Lcg(3);
        for dtype in FORMATS {
            let packing = kernel_packing(dtype).unwrap();
            let cols = 3 * 256;
            for (rows, n) in [(1, 1), (8, 4), (13, 7), (17, 1), (5, 9)] {
                let bytes = random_rows(dtype, rows, cols, &mut rng);
                let row_bytes = bytes.len() / rows;
                // Large and small activations, so that the packed values use their whole range.
                let x: Vec<f32> = (0..n * cols).map(|i| rng.float() * if i % 7 == 0 { 30.0 } else { 1.0 }).collect();
                let input = PackedRows::pack(&x, n, cols, packing);
                let mut out = vec![0.0f32; rows * n];
                products(dtype, &bytes, row_bytes, &input, &mut out);
                for (r, row) in bytes.chunks_exact(row_bytes).enumerate() {
                    for t in 0..n {
                        let want = product_reference(dtype, row, &input, t);
                        assert_eq!(out[r * n + t].to_bits(), want.to_bits(), "{dtype:?} {rows}x{n}: row {r} token {t}");
                    }
                }
                // One token alone.
                let last = PackedRows::pack(&x[(n - 1) * cols..], 1, cols, packing);
                let mut alone = vec![0.0f32; rows];
                products(dtype, &bytes, row_bytes, &last, &mut alone);
                for r in 0..rows {
                    assert_eq!(alone[r].to_bits(), out[r * n + n - 1].to_bits(), "{dtype:?}: token alone, row {r}");
                }
            }
        }
    }
}
