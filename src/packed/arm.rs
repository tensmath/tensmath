//! The fast mode's products with NEON (AArch64), for the formats model files are mostly made of: Q4_0, Q5_0, Q8_0,
//! Q4_1, Q5_1, Q4_K, Q5_K and Q6_K, and the two that look 4-bit codes up in a table, IQ4_NL and MXFP4. The other
//! formats go through `super::signed`. Q4_1 and Q5_1 take the dot-product way for several tokens too (`tiles` does
//! not take them).
//!
//! The definition (`super`'s header) says which sums are integers: within a block, `sum w*a` over a sub-block is exact
//! in any order, so it is taken sixteen products at a time; the few float32 steps of a block (`fma(dw * da, I, y)`
//! and the K formats' two) are the reference's own expressions, in its order. So these are the bits of
//! [`super::product_reference`], which `super`'s tests demand on the machine they run on.
//!
//! A weight row is decoded once into signed bytes (the value the definition multiplies: `q - 8`, `q - 16`, `q`, the
//! K formats' codes, Q6_K's `q - 32`) and its blocks' scales, and then read by every token: a prompt decodes each
//! row once, a reply once a token.

use std::arch::aarch64::*;

pub(super) mod tiles;

use super::{PackedRows, block_bytes, f16_at, scale_min_k4};
use crate::dtype::DTypeId;
use crate::quant::u32_at;

/// Whether [`products`] computes `dtype`.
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

/// Whether [`prompt_products`] computes `dtype`: the formats `quant::codes` decodes to Q6_K's shape (16 integer
/// scales and 256 signed values a block), which the tiles of the 8-bit matrix instruction take as they take Q6_K,
/// and Q2_K, which has minimums as well.
pub(super) fn prompt_covers(dtype: DTypeId) -> bool {
    dtype == DTypeId::GgmlQ2K || crate::quant::codes::signed16_decoder(dtype).is_some()
}

/// [`super::products`] of several tokens for the formats [`prompt_covers`] names. The caller has checked the sizes.
///
/// # Safety
///
/// The CPU must support NEON and the 8-bit matrix instructions (`i8mm`).
pub(super) unsafe fn prompt_products(
    dtype: DTypeId,
    bytes: &[u8],
    row_bytes: usize,
    input: &PackedRows,
    out: &mut [f32],
) {
    // SAFETY: the caller's promise.
    unsafe { tiles::products(dtype, bytes, row_bytes, input, out) }
}

/// The float scale of a block of a 32-value format: MXFP4's `e8m0_half` of its first byte, the others' f16.
#[inline]
pub(super) fn legacy_scale(dtype: DTypeId, blk: &[u8]) -> f32 {
    if dtype == DTypeId::GgmlMxfp4 { crate::quant::small::e8m0_half(blk[0]) } else { f16_at(blk, 0) }
}

/// The entries of a table of 16 signed bytes for 16 four-bit codes.
#[inline]
#[target_feature(enable = "neon")]
fn table_values(table: &[i8; 16], codes: uint8x16_t) -> int8x16_t {
    // SAFETY: `table` is 16 readable bytes; the load needs no alignment.
    vqtbl1q_s8(unsafe { vld1q_s8(table.as_ptr()) }, codes)
}

/// The 32 values of a block of IQ4_NL or MXFP4, looked up from its 16 code bytes: the low nibbles' (values 0..16)
/// and the high nibbles' (16..32).
#[inline]
#[target_feature(enable = "neon")]
fn table_codes(dtype: DTypeId, blk: &[u8]) -> (int8x16_t, int8x16_t) {
    use crate::generated::ggml_tables::{KVALUES_FP4, KVALUES_IQ4NL};
    let (table, at) = if dtype == DTypeId::GgmlMxfp4 { (&KVALUES_FP4, 1) } else { (&KVALUES_IQ4NL, 2) };
    let (low, high) = nibbles(load16(blk, at));
    (table_values(table, low), table_values(table, high))
}

/// [`super::products`] for the formats [`covers`] names: several tokens with the 8-bit matrix instruction where
/// the CPU has it ([`tiles`]), otherwise and for one token with the dot-product instruction, or with neither. The
/// caller has checked the sizes.
///
/// # Safety
///
/// The CPU must support NEON.
pub(super) unsafe fn products(dtype: DTypeId, bytes: &[u8], row_bytes: usize, input: &PackedRows, out: &mut [f32]) {
    let minimums = matches!(dtype, DTypeId::GgmlQ4_1 | DTypeId::GgmlQ5_1);
    if input.n() > 1 && !minimums && std::arch::is_aarch64_feature_detected!("i8mm") {
        // SAFETY: the CPU has NEON (the caller's promise) and the matrix instructions (just checked).
        unsafe { tiles::products(dtype, bytes, row_bytes, input, out) }
    } else if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: the CPU has NEON (the caller's promise) and the dot-product instructions (just checked).
        unsafe { products_dotprod(dtype, bytes, row_bytes, input, out) }
    } else {
        // SAFETY: the CPU has NEON (the caller's promise).
        unsafe { products_neon(dtype, bytes, row_bytes, input, out) }
    }
}

/// Defines `$products` with the instructions of `$features`, summing sixteen integer products with `$dot16`: the
/// same code for the two ways a CPU multiplies sixteen bytes.
macro_rules! define_products {
    ($products:ident, $one:ident, $features:literal, $dot16:ident, $mul16:ident) => {
        /// One token's products with the formats decoded in registers and multiplied at once (no row of codes is
        /// stored and read back, which took half of a generated token's time): Q4_0, Q8_0, Q4_K and Q6_K. False,
        /// with nothing written, for the others.
        #[target_feature(enable = $features)]
        fn $one(dtype: DTypeId, bytes: &[u8], row_bytes: usize, input: &PackedRows, out: &mut [f32]) -> bool {
            let (a, da, sums) = input.row(0);
            let unit = block_bytes(dtype);
            // The 16 packed values at `a[at..]`.
            let packed = |at: usize| {
                let v: &[i8; 16] = (&a[at..at + 16]).try_into().expect("16 values");
                // SAFETY: `v` is 16 readable bytes; the load needs no alignment.
                unsafe { vld1q_s8(v.as_ptr()) }
            };
            let signed = vreinterpretq_s8_u8;
            let zero = vdupq_n_s32(0);
            match dtype {
                DTypeId::GgmlQ4_0 | DTypeId::GgmlQ8_0 | DTypeId::GgmlIq4Nl | DTypeId::GgmlMxfp4 => {
                    let eight = vdupq_n_s8(8);
                    for (row, y_out) in bytes.chunks_exact(row_bytes).zip(out) {
                        let mut y = 0.0f32;
                        for (b, blk) in row.chunks_exact(unit).enumerate() {
                            let (first, last) = match dtype {
                                DTypeId::GgmlQ8_0 => (signed(load16(blk, 2)), signed(load16(blk, 18))),
                                DTypeId::GgmlQ4_0 => {
                                    let (low, high) = nibbles(load16(blk, 2));
                                    (vsubq_s8(signed(low), eight), vsubq_s8(signed(high), eight))
                                }
                                _ => table_codes(dtype, blk),
                            };
                            let i = $mul16($mul16(zero, first, packed(32 * b)), last, packed(32 * b + 16));
                            y = (legacy_scale(dtype, blk) * da[b]).mul_add(vaddvq_s32(i) as f32, y);
                        }
                        *y_out = y;
                    }
                }
                DTypeId::GgmlNvfp4 => {
                    use crate::generated::ggml_tables::KVALUES_FP4;
                    let scales = crate::quant::small::ue4m3_half_table();
                    for (row, y_out) in bytes.chunks_exact(row_bytes).zip(out) {
                        let mut y = 0.0f32;
                        for (b, blk) in row.chunks_exact(unit).enumerate() {
                            for s in 0..4 {
                                // Sub-block s: its eight bytes' low nibbles are values 0..8, the high ones 8..16.
                                let eight: &[u8; 8] = blk[4 + 8 * s..12 + 8 * s].try_into().expect("8 bytes");
                                // SAFETY: `eight` is 8 readable bytes; the load needs no alignment.
                                let x = unsafe { vld1_u8(eight.as_ptr()) };
                                let codes = vcombine_u8(vand_u8(x, vdup_n_u8(0x0F)), vshr_n_u8::<4>(x));
                                let w = table_values(&KVALUES_FP4, codes);
                                let i = $mul16(zero, w, packed(64 * b + 16 * s));
                                let dw = scales[usize::from(blk[s])];
                                y = (dw * da[2 * b + s / 2]).mul_add(vaddvq_s32(i) as f32, y);
                            }
                        }
                        *y_out = y;
                    }
                }
                DTypeId::GgmlQ4K => {
                    for (row, y_out) in bytes.chunks_exact(row_bytes).zip(out) {
                        let mut y = 0.0f32;
                        for (b, blk) in row.chunks_exact(unit).enumerate() {
                            let (d, dmin) = (f16_at(blk, 0), f16_at(blk, 2));
                            let sums32 = &sums[PackedRows::SUMS_Q8K * b + 16..PackedRows::SUMS_Q8K * b + 24];
                            let (mut i, mut mins) = (zero, 0i32);
                            for j in 0..4 {
                                let (s1, m1) = scale_min_k4(2 * j, &blk[4..16]);
                                let (s2, m2) = scale_min_k4(2 * j + 1, &blk[4..16]);
                                // Bytes 32 j ..: their low nibbles are sub-block 2 j, their high nibbles 2 j + 1.
                                let (low_a, high_a) = nibbles(load16(blk, 16 + 32 * j));
                                let (low_b, high_b) = nibbles(load16(blk, 32 + 32 * j));
                                let at = 256 * b + 64 * j;
                                let first =
                                    $mul16($mul16(zero, signed(low_a), packed(at)), signed(low_b), packed(at + 16));
                                let second = $mul16(
                                    $mul16(zero, signed(high_a), packed(at + 32)),
                                    signed(high_b),
                                    packed(at + 48),
                                );
                                i = vmlaq_n_s32(vmlaq_n_s32(i, first, i32::from(s1)), second, i32::from(s2));
                                mins += i32::from(m1) * i32::from(sums32[2 * j])
                                    + i32::from(m2) * i32::from(sums32[2 * j + 1]);
                            }
                            y = da[b].mul_add(d.mul_add(vaddvq_s32(i) as f32, -(dmin * mins as f32)), y);
                        }
                        *y_out = y;
                    }
                }
                DTypeId::GgmlQ6K => {
                    let (top, thirty_two) = (vdupq_n_u8(0x30), vdupq_n_s8(32));
                    for (row, y_out) in bytes.chunks_exact(row_bytes).zip(out) {
                        let mut y = 0.0f32;
                        for (b, blk) in row.chunks_exact(unit).enumerate() {
                            let mut i = zero;
                            for h in 0..2 {
                                for half in 0..2 {
                                    let lo = nibbles(load16(blk, 64 * h + 16 * half));
                                    let hi = nibbles(load16(blk, 64 * h + 32 + 16 * half));
                                    let bits = load16(blk, 128 + 32 * h + 16 * half);
                                    // The four groups of 16 values these bytes hold (`q6_codes`), each with the
                                    // scale of its 16 values.
                                    let groups = [
                                        (lo.0, vshlq_n_u8::<4>(bits)),
                                        (hi.0, vshlq_n_u8::<2>(bits)),
                                        (lo.1, bits),
                                        (hi.1, vshrq_n_u8::<2>(bits)),
                                    ];
                                    for (g, (n4, pair)) in groups.into_iter().enumerate() {
                                        let code = vsubq_s8(signed(vorrq_u8(n4, vandq_u8(pair, top))), thirty_two);
                                        let at = 128 * h + 16 * half + 32 * g;
                                        let dot = $mul16(zero, code, packed(256 * b + at));
                                        i = vmlaq_n_s32(i, dot, i32::from(blk[192 + at / 16] as i8));
                                    }
                                }
                            }
                            y = (f16_at(blk, 208) * da[b]).mul_add(vaddvq_s32(i) as f32, y);
                        }
                        *y_out = y;
                    }
                }
                DTypeId::GgmlQ2_0 => {
                    for (row, y_out) in bytes.chunks_exact(row_bytes).zip(out) {
                        let mut y = 0.0f32;
                        for (b, blk) in row.chunks_exact(unit).enumerate() {
                            let (dw, w) = (f16_at(blk, 0), q2_0_values(blk));
                            for h in 0..2 {
                                let at = 64 * b + 32 * h;
                                let i = $mul16($mul16(zero, w[2 * h], packed(at)), w[2 * h + 1], packed(at + 16));
                                y = (dw * da[2 * b + h]).mul_add(vaddvq_s32(i) as f32, y);
                            }
                        }
                        *y_out = y;
                    }
                }
                _ => return false,
            }
            true
        }

        #[target_feature(enable = $features)]
        pub(super) unsafe fn $products(
            dtype: DTypeId,
            bytes: &[u8],
            row_bytes: usize,
            input: &PackedRows,
            out: &mut [f32],
        ) {
            let (n, cols) = (input.n(), input.cols());
            if n == 1 && $one(dtype, bytes, row_bytes, input, out) {
                return;
            }
            let unit = block_bytes(dtype);
            // A row's integer weights, and what each of its blocks multiplies them by.
            let mut codes = vec![0i8; cols];
            match dtype {
                DTypeId::GgmlQ4_0
                | DTypeId::GgmlQ5_0
                | DTypeId::GgmlQ8_0
                | DTypeId::GgmlIq4Nl
                | DTypeId::GgmlMxfp4
                | DTypeId::GgmlQ2_0 => {
                    let mut dw = vec![0.0f32; cols / 32];
                    for (r, row) in bytes.chunks_exact(row_bytes).enumerate() {
                        for (b, blk) in row.chunks_exact(unit).enumerate() {
                            if dtype == DTypeId::GgmlQ2_0 {
                                dw[2 * b..2 * b + 2].fill(f16_at(blk, 0));
                                q2_0_codes(blk, &mut codes[64 * b..64 * b + 64]);
                                continue;
                            }
                            dw[b] = legacy_scale(dtype, blk);
                            legacy_codes(dtype, blk, (&mut codes[32 * b..32 * b + 32]).try_into().expect("32 codes"));
                        }
                        for t in 0..n {
                            let (a, da, _) = input.row(t);
                            let mut y = 0.0f32;
                            for (b, (&dw, &da)) in dw.iter().zip(da).enumerate() {
                                let (q, a) = (&codes[32 * b..32 * b + 32], &a[32 * b..32 * b + 32]);
                                let i = vaddvq_s32($dot16(&a[16..], &q[16..], $dot16(a, q, vdupq_n_s32(0))));
                                y = (dw * da).mul_add(i as f32, y);
                            }
                            out[r * n + t] = y;
                        }
                    }
                }
                DTypeId::GgmlQ4_1 | DTypeId::GgmlQ5_1 => {
                    // Each block's scale and minimum; the codes are the unsigned q.
                    let (mut dw, mut mw) = (vec![0.0f32; cols / 32], vec![0.0f32; cols / 32]);
                    for (r, row) in bytes.chunks_exact(row_bytes).enumerate() {
                        for (b, blk) in row.chunks_exact(unit).enumerate() {
                            (dw[b], mw[b]) = (f16_at(blk, 0), f16_at(blk, 2));
                            min_codes(dtype, blk, (&mut codes[32 * b..32 * b + 32]).try_into().expect("32 codes"));
                        }
                        for t in 0..n {
                            let (a, da, _) = input.row(t);
                            let sa = input.q8_1_sums(t);
                            let mut y = 0.0f32;
                            for b in 0..cols / 32 {
                                let (q, a) = (&codes[32 * b..32 * b + 32], &a[32 * b..32 * b + 32]);
                                let i = vaddvq_s32($dot16(&a[16..], &q[16..], $dot16(a, q, vdupq_n_s32(0))));
                                y = (dw[b] * da[b]).mul_add(i as f32, mw[b].mul_add(sa[b], y));
                            }
                            out[r * n + t] = y;
                        }
                    }
                }
                DTypeId::GgmlNvfp4 => {
                    // Each sub-block of 16's scale.
                    let mut dw = vec![0.0f32; cols / 16];
                    for (r, row) in bytes.chunks_exact(row_bytes).enumerate() {
                        for (b, blk) in row.chunks_exact(unit).enumerate() {
                            let (d, w) = crate::quant::codes::nvfp4_block(blk);
                            dw[4 * b..4 * b + 4].copy_from_slice(&d);
                            codes[64 * b..64 * b + 64].copy_from_slice(&w);
                        }
                        for t in 0..n {
                            let (a, da, _) = input.row(t);
                            let mut y = 0.0f32;
                            for (s, &dw) in dw.iter().enumerate() {
                                let (q, a) = (&codes[16 * s..16 * s + 16], &a[16 * s..16 * s + 16]);
                                let i = vaddvq_s32($dot16(a, q, vdupq_n_s32(0)));
                                y = (dw * da[s / 2]).mul_add(i as f32, y);
                            }
                            out[r * n + t] = y;
                        }
                    }
                }
                DTypeId::GgmlQ4K | DTypeId::GgmlQ5K => {
                    // (d, dmin, the 8 sub-block scales, the 8 minimums) of each block.
                    let mut scales = vec![(0.0f32, 0.0f32, [0i32; 8], [0i32; 8]); cols / 256];
                    for (r, row) in bytes.chunks_exact(row_bytes).enumerate() {
                        for (b, blk) in row.chunks_exact(unit).enumerate() {
                            let sm: [(u8, u8); 8] = std::array::from_fn(|s| scale_min_k4(s, &blk[4..16]));
                            scales[b] = (
                                f16_at(blk, 0),
                                f16_at(blk, 2),
                                sm.map(|(sc, _)| i32::from(sc)),
                                sm.map(|(_, m)| i32::from(m)),
                            );
                            k4_codes(dtype, blk, (&mut codes[256 * b..256 * b + 256]).try_into().expect("256 codes"));
                        }
                        for t in 0..n {
                            let (a, da, sums) = input.row(t);
                            let mut y = 0.0f32;
                            for (b, &(d, dmin, sc, m)) in scales.iter().enumerate() {
                                let (q, a) = (&codes[256 * b..256 * b + 256], &a[256 * b..256 * b + 256]);
                                // The packed row's sums of 32 values follow its 16 sums of 16
                                // (`PackedRows::SUMS_Q8K`).
                                let sums32 = &sums[PackedRows::SUMS_Q8K * b + 16..PackedRows::SUMS_Q8K * b + 24];
                                // I = sum sc[s] * sum q*a: each sub-block's sum kept as four partial sums, scaled and
                                // added as integers (exact), and summed across once a block.
                                let (mut i, mut mins) = (vdupq_n_s32(0), 0i32);
                                for s in 0..8 {
                                    let (q, a) = (&q[32 * s..32 * s + 32], &a[32 * s..32 * s + 32]);
                                    let dot = $dot16(&a[16..], &q[16..], $dot16(a, q, vdupq_n_s32(0)));
                                    i = vmlaq_n_s32(i, dot, sc[s]);
                                    mins += m[s] * i32::from(sums32[s]);
                                }
                                let i = vaddvq_s32(i);
                                y = da[b].mul_add(d.mul_add(i as f32, -(dmin * mins as f32)), y);
                            }
                            out[r * n + t] = y;
                        }
                    }
                }
                DTypeId::GgmlQ6K => {
                    // (d, the 16 sub-block scales) of each block.
                    let mut scales = vec![(0.0f32, [0i32; 16]); cols / 256];
                    for (r, row) in bytes.chunks_exact(row_bytes).enumerate() {
                        for (b, blk) in row.chunks_exact(unit).enumerate() {
                            scales[b] = (f16_at(blk, 208), std::array::from_fn(|s| i32::from(blk[192 + s] as i8)));
                            q6_codes(blk, (&mut codes[256 * b..256 * b + 256]).try_into().expect("256 codes"));
                        }
                        for t in 0..n {
                            let (a, da, _) = input.row(t);
                            let mut y = 0.0f32;
                            for (b, &(d, sc)) in scales.iter().enumerate() {
                                let (q, a) = (&codes[256 * b..256 * b + 256], &a[256 * b..256 * b + 256]);
                                let mut i = vdupq_n_s32(0);
                                for (s, &scale) in sc.iter().enumerate() {
                                    let dot = $dot16(&a[16 * s..], &q[16 * s..], vdupq_n_s32(0));
                                    i = vmlaq_n_s32(i, dot, scale);
                                }
                                let i = vaddvq_s32(i);
                                y = (d * da[b]).mul_add(i as f32, y);
                            }
                            out[r * n + t] = y;
                        }
                    }
                }
                _ => unreachable!("`covers` names the formats computed here"),
            }
        }
    };
}
define_products!(products_neon, one_neon, "neon", dot16_neon, mul16_neon);
define_products!(products_dotprod, one_dotprod, "neon,dotprod", dot16_dotprod, mul16_dotprod);

/// `acc` plus the products of the first 16 signed bytes of `a` with those of `w`, spread over its four integers:
/// the whole sum is the four added up. A product is at most 2^14 and a sum of four at most 2^16, so nothing overflows; a
/// block's scaled sums stay far below 2^31 (256 values of at most 2^14, times a scale below 2^8).
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn dot16_neon(a: &[i8], w: &[i8], acc: int32x4_t) -> int32x4_t {
    let (a, w): (&[i8; 16], &[i8; 16]) =
        ((&a[..16]).try_into().expect("16 values"), (&w[..16]).try_into().expect("16"));
    // SAFETY: each array is 16 readable bytes; the loads need no alignment.
    let (a, w) = unsafe { (vld1q_s8(a.as_ptr()), vld1q_s8(w.as_ptr())) };
    mul16_neon(acc, w, a)
}

/// [`dot16_neon`] of two registers.
#[inline]
#[target_feature(enable = "neon")]
fn mul16_neon(acc: int32x4_t, w: int8x16_t, a: int8x16_t) -> int32x4_t {
    let (low, high) = (vmull_s8(vget_low_s8(w), vget_low_s8(a)), vmull_high_s8(w, a));
    vpadalq_s16(vpadalq_s16(acc, low), high)
}

/// [`dot16_dotprod`] of two registers.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn mul16_dotprod(acc: int32x4_t, w: int8x16_t, a: int8x16_t) -> int32x4_t {
    vdotq_s32(acc, w, a)
}

/// [`dot16_neon`] in one instruction (SDOT), which sums each four products into an integer of `acc`: the same
/// integers, so the same sums.
#[inline]
#[target_feature(enable = "neon,dotprod")]
pub(super) fn dot16_dotprod(a: &[i8], w: &[i8], acc: int32x4_t) -> int32x4_t {
    let (a, w): (&[i8; 16], &[i8; 16]) =
        ((&a[..16]).try_into().expect("16 values"), (&w[..16]).try_into().expect("16"));
    // SAFETY: each array is 16 readable bytes; the loads need no alignment.
    let (a, w) = unsafe { (vld1q_s8(a.as_ptr()), vld1q_s8(w.as_ptr())) };
    vdotq_s32(acc, w, a)
}

/// The 16 bytes at `b[at..at + 16]`.
#[inline]
#[target_feature(enable = "neon")]
fn load16(b: &[u8], at: usize) -> uint8x16_t {
    let bytes: &[u8; 16] = b[at..at + 16].try_into().expect("16 bytes");
    // SAFETY: `bytes` is 16 readable bytes; the load needs no alignment.
    unsafe { vld1q_u8(bytes.as_ptr()) }
}

/// Writes 16 codes to `out[at..at + 16]`.
#[inline]
#[target_feature(enable = "neon")]
fn store16(out: &mut [i8], at: usize, v: int8x16_t) {
    let room: &mut [i8; 16] = (&mut out[at..at + 16]).try_into().expect("16 codes");
    // SAFETY: `room` is 16 writable bytes; the store needs no alignment.
    unsafe { vst1q_s8(room.as_mut_ptr(), v) };
}

/// The low and the high four bits of each of 16 bytes.
#[inline]
#[target_feature(enable = "neon")]
fn nibbles(v: uint8x16_t) -> (uint8x16_t, uint8x16_t) {
    (vandq_u8(v, vdupq_n_u8(0x0F)), vshrq_n_u8::<4>(v))
}

/// `value` in each of 16 bytes whose bit of `bits` is set: bit `i` of the 16 bits decides byte `i`.
#[inline]
#[target_feature(enable = "neon")]
fn spread_bits(bits: u16, value: u8) -> uint8x16_t {
    let copies = vcombine_u8(vdup_n_u8(bits as u8), vdup_n_u8((bits >> 8) as u8));
    let own_bit = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
    vandq_u8(vtstq_u8(copies, own_bit), vdupq_n_u8(value))
}

/// The 32 integer weights of a block of a 32-value format, as `super::legacy_block` gives them: Q4_0's `q - 8`,
/// Q5_0's `q - 16` with its fifth bit (bit `i` of `qh` for value `i`), Q8_0's `q`, or the table value of IQ4_NL's
/// and MXFP4's codes; the low nibbles are values 0..16, the high nibbles 16..32.
#[inline]
#[target_feature(enable = "neon")]
fn legacy_codes(dtype: DTypeId, b: &[u8], out: &mut [i8; 32]) {
    match dtype {
        DTypeId::GgmlQ4_0 => {
            let (low, high) = nibbles(load16(b, 2));
            let eight = vdupq_n_s8(8);
            store16(out, 0, vsubq_s8(vreinterpretq_s8_u8(low), eight));
            store16(out, 16, vsubq_s8(vreinterpretq_s8_u8(high), eight));
        }
        DTypeId::GgmlQ5_0 => {
            let qh = u32_at(b, 2);
            let (low, high) = nibbles(load16(b, 6));
            let sixteen = vdupq_n_s8(16);
            let code = |n: uint8x16_t, fifth: u16| {
                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(n, spread_bits(fifth, 0x10))), sixteen)
            };
            store16(out, 0, code(low, qh as u16));
            store16(out, 16, code(high, (qh >> 16) as u16));
        }
        DTypeId::GgmlQ8_0 => {
            store16(out, 0, vreinterpretq_s8_u8(load16(b, 2)));
            store16(out, 16, vreinterpretq_s8_u8(load16(b, 18)));
        }
        DTypeId::GgmlIq4Nl | DTypeId::GgmlMxfp4 => {
            let (first, last) = table_codes(dtype, b);
            store16(out, 0, first);
            store16(out, 16, last);
        }
        _ => unreachable!("not a 32-value format computed here"),
    }
}

/// The 64 integer weights of a block of Q2_0 (the code less 1; value j's code is bits 2 (j % 4) of byte 2 + j / 4), sixteen a
/// register: the four codes of each byte taken apart, then brought side by side again by two rounds of zips.
#[inline]
#[target_feature(enable = "neon")]
fn q2_0_values(b: &[u8]) -> [int8x16_t; 4] {
    let (v, three, one) = (load16(b, 2), vdupq_n_u8(3), vdupq_n_s8(1));
    let (c0, c1) = (vandq_u8(v, three), vandq_u8(vshrq_n_u8::<2>(v), three));
    let (c2, c3) = (vandq_u8(vshrq_n_u8::<4>(v), three), vshrq_n_u8::<6>(v));
    let (even, odd) = ((vzip1q_u8(c0, c2), vzip2q_u8(c0, c2)), (vzip1q_u8(c1, c3), vzip2q_u8(c1, c3)));
    [vzip1q_u8(even.0, odd.0), vzip2q_u8(even.0, odd.0), vzip1q_u8(even.1, odd.1), vzip2q_u8(even.1, odd.1)]
        .map(|codes| vsubq_s8(vreinterpretq_s8_u8(codes), one))
}

/// [`q2_0_values`] stored: two runs of 32, which share the block's scale.
#[inline]
#[target_feature(enable = "neon")]
fn q2_0_codes(b: &[u8], out: &mut [i8]) {
    for (k, v) in q2_0_values(b).into_iter().enumerate() {
        store16(out, 16 * k, v);
    }
}

/// The 32 codes of a block of Q4_1 or Q5_1, as `super::min_block` gives them (unsigned, below 16 or 32, so a signed
/// byte holds each): the low nibbles are values 0..16, the high nibbles 16..32, Q5_1's fifth bits from `qh`.
#[inline]
#[target_feature(enable = "neon")]
fn min_codes(dtype: DTypeId, b: &[u8], out: &mut [i8; 32]) {
    match dtype {
        DTypeId::GgmlQ4_1 => {
            let (low, high) = nibbles(load16(b, 4));
            store16(out, 0, vreinterpretq_s8_u8(low));
            store16(out, 16, vreinterpretq_s8_u8(high));
        }
        DTypeId::GgmlQ5_1 => {
            let qh = u32_at(b, 4);
            let (low, high) = nibbles(load16(b, 8));
            let code = |n: uint8x16_t, fifth: u16| vreinterpretq_s8_u8(vorrq_u8(n, spread_bits(fifth, 0x10)));
            store16(out, 0, code(low, qh as u16));
            store16(out, 16, code(high, (qh >> 16) as u16));
        }
        _ => unreachable!("not a 32-value format with minimums"),
    }
}

/// The 256 codes of a block of Q4_K or Q5_K in element order, as `super::k4_block` gives them: byte `qs[32 j + l]`
/// holds element `64 j + l` (low nibble) and `64 j + 32 + l` (high nibble); Q5_K's fifth bit of those is bit `2 j`,
/// and `2 j + 1`, of `qh[l]`.
#[inline]
#[target_feature(enable = "neon")]
fn k4_codes(dtype: DTypeId, b: &[u8], out: &mut [i8; 256]) {
    let (qs, qh) = match dtype {
        DTypeId::GgmlQ4K => (16, None),
        _ => (48, Some([load16(b, 16), load16(b, 32)])),
    };
    let sixteen = vdupq_n_u8(16);
    for j in 0..4 {
        for half in 0..2 {
            let (low, high) = nibbles(load16(b, qs + 32 * j + 16 * half));
            // 16 where bit `sub_block` of the qh byte is set, 0 elsewhere (and without qh).
            let fifth = |sub_block: usize| match qh {
                Some(qh) => vandq_u8(vtstq_u8(qh[half], vdupq_n_u8(1 << sub_block)), sixteen),
                None => vdupq_n_u8(0),
            };
            store16(out, 64 * j + 16 * half, vreinterpretq_s8_u8(vorrq_u8(low, fifth(2 * j))));
            store16(out, 64 * j + 32 + 16 * half, vreinterpretq_s8_u8(vorrq_u8(high, fifth(2 * j + 1))));
        }
    }
}

/// The 256 values `q - 32` of a block of Q6_K in element order (`super::q6_block`'s codes less 32): in half h,
/// element `128 h + l` is `ql[64 h + l] & 0xF | (qh[32 h + l] & 3) << 4`, `+ 32` the same from `ql[64 h + l + 32]`
/// with `qh` bits 2 and 3, `+ 64` the high nibble of `ql[64 h + l]` with bits 4 and 5, `+ 96` the high nibble of
/// `ql[64 h + l + 32]` with bits 6 and 7.
#[inline]
#[target_feature(enable = "neon")]
fn q6_codes(b: &[u8], out: &mut [i8; 256]) {
    // Bits 4 and 5 of a byte: where the two high bits of a code go.
    let top = vdupq_n_u8(0x30);
    let thirty_two = vdupq_n_s8(32);
    for h in 0..2 {
        for half in 0..2 {
            let (lo, hi) = (load16(b, 64 * h + 16 * half), load16(b, 64 * h + 32 + 16 * half));
            let bits = load16(b, 128 + 32 * h + 16 * half);
            let ((lo_low, lo_high), (hi_low, hi_high)) = (nibbles(lo), nibbles(hi));
            let code = |n: uint8x16_t, pair: uint8x16_t| {
                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(n, vandq_u8(pair, top))), thirty_two)
            };
            let at = 128 * h + 16 * half;
            store16(out, at, code(lo_low, vshlq_n_u8::<4>(bits)));
            store16(out, at + 32, code(hi_low, vshlq_n_u8::<2>(bits)));
            store16(out, at + 64, code(lo_high, bits));
            store16(out, at + 96, code(hi_high, vshrq_n_u8::<2>(bits)));
        }
    }
}
