//! # K-quants: 256-element super-blocks
//!
//! Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, and Q8_K. A *super-block* of 256 elements is split into
//! sub-blocks of 16 or 32 elements. Each sub-block has a small integer scale (and, for some formats, a
//! small integer minimum), and the super-block has one or two f16 values (`d`, `dmin`) that those small
//! integers multiply. So a value is decoded in two steps:
//!
//! ```text
//!   sub-block scale = d * (small integer scale)
//!   element         = sub-block scale * q  -  dmin * (small integer min)
//! ```
//!
//! The name "K" comes from the super-block size constant, `QK_K = 256`.
//!
//! Each type's block struct and its dequantisation, transcribed from the formats' reference C code with its
//! variable names. Watch for the layout traps: Q2_K, Q3_K and Q6_K put `d` at the **end** of the block, not
//! the start.

// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-common.h (the block structs), ggml/src/ggml-quants.c dequantize_row_*

use super::{f16_at, f32_at, i8_at, u32_at};

/// Q2_K: 84 bytes, `u8 scales[16]; u8 qs[64]; f16 d; f16 dmin`.
///
/// 16 sub-blocks of 16 elements. Each `scales` byte holds a 4-bit scale (low nibble) and a 4-bit min
/// (high nibble). Each `qs` byte holds four 2-bit values, at bit shifts 0, 2, 4 and 6; the shift
/// selects which group of 32 elements within each half the byte contributes to.
///
/// ```text
///   for each half n of 128 elements (qs bytes q..q+32):
///     for shift in 0, 2, 4, 6:
///       dl = d * (s & 0xF);  ml = dmin * (s >> 4)        (next scale byte)
///       16 * y = dl * ((qs[q + l] >> shift) & 3) - ml
///       dl, ml from the next scale byte
///       16 * y = dl * ((qs[q + l + 16] >> shift) & 3) - ml
/// ```
pub fn dequant_q2_k(b: &[u8], y: &mut [f32]) {
    let sc = &b[0..16];
    let qs = &b[16..80];
    let d = f16_at(b, 80);
    let dmin = f16_at(b, 82);
    let (mut i, mut q, mut out) = (0, 0, 0);
    for _n in 0..2 {
        let mut shift = 0;
        for _j in 0..4 {
            for half in 0..2 {
                let s = sc[i];
                i += 1;
                let dl = d * f32::from(s & 0xF);
                let ml = dmin * f32::from(s >> 4);
                for l in 0..16 {
                    y[out] = dl * f32::from((qs[q + l + 16 * half] >> shift) & 3) - ml;
                    out += 1;
                }
            }
            shift += 2;
        }
        q += 32;
    }
}

/// Q3_K: 110 bytes, `u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d`.
///
/// 16 sub-blocks of 16 elements. Each element is 3 bits: 2 low bits in `qs` (as in Q2_K) and a high
/// bit in `hmask`. A **clear** high bit subtracts 4. The 16 sub-block scales are 6-bit signed values
/// (stored with a bias of 32) packed into 12 bytes; the bit shuffling below unpacks them into 16 bytes,
/// exactly as the reference `dequantize_row_q3_K` does with its `aux` words.
pub fn dequant_q3_k(b: &[u8], y: &mut [f32]) {
    let hm = &b[0..32];
    let qs = &b[32..96];
    let d = f16_at(b, 108);

    // Unpack the 12 scale bytes into 16 six-bit scales. Bytes 96..104 give the low 4 bits of all 16;
    // bytes 104..108 give the high 2 bits.
    let mut a = [u32_at(b, 96), u32_at(b, 100), u32_at(b, 104), 0];
    let (km1, km2) = (0x0303_0303u32, 0x0F0F_0F0Fu32);
    let tmp = a[2];
    a[2] = ((a[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
    a[3] = ((a[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
    a[0] = (a[0] & km2) | ((tmp & km1) << 4);
    a[1] = (a[1] & km2) | (((tmp >> 2) & km1) << 4);
    let mut scales = [0i8; 16];
    for (k, word) in a.iter().enumerate() {
        for (byte_index, byte) in word.to_le_bytes().into_iter().enumerate() {
            scales[4 * k + byte_index] = byte as i8;
        }
    }

    let (mut i, mut q, mut out) = (0, 0, 0);
    let mut m: u8 = 1;
    for _n in 0..2 {
        let mut shift = 0;
        for _j in 0..4 {
            for half in 0..2 {
                let dl = d * f32::from(i16::from(scales[i]) - 32);
                i += 1;
                for l in 0..16 {
                    let low = i32::from((qs[q + l + 16 * half] >> shift) & 3);
                    let high = if hm[l + 16 * half] & m != 0 { 0 } else { 4 };
                    y[out] = dl * (low - high) as f32;
                    out += 1;
                }
            }
            shift += 2;
            m <<= 1;
        }
        q += 32;
    }
}

/// Unpacks the scale and min of sub-block `j` (0..8) from the 12 packed bytes `q` used by Q4_K and
/// Q5_K: eight 6-bit scales and eight 6-bit mins.
///
/// ```text
///   j < 4:  scale = q[j] & 63,                               min = q[j + 4] & 63
///   j >= 4: scale = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
///           min   = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4)
/// ```
#[inline(always)]
pub(crate) fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Q4_K: 144 bytes, `f16 d; f16 dmin; u8 scales[12]; u8 qs[128]`.
///
/// 8 sub-blocks of 32 elements, each with a 6-bit scale and min (see `scale_min_k4`). Each group of
/// 32 `qs` bytes holds two sub-blocks: the low nibbles are the first, the high nibbles the second.
///
/// ```text
///   d1 = d * s1;  mm1 = dmin * m1;  32 * y = d1 * (qs[q + l] & 0xF) - mm1
///   d2 = d * s2;  mm2 = dmin * m2;  32 * y = d2 * (qs[q + l] >> 4)  - mm2
/// ```
// `inline(always)`: `fast.rs` compiles this body again inside a loop built for wider vector instructions.
#[inline(always)]
pub fn dequant_q4_k(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let dmin = f16_at(b, 2);
    let sc = &b[4..16];
    let qs = &b[16..144];
    let mut out = 0;
    for j in 0..4 {
        let (s1, m1) = scale_min_k4(2 * j, sc);
        let (s2, m2) = scale_min_k4(2 * j + 1, sc);
        let (d1, mm1) = (d * f32::from(s1), dmin * f32::from(m1));
        let (d2, mm2) = (d * f32::from(s2), dmin * f32::from(m2));
        let q = 32 * j;
        for l in 0..32 {
            y[out + l] = d1 * f32::from(qs[q + l] & 0xF) - mm1;
            y[out + 32 + l] = d2 * f32::from(qs[q + l] >> 4) - mm2;
        }
        out += 64;
    }
}

/// Q5_K: 176 bytes, `f16 d; f16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]`.
///
/// As Q4_K, with a fifth bit per element in `qh`: for sub-block pair `j`, bit `2j` of `qh[l]` belongs
/// to the low-nibble element and bit `2j + 1` to the high-nibble element. A set bit adds 16.
// `inline(always)`: `fast.rs` compiles this body again inside a loop built for wider vector instructions.
#[inline(always)]
pub fn dequant_q5_k(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let dmin = f16_at(b, 2);
    let sc = &b[4..16];
    let qh = &b[16..48];
    let ql = &b[48..176];
    let (mut u1, mut u2): (u8, u8) = (1, 2);
    let mut out = 0;
    for j in 0..4 {
        let (s1, m1) = scale_min_k4(2 * j, sc);
        let (s2, m2) = scale_min_k4(2 * j + 1, sc);
        let (d1, mm1) = (d * f32::from(s1), dmin * f32::from(m1));
        let (d2, mm2) = (d * f32::from(s2), dmin * f32::from(m2));
        let q = 32 * j;
        for l in 0..32 {
            let hi1 = if qh[l] & u1 != 0 { 16 } else { 0 };
            let hi2 = if qh[l] & u2 != 0 { 16 } else { 0 };
            y[out + l] = d1 * f32::from((ql[q + l] & 0xF) + hi1) - mm1;
            y[out + 32 + l] = d2 * f32::from((ql[q + l] >> 4) + hi2) - mm2;
        }
        out += 64;
        u1 <<= 2;
        u2 <<= 2;
    }
}

/// Q6_K: 210 bytes, `u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d`.
///
/// 16 sub-blocks of 16 elements, each with a signed 8-bit scale. Each element is 6 bits: 4 low bits
/// from `ql` and 2 high bits from `qh`, with a bias of 32. Each half (128 elements) interleaves four
/// groups of 32:
///
/// ```text
///   q1 = (ql[L + l]      & 0xF) | (((qh[H + l] >> 0) & 3) << 4)) - 32   -> y[Y + l]
///   q2 = (ql[L + l + 32] & 0xF) | (((qh[H + l] >> 2) & 3) << 4)) - 32   -> y[Y + l + 32]
///   q3 = (ql[L + l]      >> 4)  | (((qh[H + l] >> 4) & 3) << 4)) - 32   -> y[Y + l + 64]
///   q4 = (ql[L + l + 32] >> 4)  | (((qh[H + l] >> 6) & 3) << 4)) - 32   -> y[Y + l + 96]
///   each multiplied by d * scale, where the scale index is S + l/16 (+ 2, 4, 6 for q2..q4)
/// ```
// `inline(always)`: `fast.rs` compiles this body again inside a loop built for wider vector instructions.
#[inline(always)]
pub fn dequant_q6_k(b: &[u8], y: &mut [f32]) {
    let ql = &b[0..128];
    let qh = &b[128..192];
    let sc: [i8; 16] = std::array::from_fn(|k| i8_at(b, 192 + k));
    let d = f16_at(b, 208);
    for n in 0..2 {
        let (big_y, big_l, big_h, big_s) = (128 * n, 64 * n, 32 * n, 8 * n);
        for l in 0..32 {
            let i = l / 16;
            let q1 = i32::from((ql[big_l + l] & 0xF) | ((qh[big_h + l] & 3) << 4)) - 32;
            let q2 = i32::from((ql[big_l + l + 32] & 0xF) | (((qh[big_h + l] >> 2) & 3) << 4)) - 32;
            let q3 = i32::from((ql[big_l + l] >> 4) | (((qh[big_h + l] >> 4) & 3) << 4)) - 32;
            let q4 = i32::from((ql[big_l + l + 32] >> 4) | (((qh[big_h + l] >> 6) & 3) << 4)) - 32;
            // ggml evaluates d * sc * q left to right: (d * sc) * q, all in f32.
            y[big_y + l] = d * f32::from(sc[big_s + i]) * q1 as f32;
            y[big_y + l + 32] = d * f32::from(sc[big_s + i + 2]) * q2 as f32;
            y[big_y + l + 64] = d * f32::from(sc[big_s + i + 4]) * q3 as f32;
            y[big_y + l + 96] = d * f32::from(sc[big_s + i + 6]) * q4 as f32;
        }
    }
}

/// Q8_K: 292 bytes, `f32 d; i8 qs[256]; i16 bsums[16]`. Element = `d * qs[j]`.
///
/// Q8_K is an intermediate format for activations in K-quant dot products. Note the f32 (not f16)
/// scale. `bsums` are precomputed sums for those dot products and are not needed to dequantise.
pub fn dequant_q8_k(b: &[u8], y: &mut [f32]) {
    let d = f32_at(b, 0);
    for (j, out) in y.iter_mut().enumerate().take(256) {
        *out = d * f32::from(i8_at(b, 4 + j));
    }
}
