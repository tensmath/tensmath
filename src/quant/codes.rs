//! # Blocks as integers
//!
//! A block of a quantised format is a float scale or two, some small integer scales, and a small signed integer for
//! each value: the value is `d * sc * w` (for Q2_K, less a minimum `dmin * m`). The decoders in the files beside
//! this one multiply that out at once, value by value, as the format's definition writes it. The ones here stop before
//! the multiplication, for the code that can do better with the integers:
//!
//! ```text
//!   block bytes --> (d, sc[16], w[256])  --+--> packed: integer products with packed activations
//!                   one signed byte a value +--> fast:   d * sc once a sub-block, times w in the CPU's registers
//! ```
//!
//! for the formats without a decoder written for the CPU's registers: Q2_K, Q3_K, IQ4_NL, IQ4_XS, the IQ1, IQ2 and
//! IQ3 formats, TQ1_0 and TQ2_0. The formats of one or two bits a value with a single scale (Q1_0, Q2_0 and the
//! PrismML fork's four) are read the same way, as a scale and a signed byte a value, for `simd` alone.
//!
//! Each follows its `dequant_*` of this directory line for line. Where the
//! dequantiser multiplies by a power of two (IQ2's 0.25 of `d (0.5 + ls)`, IQ1's `g +- 1/8`), that power is moved
//! into `d`, so that the scales and the values are integers; a power of two changes no rounding, and
//! `d * sc as f32 * w as f32`, in that order, is the dequantiser's value to the bit, which a test of
//! `crate::packed` demands of every format on random blocks.
//!
//! No value is -128: the code that multiplies signed bytes negates them.

use super::simd::nibble_entries;
use crate::dtype::DTypeId;

/// An IEEE half-precision float (its 16 bits) as f32, exactly: `crate::dtype::f16_to_f32`'s value, which a test
/// compares for all 65,536, by integer arithmetic. That function calls a conversion chosen at run time, and a call
/// costs a decoder compiled into a kernel its registers once a block; this one is compiled inside it.
#[inline(always)]
pub(crate) fn half_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let (exponent, fraction) = (u32::from(h >> 10) & 0x1F, u32::from(h & 0x3FF));
    let bits = match exponent {
        // Zero and the subnormal numbers: `fraction * 2^-24`, which f32 holds exactly.
        0 => (fraction as f32 * f32::from_bits(0x3380_0000)).to_bits(),
        // Infinity, and the NaNs: their payloads kept and made quiet, as the processors' own conversions do.
        31 if fraction == 0 => 0x7F80_0000,
        31 => 0x7FC0_0000 | (fraction << 13),
        _ => ((exponent + 112) << 23) | (fraction << 13),
    };
    f32::from_bits(sign | bits)
}

/// `f16(b, o)`: the half-precision float at byte offset `at`, widened to f32 ([`half_to_f32`]).
#[inline(always)]
fn f16_at(b: &[u8], at: usize) -> f32 {
    half_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// A block of 256 signed values with 16 integer sub-block scales and one float scale: value i is
/// `d * sc[i / 16] * w[i]`.
pub(crate) type Signed16 = (f32, [i32; 16], [i8; 256]);

/// A block of `dtype` as a [`Signed16`], for the formats [`signed16_decoder`] names: the same decoders, called by
/// name, so that the compiler can put them inside a caller that has more of the CPU's instructions enabled than
/// this module is compiled with.
///
/// # Panics
///
/// If `dtype` is not one of them.
#[inline(always)]
pub(crate) fn signed16(dtype: DTypeId, b: &[u8]) -> Signed16 {
    match dtype {
        DTypeId::GgmlQ3K => q3_block(b),
        DTypeId::GgmlIq4Xs => iq4xs_block(b),
        DTypeId::GgmlIq2Xxs => iq::iq2xxs(b),
        DTypeId::GgmlIq2Xs => iq::iq2xs(b),
        DTypeId::GgmlIq2S => iq::iq2s(b),
        DTypeId::GgmlIq3Xxs => iq::iq3xxs(b),
        DTypeId::GgmlIq3S => iq::iq3s(b),
        DTypeId::GgmlIq1S => iq::iq1s(b),
        DTypeId::GgmlIq1M => iq::iq1m(b),
        DTypeId::GgmlTq1_0 => iq::tq1_0(b),
        DTypeId::GgmlTq2_0 => iq::tq2_0(b),
        _ => unreachable!("{dtype:?} is not a format of 16 sub-blocks of signed values"),
    }
}

/// The [`Signed16`] decoder of a format, for those decoded that way.
pub(crate) fn signed16_decoder(dtype: DTypeId) -> Option<fn(&[u8]) -> Signed16> {
    match dtype {
        DTypeId::GgmlQ3K => Some(q3_block),
        DTypeId::GgmlIq4Xs => Some(iq4xs_block),
        DTypeId::GgmlIq2Xxs => Some(iq::iq2xxs),
        DTypeId::GgmlIq2Xs => Some(iq::iq2xs),
        DTypeId::GgmlIq2S => Some(iq::iq2s),
        DTypeId::GgmlIq3Xxs => Some(iq::iq3xxs),
        DTypeId::GgmlIq3S => Some(iq::iq3s),
        DTypeId::GgmlIq1S => Some(iq::iq1s),
        DTypeId::GgmlIq1M => Some(iq::iq1m),
        DTypeId::GgmlTq1_0 => Some(iq::tq1_0),
        DTypeId::GgmlTq2_0 => Some(iq::tq2_0),
        _ => None,
    }
}

/// A block of Q3_K as integers ([`Signed16`]): `d`, the 16 sub-block scales less 32, and the 256 values over
/// their scales, `q - 4` where the high bit is clear.
///
/// The Q3_K layout (as `quant::kquants::dequant_q3_k` reads it): in half h, value
/// `128 h + 32 j + l` is `(qs[32 h + l] >> 2 j) & 3`, less 4 unless bit `4 h + j` of `hmask[l]` is set, with
/// scale `8 h + 2 j + l / 16`; the 16 six-bit scales are the low nibbles of bytes 96..104 (scales 0..8), their
/// high nibbles (8..16), and two bits each of bytes 104..108 (scale i: bits `2 (i / 4)` of byte `104 + i % 4`).
#[inline(always)]
pub(crate) fn q3_block(b: &[u8]) -> Signed16 {
    let (hm, qs) = (&b[0..32], &b[32..96]);
    let mut w = [0i8; 256];
    for h in 0..2 {
        for j in 0..4 {
            for l in 0..32 {
                let low = ((qs[32 * h + l] >> (2 * j)) & 3) as i8;
                let high = if hm[l] & (1 << (4 * h + j)) != 0 { 0 } else { 4 };
                w[128 * h + 32 * j + l] = low - high;
            }
        }
    }
    let sc: [i32; 16] = std::array::from_fn(|i| {
        let low = (b[96 + i % 8] >> (4 * (i / 8))) & 0x0F;
        let high = (b[104 + i % 4] >> (2 * (i / 4))) & 3;
        i32::from(low | (high << 4)) - 32
    });
    (f16_at(b, 108), sc, w)
}

/// A block of IQ4_XS as integers ([`Signed16`]): `d`, each sub-block of 32's scale `ls - 32` for both its halves
/// of 16, and the values' KVALUES_IQ4NL entries.
///
/// The IQ4_XS layout (as `quant::iquants::dequant_iq4_xs` reads it): sub-block ib's
/// scale is the nibble `ib % 2` of `scales_l[ib / 2]` (byte 4 + ib / 2) with bits `2 ib` of `scales_h` (bytes
/// 2..4) above it, less 32; its value j < 16 is the low nibble of `qs[16 ib + j]` (byte 8 + 16 ib + j) and j + 16
/// the high nibble.
#[inline(always)]
pub(crate) fn iq4xs_block(b: &[u8]) -> Signed16 {
    use crate::generated::ggml_tables::KVALUES_IQ4NL;
    let sh = u32::from(b[2]) | (u32::from(b[3]) << 8);
    let mut w = [0i8; 256];
    let mut sc = [0i32; 16];
    // The scales in a loop of their own: a short one, which the compiler writes out with each sub-block's shifts
    // as constants.
    for ib in 0..8 {
        let ls = u32::from((b[4 + ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
        sc[2 * ib] = ls as i32 - 32;
        sc[2 * ib + 1] = ls as i32 - 32;
    }
    for ib in 0..8 {
        let codes: &[u8; 16] = b[8 + 16 * ib..24 + 16 * ib].try_into().expect("16 bytes");
        nibble_entries(&KVALUES_IQ4NL, codes, (&mut w[32 * ib..32 * ib + 32]).try_into().expect("32 values"));
    }
    (f16_at(b, 0), sc, w)
}

/// A block of IQ4_NL as integers: `d`, and the 32 values' KVALUES_IQ4NL entries (value i is `d * w[i]`).
///
/// The IQ4_NL layout (as `quant::iquants::dequant_iq4_nl` reads it): value j < 16 is the
/// low nibble of `qs[j]` (byte 2 + j), value j + 16 the high nibble. The table's values run from -127 to 113.
#[inline(always)]
pub(crate) fn iq4nl_block(b: &[u8]) -> (f32, [i8; 32]) {
    use crate::generated::ggml_tables::KVALUES_IQ4NL;
    let mut w = [0i8; 32];
    nibble_entries(&KVALUES_IQ4NL, b[2..18].try_into().expect("16 bytes"), &mut w);
    (f16_at(b, 0), w)
}

/// A block of MXFP4 as integers: its scale `e8m0_half(e)`, and the 32 values' KVALUES_FP4 entries (the E2M1
/// values doubled; value i is `w[i] * d`).
///
/// The MXFP4 layout (as `quant::small::dequant_mxfp4` reads it): the scale byte first, then
/// value j < 16 in the low nibble of byte 1 + j and value j + 16 in the high nibble.
#[inline(always)]
pub(crate) fn mxfp4_block(b: &[u8]) -> (f32, [i8; 32]) {
    use crate::generated::ggml_tables::KVALUES_FP4;
    let mut w = [0i8; 32];
    nibble_entries(&KVALUES_FP4, b[1..17].try_into().expect("16 bytes"), &mut w);
    (super::small::e8m0_half(b[0]), w)
}

/// A block of NVFP4 as integers: its four sub-blocks' scales `ue4m3_half(d[s])`, and the 64 values' KVALUES_FP4
/// entries in element order (the E2M1 values doubled; value i is `w[i] * d[i / 16]`).
///
/// The NVFP4 layout (as `quant::small::dequant_nvfp4` reads it): the four scale bytes first, then eight bytes for
/// each sub-block s from byte 4 + 8 s, its value j < 8 in the low nibble of byte j and value j + 8 in the high one.
#[inline(always)]
pub(crate) fn nvfp4_block(b: &[u8]) -> ([f32; 4], [i8; 64]) {
    use crate::generated::ggml_tables::KVALUES_FP4;
    let mut w = [0i8; 64];
    for (pair, out) in w.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        // Two sub-blocks' 16 bytes looked up at once: the low nibbles of all 16 come out first, then the high ones.
        let mut e = [0i8; 32];
        nibble_entries(&KVALUES_FP4, b[4 + 16 * pair..20 + 16 * pair].try_into().expect("16 bytes"), &mut e);
        out[0..8].copy_from_slice(&e[0..8]);
        out[8..16].copy_from_slice(&e[16..24]);
        out[16..24].copy_from_slice(&e[8..16]);
        out[24..32].copy_from_slice(&e[24..32]);
    }
    (std::array::from_fn(|s| super::small::ue4m3_half(b[s])), w)
}

// No table value is -128 (module header).
const _: () = {
    let mut i = 0;
    while i < 16 {
        assert!(crate::generated::ggml_tables::KVALUES_IQ4NL[i] != -128);
        i += 1;
    }
};

/// A block of Q2_K as integers: `d`, `dmin`, the 16 sub-block scales and minimums, and the 256 codes (0 to 3),
/// value i being `d * sc[i / 16] * q[i] - dmin * m[i / 16]`.
pub(crate) type Q2Block = (f32, f32, [i32; 16], [i32; 16], [i8; 256]);

/// A block of Q2_K as integers ([`Q2Block`]).
///
/// The Q2_K layout (as `quant::kquants::dequant_q2_k` reads it): in half h, value
/// `128 h + 32 j + l` is `(qs[32 h + l] >> 2 j) & 3` (qs at byte 16), with scale byte `8 h + 2 j + l / 16`: its low
/// nibble the scale, its high nibble the minimum; `d` at byte 80, `dmin` at 82.
#[inline(always)]
pub(crate) fn q2_block(b: &[u8]) -> Q2Block {
    let qs = &b[16..80];
    let mut q = [0i8; 256];
    for h in 0..2 {
        for j in 0..4 {
            for l in 0..32 {
                q[128 * h + 32 * j + l] = ((qs[32 * h + l] >> (2 * j)) & 3) as i8;
            }
        }
    }
    let sc: [i32; 16] = std::array::from_fn(|s| i32::from(b[s] & 0x0F));
    let m: [i32; 16] = std::array::from_fn(|s| i32::from(b[s] >> 4));
    (f16_at(b, 80), f16_at(b, 82), sc, m, q)
}

/// The grid formats as [`Signed16`] blocks: integer scales `2 ls + 1` and integer values, with the dequantiser's
/// power-of-two factor moved into `d` (module header). Each follows its `quant::iquants::dequant_*` (IQ2_XXS to
/// IQ1_M) line for line; the values are the dequantiser's to the
/// bit (`the_integer_decoders_read_the_reference_values`).
pub(crate) mod iq {
    use super::{Signed16, f16_at};
    use crate::generated::ggml_tables::{
        IQ1M_DELTA, IQ1S_DELTA, IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
    };

    // IQ1's delta is 1/8, so that `dl (g +- delta)` is `dl / 8 (8 g +- 1)`.
    const _: () = assert!(IQ1S_DELTA == 0.125 && IQ1M_DELTA == 0.125);

    // Every value is a signed byte, and never -128 (the vector products negate values): the IQ2 and IQ3 grids hold
    // bytes of at most 63, to which a sign is given (so that a value plus 64 is an unsigned code below 128, which
    // `packed`'s kernel for several tokens relies on), and IQ1's bytes are -1, 0 or 1, for `8 g +- 1`.
    const _: () = {
        let mut i = 0;
        while i < IQ2XXS_GRID.len() {
            assert!(IQ2XXS_GRID[i] & 0xC0C0_C0C0_C0C0_C0C0 == 0);
            i += 1;
        }
        i = 0;
        while i < IQ2XS_GRID.len() {
            assert!(IQ2XS_GRID[i] & 0xC0C0_C0C0_C0C0_C0C0 == 0);
            i += 1;
        }
        i = 0;
        while i < IQ2S_GRID.len() {
            assert!(IQ2S_GRID[i] & 0xC0C0_C0C0_C0C0_C0C0 == 0);
            i += 1;
        }
        i = 0;
        while i < IQ3XXS_GRID.len() {
            assert!(IQ3XXS_GRID[i] & 0xC0C0_C0C0 == 0);
            i += 1;
        }
        i = 0;
        while i < IQ3S_GRID.len() {
            assert!(IQ3S_GRID[i] & 0xC0C0_C0C0 == 0);
            i += 1;
        }
        i = 0;
        while i < IQ1S_GRID.len() {
            let bytes = IQ1S_GRID[i].to_le_bytes();
            let mut j = 0;
            while j < 8 {
                assert!(matches!(bytes[j] as i8, -1..=1));
                j += 1;
            }
            i += 1;
        }
    };

    /// The little-endian 16-bit and 32-bit integers at byte `at`.
    #[inline(always)]
    fn u16_at(b: &[u8], at: usize) -> u32 {
        u32::from(u16::from_le_bytes([b[at], b[at + 1]]))
    }
    #[inline(always)]
    fn u32_at(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"))
    }

    /// For each 7-bit sign code of IQ2_XXS, IQ2_XS and IQ3_XXS, what its eight values are multiplied by, as the
    /// eight bytes of a word: -1 where the bit of its `KSIGNS_IQ2XS` byte is set, 1 where it is clear. For the CPUs
    /// whose registers [`keyed32`] uses.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    const KSIGN_FACTORS: [u64; 128] = {
        let mut table = [0u64; 128];
        let mut k = 0;
        while k < 128 {
            table[k] = 0x0101_0101_0101_0101 ^ (SIGN_BYTES[KSIGNS_IQ2XS[k] as usize] & 0xFEFE_FEFE_FEFE_FEFE);
            k += 1;
        }
        table
    };
    /// For each sign byte, its eight bits as the eight bytes of a word: 0xFF where the bit is set, 0 where it is
    /// clear, bit j in byte j.
    const SIGN_BYTES: [u64; 256] = {
        let mut table = [0u64; 256];
        let mut s = 0;
        while s < 256 {
            let mut j = 0;
            while j < 8 {
                if (s >> j) & 1 != 0 {
                    table[s] |= 0xFF << (8 * j);
                }
                j += 1;
            }
            s += 1;
        }
        table
    };

    /// The high bit of each byte of a word.
    const HIGH: u64 = 0x8080_8080_8080_8080;

    /// Writes the eight bytes of `values`, lowest first, as eight signed values.
    #[inline(always)]
    fn put8(values: u64, out: &mut [i8]) {
        let out: &mut [i8; 8] = (&mut out[..8]).try_into().expect("8 values");
        *out = values.to_le_bytes().map(|byte| byte as i8);
    }

    /// The eight values of a group, written to `out`: byte j of `g` (a grid entry, or two of four bytes), negated
    /// where bit j of the sign byte `s` is set.
    ///
    /// All eight in one 64-bit word: with `m` 0xFF in the bytes to negate and 0 in the others, `(g ^ m) - m` is
    /// `-g` and `g`, byte by byte. A subtraction of words would let a byte borrow from the next, so it is done as
    /// the well-known one that does not: the low seven bits of each byte with the high bit lent to them, and the
    /// high bits by exclusive or.
    #[inline(always)]
    fn signed8(g: u64, s: u8, out: &mut [i8]) {
        let m = SIGN_BYTES[usize::from(s)];
        let x = g ^ m;
        put8(((x | HIGH) - (m & !HIGH)) ^ ((x ^ !m) & HIGH), out);
    }

    /// The eight values of an IQ1 group, written to `out`: `8 g + delta` for each byte of the grid entry `g` (-1, 0
    /// or 1), `delta` being 1 or -1.
    ///
    /// In one word, as [`signed8`]: `8 g` is each byte shifted by three (its low five bits, so that none moves into
    /// the next byte), and the addition of `delta` to every byte is the one that carries nothing between bytes.
    #[inline(always)]
    fn eighths(g: u64, delta: i8, out: &mut [i8]) {
        let x = (g & 0x1F1F_1F1F_1F1F_1F1F) << 3;
        let y = u64::from(delta as u8) * 0x0101_0101_0101_0101;
        put8(((x & !HIGH) + (y & !HIGH)) ^ ((x ^ y) & HIGH), out);
    }

    /// Four groups at once, 32 values written to `out`: group l is [`signed8`] of `g[l]` with byte l of `s` (the
    /// lowest first) as its sign byte. With the CPU's registers where it has them (AVX2: all 32 in one; NEON: 16),
    /// which give the same bytes: a test compares them for every sign byte.
    #[inline(always)]
    fn signed32(g: [u64; 4], s: u32, out: &mut [i8]) {
        let out: &mut [i8; 32] = (&mut out[..32]).try_into().expect("32 values");
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2 (just checked).
            return unsafe { x86::signed32(g, s, out) };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: the CPU has NEON (just checked).
            return unsafe { arm::signed32(g, s, out) };
        }
        for (l, &g) in g.iter().enumerate() {
            signed8(g, (s >> (8 * l)) as u8, &mut out[8 * l..]);
        }
    }

    /// [`signed32`] with each group's sign byte given by its 7-bit code: group l is [`signed8`] of `g[l]` with
    /// `KSIGNS_IQ2XS[k[l]]`. With the CPU's registers, the bytes are multiplied by [`KSIGN_FACTORS`]' words.
    #[inline(always)]
    fn keyed32(g: [u64; 4], k: [usize; 4], out: &mut [i8]) {
        let out: &mut [i8; 32] = (&mut out[..32]).try_into().expect("32 values");
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let factors = [KSIGN_FACTORS[k[0]], KSIGN_FACTORS[k[1]], KSIGN_FACTORS[k[2]], KSIGN_FACTORS[k[3]]];
            // SAFETY: the CPU has AVX2 (just checked).
            return unsafe { x86::times32(g, factors, out) };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            let factors = [KSIGN_FACTORS[k[0]], KSIGN_FACTORS[k[1]], KSIGN_FACTORS[k[2]], KSIGN_FACTORS[k[3]]];
            // SAFETY: the CPU has NEON (just checked).
            return unsafe { arm::times32(g, factors, out) };
        }
        for (l, (&g, &k)) in g.iter().zip(&k).enumerate() {
            signed8(g, KSIGNS_IQ2XS[k], &mut out[8 * l..]);
        }
    }

    /// Four IQ1 groups at once, 32 values written to `out`: group l is [`eighths`] of `g[l]` with `delta[l]`. With
    /// the CPU's registers where it has them, as [`signed32`].
    #[inline(always)]
    fn eighths32(g: [u64; 4], delta: [i8; 4], out: &mut [i8]) {
        let out: &mut [i8; 32] = (&mut out[..32]).try_into().expect("32 values");
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2 (just checked).
            return unsafe { x86::eighths32(g, delta, out) };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: the CPU has NEON (just checked).
            return unsafe { arm::eighths32(g, delta, out) };
        }
        for (l, (&g, &delta)) in g.iter().zip(&delta).enumerate() {
            eighths(g, delta, &mut out[8 * l..]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    mod x86 {
        use std::arch::x86_64::*;

        /// Four 64-bit words as 32 bytes, word 0 lowest.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn words(g: [u64; 4]) -> __m256i {
            _mm256_set_epi64x(g[3] as i64, g[2] as i64, g[1] as i64, g[0] as i64)
        }

        /// [`super::signed32`] with AVX2.
        #[inline]
        #[target_feature(enable = "avx2")]
        pub(super) fn signed32(g: [u64; 4], s: u32, out: &mut [i8; 32]) {
            // Sign byte l in each of bytes 8 l .. 8 l + 8 (the byte shuffle works within each half of the register,
            // and every half holds the four sign bytes), then bit j of it picked out in byte 8 l + j.
            let places = _mm256_set_epi64x(0x0303_0303_0303_0303, 0x0202_0202_0202_0202, 0x0101_0101_0101_0101, 0);
            let signs = _mm256_shuffle_epi8(_mm256_set1_epi32(s as i32), places);
            let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
            let negative = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit), bit);
            // -1 where the bit is set and 1 where it is clear; the sign instruction negates a byte where its second
            // operand is negative and keeps it where that is positive.
            let v = _mm256_sign_epi8(words(g), _mm256_or_si256(negative, _mm256_set1_epi8(1)));
            // SAFETY: `out` is 32 writable bytes; the store needs no alignment.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), v) };
        }

        /// [`super::keyed32`] with AVX2: each byte of `g` with the sign of its byte of `factors` (1 or -1).
        #[inline]
        #[target_feature(enable = "avx2")]
        pub(super) fn times32(g: [u64; 4], factors: [u64; 4], out: &mut [i8; 32]) {
            let v = _mm256_sign_epi8(words(g), words(factors));
            // SAFETY: `out` is 32 writable bytes; the store needs no alignment.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), v) };
        }

        /// [`super::eighths32`] with AVX2.
        #[inline]
        #[target_feature(enable = "avx2")]
        pub(super) fn eighths32(g: [u64; 4], delta: [i8; 4], out: &mut [i8; 32]) {
            let every = |delta: i8| u64::from(delta as u8) * 0x0101_0101_0101_0101;
            let delta = words([every(delta[0]), every(delta[1]), every(delta[2]), every(delta[3])]);
            // `8 g`: there is no shift of bytes, so 16 bits are shifted and the three bits that came in from the
            // byte below are cleared.
            let eight = _mm256_and_si256(_mm256_slli_epi16::<3>(words(g)), _mm256_set1_epi8(0xF8_u8 as i8));
            // SAFETY: `out` is 32 writable bytes; the store needs no alignment.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), _mm256_add_epi8(eight, delta)) };
        }
    }

    #[cfg(target_arch = "aarch64")]
    mod arm {
        use std::arch::aarch64::*;

        /// Words `2 half` and `2 half + 1` of `g` as 16 signed bytes, the first word lowest.
        #[inline]
        #[target_feature(enable = "neon")]
        fn words(g: [u64; 4], half: usize) -> int8x16_t {
            vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(g[2 * half]), vcreate_u64(g[2 * half + 1])))
        }

        /// [`super::signed32`] with NEON, 16 values at a time.
        #[inline]
        #[target_feature(enable = "neon")]
        pub(super) fn signed32(g: [u64; 4], s: u32, out: &mut [i8; 32]) {
            const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
            // SAFETY: `BITS` is 16 readable bytes.
            let bit = unsafe { vld1q_u8(BITS.as_ptr()) };
            let signs = s.to_le_bytes();
            for half in 0..2 {
                let v = words(g, half);
                // A group's sign byte in each of its eight bytes, and bit j of it tested in byte j.
                let negative = vtstq_u8(vcombine_u8(vdup_n_u8(signs[2 * half]), vdup_n_u8(signs[2 * half + 1])), bit);
                let v = vbslq_s8(negative, vnegq_s8(v), v);
                // SAFETY: `out` is 32 writable bytes, 16 from `16 * half`.
                unsafe { vst1q_s8(out.as_mut_ptr().add(16 * half), v) };
            }
        }

        /// [`super::keyed32`] with NEON, 16 values at a time: each byte of `g` times its byte of `factors` (1 or -1).
        #[inline]
        #[target_feature(enable = "neon")]
        pub(super) fn times32(g: [u64; 4], factors: [u64; 4], out: &mut [i8; 32]) {
            for half in 0..2 {
                let v = vmulq_s8(words(g, half), words(factors, half));
                // SAFETY: `out` is 32 writable bytes, 16 from `16 * half`.
                unsafe { vst1q_s8(out.as_mut_ptr().add(16 * half), v) };
            }
        }

        /// [`super::eighths32`] with NEON, 16 values at a time.
        #[inline]
        #[target_feature(enable = "neon")]
        pub(super) fn eighths32(g: [u64; 4], delta: [i8; 4], out: &mut [i8; 32]) {
            for half in 0..2 {
                let delta = vcombine_s8(vdup_n_s8(delta[2 * half]), vdup_n_s8(delta[2 * half + 1]));
                let v = vaddq_s8(vshlq_n_s8::<3>(words(g, half)), delta);
                // SAFETY: `out` is 32 writable bytes, 16 from `16 * half`.
                unsafe { vst1q_s8(out.as_mut_ptr().add(16 * half), v) };
            }
        }
    }

    #[inline(always)]
    pub(crate) fn iq2xxs(b: &[u8]) -> Signed16 {
        let (mut w, mut sc) = ([0i8; 256], [0i32; 16]);
        for ib in 0..8 {
            let (a0, a1) = (u32_at(b, 2 + 8 * ib), u32_at(b, 6 + 8 * ib));
            sc[2 * ib] = 2 * (a1 >> 28) as i32 + 1;
            sc[2 * ib + 1] = sc[2 * ib];
            let g = |l: usize| IQ2XXS_GRID[((a0 >> (8 * l)) & 0xFF) as usize];
            let k = |l: usize| ((a1 >> (7 * l)) & 127) as usize;
            keyed32([g(0), g(1), g(2), g(3)], [k(0), k(1), k(2), k(3)], &mut w[32 * ib..]);
        }
        (f16_at(b, 0) * 0.125, sc, w)
    }

    /// IQ2_XS and IQ2_S share their scales: byte `ib` of `scales`, the low nibble for values 0..16 of sub-block
    /// ib and the high for 16..32.
    #[inline(always)]
    fn scales16(sc_bytes: &[u8]) -> [i32; 16] {
        std::array::from_fn(|i| 2 * i32::from((sc_bytes[i / 2] >> (4 * (i % 2))) & 0xF) + 1)
    }

    #[inline(always)]
    pub(crate) fn iq2xs(b: &[u8]) -> Signed16 {
        let mut w = [0i8; 256];
        for ib in 0..8 {
            let v = |l: usize| u16_at(b, 2 + 2 * (4 * ib + l));
            let g = |l: usize| IQ2XS_GRID[(v(l) & 511) as usize];
            let k = |l: usize| (v(l) >> 9) as usize;
            keyed32([g(0), g(1), g(2), g(3)], [k(0), k(1), k(2), k(3)], &mut w[32 * ib..]);
        }
        (f16_at(b, 0) * 0.125, scales16(&b[66..74]), w)
    }

    #[inline(always)]
    pub(crate) fn iq2s(b: &[u8]) -> Signed16 {
        let (qs, signs, qh) = (&b[2..34], &b[34..66], &b[66..74]);
        let mut w = [0i8; 256];
        for ib in 0..8 {
            let g = |l: usize| IQ2S_GRID[usize::from(qs[4 * ib + l]) | ((usize::from(qh[ib]) << (8 - 2 * l)) & 0x300)];
            signed32([g(0), g(1), g(2), g(3)], u32_at(signs, 4 * ib), &mut w[32 * ib..]);
        }
        (f16_at(b, 0) * 0.125, scales16(&b[74..82]), w)
    }

    #[inline(always)]
    pub(crate) fn iq3xxs(b: &[u8]) -> Signed16 {
        let qs = &b[2..66];
        let (mut w, mut sc) = ([0i8; 256], [0i32; 16]);
        for ib in 0..8 {
            let a = u32_at(b, 66 + 4 * ib);
            sc[2 * ib] = 2 * (a >> 28) as i32 + 1;
            sc[2 * ib + 1] = sc[2 * ib];
            let k = |l: usize| ((a >> (7 * l)) & 127) as usize;
            // Two entries of four values a group: the first takes the sign byte's low bits, the second its high bits.
            let g = |l: usize| {
                let g1 = IQ3XXS_GRID[usize::from(qs[8 * ib + 2 * l])];
                let g2 = IQ3XXS_GRID[usize::from(qs[8 * ib + 2 * l + 1])];
                u64::from(g1) | (u64::from(g2) << 32)
            };
            keyed32([g(0), g(1), g(2), g(3)], [k(0), k(1), k(2), k(3)], &mut w[32 * ib..]);
        }
        (f16_at(b, 0) * 0.25, sc, w)
    }

    #[inline(always)]
    pub(crate) fn iq3s(b: &[u8]) -> Signed16 {
        let (qs, qh, signs, scales) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
        let (mut w, mut sc) = ([0i8; 256], [0i32; 16]);
        for ib in 0..8 {
            sc[2 * ib] = 1 + 2 * i32::from((scales[ib / 2] >> (4 * (ib % 2))) & 0xF);
            sc[2 * ib + 1] = sc[2 * ib];
            let h = usize::from(qh[ib]);
            let g = |l: usize| {
                let g1 = IQ3S_GRID[usize::from(qs[8 * ib + 2 * l]) | ((h << (8 - 2 * l)) & 256)];
                let g2 = IQ3S_GRID[usize::from(qs[8 * ib + 2 * l + 1]) | ((h << (7 - 2 * l)) & 256)];
                u64::from(g1) | (u64::from(g2) << 32)
            };
            signed32([g(0), g(1), g(2), g(3)], u32_at(signs, 4 * ib), &mut w[32 * ib..]);
        }
        (f16_at(b, 0), sc, w)
    }

    #[inline(always)]
    pub(crate) fn iq1s(b: &[u8]) -> Signed16 {
        let qs = &b[2..34];
        let (mut w, mut sc) = ([0i8; 256], [0i32; 16]);
        for ib in 0..8 {
            let h = u16_at(b, 34 + 2 * ib);
            sc[2 * ib] = 2 * ((h >> 12) & 7) as i32 + 1;
            sc[2 * ib + 1] = sc[2 * ib];
            let delta: i8 = if h & 0x8000 != 0 { -1 } else { 1 };
            let g = |l: usize| IQ1S_GRID[usize::from(qs[4 * ib + l]) | ((((h >> (3 * l)) & 7) as usize) << 8)];
            eighths32([g(0), g(1), g(2), g(3)], [delta; 4], &mut w[32 * ib..]);
        }
        (f16_at(b, 0) * 0.125, sc, w)
    }

    #[inline(always)]
    pub(crate) fn iq1m(b: &[u8]) -> Signed16 {
        let (qs, qh) = (&b[0..32], &b[32..48]);
        let words: [u32; 4] = std::array::from_fn(|k| u16_at(b, 48 + 2 * k));
        let bits = (words[0] >> 12) | ((words[1] >> 8) & 0x00F0) | ((words[2] >> 4) & 0x0F00) | (words[3] & 0xF000);
        let d = super::half_to_f32(bits as u16);
        let (mut w, mut sc) = ([0i8; 256], [0i32; 16]);
        for ib in 0..8 {
            let word = words[ib / 2];
            sc[2 * ib] = 2 * ((word >> (6 * (ib % 2))) & 7) as i32 + 1;
            sc[2 * ib + 1] = 2 * ((word >> (6 * (ib % 2) + 3)) & 7) as i32 + 1;
            let (q, h) = (&qs[4 * ib..4 * ib + 4], &qh[2 * ib..2 * ib + 2]);
            let index = [
                usize::from(q[0]) | ((usize::from(h[0]) << 8) & 0x700),
                usize::from(q[1]) | ((usize::from(h[0]) << 4) & 0x700),
                usize::from(q[2]) | ((usize::from(h[1]) << 8) & 0x700),
                usize::from(q[3]) | ((usize::from(h[1]) << 4) & 0x700),
            ];
            let delta = [h[0] & 0x08, h[0] & 0x80, h[1] & 0x08, h[1] & 0x80].map(|bit| if bit != 0 { -1i8 } else { 1 });
            let g = |l: usize| IQ1S_GRID[index[l]];
            eighths32([g(0), g(1), g(2), g(3)], delta, &mut w[32 * ib..]);
        }
        (d * 0.125, sc, w)
    }

    /// `trit` of `quant::small`: digit n of a byte of TQ1_0, -1, 0 or 1.
    #[inline(always)]
    fn trit(byte: u8, n: usize) -> i8 {
        const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];
        // `(byte * 3^n) & 0xFF` is the multiplication of bytes that wraps.
        let q = byte.wrapping_mul(POW3[n]);
        ((u16::from(q) * 3) >> 8) as i8 - 1
    }

    /// TQ1_0 (`quant::small::dequant_tq1_0`): value `32 n + k` (n < 5, k < 32) is digit n of byte k, `160 + 16 n +
    /// k` (k < 16) digit n of byte 32 + k, `240 + 4 n + k` (n < 4, k < 4) digit n of byte 48 + k; `d` at 52.
    #[inline(always)]
    pub(crate) fn tq1_0(b: &[u8]) -> Signed16 {
        let mut w = [0i8; 256];
        // Digit n of a run's bytes, for every byte of the run, then digit n + 1: loops the compiler can take many
        // bytes of at a time.
        let (first, rest) = w.split_at_mut(160);
        let (second, third) = rest.split_at_mut(80);
        for n in 0..5 {
            for (v, &byte) in first[32 * n..32 * n + 32].iter_mut().zip(&b[0..32]) {
                *v = trit(byte, n);
            }
            for (v, &byte) in second[16 * n..16 * n + 16].iter_mut().zip(&b[32..48]) {
                *v = trit(byte, n);
            }
        }
        for n in 0..4 {
            for (v, &byte) in third[4 * n..4 * n + 4].iter_mut().zip(&b[48..52]) {
                *v = trit(byte, n);
            }
        }
        (f16_at(b, 52), [1; 16], w)
    }

    /// TQ2_0 (`quant::small::dequant_tq2_0`): value `128 h + 32 l + m` is `((qs[32 h + m] >> 2 l) & 3) - 1`; `d` at 64.
    #[inline(always)]
    pub(crate) fn tq2_0(b: &[u8]) -> Signed16 {
        let mut w = [0i8; 256];
        for h in 0..2 {
            for l in 0..4 {
                for (v, &byte) in w[128 * h + 32 * l..128 * h + 32 * l + 32].iter_mut().zip(&b[32 * h..32 * h + 32]) {
                    *v = ((byte >> (2 * l)) & 3) as i8 - 1;
                }
            }
        }
        (f16_at(b, 64), [1; 16], w)
    }

    /// The formats of one or two bits a value with a single scale (Q1_0, Q2_0 and the PrismML fork's four), each as
    /// that scale and a signed byte a value: for `quant::simd`'s decoders in registers, so compiled only for the
    /// processors that have those.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
    pub(crate) mod single {
        use super::{HIGH, f16_at, put8, signed32, trit};

        /// One in each byte of a word.
        const ONES: u64 = 0x0101_0101_0101_0101;

        /// `N / 8` bytes of bits as `N` values: bit j of byte k (the least significant first) is value `8 k + j`, 1 where
        /// it is set and -1 where it is clear. 32 values a step: ones, negated where the bit is clear ([`signed32`]).
        #[inline(always)]
        fn bits<const N: usize>(qs: &[u8]) -> [i8; N] {
            let mut w = [0i8; N];
            for (four, out) in qs.as_chunks::<4>().0.iter().zip(w.as_chunks_mut::<32>().0) {
                signed32([ONES; 4], !u32::from_le_bytes(*four), out);
            }
            w
        }

        /// `N / 4` bytes of 2-bit codes as `N` values: code j of byte k (the least significant first) is value
        /// `4 k + j`, the code itself, or the code less one with `less_one`.
        #[inline(always)]
        fn two_bit<const N: usize>(qs: &[u8], less_one: bool) -> [i8; N] {
            let mut w = [0i8; N];
            for (two, out) in qs.as_chunks::<2>().0.iter().zip(w.as_chunks_mut::<8>().0) {
                // The eight codes of 16 bits, each moved to a byte of its own in one word: the two bytes apart, then
                // the halves of each, then the codes of each half.
                let x = u64::from(u16::from_le_bytes(*two));
                let x = (x | (x << 24)) & 0x0000_00FF_0000_00FF;
                let x = (x | (x << 12)) & 0x000F_000F_000F_000F;
                let x = (x | (x << 6)) & 0x0303_0303_0303_0303;
                // `code - 1` in every byte at once: with its high bit lent to it, no byte borrows from the next.
                put8(if less_one { ((x | HIGH) - ONES) ^ HIGH } else { x }, out);
            }
            w
        }

        /// Q1_0 (`quant::small::dequant_q1_0`): `d` at byte 0, then 128 bits; value j is `d` where bit j is set and
        /// `-d` where it is clear, which is `w[j] as f32 * d` with `w[j]` 1 or -1.
        #[inline(always)]
        pub(crate) fn q1_0(b: &[u8]) -> (f32, [i8; 128]) {
            (f16_at(b, 0), bits(&b[2..18]))
        }

        /// PQ1_0 (`quant::prism::dequant_pq1_0`): Q1_0 with 64 values a block.
        #[inline(always)]
        pub(crate) fn pq1_0(b: &[u8]) -> (f32, [i8; 64]) {
            (f16_at(b, 0), bits(&b[2..10]))
        }

        /// Q2_0 (`quant::small::dequant_q2_0`): `d` at byte 0, then 64 codes; value j is `(code - 1) as f32 * d`.
        #[inline(always)]
        pub(crate) fn q2_0(b: &[u8]) -> (f32, [i8; 64]) {
            (f16_at(b, 0), two_bit(&b[2..18], true))
        }

        /// PQ2_0 (`quant::prism::dequant_pq2_0`): Q2_0 with 128 values a block.
        #[inline(always)]
        pub(crate) fn pq2_0(b: &[u8]) -> (f32, [i8; 128]) {
            (f16_at(b, 0), two_bit(&b[2..34], true))
        }

        /// PQ2_0M (`quant::prism::dequant_pq2_0m`): `d` at byte 0 and `m` at byte 2, then 128 codes; value j is
        /// `m + code as f32 * d`. Returns `d`, `m` and the codes.
        #[inline(always)]
        pub(crate) fn pq2_0m(b: &[u8]) -> (f32, f32, [i8; 128]) {
            (f16_at(b, 0), f16_at(b, 2), two_bit(&b[4..36], false))
        }

        /// PTQ1_0 (`quant::prism::dequant_ptq1_0`): TQ1_0's trits in shorter runs. Value `16 n + k` (n < 5, k < 16) is
        /// digit n of byte k, `80 + 8 n + k` (k < 8) digit n of byte 16 + k, `120 + 2 n + k` (n < 4, k < 2) digit n of
        /// byte 24 + k; `d` at 26; value j is `trit as f32 * d`.
        #[inline(always)]
        pub(crate) fn ptq1_0(b: &[u8]) -> (f32, [i8; 128]) {
            let mut w = [0i8; 128];
            let (first, rest) = w.split_at_mut(80);
            let (second, third) = rest.split_at_mut(40);
            for n in 0..5 {
                for (v, &byte) in first[16 * n..16 * n + 16].iter_mut().zip(&b[0..16]) {
                    *v = trit(byte, n);
                }
                for (v, &byte) in second[8 * n..8 * n + 8].iter_mut().zip(&b[16..24]) {
                    *v = trit(byte, n);
                }
            }
            for n in 0..4 {
                for (v, &byte) in third[2 * n..2 * n + 2].iter_mut().zip(&b[24..26]) {
                    *v = trit(byte, n);
                }
            }
            (f16_at(b, 26), w)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Four groups at once, by whatever this CPU does it with, are the four groups one at a time: every sign
        /// byte in every place, with grid bytes at the ends of their ranges, and both deltas in every place.
        #[test]
        fn four_groups_at_once_are_the_groups_one_by_one() {
            let grids = [0u64, 0x3F3F_3F3F_3F3F_3F3F, 0x0001_3F00_2B08_1900, 0x3E04_0C14_1C24_2C34];
            for place in 0..4 {
                for sign in 0..=255u8 {
                    let g: [u64; 4] = std::array::from_fn(|l| grids[(l + usize::from(sign)) % 4]);
                    // The byte under test in one place, and its complement and two others in the rest.
                    let mut signs = [!sign, sign.rotate_left(3), 0xA5, sign ^ 0x0F];
                    signs[place] = sign;
                    let (mut got, mut want) = ([0i8; 32], [0i8; 32]);
                    signed32(g, u32::from_le_bytes(signs), &mut got);
                    for l in 0..4 {
                        signed8(g[l], signs[l], &mut want[8 * l..]);
                    }
                    assert_eq!(got, want, "signs {signs:02x?}");
                }
            }
            // Every sign code in every place.
            for place in 0..4 {
                for code in 0..128usize {
                    let g: [u64; 4] = std::array::from_fn(|l| grids[(l + code) % 4]);
                    let mut k = [127 - code, (code * 5) % 128, 0x55, code ^ 0x0F];
                    k[place] = code;
                    let (mut got, mut want) = ([0i8; 32], [0i8; 32]);
                    keyed32(g, k, &mut got);
                    for l in 0..4 {
                        signed8(g[l], KSIGNS_IQ2XS[k[l]], &mut want[8 * l..]);
                    }
                    assert_eq!(got, want, "sign codes {k:?}");
                }
            }
            let ones = [0u64, 0x01FF_0001_FF00_01FF, 0xFFFF_FFFF_FFFF_FFFF, 0x0101_0101_0101_0101];
            for deltas in 0..16u8 {
                let delta: [i8; 4] = std::array::from_fn(|l| if (deltas >> l) & 1 != 0 { -1 } else { 1 });
                let g: [u64; 4] = std::array::from_fn(|l| ones[(l + usize::from(deltas)) % 4]);
                let (mut got, mut want) = ([0i8; 32], [0i8; 32]);
                eighths32(g, delta, &mut got);
                for l in 0..4 {
                    eighths(g[l], delta[l], &mut want[8 * l..]);
                }
                assert_eq!(got, want, "deltas {delta:?}");
            }
        }

        /// The formats with a single scale, read as a scale and a signed byte a value, are their dequantisers'
        /// values to the bit: `w as f32 * d` (for PQ2_0M `m + w as f32 * d`), on blocks of every byte value.
        #[test]
        fn the_single_scale_formats_are_their_dequantisers() {
            use crate::quant::{prism, small};
            // Every byte value somewhere in a block, differently placed in each of 97 blocks; the scales (and
            // PQ2_0M's minimum) overwritten by numbers, since a NaN's bits are not defined (crate docs).
            let block = |len: usize, seed: usize, scales: &[usize]| -> Vec<u8> {
                let mut b: Vec<u8> = (0..len).map(|i| ((i * 37 + seed * 101 + (i * seed) % 7) % 256) as u8).collect();
                for (k, &at) in scales.iter().enumerate() {
                    let half = crate::dtype::f32_to_f16_bits(0.0625 * (1 + seed % 5) as f32 - 0.5 * k as f32);
                    b[at..at + 2].copy_from_slice(&half.to_le_bytes());
                }
                b
            };
            let same = |got: Vec<f32>, want: &[f32], name: &str, seed: usize| {
                for (i, (g, w)) in got.iter().zip(want).enumerate() {
                    assert_eq!(g.to_bits(), w.to_bits(), "{name}, block {seed}, value {i}: {g} against {w}");
                }
                assert_eq!(got.len(), want.len());
            };
            for seed in 0..97 {
                let mut want = [0.0f32; 128];
                let b = block(18, seed, &[0]);
                small::dequant_q1_0(&b, &mut want);
                let (d, w) = single::q1_0(&b);
                same(w.iter().map(|&w| f32::from(w) * d).collect(), &want, "Q1_0", seed);
                small::dequant_q2_0(&b, &mut want[..64]);
                let (d, w) = single::q2_0(&b);
                same(w.iter().map(|&w| f32::from(w) * d).collect(), &want[..64], "Q2_0", seed);
                let b = block(10, seed, &[0]);
                prism::dequant_pq1_0(&b, &mut want[..64]);
                let (d, w) = single::pq1_0(&b);
                same(w.iter().map(|&w| f32::from(w) * d).collect(), &want[..64], "PQ1_0", seed);
                let b = block(34, seed, &[0]);
                prism::dequant_pq2_0(&b, &mut want);
                let (d, w) = single::pq2_0(&b);
                same(w.iter().map(|&w| f32::from(w) * d).collect(), &want, "PQ2_0", seed);
                let b = block(36, seed, &[0, 2]);
                prism::dequant_pq2_0m(&b, &mut want);
                let (d, m, w) = single::pq2_0m(&b);
                same(w.iter().map(|&w| m + f32::from(w) * d).collect(), &want, "PQ2_0M", seed);
                let b = block(28, seed, &[26]);
                prism::dequant_ptq1_0(&b, &mut want);
                let (d, w) = single::ptq1_0(&b);
                same(w.iter().map(|&w| f32::from(w) * d).collect(), &want, "PTQ1_0", seed);
            }
        }

        /// The word-at-a-time sign and IQ1 arithmetic is the byte-at-a-time definition, for every sign byte and
        /// for grid bytes at the ends of their ranges (0, whose negation must stay 0 and lend nothing to its
        /// neighbour, and 127).
        #[test]
        fn a_group_in_one_word_is_the_group_byte_by_byte() {
            let grids =
                [0u64, 0x7F7F_7F7F_7F7F_7F7F, 0x0001_7F00_2B08_1900, 0x3E04_0C14_1C24_2C34, 0x7F00_7F00_007F_007F];
            for g in grids {
                for s in 0..=255u8 {
                    let mut got = [0i8; 8];
                    signed8(g, s, &mut got);
                    let bytes = g.to_le_bytes();
                    let want: [i8; 8] =
                        std::array::from_fn(|j| if (s >> j) & 1 != 0 { -(bytes[j] as i8) } else { bytes[j] as i8 });
                    assert_eq!(got, want, "grid {g:#018x}, signs {s:#04x}");
                }
            }
            // IQ1's bytes are -1, 0 and 1 in every arrangement of a few words.
            for g in [0u64, 0x01FF_0001_FF00_01FF, 0xFFFF_FFFF_FFFF_FFFF, 0x0101_0101_0101_0101, 0x00FF_0100_FF01_0001]
            {
                for delta in [1i8, -1] {
                    let mut got = [0i8; 8];
                    eighths(g, delta, &mut got);
                    let want: [i8; 8] = g.to_le_bytes().map(|byte| 8 * (byte as i8) + delta);
                    assert_eq!(got, want, "grid {g:#018x}, delta {delta}");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    /// Every half-precision float converts as `crate::dtype::f16_to_f32` converts it: all 65,536 bit patterns, the
    /// subnormal numbers, the infinities and every NaN among them.
    #[test]
    fn every_half_converts_as_the_library_does() {
        for h in 0..=u16::MAX {
            let (got, want) = (super::half_to_f32(h), crate::dtype::f16_to_f32(h.to_le_bytes()));
            assert_eq!(got.to_bits(), want.to_bits(), "{h:#06x}");
        }
    }
}
