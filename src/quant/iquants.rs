//! # IQ formats: lattice ("grid") quantisation
//!
//! The IQ formats ("importance quantisation") store groups of 4 or 8 elements
//! as an **index into a table** of common value patterns (a *grid*), plus sign bits and scales. The
//! grids are fixed tables of the formats, copied in [`crate::generated::ggml_tables`].
//!
//! Each grid entry is a u64 (8 values) or u32 (4 values) whose little-endian bytes are the values:
//! `IQ2XXS_GRID[1] = 0x080808080808082b` means the values `[0x2b, 8, 8, 8, 8, 8, 8, 8]`. The IQ1 grid
//! is the exception: its bytes are read as **signed** (-1, 0, +1).
//!
//! Signs: most IQ formats store 7 sign bits per group of 8 in a byte, and `KSIGNS_IQ2XS` expands a
//! 7-bit index into a sign byte whose 8th bit makes the count of minus signs even. Bit `j` of the
//! sign byte set means element `j` is negative (`super::sign`).
//!
//! IQ4_NL and IQ4_XS are different: they use a fixed non-linear 16-entry codebook (`KVALUES_IQ4NL`)
//! for 4-bit values, rather than a grid.
//!
//! Each type's block struct and its dequantisation, transcribed from the formats' reference C code with its
//! variable names.

// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-common.h (the block structs and grids), ggml/src/ggml-quants.c
// dequantize_row_*

use super::{f16_at, grid4, grid8, sign, u16_at, u32_at};
use crate::generated::ggml_tables::{
    IQ1M_DELTA, IQ1S_DELTA, IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
    KVALUES_IQ4NL,
};

/// IQ2_XXS: 66 bytes, `f16 d; u16 qs[32]`. 2.06 bits per element.
///
/// 8 groups of 32 elements. Each group is two u32 words `a0`, `a1`: the four bytes of `a0` index
/// `IQ2XXS_GRID` (8 values each), the low 28 bits of `a1` hold four 7-bit sign indices, and its top 4
/// bits a scale.
///
/// ```text
///   db = d * (0.5 + (a1 >> 28)) * 0.25
///   y  = db * grid[j] * sign
/// ```
pub fn dequant_iq2_xxs(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let mut out = 0;
    for ib in 0..8 {
        let a0 = u32_at(b, 2 + 8 * ib);
        let a1 = u32_at(b, 6 + 8 * ib);
        let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let g = grid8(&IQ2XXS_GRID, ((a0 >> (8 * l)) & 0xFF) as usize);
            let s = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
            for j in 0..8 {
                y[out] = db * f32::from(g[j]) * sign(s, j);
                out += 1;
            }
        }
    }
}

/// IQ2_XS: 74 bytes, `f16 d; u16 qs[32]; u8 scales[8]`. 2.31 bits per element.
///
/// Each u16 in `qs` is a 9-bit index into `IQ2XS_GRID` and a 7-bit sign index. Each group of 32 has
/// two 4-bit scales (one per 16 elements).
pub fn dequant_iq2_xs(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let sc = &b[66..74];
    let mut out = 0;
    for ib in 0..8 {
        let db = [d * (0.5 + f32::from(sc[ib] & 0xF)) * 0.25, d * (0.5 + f32::from(sc[ib] >> 4)) * 0.25];
        for l in 0..4 {
            let v = u16_at(b, 2 + 2 * (4 * ib + l));
            let g = grid8(&IQ2XS_GRID, usize::from(v & 511));
            let s = KSIGNS_IQ2XS[usize::from(v >> 9)];
            for j in 0..8 {
                y[out] = db[l / 2] * f32::from(g[j]) * sign(s, j);
                out += 1;
            }
        }
    }
}

/// IQ2_S: 82 bytes, `f16 d; u8 qs[64]; u8 qh[8]; u8 scales[8]`. 2.56 bits per element.
///
/// The first 32 bytes of `qs` are the low 8 bits of 10-bit `IQ2S_GRID` indices, the next 32 are full
/// sign bytes (no 7-bit trick), and `qh` holds the top 2 bits of each index.
pub fn dequant_iq2_s(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let qs = &b[2..34];
    let signs = &b[34..66];
    let qh = &b[66..74];
    let sc = &b[74..82];
    let mut out = 0;
    for ib in 0..8 {
        let db = [d * (0.5 + f32::from(sc[ib] & 0xF)) * 0.25, d * (0.5 + f32::from(sc[ib] >> 4)) * 0.25];
        for l in 0..4 {
            let index = usize::from(qs[4 * ib + l]) | ((usize::from(qh[ib]) << (8 - 2 * l)) & 0x300);
            let g = grid8(&IQ2S_GRID, index);
            let s = signs[4 * ib + l];
            for j in 0..8 {
                y[out] = db[l / 2] * f32::from(g[j]) * sign(s, j);
                out += 1;
            }
        }
    }
}

/// IQ3_XXS: 98 bytes, `f16 d; u8 qs[96]`. 3.06 bits per element.
///
/// `qs[0..64]` are indices into `IQ3XXS_GRID` (4 values each); `qs[64..96]` are eight u32 words, one
/// per group of 32, each holding four 7-bit sign indices and a 4-bit scale.
///
/// ```text
///   db = d * (0.5 + (a >> 28)) * 0.5
/// ```
pub fn dequant_iq3_xxs(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let qs = &b[2..66];
    let mut out = 0;
    for ib in 0..8 {
        let a = u32_at(b, 66 + 4 * ib);
        let db = d * (0.5 + (a >> 28) as f32) * 0.5;
        for l in 0..4 {
            let s = KSIGNS_IQ2XS[((a >> (7 * l)) & 127) as usize];
            let g1 = grid4(&IQ3XXS_GRID, usize::from(qs[8 * ib + 2 * l]));
            let g2 = grid4(&IQ3XXS_GRID, usize::from(qs[8 * ib + 2 * l + 1]));
            for j in 0..4 {
                y[out] = db * f32::from(g1[j]) * sign(s, j);
                out += 1;
            }
            for j in 0..4 {
                y[out] = db * f32::from(g2[j]) * sign(s, j + 4);
                out += 1;
            }
        }
    }
}

/// IQ3_S: 110 bytes, `f16 d; u8 qs[64]; u8 qh[8]; u8 signs[32]; u8 scales[4]`. 3.44 bits per element.
///
/// 9-bit indices into `IQ3S_GRID`: low 8 bits in `qs`, the 9th in `qh`. Full sign bytes. Each 4-bit
/// scale `s` gives a sub-block scale of `d * (1 + 2s)`.
pub fn dequant_iq3_s(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let qs = &b[2..66];
    let qh = &b[66..74];
    let signs = &b[74..106];
    let sc = &b[106..110];
    let (mut qi, mut si, mut hi, mut out) = (0, 0, 0, 0);
    for ib in (0..8).step_by(2) {
        for half in 0..2 {
            let db = d * (1 + 2 * i32::from((sc[ib / 2] >> (4 * half)) & 0xF)) as f32;
            let h = usize::from(qh[hi + half]);
            for l in 0..4 {
                let g1 = grid4(&IQ3S_GRID, usize::from(qs[qi + 2 * l]) | ((h << (8 - 2 * l)) & 256));
                let g2 = grid4(&IQ3S_GRID, usize::from(qs[qi + 2 * l + 1]) | ((h << (7 - 2 * l)) & 256));
                let s = signs[si + l];
                for j in 0..4 {
                    y[out] = db * f32::from(g1[j]) * sign(s, j);
                    out += 1;
                }
                for j in 0..4 {
                    y[out] = db * f32::from(g2[j]) * sign(s, j + 4);
                    out += 1;
                }
            }
            qi += 8;
            si += 4;
        }
        hi += 2;
    }
}

/// IQ1_S: 50 bytes, `f16 d; u8 qs[32]; u16 qh[8]`. 1.56 bits per element.
///
/// 11-bit indices into `IQ1S_GRID` (whose bytes are signed: -1, 0, +1): 8 bits in `qs`, 3 in `qh`.
/// Each `qh` word also holds a 3-bit scale and a sign for a small offset `delta`, added to every
/// value of the group:
///
/// ```text
///   dl    = d * (2 * ((h >> 12) & 7) + 1)
///   delta = -IQ1S_DELTA if h & 0x8000 else +IQ1S_DELTA      (IQ1S_DELTA = 0.125)
///   y     = dl * (grid[j] + delta)
/// ```
pub fn dequant_iq1_s(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let qs = &b[2..34];
    let mut out = 0;
    for ib in 0..8 {
        let h = u16_at(b, 34 + 2 * ib);
        let dl = d * (2 * i32::from((h >> 12) & 7) + 1) as f32;
        let delta = if h & 0x8000 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
        for l in 0..4 {
            let index = usize::from(qs[4 * ib + l]) | (usize::from((h >> (3 * l)) & 7) << 8);
            let g = grid8(&IQ1S_GRID, index);
            for j in 0..8 {
                y[out] = dl * (f32::from(g[j] as i8) + delta);
                out += 1;
            }
        }
    }
}

/// IQ1_M: 56 bytes, `u8 qs[32]; u8 qh[16]; u8 scales[8]`. 1.75 bits per element.
///
/// There is **no explicit `d` field**: the f16 super-block scale is assembled from the top 4 bits of
/// each of the four u16 scale words. Each group of 32 has two 3-bit scales, and each group of 8 its
/// own `delta` sign.
pub fn dequant_iq1_m(b: &[u8], y: &mut [f32]) {
    let qs = &b[0..32];
    let qh = &b[32..48];
    let sc: [u16; 4] = std::array::from_fn(|k| u16_at(b, 48 + 2 * k));
    let bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    let d = crate::dtype::f16_to_f32(bits.to_le_bytes());
    let mut out = 0;
    for ib in 0..8 {
        let word = sc[ib / 2];
        let dl1 = d * (2 * i32::from((word >> (6 * (ib % 2))) & 7) + 1) as f32;
        let dl2 = d * (2 * i32::from((word >> (6 * (ib % 2) + 3)) & 7) + 1) as f32;
        let q = &qs[4 * ib..4 * ib + 4];
        let h = &qh[2 * ib..2 * ib + 2];
        let index = [
            usize::from(q[0]) | ((usize::from(h[0]) << 8) & 0x700),
            usize::from(q[1]) | ((usize::from(h[0]) << 4) & 0x700),
            usize::from(q[2]) | ((usize::from(h[1]) << 8) & 0x700),
            usize::from(q[3]) | ((usize::from(h[1]) << 4) & 0x700),
        ];
        let delta_of = |bit_set: bool| if bit_set { -IQ1M_DELTA } else { IQ1M_DELTA };
        let delta = [
            delta_of(h[0] & 0x08 != 0),
            delta_of(h[0] & 0x80 != 0),
            delta_of(h[1] & 0x08 != 0),
            delta_of(h[1] & 0x80 != 0),
        ];
        for l in 0..4 {
            let g = grid8(&IQ1S_GRID, index[l]);
            let dl = if l < 2 { dl1 } else { dl2 };
            for j in 0..8 {
                y[out] = dl * (f32::from(g[j] as i8) + delta[l]);
                out += 1;
            }
        }
    }
}

/// IQ4_NL: 18 bytes, `f16 d; u8 qs[16]`. 4.5 bits per element.
///
/// Like Q4_0 (low nibble is element `j`, high nibble element `j + 16`), but each nibble indexes the
/// non-linear codebook `KVALUES_IQ4NL` instead of being used as a number.
pub fn dequant_iq4_nl(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    for j in 0..16 {
        y[j] = d * f32::from(KVALUES_IQ4NL[usize::from(b[2 + j] & 0xF)]);
        y[j + 16] = d * f32::from(KVALUES_IQ4NL[usize::from(b[2 + j] >> 4)]);
    }
}

/// IQ4_XS: 136 bytes, `f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128]`. 4.25 bits per element.
///
/// IQ4_NL's codebook in 256-element super-blocks, with a 6-bit scale (bias 32) per group of 32: the
/// low 4 bits in `scales_l`, the high 2 in `scales_h`.
pub fn dequant_iq4_xs(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let sh = u16_at(b, 2);
    let sl = &b[4..8];
    let qs = &b[8..136];
    for ib in 0..8 {
        let ls = i32::from((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (i32::from((sh >> (2 * ib)) & 3) << 4);
        let dl = d * (ls - 32) as f32;
        for j in 0..16 {
            y[32 * ib + j] = dl * f32::from(KVALUES_IQ4NL[usize::from(qs[16 * ib + j] & 0xF)]);
            y[32 * ib + j + 16] = dl * f32::from(KVALUES_IQ4NL[usize::from(qs[16 * ib + j] >> 4)]);
        }
    }
}
