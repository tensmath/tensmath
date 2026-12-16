//! The K types written: Q2_K, Q3_K, Q4_K, Q5_K and Q6_K, 256 values a block.
//!
//! Each finds a scale (and for Q2_K, Q4_K and Q5_K a minimum) for each sub-block with the searches of `search`,
//! stores those as small integers times one float16 `d` (and `dmin`), and then computes every level again from the
//! scales as stored, so that the levels fit what a reader will decode. A sub-block whose stored scale is 0 keeps the
//! levels of its search.
//!
//! The reference quantisers for Q2_K to Q6_K.

// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c quantize_row_q2_K_ref to quantize_row_q6_K_ref

use super::search::{
    F01, F005, FM09, GROUP_MAX_EPS, Loss, Qkx2, ksigma2, kweights, make_q3_quants, make_qkx2_quants, make_qkx3_quants,
    make_qp_quants, make_qx_quants, make_qx_quants_weighted,
};
use super::{clamp, f16round, nearest_int, pack_f16};
use crate::quant::kquants::scale_min_k4;

/// The low two bits of 256 levels, four a byte: element j + l, j + l + 32, j + l + 64 and j + l + 96 of each 128 at
/// bits 0, 2, 4 and 6 of byte l (Q2_K and Q3_K).
fn two_bit_levels(levels: &[i32; 256]) -> [u8; 64] {
    let mut qs = [0u8; 64];
    for (h, j) in [0, 128].into_iter().enumerate() {
        for l in 0..32 {
            let q = |k: usize| (levels[j + l + 32 * k] as u8) << (2 * k);
            qs[32 * h + l] = q(0) | q(1) | q(2) | q(3);
        }
    }
    qs
}

/// Q2_K, 256 values to 84 bytes: sixteen sub-blocks of 16, each `make_qkx2_quants(16, 3)` with weights |x|, a minimum
/// and absolute error; 4-bit scales and minimums (low and high nibble of `scales[j]`) as fractions of the largest.
///
/// The reference quantiser for Q2_K.
pub fn q2_k(x: &[f32; 256]) -> [u8; 84] {
    let search = Qkx2 { nmax: 3, rmin: -0.5, rdelta: F01, nstep: 15, loss: Loss::Absolute };
    let (mut sc, mut mins) = ([0.0f32; 16], [0.0f32; 16]);
    let mut levels = [0i32; 256];
    let (mut max_scale, mut max_min) = (0.0f32, 0.0f32);
    for j in 0..16 {
        let xb = &x[16 * j..16 * j + 16];
        let weights: Vec<f32> = xb.iter().map(|v| v.abs()).collect();
        let (s, m) = make_qkx2_quants(&search, xb, &weights, &mut levels[16 * j..16 * j + 16]);
        sc[j] = s;
        mins[j] = m;
        if s > max_scale {
            max_scale = s;
        }
        if m > max_min {
            max_min = m;
        }
    }
    let mut sb = [0u8; 16];
    let (mut d, mut dmin) = (0.0f32, 0.0f32);
    if max_scale > 0.0 {
        let isc = 15.0 / max_scale;
        for j in 0..16 {
            sb[j] = nearest_int(isc * sc[j]) as u8;
        }
        d = max_scale / 15.0;
    }
    if max_min > 0.0 {
        let imn = 15.0 / max_min;
        for j in 0..16 {
            sb[j] |= (nearest_int(imn * mins[j]) << 4) as u8;
        }
        dmin = max_min / 15.0;
    }
    for j in 0..16 {
        let dd = f16round(d) * f32::from(sb[j] & 0xF);
        if dd == 0.0 {
            continue;
        }
        let dm = f16round(dmin) * f32::from(sb[j] >> 4);
        for ii in 0..16 {
            levels[16 * j + ii] = clamp(nearest_int((x[16 * j + ii] + dm) / dd), 0, 3);
        }
    }
    let mut b = [0u8; 84];
    b[..16].copy_from_slice(&sb);
    b[16..80].copy_from_slice(&two_bit_levels(&levels));
    b[80..82].copy_from_slice(&pack_f16(d));
    b[82..84].copy_from_slice(&pack_f16(dmin));
    b
}

/// Q3_K, 256 values to 110 bytes: sixteen sub-blocks of 16, each `make_q3_quants(16, 4)`; signed 6-bit scales as
/// fractions of the one of largest magnitude (low nibbles in `scales[0..8]`, the high two bits in `scales[8..12]`);
/// the levels' bit 2 in `hmask`, their low two bits in `qs`.
///
/// The reference quantiser for Q3_K.
pub fn q3_k(x: &[f32; 256]) -> [u8; 110] {
    let mut sc = [0.0f32; 16];
    let mut levels = [0i32; 256];
    let (mut max_scale, mut amax) = (0.0f32, 0.0f32);
    for j in 0..16 {
        let s = make_q3_quants(4, &x[16 * j..16 * j + 16], &mut levels[16 * j..16 * j + 16]);
        sc[j] = s;
        if s.abs() > amax {
            amax = s.abs();
            max_scale = s;
        }
    }
    let mut sb = [0u8; 12];
    let mut d = 0.0f32;
    if max_scale != 0.0 {
        let isc = -32.0 / max_scale;
        for j in 0..16 {
            // The C int8_t of the rounded value, then clamped.
            let l = i32::from(nearest_int(isc * sc[j]) as i8);
            let l = (clamp(l, -32, 31) + 32) as u8;
            if j < 8 {
                sb[j] = l & 0xF;
            } else {
                sb[j - 8] |= (l & 0xF) << 4;
            }
            sb[j % 4 + 8] |= (l >> 4) << (2 * (j / 4));
        }
        d = 1.0 / isc;
    }
    for j in 0..16 {
        let s = if j < 8 { sb[j] & 0xF } else { sb[j - 8] >> 4 };
        let s = i32::from(s | (((sb[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)) - 32;
        let dd = f16round(d) * s as f32;
        if dd == 0.0 {
            continue;
        }
        for ii in 0..16 {
            levels[16 * j + ii] = clamp(nearest_int(x[16 * j + ii] / dd), -4, 3) + 4;
        }
    }
    let mut hmask = [0u8; 32];
    for j in 0..256 {
        if levels[j] > 3 {
            hmask[j % 32] |= 1 << (j / 32);
            levels[j] -= 4;
        }
    }
    let mut b = [0u8; 110];
    b[..32].copy_from_slice(&hmask);
    b[32..96].copy_from_slice(&two_bit_levels(&levels));
    b[96..108].copy_from_slice(&sb);
    b[108..110].copy_from_slice(&pack_f16(d));
    b
}

/// What Q4_K and Q5_K share: eight sub-blocks of 32, each `make_qkx2_quants(32, nmax)` with weights `sqrt(mean x^2) +
/// |x|` and squared error; 6-bit scales and minimums as fractions of the largest, packed as `scale_min_k4` reads
/// them; then the levels from the stored scales. Returns `d`, `dmin`, the 12 scale bytes and the levels.
fn scales_and_mins(x: &[f32; 256], search: &Qkx2) -> (f32, f32, [u8; 12], [i32; 256]) {
    let (mut sc, mut mins) = ([0.0f32; 8], [0.0f32; 8]);
    let mut levels = [0i32; 256];
    let (mut max_scale, mut max_min) = (0.0f32, 0.0f32);
    for j in 0..8 {
        let xb = &x[32 * j..32 * j + 32];
        let sx2 = xb.iter().fold(0.0f32, |s, v| s + v * v);
        let av = (sx2 / 32.0).sqrt();
        let weights: Vec<f32> = xb.iter().map(|v| av + v.abs()).collect();
        let (s, m) = make_qkx2_quants(search, xb, &weights, &mut levels[32 * j..32 * j + 32]);
        sc[j] = s;
        mins[j] = m;
        if s > max_scale {
            max_scale = s;
        }
        if m > max_min {
            max_min = m;
        }
    }
    let inv_s = if max_scale > 0.0 { 63.0 / max_scale } else { 0.0 };
    let inv_m = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
    let mut sb = [0u8; 12];
    for j in 0..8 {
        // The C uint8_t of the rounded value, then at most 63.
        let ls = (nearest_int(inv_s * sc[j]) as u8).min(63);
        let lm = (nearest_int(inv_m * mins[j]) as u8).min(63);
        if j < 4 {
            sb[j] = ls;
            sb[j + 4] = lm;
        } else {
            sb[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
            sb[j - 4] |= (ls >> 4) << 6;
            sb[j] |= (lm >> 4) << 6;
        }
    }
    let d = max_scale / 63.0;
    let dmin = max_min / 63.0;
    for j in 0..8 {
        let (s, m) = scale_min_k4(j, &sb);
        let dd = f16round(d) * f32::from(s);
        if dd == 0.0 {
            continue;
        }
        let dm = f16round(dmin) * f32::from(m);
        for ii in 0..32 {
            levels[32 * j + ii] = clamp(nearest_int((x[32 * j + ii] + dm) / dd), 0, search.nmax);
        }
    }
    (d, dmin, sb, levels)
}

/// Q4_K, 256 values to 144 bytes: `scales_and_mins` with levels 0..15 (rmin -1, 20 steps); element j + l of each 64
/// in the low nibble of byte l, j + l + 32 in the high one.
///
/// The reference quantiser for Q4_K.
pub fn q4_k(x: &[f32; 256]) -> [u8; 144] {
    let search = Qkx2 { nmax: 15, rmin: -1.0, rdelta: F01, nstep: 20, loss: Loss::Squared };
    let (d, dmin, sb, levels) = scales_and_mins(x, &search);
    let mut b = [0u8; 144];
    b[..2].copy_from_slice(&pack_f16(d));
    b[2..4].copy_from_slice(&pack_f16(dmin));
    b[4..16].copy_from_slice(&sb);
    for (t, j) in (0..256).step_by(64).enumerate() {
        for l in 0..32 {
            b[16 + 32 * t + l] = (levels[j + l] | (levels[j + l + 32] << 4)) as u8;
        }
    }
    b
}

/// Q5_K, 256 values to 176 bytes: `scales_and_mins` with levels 0..31 (rmin -0.5, 15 steps); bit 4 of element n + j
/// of each 64 (the t-th) to bit 2 t of `qh[j]` and of n + j + 32 to bit 2 t + 1, the low nibbles as for Q4_K.
///
/// The reference quantiser for Q5_K.
pub fn q5_k(x: &[f32; 256]) -> [u8; 176] {
    let search = Qkx2 { nmax: 31, rmin: -0.5, rdelta: F01, nstep: 15, loss: Loss::Squared };
    let (d, dmin, sb, levels) = scales_and_mins(x, &search);
    let mut b = [0u8; 176];
    b[..2].copy_from_slice(&pack_f16(d));
    b[2..4].copy_from_slice(&pack_f16(dmin));
    b[4..16].copy_from_slice(&sb);
    for (t, n) in (0..256).step_by(64).enumerate() {
        for j in 0..32 {
            let (mut l1, mut l2) = (levels[n + j], levels[n + j + 32]);
            if l1 > 15 {
                l1 -= 16;
                b[16 + j] |= 1 << (2 * t);
            }
            if l2 > 15 {
                l2 -= 16;
                b[16 + j] |= 2 << (2 * t);
            }
            b[48 + 32 * t + j] = (l1 | (l2 << 4)) as u8;
        }
    }
    b
}

/// Q6_K, 256 values to 210 bytes: sixteen sub-blocks of 16, each `make_qx_quants(16, 32)` with weights `x^2`; signed
/// 8-bit scales as fractions of the one of largest magnitude (a block whose scales are all below 1e-15 is all zero
/// bytes); for each 128, elements l, l + 32, l + 64 and l + 96 have their low nibbles in `ql[l]` (l and l + 64) and
/// `ql[l + 32]` (l + 32 and l + 96), their high two bits in `qh[l]`.
///
/// The reference quantiser for Q6_K.
pub fn q6_k(x: &[f32; 256]) -> [u8; 210] {
    q6_k_impl(x, None)
}

/// Q6_K with an importance matrix (`quantize_q6_K(..., quant_weights)`): as [`q6_k`], each sub-block's scale searched
/// with the weights `qw` in place of `x^2` (the reference's weighted form with `sigma2` is commented out at the commit
/// followed).
// UPSTREAM llama.cpp a9d9b7e28652 ggml/src/ggml-quants.c quantize_row_q6_K_impl
pub fn q6_k_weighted(x: &[f32; 256], qw: &[f32; 256]) -> [u8; 210] {
    q6_k_impl(x, Some(qw))
}

fn q6_k_impl(x: &[f32; 256], qw: Option<&[f32; 256]>) -> [u8; 210] {
    let mut sc = [0.0f32; 16];
    let mut levels = [0i32; 256];
    let (mut max_scale, mut amax) = (0.0f32, 0.0f32);
    for ib in 0..16 {
        let (xs, ls) = (&x[16 * ib..16 * ib + 16], &mut levels[16 * ib..16 * ib + 16]);
        let s = match qw {
            Some(qw) => make_qx_quants_weighted(32, xs, &qw[16 * ib..16 * ib + 16], ls),
            None => make_qx_quants(32, xs, ls),
        };
        sc[ib] = s;
        if s.abs() > amax {
            amax = s.abs();
            max_scale = s;
        }
    }
    let mut b = [0u8; 210];
    if amax < GROUP_MAX_EPS {
        return b;
    }
    let isc = -128.0 / max_scale;
    let d = 1.0 / isc;
    let s8: [i32; 16] = std::array::from_fn(|ib| nearest_int(isc * sc[ib]).min(127));
    for j in 0..16 {
        let dd = f16round(d) * s8[j] as f32;
        if dd == 0.0 {
            continue;
        }
        for ii in 0..16 {
            levels[16 * j + ii] = clamp(nearest_int(x[16 * j + ii] / dd), -32, 31) + 32;
        }
    }
    for (h, j) in [0, 128].into_iter().enumerate() {
        for l in 0..32 {
            let q = |k: usize| levels[j + l + 32 * k] as u8;
            b[64 * h + l] = (q(0) & 0xF) | ((q(2) & 0xF) << 4);
            b[64 * h + l + 32] = (q(1) & 0xF) | ((q(3) & 0xF) << 4);
            b[128 + 32 * h + l] = (q(0) >> 4) | ((q(1) >> 4) << 2) | ((q(2) >> 4) << 4) | ((q(3) >> 4) << 6);
        }
    }
    for ib in 0..16 {
        b[192 + ib] = s8[ib] as u8;
    }
    b[208..210].copy_from_slice(&pack_f16(d));
    b
}

// ---- with an importance matrix ----------------------------------------------------------------------------------
//
// `quantize_<type>(..., quant_weights)`, what llama-quantize writes with an importance matrix: `qw` is the matrix's
// weight for each of the block's 256 columns. The levels are found with weights `qw * sqrtf(sigma2 + x^2)`
// (`kweights`), the sub-blocks' scales (and minimums) by `make_qp_quants` (Q3_K: `make_qx_quants`) weighted by each
// sub-block's weight sum, and every level again from the stored scales, as without a matrix.

/// The weights of one sub-block: `kweights` into `w`, returning their sum.
fn sub_weights(x: &[f32; 256], qw: &[f32; 256], sigma2: f32, at: usize, w: &mut [f32]) -> f32 {
    let n = w.len();
    kweights(&x[at..at + n], &qw[at..at + n], sigma2, w)
}

/// Q2_K with an importance matrix: `sigma2 = sum x^2 / 256`; sixteen sub-blocks of 16 by `make_qkx3_quants(16, 3,
/// -0.9, 0.05, 36 steps)`; 4-bit scales and minimums by `make_qp_quants(16, 15)`.
// UPSTREAM llama.cpp a9d9b7e28652 ggml/src/ggml-quants.c quantize_row_q2_K_impl
pub fn q2_k_weighted(x: &[f32; 256], qw: &[f32; 256]) -> [u8; 84] {
    let sigma2 = ksigma2(x, false);
    let (mut sc, mut mins, mut sw) = ([0.0f32; 16], [0.0f32; 16], [0.0f32; 16]);
    let mut levels = [0i32; 256];
    let mut w = [0.0f32; 16];
    for j in 0..16 {
        sw[j] = sub_weights(x, qw, sigma2, 16 * j, &mut w);
        let (s, m) = make_qkx3_quants(3, &x[16 * j..16 * j + 16], &w, FM09, F005, 36, &mut levels[16 * j..16 * j + 16]);
        sc[j] = s;
        mins[j] = m;
    }
    let (mut ls, mut lm) = ([0u8; 16], [0u8; 16]);
    let d = make_qp_quants(15, &sc, &sw, &mut ls);
    let dmin = make_qp_quants(15, &mins, &sw, &mut lm);
    let mut sb = [0u8; 16];
    for j in 0..16 {
        sb[j] = ls[j] | (lm[j] << 4);
    }
    for j in 0..16 {
        let dd = f16round(d) * f32::from(sb[j] & 0xF);
        if dd == 0.0 {
            continue;
        }
        let dm = f16round(dmin) * f32::from(sb[j] >> 4);
        for ii in 0..16 {
            levels[16 * j + ii] = clamp(nearest_int((x[16 * j + ii] + dm) / dd), 0, 3);
        }
    }
    let mut b = [0u8; 84];
    b[..16].copy_from_slice(&sb);
    b[16..80].copy_from_slice(&two_bit_levels(&levels));
    b[80..82].copy_from_slice(&pack_f16(d));
    b[82..84].copy_from_slice(&pack_f16(dmin));
    b
}

/// Q3_K with an importance matrix: `sigma2 = 2 sum x^2 / 256`; sixteen sub-blocks of 16 by `make_qx_quants(16, 4)`
/// with the weights; the 6-bit scales by `make_qx_quants(16, 32)` of the sixteen scales weighted by the sub-blocks'
/// weight sums.
// UPSTREAM llama.cpp a9d9b7e28652 ggml/src/ggml-quants.c quantize_row_q3_K_impl
pub fn q3_k_weighted(x: &[f32; 256], qw: &[f32; 256]) -> [u8; 110] {
    let sigma2 = ksigma2(x, true);
    let (mut sc, mut sw) = ([0.0f32; 16], [0.0f32; 16]);
    let mut levels = [0i32; 256];
    let mut w = [0.0f32; 16];
    for j in 0..16 {
        sw[j] = sub_weights(x, qw, sigma2, 16 * j, &mut w);
        sc[j] = make_qx_quants_weighted(4, &x[16 * j..16 * j + 16], &w, &mut levels[16 * j..16 * j + 16]);
    }
    let mut ls = [0i32; 16];
    let d = make_qx_quants_weighted(32, &sc, &sw, &mut ls);
    let mut sb = [0u8; 12];
    for j in 0..16 {
        let l = ls[j] as u8;
        if j < 8 {
            sb[j] = l & 0xF;
        } else {
            sb[j - 8] |= (l & 0xF) << 4;
        }
        sb[j % 4 + 8] |= (l >> 4) << (2 * (j / 4));
    }
    for j in 0..16 {
        let s = if j < 8 { sb[j] & 0xF } else { sb[j - 8] >> 4 };
        let s = i32::from(s | (((sb[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)) - 32;
        let dd = f16round(d) * s as f32;
        if dd == 0.0 {
            continue;
        }
        for ii in 0..16 {
            levels[16 * j + ii] = clamp(nearest_int(x[16 * j + ii] / dd), -4, 3) + 4;
        }
    }
    let mut hmask = [0u8; 32];
    for j in 0..256 {
        if levels[j] > 3 {
            hmask[j % 32] |= 1 << (j / 32);
            levels[j] -= 4;
        }
    }
    let mut b = [0u8; 110];
    b[..32].copy_from_slice(&hmask);
    b[32..96].copy_from_slice(&two_bit_levels(&levels));
    b[96..108].copy_from_slice(&sb);
    b[108..110].copy_from_slice(&pack_f16(d));
    b
}

/// Q4_K's and Q5_K's weighted search: `sigma2 = 2 sum x^2 / 256`; eight sub-blocks of 32 by `make_qkx3_quants(32,
/// nmax, -0.9, 0.05, 36 steps)`; 6-bit scales and minimums by `make_qp_quants(8, 63)` (Q5_K capped at 63 once more,
/// Q4_K not), packed and the levels found again from the stored scales.
fn scales_and_mins_weighted(x: &[f32; 256], qw: &[f32; 256], nmax: i32, cap: bool) -> (f32, f32, [u8; 12], [i32; 256]) {
    let sigma2 = ksigma2(x, true);
    let (mut sc, mut mins, mut sw) = ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8]);
    let mut levels = [0i32; 256];
    let mut w = [0.0f32; 32];
    for j in 0..8 {
        sw[j] = sub_weights(x, qw, sigma2, 32 * j, &mut w);
        let (s, m) =
            make_qkx3_quants(nmax, &x[32 * j..32 * j + 32], &w, FM09, F005, 36, &mut levels[32 * j..32 * j + 32]);
        sc[j] = s;
        mins[j] = m;
    }
    let (mut ls, mut lm) = ([0u8; 8], [0u8; 8]);
    let d = make_qp_quants(63, &sc, &sw, &mut ls);
    let dmin = make_qp_quants(63, &mins, &sw, &mut lm);
    let mut sb = [0u8; 12];
    for j in 0..8 {
        let (l_s, l_m) = if cap { (ls[j].min(63), lm[j].min(63)) } else { (ls[j], lm[j]) };
        if j < 4 {
            sb[j] = l_s;
            sb[j + 4] = l_m;
        } else {
            sb[j + 4] = (l_s & 0xF) | ((l_m & 0xF) << 4);
            sb[j - 4] |= (l_s >> 4) << 6;
            sb[j] |= (l_m >> 4) << 6;
        }
    }
    for j in 0..8 {
        let (s, m) = scale_min_k4(j, &sb);
        let dd = f16round(d) * f32::from(s);
        if dd == 0.0 {
            continue;
        }
        let dm = f16round(dmin) * f32::from(m);
        for ii in 0..32 {
            levels[32 * j + ii] = clamp(nearest_int((x[32 * j + ii] + dm) / dd), 0, nmax);
        }
    }
    (d, dmin, sb, levels)
}

/// Q4_K with an importance matrix (`scales_and_mins_weighted` with levels 0..15), packed as [`q4_k`].
// UPSTREAM llama.cpp a9d9b7e28652 ggml/src/ggml-quants.c quantize_row_q4_K_impl
pub fn q4_k_weighted(x: &[f32; 256], qw: &[f32; 256]) -> [u8; 144] {
    let (d, dmin, sb, levels) = scales_and_mins_weighted(x, qw, 15, false);
    let mut b = [0u8; 144];
    b[..2].copy_from_slice(&pack_f16(d));
    b[2..4].copy_from_slice(&pack_f16(dmin));
    b[4..16].copy_from_slice(&sb);
    for (t, j) in (0..256).step_by(64).enumerate() {
        for l in 0..32 {
            b[16 + 32 * t + l] = (levels[j + l] | (levels[j + l + 32] << 4)) as u8;
        }
    }
    b
}

/// Q5_K with an importance matrix (`scales_and_mins_weighted` with levels 0..31), packed as [`q5_k`].
// UPSTREAM llama.cpp a9d9b7e28652 ggml/src/ggml-quants.c quantize_row_q5_K_impl
pub fn q5_k_weighted(x: &[f32; 256], qw: &[f32; 256]) -> [u8; 176] {
    let (d, dmin, sb, levels) = scales_and_mins_weighted(x, qw, 31, true);
    let mut b = [0u8; 176];
    b[..2].copy_from_slice(&pack_f16(d));
    b[2..4].copy_from_slice(&pack_f16(dmin));
    b[4..16].copy_from_slice(&sb);
    for (t, n) in (0..256).step_by(64).enumerate() {
        for j in 0..32 {
            let (mut l1, mut l2) = (levels[n + j], levels[n + j + 32]);
            if l1 > 15 {
                l1 -= 16;
                b[16 + j] |= 1 << (2 * t);
            }
            if l2 > 15 {
                l2 -= 16;
                b[16 + j] |= 2 << (2 * t);
            }
            b[48 + 32 * t + j] = (l1 | (l2 << 4)) as u8;
        }
    }
    b
}
