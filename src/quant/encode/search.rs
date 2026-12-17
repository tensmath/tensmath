//! The scale searches of the K-type reference quantisers: `make_qx_quants`, `make_q3_quants` and `make_qkx2_quants`.
//!
//! The reference's scale searches, with their names: each choose, for a few values, a scale (and for
//! `make_qkx2_quants` a minimum) and an integer level for each value, trying several scales and keeping the one of
//! least weighted error. Every float operation is one float32 operation in the reference's order; an integer
//! operand becomes a float32 first.

// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c make_qx_quants, make_q3_quants, make_qkx2_quants

use super::{clamp, nearest_int};

/// GROUP_MAX_EPS: a group whose largest magnitude is below it is all zeros.
pub(super) const GROUP_MAX_EPS: f32 = 1e-15;

/// C's `0.1f`: the float32 nearest 0.1 (`F01`).
pub(super) const F01: f32 = 0.1;

/// The first value of largest magnitude (`if abs(v) > amax`) and that magnitude.
fn largest(x: &[f32]) -> (f32, f32) {
    let (mut mx, mut amax) = (0.0f32, 0.0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            mx = v;
        }
    }
    (amax, mx)
}

/// `make_qx_quants(n, nmax, x, rmse_type 1)` with no quant weights (Q6_K's only use): weights `x^2`, levels in
/// `L[i]` from 0 to `2 nmax - 1` (the signed level plus `nmax`), and the scale returned.
pub(super) fn make_qx_quants(nmax: i32, x: &[f32], levels: &mut [i32]) -> f32 {
    let (amax, mx) = largest(x);
    if amax < GROUP_MAX_EPS {
        levels.fill(0);
        return 0.0;
    }
    let level = |iscale: f32, v: f32| clamp(nearest_int(iscale * v), -nmax, nmax - 1);
    // The weighted sums of a scale's levels: sum w x l and sum w l l, w = x^2.
    let sums = |iscale: f32| {
        let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
        for &v in x {
            let l = level(iscale, v) as f32;
            let w = v * v;
            sumlx += w * v * l;
            suml2 += w * l * l;
        }
        (sumlx, suml2)
    };
    let iscale = -(nmax as f32) / mx;
    for (l, &v) in levels.iter_mut().zip(x) {
        *l = level(iscale, v) + nmax;
    }
    let (sumlx, suml2) = sums(iscale);
    let mut scale = if suml2 != 0.0 { sumlx / suml2 } else { 0.0 };
    let mut best = scale * sumlx;
    for s in -9..=9 {
        if s == 0 {
            continue;
        }
        let iscale = -(nmax as f32 + F01 * s as f32) / mx;
        let (sumlx, suml2) = sums(iscale);
        if suml2 > 0.0 && sumlx * sumlx > best * suml2 {
            for (l, &v) in levels.iter_mut().zip(x) {
                *l = level(iscale, v) + nmax;
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    scale
}

/// `make_q3_quants(n, nmax, x)` with `do_rmse` (Q3_K's only use): weights `x^2`, a first guess from the value of
/// largest magnitude, then up to five passes that each try every value's best single-level change; levels in `L[i]`
/// from 0 to `2 nmax - 1`, and the scale returned.
pub(super) fn make_q3_quants(nmax: i32, x: &[f32], levels: &mut [i32]) -> f32 {
    let (amax, mx) = largest(x);
    if amax < GROUP_MAX_EPS {
        levels.fill(0);
        return 0.0;
    }
    let iscale = -(nmax as f32) / mx;
    let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
    for (l, &v) in levels.iter_mut().zip(x) {
        *l = clamp(nearest_int(iscale * v), -nmax, nmax - 1);
        let w = v * v;
        let lf = *l as f32;
        sumlx += w * v * lf;
        suml2 += w * lf * lf;
    }
    for _ in 0..5 {
        let mut changed = 0;
        for (l, &v) in levels.iter_mut().zip(x) {
            let w = v * v;
            let lf = *l as f32;
            let mut slx = sumlx - w * v * lf;
            if slx > 0.0 {
                let mut sl2 = suml2 - w * lf * lf;
                let new_l = clamp(nearest_int(v * sl2 / slx), -nmax, nmax - 1);
                if new_l != *l {
                    let nl = new_l as f32;
                    slx += w * v * nl;
                    sl2 += w * nl * nl;
                    if sl2 > 0.0 && slx * slx * suml2 > sumlx * sumlx * sl2 {
                        *l = new_l;
                        sumlx = slx;
                        suml2 = sl2;
                        changed += 1;
                    }
                }
            }
        }
        if changed == 0 {
            break;
        }
    }
    for l in levels.iter_mut() {
        *l += nmax;
    }
    if suml2 > 0.0 { sumlx / suml2 } else { 0.0 }
}

/// How `make_qkx2_quants` measures a value's error: its magnitude (`use_mad`, Q2_K) or its square.
#[derive(Clone, Copy)]
pub(super) enum Loss {
    Absolute,
    Squared,
}

/// The settings of one `make_qkx2_quants` search.
pub(super) struct Qkx2 {
    pub nmax: i32,
    pub rmin: f32,
    pub rdelta: f32,
    pub nstep: i32,
    pub loss: Loss,
}

/// `make_qkx2_quants(n, nmax, x, weights, rmin, rdelta, nstep, use_mad)`: levels `L[i]` from 0 to `nmax` with
/// `x ~ scale * L - the_min`, by `nstep + 1` trial scales each refitted by weighted least squares. Returns `(scale,
/// the_min)`, `the_min >= 0`.
pub(super) fn make_qkx2_quants(p: &Qkx2, x: &[f32], weights: &[f32], levels: &mut [i32]) -> (f32, f32) {
    let n = x.len();
    let nmax = p.nmax;
    let err = |d: f32| match p.loss {
        Loss::Absolute => d.abs(),
        Loss::Squared => d * d,
    };
    let (mut mn, mut mx) = (x[0], x[0]);
    let mut sum_w = weights[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..n {
        if x[i] < mn {
            mn = x[i];
        }
        if x[i] > mx {
            mx = x[i];
        }
        sum_w += weights[i];
        sum_x += weights[i] * x[i];
    }
    if mn > 0.0 {
        mn = 0.0;
    }
    if mx == mn {
        levels.fill(0);
        return (0.0, -mn);
    }
    let iscale = nmax as f32 / (mx - mn);
    let mut scale = 1.0 / iscale;
    let mut best = 0.0f32;
    for i in 0..n {
        levels[i] = clamp(nearest_int(iscale * (x[i] - mn)), 0, nmax);
        best += weights[i] * err(scale * levels[i] as f32 + mn - x[i]);
    }
    if p.nstep < 1 {
        return (scale, -mn);
    }
    let mut laux = vec![0i32; n];
    for s in 0..=p.nstep {
        let iscale = (p.rmin + p.rdelta * s as f32 + nmax as f32) / (mx - mn);
        let (mut sl, mut sl2, mut sxl) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..n {
            let l = clamp(nearest_int(iscale * (x[i] - mn)), 0, nmax);
            laux[i] = l;
            let w = weights[i];
            let l = l as f32;
            sl += w * l;
            sl2 += w * l * l;
            sxl += w * l * x[i];
        }
        let d = sum_w * sl2 - sl * sl;
        if d > 0.0 {
            let mut this_scale = (sum_w * sxl - sum_x * sl) / d;
            let mut this_min = (sl2 * sum_x - sl * sxl) / d;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sxl / sl2;
            }
            let mut cur = 0.0f32;
            for i in 0..n {
                cur += weights[i] * err(this_scale * laux[i] as f32 + this_min - x[i]);
            }
            if cur < best {
                levels.copy_from_slice(&laux);
                best = cur;
                scale = this_scale;
                mn = this_min;
            }
        }
    }
    (scale, -mn)
}

/// `make_qx_quants(n, nmax, x, rmse_type 1, qw)` with quant weights (Q3_K's and Q6_K's weighted quantisers): as
/// [`make_qx_quants`], each value weighted by `qw[i]` in place of `x^2`.
pub(super) fn make_qx_quants_weighted(nmax: i32, x: &[f32], qw: &[f32], levels: &mut [i32]) -> f32 {
    let (amax, mx) = largest(x);
    if amax < GROUP_MAX_EPS {
        levels.fill(0);
        return 0.0;
    }
    let level = |iscale: f32, v: f32| clamp(nearest_int(iscale * v), -nmax, nmax - 1);
    let sums = |iscale: f32| {
        let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
        for (&v, &w) in x.iter().zip(qw) {
            let l = level(iscale, v) as f32;
            sumlx += w * v * l;
            suml2 += w * l * l;
        }
        (sumlx, suml2)
    };
    let iscale = -(nmax as f32) / mx;
    for (l, &v) in levels.iter_mut().zip(x) {
        *l = level(iscale, v) + nmax;
    }
    let (sumlx, suml2) = sums(iscale);
    let mut scale = if suml2 != 0.0 { sumlx / suml2 } else { 0.0 };
    let mut best = scale * sumlx;
    for s in -9..=9 {
        if s == 0 {
            continue;
        }
        let iscale = -(nmax as f32 + F01 * s as f32) / mx;
        let (sumlx, suml2) = sums(iscale);
        if suml2 > 0.0 && sumlx * sumlx > best * suml2 {
            for (l, &v) in levels.iter_mut().zip(x) {
                *l = level(iscale, v) + nmax;
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    scale
}

/// `-0.9f` and `0.05f`: the trial scales of the weighted K quantisers' `make_qkx3_quants`.
pub(super) const FM09: f32 = -0.9;
pub(super) const F005: f32 = 0.05;

/// `make_qkx3_quants(n, nmax, x, weights, rmin, rdelta, nstep, use_mad false)` (the weighted K quantisers): as
/// [`make_qkx2_quants`] with squared error, except that an all-equal block is `max <= min`, and a trial level is 0
/// where `iscale * (x - min)` is not above 0, else `nearest_int(min(that, nmax))`. Returns `(scale, the_min)`.
// UPSTREAM llama.cpp a9d9b7e28652 ggml/src/ggml-quants.c make_qkx3_quants
pub(super) fn make_qkx3_quants(
    nmax: i32,
    x: &[f32],
    wts: &[f32],
    rmin: f32,
    rdelta: f32,
    nstep: i32,
    levels: &mut [i32],
) -> (f32, f32) {
    let n = x.len();
    let (mut mn, mut mx) = (x[0], x[0]);
    let mut sum_w = wts[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..n {
        if x[i] < mn {
            mn = x[i];
        }
        if x[i] > mx {
            mx = x[i];
        }
        sum_w += wts[i];
        sum_x += wts[i] * x[i];
    }
    if mn > 0.0 {
        mn = 0.0;
    }
    if mx <= mn {
        levels.fill(0);
        return (0.0, -mn);
    }
    let mut iscale = nmax as f32 / (mx - mn);
    let mut scale = 1.0 / iscale;
    let mut best = 0.0f32;
    for i in 0..n {
        levels[i] = clamp(nearest_int(iscale * (x[i] - mn)), 0, nmax);
        let d = scale * levels[i] as f32 + mn - x[i];
        best += wts[i] * (d * d);
    }
    if nstep < 1 {
        return (scale, -mn);
    }
    let mut laux = vec![0i32; n];
    for s in 0..=nstep {
        iscale = (rmin + rdelta * s as f32 + nmax as f32) / (mx - mn);
        let (mut sl, mut sl2, mut sxl) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..n {
            let v = iscale * (x[i] - mn);
            let l = if v > 0.0 { nearest_int(if v < nmax as f32 { v } else { nmax as f32 }) } else { 0 };
            laux[i] = l;
            let w = wts[i];
            let l = l as f32;
            sl += w * l;
            sl2 += w * l * l;
            sxl += w * l * x[i];
        }
        let d = sum_w * sl2 - sl * sl;
        if d > 0.0 {
            let mut this_scale = (sum_w * sxl - sum_x * sl) / d;
            let mut this_min = (sl2 * sum_x - sl * sxl) / d;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sxl / sl2;
            }
            let mut cur = 0.0f32;
            for i in 0..n {
                let e = this_scale * laux[i] as f32 + this_min - x[i];
                cur += wts[i] * (e * e);
            }
            if cur < best {
                levels.copy_from_slice(&laux);
                best = cur;
                scale = this_scale;
                mn = this_min;
            }
        }
    }
    (scale, -mn)
}

/// `make_qp_quants(n, nmax, x, qw)` (the weighted K quantisers' scales and minimums): levels 0 to `nmax` (stored as
/// bytes) of `n` values of at least 0, weighted by `qw`; nine trial scales `(nmax + 0.1 s) / max`, s = -4 .. 4, then
/// up to five passes of single-level changes. Returns the scale.
// UPSTREAM llama.cpp a9d9b7e28652 ggml/src/ggml-quants.c make_qp_quants
pub(super) fn make_qp_quants(nmax: i32, x: &[f32], qw: &[f32], levels: &mut [u8]) -> f32 {
    let n = x.len();
    let mut mx = 0.0f32;
    for &v in x {
        mx = if mx > v { mx } else { v };
    }
    if mx < GROUP_MAX_EPS {
        levels.fill(0);
        return 0.0;
    }
    let mut iscale = nmax as f32 / mx;
    for i in 0..n {
        levels[i] = nearest_int(iscale * x[i]) as u8;
    }
    let scale = 1.0 / iscale;
    let mut best = 0.0f32;
    for i in 0..n {
        let d = x[i] - scale * f32::from(levels[i]);
        best += qw[i] * d * d;
    }
    for s in -4..=4 {
        if s == 0 {
            continue;
        }
        let isc = (F01 * s as f32 + nmax as f32) / mx;
        let sc = 1.0 / isc;
        let mut mse = 0.0f32;
        for i in 0..n {
            let l = nmax.min(nearest_int(isc * x[i]));
            let d = x[i] - sc * l as f32;
            mse += qw[i] * d * d;
        }
        if mse < best {
            best = mse;
            iscale = isc;
        }
    }
    let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
    for i in 0..n {
        let l = nmax.min(nearest_int(iscale * x[i]));
        levels[i] = l as u8;
        let w = qw[i];
        // The sums take the level as an integer, the passes below the stored byte: the two differ only for a negative
        // value, which IQ2_XXS's sign step gives (its first scale) and the K formats never do.
        let l = l as f32;
        sumlx += w * x[i] * l;
        suml2 += w * l * l;
    }
    for _ in 0..5 {
        let mut changed = 0;
        for i in 0..n {
            let w = qw[i];
            let li = f32::from(levels[i]);
            let mut slx = sumlx - w * x[i] * li;
            let mut sl2 = suml2 - w * li * li;
            if slx > 0.0 && sl2 > 0.0 {
                let new_l = nmax.min(nearest_int(x[i] * sl2 / slx));
                if new_l != i32::from(levels[i]) {
                    let nl = new_l as f32;
                    slx += w * x[i] * nl;
                    sl2 += w * nl * nl;
                    if slx * slx * suml2 > sumlx * sumlx * sl2 {
                        levels[i] = new_l as u8;
                        sumlx = slx;
                        suml2 = sl2;
                        changed += 1;
                    }
                }
            }
        }
        if changed == 0 {
            break;
        }
    }
    if suml2 > 0.0 { sumlx / suml2 } else { 0.0 }
}

/// The weighted K quantisers' weights `qw[i] * sqrtf(sigma2 + x[i]^2)` into `w`, and their float32 sum.
pub(super) fn kweights(x: &[f32], qw: &[f32], sigma2: f32, w: &mut [f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..x.len() {
        w[i] = qw[i] * (sigma2 + x[i] * x[i]).sqrt();
        sum += w[i];
    }
    sum
}

/// `sigma2` of a block of 256: `sum x^2 / 256`, or `2 sum x^2 / 256` with `two` (the sum in float32 in order).
pub(super) fn ksigma2(x: &[f32], two: bool) -> f32 {
    let mut sx2 = 0.0f32;
    for &v in x {
        sx2 += v * v;
    }
    if two { 2.0 * sx2 / 256.0 } else { sx2 / 256.0 }
}
