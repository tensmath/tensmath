//! # Rounding that makes up for its errors
//!
//! A quantiser rounds each value to what its format can hold. What matters to a model is not each value's error but the
//! error of the products: a row's errors `e` against an input `x` give `e . x`, and where two inputs move together their
//! errors can cancel. So each value here is rounded after a correction for the errors already made in its row
//! (the idea of GPTQ, arXiv 2210.17323), with the inputs' second moments `H` (the mean of `x x'`) described by a few numbers a column:
//!
//! ```text
//!   H  ~  S (D + V V') S       S  each input's size, the square root of its mean square
//!                              D  each input's own share of its size, what the directions leave
//!                              V  k directions the inputs move along together
//! ```
//!
//! With that form, all a row has to remember of its errors is `k` sums, `z = sum over the columns done of e[j] s[j] V[j]`:
//!
//! ```text
//!   column i is rounded to    x[i] - (z . q[i]) / s[i]
//!   an error there weighs     c[i] s[i]^2
//!   M = I, then for i from the last column to the first:    c[i] = D[i] + V[i]' M V[i]
//!                                                           q[i] = M V[i] / c[i]
//!                                                           M    = M - c[i] q[i] q[i]'
//! ```
//!
//! which is the best the columns still to come can do about the errors made (the conditional minimum of `e H e'`), and what is left of an
//! error once they have done it. `D` is `own` plus [`DAMPING`] of the mean square of all inputs over the input's own, so that an input hardly ever used
//! is not given large corrections.
//!
//! A block's scale is chosen by `search` on the block's values corrected for the errors before the block, each error weighed
//! as above; then its values are rounded in order with that scale, each corrected for all before it.
//!
//! Eight rows are done side by side. Each row's sums are its own and their order is fixed (the directions in four interleaved partial sums), and every
//! step is a single IEEE operation or a fused multiply-add, so the bytes are the same on every CPU and whatever rows share a group.

use crate::dtype::DTypeId;
use crate::error::{Error, Result};
use crate::generated::ggml_tables::KVALUES_IQ4NL;

/// Rows done side by side.
const ROWS: usize = 8;
/// A value of each of the rows.
type Lanes = [f32; ROWS];

/// [`Lanes`] kept in memory, aligned so that none lies across two cache lines.
#[derive(Clone, Copy)]
#[repr(align(32))]
struct Kept(Lanes);

/// The share of the inputs' mean square added to each input's own.
pub const DAMPING: f64 = 0.01;

// ---- IQ4_NL's levels ------------------------------------------------------------------------------------------------

/// The sixteen levels, in the order of their codes.
const IQ4_LEVELS: [f32; 16] = {
    let mut out = [0.0f32; 16];
    let mut i = 0;
    while i < 16 {
        out[i] = KVALUES_IQ4NL[i] as f32;
        i += 1;
    }
    out
};

/// For each whole number from -128 to 127, the level nearest it (of two as near, the lower).
const NEAREST: [f32; 256] = {
    let mut out = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        let v = i as i32 - 128;
        let (mut best, mut at, mut l) = (i32::MAX, 0, 0);
        while l < 16 {
            let d = (KVALUES_IQ4NL[l] as i32 - v).abs();
            if d < best {
                best = d;
                at = l;
            }
            l += 1;
        }
        out[i] = IQ4_LEVELS[at];
        i += 1;
    }
    out
};

/// For each level, as its whole number plus 128, its code.
const CODES: [u8; 256] = {
    let mut out = [0u8; 256];
    let mut i = 0;
    while i < 16 {
        out[(KVALUES_IQ4NL[i] as i32 + 128) as usize] = i as u8;
        i += 1;
    }
    out
};

/// The code of a level of the table.
#[inline(always)]
fn iq4_code(level: f32) -> u8 {
    CODES[(level + 128.0) as i32 as usize & 255]
}

/// The level nearest `x` rounded to a whole number (a half upwards); a NaN counts as -127.
#[inline(always)]
fn iq4_level(x: f32) -> f32 {
    let x = if x > -127.0 { x } else { -127.0 };
    let x = if x < 113.0 { x } else { 113.0 };
    NEAREST[((x + 128.5) as i32 & 255) as usize]
}

/// [`iq4_level`] of eight values at once.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn iq4_levels_avx2(x: [f32; 8]) -> [f32; 8] {
    use std::arch::x86_64::*;
    // `max` and `min` give their second operand for a NaN and for equal values, as the comparisons of `iq4_level` do.
    let [a, b, c, d, e, f, g, h] = x;
    let x = _mm256_setr_ps(a, b, c, d, e, f, g, h);
    let x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-127.0)), _mm256_set1_ps(113.0));
    let at = _mm256_cvttps_epi32(_mm256_add_ps(x, _mm256_set1_ps(128.5)));
    let mut out = [0.0f32; 8];
    // SAFETY: every index is 1 to 241 (the values were held to -127 to 113), inside NEAREST's 256; `out` is eight floats.
    unsafe {
        _mm256_storeu_ps(out.as_mut_ptr(), _mm256_i32gather_ps::<4>(NEAREST.as_ptr(), at));
    }
    out
}

// ---- the inputs -----------------------------------------------------------------------------------------------------

/// What the rounding needs to know of a matrix's inputs: see the module's header.
#[derive(Debug, Clone, PartialEq)]
pub struct InputDirections {
    columns: usize,
    k: usize,
    /// `q[i] / s[i]`, `k` a column.
    correction: Vec<f32>,
    /// `V[i] s[i]`, `k` a column.
    carried: Vec<f32>,
    /// `c[i] s[i]^2`.
    weight: Vec<f32>,
}

impl InputDirections {
    /// Of `sizes.len()` inputs: each one's size `S`, its own share `D` and its `k` values of the directions `V` (`k` a column, column after
    /// column).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] if the three do not fit together, or a value is not finite, or a size or a share is negative.
    pub fn new(sizes: &[f32], own: &[f32], directions: &[f32]) -> Result<Self> {
        let refuse = |detail: &str| Err(Error::Unsupported { detail: format!("input directions: {detail}") });
        let n = sizes.len();
        if n == 0 || own.len() != n || directions.is_empty() || !directions.len().is_multiple_of(n) {
            return refuse("the sizes, the shares and the directions are not of the same inputs");
        }
        if [sizes, own, directions].iter().any(|v| v.iter().any(|x| !x.is_finite())) {
            return refuse("a value is not finite");
        }
        if sizes.iter().chain(own).any(|&x| x < 0.0) {
            return refuse("a size or a share is negative");
        }
        let k = directions.len() / n;
        // An input that was always 0 has no size to divide by; its errors cost next to nothing.
        let size = |i: usize| f64::from(sizes[i]).max(1e-10);
        let mean = (0..n).map(|i| size(i) * size(i)).sum::<f64>() / n as f64;
        let mut m = vec![0.0f64; k * k];
        (0..k).for_each(|a| m[a * k + a] = 1.0);
        let (mut correction, mut weight) = (vec![0.0f32; n * k], vec![0.0f32; n]);
        let mut mv = vec![0.0f64; k];
        for i in (0..n).rev() {
            let v = &directions[i * k..(i + 1) * k];
            for (a, mv) in mv.iter_mut().enumerate() {
                *mv = m[a * k..(a + 1) * k].iter().zip(v).map(|(m, &v)| m * f64::from(v)).sum();
            }
            let s = size(i);
            let d = f64::from(own[i]).max(1e-4) + DAMPING * mean / (s * s);
            let c = d + v.iter().zip(&mv).map(|(&v, mv)| f64::from(v) * mv).sum::<f64>();
            for a in 0..k {
                let over = mv[a] / c;
                m[a * k..(a + 1) * k].iter_mut().zip(&mv).for_each(|(m, mv)| *m -= over * mv);
                correction[i * k + a] = (over / s) as f32;
            }
            weight[i] = (c * s * s) as f32;
        }
        let carried = directions.iter().enumerate().map(|(at, &v)| (f64::from(v) * size(at / k)) as f32).collect();
        Ok(InputDirections { columns: n, k, correction, carried, weight })
    }

    /// The inputs: the values of a row they are for.
    pub fn columns(&self) -> usize {
        self.columns
    }

    /// The directions.
    pub fn directions(&self) -> usize {
        self.k
    }
}

/// A format this rounding writes: blocks of `N` values in 18 bytes, an f16 scale and codes, each the index of a level.
trait Format {
    const N: usize;
    /// The scales tried are the block's [`Format::size`] times these, with both signs.
    const TRIED: &'static [f32];
    /// What the tried scales are shares of.
    fn size(block: &[Kept]) -> Lanes;
    /// The level nearest each value. `WIDE`: the CPU has AVX2 (the same levels).
    fn level<const WIDE: bool>(x: Lanes) -> Lanes;
    /// The code of a level.
    fn code(level: f32) -> u8;
    /// Writes the codes of a block, `codes[j]` value `j`'s.
    fn pack(codes: impl Fn(usize) -> u8, out: &mut [u8]);
}

/// IQ4_NL: 32 values, the sixteen levels of its table.
struct Iq4Nl;
impl Format for Iq4Nl {
    const N: usize = 32;
    const TRIED: &'static [f32] = &[1.0 / 70.0, 1.0 / 82.0, 1.0 / 94.0, 1.0 / 106.0, 1.0 / 118.0, 1.0 / 130.0];
    #[inline(always)]
    fn size(block: &[Kept]) -> Lanes {
        let mut most = [0.0f32; ROWS];
        for Kept(x) in block {
            (0..ROWS).for_each(|r| most[r] = if x[r].abs() > most[r] { x[r].abs() } else { most[r] });
        }
        most
    }
    #[inline(always)]
    fn level<const WIDE: bool>(x: Lanes) -> Lanes {
        #[cfg(target_arch = "x86_64")]
        if WIDE {
            // SAFETY: WIDE is set only by `group_avx2`, which runs where the CPU has AVX2.
            return unsafe { iq4_levels_avx2(x) };
        }
        std::array::from_fn(|r| iq4_level(x[r]))
    }
    #[inline(always)]
    fn code(level: f32) -> u8 {
        iq4_code(level)
    }
    #[inline(always)]
    fn pack(codes: impl Fn(usize) -> u8, out: &mut [u8]) {
        (0..16).for_each(|j| out[j] = codes(j) | codes(j + 16) << 4);
    }
}

/// Q2_0: 64 values, the levels -1, 0, 1 and 2.
struct Q2_0;
impl Format for Q2_0 {
    const N: usize = 64;
    const TRIED: &'static [f32] = &[0.5, 0.7, 0.9, 1.1, 1.3, 1.5];
    /// The root of the values' mean square.
    #[inline(always)]
    fn size(block: &[Kept]) -> Lanes {
        let mut sum = [0.0f32; ROWS];
        for Kept(x) in block {
            (0..ROWS).for_each(|r| sum[r] = x[r].mul_add(x[r], sum[r]));
        }
        sum.map(|s| (s / 64.0).sqrt())
    }
    #[inline(always)]
    fn level<const WIDE: bool>(x: Lanes) -> Lanes {
        // The nearest whole number, a half upwards, from -1 to 2.
        x.map(|x| {
            let q = (x + 0.5).floor();
            let q = if q > -1.0 { q } else { -1.0 };
            if q < 2.0 { q } else { 2.0 }
        })
    }
    #[inline(always)]
    fn code(level: f32) -> u8 {
        (level + 1.0) as u8
    }
    #[inline(always)]
    fn pack(codes: impl Fn(usize) -> u8, out: &mut [u8]) {
        (0..16).for_each(|j| {
            out[j] = codes(4 * j) | codes(4 * j + 1) << 2 | codes(4 * j + 2) << 4 | codes(4 * j + 3) << 6
        });
    }
}

/// The scale for each row's block `x`, an error of value `j` weighed by `w(j)`: for each tried scale the levels nearest the values, then the
/// scale that fits those levels best (weighted least squares); the one that leaves the least error.
#[inline(always)]
fn search<F: Format, const WIDE: bool>(x: &[Kept], w: impl Fn(usize) -> Lanes) -> Lanes {
    let size = F::size(x);
    let (mut best, mut scale) = ([0.0f32; ROWS], [0.0f32; ROWS]);
    for sign in [1.0f32, -1.0] {
        for &tried in F::TRIED {
            let inverse: Lanes = std::array::from_fn(|r| if size[r] > 1e-30 { sign / (size[r] * tried) } else { 0.0 });
            let (mut lx, mut ll) = ([0.0f32; ROWS], [0.0f32; ROWS]);
            for (j, Kept(x)) in x.iter().enumerate() {
                let (l, w) = (F::level::<WIDE>(std::array::from_fn(|r| x[r] * inverse[r])), w(j));
                for r in 0..ROWS {
                    let wl = w[r] * l[r];
                    lx[r] = wl.mul_add(x[r], lx[r]);
                    ll[r] = wl.mul_add(l[r], ll[r]);
                }
            }
            // The error is the values' own weight less lx^2 / ll.
            for r in 0..ROWS {
                let (fit, less) = if ll[r] > 0.0 { (lx[r] / ll[r], lx[r] * (lx[r] / ll[r])) } else { (0.0, 0.0) };
                (best[r], scale[r]) = if less > best[r] { (less, fit) } else { (best[r], scale[r]) };
            }
        }
    }
    scale
}

/// `sum over a of z[a] q[a]` for each row, in four interleaved partial sums.
#[inline(always)]
fn product(z: &[Kept], q: &[f32]) -> Lanes {
    let (mut p0, mut p1, mut p2, mut p3) = ([0.0f32; ROWS], [0.0f32; ROWS], [0.0f32; ROWS], [0.0f32; ROWS]);
    let (zs, rest_z) = z.as_chunks::<4>();
    let (qs, rest_q) = q.as_chunks::<4>();
    for (z, q) in zs.iter().zip(qs) {
        for r in 0..ROWS {
            p0[r] = z[0].0[r].mul_add(q[0], p0[r]);
        }
        for r in 0..ROWS {
            p1[r] = z[1].0[r].mul_add(q[1], p1[r]);
        }
        for r in 0..ROWS {
            p2[r] = z[2].0[r].mul_add(q[2], p2[r]);
        }
        for r in 0..ROWS {
            p3[r] = z[3].0[r].mul_add(q[3], p3[r]);
        }
    }
    let mut part = [p0, p1, p2, p3];
    for ((p, z), &q) in part.iter_mut().zip(rest_z).zip(rest_q) {
        for r in 0..ROWS {
            p[r] = z.0[r].mul_add(q, p[r]);
        }
    }
    let mut sum = [0.0f32; ROWS];
    for r in 0..ROWS {
        sum[r] = (part[0][r] + part[1][r]) + (part[2][r] + part[3][r]);
    }
    sum
}

/// `z[a] += e carried[a]` for each row, for every direction `a`.
#[inline(always)]
fn carry<const WIDE: bool>(z: &mut [Kept], e: &Lanes, carried: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if WIDE {
        // SAFETY: WIDE is set only by `group_avx2`, which runs where the CPU has AVX2 and FMA.
        return unsafe { carry_avx2(z, e, carried) };
    }
    for (z, &v) in z.iter_mut().zip(carried) {
        for r in 0..ROWS {
            z.0[r] = e[r].mul_add(v, z.0[r]);
        }
    }
}

/// [`carry`] by hand: the compiler lays the plain loop out by directions, not rows.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
fn carry_avx2(z: &mut [Kept], e: &Lanes, carried: &[f32]) {
    use std::arch::x86_64::*;
    // SAFETY: `e` is eight floats; each `z` is eight floats at a multiple of 32 bytes (`Kept`).
    unsafe {
        let e = _mm256_loadu_ps(e.as_ptr());
        for (z, &v) in z.iter_mut().zip(carried) {
            let at = z.0.as_mut_ptr();
            _mm256_store_ps(at, _mm256_fmadd_ps(e, _mm256_set1_ps(v), _mm256_load_ps(at)));
        }
    }
}

/// The scale as the block's f16 holds it, and its inverse (0 for a scale of 0).
#[inline(always)]
fn stored(scale: f32) -> (u16, f32, f32) {
    let bits = crate::dtype::f32_to_f16_bits(scale);
    let d = crate::dtype::f16_to_f32(bits.to_le_bytes());
    (bits, d, if d != 0.0 { 1.0 / d } else { 0.0 })
}

/// Eight rows (fewer are made up with zeros, whose bytes are not written): `x[j]` column `j`.
#[inline(always)]
fn corrected_rows<F: Format, const WIDE: bool>(x: &[Kept], inputs: &InputDirections, out: &mut [u8], row_bytes: usize) {
    let k = inputs.k;
    let mut z = vec![Kept([0.0; ROWS]); k];
    let mut want = [Kept([0.0; ROWS]); 64];
    let mut codes = [[0u8; ROWS]; 64];
    for (b, block) in x.chunks_exact(F::N).enumerate() {
        let first = b * F::N;
        for (j, Kept(x)) in block.iter().enumerate() {
            let c = product(&z, &inputs.correction[(first + j) * k..(first + j + 1) * k]);
            want[j] = Kept(std::array::from_fn(|r| x[r] - c[r]));
        }
        let weight = &inputs.weight[first..first + F::N];
        let scales = search::<F, WIDE>(&want[..F::N], |j| [weight[j]; ROWS]).map(stored);
        for (j, Kept(x)) in block.iter().enumerate() {
            let at = (first + j) * k..(first + j + 1) * k;
            let c = product(&z, &inputs.correction[at.clone()]);
            let y: Lanes = std::array::from_fn(|r| (x[r] - c[r]) * scales[r].2);
            let l = F::level::<WIDE>(y);
            for r in 0..ROWS {
                codes[j][r] = F::code(l[r]);
            }
            let e: Lanes = std::array::from_fn(|r| l[r].mul_add(scales[r].1, -x[r]));
            carry::<WIDE>(&mut z, &e, &inputs.carried[at]);
        }
        for (r, row) in out.chunks_exact_mut(row_bytes).enumerate() {
            let bytes = &mut row[18 * b..18 * b + 18];
            bytes[..2].copy_from_slice(&scales[r].0.to_le_bytes());
            F::pack(|j| codes[j][r], &mut bytes[2..]);
        }
    }
}

/// As [`corrected_rows`] with no correction: an error of a value weighs its column's importance times the root of the row's mean square plus its own square (the
/// weights of the 4-bit formats of 32 values).
#[inline(always)]
fn weighted_rows<F: Format, const WIDE: bool>(x: &[Kept], importance: &[f32], out: &mut [u8], row_bytes: usize) {
    let mut sum = [0.0f32; ROWS];
    for Kept(x) in x {
        (0..ROWS).for_each(|r| sum[r] = x[r].mul_add(x[r], sum[r]));
    }
    let mean = sum.map(|s| s / x.len() as f32);
    for (b, block) in x.chunks_exact(F::N).enumerate() {
        let importance = &importance[b * F::N..(b + 1) * F::N];
        let scales = search::<F, WIDE>(block, |j| {
            std::array::from_fn(|r| importance[j] * block[j].0[r].mul_add(block[j].0[r], mean[r]).sqrt())
        })
        .map(stored);
        let mut codes = [[0u8; ROWS]; 64];
        for (codes, Kept(x)) in codes.iter_mut().zip(block) {
            let l = F::level::<WIDE>(std::array::from_fn(|r| x[r] * scales[r].2));
            for r in 0..ROWS {
                codes[r] = F::code(l[r]);
            }
        }
        for (r, row) in out.chunks_exact_mut(row_bytes).enumerate() {
            let bytes = &mut row[18 * b..18 * b + 18];
            bytes[..2].copy_from_slice(&scales[r].0.to_le_bytes());
            F::pack(|j| codes[j][r], &mut bytes[2..]);
        }
    }
}

/// What is known of a matrix's inputs.
#[derive(Clone, Copy)]
enum Known<'a> {
    Importance(&'a [f32]),
    Directions(&'a InputDirections),
}

#[inline(always)]
fn group<F: Format, const WIDE: bool>(x: &[Kept], known: Known<'_>, out: &mut [u8], row_bytes: usize) {
    match known {
        Known::Importance(w) => weighted_rows::<F, WIDE>(x, w, out, row_bytes),
        Known::Directions(d) => corrected_rows::<F, WIDE>(x, d, out, row_bytes),
    }
}

/// [`group`] with AVX2 and FMA: the same operations, eight lanes to a register.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
fn group_avx2<F: Format>(x: &[Kept], known: Known<'_>, out: &mut [u8], row_bytes: usize) {
    group::<F, true>(x, known, out, row_bytes);
}

fn rows_into<F: Format>(values: &[f32], n: usize, known: Known<'_>, out: &mut Vec<u8>) {
    let row_bytes = n / F::N * 18;
    let start = out.len();
    out.resize(start + values.len() / n * row_bytes, 0);
    crate::pool::global().for_each_chunk_mut(&mut out[start..], ROWS * row_bytes, |g, written| {
        let rows = &values[g * ROWS * n..values.len().min((g + 1) * ROWS * n)];
        let mut x = vec![Kept([0.0; ROWS]); n];
        for (r, row) in rows.chunks_exact(n).enumerate() {
            x.iter_mut().zip(row).for_each(|(x, &v)| x.0[r] = v);
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: the CPU has the instructions the function is compiled for (just checked).
            return unsafe { group_avx2::<F>(&x, known, written, row_bytes) };
        }
        group::<F, false>(&x, known, written, row_bytes);
    });
}

/// Whether [`quantize_corrected_into`] writes blocks of `dtype`.
pub fn can_quantize_corrected(dtype: DTypeId) -> bool {
    matches!(dtype, DTypeId::GgmlIq4Nl | DTypeId::GgmlQ2_0)
}

/// Quantises rows of f32 values to blocks of `dtype`, appending their bytes to `out`, each value corrected for the errors already made in its row
/// (the module's header). The rows are `inputs.columns()` values each.
///
/// # Errors
///
/// [`Error::Unsupported`] if `dtype` is not written here ([`can_quantize_corrected`]), a row is not whole blocks, or `values` is not whole rows.
pub fn quantize_corrected_into(
    dtype: DTypeId,
    values: &[f32],
    inputs: &InputDirections,
    out: &mut Vec<u8>,
) -> Result<()> {
    let n = inputs.columns;
    let block = if dtype == DTypeId::GgmlQ2_0 { 64 } else { 32 };
    if !can_quantize_corrected(dtype) || !n.is_multiple_of(block) || !values.len().is_multiple_of(n) {
        return Err(Error::Unsupported {
            detail: format!(
                "{} values in rows of {n} are not written to {} with corrections",
                values.len(),
                dtype.name()
            ),
        });
    }
    match dtype {
        DTypeId::GgmlQ2_0 => rows_into::<Q2_0>(values, n, Known::Directions(inputs), out),
        _ => rows_into::<Iq4Nl>(values, n, Known::Directions(inputs), out),
    }
    Ok(())
}

/// Q2_0 with an importance matrix: rows of `importance.len()` values (the caller has checked that they are whole blocks and whole rows).
pub(super) fn q2_0_weighted_into(values: &[f32], importance: &[f32], out: &mut Vec<u8>) {
    rows_into::<Q2_0>(values, importance.len(), Known::Importance(importance), out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{dequantize, quantize, quantize_weighted_into};

    /// Values of a fixed sequence, most of them small (the cube of a uniform one).
    fn values(n: usize, mut state: u64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let v = (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                v * v * v * 0.1
            })
            .collect()
    }

    /// Sizes, own shares and three directions for `n` inputs, most of each input's size shared with others.
    fn inputs(n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let sizes: Vec<f32> = values(n, 5).iter().map(|v| 0.2 + 30.0 * v.abs()).collect();
        let directions: Vec<f32> = values(3 * n, 6).iter().map(|v| v.signum() * (0.3 + v.abs())).collect();
        let own = directions
            .as_chunks::<3>()
            .0
            .iter()
            .map(|v| (1.0 - v.iter().map(|v| v * v).sum::<f32>()).max(0.05))
            .collect();
        (sizes, own, directions)
    }

    /// `e H e'` summed over the rows of errors `y - x`, with H = S (D + V V') S.
    fn cost(x: &[f32], y: &[f32], (sizes, own, directions): &(Vec<f32>, Vec<f32>, Vec<f32>)) -> f64 {
        let n = sizes.len();
        let mut sum = 0.0f64;
        for (x, y) in x.chunks_exact(n).zip(y.chunks_exact(n)) {
            let mut z = [0.0f64; 3];
            for i in 0..n {
                let e = f64::from(y[i] - x[i]) * f64::from(sizes[i]);
                sum += e * e * f64::from(own[i]);
                (0..3).for_each(|a| z[a] += e * f64::from(directions[3 * i + a]));
            }
            sum += z.iter().map(|z| z * z).sum::<f64>();
        }
        sum
    }

    /// Every path writes the same bytes: the plain one and the CPU's own, and a row whatever rows are done beside it.
    #[test]
    fn a_rows_bytes_do_not_depend_on_the_path_or_its_neighbours() {
        for (n, rows) in [(64, 1), (192, 8), (320, 11), (448, 19)] {
            let (x, (s, d, v)) = (values(n * rows, 9), inputs(n));
            let known = InputDirections::new(&s, &d, &v).unwrap();
            for dtype in [DTypeId::GgmlIq4Nl, DTypeId::GgmlQ2_0] {
                let block = if dtype == DTypeId::GgmlQ2_0 { 64 } else { 32 };
                let row_bytes = n / block * 18;
                for with_directions in [true, false] {
                    if !with_directions && dtype != DTypeId::GgmlQ2_0 {
                        continue;
                    }
                    let write = |x: &[f32]| {
                        let mut out = Vec::new();
                        if with_directions {
                            quantize_corrected_into(dtype, x, &known, &mut out).unwrap();
                        } else {
                            quantize_weighted_into(dtype, x, n, &s, &mut out).unwrap();
                        }
                        out
                    };
                    let all = write(&x);
                    for (r, row) in x.chunks_exact(n).enumerate() {
                        let mut lanes = vec![Kept([0.0; ROWS]); n];
                        lanes.iter_mut().zip(row).for_each(|(l, &v)| l.0[0] = v);
                        let about = if with_directions { Known::Directions(&known) } else { Known::Importance(&s) };
                        let mut plain = vec![0u8; row_bytes];
                        match dtype {
                            DTypeId::GgmlQ2_0 => group::<Q2_0, false>(&lanes, about, &mut plain, row_bytes),
                            _ => group::<Iq4Nl, false>(&lanes, about, &mut plain, row_bytes),
                        }
                        assert_eq!(
                            all[r * row_bytes..(r + 1) * row_bytes],
                            plain,
                            "{dtype:?}, {n} values, row {r}: the plain path"
                        );
                        assert_eq!(write(row), plain, "{dtype:?}, {n} values, row {r}: alone");
                    }
                }
            }
        }
    }

    /// The bytes are these on every CPU (an FNV-1a hash of them, first taken on x86-64).
    #[test]
    fn the_bytes_are_the_same_on_every_cpu() {
        let (n, known) = (448, inputs(448));
        let x = values(n * 20, 21);
        let directions = InputDirections::new(&known.0, &known.1, &known.2).unwrap();
        let hash = |bytes: &[u8]| {
            bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
        };
        let (mut four, mut two, mut weighted) = (Vec::new(), Vec::new(), Vec::new());
        quantize_corrected_into(DTypeId::GgmlIq4Nl, &x, &directions, &mut four).unwrap();
        quantize_corrected_into(DTypeId::GgmlQ2_0, &x, &directions, &mut two).unwrap();
        quantize_weighted_into(DTypeId::GgmlQ2_0, &x, n, &known.0, &mut weighted).unwrap();
        assert_eq!(
            [&four, &two, &weighted].map(|b| hash(b)),
            [11229192364175715076, 787627159196510113, 9272203883630709772]
        );
    }

    /// Where inputs move together the errors cancel: by the inputs' own measure the products are much nearer than each value's best rounding leaves them.
    #[test]
    fn the_errors_cancel_in_the_products() {
        let n = 512;
        let (x, known) = (values(n * 16, 3), inputs(n));
        let directions = InputDirections::new(&known.0, &known.1, &known.2).unwrap();
        let importance: Vec<f32> = known.0.iter().map(|s| s * s).collect();
        for dtype in [DTypeId::GgmlIq4Nl, DTypeId::GgmlQ2_0] {
            let (mut usual, mut corrected) = (Vec::new(), Vec::new());
            quantize_weighted_into(dtype, &x, n, &importance, &mut usual).unwrap();
            quantize_corrected_into(dtype, &x, &directions, &mut corrected).unwrap();
            let costs = [usual, corrected].map(|b| cost(&x, &dequantize(dtype, &b).unwrap(), &known));
            // A fifth less at least (on these made-up inputs IQ4_NL's was 0.57 times the usual, Q2_0's 0.72).
            assert!(costs[1] < 0.8 * costs[0], "{dtype:?}: {costs:?}");
        }
    }

    /// Q2_0 by the search is much nearer than with the block's largest value as its scale, and gives a block of zeros zeros.
    #[test]
    fn the_search_finds_q2_0_a_better_scale() {
        let n = 256;
        let x = values(n * 8, 11);
        let importance: Vec<f32> = values(n, 12).iter().map(|v| 0.01 + v.abs()).collect();
        let error = |bytes: &[u8]| -> f64 {
            let y = dequantize(DTypeId::GgmlQ2_0, bytes).unwrap();
            x.iter()
                .zip(&y)
                .enumerate()
                .map(|(i, (x, y))| f64::from(importance[i % n]) * f64::from(x - y).powi(2))
                .sum()
        };
        let mut searched = Vec::new();
        quantize_weighted_into(DTypeId::GgmlQ2_0, &x, n, &importance, &mut searched).unwrap();
        assert!(error(&searched) < 0.5 * error(&quantize(DTypeId::GgmlQ2_0, &x).unwrap()));
        let mut zeros = Vec::new();
        quantize_weighted_into(DTypeId::GgmlQ2_0, &[0.0; 256], n, &importance, &mut zeros).unwrap();
        assert!(dequantize(DTypeId::GgmlQ2_0, &zeros).unwrap().iter().all(|&v| v == 0.0));
    }

    #[test]
    fn what_does_not_fit_is_refused() {
        let (s, d, v) = inputs(64);
        assert!(InputDirections::new(&s, &d[1..], &v).is_err());
        assert!(InputDirections::new(&s, &d, &v[1..]).is_err());
        assert!(InputDirections::new(&s, &d, &[]).is_err());
        assert!(InputDirections::new(&[-1.0; 64], &d, &v).is_err());
        assert!(InputDirections::new(&s, &[f32::NAN; 64], &v).is_err());
        let known = InputDirections::new(&s, &d, &v).unwrap();
        assert_eq!((known.columns(), known.directions()), (64, 3));
        let mut out = Vec::new();
        assert!(quantize_corrected_into(DTypeId::GgmlQ4K, &[0.0; 64], &known, &mut out).is_err());
        assert!(quantize_corrected_into(DTypeId::GgmlQ2_0, &[0.0; 65], &known, &mut out).is_err());
        let (s, d, v) = inputs(32);
        assert!(
            quantize_corrected_into(
                DTypeId::GgmlQ2_0,
                &[0.0; 32],
                &InputDirections::new(&s, &d, &v).unwrap(),
                &mut out
            )
            .is_err()
        );
        assert!(out.is_empty());
    }

    /// Every level of IQ4_NL is its own nearest, with its code; halfway cases and values beyond the ends go to a neighbour.
    #[test]
    fn iq4_nl_levels_and_codes() {
        for (code, &v) in KVALUES_IQ4NL.iter().enumerate() {
            assert_eq!((iq4_level(f32::from(v)), iq4_code(f32::from(v))), (f32::from(v), code as u8));
        }
        assert_eq!((iq4_level(1e9), iq4_level(-1e9), iq4_level(f32::NAN)), (113.0, -127.0, -127.0));
    }
}
