//! # `exp`, `tanh`, `log1p`, `cos`, `sin`, `ln` and powers, defined once
//!
//! The model graphs call three transcendental functions: `exp` (softmax, SiLU, sigmoid), `tanh`
//! (Gemma's GELU and its logit soft-capping) and `log1p` (softplus, in Qwen 3.5's linear attention). Neither IEEE 754 nor any library pins down their last bit: Rust's
//! `f32::exp` is whatever the platform's C library does, and an NVIDIA GPU's `expf` is a different
//! function again, up to two units in the last place away. So the same model would give slightly
//! different logits on a CPU and a GPU, and on two operating systems.
//!
//! This file defines both, from the operations IEEE 754 does pin down (addition, multiplication,
//! division, fused multiply-add, rounding to an integer), each written out in a fixed order. Every
//! implementation that performs the same operations in the same order gets the same bits: the Rust
//! code here, and any transcription of it for another device (tenslib, a model runtime built on this library, has
//! one in CUDA, and its tests demand that it equal this code).
//!
//! ```text
//!   exp(x)   = 2^k * p(r)             k = round(x / ln 2), r = x - k ln 2, p a polynomial for e^r
//!   tanh(x)  = sign(x) * e / (e + 2)  e = expm1(2 |x|), which avoids the cancellation of 1 - 2/(...)
//!   ln(x)    = k ln 2 + 2 atanh(s)    x = m 2^k, m near 1, s = (m - 1) / (m + 1), a series in s
//!   log1p(y) = 2 atanh(y / (2 + y))   for y <= sqrt(2) - 1; above, ln(u) * y / (u - 1) with u = 1 + y
//! ```
//!
//! DECISION: the model graphs use these two functions, on every device, in place of the platform's.
//! They are about as accurate as a GPU's own (`exp` at most 2 units in the last place from the exact
//! value, `tanh` and `log1p` at most 3, measured over millions of inputs by the tests; CUDA documents
//! 2 for `expf` and `tanhf` and 1 for `log1pf`),
//! and they make a reply independent of where it was computed. The cost was a change in the last bits of every logit when they were introduced
//! (in tenslib v0.16, where this code began), within the tolerances every check against llama.cpp and against the
//! reference implementations uses.
//!
//! ## cos, sin, ln and powers
//!
//! The rotary position tables need `cos` and `sin` of every position's angles, and a power and a logarithm of
//! the model's settings. The platform's differ too: over a model's rotary angles, glibc 2.41's `sinf` and `cosf`
//! are a last bit away from the correctly rounded value for about 1.2% of them and macOS's for about 0.03%, on
//! different angles, so a prompt's logits were not the same bits on Linux and on macOS (a single token's were:
//! position 0 is rotated by nothing).
//!
//! ```text
//!   sin_cos(x)   float64 inside: n = round(|x| 2/pi), r = |x| - n pi/2 (pi/2 in two parts), the two series in r^2,
//!                the quadrant by masks; each result rounded once to f32
//!   ln64(x)      x = m 2^k, 2 atanh((m - 1)/(m + 1)) by its series, plus k ln 2 (ln 2 in two parts)
//!   pow64(x, y)  e^(y ln x) with the series of e^r (exp64); a small whole y by multiplications
//! ```
//!
//! `ln`, `log2` and `powf` are these for f32 values, rounded once; `ln_slice`, `log2_slice` and `cos_sin_slice`
//! compute many values at a time, which is how the samplers and the rotary tables call them (tenslib's samplers
//! take their exponentials, logarithms and powers from here, so that a seed gives the same text on every machine).
//!
//! DECISION: these replace the platform's functions wherever a model's results depend on them. Computed in
//! float64 and rounded once, `sin_cos` gives the correctly rounded f32 but for an argument in some hundreds of
//! millions (the tests compare it with the platform's float64 functions, rounded), which neither platform's own
//! does; the tables changed in the last bit of about one entry in a hundred on Linux when they were introduced.
//! A table is built four angles at a time with AVX2 and two with NEON, faster than the platform's calls were
//! (512 positions of 64 pairs, one thread: 7.5 -> 3.8 ns a pair on an i7-10700K, 2.4 -> 2.1 on an M6). A test
//! holds a fingerprint of their results, the same on every machine the tests run on.
//!
//! A model's graph names `exp` and `tanh` as the mathematical functions and leaves their rounding open, as it leaves
//! the order of a dot product's additions; this library fixes both (the order in `dot`).
//!
//! ## Rules for anyone changing this file
//!
//! - Every operation is a single IEEE operation on f32. `mul_add` is a fused multiply-add; a `*`
//!   followed by `+` is two roundings, and Rust never merges them. Keep it so in the GPU copy
//!   (`--fmad=false`).
//! - A change here changes results. Change the GPU copy in the same commit, and run the tests on a
//!   machine with a GPU.

/// ln 2, split so that `k * LN2_HI` is exact for every `|k| <= 255`: the high part has 15
/// significant bits (0x3F317200), the low part is the rest, rounded.
const LN2_HI: f32 = 0.693_145_75;
const LN2_LO: f32 = 1.428_606_8e-6;
/// 1 / ln 2, rounded.
const LOG2_E: f32 = std::f32::consts::LOG2_E;

/// Above this, e^x is larger than the largest f32 (ln of f32::MAX is 88.7228...).
const EXP_OVERFLOW: f32 = 88.722_84;
/// Below this, e^x is less than half the smallest subnormal f32 (2^-150 is e^-103.97...).
const EXP_UNDERFLOW: f32 = -103.972_08;

/// 2^k as an f32, for `-126 <= k <= 127`: the exponent field set directly. Exact.
#[inline(always)]
pub(crate) fn pow2(k: i32) -> f32 {
    debug_assert!((-126..=127).contains(&k));
    f32::from_bits(((k + 127) as u32) << 23)
}

/// e^r - 1 for |r| <= ln(2) / 2, as `r * q(r)`: the Taylor series to the 9th power, evaluated by
/// Horner's rule with fused multiply-adds. The terms left out are below 2^-31 of the result.
#[inline(always)]
fn expm1_reduced(r: f32) -> f32 {
    // 1/9!, 1/8!, ..., 1/2!, 1 (the coefficients of q, highest power first).
    let mut q = 2.755_731_9e-6_f32;
    q = q.mul_add(r, 2.480_158_7e-5);
    q = q.mul_add(r, 1.984_127e-4);
    q = q.mul_add(r, 1.388_888_9e-3);
    q = q.mul_add(r, 8.333_334e-3);
    q = q.mul_add(r, 4.166_666_8e-2);
    q = q.mul_add(r, 0.166_666_67);
    q = q.mul_add(r, 0.5);
    q = q.mul_add(r, 1.0);
    r * q
}

/// The integer nearest `x / ln 2` (ties to even) and the reduced argument `x - k ln 2`, which lies
/// within ln(2) / 2 of 0. `|x|` must be below 128 ln 2 or so, which the callers make sure of.
#[inline(always)]
fn reduce(x: f32) -> (i32, f32) {
    let k = (x * LOG2_E).round_ties_even();
    // k * LN2_HI is exact, so the first step loses nothing; the second adds the low part.
    let r = (-k).mul_add(LN2_HI, x);
    let r = (-k).mul_add(LN2_LO, r);
    (k as i32, r)
}

/// e^x, as defined in the module header.
///
/// NaN gives NaN, +inf gives +inf, -inf gives 0; results beyond the range of f32 are +inf and 0,
/// and results below the smallest normal number are subnormal, rounded once.
pub fn exp(x: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86::available() {
        // SAFETY: the CPU has the instructions `x86::exp` is compiled for.
        return unsafe { x86::exp(x) };
    }
    exp_defined(x)
}

/// `x[i] = exp(x[i])` for every i: [`exp`] eight values at a time where the CPU has AVX2 and FMA and four with NEON,
/// the same operations in the same order for each value, so the same bits.
pub fn exp_slice(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if x86::avx2() {
        // SAFETY: the CPU has AVX2 and FMA (just checked).
        unsafe { x86::exp_slice(x) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: the CPU has NEON (just checked).
        unsafe { arm::exp_slice(x) };
        return;
    }
    for v in x {
        *v = exp(*v);
    }
}

/// `x[i] = x[i] / (1 + exp(-x[i]))` (SiLU) for every i, as [`exp_slice`] computes `exp`.
pub fn silu_slice(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if x86::avx2() {
        // SAFETY: the CPU has AVX2 and FMA (just checked).
        unsafe { x86::silu_slice(x) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: the CPU has NEON (just checked).
        unsafe { arm::silu_slice(x) };
        return;
    }
    for v in x {
        *v /= 1.0 + exp(-*v);
    }
}

/// `g[i] = g[i] / (1 + exp(-g[i])) * u[i]` (SwiGLU) for every i below `g.len()`, as [`exp_slice`] computes
/// `exp`.
///
/// # Panics
///
/// If `u` is shorter than `g`.
pub fn swiglu_slice(g: &mut [f32], u: &[f32]) {
    let u = &u[..g.len()];
    #[cfg(target_arch = "x86_64")]
    if x86::avx2() {
        // SAFETY: the CPU has AVX2 and FMA (just checked); u is as long as g.
        unsafe { x86::swiglu_slice(g, u) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: the CPU has NEON (just checked); u is as long as g.
        unsafe { arm::swiglu_slice(g, u) };
        return;
    }
    for (gi, ui) in g.iter_mut().zip(u) {
        *gi = *gi / (1.0 + exp(-*gi)) * ui;
    }
}

/// [`exp`]'s operations.
#[inline(always)]
fn exp_defined(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x > EXP_OVERFLOW {
        return f32::INFINITY;
    }
    if x < EXP_UNDERFLOW {
        return 0.0;
    }
    let (k, r) = reduce(x);
    // e^r = 1 + (e^r - 1), in [0.7, 1.42].
    let p = 1.0 + expm1_reduced(r);
    // Now 2^k * p, for k in -150 ..= 128. In the normal range one exact multiplication does it. At
    // the ends two are needed; the first is exact, and only the second rounds (to a subnormal, or to
    // infinity).
    if k > 127 {
        p * pow2(127) * 2.0
    } else if k < -126 {
        p * pow2(k + 126) * pow2(-126)
    } else {
        p * pow2(k)
    }
}

/// e^y - 1 for `0 <= y <= 18.1`, the range [`tanh`] needs.
#[inline(always)]
fn expm1_nonnegative(y: f32) -> f32 {
    if y <= 0.346_573_6 {
        // ln(2) / 2: already reduced, and the series keeps the full precision of small values.
        return expm1_reduced(y);
    }
    let (k, r) = reduce(y);
    // e^y - 1 = 2^k (e^r - 1) + (2^k - 1). For 0 < k <= 27, 2^k - 1 is exact in f32.
    let s = pow2(k);
    s.mul_add(expm1_reduced(r), s - 1.0)
}

/// ln(x) for positive, finite, normal x, as defined in the module header; the callers make sure of the
/// argument (here [`log1p`] only, with x >= 1).
#[inline(always)]
fn ln_normal(x: f32) -> f32 {
    debug_assert!(x.is_finite() && x >= f32::MIN_POSITIVE);
    // x = m * 2^k with m in [sqrt(1/2), sqrt(2)): the exponent field and the fraction, then one
    // step down when m would be above sqrt(2). Both steps are exact.
    let bits = x.to_bits();
    let mut k = ((bits >> 23) & 0xFF) as i32 - 127;
    let mut m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    if m > std::f32::consts::SQRT_2 {
        m *= 0.5;
        k += 1;
    }
    // ln(m) = 2 atanh(s), s = (m - 1) / (m + 1); m - 1 is exact.
    let twice_atanh = twice_atanh((m - 1.0) / (m + 1.0));
    let kf = k as f32;
    // k ln 2 + 2 atanh(s), the small part first.
    kf.mul_add(LN2_HI, kf.mul_add(LN2_LO, twice_atanh))
}

/// 2 atanh(s) for |s| <= 0.1716: the odd series to s^13, whose next term is below 2^-35 of the
/// result, by Horner's rule in s^2.
#[inline(always)]
fn twice_atanh(s: f32) -> f32 {
    let s2 = s * s;
    let mut p = 2.0_f32 / 13.0;
    p = p.mul_add(s2, 2.0 / 11.0);
    p = p.mul_add(s2, 2.0 / 9.0);
    p = p.mul_add(s2, 2.0 / 7.0);
    p = p.mul_add(s2, 2.0 / 5.0);
    p = p.mul_add(s2, 2.0 / 3.0);
    (s * s2).mul_add(p, 2.0 * s)
}

/// ln(1 + y), as defined in the module header, for y >= 0 (the range softplus needs).
///
/// NaN gives NaN and +inf gives +inf.
pub fn log1p(y: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86::available() {
        // SAFETY: the CPU has the instructions `x86::log1p` is compiled for.
        return unsafe { x86::log1p(y) };
    }
    log1p_defined(y)
}

/// [`log1p`]'s operations.
#[inline(always)]
fn log1p_defined(y: f32) -> f32 {
    if y.is_nan() || y == f32::INFINITY {
        return y;
    }
    debug_assert!(y >= 0.0, "log1p is defined here for y >= 0");
    if y <= 0.414_213_57 {
        // ln(1 + y) = 2 atanh(y / (2 + y)) directly, which keeps the precision of small y. Below
        // sqrt(2) - 1 the argument is at most 0.1716.
        return twice_atanh(y / (2.0 + y));
    }
    let u = 1.0 + y;
    // (u - 1) is exact here, and y / (u - 1) corrects ln(u) for what rounding 1 + y lost.
    ln_normal(u) * (y / (u - 1.0))
}

/// The logistic function 1 / (1 + exp(-x)), with this file's `exp`.
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// softplus(x) = ln(1 + e^x), and x itself above 20, as ggml's `softplus` does.
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { log1p(exp(x)) }
}

/// tanh(x), as defined in the module header.
///
/// NaN gives NaN, and +-0 gives itself. From |x| = 9.01 on, the exact value rounds to +-1, which is
/// what is returned.
pub fn tanh(x: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86::available() {
        // SAFETY: the CPU has the instructions `x86::tanh` is compiled for.
        return unsafe { x86::tanh(x) };
    }
    tanh_defined(x)
}

/// `x[i] = tanh(x[i])` for every i: [`tanh`] eight values at a time where the CPU has AVX2 and FMA and four with
/// NEON, the same operations in the same order for each value, so the same bits.
pub fn tanh_slice(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if x86::avx2() {
        // SAFETY: the CPU has AVX2 and FMA (just checked).
        unsafe { x86::tanh_slice(x) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: the CPU has NEON (just checked).
        unsafe { arm::tanh_slice(x) };
        return;
    }
    for v in x {
        *v = tanh(*v);
    }
}

/// The coefficients of `expm1_reduced`'s polynomial after the first, highest power first, for the code that
/// evaluates it several values at a time.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const EXPM1_REST: [f32; 8] =
    [2.480_158_7e-5, 1.984_127e-4, 1.388_888_9e-3, 8.333_334e-3, 4.166_666_8e-2, 0.166_666_67, 0.5, 1.0];
/// The first, of the highest power.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const EXPM1_FIRST: f32 = 2.755_731_9e-6;
/// `expm1_nonnegative`'s limit of the arguments that need no reduction, and `tanh`'s of those whose result is 1.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const EXPM1_REDUCED_TO: f32 = 0.346_573_6;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const TANH_ONE_FROM: f32 = 9.01;

/// [`tanh`]'s operations.
#[inline(always)]
fn tanh_defined(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let a = x.abs();
    let t = if a >= 9.01 {
        1.0
    } else {
        let e = expm1_nonnegative(2.0 * a);
        e / (e + 2.0)
    };
    t.copysign(x)
}

// ---- cos and sin, ln and pow: float64 inside, rounded once ----

/// pi / 2 in two parts: the float64 nearest it, and what is left of it, to another 53 bits.
const PIO2_HI: f64 = f64::from_bits(0x3FF9_21FB_5444_2D18);
const PIO2_LO: f64 = f64::from_bits(0x3C91_A626_3314_5C07);
/// 2 / pi, rounded.
const TWO_OVER_PI: f64 = f64::from_bits(0x3FE4_5F30_6DC9_C883);
/// The first 256 bits of 2 / pi after the binary point, the lowest 64 of them first.
const TWO_OVER_PI_BITS: [u64; 4] =
    [0xFE51_63AB_DEBB_C561, 0xDB62_9599_3C43_9041, 0xFC27_57D1_F534_DDC0, 0xA2F9_836E_4E44_1529];
/// ln 2 in two parts, as [`PIO2_HI`] and [`PIO2_LO`] are pi / 2.
const LN2_HI_64: f64 = std::f64::consts::LN_2;
const LN2_LO_64: f64 = f64::from_bits(0x3C7A_BC9E_3B39_803F);

/// `1 / n!` for n below 19, each a single division of two exact numbers (18! is below 2^53).
const INVERSE_FACTORIALS: [f64; 19] = {
    let mut table = [1.0f64; 19];
    let (mut n, mut factorial) = (1, 1.0f64);
    while n < 19 {
        factorial *= n as f64;
        table[n] = 1.0 / factorial;
        n += 1;
    }
    table
};
/// The series of `sin(r) / r - 1` in `z = r^2`, after its factor `z`, highest power first: `1/17!, -1/15!, ...,
/// -1/3!`. For |r| <= pi / 4 the term left out, r^18 / 19!, is below 2^-63 of the result.
const SIN_SERIES: [f64; 8] = {
    let f = INVERSE_FACTORIALS;
    [f[17], -f[15], f[13], -f[11], f[9], -f[7], f[5], -f[3]]
};
/// The series of `cos(r) - 1 + z / 2` in `z = r^2`, after its factor `z^2`, highest power first: `-1/18!, 1/16!,
/// ..., 1/4!`. The term left out, r^20 / 20!, is below 2^-67.
const COS_SERIES: [f64; 8] = {
    let f = INVERSE_FACTORIALS;
    [-f[18], f[16], -f[14], f[12], -f[10], f[8], -f[6], f[4]]
};
/// The series of `e^r`, highest power first: `1/13!, ..., 1/2!, 1, 1`. For |r| <= ln(2) / 2 the term left out is
/// below 2^-57 of the result.
const EXP_SERIES: [f64; 14] = {
    let f = INVERSE_FACTORIALS;
    [f[13], f[12], f[11], f[10], f[9], f[8], f[7], f[6], f[5], f[4], f[3], f[2], 1.0, 1.0]
};
/// The series of `atanh(s) / s - 1` in `s^2`, after its factor `s^2`, highest power first: `1/23, 1/21, ..., 1/3`.
/// For |s| <= 0.1716 the term left out is below 2^-65.
const ATANH_SERIES: [f64; 11] = [
    1.0 / 23.0,
    1.0 / 21.0,
    1.0 / 19.0,
    1.0 / 17.0,
    1.0 / 15.0,
    1.0 / 13.0,
    1.0 / 11.0,
    1.0 / 9.0,
    1.0 / 7.0,
    1.0 / 5.0,
    1.0 / 3.0,
];

/// 2^k as an f64, for `-1022 <= k <= 1023`: the exponent field set directly. Exact.
#[inline(always)]
pub(crate) fn pow2_64(k: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&k));
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// `(sin(x), cos(x))`: the two computed in float64 from one reduced argument and each rounded once to f32.
///
/// ```text
///   n = round(|x| * 2 / pi)      r = |x| - n * pi / 2, with pi / 2 in two parts (three steps for |x| >= 2^24)
///   sin r, cos r                 their series in r^2, to r^17 and r^18
///   quadrant n mod 4             which of the two is which, and their signs; sin is odd
/// ```
///
/// Every step is one IEEE operation on f64 in a fixed order, so the bits are the same wherever this runs, which
/// the platform's own `sin` and `cos` are not (measured over a model's rotary angles: glibc 2.41 and macOS give a
/// different last bit on about one result in a hundred). The float64 value is within 2^-50 or so of the exact one,
/// so the f32 is the correctly rounded one but for an argument in some hundreds of millions.
///
/// NaN and the infinities give NaN; `sin(-0)` is -0.
pub fn sin_cos(x: f32) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if x86::available() {
        // SAFETY: the CPU has the instructions `x86::sin_cos` is compiled for.
        return unsafe { x86::sin_cos(x) };
    }
    sin_cos_defined(x)
}

/// `cos_sin[2 i] = cos(angles[i])` and `cos_sin[2 i + 1] = sin(angles[i])` for every i: [`sin_cos`] of each, the
/// same bits, four angles at a time where the CPU has AVX2 and FMA and two with NEON (float64 lanes), each step
/// the same IEEE operation as the scalar code's.
///
/// # Panics
///
/// If `cos_sin` is not two values for each angle.
pub fn cos_sin_slice(angles: &[f32], cos_sin: &mut [f32]) {
    assert_eq!(cos_sin.len(), 2 * angles.len(), "a cos and a sin for each angle");
    #[cfg(target_arch = "x86_64")]
    if x86::avx2() {
        // SAFETY: the CPU has AVX2 and FMA (just checked).
        return unsafe { x86::cos_sin_slice_avx2(angles, cos_sin) };
    }
    #[cfg(target_arch = "x86_64")]
    if x86::available() {
        // SAFETY: the CPU has the instructions `x86::cos_sin_slice` is compiled for.
        return unsafe { x86::cos_sin_slice(angles, cos_sin) };
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: the CPU has NEON (just checked).
        return unsafe { arm::cos_sin_slice(angles, cos_sin) };
    }
    cos_sin_slice_defined(angles, cos_sin);
}

/// [`cos_sin_slice`]'s loop.
#[inline(always)]
fn cos_sin_slice_defined(angles: &[f32], cos_sin: &mut [f32]) {
    for (pair, &angle) in cos_sin.as_chunks_mut::<2>().0.iter_mut().zip(angles) {
        let (sin, cos) = sin_cos_defined(angle);
        *pair = [cos, sin];
    }
}

/// [`sin_cos`]'s operations.
#[inline(always)]
fn sin_cos_defined(x: f32) -> (f32, f32) {
    if !x.is_finite() {
        return (f32::NAN, f32::NAN);
    }
    let a = f64::from(x.abs());
    let (quadrant, r) = if x.abs() < 16_777_216.0 {
        // n is below 2^24, so n * PIO2_HI has at most 77 bits and the fused step rounds x - n pi/2 once; the
        // second takes off the rest of pi / 2. What is left of pi / 2 after both parts, times n, is below 2^-83.
        let n = (a * TWO_OVER_PI).round_ties_even();
        let r = (-n).mul_add(PIO2_HI, a);
        (n as u64, (-n).mul_add(PIO2_LO, r))
    } else {
        reduce_large(x)
    };
    let z = r * r;
    let mut p = SIN_SERIES[0];
    for &c in &SIN_SERIES[1..] {
        p = p.mul_add(z, c);
    }
    let sin = (r * z).mul_add(p, r);
    let mut p = COS_SERIES[0];
    for &c in &COS_SERIES[1..] {
        p = p.mul_add(z, c);
    }
    let cos = (z * z).mul_add(p, (-0.5f64).mul_add(z, 1.0));
    // By the quadrant: (sin, cos), (cos, -sin), (-sin, -cos), (-cos, sin). Chosen by masks and sign bits, not by
    // branches: a model's angles fall in the quadrants in no order a processor could predict.
    let swap = 0u64.wrapping_sub(quadrant & 1);
    let pick = |mask: u64, yes: f64, no: f64| (yes.to_bits() & mask) | (no.to_bits() & !mask);
    let sin_sign = ((quadrant & 2) << 62) ^ (u64::from(x.to_bits() >> 31) << 63);
    let cos_sign = ((quadrant + 1) & 2) << 62;
    let sin_out = f64::from_bits(pick(swap, cos, sin) ^ sin_sign);
    let cos_out = f64::from_bits(pick(swap, sin, cos) ^ cos_sign);
    (sin_out as f32, cos_out as f32)
}

/// The quadrant and the reduced argument of [`sin_cos`] for `|x| >= 2^24`, where `n` is too large for the
/// multiplications by pi / 2 to be exact: `|x| * 2 / pi` modulo 4 in integers.
///
/// `|x|` is `m * 2^e` with `m` below 2^24 and `e` from 1 to 104. Of `2 / pi * 2^e`, the bits worth 4 and more
/// change nothing modulo 4 when multiplied by the integer `m`, so 90 bits of it are taken, worth 2 down to 2^-88;
/// `m` times those, again modulo 4, is `|x| * 2 / pi` to within 2^-64. The nearest whole number is the quadrant
/// and the rest, times pi / 2, the reduced argument.
#[cold]
fn reduce_large(x: f32) -> (u64, f64) {
    let bits = x.to_bits() & 0x7FFF_FFFF;
    let m = u128::from((bits & 0x007F_FFFF) | 0x0080_0000);
    let e = (bits >> 23) as usize - 150;
    // Bit `start` of the 256 is the one worth 2^-88 of `2 / pi * 2^e`.
    let start = 168 - e;
    let (limb, offset) = (start / 64, start % 64);
    let at = |i: usize| TWO_OVER_PI_BITS.get(i).map_or(0, |&word| u128::from(word));
    let mut window = (at(limb) | (at(limb + 1) << 64)) >> offset;
    if offset > 0 {
        window |= at(limb + 2) << (128 - offset);
    }
    let ninety = (1u128 << 90) - 1;
    let product = (m * (window & ninety)) & ninety;
    let quadrant = (product + (1u128 << 87)) >> 88;
    let fraction = product as i128 - ((quadrant as i128) << 88);
    // 2^-88, exactly.
    let scale = f64::from_bits((1023 - 88) << 52);
    ((quadrant & 3) as u64, fraction as f64 * scale * PIO2_HI)
}

/// ln(x) in float64, from IEEE operations in a fixed order: `x = m 2^k` with m in [sqrt(1/2), sqrt(2)), `ln m = 2
/// atanh((m - 1) / (m + 1))` by its series, and `k ln 2` with ln 2 in two parts. Within a few 2^-53 of the exact
/// value (not the correctly rounded float64: it is here for results that are rounded to f32).
///
/// A negative number gives NaN, zero gives -inf, +inf gives +inf, NaN gives NaN.
pub fn ln64(x: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if x86::available() {
        // SAFETY: the CPU has the instructions `x86::ln64` is compiled for.
        return unsafe { x86::ln64(x) };
    }
    ln64_defined(x)
}

/// [`ln64`]'s operations.
#[inline(always)]
fn ln64_defined(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    // A subnormal number first times 2^54, exactly, so that its exponent field says its size.
    let (x, lift) = if x < f64::MIN_POSITIVE { (x * pow2_64(54), -54) } else { (x, 0) };
    let bits = x.to_bits();
    let mut k = ((bits >> 52) & 0x7FF) as i32 - 1023 + lift;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        k += 1;
    }
    // m - 1 is exact.
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut p = ATANH_SERIES[0];
    for &c in &ATANH_SERIES[1..] {
        p = p.mul_add(s2, c);
    }
    let ln_m = (2.0 * s * s2).mul_add(p, 2.0 * s);
    let kf = f64::from(k);
    // k ln 2 + ln m, the small parts first.
    kf.mul_add(LN2_HI_64, kf.mul_add(LN2_LO_64, ln_m))
}

/// e^t in float64, as [`exp`] is defined for f32: `2^k * e^r` with `k = round(t / ln 2)` and the series of `e^r`,
/// IEEE operations in a fixed order. Within a few 2^-53 of the exact value (not the correctly rounded float64: it is
/// here for results that are rounded to f32).
///
/// NaN gives NaN, +inf gives +inf, -inf gives 0; results beyond the range of f64 are +inf and 0.
pub fn exp64(t: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if x86::available() {
        // SAFETY: the CPU has the instructions `x86::exp64` is compiled for.
        return unsafe { x86::exp64(t) };
    }
    exp64_defined(t)
}

/// [`exp64`]'s operations.
#[inline(always)]
fn exp64_defined(t: f64) -> f64 {
    if t.is_nan() {
        return t;
    }
    // Above ln of the largest f64; below ln of half the smallest subnormal one.
    if t > 709.782_712_893_384 {
        return f64::INFINITY;
    }
    if t < -745.133_219_101_941_2 {
        return 0.0;
    }
    let k = (t * std::f64::consts::LOG2_E).round_ties_even();
    let r = (-k).mul_add(LN2_HI_64, t);
    let r = (-k).mul_add(LN2_LO_64, r);
    let mut p = EXP_SERIES[0];
    for &c in &EXP_SERIES[1..] {
        p = p.mul_add(r, c);
    }
    // 2^k * p: one exact multiplication in the normal range, two at the ends, of which only the second rounds.
    let k = k as i32;
    if k > 1023 {
        p * pow2_64(1023) * 2.0
    } else if k < -1022 {
        p * pow2_64(k + 1022) * pow2_64(-1022)
    } else {
        p * pow2_64(k)
    }
}

/// x^y in float64, as `e^(y ln x)` with [`ln64`] and the series of `e^r`: IEEE operations in a fixed order. The
/// product `y ln x` is rounded, so the result is within about `|y ln x| * 2^-52` of the exact value in relative
/// terms: far inside an f32's last bit for every power a model's configuration takes, and not the correctly
/// rounded float64.
///
/// `y = 0` and `x = 1` give 1; a NaN gives NaN otherwise; zero gives 0 for a positive `y` and +inf for a negative
/// one; a whole `y` within 32 of zero is computed by multiplications; a negative `x` gives the power of `-x`,
/// negated for an odd whole `y`, and NaN for a `y` that is not whole.
pub fn pow64(x: f64, y: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if x86::available() {
        // SAFETY: the CPU has the instructions `x86::pow64` is compiled for.
        return unsafe { x86::pow64(x, y) };
    }
    pow64_defined(x, y)
}

/// [`pow64`]'s operations.
#[inline(always)]
fn pow64_defined(x: f64, y: f64) -> f64 {
    if y == 0.0 || x == 1.0 {
        return 1.0;
    }
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return if y > 0.0 { 0.0 } else { f64::INFINITY };
    }
    if y.trunc() == y && y.abs() <= 32.0 {
        // A small whole power by multiplications (squaring, at most ten of them), which is exact wherever the
        // result is a number f64 holds, as 2^10 or (-3)^3: the series would be a last bit or two off there.
        let (mut power, mut square, mut n) = (1.0, x, y.abs() as u32);
        while n > 0 {
            if n & 1 == 1 {
                power *= square;
            }
            square *= square;
            n >>= 1;
        }
        return if y < 0.0 { 1.0 / power } else { power };
    }
    if x < 0.0 {
        if y.trunc() != y {
            return f64::NAN;
        }
        // A whole y is odd when its half is not whole (every f64 from 2^53 up is even).
        let odd = (0.5 * y).trunc() != 0.5 * y;
        let power = exp64_defined(y * ln64_defined(-x));
        return if odd { -power } else { power };
    }
    exp64_defined(y * ln64_defined(x))
}

/// ln(x) for an f32: [`ln64`] of it, rounded once.
pub fn ln(x: f32) -> f32 {
    ln64(f64::from(x)) as f32
}

/// The base-2 logarithm of an f32: [`ln64`] of it times `1 / ln 2`, rounded once.
pub fn log2(x: f32) -> f32 {
    (ln64(f64::from(x)) * std::f64::consts::LOG2_E) as f32
}

/// `x[i] = ln(x[i])` for every i: [`ln`] of each, the same bits, four values at a time where the CPU has AVX2 and
/// FMA and two with NEON (float64 lanes), each step the same IEEE operation as the scalar code's.
pub fn ln_slice(x: &mut [f32]) {
    // Times 1 changes no float64.
    ln_scaled_slice(x, 1.0);
}

/// `x[i] = log2(x[i])` for every i: [`log2`] of each, the same bits, as [`ln_slice`] computes [`ln`].
pub fn log2_slice(x: &mut [f32]) {
    ln_scaled_slice(x, std::f64::consts::LOG2_E);
}

/// `x[i] = (ln64(x[i]) * scale) as f32` for every i, with the CPU's registers where it has code for them.
fn ln_scaled_slice(x: &mut [f32], scale: f64) {
    #[cfg(target_arch = "x86_64")]
    if x86::avx2() {
        // SAFETY: the CPU has AVX2 and FMA (just checked).
        return unsafe { x86::ln_scaled_slice_avx2(x, scale) };
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: the CPU has NEON (just checked).
        return unsafe { arm::ln_scaled_slice(x, scale) };
    }
    for v in x {
        *v = (ln64(f64::from(*v)) * scale) as f32;
    }
}

/// x^y for f32 values: [`pow64`] of them, rounded once.
pub fn powf(x: f32, y: f32) -> f32 {
    pow64(f64::from(x), f64::from(y)) as f32
}

/// The same functions compiled for x86-64 CPUs with FMA and SSE4.1, where `mul_add` is one instruction and
/// `round_ties_even` another. Compiled for the baseline x86-64 that Rust targets by default, each was a call
/// into the C library (about a dozen calls an `exp`, 37 ns): the activations of a mixture's 8 experts for one
/// token, 6,144 values, took 35 us on 8 threads. The operations and their order are the same, and a fused
/// multiply-add and a rounding to an integer are each one IEEE operation whichever does them, so the bits
/// are the same.
#[cfg(target_arch = "x86_64")]
mod x86 {
    /// Whether the CPU has FMA and SSE4.1 (the standard library keeps the answer after the first look).
    #[inline]
    pub(super) fn available() -> bool {
        std::arch::is_x86_feature_detected!("fma") && std::arch::is_x86_feature_detected!("sse4.1")
    }

    #[target_feature(enable = "fma,sse4.1")]
    pub(super) fn exp(x: f32) -> f32 {
        super::exp_defined(x)
    }

    /// Whether the CPU has AVX2 and FMA, for the eight-wide functions.
    #[inline]
    pub(super) fn avx2() -> bool {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }

    use std::arch::x86_64::*;

    /// [`super::exp_defined`] on eight values: each step the same IEEE operation, the cases chosen lane by lane
    /// where the scalar code branches (each case computed for every lane, the right one kept).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn exp8(x: __m256) -> __m256 {
        use super::{EXP_OVERFLOW, EXP_UNDERFLOW, LN2_HI, LN2_LO, LOG2_E};
        let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
            x,
            _mm256_set1_ps(LOG2_E),
        ));
        // -k, exactly (the sign flipped).
        let nk = _mm256_xor_ps(k, _mm256_set1_ps(-0.0));
        let r = _mm256_fmadd_ps(nk, _mm256_set1_ps(LN2_HI), x);
        let r = _mm256_fmadd_ps(nk, _mm256_set1_ps(LN2_LO), r);
        // expm1_reduced: Horner's rule, the same coefficients in the same order.
        let mut q = _mm256_set1_ps(2.755_731_9e-6);
        for c in [2.480_158_7e-5, 1.984_127e-4, 1.388_888_9e-3, 8.333_334e-3, 4.166_666_8e-2, 0.166_666_67, 0.5, 1.0] {
            q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(c));
        }
        let p = _mm256_add_ps(_mm256_set1_ps(1.0), _mm256_mul_ps(r, q));
        // 2^k * p: k within -126 ..= 127 one multiplication; above, p 2^127 2; below, p 2^(k + 126) 2^-126.
        let ki = _mm256_cvtps_epi32(k);
        let pow2 = |e: __m256i| {
            let e = _mm256_min_epi32(_mm256_max_epi32(e, _mm256_set1_epi32(-126)), _mm256_set1_epi32(127));
            _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(e, _mm256_set1_epi32(127))))
        };
        let normal = _mm256_mul_ps(p, pow2(ki));
        let high = _mm256_mul_ps(_mm256_mul_ps(p, pow2(_mm256_set1_epi32(127))), _mm256_set1_ps(2.0));
        let low = _mm256_mul_ps(
            _mm256_mul_ps(p, pow2(_mm256_add_epi32(ki, _mm256_set1_epi32(126)))),
            pow2(_mm256_set1_epi32(-126)),
        );
        let above = _mm256_castsi256_ps(_mm256_cmpgt_epi32(ki, _mm256_set1_epi32(127)));
        let below = _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(-126), ki));
        let mut y = _mm256_blendv_ps(_mm256_blendv_ps(normal, high, above), low, below);
        // NaN gives itself; beyond the range, +inf and 0.
        y = _mm256_blendv_ps(y, _mm256_setzero_ps(), _mm256_cmp_ps::<_CMP_LT_OQ>(x, _mm256_set1_ps(EXP_UNDERFLOW)));
        y = _mm256_blendv_ps(
            y,
            _mm256_set1_ps(f32::INFINITY),
            _mm256_cmp_ps::<_CMP_GT_OQ>(x, _mm256_set1_ps(EXP_OVERFLOW)),
        );
        _mm256_blendv_ps(y, x, _mm256_cmp_ps::<_CMP_UNORD_Q>(x, x))
    }

    /// [`super::exp_slice`] with AVX2 and FMA.
    ///
    /// # Safety
    ///
    /// The CPU must have AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn exp_slice(x: &mut [f32]) {
        let (eights, rest) = x.as_chunks_mut::<8>();
        for c in eights {
            // SAFETY: `c` holds 8 floats; loadu and storeu need no alignment.
            unsafe { _mm256_storeu_ps(c.as_mut_ptr(), exp8(_mm256_loadu_ps(c.as_ptr()))) };
        }
        for v in rest {
            *v = super::exp_defined(*v);
        }
    }

    /// [`super::silu_slice`] with AVX2 and FMA: v / (1 + exp(-v)), as the scalar code divides.
    ///
    /// # Safety
    ///
    /// The CPU must have AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn silu_slice(x: &mut [f32]) {
        let (eights, rest) = x.as_chunks_mut::<8>();
        for c in eights {
            // SAFETY: `c` holds 8 floats; loadu needs no alignment.
            let v = unsafe { _mm256_loadu_ps(c.as_ptr()) };
            let e = exp8(_mm256_xor_ps(v, _mm256_set1_ps(-0.0)));
            let y = _mm256_div_ps(v, _mm256_add_ps(_mm256_set1_ps(1.0), e));
            // SAFETY: as above.
            unsafe { _mm256_storeu_ps(c.as_mut_ptr(), y) };
        }
        for v in rest {
            *v /= 1.0 + super::exp_defined(-*v);
        }
    }

    /// [`super::swiglu_slice`] with AVX2 and FMA: g / (1 + exp(-g)) * u.
    ///
    /// # Safety
    ///
    /// The CPU must have AVX2 and FMA; `u` must be as long as `g`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn swiglu_slice(g: &mut [f32], u: &[f32]) {
        let mut i = 0;
        while i + 8 <= g.len() {
            // SAFETY: i + 8 <= g.len() = u.len(); loadu and storeu need no alignment.
            unsafe {
                let v = _mm256_loadu_ps(g.as_ptr().add(i));
                let e = exp8(_mm256_xor_ps(v, _mm256_set1_ps(-0.0)));
                let y = _mm256_mul_ps(
                    _mm256_div_ps(v, _mm256_add_ps(_mm256_set1_ps(1.0), e)),
                    _mm256_loadu_ps(u.as_ptr().add(i)),
                );
                _mm256_storeu_ps(g.as_mut_ptr().add(i), y);
            }
            i += 8;
        }
        for (gi, ui) in g[i..].iter_mut().zip(&u[i..]) {
            *gi = *gi / (1.0 + super::exp_defined(-*gi)) * ui;
        }
    }

    /// [`super::tanh_defined`] on eight values, as [`exp8`] is `exp_defined`: both cases of `expm1_nonnegative`
    /// computed for every lane and the right one kept, then the lanes whose result is 1, the sign, and NaN.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn tanh8(x: __m256) -> __m256 {
        use super::{EXPM1_FIRST, EXPM1_REDUCED_TO, EXPM1_REST, LN2_HI, LN2_LO, LOG2_E, TANH_ONE_FROM};
        let sign = _mm256_set1_ps(-0.0);
        let a = _mm256_andnot_ps(sign, x);
        let y = _mm256_mul_ps(_mm256_set1_ps(2.0), a);
        // expm1_reduced: r * q(r), Horner's rule with the same coefficients in the same order.
        let expm1_reduced = |r: __m256| {
            let mut q = _mm256_set1_ps(EXPM1_FIRST);
            for c in EXPM1_REST {
                q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(c));
            }
            _mm256_mul_ps(r, q)
        };
        // y above ln(2) / 2: reduce, then s expm1(r) + (s - 1) with s = 2^k. Where the result is 1 or a NaN, k is
        // out of range and whatever this gives is not kept; the exponent is held inside f32's so that it is a
        // number all the same.
        let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
            y,
            _mm256_set1_ps(LOG2_E),
        ));
        let nk = _mm256_xor_ps(k, sign);
        let r = _mm256_fmadd_ps(nk, _mm256_set1_ps(LN2_HI), y);
        let r = _mm256_fmadd_ps(nk, _mm256_set1_ps(LN2_LO), r);
        let ki =
            _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(k), _mm256_setzero_si256()), _mm256_set1_epi32(127));
        let s = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(ki, _mm256_set1_epi32(127))));
        let reduced = _mm256_fmadd_ps(s, expm1_reduced(r), _mm256_sub_ps(s, _mm256_set1_ps(1.0)));
        let small = _mm256_cmp_ps::<_CMP_LE_OQ>(y, _mm256_set1_ps(EXPM1_REDUCED_TO));
        let e = _mm256_blendv_ps(reduced, expm1_reduced(y), small);
        let t = _mm256_div_ps(e, _mm256_add_ps(e, _mm256_set1_ps(2.0)));
        let one = _mm256_cmp_ps::<_CMP_GE_OQ>(a, _mm256_set1_ps(TANH_ONE_FROM));
        let t = _mm256_blendv_ps(t, _mm256_set1_ps(1.0), one);
        // copysign: t is not negative, so x's sign bit is put on it.
        let t = _mm256_or_ps(t, _mm256_and_ps(sign, x));
        _mm256_blendv_ps(t, x, _mm256_cmp_ps::<_CMP_UNORD_Q>(x, x))
    }

    /// [`super::tanh_slice`] with AVX2 and FMA.
    ///
    /// # Safety
    ///
    /// The CPU must have AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn tanh_slice(x: &mut [f32]) {
        let (eights, rest) = x.as_chunks_mut::<8>();
        for c in eights {
            // SAFETY: `c` holds 8 floats; loadu and storeu need no alignment.
            unsafe { _mm256_storeu_ps(c.as_mut_ptr(), tanh8(_mm256_loadu_ps(c.as_ptr()))) };
        }
        for v in rest {
            *v = super::tanh_defined(*v);
        }
    }

    #[target_feature(enable = "fma,sse4.1")]
    pub(super) fn log1p(y: f32) -> f32 {
        super::log1p_defined(y)
    }

    #[target_feature(enable = "fma,sse4.1")]
    pub(super) fn tanh(x: f32) -> f32 {
        super::tanh_defined(x)
    }

    #[target_feature(enable = "fma,sse4.1")]
    pub(super) fn sin_cos(x: f32) -> (f32, f32) {
        super::sin_cos_defined(x)
    }

    #[target_feature(enable = "fma,sse4.1")]
    pub(super) fn cos_sin_slice(angles: &[f32], cos_sin: &mut [f32]) {
        super::cos_sin_slice_defined(angles, cos_sin);
    }

    /// [`super::cos_sin_slice`] with AVX2 and FMA: [`super::sin_cos_defined`] on four angles at a time, in four
    /// float64 lanes, the quadrant's choice and signs by masks as there. Four with an angle of 2^24 or more among
    /// them, or one that is not a number, go one at a time through the scalar code, as the angles past the last
    /// four do.
    ///
    /// # Safety
    ///
    /// The CPU must have AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn cos_sin_slice_avx2(angles: &[f32], cos_sin: &mut [f32]) {
        use super::{COS_SERIES, PIO2_HI, PIO2_LO, SIN_SERIES, TWO_OVER_PI};
        let (fours, rest) = angles.as_chunks::<4>();
        let (out_fours, out_rest) = cos_sin.as_chunks_mut::<8>();
        let sign = _mm256_set1_pd(-0.0);
        let (one, two) = (_mm256_set1_epi64x(1), _mm256_set1_epi64x(2));
        for (four, out) in fours.iter().zip(out_fours) {
            // SAFETY: `four` holds 4 floats; loadu needs no alignment.
            let x = _mm256_cvtps_pd(unsafe { _mm_loadu_ps(four.as_ptr()) });
            let a = _mm256_andnot_pd(sign, x);
            let in_range = _mm256_cmp_pd::<_CMP_LT_OQ>(a, _mm256_set1_pd(16_777_216.0));
            if _mm256_movemask_pd(in_range) != 0b1111 {
                super::cos_sin_slice_defined(four, out);
                continue;
            }
            let n = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_pd(
                a,
                _mm256_set1_pd(TWO_OVER_PI),
            ));
            // fnmadd(n, c, a) is fma(-n, c, a).
            let r = _mm256_fnmadd_pd(n, _mm256_set1_pd(PIO2_HI), a);
            let r = _mm256_fnmadd_pd(n, _mm256_set1_pd(PIO2_LO), r);
            let z = _mm256_mul_pd(r, r);
            let mut p = _mm256_set1_pd(SIN_SERIES[0]);
            for &c in &SIN_SERIES[1..] {
                p = _mm256_fmadd_pd(p, z, _mm256_set1_pd(c));
            }
            let sin = _mm256_fmadd_pd(_mm256_mul_pd(r, z), p, r);
            let mut p = _mm256_set1_pd(COS_SERIES[0]);
            for &c in &COS_SERIES[1..] {
                p = _mm256_fmadd_pd(p, z, _mm256_set1_pd(c));
            }
            let half = _mm256_fmadd_pd(_mm256_set1_pd(-0.5), z, _mm256_set1_pd(1.0));
            let cos = _mm256_fmadd_pd(_mm256_mul_pd(z, z), p, half);
            // n is a whole number below 2^24: exact as a 32-bit integer, then in 64-bit lanes for the masks.
            let q = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(n));
            let swap = _mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(q, one), one));
            let sin_sign = _mm256_xor_pd(
                _mm256_castsi256_pd(_mm256_slli_epi64::<62>(_mm256_and_si256(q, two))),
                _mm256_and_pd(sign, x),
            );
            let cos_sign =
                _mm256_castsi256_pd(_mm256_slli_epi64::<62>(_mm256_and_si256(_mm256_add_epi64(q, one), two)));
            let sin_out = _mm256_xor_pd(_mm256_blendv_pd(sin, cos, swap), sin_sign);
            let cos_out = _mm256_xor_pd(_mm256_blendv_pd(cos, sin, swap), cos_sign);
            // Each rounded once to f32, then cos and sin side by side.
            let (s, c) = (_mm256_cvtpd_ps(sin_out), _mm256_cvtpd_ps(cos_out));
            // SAFETY: `out` holds 8 floats; storeu needs no alignment.
            unsafe {
                _mm_storeu_ps(out.as_mut_ptr(), _mm_unpacklo_ps(c, s));
                _mm_storeu_ps(out.as_mut_ptr().add(4), _mm_unpackhi_ps(c, s));
            }
        }
        super::cos_sin_slice_defined(rest, out_rest);
    }

    #[target_feature(enable = "fma,sse4.1")]
    pub(super) fn ln64(x: f64) -> f64 {
        super::ln64_defined(x)
    }

    #[target_feature(enable = "fma,sse4.1")]
    pub(super) fn exp64(t: f64) -> f64 {
        super::exp64_defined(t)
    }

    /// [`super::ln_scaled_slice`] with AVX2 and FMA: [`super::ln64_defined`] on four values at a time, in four
    /// float64 lanes, each times `scale` and rounded once to f32. Four with a value among them that is not a positive finite number (zero,
    /// a negative number, an infinity, a NaN) go one at a time through the scalar code, as the values past the
    /// last four do. An f32 as a float64 is never subnormal, so that case of the scalar code does not arise.
    ///
    /// # Safety
    ///
    /// The CPU must have AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn ln_scaled_slice_avx2(x: &mut [f32], scale: f64) {
        use super::{ATANH_SERIES, LN2_HI_64, LN2_LO_64};
        let (fours, rest) = x.as_chunks_mut::<4>();
        // The low 32 bits of each 64-bit lane, side by side.
        let low_halves = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        for four in fours {
            // SAFETY: `four` holds 4 floats; loadu needs no alignment.
            let v = _mm256_cvtps_pd(unsafe { _mm_loadu_ps(four.as_ptr()) });
            let positive = _mm256_cmp_pd::<_CMP_GT_OQ>(v, _mm256_setzero_pd());
            let finite = _mm256_cmp_pd::<_CMP_LT_OQ>(v, _mm256_set1_pd(f64::INFINITY));
            if _mm256_movemask_pd(_mm256_and_pd(positive, finite)) != 0b1111 {
                for value in four.iter_mut() {
                    *value = (super::ln64_defined(f64::from(*value)) * scale) as f32;
                }
                continue;
            }
            // v = m 2^k: the exponent field and the fraction, then one step down where m is above sqrt(2).
            let bits = _mm256_castpd_si256(v);
            let exponents = _mm256_permutevar8x32_epi32(_mm256_srli_epi64::<52>(bits), low_halves);
            let k = _mm256_cvtepi32_pd(_mm_sub_epi32(_mm256_castsi256_si128(exponents), _mm_set1_epi32(1023)));
            let m = _mm256_castsi256_pd(_mm256_or_si256(
                _mm256_and_si256(bits, _mm256_set1_epi64x(0x000F_FFFF_FFFF_FFFF)),
                _mm256_set1_epi64x(0x3FF0_0000_0000_0000),
            ));
            let above = _mm256_cmp_pd::<_CMP_GT_OQ>(m, _mm256_set1_pd(std::f64::consts::SQRT_2));
            let m = _mm256_blendv_pd(m, _mm256_mul_pd(m, _mm256_set1_pd(0.5)), above);
            let k = _mm256_add_pd(k, _mm256_and_pd(above, _mm256_set1_pd(1.0)));
            let one = _mm256_set1_pd(1.0);
            let s = _mm256_div_pd(_mm256_sub_pd(m, one), _mm256_add_pd(m, one));
            let s2 = _mm256_mul_pd(s, s);
            let mut p = _mm256_set1_pd(ATANH_SERIES[0]);
            for &c in &ATANH_SERIES[1..] {
                p = _mm256_fmadd_pd(p, s2, _mm256_set1_pd(c));
            }
            let twice = _mm256_mul_pd(_mm256_set1_pd(2.0), s);
            let ln_m = _mm256_fmadd_pd(_mm256_mul_pd(twice, s2), p, twice);
            let ln = _mm256_fmadd_pd(k, _mm256_set1_pd(LN2_HI_64), _mm256_fmadd_pd(k, _mm256_set1_pd(LN2_LO_64), ln_m));
            // SAFETY: `four` holds 4 floats; storeu needs no alignment.
            unsafe { _mm_storeu_ps(four.as_mut_ptr(), _mm256_cvtpd_ps(_mm256_mul_pd(ln, _mm256_set1_pd(scale)))) };
        }
        for value in rest {
            *value = (super::ln64_defined(f64::from(*value)) * scale) as f32;
        }
    }

    #[target_feature(enable = "fma,sse4.1")]
    pub(super) fn pow64(x: f64, y: f64) -> f64 {
        super::pow64_defined(x, y)
    }
}

/// The slices with NEON (AArch64), four values at a time: `x86`'s functions with NEON's instructions, each step the
/// same IEEE operation as the scalar code's (a fused multiply-add, a rounding to the nearest integer with ties to
/// even, a division), the cases chosen lane by lane where the scalar code branches. The scalar functions need no
/// second build here: every AArch64 CPU has those operations as single instructions.
#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;

    use super::{
        EXP_OVERFLOW, EXP_UNDERFLOW, EXPM1_FIRST, EXPM1_REDUCED_TO, EXPM1_REST, LN2_HI, LN2_LO, LOG2_E, TANH_ONE_FROM,
    };

    /// `expm1_reduced` on four values: `r * q(r)`, Horner's rule with the same coefficients in the same order.
    #[inline]
    #[target_feature(enable = "neon")]
    fn expm1_reduced4(r: float32x4_t) -> float32x4_t {
        let mut q = vdupq_n_f32(EXPM1_FIRST);
        for c in EXPM1_REST {
            // vfmaq_f32(z, a, b) is fma(a, b, z).
            q = vfmaq_f32(vdupq_n_f32(c), q, r);
        }
        vmulq_f32(r, q)
    }

    /// `reduce` on four values: `k` (as a float) and `x - k ln 2`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn reduce4(x: float32x4_t) -> (float32x4_t, float32x4_t) {
        let k = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(LOG2_E)));
        let nk = vnegq_f32(k);
        let r = vfmaq_f32(x, nk, vdupq_n_f32(LN2_HI));
        (k, vfmaq_f32(r, nk, vdupq_n_f32(LN2_LO)))
    }

    /// `pow2` on four exponents, each held within `low ..= 127` first.
    #[inline]
    #[target_feature(enable = "neon")]
    fn pow2(e: int32x4_t, low: i32) -> float32x4_t {
        let e = vminq_s32(vmaxq_s32(e, vdupq_n_s32(low)), vdupq_n_s32(127));
        vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(e, vdupq_n_s32(127))))
    }

    /// [`super::exp_defined`] on four values.
    #[inline]
    #[target_feature(enable = "neon")]
    fn exp4(x: float32x4_t) -> float32x4_t {
        let (k, r) = reduce4(x);
        let p = vaddq_f32(vdupq_n_f32(1.0), expm1_reduced4(r));
        // 2^k * p: k within -126 ..= 127 one multiplication; above, p 2^127 2; below, p 2^(k + 126) 2^-126. k is
        // a whole number, so the conversion is exact; out of an integer's range (x beyond the limits below, or a
        // NaN) it is some integer, and the lane is replaced.
        let ki = vcvtq_s32_f32(k);
        let normal = vmulq_f32(p, pow2(ki, -126));
        let high = vmulq_f32(vmulq_f32(p, pow2(vdupq_n_s32(127), -126)), vdupq_n_f32(2.0));
        let low = vmulq_f32(vmulq_f32(p, pow2(vaddq_s32(ki, vdupq_n_s32(126)), -126)), pow2(vdupq_n_s32(-126), -126));
        let above = vcgtq_s32(ki, vdupq_n_s32(127));
        let below = vcltq_s32(ki, vdupq_n_s32(-126));
        let mut y = vbslq_f32(below, low, vbslq_f32(above, high, normal));
        // Beyond the range, 0 and +inf; NaN gives itself (a NaN is not equal to itself).
        y = vbslq_f32(vcltq_f32(x, vdupq_n_f32(EXP_UNDERFLOW)), vdupq_n_f32(0.0), y);
        y = vbslq_f32(vcgtq_f32(x, vdupq_n_f32(EXP_OVERFLOW)), vdupq_n_f32(f32::INFINITY), y);
        vbslq_f32(vceqq_f32(x, x), y, x)
    }

    /// [`super::tanh_defined`] on four values: both cases of `expm1_nonnegative` computed for every lane and the
    /// right one kept, then the lanes whose result is 1, the sign, and NaN.
    #[inline]
    #[target_feature(enable = "neon")]
    fn tanh4(x: float32x4_t) -> float32x4_t {
        let a = vabsq_f32(x);
        let y = vmulq_f32(vdupq_n_f32(2.0), a);
        // y above ln(2) / 2: reduce, then s expm1(r) + (s - 1) with s = 2^k. Where the result is 1 or a NaN, k is
        // out of range and whatever this gives is not kept.
        let (k, r) = reduce4(y);
        let s = pow2(vcvtq_s32_f32(k), 0);
        let reduced = vfmaq_f32(vsubq_f32(s, vdupq_n_f32(1.0)), s, expm1_reduced4(r));
        let small = vcleq_f32(y, vdupq_n_f32(EXPM1_REDUCED_TO));
        let e = vbslq_f32(small, expm1_reduced4(y), reduced);
        let t = vdivq_f32(e, vaddq_f32(e, vdupq_n_f32(2.0)));
        let t = vbslq_f32(vcgeq_f32(a, vdupq_n_f32(TANH_ONE_FROM)), vdupq_n_f32(1.0), t);
        // copysign: x's sign bit, the rest of t.
        let t = vbslq_f32(vdupq_n_u32(0x8000_0000), x, t);
        vbslq_f32(vceqq_f32(x, x), t, x)
    }

    /// [`super::cos_sin_slice`] with NEON: [`super::sin_cos_defined`] on two angles at a time, in two float64
    /// lanes, the quadrant's choice and signs by masks as there. Two with an angle of 2^24 or more among them, or
    /// one that is not a number, go one at a time through the scalar code, as an angle past the last two does.
    ///
    /// # Safety
    ///
    /// The CPU must have NEON.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn cos_sin_slice(angles: &[f32], cos_sin: &mut [f32]) {
        use super::{COS_SERIES, PIO2_HI, PIO2_LO, SIN_SERIES, TWO_OVER_PI};
        let (twos, rest) = angles.as_chunks::<2>();
        let (out_twos, out_rest) = cos_sin.as_chunks_mut::<4>();
        let (one, two) = (vdupq_n_u64(1), vdupq_n_u64(2));
        for (pair, out) in twos.iter().zip(out_twos) {
            // SAFETY: `pair` holds 2 floats.
            let x = vcvt_f64_f32(unsafe { vld1_f32(pair.as_ptr()) });
            let a = vabsq_f64(x);
            let in_range = vcltq_f64(a, vdupq_n_f64(16_777_216.0));
            if vgetq_lane_u64::<0>(in_range) & vgetq_lane_u64::<1>(in_range) == 0 {
                super::cos_sin_slice_defined(pair, out);
                continue;
            }
            let n = vrndnq_f64(vmulq_f64(a, vdupq_n_f64(TWO_OVER_PI)));
            // vfmsq_f64(z, a, b) is fma(-a, b, z).
            let r = vfmsq_f64(a, n, vdupq_n_f64(PIO2_HI));
            let r = vfmsq_f64(r, n, vdupq_n_f64(PIO2_LO));
            let z = vmulq_f64(r, r);
            let mut p = vdupq_n_f64(SIN_SERIES[0]);
            for &c in &SIN_SERIES[1..] {
                p = vfmaq_f64(vdupq_n_f64(c), p, z);
            }
            let sin = vfmaq_f64(r, vmulq_f64(r, z), p);
            let mut p = vdupq_n_f64(COS_SERIES[0]);
            for &c in &COS_SERIES[1..] {
                p = vfmaq_f64(vdupq_n_f64(c), p, z);
            }
            let half = vfmaq_f64(vdupq_n_f64(1.0), vdupq_n_f64(-0.5), z);
            let cos = vfmaq_f64(half, vmulq_f64(z, z), p);
            // n is a whole number below 2^24: exact as an integer.
            let q = vreinterpretq_u64_s64(vcvtq_s64_f64(n));
            let swap = vtstq_u64(q, one);
            let x_sign = vandq_u64(vreinterpretq_u64_f64(x), vdupq_n_u64(1 << 63));
            let sin_sign = veorq_u64(vshlq_n_u64::<62>(vandq_u64(q, two)), x_sign);
            let cos_sign = vshlq_n_u64::<62>(vandq_u64(vaddq_u64(q, one), two));
            let sin_out = veorq_u64(vreinterpretq_u64_f64(vbslq_f64(swap, cos, sin)), sin_sign);
            let cos_out = veorq_u64(vreinterpretq_u64_f64(vbslq_f64(swap, sin, cos)), cos_sign);
            // Each rounded once to f32, then cos and sin side by side.
            let s = vcvt_f32_f64(vreinterpretq_f64_u64(sin_out));
            let c = vcvt_f32_f64(vreinterpretq_f64_u64(cos_out));
            // SAFETY: `out` holds 4 floats.
            unsafe { vst1q_f32(out.as_mut_ptr(), vcombine_f32(vzip1_f32(c, s), vzip2_f32(c, s))) };
        }
        super::cos_sin_slice_defined(rest, out_rest);
    }

    /// [`super::ln_scaled_slice`] with NEON: [`super::ln64_defined`] on two values at a time, in two float64 lanes,
    /// each times `scale` and rounded once to f32. Two with a value among them that is not a positive finite number go one at a time
    /// through the scalar code, as a value past the last two does. An f32 as a float64 is never subnormal, so that
    /// case of the scalar code does not arise.
    ///
    /// # Safety
    ///
    /// The CPU must have NEON.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn ln_scaled_slice(x: &mut [f32], scale: f64) {
        use super::{ATANH_SERIES, LN2_HI_64, LN2_LO_64};
        let (twos, rest) = x.as_chunks_mut::<2>();
        for pair in twos {
            // SAFETY: `pair` holds 2 floats.
            let v = vcvt_f64_f32(unsafe { vld1_f32(pair.as_ptr()) });
            let usable = vandq_u64(vcgtq_f64(v, vdupq_n_f64(0.0)), vcltq_f64(v, vdupq_n_f64(f64::INFINITY)));
            if vgetq_lane_u64::<0>(usable) & vgetq_lane_u64::<1>(usable) == 0 {
                for value in pair.iter_mut() {
                    *value = (super::ln64_defined(f64::from(*value)) * scale) as f32;
                }
                continue;
            }
            // v = m 2^k: the exponent field and the fraction, then one step down where m is above sqrt(2).
            let bits = vreinterpretq_u64_f64(v);
            let exponents = vreinterpretq_s64_u64(vshrq_n_u64::<52>(bits));
            let k = vcvtq_f64_s64(vsubq_s64(exponents, vdupq_n_s64(1023)));
            let m = vreinterpretq_f64_u64(vorrq_u64(
                vandq_u64(bits, vdupq_n_u64(0x000F_FFFF_FFFF_FFFF)),
                vdupq_n_u64(0x3FF0_0000_0000_0000),
            ));
            let above = vcgtq_f64(m, vdupq_n_f64(std::f64::consts::SQRT_2));
            let m = vbslq_f64(above, vmulq_f64(m, vdupq_n_f64(0.5)), m);
            let k = vaddq_f64(k, vreinterpretq_f64_u64(vandq_u64(above, vreinterpretq_u64_f64(vdupq_n_f64(1.0)))));
            let one = vdupq_n_f64(1.0);
            let s = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
            let s2 = vmulq_f64(s, s);
            let mut p = vdupq_n_f64(ATANH_SERIES[0]);
            for &c in &ATANH_SERIES[1..] {
                p = vfmaq_f64(vdupq_n_f64(c), p, s2);
            }
            let twice = vmulq_f64(vdupq_n_f64(2.0), s);
            let ln_m = vfmaq_f64(twice, vmulq_f64(twice, s2), p);
            let ln = vfmaq_f64(vfmaq_f64(ln_m, k, vdupq_n_f64(LN2_LO_64)), k, vdupq_n_f64(LN2_HI_64));
            // SAFETY: `pair` holds 2 floats.
            unsafe { vst1_f32(pair.as_mut_ptr(), vcvt_f32_f64(vmulq_f64(ln, vdupq_n_f64(scale)))) };
        }
        for value in rest {
            *value = (super::ln64_defined(f64::from(*value)) * scale) as f32;
        }
    }

    /// [`super::exp_slice`] with NEON.
    ///
    /// # Safety
    ///
    /// The CPU must have NEON.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn exp_slice(x: &mut [f32]) {
        let (fours, rest) = x.as_chunks_mut::<4>();
        for c in fours {
            // SAFETY: `c` holds 4 floats.
            unsafe { vst1q_f32(c.as_mut_ptr(), exp4(vld1q_f32(c.as_ptr()))) };
        }
        for v in rest {
            *v = super::exp_defined(*v);
        }
    }

    /// [`super::tanh_slice`] with NEON.
    ///
    /// # Safety
    ///
    /// The CPU must have NEON.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn tanh_slice(x: &mut [f32]) {
        let (fours, rest) = x.as_chunks_mut::<4>();
        for c in fours {
            // SAFETY: `c` holds 4 floats.
            unsafe { vst1q_f32(c.as_mut_ptr(), tanh4(vld1q_f32(c.as_ptr()))) };
        }
        for v in rest {
            *v = super::tanh_defined(*v);
        }
    }

    /// [`super::silu_slice`] with NEON: v / (1 + exp(-v)), as the scalar code divides.
    ///
    /// # Safety
    ///
    /// The CPU must have NEON.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn silu_slice(x: &mut [f32]) {
        let (fours, rest) = x.as_chunks_mut::<4>();
        for c in fours {
            // SAFETY: `c` holds 4 floats.
            unsafe {
                let v = vld1q_f32(c.as_ptr());
                vst1q_f32(c.as_mut_ptr(), vdivq_f32(v, vaddq_f32(vdupq_n_f32(1.0), exp4(vnegq_f32(v)))));
            }
        }
        for v in rest {
            *v /= 1.0 + super::exp_defined(-*v);
        }
    }

    /// [`super::swiglu_slice`] with NEON: g / (1 + exp(-g)) * u.
    ///
    /// # Safety
    ///
    /// The CPU must have NEON; `u` must be as long as `g`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn swiglu_slice(g: &mut [f32], u: &[f32]) {
        let (fours, rest) = g.as_chunks_mut::<4>();
        let (u_fours, u_rest) = u.as_chunks::<4>();
        for (c, uc) in fours.iter_mut().zip(u_fours) {
            // SAFETY: `c` and `uc` hold 4 floats each.
            unsafe {
                let v = vld1q_f32(c.as_ptr());
                let silu = vdivq_f32(v, vaddq_f32(vdupq_n_f32(1.0), exp4(vnegq_f32(v))));
                vst1q_f32(c.as_mut_ptr(), vmulq_f32(silu, vld1q_f32(uc.as_ptr())));
            }
        }
        for (gi, ui) in rest.iter_mut().zip(u_rest) {
            *gi = *gi / (1.0 + super::exp_defined(-*gi)) * ui;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The functions for several values at a time (eight with AVX2, four with NEON) give the scalar ones' bits:
    /// over the whole range in small steps, at the cases' edges, and on the special values.
    #[test]
    fn several_at_a_time_give_the_same_bits() {
        let mut xs: Vec<f32> = (0..2_000_000).map(|i| -110.0 + i as f32 * 1.03e-4).collect();
        xs.extend([
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            88.72283,
            88.722_84,
            88.722_85,
            -103.972_08,
            -103.972_07,
            -103.972_09,
            -87.3,
            -88.0,
            -89.4,
            88.0,
            87.9,
            1e-30,
            -1e-30,
            f32::MIN_POSITIVE,
        ]);
        for x0 in [-87.33655, -87.33654, 88.0297, 88.0298] {
            for d in -40..40 {
                xs.push(f32::from_bits((x0 as f32).to_bits().wrapping_add_signed(d)));
            }
        }
        let mut e = xs.clone();
        exp_slice(&mut e);
        let mut si = xs.clone();
        silu_slice(&mut si);
        let u: Vec<f32> = xs.iter().map(|v| 0.37 - v * 0.01).collect();
        let mut sw = xs.clone();
        swiglu_slice(&mut sw, &u);
        // tanh's range is narrow: the same count of values within it, each bit pattern around its cases' edges,
        // and the wide ones above, whose results are 1 and -1.
        let mut ts: Vec<f32> = (0..2_000_000).map(|i| -9.5 + i as f32 * 9.5e-6).collect();
        ts.extend(inputs(-0.4, 0.4, 100_000));
        ts.extend(&xs);
        ts.extend([9.01, -9.01, 9.009_999, 0.173_286_8, -0.173_286_8, 1e-38, -1e-38, 3.4e38, -3.4e38]);
        let mut th = ts.clone();
        tanh_slice(&mut th);
        for (i, &x) in ts.iter().enumerate() {
            assert_eq!(th[i].to_bits(), tanh(x).to_bits(), "tanh({x})");
        }
        for (i, &x) in xs.iter().enumerate() {
            assert_eq!(e[i].to_bits(), exp(x).to_bits(), "exp({x})");
            assert_eq!(si[i].to_bits(), (x / (1.0 + exp(-x))).to_bits(), "silu({x})");
            assert_eq!(sw[i].to_bits(), (x / (1.0 + exp(-x)) * u[i]).to_bits(), "swiglu({x})");
        }
    }

    /// The distance in units in the last place between `got` and the exact value `want`, which is
    /// given in f64. Subnormal results count units of the smallest subnormal.
    fn ulps(got: f32, want: f64) -> f64 {
        let w = want as f32;
        if got.is_infinite() || w.is_infinite() {
            return if got == w { 0.0 } else { f64::INFINITY };
        }
        // The spacing of f32 values around the exact value.
        let spacing = if w == 0.0 {
            f64::from(f32::from_bits(1))
        } else {
            let next = f32::from_bits(w.abs().to_bits() + 1);
            f64::from(next) - f64::from(w.abs())
        };
        (f64::from(got) - want).abs() / spacing
    }

    /// Evenly spread f32 values in `[lo, hi]`, and every bit pattern near a few points of interest.
    fn inputs(lo: f32, hi: f32, count: usize) -> Vec<f32> {
        let mut values: Vec<f32> = (0..=count).map(|i| lo + (hi - lo) * (i as f32 / count as f32)).collect();
        for centre in [0.0f32, 1.0, -1.0, 0.346_573_6, -0.346_573_6, 9.01, -9.01, 88.72, -87.0, -103.0] {
            let bits = centre.to_bits();
            values.extend((0..200u32).map(|i| f32::from_bits(bits.wrapping_add(i).wrapping_sub(100))));
        }
        values.retain(|v| v.is_finite() && *v >= lo && *v <= hi);
        values
    }

    #[test]
    fn exp_is_within_two_units_in_the_last_place() {
        let mut worst = (0.0, 0.0f32);
        for x in inputs(-103.9, 88.7, 2_000_000) {
            let error = ulps(exp(x), f64::from(x).exp());
            if error > worst.0 {
                worst = (error, x);
            }
        }
        eprintln!("exp: at most {:.2} units, at {}", worst.0, worst.1);
        assert!(worst.0 <= 2.0, "exp({}) is {} units off", worst.1, worst.0);
    }

    #[test]
    fn tanh_is_within_three_units_in_the_last_place() {
        let mut worst = (0.0, 0.0f32);
        for x in inputs(-12.0, 12.0, 2_000_000) {
            let error = ulps(tanh(x), f64::from(x).tanh());
            if error > worst.0 {
                worst = (error, x);
            }
        }
        eprintln!("tanh: at most {:.2} units, at {}", worst.0, worst.1);
        assert!(worst.0 <= 3.0, "tanh({}) is {} units off", worst.1, worst.0);
    }

    #[test]
    fn log1p_is_within_three_units_in_the_last_place() {
        let mut worst = (0.0, 0.0f32);
        let mut inputs: Vec<f32> = (0..2_000_000).map(|i| (i as f32 / 2_000_000.0).powi(6) * 5e8).collect();
        inputs.extend((0..200u32).map(|i| f32::from_bits(1.0f32.to_bits() + i)));
        inputs.extend([1e-30, 1e-8, 5.9e-8, 6e-8, 0.4142, 0.4143, 1.0, 2.0, 1e20, f32::MAX]);
        for y in inputs {
            let error = ulps(log1p(y), f64::from(y).ln_1p());
            if error > worst.0 {
                worst = (error, y);
            }
        }
        eprintln!("log1p: at most {:.2} units, at {}", worst.0, worst.1);
        assert!(worst.0 <= 3.0, "log1p({}) is {} units off", worst.1, worst.0);
        assert_eq!(log1p(0.0), 0.0);
        assert_eq!(log1p(f32::INFINITY), f32::INFINITY);
        assert!(log1p(f32::NAN).is_nan());
    }

    /// The functions compiled with FMA and SSE4.1 (`x86`) give the bits of the same operations compiled for
    /// the baseline CPU, special values included.
    #[test]
    fn the_fma_build_gives_the_same_bits() {
        let mut xs = inputs(-110.0, 110.0, 200_000);
        xs.extend([0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 88.72, -103.97, 1e-30, -1e-30]);
        for &x in &xs {
            assert_eq!(exp(x).to_bits(), exp_defined(x).to_bits(), "exp({x})");
            assert_eq!(tanh(x).to_bits(), tanh_defined(x).to_bits(), "tanh({x})");
            let ((s, c), (ds, dc)) = (sin_cos(x), sin_cos_defined(x));
            assert_eq!((s.to_bits(), c.to_bits()), (ds.to_bits(), dc.to_bits()), "sin_cos({x})");
            if x > 0.0 {
                let (wide, power) = (f64::from(x), f64::from(x) * 0.37 - 20.0);
                assert_eq!(ln64(wide).to_bits(), ln64_defined(wide).to_bits(), "ln64({x})");
                assert_eq!(pow64(wide, power).to_bits(), pow64_defined(wide, power).to_bits(), "pow64({x}, {power})");
                assert_eq!(exp64(power).to_bits(), exp64_defined(power).to_bits(), "exp64({power})");
            }
            if x >= 0.0 || x.is_nan() {
                assert_eq!(log1p(x).to_bits(), log1p_defined(x).to_bits(), "log1p({x})");
            }
        }
    }

    /// The angles the tests of `sin_cos` use: evenly spread ones, a model's rotary angles (positions times the
    /// powers of a base), every bit pattern near the multiples of pi / 2 that f32 comes closest to, and numbers
    /// from 2^24 to the largest, where the reduction is the integer one.
    fn angles() -> Vec<f32> {
        let mut xs: Vec<f32> = (0..400_000).map(|i| -700.0 + i as f32 * 3.5e-3).collect();
        for base in [10_000.0f64, 500_000.0, 1_000_000.0] {
            for pos in (0..200_000).step_by(37) {
                // This file's own power, so that the angles are the same numbers on every machine.
                xs.extend((0..32).map(|i| (f64::from(pos) * pow64(base, -f64::from(i) / 32.0)) as f32));
            }
        }
        use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};
        for centre in [FRAC_PI_2, PI, 3.0 * FRAC_PI_2, TAU, FRAC_PI_4, 1e-6, 16_777_216.0, 1e9] {
            let bits = centre.to_bits();
            xs.extend((0..400u32).map(|i| f32::from_bits(bits.wrapping_add(i).wrapping_sub(200))));
        }
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        for _ in 0..200_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // Exponents from 2^24 up, any fraction, either sign.
            let exponent = 151 + (state >> 40) as u32 % 104;
            xs.push(f32::from_bits(((state as u32) & 0x807F_FFFF) | (exponent << 23)));
        }
        xs.extend([0.0, -0.0, f32::MAX, f32::MIN, f32::MIN_POSITIVE, 1e-45, 16_777_215.0, 16_777_216.0, 16_777_218.0]);
        xs
    }

    /// `sin_cos` against the platform's float64 functions rounded to f32 (which are right to within a last bit of
    /// f64, so their rounding is the correct one but for rare cases): no result more than one unit in the last
    /// place away, and all but a few in a hundred thousand the same.
    #[test]
    fn sin_and_cos_are_the_correctly_rounded_ones_nearly_always() {
        let xs = angles();
        let mut other = 0usize;
        for &x in &xs {
            let (s, c) = sin_cos(x);
            let (ws, wc) = (f64::from(x).sin(), f64::from(x).cos());
            assert!(ulps(s, ws) <= 1.0 && ulps(c, wc) <= 1.0, "sin_cos({x:e}) = ({s:e}, {c:e}), want ({ws:e}, {wc:e})");
            other +=
                usize::from(s.to_bits() != (ws as f32).to_bits()) + usize::from(c.to_bits() != (wc as f32).to_bits());
        }
        assert!(other * 20_000 < xs.len(), "{other} of {} results differ from the platform's rounded", 2 * xs.len());
    }

    /// `ln64` and `pow64` against the platform's, within the accuracy their descriptions give, and the f32 forms
    /// within a unit in the last place.
    #[test]
    fn ln_and_pow_are_within_their_stated_accuracy() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..300_000 {
            // Positive numbers over many magnitudes, and numbers near 1.
            let x = if next() < 0.5 { 2f64.powf(200.0 * next() - 100.0) } else { 0.5 + next() };
            let (got, want) = (ln64(x), x.ln());
            assert!(
                (got - want).abs() <= 4.0 * f64::EPSILON * want.abs().max(1e-300),
                "ln64({x:e}) = {got:e}, want {want:e}"
            );
            assert!(ulps(ln(x as f32), f64::from(x as f32).ln()) <= 1.0, "ln({x:e})");
            let y = 40.0 * next() - 20.0;
            let (got, want) = (pow64(x, y), x.powf(y));
            if want.is_finite() && want > f64::MIN_POSITIVE {
                let allowed = (y * x.ln()).abs().max(1.0) * 4.0 * f64::EPSILON;
                assert!((got - want).abs() <= allowed * want, "pow64({x:e}, {y}) = {got:e}, want {want:e}");
            }
        }
        // The powers a model's configuration takes: a base to minus two over the head's rotated values.
        for base in [10_000.0f32, 500_000.0, 1_000_000.0, 100.0] {
            for n_rot in [32usize, 64, 128, 256] {
                let y = -2.0 / n_rot as f32;
                assert!(ulps(powf(base, y), f64::from(base).powf(f64::from(y))) <= 1.0, "powf({base}, {y})");
            }
        }
    }

    /// `cos_sin_slice`, by whatever this CPU runs it with, is `sin_cos` of each angle, bit for bit: over all the test
    /// angles (the large ones and the ones that are not numbers among the others, so that groups are mixed), in a
    /// slice whose length is not a whole number of groups.
    #[test]
    fn several_angles_at_a_time_give_the_same_bits() {
        let mut xs = angles();
        for (i, special) in [f32::NAN, f32::INFINITY, 1e30, f32::NEG_INFINITY, 3e9].into_iter().enumerate() {
            xs.insert(1000 + 7 * i, special);
        }
        xs.truncate(xs.len() - xs.len() % 4 + 3);
        let mut table = vec![0.0f32; 2 * xs.len()];
        cos_sin_slice(&xs, &mut table);
        for (pair, &x) in table.as_chunks::<2>().0.iter().zip(&xs) {
            let (s, c) = sin_cos(x);
            assert_eq!((pair[0].to_bits(), pair[1].to_bits()), (c.to_bits(), s.to_bits()), "angle {x:e}");
        }
    }

    /// `ln_slice`, by whatever this CPU runs it with, is `ln` of each value, bit for bit: probabilities and other
    /// positive numbers of every size, with zeros, negative numbers, infinities and NaNs among them so that groups
    /// are mixed, in a slice whose length is not a whole number of groups. `log2` and `exp64` at known values.
    #[test]
    fn several_logarithms_at_a_time_give_the_same_bits() {
        let mut xs: Vec<f32> = (1..400_000).map(|i| i as f32 * 2.5e-6).collect();
        xs.extend((0..200_000u32).map(|i| f32::from_bits(i.wrapping_mul(10_007) % 0x7F80_0000 + 1)));
        for (i, special) in [0.0, -0.0, -1.5, f32::INFINITY, f32::NAN, f32::NEG_INFINITY, 1e-45].into_iter().enumerate()
        {
            xs.insert(500 + 11 * i, special);
        }
        xs.truncate(xs.len() - xs.len() % 4 + 3);
        let (mut got, mut got2) = (xs.clone(), xs.clone());
        ln_slice(&mut got);
        log2_slice(&mut got2);
        for ((&g, &g2), &x) in got.iter().zip(&got2).zip(&xs) {
            let (want, want2) = (ln(x), log2(x));
            assert!(g.to_bits() == want.to_bits() || (g.is_nan() && want.is_nan()), "ln({x:e}) = {g:e}, want {want:e}");
            assert!(g2.to_bits() == want2.to_bits() || (g2.is_nan() && want2.is_nan()), "log2({x:e}) = {g2:e}");
        }
        assert_eq!((log2(8.0), log2(0.25), log2(1.0)), (3.0, -2.0, 0.0));
        assert_eq!((exp64(0.0), exp64(f64::NEG_INFINITY), exp64(f64::INFINITY)), (1.0, 0.0, f64::INFINITY));
        assert!((exp64(1.0) - std::f64::consts::E).abs() < 1e-15 && exp64(f64::NAN).is_nan());
        assert_eq!((exp64(800.0), exp64(-800.0)), (f64::INFINITY, 0.0));
    }

    /// The functions defined in float64 give these bits on every machine: a fingerprint of results over the test
    /// angles and over a spread of logarithms and powers, taken once (on x86-64 Linux) and demanded everywhere the
    /// tests run. The platform's own functions fail this between Linux and macOS.
    #[test]
    fn the_float64_definitions_give_the_same_bits_everywhere() {
        let mix = |h: u64, bits: u64| (h ^ bits).wrapping_mul(0x0000_0100_0000_01B3);
        let mut h = 0xCBF2_9CE4_8422_2325_u64;
        for x in angles() {
            let (s, c) = sin_cos(x);
            h = mix(mix(h, u64::from(s.to_bits())), u64::from(c.to_bits()));
        }
        for i in 1..50_000u32 {
            let x = f64::from(i) * 0.731 + 1e-3;
            h = mix(h, ln64(x).to_bits());
            h = mix(h, pow64(x, f64::from(i % 97) * 0.21 - 9.0).to_bits());
            h = mix(h, u64::from(powf(i as f32 * 3.7, -2.0 / (i % 300 + 1) as f32).to_bits()));
        }
        assert_eq!(h, FINGERPRINT, "{h:#018x}");
    }
    /// See the test above.
    const FINGERPRINT: u64 = 0x39d819e858db9330;

    #[test]
    fn sin_cos_ln_and_pow_special_values() {
        assert_eq!(sin_cos(0.0), (0.0, 1.0));
        assert_eq!(sin_cos(-0.0).0.to_bits(), (-0.0f32).to_bits());
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (s, c) = sin_cos(x);
            assert!(s.is_nan() && c.is_nan());
        }
        // Odd and even.
        for x in [0.3f32, 2.0, 100.0, 1e6, 3e9, 1e30] {
            let ((s, c), (ns, nc)) = (sin_cos(x), sin_cos(-x));
            assert_eq!((ns, nc), (-s, c), "{x}");
            assert!((f64::from(s).powi(2) + f64::from(c).powi(2) - 1.0).abs() < 1e-6, "{x}");
        }
        assert_eq!(ln64(1.0), 0.0);
        assert_eq!(ln64(0.0), f64::NEG_INFINITY);
        assert_eq!(ln64(f64::INFINITY), f64::INFINITY);
        assert!(ln64(-1.0).is_nan() && ln64(f64::NAN).is_nan());
        assert!((ln64(5e-324) - 5e-324f64.ln()).abs() < 1e-12);
        assert_eq!(pow64(2.0, 10.0), 1024.0);
        assert_eq!(pow64(7.5, 0.0), 1.0);
        assert_eq!(pow64(1.0, f64::NAN), 1.0);
        assert_eq!(pow64(0.0, 2.0), 0.0);
        assert_eq!(pow64(0.0, -2.0), f64::INFINITY);
        assert_eq!(pow64(-2.0, 3.0), -8.0);
        assert_eq!(pow64(-2.0, 2.0), 4.0);
        assert!(pow64(-2.0, 0.5).is_nan() && pow64(f64::NAN, 2.0).is_nan());
        assert_eq!(pow64(2.0, 2000.0), f64::INFINITY);
        assert_eq!(pow64(2.0, -2000.0), 0.0);
        assert_eq!(pow64(f64::INFINITY, -1.0), 0.0);
        assert_eq!(powf(10_000.0, 0.0), 1.0);
    }

    #[test]
    fn special_values() {
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(exp(f32::INFINITY), f32::INFINITY);
        assert_eq!(exp(f32::NEG_INFINITY), 0.0);
        assert_eq!(exp(89.0), f32::INFINITY);
        assert_eq!(exp(-105.0), 0.0);
        assert!(exp(f32::NAN).is_nan());
        // The smallest results are subnormal, not zero.
        assert!(exp(-100.0) > 0.0 && exp(-100.0) < f32::MIN_POSITIVE);
        assert_eq!(tanh(0.0).to_bits(), 0.0f32.to_bits());
        assert_eq!(tanh(-0.0).to_bits(), (-0.0f32).to_bits());
        assert_eq!(tanh(20.0), 1.0);
        assert_eq!(tanh(f32::NEG_INFINITY), -1.0);
        assert!(tanh(f32::NAN).is_nan());
        // tanh of a tiny value is that value.
        assert_eq!(tanh(1e-30), 1e-30);
        // Odd.
        for x in [0.1f32, 0.5, 2.0, 7.0] {
            assert_eq!(tanh(-x), -tanh(x));
        }
    }
}
