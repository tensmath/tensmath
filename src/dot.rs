//! # The dot product
//!
//! Almost all the time of a transformer on the CPU goes into one operation: the sum of products of
//! two long f32 slices, a weight row and an activation row. This file defines that sum once and
//! implements the definition three times: in plain Rust, for x86-64 with AVX2 and FMA, and for
//! AArch64 with NEON.
//!
//! ```text
//!   weight row (dequantised) -+
//!                             +-> dot -> one value of y = x @ W.T
//!   activation row -----------+
//! ```
//!
//! The product with the dequantised weights is the reference result; nothing here approximates it. What a model's
//! definition leaves open, as every exact definition must, is the order in which the f32 additions are rounded. This
//! file fixes one order.
//!
//! ## The definition
//!
//! For slices `a` and `b` of length `n`, with `m` the largest multiple of 32 not above `n`:
//!
//! ```text
//!   1. acc[0..32] = 0
//!      for i in 0..m:        acc[i % 32] = fma(a[i], b[i], acc[i % 32])     32 running sums ("lanes")
//!   2. for k in 0..8:        s8[k] = (acc[k] + acc[8+k]) + (acc[16+k] + acc[24+k])
//!   3. for k in 0..4:        s4[k] = s8[k] + s8[k+4]
//!   4. for k in 0..2:        s2[k] = s4[k] + s4[k+2]
//!   5. s = s2[0] + s2[1]
//!   6. for i in m..n:        s = fma(a[i], b[i], s)                          the tail, in order
//! ```
//!
//! `fma(x, y, z)` is `x * y + z` rounded once (IEEE 754 fusedMultiplyAdd). The lane count and the
//! order of steps 2 to 5 are what four 8-wide AVX2 registers, or eight 4-wide NEON registers, do
//! naturally, so the fast versions need no extra work to follow them.
//!
//! DECISION: every implementation must return the same bits as [`dot_reference`], and the tests
//! demand it. The alternative, the fastest summation order on each CPU, was rejected: logits would
//! then differ between machines in their last bits, and so occasionally would a sampled token. With
//! one definition, a result can be reproduced on any machine, and the check that a Hugging Face
//! directory gives bit-identical logits to the file llama.cpp's converter writes keeps its force.
//!
//! ## Three at once
//!
//! [`dot3`] multiplies one slice with three others and returns the three dot products, each exactly
//! as [`dot`] would. It exists for speed only. One dot product keeps four registers of running sums,
//! and each multiply-add has to wait for the one before it on the same register; the processor could
//! start twice as many. It also loads two values from memory per multiply-add, and can load only two
//! per cycle. Three products that share one operand keep twelve registers busy and load four values
//! per three multiply-adds. Measured on a prompt of 64 tokens, that is about twice as fast.
//!
//! ## Not covered
//!
//! - AVX-512 and SVE. They would need 32 lanes arranged the same way; nothing prevents it.
//! - A NEON version of [`dot3`]: on AArch64 it is three calls of [`dot`].
//! - x86-64 CPUs without AVX2 and FMA (before about 2013) use [`dot_reference`], which is correct and
//!   slow there, because `fma` is then computed in software.

use std::sync::OnceLock;

/// How many running sums the definition keeps.
const LANES: usize = 32;

/// The signature of every implementation.
type DotFn = fn(&[f32], &[f32]) -> f32;

/// The dot product of two slices, by the definition in the module header, with the fastest
/// implementation this CPU supports. If the lengths differ, the longer slice's extra values are
/// ignored.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    implementation()(a, b)
}

/// The signature of every implementation of [`dot3`].
type Dot3Fn = fn(&[f32], [&[f32]; 3]) -> [f32; 3];

/// `[dot(a, b[0]), dot(a, b[1]), dot(a, b[2])]`, bit for bit, computed together (see the module
/// header). The three slices of `b` must be as long as each other.
#[inline]
pub fn dot3(a: &[f32], b: [&[f32]; 3]) -> [f32; 3] {
    implementation3()(a, b)
}

/// The implementation [`dot3`] uses on this CPU. A loop that calls it many times can fetch it once.
pub fn implementation3() -> Dot3Fn {
    static CHOSEN: OnceLock<Dot3Fn> = OnceLock::new();
    *CHOSEN.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return |a, b| {
                // SAFETY: the CPU has AVX2 and FMA; this closure is only chosen after checking both.
                unsafe { x86::dot3_avx2_fma(a, b) }
            };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return |a, b| {
                // SAFETY: the CPU has NEON; this closure is only chosen after checking.
                unsafe { arm::dot3_neon(a, b) }
            };
        }
        |a, b| {
            let one = implementation();
            [one(a, b[0]), one(a, b[1]), one(a, b[2])]
        }
    })
}

/// The implementation [`dot`] uses on this CPU. A loop that calls it many times can fetch it once.
pub fn implementation() -> DotFn {
    static CHOSEN: OnceLock<DotFn> = OnceLock::new();
    *CHOSEN.get_or_init(choose)
}

/// Picks the implementation once, from what the CPU reports.
fn choose() -> DotFn {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        return |a, b| {
            // SAFETY: the CPU has AVX2 and FMA; this closure is only chosen after checking both.
            unsafe { x86::dot_avx2_fma(a, b) }
        };
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return |a, b| {
            // SAFETY: the CPU has NEON; this closure is only chosen after checking.
            unsafe { arm::dot_neon(a, b) }
        };
    }
    dot_reference
}

/// The signature of every implementation of [`fma_into`].
type FmaIntoFn = fn(f32, &[f32], &mut [f32]);

/// [`weighted_sum`] with rows of halves (IEEE 754 binary16, as the KV cache holds them), each widened to f32 as it
/// is read: the same bits as [`weighted_sum`] on the widened rows, from half the bytes.
///
/// # Panics
///
/// If a row is shorter than `out`.
pub fn weighted_sum_halves<'a>(
    out: &mut [f32],
    terms: impl IntoIterator<Item = (usize, f32, &'a [half::f16])>,
    lanes: &mut Vec<f32>,
) {
    let d = out.len();
    #[cfg(target_arch = "x86_64")]
    if x86_avx2_fma() && std::arch::is_x86_feature_detected!("f16c") {
        lanes.clear();
        lanes.resize(LANES * d, 0.0);
        let terms: Vec<(usize, f32, &[half::f16])> = terms.into_iter().collect();
        assert!(terms.iter().all(|t| t.2.len() >= d), "each row has at least out.len() values");
        // SAFETY: the CPU has AVX2, FMA and F16C (just checked), and every row has at least d values (asserted).
        unsafe { x86::weighted_sum_halves(out, &terms, lanes) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        lanes.clear();
        lanes.resize(LANES * d, 0.0);
        let terms: Vec<(usize, f32, &[half::f16])> = terms.into_iter().collect();
        assert!(terms.iter().all(|t| t.2.len() >= d), "each row has at least out.len() values");
        // SAFETY: the CPU has NEON (just checked), and every row has at least d values (asserted).
        unsafe { arm::weighted_sum_halves(out, &terms, lanes) };
        return;
    }
    let widened: Vec<(usize, f32, Vec<f32>)> = terms
        .into_iter()
        .map(|(key, w, row)| {
            let mut wide = vec![0.0f32; d];
            crate::quant::simd::halves_to_f32(&row[..d], &mut wide);
            (key, w, wide)
        })
        .collect();
    weighted_sum(out, widened.iter().map(|(key, w, row)| (*key, *w, &row[..])), lanes);
}

/// Whether this CPU has AVX2 and FMA, asked once.
#[cfg(target_arch = "x86_64")]
fn x86_avx2_fma() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma"))
}

/// `y[i] = fma(a, x[i], y[i])` for each i below the shorter length: the same bits on every CPU, since a fused
/// multiply-add rounds once whatever computes it; vectorised where the CPU has the instructions.
fn fma_into(a: f32, x: &[f32], y: &mut [f32]) {
    static CHOSEN: OnceLock<FmaIntoFn> = OnceLock::new();
    let chosen = *CHOSEN.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return |a, x, y| {
                // SAFETY: the CPU has AVX2 and FMA; this closure is only chosen after checking both.
                unsafe { x86::fma_into_avx2_fma(a, x, y) }
            };
        }
        // Elsewhere `mul_add` is the fused multiply-add of the CPU (AArch64's fmla) or of the library.
        |a, x, y| y.iter_mut().zip(x).for_each(|(y, &x)| *y = a.mul_add(x, *y))
    });
    chosen(a, x, y)
}

/// The exact mode's weighted sum of attention's value rows, defined as the dot product above is: for each column
/// i, 32 running sums from +0, sum k taking the terms whose key (the row's index in the cache) is k mod 32, in the
/// order given, each with one fused multiply-add, `fma(weight, row[i], sum)`; then steps 2 to 5. There is no tail:
/// every term belongs to a sum. `terms` gives each term's key, weight and row (at least `out.len()` values);
/// `lanes` is working memory, reused between calls.
///
/// DECISION: this order, fixed here (a model's graph leaves the order of attention's float32 operations to the
/// runtime, which should use one fixed order on every device and say which). Until v0.111 each value was one chain over every key in order, `o += w * v`, which a GPU can only
/// follow one key after another: at 4,000 cached tokens most of a generated token's attention. Keys are taken by
/// their index in the cache, not by their place in a query's visible run, so that the queries of a prompt, whose
/// runs start and end in different places, share the same 32 sums of every key.
///
/// # Panics
///
/// If a row is shorter than `out`.
pub fn weighted_sum<'a>(
    out: &mut [f32],
    terms: impl IntoIterator<Item = (usize, f32, &'a [f32])>,
    lanes: &mut Vec<f32>,
) {
    let d = out.len();
    lanes.clear();
    lanes.resize(LANES * d, 0.0);
    #[cfg(target_arch = "x86_64")]
    if x86_avx2_fma() {
        let terms: Vec<(usize, f32, &[f32])> = terms.into_iter().collect();
        assert!(terms.iter().all(|t| t.2.len() >= d), "each row has at least out.len() values");
        // SAFETY: the CPU has AVX2 and FMA (just checked), and every row has at least d values (asserted).
        unsafe { x86::weighted_sum_avx2_fma(out, &terms, lanes) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        let terms: Vec<(usize, f32, &[f32])> = terms.into_iter().collect();
        assert!(terms.iter().all(|t| t.2.len() >= d), "each row has at least out.len() values");
        // SAFETY: the CPU has NEON (just checked), and every row has at least d values (asserted).
        unsafe { arm::weighted_sum_neon(out, &terms, lanes) };
        return;
    }
    for (key, weight, row) in terms {
        let k = key % LANES;
        fma_into(weight, &row[..d], &mut lanes[k * d..(k + 1) * d]);
    }
    let lane = |k: usize, i: usize| lanes[k * d + i];
    for (i, o) in out.iter_mut().enumerate() {
        let s8: [f32; 8] = std::array::from_fn(|k| (lane(k, i) + lane(8 + k, i)) + (lane(16 + k, i) + lane(24 + k, i)));
        let s4: [f32; 4] = std::array::from_fn(|k| s8[k] + s8[k + 4]);
        let s2 = [s4[0] + s4[2], s4[1] + s4[3]];
        *o = s2[0] + s2[1];
    }
}

/// The sum of the values of `a`, by the definition of the dot product with the products replaced by
/// the values themselves: 32 running sums, each an ordinary addition, the same fixed order of the
/// final additions, then the tail in order.
///
/// The model graphs use it wherever they add up a row (softmax), so that a GPU, which adds in a
/// warp of 32 threads, can give the same bits. A plain loop from left to right could not be
/// parallelised that way.
pub fn sum(a: &[f32]) -> f32 {
    let (blocks, tail) = a.as_chunks::<LANES>();
    // Step 1, with addition in place of the fused multiply-add.
    let mut acc = [0.0f32; LANES];
    for x in blocks {
        for k in 0..LANES {
            acc[k] += x[k];
        }
    }
    // Steps 2 to 5, as in `dot_reference`.
    let s8: [f32; 8] = std::array::from_fn(|k| (acc[k] + acc[8 + k]) + (acc[16 + k] + acc[24 + k]));
    let s4: [f32; 4] = std::array::from_fn(|k| s8[k] + s8[k + 4]);
    let s2: [f32; 2] = std::array::from_fn(|k| s4[k] + s4[k + 2]);
    let mut s = s2[0] + s2[1];
    // Step 6.
    for x in tail {
        s += x;
    }
    s
}

/// The definition, written out in plain Rust. Correct on every CPU; the other implementations are
/// tested against it.
pub fn dot_reference(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let (a_blocks, a_tail) = a.as_chunks::<LANES>();
    let (b_blocks, b_tail) = b.as_chunks::<LANES>();
    // Step 1.
    let mut acc = [0.0f32; LANES];
    for (x, y) in a_blocks.iter().zip(b_blocks) {
        for k in 0..LANES {
            acc[k] = x[k].mul_add(y[k], acc[k]);
        }
    }
    // Steps 2 to 5.
    let s8: [f32; 8] = std::array::from_fn(|k| (acc[k] + acc[8 + k]) + (acc[16 + k] + acc[24 + k]));
    let s4: [f32; 4] = std::array::from_fn(|k| s8[k] + s8[k + 4]);
    let s2: [f32; 2] = std::array::from_fn(|k| s4[k] + s4[k + 2]);
    let mut s = s2[0] + s2[1];
    // Step 6.
    for (x, y) in a_tail.iter().zip(b_tail) {
        s = x.mul_add(*y, s);
    }
    s
}

/// Steps 2 to 5 of the definition for four AVX2 registers: for code elsewhere that carries out step 1
/// itself (`quant::simd` multiplies weights as it decodes them).
#[cfg(target_arch = "x86_64")]
pub(crate) use x86::reduce as reduce_avx2;

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    /// [`super::fma_into`] with AVX2 and FMA: the loop below becomes eight fused multiply-adds an instruction.
    ///
    /// # Safety
    ///
    /// The CPU must have AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn fma_into_avx2_fma(a: f32, x: &[f32], y: &mut [f32]) {
        y.iter_mut().zip(x).for_each(|(y, &x)| *y = a.mul_add(x, *y));
    }

    /// [`super::weighted_sum`] with AVX2 and FMA. Each running sum k is computed on its own: its terms (those whose
    /// key is k mod 32, in their order) multiplied into registers holding 64 of its values at a time, then
    /// stored once; then steps 2 to 5 eight values at a time. Every value gets the definition's operations in
    /// the definition's order. Adding each term into a row of all 32 sums in memory, a call for every term, took
    /// the largest part of a prompt's attention on the CPU.
    ///
    /// # Safety
    ///
    /// The CPU must have AVX2 and FMA; every row must hold at least `out.len()` values, and `lanes` 32 times as
    /// many.
    // `r` names a register of the accumulators and an offset into a row together.
    /// The body of [`weighted_sum_avx2_fma`] and [`weighted_sum_halves`], `$eight(row, i)` reading values i .. i + 8
    /// of a row as floats and `$one(row, i)` value i.
    macro_rules! weighted_sum_body {
        ($out:ident, $terms:ident, $lanes:ident, $eight:expr, $one:expr) => {{
            let (out, terms, lanes) = ($out, $terms, $lanes);
            let d = out.len();
            assert!(lanes.len() >= 32 * d, "room for the 32 running sums");
            // Each sum's terms in their order: the terms' indices by k, a stable counting sort.
            let mut start = [0usize; 33];
            for t in terms {
                start[t.0 % 32 + 1] += 1;
            }
            for k in 0..32 {
                start[k + 1] += start[k];
            }
            let mut fill = start;
            let mut order = vec![0u32; terms.len()];
            for (i, t) in terms.iter().enumerate() {
                order[fill[t.0 % 32]] = i as u32;
                fill[t.0 % 32] += 1;
            }
            for k in 0..32 {
                let mine = &order[start[k]..start[k + 1]];
                let lane = &mut lanes[k * d..(k + 1) * d];
                let mut i0 = 0;
                while i0 + 64 <= d {
                    let mut acc = [_mm256_setzero_ps(); 8];
                    for &t in mine {
                        let (_, w, row) = terms[t as usize];
                        let w = _mm256_set1_ps(w);
                        for r in 0..8 {
                            // i0 + 64 <= d, and the row holds at least d values.
                            acc[r] = _mm256_fmadd_ps(w, $eight(row, i0 + 8 * r), acc[r]);
                        }
                    }
                    for r in 0..8 {
                        // SAFETY: i0 + 64 <= d = lane.len(); storeu needs no alignment.
                        unsafe { _mm256_storeu_ps(lane.as_mut_ptr().add(i0 + 8 * r), acc[r]) };
                    }
                    i0 += 64;
                }
                while i0 + 8 <= d {
                    let mut acc = _mm256_setzero_ps();
                    for &t in mine {
                        let (_, w, row) = terms[t as usize];
                        // i0 + 8 <= d, and the row holds at least d values.
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(w), $eight(row, i0), acc);
                    }
                    // SAFETY: i0 + 8 <= d = lane.len().
                    unsafe { _mm256_storeu_ps(lane.as_mut_ptr().add(i0), acc) };
                    i0 += 8;
                }
                for i in i0..d {
                    let mut sum = 0.0f32;
                    for &t in mine {
                        let (_, w, row) = terms[t as usize];
                        // Inside these functions `mul_add` is the FMA instruction.
                        sum = w.mul_add($one(row, i), sum);
                    }
                    lane[i] = sum;
                }
            }
            // Steps 2 to 5: s8[k] = (lane k + lane 8 + k) + (lane 16 + k + lane 24 + k), and so on, value by value.
            let at = |k: usize, i: usize| lanes[k * d + i];
            let mut i0 = 0;
            while i0 + 8 <= d {
                let mut l = [_mm256_setzero_ps(); 32];
                for k in 0..32 {
                    // SAFETY: k * d + i0 + 8 <= 32 d <= lanes.len().
                    l[k] = unsafe { _mm256_loadu_ps(lanes.as_ptr().add(k * d + i0)) };
                }
                let mut s8 = [_mm256_setzero_ps(); 8];
                for k in 0..8 {
                    s8[k] = _mm256_add_ps(_mm256_add_ps(l[k], l[8 + k]), _mm256_add_ps(l[16 + k], l[24 + k]));
                }
                let mut s4 = [_mm256_setzero_ps(); 4];
                for k in 0..4 {
                    s4[k] = _mm256_add_ps(s8[k], s8[k + 4]);
                }
                let s = _mm256_add_ps(_mm256_add_ps(s4[0], s4[2]), _mm256_add_ps(s4[1], s4[3]));
                // SAFETY: i0 + 8 <= d = out.len().
                unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(i0), s) };
                i0 += 8;
            }
            for i in i0..d {
                let mut s8 = [0.0f32; 8];
                for k in 0..8 {
                    s8[k] = (at(k, i) + at(8 + k, i)) + (at(16 + k, i) + at(24 + k, i));
                }
                let mut s4 = [0.0f32; 4];
                for k in 0..4 {
                    s4[k] = s8[k] + s8[k + 4];
                }
                out[i] = (s4[0] + s4[2]) + (s4[1] + s4[3]);
            }
        }};
    }

    #[allow(clippy::needless_range_loop)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn weighted_sum_avx2_fma(out: &mut [f32], terms: &[(usize, f32, &[f32])], lanes: &mut [f32]) {
        weighted_sum_body!(
            out,
            terms,
            lanes,
            |row: &[f32], i: usize| {
                let eight = &row[i..i + 8];
                // SAFETY: `eight` holds 8 floats; loadu needs no alignment.
                unsafe { _mm256_loadu_ps(eight.as_ptr()) }
            },
            |row: &[f32], i: usize| row[i]
        )
    }

    /// [`weighted_sum_avx2_fma`] for rows of halves, each widened as it is read (exactly: every half is a float).
    ///
    /// # Safety
    ///
    /// As for [`weighted_sum_avx2_fma`], and the CPU must have F16C.
    #[allow(clippy::needless_range_loop)]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn weighted_sum_halves(out: &mut [f32], terms: &[(usize, f32, &[half::f16])], lanes: &mut [f32]) {
        weighted_sum_body!(
            out,
            terms,
            lanes,
            |row: &[half::f16], i: usize| {
                let eight = &row[i..i + 8];
                // SAFETY: `eight` holds 8 halves, 16 bytes; loadu needs no alignment.
                _mm256_cvtph_ps(unsafe { _mm_loadu_si128(eight.as_ptr().cast()) })
            },
            |row: &[half::f16], i: usize| row[i].to_f32()
        )
    }

    /// The definition with AVX2 and FMA: register `r` holds lanes `8r .. 8r + 8`.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let blocks = n / 32;
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let (mut r0, mut r1, mut r2, mut r3) =
            (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
        for i in 0..blocks {
            // SAFETY: i < blocks, so the 32 values from 32 * i lie inside both slices (32 * blocks
            // <= n, and n is at most either length). loadu needs no alignment.
            unsafe {
                let (xa, xb) = (pa.add(32 * i), pb.add(32 * i));
                // Step 1: one fused multiply-add per lane.
                r0 = _mm256_fmadd_ps(_mm256_loadu_ps(xa), _mm256_loadu_ps(xb), r0);
                r1 = _mm256_fmadd_ps(_mm256_loadu_ps(xa.add(8)), _mm256_loadu_ps(xb.add(8)), r1);
                r2 = _mm256_fmadd_ps(_mm256_loadu_ps(xa.add(16)), _mm256_loadu_ps(xb.add(16)), r2);
                r3 = _mm256_fmadd_ps(_mm256_loadu_ps(xa.add(24)), _mm256_loadu_ps(xb.add(24)), r3);
            }
        }
        let mut s = reduce([r0, r1, r2, r3]);
        // Step 6. Inside this function `mul_add` is the FMA instruction.
        for i in 32 * blocks..n {
            s = a[i].mul_add(b[i], s);
        }
        s
    }

    /// Steps 2 to 5 of the definition, for the four registers of one dot product.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) fn reduce(r: [__m256; 4]) -> f32 {
        // Step 2: s8[k] = (acc[k] + acc[8+k]) + (acc[16+k] + acc[24+k]).
        let s8 = _mm256_add_ps(_mm256_add_ps(r[0], r[1]), _mm256_add_ps(r[2], r[3]));
        // Step 3: s4[k] = s8[k] + s8[k+4], the low half plus the high half.
        let s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps::<1>(s8));
        // Step 4: s2[k] = s4[k] + s4[k+2]. movehl puts lanes 2 and 3 into lanes 0 and 1.
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        // Step 5: s = s2[0] + s2[1]. The shuffle puts lane 1 into lane 0.
        _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps::<0b01>(s2, s2)))
    }

    /// Three dot products that share `a`, each by the definition: twelve registers of running sums,
    /// and each value of `a` loaded once for three multiply-adds.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2 and FMA.
    // The index `j` names a register of each of the three products and an offset into four slices;
    // an iterator over one of them would hide that.
    #[allow(clippy::needless_range_loop)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot3_avx2_fma(a: &[f32], b: [&[f32]; 3]) -> [f32; 3] {
        let n = a.len().min(b[0].len()).min(b[1].len()).min(b[2].len());
        let blocks = n / 32;
        let pa = a.as_ptr();
        let pb = [b[0].as_ptr(), b[1].as_ptr(), b[2].as_ptr()];
        let mut r = [[_mm256_setzero_ps(); 4]; 3];
        for i in 0..blocks {
            for j in 0..4 {
                // SAFETY: i < blocks and j < 4, so the 8 values from 32 * i + 8 * j lie inside all
                // four slices (32 * blocks <= n, and n is at most each length). loadu needs no
                // alignment.
                unsafe {
                    let at = 32 * i + 8 * j;
                    let x = _mm256_loadu_ps(pa.add(at));
                    // Step 1, for each of the three products.
                    r[0][j] = _mm256_fmadd_ps(x, _mm256_loadu_ps(pb[0].add(at)), r[0][j]);
                    r[1][j] = _mm256_fmadd_ps(x, _mm256_loadu_ps(pb[1].add(at)), r[1][j]);
                    r[2][j] = _mm256_fmadd_ps(x, _mm256_loadu_ps(pb[2].add(at)), r[2][j]);
                }
            }
        }
        let mut s = [reduce(r[0]), reduce(r[1]), reduce(r[2])];
        // Step 6, for each product.
        for i in 32 * blocks..n {
            for (sum, other) in s.iter_mut().zip(b) {
                *sum = a[i].mul_add(other[i], *sum);
            }
        }
        s
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) use arm::{reduce as reduce_neon, widen_halves};

#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;
    use std::arch::asm;

    /// Four halves (IEEE 754 binary16, in the low 64 bits' four lanes) as f32, exactly: every half is a float. A
    /// signalling NaN becomes the quiet NaN with the same payload, as in `crate::dtype::f16_to_f32`.
    ///
    /// The instruction (FCVTL) is part of NEON itself; the compiler this crate is built with does not yet offer it
    /// as a function (`vcvt_f32_f16` is unstable), so it is one line of assembly.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn widen_halves(halves: uint16x4_t) -> float32x4_t {
        let wide: float32x4_t;
        // SAFETY: the instruction reads one register and writes another, and may set a floating-point status bit
        // (for a signalling NaN), which the options allow; every AArch64 CPU with NEON has it.
        unsafe {
            asm!(
                "fcvtl {wide:v}.4s, {halves:v}.4h",
                halves = in(vreg) halves,
                wide = lateout(vreg) wide,
                options(pure, nomem, nostack),
            );
        }
        wide
    }

    /// The body of [`weighted_sum_neon`] and [`weighted_sum_halves`], `$four(row, i)` reading values i .. i + 4 of a
    /// row as f32 and `$one(row, i)` value i: `super::x86`'s body with registers of four. Each running sum k is
    /// computed on its own: its terms (those whose key is k mod 32) in their order, 64 values of the rows at a time
    /// in sixteen registers, so that a sum is stored once and not once a term.
    macro_rules! weighted_sum_body {
        ($out:ident, $terms:ident, $lanes:ident, $four:expr, $one:expr) => {{
            let (out, terms, lanes) = ($out, $terms, $lanes);
            let d = out.len();
            assert!(lanes.len() >= 32 * d, "room for the 32 running sums");
            // Each sum's terms in their order: the terms' indices by k, a stable counting sort.
            let mut start = [0usize; 33];
            for t in terms {
                start[t.0 % 32 + 1] += 1;
            }
            for k in 0..32 {
                start[k + 1] += start[k];
            }
            let mut fill = start;
            let mut order = vec![0u32; terms.len()];
            for (i, t) in terms.iter().enumerate() {
                order[fill[t.0 % 32]] = i as u32;
                fill[t.0 % 32] += 1;
            }
            for k in 0..32 {
                let mine = &order[start[k]..start[k + 1]];
                let lane = &mut lanes[k * d..(k + 1) * d];
                let mut i0 = 0;
                while i0 + 64 <= d {
                    let mut acc = [vdupq_n_f32(0.0); 16];
                    for &t in mine {
                        let (_, w, row) = terms[t as usize];
                        let w = vdupq_n_f32(w);
                        for r in 0..16 {
                            // i0 + 64 <= d, and the row holds at least d values. vfmaq_f32(z, x, y) is fma(x, y, z).
                            acc[r] = vfmaq_f32(acc[r], w, $four(row, i0 + 4 * r));
                        }
                    }
                    for r in 0..16 {
                        // SAFETY: i0 + 64 <= d = lane.len(); the store needs no alignment.
                        unsafe { vst1q_f32(lane.as_mut_ptr().add(i0 + 4 * r), acc[r]) };
                    }
                    i0 += 64;
                }
                while i0 + 4 <= d {
                    let mut acc = vdupq_n_f32(0.0);
                    for &t in mine {
                        let (_, w, row) = terms[t as usize];
                        // i0 + 4 <= d, and the row holds at least d values.
                        acc = vfmaq_f32(acc, vdupq_n_f32(w), $four(row, i0));
                    }
                    // SAFETY: i0 + 4 <= d = lane.len().
                    unsafe { vst1q_f32(lane.as_mut_ptr().add(i0), acc) };
                    i0 += 4;
                }
                for i in i0..d {
                    let mut sum = 0.0f32;
                    for &t in mine {
                        let (_, w, row) = terms[t as usize];
                        // AArch64 always has a fused multiply-add instruction.
                        sum = w.mul_add($one(row, i), sum);
                    }
                    lane[i] = sum;
                }
            }
            // Steps 2 to 5: s8[k] = (lane k + lane 8 + k) + (lane 16 + k + lane 24 + k), and so on, value by value.
            let at = |k: usize, i: usize| lanes[k * d + i];
            let mut i0 = 0;
            while i0 + 4 <= d {
                let mut l = [vdupq_n_f32(0.0); 32];
                for k in 0..32 {
                    // SAFETY: k * d + i0 + 4 <= 32 d <= lanes.len().
                    l[k] = unsafe { vld1q_f32(lanes.as_ptr().add(k * d + i0)) };
                }
                let mut s8 = [vdupq_n_f32(0.0); 8];
                for k in 0..8 {
                    s8[k] = vaddq_f32(vaddq_f32(l[k], l[8 + k]), vaddq_f32(l[16 + k], l[24 + k]));
                }
                let mut s4 = [vdupq_n_f32(0.0); 4];
                for k in 0..4 {
                    s4[k] = vaddq_f32(s8[k], s8[k + 4]);
                }
                let s = vaddq_f32(vaddq_f32(s4[0], s4[2]), vaddq_f32(s4[1], s4[3]));
                // SAFETY: i0 + 4 <= d = out.len().
                unsafe { vst1q_f32(out.as_mut_ptr().add(i0), s) };
                i0 += 4;
            }
            for i in i0..d {
                let mut s8 = [0.0f32; 8];
                for k in 0..8 {
                    s8[k] = (at(k, i) + at(8 + k, i)) + (at(16 + k, i) + at(24 + k, i));
                }
                let mut s4 = [0.0f32; 4];
                for k in 0..4 {
                    s4[k] = s8[k] + s8[k + 4];
                }
                out[i] = (s4[0] + s4[2]) + (s4[1] + s4[3]);
            }
        }};
    }

    /// [`super::weighted_sum`] with NEON.
    ///
    /// # Safety
    ///
    /// The CPU must support NEON, every row must hold at least `out.len()` values, and `lanes` 32 times as many.
    #[allow(clippy::needless_range_loop)]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn weighted_sum_neon(out: &mut [f32], terms: &[(usize, f32, &[f32])], lanes: &mut [f32]) {
        weighted_sum_body!(
            out,
            terms,
            lanes,
            |row: &[f32], i: usize| {
                let four = &row[i..i + 4];
                // SAFETY: `four` holds 4 floats; the load needs no alignment.
                unsafe { vld1q_f32(four.as_ptr()) }
            },
            |row: &[f32], i: usize| row[i]
        )
    }

    /// [`weighted_sum_neon`] for rows of halves, each widened as it is read ([`widen_halves`]).
    ///
    /// # Safety
    ///
    /// As for [`weighted_sum_neon`].
    #[allow(clippy::needless_range_loop)]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn weighted_sum_halves(out: &mut [f32], terms: &[(usize, f32, &[half::f16])], lanes: &mut [f32]) {
        weighted_sum_body!(
            out,
            terms,
            lanes,
            |row: &[half::f16], i: usize| {
                let four = &row[i..i + 4];
                // SAFETY: `four` holds 4 halves, 8 bytes (`half::f16` is a transparent `u16`); the load needs no
                // alignment.
                widen_halves(unsafe { vld1_u16(four.as_ptr().cast()) })
            },
            |row: &[half::f16], i: usize| row[i].to_f32()
        )
    }

    /// Steps 2 to 5 of the definition on the 32 running sums, register `r` holding lanes `4r .. 4r + 4`: what
    /// [`dot_neon`] and the fused dot products of `quant::simd` end with.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn reduce(r: [float32x4_t; 8]) -> f32 {
        // Step 2: s8[k] = (acc[k] + acc[8+k]) + (acc[16+k] + acc[24+k]). Lanes k = 0..4 are in the
        // even registers and k = 4..8 in the odd ones.
        let s8_low = vaddq_f32(vaddq_f32(r[0], r[2]), vaddq_f32(r[4], r[6]));
        let s8_high = vaddq_f32(vaddq_f32(r[1], r[3]), vaddq_f32(r[5], r[7]));
        // Step 3: s4[k] = s8[k] + s8[k+4].
        let s4 = vaddq_f32(s8_low, s8_high);
        // Step 4: s2[k] = s4[k] + s4[k+2].
        let s2 = vadd_f32(vget_low_f32(s4), vget_high_f32(s4));
        // Step 5: s = s2[0] + s2[1].
        vget_lane_f32::<0>(s2) + vget_lane_f32::<1>(s2)
    }

    /// [`super::dot3`] with NEON: three products that share `a`, each value of it loaded once for the three. Each
    /// product is [`dot_neon`]'s, operation for operation.
    ///
    /// # Safety
    ///
    /// The CPU must support NEON.
    // The index `j` names a register of each of the three products and an offset into four slices.
    #[allow(clippy::needless_range_loop)]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dot3_neon(a: &[f32], b: [&[f32]; 3]) -> [f32; 3] {
        let n = a.len().min(b[0].len()).min(b[1].len()).min(b[2].len());
        let blocks = n / 32;
        let pa = a.as_ptr();
        let pb = [b[0].as_ptr(), b[1].as_ptr(), b[2].as_ptr()];
        let mut r = [[vdupq_n_f32(0.0); 8]; 3];
        for i in 0..blocks {
            for j in 0..8 {
                // SAFETY: i < blocks and j < 8, so the 4 values from 32 * i + 4 * j lie inside all four slices
                // (32 * blocks <= n, and n is at most each length).
                unsafe {
                    let at = 32 * i + 4 * j;
                    let x = vld1q_f32(pa.add(at));
                    // Step 1, for each of the three products. vfmaq_f32(z, x, y) is fma(x, y, z).
                    r[0][j] = vfmaq_f32(r[0][j], x, vld1q_f32(pb[0].add(at)));
                    r[1][j] = vfmaq_f32(r[1][j], x, vld1q_f32(pb[1].add(at)));
                    r[2][j] = vfmaq_f32(r[2][j], x, vld1q_f32(pb[2].add(at)));
                }
            }
        }
        let mut s = [reduce(r[0]), reduce(r[1]), reduce(r[2])];
        // Step 6, for each product.
        for i in 32 * blocks..n {
            for (sum, other) in s.iter_mut().zip(b) {
                *sum = a[i].mul_add(other[i], *sum);
            }
        }
        s
    }

    /// The definition with NEON: register `r` holds lanes `4r .. 4r + 4`.
    ///
    /// # Safety
    ///
    /// The CPU must support NEON.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dot_neon(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let blocks = n / 32;
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut r = [vdupq_n_f32(0.0); 8];
        for i in 0..blocks {
            for (j, lane) in r.iter_mut().enumerate() {
                // SAFETY: i < blocks and j < 8, so the 4 values from 32 * i + 4 * j lie inside both
                // slices (32 * blocks <= n, and n is at most either length).
                unsafe {
                    let at = 32 * i + 4 * j;
                    // Step 1. vfmaq_f32(z, x, y) is fma(x, y, z).
                    *lane = vfmaq_f32(*lane, vld1q_f32(pa.add(at)), vld1q_f32(pb.add(at)));
                }
            }
        }
        let mut s = reduce(r);
        // Step 6. AArch64 always has a fused multiply-add instruction.
        for i in 32 * blocks..n {
            s = a[i].mul_add(b[i], s);
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic generator (an LCG), so the tests need no dependency and repeat exactly.
    pub(crate) fn values(seed: u64, n: usize) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                // Mixed magnitudes and signs, so that the order of the additions shows in the result.
                let unit = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                unit * [1.0e-3, 1.0, 37.0, 1.0e3][(state >> 33) as usize % 4]
            })
            .collect()
    }

    #[test]
    fn the_definition_by_hand() {
        // 33 values: the first fills lane 0, values 1 to 31 fill the other lanes, value 32 is the tail.
        let a: Vec<f32> = (1..=33).map(|i| i as f32).collect();
        let b = vec![1.0f32; 33];
        assert_eq!(dot_reference(&a, &b), (1..=33).sum::<i32>() as f32);
        assert_eq!(dot_reference(&[], &[]), 0.0);
        assert_eq!(dot_reference(&[2.0, 3.0], &[4.0, 5.0]), 23.0);
        // The extra values of the longer slice are ignored.
        assert_eq!(dot_reference(&[2.0, 3.0, 100.0], &[4.0, 5.0]), 23.0);
    }

    #[test]
    fn the_order_of_the_additions_is_the_defined_one() {
        // 1e8 and -1e8 sit in lanes 0 and 8, which step 2 adds to each other first, and 1.0 sits in
        // lane 1. A simple left-to-right sum would lose the 1.0: (1e8 + 1.0) + -1e8 is 0 in f32.
        let mut a = vec![0.0f32; 32];
        (a[0], a[1], a[8]) = (1.0e8, 1.0, -1.0e8);
        let b = vec![1.0f32; 32];
        assert_eq!(dot_reference(&a, &b), 1.0);
        assert_eq!(a.iter().sum::<f32>(), 0.0);
    }

    #[test]
    fn the_fast_implementation_gives_the_same_bits() {
        // Every length around the lane count, and some long ones that are not multiples of it.
        let lengths = (0..=100).chain([255, 256, 257, 896, 1000, 2048, 4864, 8191]);
        for n in lengths {
            let (a, b) = (values(n as u64, n), values(n as u64 + 1000, n));
            let (want, got) = (dot_reference(&a, &b), dot(&a, &b));
            assert_eq!(want.to_bits(), got.to_bits(), "length {n}: reference {want}, fast {got}");
        }
    }

    #[test]
    fn three_at_once_are_three_separate_ones() {
        for n in (0..=70).chain([255, 896, 1000, 2048, 8191]) {
            let a = values(n as u64, n);
            let b = [values(n as u64 + 1, n), values(n as u64 + 2, n), values(n as u64 + 3, n)];
            let got = dot3(&a, [&b[0], &b[1], &b[2]]);
            for k in 0..3 {
                assert_eq!(got[k].to_bits(), dot_reference(&a, &b[k]).to_bits(), "length {n}, product {k}");
            }
        }
    }

    #[test]
    fn unaligned_slices_give_the_same_bits() {
        let (a, b) = (values(7, 300), values(8, 300));
        for offset in 0..9 {
            let (x, y) = (&a[offset..], &b[offset + 3..]);
            assert_eq!(dot_reference(x, y).to_bits(), dot(x, y).to_bits(), "offset {offset}");
        }
    }

    /// `weighted_sum` by its definition, one column at a time in plain scalar code.
    fn weighted_sum_by_hand(d: usize, terms: &[(usize, f32, &[f32])]) -> Vec<f32> {
        (0..d)
            .map(|i| {
                let mut lanes = [0.0f32; 32];
                for &(key, w, row) in terms {
                    lanes[key % 32] = w.mul_add(row[i], lanes[key % 32]);
                }
                let s8: [f32; 8] = std::array::from_fn(|k| (lanes[k] + lanes[8 + k]) + (lanes[16 + k] + lanes[24 + k]));
                let s4: [f32; 4] = std::array::from_fn(|k| s8[k] + s8[k + 4]);
                (s4[0] + s4[2]) + (s4[1] + s4[3])
            })
            .collect()
    }

    #[test]
    fn weighted_sums_follow_their_definition() {
        // Heads of 24, 100 and 128 values: the AVX2 kernel's 64-wide, 8-wide and single-value parts.
        for d in [24, 100, 128] {
            weighted_sums_of_width(d);
        }
    }

    fn weighted_sums_of_width(d: usize) {
        let rows = values(11, 200 * d);
        let weights = values(12, 200);
        let mut lanes = Vec::new();
        // Runs that start and end anywhere, as a query's visible keys do; and none at all.
        for (lo, hi) in [(0, 1), (0, 32), (5, 37), (31, 33), (17, 200), (64, 64)] {
            let terms: Vec<(usize, f32, &[f32])> =
                (lo..hi).map(|j| (j, weights[j], &rows[j * d..(j + 1) * d])).collect();
            let mut out = vec![f32::NAN; d];
            weighted_sum(&mut out, terms.iter().copied(), &mut lanes);
            let want = weighted_sum_by_hand(d, &terms);
            for i in 0..d {
                assert_eq!(out[i].to_bits(), want[i].to_bits(), "keys {lo}..{hi}, value {i}");
            }
            // The same rows as halves, widened as they are read.
            let halves: Vec<half::f16> = rows.iter().map(|&v| half::f16::from_f32(v)).collect();
            let wide: Vec<f32> = halves.iter().map(|h| h.to_f32()).collect();
            let wide_terms: Vec<(usize, f32, &[f32])> =
                (lo..hi).map(|j| (j, weights[j], &wide[j * d..(j + 1) * d])).collect();
            let mut out = vec![f32::NAN; d];
            weighted_sum_halves(&mut out, (lo..hi).map(|j| (j, weights[j], &halves[j * d..(j + 1) * d])), &mut lanes);
            let want = weighted_sum_by_hand(d, &wide_terms);
            for i in 0..d {
                assert_eq!(out[i].to_bits(), want[i].to_bits(), "halves, keys {lo}..{hi}, value {i}");
            }
        }
        // Keys 0 .. 32 m are the dot product's terms in its own lanes (steps 1 to 5, no tail).
        let (n, i) = (96, 7);
        let column: Vec<f32> = (0..n).map(|j| rows[j * d + i]).collect();
        let mut out = vec![0.0; d];
        weighted_sum(&mut out, (0..n).map(|j| (j, weights[j], &rows[j * d..(j + 1) * d])), &mut lanes);
        assert_eq!(out[i].to_bits(), dot_reference(&weights[..n], &column).to_bits());
    }
}
