//! The fast mode's products of the formats decoded through `quant::codes` to signed bytes, where no kernel of
//! `super::x86` or `super::arm` takes the product: one token with Q2_K, Q3_K, IQ4_XS, the IQ1, IQ2 and IQ3 formats,
//! TQ1_0 and TQ2_0 (several tokens go to those kernels where the CPU has them), every product with these and with
//! IQ4_NL and MXFP4 on a CPU that has none of them, and every product with NVFP4.
//!
//! ```text
//!   one token, AVX2 or NEON with SDOT ([`one_token`]):
//!     block (stored) --decode--> w, sc, d --> I = sum over sub-blocks of sc * sum w*a --> y = fma(d * da, I, y)
//!     block after block of a row; no row is stored
//!
//!   otherwise ([`Row`]):
//!     weight row (stored) --decode once--> signed bytes w, integer scales sc, float scales d
//!                                              |    read by every token of the product
//!     packed activations a (signed bytes) -----+--> per block, the same I and y
//! ```
//!
//! The definition (`super`'s header) multiplies integers: every value of these formats over its scales is a small
//! signed integer (a code less an offset, a grid value with its sign, a table value), and so is every packed
//! activation. The sums of their products are exact in any order, so they are taken 16 or 32 products at a time with
//! the CPU's vector instructions; the one or two float32 steps of a block are the reference's own expressions, in
//! its order. So these are the bits of [`super::product_reference`], which `super`'s tests demand of every format on
//! the machine they run on.
//!
//! The decoders are `quant::codes`' own, compiled inside the kernels here with the CPU's instructions: loops over
//! bytes that the compiler takes 16 or 32 at a time, and for the grid formats four groups of eight values a step.
//!
//! ## Not covered
//!
//! - AVX-512 and its VNNI instructions.
//! - One token on a CPU with NEON but not its dot-product instructions (before ARMv8.2), which decodes the row
//!   first.

use super::{PackedRows, block_bytes};
use crate::dtype::DTypeId;
use crate::quant::codes::{
    Q2Block, Signed16, iq4nl_block, mxfp4_block, nvfp4_block, q2_block, signed16, signed16_decoder,
};

/// How a format's blocks are multiplied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Blocks of 32 values with one float scale: `I = sum w*a`, `y = fma(d * da, I, y)` (IQ4_NL, MXFP4).
    Blocks32,
    /// Sub-blocks of 16 values with a float scale each, four to a stored block of 64 and two to a packed block of
    /// 32: `I = sum w*a` per sub-block, `y = fma(d * da, I, y)` with the packed block's `da` (NVFP4).
    Blocks16,
    /// Blocks of 256 values in 16 sub-blocks of 16 with integer scales: `I = sum sc * sum w*a`,
    /// `y = fma(d * da, I, y)` (Q3_K, IQ4_XS, IQ1, IQ2, IQ3, TQ).
    Scaled16,
    /// Q2_K: [`Kind::Scaled16`]'s `I` and the minimums `M = sum m * sum a`,
    /// `y = fma(da, fma(d, I, -(dmin * M)), y)`.
    Q2K,
}

/// The kind of `dtype`, for the formats multiplied here.
fn kind(dtype: DTypeId) -> Option<Kind> {
    match dtype {
        DTypeId::GgmlIq4Nl | DTypeId::GgmlMxfp4 => Some(Kind::Blocks32),
        DTypeId::GgmlNvfp4 => Some(Kind::Blocks16),
        DTypeId::GgmlQ2K => Some(Kind::Q2K),
        _ if signed16_decoder(dtype).is_some() => Some(Kind::Scaled16),
        _ => None,
    }
}

/// Whether [`Row`] multiplies `dtype`.
pub(super) fn covers(dtype: DTypeId) -> bool {
    kind(dtype).is_some()
}

/// One token's fast products with every row of `bytes`, into `out` (one value a row), where this CPU has a kernel
/// that decodes a block and multiplies it at once; `false`, with `out` untouched, where it has none.
///
/// # Panics
///
/// If the sizes are not those `super::products` checks.
// For a processor that is neither x86-64 nor AArch64 nothing below is compiled, and no argument is read.
#[allow(unused_variables)]
pub(super) fn one_token(dtype: DTypeId, bytes: &[u8], row_bytes: usize, input: &PackedRows, out: &mut [f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if input.n() == 1 && kind(dtype).is_some_and(sub_blocks) && super::x86::available() {
        // SAFETY: the CPU has AVX2 and FMA (just checked).
        unsafe { x86::one_token(dtype, bytes, row_bytes, input, out) };
        return true;
    }
    #[cfg(target_arch = "aarch64")]
    if input.n() == 1 && kind(dtype).is_some_and(sub_blocks) && std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: the CPU has NEON and the dot-product instructions (just checked; the second implies the first).
        unsafe { arm::one_token(dtype, bytes, row_bytes, input, out) };
        return true;
    }
    false
}

/// Whether a kind has 256-value blocks of sub-blocks with integer scales (the kinds of the one-token kernels).
fn sub_blocks(kind: Kind) -> bool {
    matches!(kind, Kind::Scaled16 | Kind::Q2K)
}

/// One weight row, decoded: what every token of a product reads.
pub(super) struct Row {
    dtype: DTypeId,
    kind: Kind,
    /// Each value over its scales (`w` in the module header; Q2_K's code), one signed byte a value. Never -128
    /// (`quant::codes`), which the vector code relies on.
    w: Vec<i8>,
    /// For the kinds with sub-blocks: each sub-block's integer scale, four times over, so that a register of four
    /// 32-bit sums of four products is multiplied by four integers read from here.
    sc: Vec<i32>,
    /// Each block's float scale (each sub-block's, for [`Kind::Blocks16`]).
    d: Vec<f32>,
    /// Q2_K: each sub-block's minimum, and each block's `dmin`.
    m: Vec<i32>,
    dmin: Vec<f32>,
}

impl Row {
    /// A row of `dtype` to decode into ([`Row::decode`]).
    ///
    /// # Panics
    ///
    /// If `dtype` is not multiplied here ([`covers`]).
    pub(super) fn new(dtype: DTypeId) -> Self {
        let kind = kind(dtype).expect("a format multiplied as signed bytes");
        Row { dtype, kind, w: Vec::new(), sc: Vec::new(), d: Vec::new(), m: Vec::new(), dmin: Vec::new() }
    }

    /// Decodes `row` (whole blocks of the format) by `quant::codes`' decoders, replacing what was decoded before.
    pub(super) fn decode(&mut self, row: &[u8]) {
        let (unit, block) = (block_bytes(self.dtype), self.block());
        let blocks = row.len() / unit;
        self.w.resize(blocks * block, 0);
        self.d.resize(if self.kind == Kind::Blocks16 { 4 * blocks } else { blocks }, 0.0);
        if sub_blocks(self.kind) {
            self.sc.resize(blocks * 64, 0);
        }
        if self.kind == Kind::Q2K {
            self.m.resize(blocks * 16, 0);
            self.dmin.resize(blocks, 0.0);
        }
        for (b, bytes) in row.chunks_exact(unit).enumerate() {
            let out = &mut self.w[block * b..block * (b + 1)];
            let sc: [i32; 16] = match self.kind {
                Kind::Blocks32 => {
                    let (d, w) = if self.dtype == DTypeId::GgmlMxfp4 { mxfp4_block(bytes) } else { iq4nl_block(bytes) };
                    self.d[b] = d;
                    out.copy_from_slice(&w);
                    continue;
                }
                Kind::Blocks16 => {
                    let (d, w) = nvfp4_block(bytes);
                    self.d[4 * b..4 * b + 4].copy_from_slice(&d);
                    out.copy_from_slice(&w);
                    continue;
                }
                Kind::Scaled16 => {
                    let (d, sc, w): Signed16 = signed16(self.dtype, bytes);
                    self.d[b] = d;
                    out.copy_from_slice(&w);
                    sc
                }
                Kind::Q2K => {
                    let (d, dmin, sc, m, q): Q2Block = q2_block(bytes);
                    (self.d[b], self.dmin[b]) = (d, dmin);
                    self.m[16 * b..16 * b + 16].copy_from_slice(&m);
                    out.copy_from_slice(&q);
                    sc
                }
            };
            // Each scale four times over.
            for (four, &s) in self.sc[64 * b..64 * b + 64].as_chunks_mut::<4>().0.iter_mut().zip(&sc) {
                *four = [s; 4];
            }
        }
    }

    /// The fast products of the decoded row with every packed row of `input`, into `out` (one value a token):
    /// [`super::product_reference`]'s bits.
    pub(super) fn products(&self, input: &PackedRows, out: &mut [f32]) {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                // SAFETY: the CPU has NEON and the dot-product instructions (just checked).
                return unsafe { arm::products_dotprod(self, input, out) };
            }
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: the CPU has NEON (just checked).
                return unsafe { arm::products_neon(self, input, out) };
            }
        }
        for (t, y) in out.iter_mut().enumerate() {
            *y = self.product(input, t, scaled_sum_plain);
        }
    }

    /// The values of a stored block: 32, 64 (NVFP4) or 256.
    fn block(&self) -> usize {
        match self.kind {
            Kind::Blocks32 => 32,
            Kind::Blocks16 => 64,
            Kind::Scaled16 | Kind::Q2K => 256,
        }
    }

    /// The fast product with packed row `t`, token by token: the definition's loop over the blocks, with the
    /// integer sum of each block's products from `sum` ([`scaled_sum_plain`], or a CPU's own).
    #[inline(always)]
    fn product(&self, input: &PackedRows, t: usize, sum: impl Fn(&[i8], &[i8], &[i32]) -> i32) -> f32 {
        let (a, da, sums) = input.row(t);
        let mut y = 0.0f32;
        if self.kind == Kind::Blocks16 {
            // A scale for each 16 values, two of them in each packed block of 32.
            for (s, &d) in self.d.iter().enumerate() {
                let span = 16 * s..16 * s + 16;
                let i = sum(&self.w[span.clone()], &a[span], &[]);
                y = (d * da[s / 2]).mul_add(i as f32, y);
            }
            return y;
        }
        let block = self.block();
        for (b, (&d, &da)) in self.d.iter().zip(da).enumerate() {
            let span = block * b..block * (b + 1);
            let sc = if self.kind == Kind::Blocks32 { &[][..] } else { &self.sc[span.start / 4..span.end / 4] };
            let i = sum(&self.w[span.clone()], &a[span], sc);
            y = match self.kind {
                Kind::Blocks32 | Kind::Scaled16 => (d * da).mul_add(i as f32, y),
                Kind::Blocks16 => unreachable!("taken above"),
                Kind::Q2K => {
                    // The packed row's 16 sums of 16 values come first of its sums of a block.
                    let sums16 = &sums[PackedRows::SUMS_Q8K * b..PackedRows::SUMS_Q8K * b + 16];
                    let mins: i32 =
                        self.m[16 * b..16 * b + 16].iter().zip(sums16).map(|(&m, &s)| m * i32::from(s)).sum();
                    da.mul_add(d.mul_add(i as f32, -(self.dmin[b] * mins as f32)), y)
                }
            };
        }
        y
    }
}

/// `sum over the values of sc * w * a` of one block, by its definition: with no scales (`sc` empty) the plain sum
/// of products, else each product times the scale of its four (`sc[i / 4]`, which [`Row`] holds four times a
/// sub-block). An exact integer whatever the order: a product is below 2^14, a block's sum of them below 2^22, and
/// with scales below 2^7 below 2^29.
fn scaled_sum_plain(w: &[i8], a: &[i8], sc: &[i32]) -> i32 {
    let products = w.iter().zip(a).map(|(&w, &a)| i32::from(w) * i32::from(a));
    if sc.is_empty() { products.sum() } else { products.enumerate().map(|(i, p)| sc[i / 4] * p).sum() }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::super::PackedRows;
    use crate::dtype::DTypeId;

    /// [`super::one_token`] for a CPU with AVX2 and FMA: `dtype` must be one of the formats of sub-blocks.
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn one_token(dtype: DTypeId, bytes: &[u8], row_bytes: usize, input: &PackedRows, out: &mut [f32]) {
        match dtype {
            DTypeId::GgmlQ2K => one_q2_k(bytes, row_bytes, input, out),
            DTypeId::GgmlQ3K => one_q3_k(bytes, row_bytes, input, out),
            DTypeId::GgmlIq4Xs => one_iq4_xs(bytes, row_bytes, input, out),
            DTypeId::GgmlIq2Xxs => one_iq2_xxs(bytes, row_bytes, input, out),
            DTypeId::GgmlIq2Xs => one_iq2_xs(bytes, row_bytes, input, out),
            DTypeId::GgmlIq2S => one_iq2_s(bytes, row_bytes, input, out),
            DTypeId::GgmlIq3Xxs => one_iq3_xxs(bytes, row_bytes, input, out),
            DTypeId::GgmlIq3S => one_iq3_s(bytes, row_bytes, input, out),
            DTypeId::GgmlIq1S => one_iq1_s(bytes, row_bytes, input, out),
            DTypeId::GgmlIq1M => one_iq1_m(bytes, row_bytes, input, out),
            DTypeId::GgmlTq1_0 => one_tq1_0(bytes, row_bytes, input, out),
            DTypeId::GgmlTq2_0 => one_tq2_0(bytes, row_bytes, input, out),
            _ => unreachable!("{dtype:?} has no sub-blocks of signed values"),
        }
    }

    /// Asks for the row after row `i` of `bytes`, a cache line at a time, while row `i` is computed: rows are read
    /// in short runs that the processor's own prefetcher does not follow (`quant::simd`'s products measured it).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn prefetch_next(bytes: &[u8], row_bytes: usize, i: usize) {
        let next = ((i + 1) * row_bytes).min(bytes.len())..((i + 2) * row_bytes).min(bytes.len());
        for at in next.step_by(64) {
            // SAFETY: `at` is inside `bytes`; a prefetch reads nothing into the program.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(bytes.as_ptr().add(at).cast()) };
        }
    }

    /// Defines `$name(bytes, row_bytes, input, out)`: the one token's product with each row, for a format of blocks
    /// of `$bytes` bytes that `$decode` (of `quant::codes`) reads as a float scale, 16 integer scales and 256 signed
    /// bytes. A block is decoded and multiplied at once ([`scaled_block`]), then
    /// `y = fma(d * da, I, y)`, the definition's step; no row is stored.
    ///
    /// A function for each format, never put inside the `match` above: as one function, the formats' loops shared
    /// one set of registers (`quant::simd`'s products measured what that costs). The decoder is compiled inside
    /// it, with this function's instructions.
    macro_rules! one_token {
        ($name:ident, $bytes:literal, $decode:path) => {
            #[inline(never)]
            #[target_feature(enable = "avx2,fma")]
            fn $name(bytes: &[u8], row_bytes: usize, input: &PackedRows, out: &mut [f32]) {
                let (a, da, _) = input.row(0);
                let a = a.as_chunks::<256>().0;
                for (i, (row, product)) in bytes.chunks_exact(row_bytes).zip(out).enumerate() {
                    prefetch_next(bytes, row_bytes, i);
                    let mut y = 0.0f32;
                    for ((block, a), &da) in row.as_chunks::<$bytes>().0.iter().zip(a).zip(da) {
                        let (d, sc, w) = $decode(block);
                        y = (d * da).mul_add(scaled_block(&w, a, &sc) as f32, y);
                    }
                    *product = y;
                }
            }
        };
    }
    one_token!(one_q3_k, 110, crate::quant::codes::q3_block);
    one_token!(one_iq4_xs, 136, crate::quant::codes::iq4xs_block);
    one_token!(one_iq2_xxs, 66, crate::quant::codes::iq::iq2xxs);
    one_token!(one_iq2_xs, 74, crate::quant::codes::iq::iq2xs);
    one_token!(one_iq2_s, 82, crate::quant::codes::iq::iq2s);
    one_token!(one_iq3_xxs, 98, crate::quant::codes::iq::iq3xxs);
    one_token!(one_iq3_s, 110, crate::quant::codes::iq::iq3s);
    one_token!(one_iq1_s, 50, crate::quant::codes::iq::iq1s);
    one_token!(one_iq1_m, 56, crate::quant::codes::iq::iq1m);
    one_token!(one_tq1_0, 54, crate::quant::codes::iq::tq1_0);
    one_token!(one_tq2_0, 66, crate::quant::codes::iq::tq2_0);

    /// [`one_token!`]'s function for Q2_K, whose blocks also have minimums:
    /// `y = fma(da, fma(d, I, -(dmin * M)), y)` with `M = sum m * sum a` over the 16 sub-blocks, the sums of the
    /// packed row's own (the first 16 of its sums of a block).
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    fn one_q2_k(bytes: &[u8], row_bytes: usize, input: &PackedRows, out: &mut [f32]) {
        let (a, da, sums) = input.row(0);
        let (a, sums) = (a.as_chunks::<256>().0, sums.as_chunks::<{ PackedRows::SUMS_Q8K }>().0);
        for (i, (row, product)) in bytes.chunks_exact(row_bytes).zip(out).enumerate() {
            prefetch_next(bytes, row_bytes, i);
            let mut y = 0.0f32;
            for (((block, a), sums), &da) in row.as_chunks::<84>().0.iter().zip(a).zip(sums).zip(da) {
                let (d, dmin, sc, m, q) = crate::quant::codes::q2_block(block);
                let mut m16 = [0i16; 16];
                for (narrow, &m) in m16.iter_mut().zip(&m) {
                    *narrow = m as i16;
                }
                let sums16: &[i16; 16] = sums[..16].try_into().expect("16 sums");
                // SAFETY: each array is 32 readable bytes; the loads need no alignment.
                let (m16, sums16) =
                    unsafe { (_mm256_loadu_si256(m16.as_ptr().cast()), _mm256_loadu_si256(sums16.as_ptr().cast())) };
                // A minimum is below 16 and a sum of 16 activations at most 16 * 127 in size: two of their
                // products are far inside 32 bits.
                let mins = total(_mm256_madd_epi16(m16, sums16));
                y = da.mul_add(d.mul_add(scaled_block(&q, a, &sc) as f32, -(dmin * mins as f32)), y);
            }
            *product = y;
        }
    }

    /// `sum over the 256 values of sc[i / 16] * w[i] * a[i]`: `super::scaled_sum_plain` of one block, from the
    /// decoder's 16 scales.
    ///
    /// 32 values a step, two sub-blocks. The byte multiply-and-add instruction takes one operand unsigned, so each
    /// product is `|a| * (w with a's sign)`: the same integer, since `w` is never -128 (its negation would not
    /// fit). It gives 16 sums of two products, at most 2 * 128 * 127 in size, which 16 bits hold; the 16-bit
    /// multiply-and-add takes each sum times its sub-block's scale and adds two of those. The scales are below 2^7
    /// in size (`super::scaled_sum_plain`), so a lane gains less than 2^23 a step and stays below 2^26 over the
    /// eight.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn scaled_block(w: &[i8; 256], a: &[i8; 256], sc: &[i32; 16]) -> i32 {
        // The scales as 16-bit values, the even sub-blocks' in the low half of a register and the odd ones' in the
        // high half: step p takes element p of each half, eight times over.
        let mut halves = [0i16; 16];
        for (s, &scale) in sc.iter().enumerate() {
            halves[s / 2 + 8 * (s % 2)] = scale as i16;
        }
        // SAFETY: `halves` is 32 readable bytes; the load needs no alignment.
        let halves = unsafe { _mm256_loadu_si256(halves.as_ptr().cast()) };
        let mut sum = _mm256_setzero_si256();
        for p in 0..8 {
            let (w, a) = (load32(w, 32 * p), load32(a, 32 * p));
            let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(a), _mm256_sign_epi8(w, a));
            // Bytes 2 p and 2 p + 1 of each half, in every 16-bit place of that half.
            let scales = _mm256_shuffle_epi8(halves, _mm256_set1_epi16(0x0100 + 0x0202 * p as i16));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, scales));
        }
        total(sum)
    }

    /// The sum of the eight 32-bit lanes of `v`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn total(v: __m256i) -> i32 {
        let halves = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let pair = _mm_add_epi32(halves, _mm_shuffle_epi32::<0b00_00_11_10>(halves));
        _mm_cvtsi128_si32(_mm_add_epi32(pair, _mm_shuffle_epi32::<0b00_00_00_01>(pair)))
    }

    /// The 32 signed bytes of `v` from `at`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn load32(v: &[i8], at: usize) -> __m256i {
        let bytes: &[i8; 32] = v[at..at + 32].try_into().expect("32 values");
        // SAFETY: `bytes` is 32 readable bytes; the load needs no alignment.
        unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;

    use super::super::PackedRows;
    use super::super::arm::{dot16_dotprod, dot16_neon};
    use super::Row;
    use crate::dtype::DTypeId;

    /// [`super::one_token`] for a CPU with NEON and its dot-product instructions: `dtype` must be one of the formats
    /// of sub-blocks. (A CPU with NEON alone decodes the row first, [`Row`].)
    #[target_feature(enable = "neon,dotprod")]
    pub(super) fn one_token(dtype: DTypeId, bytes: &[u8], row_bytes: usize, input: &PackedRows, out: &mut [f32]) {
        match dtype {
            DTypeId::GgmlQ2K => one_q2_k(bytes, row_bytes, input, out),
            DTypeId::GgmlQ3K => one_q3_k(bytes, row_bytes, input, out),
            DTypeId::GgmlIq4Xs => one_iq4_xs(bytes, row_bytes, input, out),
            DTypeId::GgmlIq2Xxs => one_iq2_xxs(bytes, row_bytes, input, out),
            DTypeId::GgmlIq2Xs => one_iq2_xs(bytes, row_bytes, input, out),
            DTypeId::GgmlIq2S => one_iq2_s(bytes, row_bytes, input, out),
            DTypeId::GgmlIq3Xxs => one_iq3_xxs(bytes, row_bytes, input, out),
            DTypeId::GgmlIq3S => one_iq3_s(bytes, row_bytes, input, out),
            DTypeId::GgmlIq1S => one_iq1_s(bytes, row_bytes, input, out),
            DTypeId::GgmlIq1M => one_iq1_m(bytes, row_bytes, input, out),
            DTypeId::GgmlTq1_0 => one_tq1_0(bytes, row_bytes, input, out),
            DTypeId::GgmlTq2_0 => one_tq2_0(bytes, row_bytes, input, out),
            _ => unreachable!("{dtype:?} has no sub-blocks of signed values"),
        }
    }

    /// Defines `$name(bytes, row_bytes, input, out)`, as `super::x86`'s macro of this name does: a block decoded
    /// (`$decode`, compiled inside the function) and multiplied at once ([`scaled_block`]), then
    /// `y = fma(d * da, I, y)`; a function for each format.
    macro_rules! one_token {
        ($name:ident, $bytes:literal, $decode:path) => {
            #[inline(never)]
            #[target_feature(enable = "neon,dotprod")]
            fn $name(bytes: &[u8], row_bytes: usize, input: &PackedRows, out: &mut [f32]) {
                let (a, da, _) = input.row(0);
                let a = a.as_chunks::<256>().0;
                for (row, product) in bytes.chunks_exact(row_bytes).zip(out) {
                    let mut y = 0.0f32;
                    for ((block, a), &da) in row.as_chunks::<$bytes>().0.iter().zip(a).zip(da) {
                        let (d, sc, w) = $decode(block);
                        y = (d * da).mul_add(scaled_block(&w, a, &sc) as f32, y);
                    }
                    *product = y;
                }
            }
        };
    }
    one_token!(one_q3_k, 110, crate::quant::codes::q3_block);
    one_token!(one_iq4_xs, 136, crate::quant::codes::iq4xs_block);
    one_token!(one_iq2_xxs, 66, crate::quant::codes::iq::iq2xxs);
    one_token!(one_iq2_xs, 74, crate::quant::codes::iq::iq2xs);
    one_token!(one_iq2_s, 82, crate::quant::codes::iq::iq2s);
    one_token!(one_iq3_xxs, 98, crate::quant::codes::iq::iq3xxs);
    one_token!(one_iq3_s, 110, crate::quant::codes::iq::iq3s);
    one_token!(one_iq1_s, 50, crate::quant::codes::iq::iq1s);
    one_token!(one_iq1_m, 56, crate::quant::codes::iq::iq1m);
    one_token!(one_tq1_0, 54, crate::quant::codes::iq::tq1_0);
    one_token!(one_tq2_0, 66, crate::quant::codes::iq::tq2_0);

    /// [`one_token!`]'s function for Q2_K, whose blocks also have minimums:
    /// `y = fma(da, fma(d, I, -(dmin * M)), y)` with `M = sum m * sum a` over the 16 sub-blocks, the sums the
    /// packed row's own (the first 16 of its sums of a block).
    #[inline(never)]
    #[target_feature(enable = "neon,dotprod")]
    fn one_q2_k(bytes: &[u8], row_bytes: usize, input: &PackedRows, out: &mut [f32]) {
        let (a, da, sums) = input.row(0);
        let (a, sums) = (a.as_chunks::<256>().0, sums.as_chunks::<{ PackedRows::SUMS_Q8K }>().0);
        for (row, product) in bytes.chunks_exact(row_bytes).zip(out) {
            let mut y = 0.0f32;
            for (((block, a), sums), &da) in row.as_chunks::<84>().0.iter().zip(a).zip(sums).zip(da) {
                let (d, dmin, sc, m, q) = crate::quant::codes::q2_block(block);
                // A minimum is below 16 and a sum of 16 activations at most 16 * 127 in size.
                let mins: i32 = m.iter().zip(&sums[..16]).map(|(&m, &s)| m * i32::from(s)).sum();
                y = da.mul_add(d.mul_add(scaled_block(&q, a, &sc) as f32, -(dmin * mins as f32)), y);
            }
            *product = y;
        }
    }

    /// `sum over the 256 values of sc[i / 16] * w[i] * a[i]`: `super::scaled_sum_plain` of one block, from the
    /// decoder's 16 scales. A sub-block a step: its 16 products as four sums of four (SDOT), each times the
    /// sub-block's scale.
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    pub(super) fn scaled_block(w: &[i8; 256], a: &[i8; 256], sc: &[i32; 16]) -> i32 {
        let mut sum = vdupq_n_s32(0);
        for ((w, a), &scale) in w.as_chunks::<16>().0.iter().zip(a.as_chunks::<16>().0).zip(sc) {
            sum = vmlaq_n_s32(sum, dot16_dotprod(a, w, vdupq_n_s32(0)), scale);
        }
        vaddvq_s32(sum)
    }

    macro_rules! define_products {
        ($name:ident, $sum:ident, $features:literal, $dot16:ident) => {
            /// [`Row::products`] with NEON: each token by the definition's loop, a block's integer sum 16 products
            /// at a time (four 32-bit sums of four products, times their scales).
            #[target_feature(enable = $features)]
            pub(super) fn $name(row: &Row, input: &PackedRows, out: &mut [f32]) {
                for (t, y) in out.iter_mut().enumerate() {
                    *y = row.product(input, t, |w, a, sc| $sum(w, a, sc));
                }
            }

            #[inline]
            #[target_feature(enable = $features)]
            fn $sum(w: &[i8], a: &[i8], sc: &[i32]) -> i32 {
                let mut total = vdupq_n_s32(0);
                for (k, (w, a)) in w.as_chunks::<16>().0.iter().zip(a.as_chunks::<16>().0).enumerate() {
                    total = if sc.is_empty() {
                        $dot16(a, w, total)
                    } else {
                        let scales: &[i32; 4] = sc[4 * k..4 * k + 4].try_into().expect("four scales");
                        // SAFETY: `scales` is four readable integers; the load needs no alignment.
                        let scales = unsafe { vld1q_s32(scales.as_ptr()) };
                        vmlaq_s32(total, $dot16(a, w, vdupq_n_s32(0)), scales)
                    };
                }
                vaddvq_s32(total)
            }
        };
    }
    define_products!(products_neon, sum_neon, "neon", dot16_neon);
    define_products!(products_dotprod, sum_dotprod, "neon,dotprod", dot16_dotprod);
}

/// [`scaled_sum_plain`] of one block of 256 values by this CPU's kernel for one token, or `None` where it has none:
/// what the test of the ends of the ranges compares.
#[cfg(test)]
fn scaled_block(w: &[i8; 256], a: &[i8; 256], sc: &[i32; 16]) -> Option<i32> {
    #[cfg(target_arch = "x86_64")]
    if super::x86::available() {
        // SAFETY: the CPU has AVX2 (just checked).
        return Some(unsafe { x86::scaled_block(w, a, sc) });
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: the CPU has NEON and the dot-product instructions (just checked).
        return Some(unsafe { arm::scaled_block(w, a, sc) });
    }
    let _ = (w, a, sc);
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packing::Packing;

    /// One token's sum of a block is the plain sum at the ends of every range: values and activations of 127 and
    /// -127 in runs of several lengths, so that the sums of two and of four meet every pairing of signs and the
    /// largest totals, with scales of 127 and -127 (beyond any format's) and a mixture.
    #[test]
    fn a_block_at_the_ends_of_the_ranges_sums_as_the_plain_code_does() {
        let ends =
            |run: usize| -> [i8; 256] { std::array::from_fn(|i| if (i / run).is_multiple_of(2) { 127 } else { -127 }) };
        let scales: [[i32; 16]; 4] = [
            [127; 16],
            [-127; 16],
            std::array::from_fn(|s| if s % 2 == 0 { 127 } else { -127 }),
            std::array::from_fn(|s| 16 * s as i32 - 120),
        ];
        for w_run in [1, 2, 3, 16, 256] {
            for a_run in [1, 2, 5, 32, 256] {
                for sc in &scales {
                    let (w, a) = (ends(w_run), ends(a_run));
                    let Some(got) = scaled_block(&w, &a, sc) else { return };
                    // The plain sum reads each scale four times over, one for each four values.
                    let fours: Vec<i32> = sc.iter().flat_map(|&s| [s; 4]).collect();
                    assert_eq!(got, scaled_sum_plain(&w, &a, &fours), "runs of {w_run} and {a_run}, scales {sc:?}");
                }
            }
        }
    }

    /// The CPU's products are the plain ones, for a block kind of each sort, at the ends of both operands' ranges
    /// (which random weights seldom reach): weights of 127 and -127, activations packed from values of one
    /// magnitude and both signs, which pack to 127 and -127. `super`'s tests compare every format's products
    /// with the definition on random rows.
    #[test]
    fn the_ends_of_the_ranges_multiply_as_the_plain_code_does() {
        for (dtype, packing) in
            [(DTypeId::GgmlIq4Nl, Packing::Q8_0), (DTypeId::GgmlQ3K, Packing::Q8K), (DTypeId::GgmlQ2K, Packing::Q8K)]
        {
            let cols = 512;
            let mut row = Row::new(dtype);
            let bytes = vec![0x5Au8; cols / packing.block() * block_bytes(dtype)];
            row.decode(&bytes);
            // The decoded values, overwritten by the largest a byte may hold, alternating in sign by threes.
            for (i, w) in row.w.iter_mut().enumerate() {
                *w = if i % 3 == 0 { -127 } else { 127 };
            }
            for n in [1usize, 3, 8, 11] {
                let x: Vec<f32> = (0..n * cols).map(|i| if (i / 5 + i / cols) % 2 == 0 { 2.5 } else { -2.5 }).collect();
                let input = PackedRows::pack(&x, n, cols, packing);
                assert!(input.row(0).0.iter().all(|&a| a == 127 || a == -127));
                let mut out = vec![0.0f32; n];
                row.products(&input, &mut out);
                for (t, y) in out.iter().enumerate() {
                    let plain = row.product(&input, t, scaled_sum_plain);
                    assert_eq!(y.to_bits(), plain.to_bits(), "{dtype:?}, token {t} of {n}");
                }
            }
        }
    }
}
