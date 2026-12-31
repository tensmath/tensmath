//! Several tokens' products with the 8-bit matrix instruction (SMMLA, the i8mm extension): a prompt's kernel on the
//! CPUs that have it (Apple's since the M2, Arm's since v8.6).
//!
//! One SMMLA multiplies eight values of two weight rows with eight values of two tokens and adds each of the four
//! sums to its own 32-bit integer: `[A*X, A*Y, B*X, B*Y]`. So a register never mixes two (row, token) pairs, the
//! integer sums of a block are the definition's (`super::super`'s header; integer sums are exact in any order), and
//! the block's float32 steps are done on the four pairs at once, each lane with the reference's own expression. The
//! bits are therefore those of [`super::super::product_reference`].
//!
//! ```text
//!   weights, decoded once per row:   [ A0 .. A7 | B0 .. B7 ]   two rows, eight codes each
//!   activations, a pair of tokens:   [ X0 .. X7 | Y0 .. Y7 ]
//!   SMMLA adds                       [ A*X, A*Y, B*X, B*Y ]    to four 32-bit sums
//! ```
//!
//! The loops are a matrix product's, cut so that what the innermost one reads stays in the first-level cache:
//!
//! - the weight rows of a call are decoded [`row_block`] rows at a time, in pairs laid out as above;
//! - the tokens are taken [`TILE_TOKENS`] at a time, their packed values laid out in pairs the same way;
//! - the columns are taken [`SEGMENT`] values at a time, a (row, token) pair's partial `y` kept between segments
//!   (its blocks are still added in order);
//! - inside, four rows meet four tokens: sixteen sums from four loads and four SMMLA per eight values.
//!
//! Rows and tokens that do not fill a pair, and row pairs that do not fill a four, are made up with zeros, whose
//! products are not stored.
//!
//! The compiler this crate is built with does not yet offer the instruction as a function (`vmmlaq_s32` is
//! unstable), so [`smmla`] is one line of assembly.

use std::arch::aarch64::*;
use std::arch::asm;
use std::cell::RefCell;
use std::ops::Range;

use super::{
    PackedRows, block_bytes, f16_at, k4_codes, legacy_codes, legacy_scale, q2_0_codes, q6_codes, scale_min_k4,
};
use crate::dtype::DTypeId;

/// Tokens taken together: with [`SEGMENT`], 16 KiB of packed values, which stay in a first-level cache of 32 KiB
/// or more beside the four rows being read.
const TILE_TOKENS: usize = 16;

/// Values of a row taken together (whole blocks of either packing).
const SEGMENT: usize = 1024;

/// Weight rows decoded together for `cols` values a row: up to about 384 KiB of decoded rows (a byte a value, and
/// the K formats' scales), a share of a second-level cache; at least 4 and at most 64 (the rows of one task of
/// [`crate::linear`]'s packed products), in fours.
fn row_block(cols: usize) -> usize {
    ((256 << 10) / cols.max(1) / 4 * 4).clamp(4, 64)
}

/// How a format's blocks are multiplied.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// Q4_0, Q5_0, Q8_0: blocks of 32, `y = fma(dw * da, I, y)`; Q2_0, whose block of 64 is two of them with one scale.
    Legacy,
    /// NVFP4: blocks of 32 (two packed blocks to a stored one) in two sub-blocks of 16 with float scales,
    /// `y = fma(dw * da, I, y)` for each.
    Sixteens,
    /// Q4_K, Q5_K: blocks of 256 in 8 sub-blocks with scales and minimums.
    K4,
    /// Q2_K: blocks of 256 in 16 sub-blocks with scales and minimums.
    K2,
    /// Q6_K: blocks of 256 in 16 sub-blocks with scales.
    Q6,
}

impl Kind {
    fn of(dtype: DTypeId) -> Self {
        match dtype {
            DTypeId::GgmlQ4K | DTypeId::GgmlQ5K => Kind::K4,
            DTypeId::GgmlQ2K => Kind::K2,
            DTypeId::GgmlQ6K => Kind::Q6,
            DTypeId::GgmlNvfp4 => Kind::Sixteens,
            // The formats `quant::codes` decodes to 16 integer scales and 256 signed values: Q6_K's shape.
            other if crate::quant::codes::signed16_decoder(other).is_some() => Kind::Q6,
            _ => Kind::Legacy,
        }
    }

    /// Values per block.
    fn block(self) -> usize {
        if matches!(self, Kind::Legacy | Kind::Sixteens) { 32 } else { 256 }
    }

    /// Float32 values kept per block and pair of rows: `[dA, dA, dB, dB]`, then K4's `dmin` (or the second
    /// sub-block's scales, for Sixteens) the same way.
    fn floats(self) -> usize {
        if matches!(self, Kind::K4 | Kind::K2 | Kind::Sixteens) { 8 } else { 4 }
    }

    /// Sub-block scales per block (each kept as four integers, `[sA, sA, sB, sB]`).
    fn scales(self) -> usize {
        match self {
            Kind::Legacy | Kind::Sixteens => 0,
            Kind::K4 => 8,
            Kind::K2 | Kind::Q6 => 16,
        }
    }

    /// Sub-blocks with a minimum per block: the sums of the packed values they multiply are kept eight at a time.
    fn minimums(self) -> usize {
        match self {
            Kind::K4 => 8,
            Kind::K2 => 16,
            Kind::Legacy | Kind::Sixteens | Kind::Q6 => 0,
        }
    }
}

/// A thread's decoded rows and laid-out tokens, kept so that memory is not allocated for every call.
#[derive(Default)]
struct Scratch {
    /// Two rows' codes in element order, before they are laid out side by side.
    codes: Vec<i8>,
    /// Per pair of rows, `2 * cols` bytes: values `8 k ..` of row A, then of row B, for each k.
    w: Vec<i8>,
    /// Per pair of rows and block, [`Kind::floats`] values.
    wf: Vec<f32>,
    /// Per pair of rows, block and sub-block, `[sA, sA, sB, sB]`.
    sc: Vec<i32>,
    /// Per pair of rows and block with minimums, for each eight sub-blocks (K4's one eight, K2's two), 16 bytes: row
    /// A's eight minimums, then row B's.
    mins: Vec<i8>,
    /// Per pair of tokens, `2 * cols` bytes laid out as `w`.
    a: Vec<i8>,
    /// Per pair of tokens and block, `[daX, daY, daX, daY]`.
    af: Vec<f32>,
    /// Per pair of tokens and Q8_K block, for each eight sub-blocks with a minimum (K4's eight sums of 32 values;
    /// K2's sixteen sums of 16, in two eights), 32 bytes: the high parts of the eight sums (`sum >> 7`) of token X,
    /// then of token Y, then the low parts (`sum & 127`) the same way. A sum is `128 high + low`, each part a signed
    /// byte, so that SMMLA can multiply them with the minimums.
    asum: Vec<i8>,
    /// Per pair of rows and pair of tokens of the tile, the four partial products `[AX, AY, BX, BY]`.
    y: Vec<f32>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// [`super::super::products`] for the formats `super::covers` names. The caller has checked the sizes.
///
/// # Safety
///
/// The CPU must support NEON and i8mm.
#[target_feature(enable = "neon,i8mm")]
pub(in super::super) unsafe fn products(
    dtype: DTypeId,
    bytes: &[u8],
    row_bytes: usize,
    input: &PackedRows,
    out: &mut [f32],
) {
    SCRATCH.with_borrow_mut(|s| {
        let (kind, n, cols) = (Kind::of(dtype), input.n(), input.cols());
        let rows = bytes.len() / row_bytes;
        let blocks = cols / kind.block();
        let segment_blocks = SEGMENT / kind.block();
        let block_rows = row_block(cols);
        s.size(kind, cols, block_rows / 2, TILE_TOKENS / 2);
        for r0 in (0..rows).step_by(block_rows) {
            let count = block_rows.min(rows - r0);
            // Pairs of rows, an even number of them.
            let row_pairs = count.div_ceil(2).next_multiple_of(2);
            for p in 0..row_pairs {
                let row = |r: usize| (r < r0 + count).then(|| &bytes[r * row_bytes..(r + 1) * row_bytes]);
                s.decode_pair(dtype, kind, cols, p, [row(r0 + 2 * p), row(r0 + 2 * p + 1)]);
            }
            for t0 in (0..n).step_by(TILE_TOKENS) {
                let tokens = TILE_TOKENS.min(n - t0);
                let token_pairs = tokens.div_ceil(2);
                for q in 0..token_pairs {
                    let second = (t0 + 2 * q + 1 < n).then_some(t0 + 2 * q + 1);
                    s.lay_out_pair(kind, cols, q, input, t0 + 2 * q, second);
                }
                s.y[..4 * row_pairs * token_pairs].fill(0.0);
                for b0 in (0..blocks).step_by(segment_blocks) {
                    let segment = b0..(b0 + segment_blocks).min(blocks);
                    for rq in (0..row_pairs).step_by(2) {
                        let mut q = 0;
                        while q + 2 <= token_pairs {
                            s.four_rows::<2>(kind, cols, segment.clone(), rq, [q, q + 1], token_pairs);
                            q += 2;
                        }
                        if q < token_pairs {
                            s.four_rows::<1>(kind, cols, segment.clone(), rq, [q], token_pairs);
                        }
                    }
                }
                // The tile's products, without the made-up rows and tokens.
                for p in 0..row_pairs {
                    for q in 0..token_pairs {
                        let y = &s.y[4 * (p * token_pairs + q)..][..4];
                        for (lane, &v) in y.iter().enumerate() {
                            let (r, t) = (r0 + 2 * p + lane / 2, t0 + 2 * q + lane % 2);
                            if r < r0 + count && t < t0 + tokens {
                                out[r * n + t] = v;
                            }
                        }
                    }
                }
            }
        }
    });
}

impl Scratch {
    /// Room for `row_pairs` pairs of rows and `token_pairs` pairs of tokens of `cols` values.
    fn size(&mut self, kind: Kind, cols: usize, row_pairs: usize, token_pairs: usize) {
        let blocks = cols / kind.block();
        self.codes.resize(2 * cols, 0);
        self.w.resize(row_pairs * 2 * cols, 0);
        self.wf.resize(row_pairs * blocks * kind.floats(), 0.0);
        self.sc.resize(row_pairs * blocks * kind.scales() * 4, 0);
        self.mins.resize(row_pairs * blocks * 2 * kind.minimums(), 0);
        self.a.resize(token_pairs * 2 * cols, 0);
        self.af.resize(token_pairs * blocks * 4, 0.0);
        self.asum.resize(token_pairs * blocks * 4 * kind.minimums(), 0);
        self.y.resize(row_pairs * token_pairs * 4, 0.0);
    }

    /// Decodes rows A and B (`rows`; a missing one is all zeros) as pair `p`.
    #[target_feature(enable = "neon")]
    fn decode_pair(&mut self, dtype: DTypeId, kind: Kind, cols: usize, p: usize, rows: [Option<&[u8]>; 2]) {
        let blocks = cols / kind.block();
        let (floats, scales) = (kind.floats(), kind.scales());
        self.wf[p * blocks * floats..(p + 1) * blocks * floats].fill(0.0);
        self.sc[p * blocks * scales * 4..(p + 1) * blocks * scales * 4].fill(0);
        let minimums = 2 * kind.minimums();
        self.mins[p * blocks * minimums..(p + 1) * blocks * minimums].fill(0);
        for (k, row) in rows.into_iter().enumerate() {
            let codes = &mut self.codes[k * cols..(k + 1) * cols];
            let Some(row) = row else {
                codes.fill(0);
                continue;
            };
            for (b, blk) in row.chunks_exact(block_bytes(dtype)).enumerate() {
                if kind == Kind::Sixteens {
                    // A stored block of 64 is packed blocks 2 b and 2 b + 1, each with its two sub-blocks' scales.
                    let (d, w) = crate::quant::codes::nvfp4_block(blk);
                    for half in 0..2 {
                        let wf = &mut self.wf[(p * blocks + 2 * b + half) * floats..][..floats];
                        wf[2 * k..2 * k + 2].fill(d[2 * half]);
                        wf[4 + 2 * k..4 + 2 * k + 2].fill(d[2 * half + 1]);
                    }
                    codes[64 * b..64 * b + 64].copy_from_slice(&w);
                    continue;
                }
                if dtype == DTypeId::GgmlQ2_0 {
                    for half in 0..2 {
                        self.wf[(p * blocks + 2 * b + half) * floats..][2 * k..2 * k + 2].fill(f16_at(blk, 0));
                    }
                    q2_0_codes(blk, &mut codes[64 * b..64 * b + 64]);
                    continue;
                }
                // This row's two lanes of the block's float32 values and of sub-block `s`'s scale.
                let wf = &mut self.wf[(p * blocks + b) * floats..][..floats];
                let sc = &mut self.sc[(p * blocks + b) * scales * 4..][..scales * 4];
                let mut scale = |s: usize, v: i32| sc[4 * s + 2 * k..4 * s + 2 * k + 2].fill(v);
                match kind {
                    Kind::Legacy => {
                        wf[2 * k..2 * k + 2].fill(legacy_scale(dtype, blk));
                        legacy_codes(dtype, blk, (&mut codes[32 * b..32 * b + 32]).try_into().expect("32 codes"));
                    }
                    Kind::K4 => {
                        wf[2 * k..2 * k + 2].fill(f16_at(blk, 0));
                        wf[4 + 2 * k..4 + 2 * k + 2].fill(f16_at(blk, 2));
                        for s in 0..8 {
                            let (sc, m) = scale_min_k4(s, &blk[4..16]);
                            scale(s, i32::from(sc));
                            self.mins[(p * blocks + b) * 16 + 8 * k + s] = m as i8;
                        }
                        k4_codes(dtype, blk, (&mut codes[256 * b..256 * b + 256]).try_into().expect("256 codes"));
                    }
                    Kind::K2 => {
                        let (d, dmin, scales, mins, q) = crate::quant::codes::q2_block(blk);
                        wf[2 * k..2 * k + 2].fill(d);
                        wf[4 + 2 * k..4 + 2 * k + 2].fill(dmin);
                        for s in 0..16 {
                            scale(s, scales[s]);
                            // Sub-blocks 0..8 in the block's first 16 bytes, 8..16 in its second.
                            self.mins[(p * blocks + b) * 32 + 16 * (s / 8) + 8 * k + s % 8] = mins[s] as i8;
                        }
                        codes[256 * b..256 * b + 256].copy_from_slice(&q);
                    }
                    Kind::Q6 if dtype == DTypeId::GgmlQ6K => {
                        wf[2 * k..2 * k + 2].fill(f16_at(blk, 208));
                        for s in 0..16 {
                            scale(s, i32::from(blk[192 + s] as i8));
                        }
                        q6_codes(blk, (&mut codes[256 * b..256 * b + 256]).try_into().expect("256 codes"));
                    }
                    Kind::Sixteens => unreachable!("taken above"),
                    Kind::Q6 => {
                        // Another format of that shape, by its plain decoder.
                        let (d, scales, w) = crate::quant::codes::signed16(dtype, blk);
                        wf[2 * k..2 * k + 2].fill(d);
                        for (s, &v) in scales.iter().enumerate() {
                            scale(s, v);
                        }
                        codes[256 * b..256 * b + 256].copy_from_slice(&w);
                    }
                }
            }
        }
        let (first, second) = self.codes.split_at(cols);
        side_by_side(first, Some(second), &mut self.w[p * 2 * cols..(p + 1) * 2 * cols]);
    }

    /// Lays out packed rows `x` and `y` of `input` (a missing `y` is all zeros) as pair `q`.
    fn lay_out_pair(&mut self, kind: Kind, cols: usize, q: usize, input: &PackedRows, x: usize, y: Option<usize>) {
        let blocks = cols / kind.block();
        let (x, y) = (input.row(x), y.map(|y| input.row(y)));
        side_by_side(x.0, y.map(|y| y.0), &mut self.a[q * 2 * cols..(q + 1) * 2 * cols]);
        for (k, token) in [Some(x), y].into_iter().enumerate() {
            for b in 0..blocks {
                let da = token.map_or(0.0, |(_, da, _)| da[b]);
                let af = &mut self.af[(q * blocks + b) * 4..][..4];
                (af[k], af[2 + k]) = (da, da);
                if kind == Kind::K4 {
                    // The block's eight sums of 32 values follow its sixteen sums of 16 (`PackedRows::SUMS_Q8K`).
                    let sums = token.map(|(_, _, sums)| &sums[PackedRows::SUMS_Q8K * b + 16..][..8]);
                    let asum = &mut self.asum[(q * blocks + b) * 32..][..32];
                    for s in 0..8 {
                        let sum = sums.map_or(0, |sums| sums[s]);
                        asum[8 * k + s] = (sum >> 7) as i8;
                        asum[16 + 8 * k + s] = (sum & 127) as i8;
                    }
                }
                if kind == Kind::K2 {
                    // The block's sixteen sums of 16 values, eight at a time.
                    let sums = token.map(|(_, _, sums)| &sums[PackedRows::SUMS_Q8K * b..][..16]);
                    let asum = &mut self.asum[(q * blocks + b) * 64..][..64];
                    for s in 0..16 {
                        let sum = sums.map_or(0, |sums| sums[s]);
                        asum[32 * (s / 8) + 8 * k + s % 8] = (sum >> 7) as i8;
                        asum[32 * (s / 8) + 16 + 8 * k + s % 8] = (sum & 127) as i8;
                    }
                }
            }
        }
    }

    /// Adds blocks `blocks` of row pairs `rq` and `rq + 1` with the token pairs `qs` to their partial products.
    #[inline]
    #[target_feature(enable = "neon,i8mm")]
    fn four_rows<const TP: usize>(
        &mut self,
        kind: Kind,
        cols: usize,
        blocks: Range<usize>,
        rq: usize,
        qs: [usize; TP],
        token_pairs: usize,
    ) {
        let all = cols / kind.block();
        let zero = vdupq_n_s32(0);
        // The first 4 floats, 4 integers or 16 bytes of a slice.
        // SAFETY: the slice's own length check has just bounded the elements read; a load needs no alignment.
        let f32s = |v: &[f32]| unsafe { vld1q_f32(v[..4].as_ptr()) };
        // SAFETY: as above.
        let i32s = |v: &[i32]| unsafe { vld1q_s32(v[..4].as_ptr()) };
        // SAFETY: as above.
        let i8s = |v: &[i8]| unsafe { vld1q_s8(v[..16].as_ptr()) };
        let mut y = [[vdupq_n_f32(0.0); TP]; 2];
        for r in 0..2 {
            for j in 0..TP {
                y[r][j] = f32s(&self.y[4 * ((rq + r) * token_pairs + qs[j])..]);
            }
        }
        // A block's bytes of two rows or tokens side by side.
        let unit = 2 * kind.block();
        for b in blocks {
            let w = [&self.w[rq * 2 * cols + unit * b..][..unit], &self.w[(rq + 1) * 2 * cols + unit * b..][..unit]];
            let mut a = [&self.a[..0]; TP];
            for j in 0..TP {
                a[j] = &self.a[qs[j] * 2 * cols + unit * b..][..unit];
            }
            // sum w*a of the (row, token) pairs over the eight-value steps `steps` of the block.
            let sums = |steps: Range<usize>| {
                let mut t = [[zero; TP]; 2];
                for k in steps {
                    // SAFETY: step k is bytes 16 k .. 16 k + 16 of slices of `unit` bytes, and k < unit / 16.
                    let (w0, w1) =
                        unsafe { (vld1q_s8(w[0].as_ptr().add(16 * k)), vld1q_s8(w[1].as_ptr().add(16 * k))) };
                    for j in 0..TP {
                        // SAFETY: as above.
                        let a = unsafe { vld1q_s8(a[j].as_ptr().add(16 * k)) };
                        t[0][j] = smmla(t[0][j], w0, a);
                        t[1][j] = smmla(t[1][j], w1, a);
                    }
                }
                t
            };
            let wf = |r: usize| &self.wf[((rq + r) * all + b) * kind.floats()..][..kind.floats()];
            let da = |j: usize| f32s(&self.af[(qs[j] * all + b) * 4..]);
            match kind {
                Kind::Legacy => {
                    // y = fma(dw * da, I, y).
                    let i = sums(0..4);
                    for r in 0..2 {
                        let dw = f32s(wf(r));
                        for j in 0..TP {
                            y[r][j] = vfmaq_f32(y[r][j], vmulq_f32(dw, da(j)), vcvtq_f32_s32(i[r][j]));
                        }
                    }
                }
                Kind::Sixteens => {
                    // y = fma(dw * da, I, y) for the first sub-block of 16 (the block's first two steps of eight),
                    // then for the second.
                    let (first, second) = (sums(0..2), sums(2..4));
                    for r in 0..2 {
                        let (d0, d1) = (f32s(wf(r)), f32s(&wf(r)[4..]));
                        for j in 0..TP {
                            y[r][j] = vfmaq_f32(y[r][j], vmulq_f32(d0, da(j)), vcvtq_f32_s32(first[r][j]));
                            y[r][j] = vfmaq_f32(y[r][j], vmulq_f32(d1, da(j)), vcvtq_f32_s32(second[r][j]));
                        }
                    }
                }
                Kind::K4 => {
                    // I = sum sc[s] * sum q*a and M = sum m[s] * sum[s] over the 8 sub-blocks of 32, then
                    // y = fma(da, fma(d, I, -(dmin * M)), y).
                    let mut i = [[zero; TP]; 2];
                    for s in 0..8 {
                        let t = sums(4 * s..4 * s + 4);
                        for r in 0..2 {
                            let scale = i32s(&self.sc[(((rq + r) * all + b) * 8 + s) * 4..]);
                            for j in 0..TP {
                                i[r][j] = vmlaq_s32(i[r][j], t[r][j], scale);
                            }
                        }
                    }
                    for r in 0..2 {
                        let (d, dmin) = (f32s(wf(r)), f32s(&wf(r)[4..]));
                        let m = i8s(&self.mins[((rq + r) * all + b) * 16..]);
                        for j in 0..TP {
                            let parts = &self.asum[(qs[j] * all + b) * 32..][..32];
                            // A sum is 128 high + low (`Scratch::asum`).
                            let mins = vaddq_s32(
                                vshlq_n_s32::<7>(smmla(zero, m, i8s(parts))),
                                smmla(zero, m, i8s(&parts[16..])),
                            );
                            let inner =
                                vfmaq_f32(vnegq_f32(vmulq_f32(dmin, vcvtq_f32_s32(mins))), d, vcvtq_f32_s32(i[r][j]));
                            y[r][j] = vfmaq_f32(y[r][j], da(j), inner);
                        }
                    }
                }
                Kind::K2 => {
                    // As K4 with 16 sub-blocks of 16: I = sum sc[s] * sum q*a, M = sum m[s] * sum[s] (the
                    // minimums and the sums eight at a time), then y = fma(da, fma(d, I, -(dmin * M)), y).
                    let mut i = [[zero; TP]; 2];
                    for s in 0..16 {
                        let t = sums(2 * s..2 * s + 2);
                        for r in 0..2 {
                            let scale = i32s(&self.sc[(((rq + r) * all + b) * 16 + s) * 4..]);
                            for j in 0..TP {
                                i[r][j] = vmlaq_s32(i[r][j], t[r][j], scale);
                            }
                        }
                    }
                    for r in 0..2 {
                        let (d, dmin) = (f32s(wf(r)), f32s(&wf(r)[4..]));
                        for j in 0..TP {
                            let mut mins = zero;
                            for half in 0..2 {
                                let m = i8s(&self.mins[((rq + r) * all + b) * 32 + 16 * half..]);
                                let parts = &self.asum[(qs[j] * all + b) * 64 + 32 * half..][..32];
                                // A sum is 128 high + low (`Scratch::asum`).
                                mins = vaddq_s32(mins, vshlq_n_s32::<7>(smmla(zero, m, i8s(parts))));
                                mins = vaddq_s32(mins, smmla(zero, m, i8s(&parts[16..])));
                            }
                            let inner =
                                vfmaq_f32(vnegq_f32(vmulq_f32(dmin, vcvtq_f32_s32(mins))), d, vcvtq_f32_s32(i[r][j]));
                            y[r][j] = vfmaq_f32(y[r][j], da(j), inner);
                        }
                    }
                }
                Kind::Q6 => {
                    // I = sum sc[s] * sum (q - 32)*a over the 16 sub-blocks of 16, then y = fma(d * da, I, y).
                    let mut i = [[zero; TP]; 2];
                    for s in 0..16 {
                        let t = sums(2 * s..2 * s + 2);
                        for r in 0..2 {
                            let scale = i32s(&self.sc[(((rq + r) * all + b) * 16 + s) * 4..]);
                            for j in 0..TP {
                                i[r][j] = vmlaq_s32(i[r][j], t[r][j], scale);
                            }
                        }
                    }
                    for r in 0..2 {
                        let d = f32s(wf(r));
                        for j in 0..TP {
                            y[r][j] = vfmaq_f32(y[r][j], vmulq_f32(d, da(j)), vcvtq_f32_s32(i[r][j]));
                        }
                    }
                }
            }
        }
        for r in 0..2 {
            for j in 0..TP {
                let room = &mut self.y[4 * ((rq + r) * token_pairs + qs[j])..][..4];
                // SAFETY: `room` is 4 writable f32; the store needs no alignment.
                unsafe { vst1q_f32(room.as_mut_ptr(), y[r][j]) };
            }
        }
    }
}

/// `acc` plus the four sums of eight products of SMMLA: with `w` two rows' eight codes and `a` two tokens' eight
/// packed values, `[A*X, A*Y, B*X, B*Y]`. Eight products of signed bytes are below 2^17 in size, and a block's sums
/// stay far below 2^31 (`super::dot16_neon`).
#[inline]
#[target_feature(enable = "neon,i8mm")]
fn smmla(mut acc: int32x4_t, w: int8x16_t, a: int8x16_t) -> int32x4_t {
    // SAFETY: the instruction reads the three registers and writes `acc`, nothing else; the CPU has it (this
    // function's features).
    unsafe {
        asm!(
            "smmla {acc:v}.4s, {w:v}.16b, {a:v}.16b",
            acc = inout(vreg) acc,
            w = in(vreg) w,
            a = in(vreg) a,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

/// Lays `x` and `y` (all zeros when missing) out side by side: values `8 k ..` of `x`, then of `y`, for each k.
fn side_by_side(x: &[i8], y: Option<&[i8]>, out: &mut [i8]) {
    let (x, out) = (x.as_chunks::<8>().0, out.as_chunks_mut::<16>().0);
    match y {
        Some(y) => {
            for ((out, x), y) in out.iter_mut().zip(x).zip(y.as_chunks::<8>().0) {
                out[..8].copy_from_slice(x);
                out[8..].copy_from_slice(y);
            }
        }
        None => {
            for (out, x) in out.iter_mut().zip(x) {
                out[..8].copy_from_slice(x);
                out[8..].fill(0);
            }
        }
    }
}
