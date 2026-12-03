//! The NEON decoders (AArch64: Apple silicon, ARM servers): one function per format, each a transcription of the
//! reference decoder of the same name in `legacy.rs`, `kquants.rs` or `small.rs`, as `super::x86`'s are for AVX2.
//!
//! ```text
//!   q4_k(bytes, emit) ... --> emit([4 values; 8])   32 consecutive values of the row, in order
//!                                  |
//!                                  +- convert_neon:  stores them            (a row for a prompt)
//!                                  +- dot_rows_neon: multiply-adds them     (one token: no row is
//!                                     into the eight registers of the dot    ever stored)
//! ```
//!
//! Register `r` of a group holds values `4r .. 4r + 4`, which are lanes `4r .. 4r + 4` of the dot product's
//! definition (`dot.rs`, `dot_neon`), so a group goes straight into its step 1.
//!
//! What keeps them the reference, bit for bit, is what keeps `super::x86` so: the integer part (which bits make
//! up a code) is exact in any order; each code becomes an f32 exactly; and the floating-point part is the
//! reference's operations in the reference's order, a multiplication and for Q4_K and Q5_K a subtraction after
//! it, as two instructions that are never fused. The per-sub-block scales are computed by the reference's scalar
//! expressions. The tests of `super` check all of it against the reference on blocks of random bytes, on the
//! machine they run on.
//!
//! The codes of a group are put together as 32 bytes (two registers of 16) and widened at the end: NEON widens
//! 16 bytes to four registers of f32 in six instructions, and every step before that handles 16 codes at once.

use std::arch::aarch64::*;
use std::mem::MaybeUninit;

use super::{DTypeId, bf16_to_f32, convert_zeroed, f16_to_f32};
use crate::dot::{reduce_neon, widen_halves};
use crate::generated::ggml_tables::KVALUES_FP4;
use crate::quant::kquants::scale_min_k4;
use crate::quant::small::e8m0_half;
use crate::quant::{i8_at, u32_at};

/// 32 consecutive values: register `r` holds values `4r .. 4r + 4`.
type Group = [float32x4_t; 8];

/// [`super::nibble_entries`] with NEON's table lookup.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn nibble_entries(table: &[i8; 16], bytes: &[u8; 16], out: &mut [i8; 32]) {
    // SAFETY: each array is 16 readable bytes; the loads need no alignment.
    let (table, bytes) = unsafe { (vld1q_s8(table.as_ptr()), vld1q_u8(bytes.as_ptr())) };
    let (low, high) = (vandq_u8(bytes, vdupq_n_u8(0x0F)), vshrq_n_u8::<4>(bytes));
    let (first, second) = out.split_at_mut(16);
    // SAFETY: each half of `out` is 16 writable bytes; the stores need no alignment.
    unsafe {
        vst1q_s8(first.as_mut_ptr(), vqtbl1q_s8(table, low));
        vst1q_s8(second.as_mut_ptr(), vqtbl1q_s8(table, high));
    }
}

/// The conversion for a CPU with NEON. Every branch writes each element of `y`.
///
/// # Safety
///
/// The CPU must support NEON.
#[target_feature(enable = "neon")]
pub(super) unsafe fn convert_neon(dtype: DTypeId, bytes: &[u8], y: &mut [MaybeUninit<f32>]) {
    let mut at = 0;
    let emit = |v: Group| {
        for (r, four) in v.into_iter().enumerate() {
            store(y, at + 4 * r, four);
        }
        at += 32;
    };
    match dtype {
        // The element types may have a row that is not a whole number of 32 values, so they have loops of
        // their own here.
        DTypeId::Float32 => float32(bytes, y),
        DTypeId::Float16 => float16(bytes, y),
        DTypeId::Bfloat16 => bfloat16(bytes, y),
        DTypeId::Float8E4m3fn
        | DTypeId::Float8E5m2
        | DTypeId::Float8E4m3fnuz
        | DTypeId::Float8E5m2fnuz
        | DTypeId::Float8E4m3b11fnuz
        | DTypeId::Float8E8m0fnu => float8(super::f8_values(dtype), bytes, y),
        DTypeId::Float64 => float64(bytes, y),
        DTypeId::GgmlQ8_1 => q8_1(bytes, emit),
        DTypeId::GgmlQ8K => q8_k(bytes, emit),
        DTypeId::GgmlQ4_0 => q4_0(bytes, emit),
        DTypeId::GgmlQ5_0 => q5_0(bytes, emit),
        DTypeId::GgmlQ8_0 => q8_0(bytes, emit),
        DTypeId::GgmlQ4K => q4_k(bytes, emit),
        DTypeId::GgmlQ5K => q5_k(bytes, emit),
        DTypeId::GgmlQ6K => q6_k(bytes, emit),
        DTypeId::GgmlMxfp4 => mxfp4(bytes, emit),
        DTypeId::GgmlNvfp4 => nvfp4(bytes, emit),
        DTypeId::GgmlQ4_1 => q4_1(bytes, emit),
        DTypeId::GgmlQ5_1 => q5_1(bytes, emit),
        DTypeId::GgmlQ2K => q2_k(bytes, emit),
        DTypeId::GgmlQ3K => q3_k(bytes, emit),
        DTypeId::GgmlIq2Xxs => iq2_xxs(bytes, emit),
        DTypeId::GgmlIq2Xs => iq2_xs(bytes, emit),
        DTypeId::GgmlIq2S => iq2_s(bytes, emit),
        DTypeId::GgmlIq3Xxs => iq3_xxs(bytes, emit),
        DTypeId::GgmlIq3S => iq3_s(bytes, emit),
        DTypeId::GgmlIq1S => iq1_s(bytes, emit),
        DTypeId::GgmlIq1M => iq1_m(bytes, emit),
        DTypeId::GgmlIq4Nl => iq4_nl(bytes, emit),
        DTypeId::GgmlIq4Xs => iq4_xs(bytes, emit),
        DTypeId::GgmlTq1_0 => tq1_0(bytes, emit),
        DTypeId::GgmlTq2_0 => tq2_0(bytes, emit),
        DTypeId::GgmlQ1_0 => q1_0(bytes, emit),
        DTypeId::GgmlQ2_0 => q2_0(bytes, emit),
        DTypeId::GgmlPrismPq2_0 => pq2_0(bytes, emit),
        DTypeId::GgmlPrismPtq1_0 => ptq1_0(bytes, emit),
        DTypeId::GgmlPrismPq1_0 => pq1_0(bytes, emit),
        DTypeId::GgmlPrismPq2_0m => pq2_0m(bytes, emit),
        _ => convert_zeroed(dtype, bytes, y),
    }
}

/// `out[i] = dot::dot(values of row i, x)` without storing the values: each group of 32 goes from the decoder
/// straight into the multiply-adds of step 1 of the dot product's definition (`dot.rs`), register `r`
/// taking values `4r .. 4r + 4` of the group as it does there.
///
/// The caller has checked that `bytes` is `out.len()` rows of `row_bytes` bytes, that a row holds exactly
/// `x.len()` values, and that this is a whole number of 32, so the definition's tail (step 6) is empty.
///
/// # Safety
///
/// The CPU must support NEON.
#[target_feature(enable = "neon")]
pub(super) unsafe fn dot_rows_neon(dtype: DTypeId, bytes: &[u8], row_bytes: usize, x: &[f32], out: &mut [f32]) {
    match dtype {
        DTypeId::Float32 => dot_float32(bytes, row_bytes, x, out),
        DTypeId::Float16 => dot_float16(bytes, row_bytes, x, out),
        DTypeId::Bfloat16 => dot_bfloat16(bytes, row_bytes, x, out),
        DTypeId::Float8E4m3fn => dot_float8(bytes, row_bytes, x, out),
        DTypeId::Float8E5m2 => dot_e5m2(bytes, row_bytes, x, out),
        DTypeId::Float8E4m3fnuz => dot_e4m3fnuz(bytes, row_bytes, x, out),
        DTypeId::Float8E5m2fnuz => dot_e5m2fnuz(bytes, row_bytes, x, out),
        DTypeId::Float8E4m3b11fnuz => dot_e4m3b11fnuz(bytes, row_bytes, x, out),
        DTypeId::Float8E8m0fnu => dot_e8m0fnu(bytes, row_bytes, x, out),
        DTypeId::GgmlQ4_0 => dot_q4_0(bytes, row_bytes, x, out),
        DTypeId::GgmlQ5_0 => dot_q5_0(bytes, row_bytes, x, out),
        DTypeId::GgmlQ8_0 => dot_q8_0(bytes, row_bytes, x, out),
        DTypeId::GgmlQ4K => dot_q4_k(bytes, row_bytes, x, out),
        DTypeId::GgmlQ5K => dot_q5_k(bytes, row_bytes, x, out),
        DTypeId::GgmlQ6K => dot_q6_k(bytes, row_bytes, x, out),
        DTypeId::GgmlMxfp4 => dot_mxfp4(bytes, row_bytes, x, out),
        DTypeId::GgmlNvfp4 => dot_nvfp4(bytes, row_bytes, x, out),
        DTypeId::GgmlQ4_1 => dot_q4_1(bytes, row_bytes, x, out),
        DTypeId::GgmlQ5_1 => dot_q5_1(bytes, row_bytes, x, out),
        DTypeId::GgmlQ2K => dot_q2_k(bytes, row_bytes, x, out),
        DTypeId::GgmlQ3K => dot_q3_k(bytes, row_bytes, x, out),
        DTypeId::GgmlIq2Xxs => dot_iq2_xxs(bytes, row_bytes, x, out),
        DTypeId::GgmlIq2Xs => dot_iq2_xs(bytes, row_bytes, x, out),
        DTypeId::GgmlIq2S => dot_iq2_s(bytes, row_bytes, x, out),
        DTypeId::GgmlIq3Xxs => dot_iq3_xxs(bytes, row_bytes, x, out),
        DTypeId::GgmlIq3S => dot_iq3_s(bytes, row_bytes, x, out),
        DTypeId::GgmlIq1S => dot_iq1_s(bytes, row_bytes, x, out),
        DTypeId::GgmlIq1M => dot_iq1_m(bytes, row_bytes, x, out),
        DTypeId::GgmlIq4Nl => dot_iq4_nl(bytes, row_bytes, x, out),
        DTypeId::GgmlIq4Xs => dot_iq4_xs(bytes, row_bytes, x, out),
        DTypeId::GgmlTq1_0 => dot_tq1_0(bytes, row_bytes, x, out),
        DTypeId::GgmlTq2_0 => dot_tq2_0(bytes, row_bytes, x, out),
        DTypeId::GgmlQ1_0 => dot_q1_0(bytes, row_bytes, x, out),
        DTypeId::GgmlQ2_0 => dot_q2_0(bytes, row_bytes, x, out),
        DTypeId::GgmlPrismPq2_0 => dot_pq2_0(bytes, row_bytes, x, out),
        DTypeId::GgmlPrismPtq1_0 => dot_ptq1_0(bytes, row_bytes, x, out),
        DTypeId::GgmlPrismPq1_0 => dot_pq1_0(bytes, row_bytes, x, out),
        DTypeId::GgmlPrismPq2_0m => dot_pq2_0m(bytes, row_bytes, x, out),
        DTypeId::Float64 => dot_float64(bytes, row_bytes, x, out),
        DTypeId::GgmlQ8_1 => dot_q8_1(bytes, row_bytes, x, out),
        DTypeId::GgmlQ8K => dot_q8_k(bytes, row_bytes, x, out),
        // `super::dot_rows` lets no other dtype reach this function.
        _ => unreachable!("no fused dot product for this dtype"),
    }
}

/// Defines `$name(bytes, row_bytes, x, out)`: for each row, the dot product of the values `$decode` produces with
/// `x`. A function of its own for each format, never inlined into the `match` above (as `super::x86`'s, where one
/// function for all made the compiler keep running sums in memory).
macro_rules! fused_dot {
    ($name:ident, $decode:ident) => {
        #[inline(never)]
        #[target_feature(enable = "neon")]
        fn $name(bytes: &[u8], row_bytes: usize, x: &[f32], out: &mut [f32]) {
            for (row, product) in bytes.chunks_exact(row_bytes).zip(out) {
                let mut sums = [vdupq_n_f32(0.0); 8];
                let mut at = 0;
                $decode(row, |v: Group| {
                    let group: &[f32; 32] = x[at..at + 32].try_into().expect("32 values");
                    for (r, sum) in sums.iter_mut().enumerate() {
                        // SAFETY: `group` is 32 readable f32 and `r < 8`; the load needs no alignment.
                        let activations = unsafe { vld1q_f32(group.as_ptr().add(4 * r)) };
                        // Step 1. vfmaq_f32(z, a, b) is fma(a, b, z).
                        *sum = vfmaq_f32(*sum, v[r], activations);
                    }
                    at += 32;
                });
                *product = reduce_neon(sums);
            }
        }
    };
}
fused_dot!(dot_float32, float32_groups);
fused_dot!(dot_float16, float16_groups);
fused_dot!(dot_bfloat16, bfloat16_groups);
fused_dot!(dot_float8, float8_groups);
fused_dot!(dot_e5m2, e5m2_groups);
fused_dot!(dot_e4m3fnuz, e4m3fnuz_groups);
fused_dot!(dot_e5m2fnuz, e5m2fnuz_groups);
fused_dot!(dot_e4m3b11fnuz, e4m3b11fnuz_groups);
fused_dot!(dot_e8m0fnu, e8m0fnu_groups);
fused_dot!(dot_q4_0, q4_0);
fused_dot!(dot_q5_0, q5_0);
fused_dot!(dot_q8_0, q8_0);
fused_dot!(dot_q4_k, q4_k);
fused_dot!(dot_q5_k, q5_k);
fused_dot!(dot_q6_k, q6_k);
fused_dot!(dot_mxfp4, mxfp4);
fused_dot!(dot_nvfp4, nvfp4);
fused_dot!(dot_q4_1, q4_1);
fused_dot!(dot_q5_1, q5_1);
fused_dot!(dot_q2_k, q2_k);
fused_dot!(dot_q3_k, q3_k);
fused_dot!(dot_iq2_xxs, iq2_xxs);
fused_dot!(dot_iq2_xs, iq2_xs);
fused_dot!(dot_iq2_s, iq2_s);
fused_dot!(dot_iq3_xxs, iq3_xxs);
fused_dot!(dot_iq3_s, iq3_s);
fused_dot!(dot_iq1_s, iq1_s);
fused_dot!(dot_iq1_m, iq1_m);
fused_dot!(dot_iq4_nl, iq4_nl);
fused_dot!(dot_iq4_xs, iq4_xs);
fused_dot!(dot_tq1_0, tq1_0);
fused_dot!(dot_tq2_0, tq2_0);
fused_dot!(dot_q1_0, q1_0);
fused_dot!(dot_q2_0, q2_0);
fused_dot!(dot_pq2_0, pq2_0);
fused_dot!(dot_ptq1_0, ptq1_0);
fused_dot!(dot_pq1_0, pq1_0);
fused_dot!(dot_pq2_0m, pq2_0m);
fused_dot!(dot_float64, float64_groups);
fused_dot!(dot_q8_1, q8_1);
fused_dot!(dot_q8_k, q8_k);

/// 16 signed bytes of `w`, from `at`, as four registers of f32.
#[inline]
#[target_feature(enable = "neon")]
fn signed16(w: &[i8], at: usize) -> [float32x4_t; 4] {
    let bytes: &[i8; 16] = w[at..at + 16].try_into().expect("16 values");
    // SAFETY: `bytes` is 16 readable bytes; the load needs no alignment.
    widen(unsafe { vld1q_s8(bytes.as_ptr()) })
}

/// Defines `$name(bytes, emit)` for a format of blocks of `$bytes` bytes that `quant::codes` decodes to a float
/// scale `d`, 16 integer scales and 256 signed bytes (`$decode`): 32 values at a time, two sub-blocks of 16, each
/// value `(d * sc) * w`. That expression, in that order, is the format's dequantiser to the bit (`quant::codes`,
/// module header): the block's integers are found by plain code, and the two multiplications of a value are the
/// reference's, the second in registers.
macro_rules! coded {
    ($name:ident, $bytes:literal, $decode:path) => {
        #[inline]
        #[target_feature(enable = "neon")]
        fn $name(bytes: &[u8], mut emit: impl FnMut(Group)) {
            for block in bytes.as_chunks::<$bytes>().0 {
                let (d, sc, w) = $decode(block);
                for pair in 0..8 {
                    let scaled = |s: usize, at: usize| {
                        let dl = vdupq_n_f32(d * sc[s] as f32);
                        signed16(&w, at).map(|value| vmulq_f32(dl, value))
                    };
                    let (a, c) = (scaled(2 * pair, 32 * pair), scaled(2 * pair + 1, 32 * pair + 16));
                    emit([a[0], a[1], a[2], a[3], c[0], c[1], c[2], c[3]]);
                }
            }
        }
    };
}
coded!(q3_k, 110, crate::quant::codes::q3_block);
coded!(iq4_xs, 136, crate::quant::codes::iq4xs_block);
coded!(iq2_xxs, 66, crate::quant::codes::iq::iq2xxs);
coded!(iq2_xs, 74, crate::quant::codes::iq::iq2xs);
coded!(iq2_s, 82, crate::quant::codes::iq::iq2s);
coded!(iq3_xxs, 98, crate::quant::codes::iq::iq3xxs);
coded!(iq3_s, 110, crate::quant::codes::iq::iq3s);
coded!(iq1_s, 50, crate::quant::codes::iq::iq1s);
coded!(iq1_m, 56, crate::quant::codes::iq::iq1m);
coded!(tq1_0, 54, crate::quant::codes::iq::tq1_0);
coded!(tq2_0, 66, crate::quant::codes::iq::tq2_0);

/// Defines `$name(bytes, emit)` for a format of blocks of `$bytes` bytes with one scale `d` for its `$n` values,
/// which `quant::codes` decodes to that scale and a signed byte a value (`$decode`): each value `w as f32 * d`, the
/// dequantiser's expression (for Q1_0 and PQ1_0, whose dequantiser picks `d` or `-d`, the same bits).
macro_rules! coded_single {
    ($name:ident, $bytes:literal, $n:literal, $decode:path) => {
        #[inline]
        #[target_feature(enable = "neon")]
        fn $name(bytes: &[u8], mut emit: impl FnMut(Group)) {
            for block in bytes.as_chunks::<$bytes>().0 {
                let (d, w) = $decode(block);
                let d = vdupq_n_f32(d);
                for at in (0..$n).step_by(32) {
                    let a = signed16(&w, at).map(|value| vmulq_f32(value, d));
                    let c = signed16(&w, at + 16).map(|value| vmulq_f32(value, d));
                    emit([a[0], a[1], a[2], a[3], c[0], c[1], c[2], c[3]]);
                }
            }
        }
    };
}
coded_single!(q1_0, 18, 128, crate::quant::codes::iq::single::q1_0);
coded_single!(q2_0, 18, 64, crate::quant::codes::iq::single::q2_0);
coded_single!(pq2_0, 34, 128, crate::quant::codes::iq::single::pq2_0);
coded_single!(ptq1_0, 28, 128, crate::quant::codes::iq::single::ptq1_0);
coded_single!(pq1_0, 10, 64, crate::quant::codes::iq::single::pq1_0);

/// `prism::dequant_pq2_0m` from the block's codes (`quant::codes::iq::pq2_0m`): each value `m + code * d`, the
/// multiplication and the addition each rounded, as the reference rounds them.
#[inline]
#[target_feature(enable = "neon")]
fn pq2_0m(bytes: &[u8], mut emit: impl FnMut(Group)) {
    for block in bytes.as_chunks::<36>().0 {
        let (d, m, w) = crate::quant::codes::iq::single::pq2_0m(block);
        let (d, m) = (vdupq_n_f32(d), vdupq_n_f32(m));
        for at in (0..128).step_by(32) {
            let a = signed16(&w, at).map(|code| vaddq_f32(m, vmulq_f32(code, d)));
            let c = signed16(&w, at + 16).map(|code| vaddq_f32(m, vmulq_f32(code, d)));
            emit([a[0], a[1], a[2], a[3], c[0], c[1], c[2], c[3]]);
        }
    }
}

/// `kquants::dequant_q2_k` from the block's integers (`quant::codes::q2_block`): each value
/// `(d * sc) * q - dmin * m`, the multiplication and the subtraction each rounded, as the reference rounds them.
#[inline]
#[target_feature(enable = "neon")]
fn q2_k(bytes: &[u8], mut emit: impl FnMut(Group)) {
    for block in bytes.as_chunks::<84>().0 {
        let (d, dmin, sc, m, q) = crate::quant::codes::q2_block(block);
        for pair in 0..8 {
            let value = |s: usize, at: usize| {
                let (dl, ml) = (vdupq_n_f32(d * sc[s] as f32), vdupq_n_f32(dmin * m[s] as f32));
                signed16(&q, at).map(|code| vsubq_f32(vmulq_f32(dl, code), ml))
            };
            let (a, c) = (value(2 * pair, 32 * pair), value(2 * pair + 1, 32 * pair + 16));
            emit([a[0], a[1], a[2], a[3], c[0], c[1], c[2], c[3]]);
        }
    }
}

/// `iquants::dequant_iq4_nl` from the block's integers (`quant::codes::iq4nl_block`): each value `d * w`.
#[inline]
#[target_feature(enable = "neon")]
fn iq4_nl(bytes: &[u8], mut emit: impl FnMut(Group)) {
    for block in bytes.as_chunks::<18>().0 {
        let (d, w) = crate::quant::codes::iq4nl_block(block);
        let d = vdupq_n_f32(d);
        let (a, c) = (signed16(&w, 0), signed16(&w, 16));
        emit([a[0], a[1], a[2], a[3], c[0], c[1], c[2], c[3]].map(|value| vmulq_f32(d, value)));
    }
}

/// Writes one register of four values to `y[at..at + 4]`.
#[inline]
#[target_feature(enable = "neon")]
fn store(y: &mut [MaybeUninit<f32>], at: usize, v: float32x4_t) {
    let out: &mut [MaybeUninit<f32>; 4] = (&mut y[at..at + 4]).try_into().expect("4 values");
    // SAFETY: `out` is room for 4 f32 (`MaybeUninit<f32>` has the layout of `f32`), and writing to uninitialised
    // memory through a raw pointer is allowed; the store needs no alignment.
    unsafe { vst1q_f32(out.as_mut_ptr().cast::<f32>(), v) };
}

/// The 16 bytes at `b[at..at + 16]`.
#[inline]
#[target_feature(enable = "neon")]
fn load16(b: &[u8], at: usize) -> uint8x16_t {
    let bytes: &[u8; 16] = b[at..at + 16].try_into().expect("16 bytes");
    // SAFETY: `bytes` is 16 readable bytes; the load needs no alignment.
    unsafe { vld1q_u8(bytes.as_ptr()) }
}

/// The 32 values of an array, as a group.
#[inline]
#[target_feature(enable = "neon")]
fn group_of(values: &[f32; 32]) -> Group {
    // SAFETY: `values` is 32 readable f32 and `4 * r + 4 <= 32`; the load needs no alignment.
    std::array::from_fn(|r| unsafe { vld1q_f32(values.as_ptr().add(4 * r)) })
}

/// 16 signed bytes as four registers of f32, in order: each code is a small integer, so exact.
#[inline]
#[target_feature(enable = "neon")]
fn widen(codes: int8x16_t) -> [float32x4_t; 4] {
    let (low, high) = (vmovl_s8(vget_low_s8(codes)), vmovl_s8(vget_high_s8(codes)));
    [
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(low))),
        vcvtq_f32_s32(vmovl_s16(vget_high_s16(low))),
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(high))),
        vcvtq_f32_s32(vmovl_s16(vget_high_s16(high))),
    ]
}

/// 32 signed bytes, the first 16 and the last 16, as a group of f32.
#[inline]
#[target_feature(enable = "neon")]
fn widen32(first: int8x16_t, last: int8x16_t) -> Group {
    let (a, b) = (widen(first), widen(last));
    [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
}

/// Every value of a group times `d`: the code first, then the scale, as the legacy decoders write it.
#[inline]
#[target_feature(enable = "neon")]
fn times(codes: Group, d: f32) -> Group {
    let d = vdupq_n_f32(d);
    codes.map(|code| vmulq_f32(code, d))
}

/// 32 values `scale * code - offset`: the multiplication, then the subtraction, each rounded, as in the reference
/// (two instructions: a fused multiply-subtract would round once).
#[inline]
#[target_feature(enable = "neon")]
fn scaled_minus(codes: Group, scale: f32, offset: f32) -> Group {
    let (scale, offset) = (vdupq_n_f32(scale), vdupq_n_f32(offset));
    codes.map(|code| vsubq_f32(vmulq_f32(scale, code), offset))
}

/// The low and the high four bits of each of 16 bytes.
#[inline]
#[target_feature(enable = "neon")]
fn nibbles(v: uint8x16_t) -> (uint8x16_t, uint8x16_t) {
    (vandq_u8(v, vdupq_n_u8(0x0F)), vshrq_n_u8::<4>(v))
}

/// `value` in each of 16 bytes whose bit of `bits` is set: bit `i` of the 16 bits decides byte `i`.
#[inline]
#[target_feature(enable = "neon")]
fn spread_bits(bits: u16, value: u8) -> uint8x16_t {
    // Byte i first gets a copy of the byte of `bits` that holds bit i, and keeps its own bit of it.
    let copies = vcombine_u8(vdup_n_u8(bits as u8), vdup_n_u8((bits >> 8) as u8));
    let own_bit = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
    vandq_u8(vtstq_u8(copies, own_bit), vdupq_n_u8(value))
}

/// The half-precision float at `b[at..at + 2]` as an f32 (`crate::dtype::f16_to_f32`, the reference's own).
#[inline]
fn f16_at(b: &[u8], at: usize) -> f32 {
    f16_to_f32([b[at], b[at + 1]])
}

/// `float32`: the stored bytes are the values (GGUF and safetensors are little-endian, as AArch64 runs).
#[target_feature(enable = "neon")]
fn float32(bytes: &[u8], y: &mut [MaybeUninit<f32>]) {
    for (c, v) in bytes.as_chunks::<4>().0.iter().zip(y) {
        v.write(f32::from_le_bytes(*c));
    }
}

/// `float16`, four values an instruction ([`halves4`]).
#[target_feature(enable = "neon")]
fn float16(bytes: &[u8], y: &mut [MaybeUninit<f32>]) {
    let (fours, rest) = bytes.as_chunks::<8>();
    let (y_fours, y_rest) = y.as_chunks_mut::<4>();
    for (c, v) in fours.iter().zip(y_fours) {
        store(v, 0, halves4(c));
    }
    for (c, v) in rest.as_chunks::<2>().0.iter().zip(y_rest) {
        v.write(f16_to_f32(*c));
    }
}

/// Four little-endian `float16` values as f32, exactly (`dot::widen_halves`: the reference's values, a
/// signalling NaN made quiet as there).
#[inline]
#[target_feature(enable = "neon")]
fn halves4(b: &[u8; 8]) -> float32x4_t {
    // SAFETY: `b` is 8 readable bytes; the load needs no alignment.
    widen_halves(vreinterpret_u16_u8(unsafe { vld1_u8(b.as_ptr()) }))
}

/// `bfloat16`, see [`brains4`].
#[target_feature(enable = "neon")]
fn bfloat16(bytes: &[u8], y: &mut [MaybeUninit<f32>]) {
    let (fours, rest) = bytes.as_chunks::<8>();
    let (y_fours, y_rest) = y.as_chunks_mut::<4>();
    for (c, v) in fours.iter().zip(y_fours) {
        store(v, 0, brains4(c));
    }
    for (c, v) in rest.as_chunks::<2>().0.iter().zip(y_rest) {
        v.write(bf16_to_f32(*c));
    }
}

/// An 8-bit float format: each byte's value from the format's table of all 256 (`super::f8_values`), so exact.
#[target_feature(enable = "neon")]
fn float8(table: &[f32; 256], bytes: &[u8], y: &mut [MaybeUninit<f32>]) {
    for (&b, v) in bytes.iter().zip(y) {
        v.write(table[usize::from(b)]);
    }
}

/// `float64`: each value rounded to the nearest f32, ties to even, as the definition's `as f32` rounds it. The
/// compiler takes this loop two values at a time with the instruction of [`float64_groups`].
#[target_feature(enable = "neon")]
fn float64(bytes: &[u8], y: &mut [MaybeUninit<f32>]) {
    for (c, v) in bytes.as_chunks::<8>().0.iter().zip(y) {
        v.write(f64::from_le_bytes(*c) as f32);
    }
}

/// `float64` in groups of 32 values: two doubles an instruction, which rounds as `as f32` does (to the nearest,
/// ties to even: the rounding the processor is left in).
#[inline]
#[target_feature(enable = "neon")]
fn float64_groups(bytes: &[u8], mut emit: impl FnMut(Group)) {
    for b in bytes.as_chunks::<256>().0 {
        emit(std::array::from_fn(|r| {
            // SAFETY: `b` is 256 readable bytes and `32 * r + 32 <= 256`; a byte load needs no alignment, and the
            // bytes are the little-endian values.
            let (low, high) = unsafe { (vld1q_u8(b.as_ptr().add(32 * r)), vld1q_u8(b.as_ptr().add(32 * r + 16))) };
            vcombine_f32(vcvt_f32_f64(vreinterpretq_f64_u8(low)), vcvt_f32_f64(vreinterpretq_f64_u8(high)))
        }));
    }
}

/// `float32` in groups of 32 values.
#[inline]
#[target_feature(enable = "neon")]
fn float32_groups(bytes: &[u8], mut emit: impl FnMut(Group)) {
    for b in bytes.as_chunks::<128>().0 {
        // SAFETY: `b` is 128 readable bytes and `16 * r + 16 <= 128`; a byte load needs no alignment, and the
        // bytes are the little-endian values.
        emit(std::array::from_fn(|r| vreinterpretq_f32_u8(unsafe { vld1q_u8(b.as_ptr().add(16 * r)) })));
    }
}

/// `float16` in groups of 32 values.
#[inline]
#[target_feature(enable = "neon")]
fn float16_groups(bytes: &[u8], mut emit: impl FnMut(Group)) {
    for b in bytes.as_chunks::<64>().0 {
        emit(std::array::from_fn(|r| halves4(b[8 * r..8 * r + 8].try_into().expect("8 bytes"))));
    }
}

/// `bfloat16` in groups of 32 values.
#[inline]
#[target_feature(enable = "neon")]
fn bfloat16_groups(bytes: &[u8], mut emit: impl FnMut(Group)) {
    for b in bytes.as_chunks::<64>().0 {
        emit(std::array::from_fn(|r| brains4(b[8 * r..8 * r + 8].try_into().expect("8 bytes"))));
    }
}

/// An 8-bit float format in groups of 32 values, each from the table.
#[inline]
#[target_feature(enable = "neon")]
fn table_groups(table: &[f32; 256], bytes: &[u8], mut emit: impl FnMut(Group)) {
    for b in bytes.as_chunks::<32>().0 {
        let values: [f32; 32] = std::array::from_fn(|i| table[usize::from(b[i])]);
        emit(group_of(&values));
    }
}

/// Defines `$name(bytes, emit)`: [`table_groups`] with the table of `$dtype`, for a fused dot product of its own.
macro_rules! float8_format {
    ($name:ident, $dtype:expr) => {
        #[inline]
        #[target_feature(enable = "neon")]
        fn $name(bytes: &[u8], emit: impl FnMut(Group)) {
            table_groups(super::f8_values($dtype), bytes, emit)
        }
    };
}
float8_format!(float8_groups, DTypeId::Float8E4m3fn);
float8_format!(e5m2_groups, DTypeId::Float8E5m2);
float8_format!(e4m3fnuz_groups, DTypeId::Float8E4m3fnuz);
float8_format!(e5m2fnuz_groups, DTypeId::Float8E5m2fnuz);
float8_format!(e4m3b11fnuz_groups, DTypeId::Float8E4m3b11fnuz);
float8_format!(e8m0fnu_groups, DTypeId::Float8E8m0fnu);

/// The four bfloat16 values of 8 bytes: the 16 stored bits are the upper half of the f32, and the lower half is
/// zero. A signalling NaN becomes the quiet NaN with the same payload, as in `crate::dtype::bf16_to_f32` (the
/// `half` crate's conversion).
#[inline]
#[target_feature(enable = "neon")]
fn brains4(b: &[u8; 8]) -> float32x4_t {
    // SAFETY: `b` is 8 readable bytes; the load needs no alignment.
    let stored = vreinterpret_u16_u8(unsafe { vld1_u8(b.as_ptr()) });
    let bits = vshll_n_u16::<16>(stored);
    let value = vreinterpretq_f32_u32(bits);
    // A value is a NaN exactly when it is not equal to itself; the quiet bit is the top bit of the fraction.
    let is_nan = vmvnq_u32(vceqq_f32(value, value));
    vreinterpretq_f32_u32(vorrq_u32(bits, vandq_u32(is_nan, vdupq_n_u32(0x0040_0000))))
}

/// `legacy::dequant_q4_0`: `y = (code - 8) * d`. Of the block's 16 bytes, the low nibbles are values 0..16 and the
/// high nibbles values 16..32.
#[inline]
#[target_feature(enable = "neon")]
fn q4_0(bytes: &[u8], mut emit: impl FnMut(Group)) {
    let eight = vdupq_n_s8(8);
    for b in bytes.as_chunks::<18>().0 {
        let (low, high) = nibbles(load16(b, 2));
        let code = |n: uint8x16_t| vsubq_s8(vreinterpretq_s8_u8(n), eight);
        emit(times(widen32(code(low), code(high)), f16_at(b, 0)));
    }
}

/// `legacy::dequant_q5_0`: as Q4_0 with a fifth bit per value, bit `i` of `qh` for value `i`, and `y = (code -
/// 16) * d`.
#[inline]
#[target_feature(enable = "neon")]
fn q5_0(bytes: &[u8], mut emit: impl FnMut(Group)) {
    let sixteen = vdupq_n_s8(16);
    for b in bytes.as_chunks::<22>().0 {
        let qh = u32_at(b, 2);
        let (low, high) = nibbles(load16(b, 6));
        let code =
            |n: uint8x16_t, fifth: u16| vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(n, spread_bits(fifth, 0x10))), sixteen);
        emit(times(widen32(code(low, qh as u16), code(high, (qh >> 16) as u16)), f16_at(b, 0)));
    }
}

/// 32 values `code * d + m`: the multiplication, then the addition, each rounded, as the `_1` decoders round them.
#[inline]
#[target_feature(enable = "neon")]
fn times_plus(codes: Group, d: f32, m: f32) -> Group {
    let (d, m) = (vdupq_n_f32(d), vdupq_n_f32(m));
    codes.map(|code| vaddq_f32(vmulq_f32(code, d), m))
}

/// `legacy::dequant_q4_1`: `y = code * d + m`. The nibbles as Q4_0's.
#[inline]
#[target_feature(enable = "neon")]
fn q4_1(bytes: &[u8], mut emit: impl FnMut(Group)) {
    for b in bytes.as_chunks::<20>().0 {
        let (low, high) = nibbles(load16(b, 4));
        let codes = widen32(vreinterpretq_s8_u8(low), vreinterpretq_s8_u8(high));
        emit(times_plus(codes, f16_at(b, 0), f16_at(b, 2)));
    }
}

/// `legacy::dequant_q5_1`: Q5_0's five-bit codes (the fifth bits at byte 4, the nibbles at byte 8), and `y = code *
/// d + m` as Q4_1's.
#[inline]
#[target_feature(enable = "neon")]
fn q5_1(bytes: &[u8], mut emit: impl FnMut(Group)) {
    for b in bytes.as_chunks::<24>().0 {
        let qh = u32_at(b, 4);
        let (low, high) = nibbles(load16(b, 8));
        let code = |n: uint8x16_t, fifth: u16| vreinterpretq_s8_u8(vorrq_u8(n, spread_bits(fifth, 0x10)));
        let codes = widen32(code(low, qh as u16), code(high, (qh >> 16) as u16));
        emit(times_plus(codes, f16_at(b, 0), f16_at(b, 2)));
    }
}

/// `legacy::dequant_q8_0`: `y = code * d` with signed 8-bit codes.
#[inline]
#[target_feature(enable = "neon")]
fn q8_0(bytes: &[u8], mut emit: impl FnMut(Group)) {
    for b in bytes.as_chunks::<34>().0 {
        let codes = |at: usize| vreinterpretq_s8_u8(load16(b, at));
        emit(times(widen32(codes(2), codes(18)), f16_at(b, 0)));
    }
}

/// `legacy::dequant_q8_1`: `y = code * d`, Q8_0's values four bytes into a block of 36 (after `d`, a second
/// half-float that the values do not use).
#[inline]
#[target_feature(enable = "neon")]
fn q8_1(bytes: &[u8], mut emit: impl FnMut(Group)) {
    for b in bytes.as_chunks::<36>().0 {
        let codes = |at: usize| vreinterpretq_s8_u8(load16(b, at));
        emit(times(widen32(codes(4), codes(20)), f16_at(b, 0)));
    }
}

/// `kquants::dequant_q8_k`: `y = d * code`, a float32 scale and 256 signed 8-bit codes (the sums after them are not
/// values).
#[inline]
#[target_feature(enable = "neon")]
fn q8_k(bytes: &[u8], mut emit: impl FnMut(Group)) {
    for b in bytes.as_chunks::<292>().0 {
        let d = vdupq_n_f32(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        let codes = |at: usize| vreinterpretq_s8_u8(load16(b, at));
        for group in 0..8 {
            let values = widen32(codes(4 + 32 * group), codes(20 + 32 * group));
            emit(values.map(|code| vmulq_f32(d, code)));
        }
    }
}

/// `kquants::dequant_q4_k`: four pairs of sub-blocks of 32 values; of each byte the low nibble belongs to the
/// first sub-block of its pair and the high nibble to the second.
#[inline]
#[target_feature(enable = "neon")]
fn q4_k(bytes: &[u8], mut emit: impl FnMut(Group)) {
    for b in bytes.as_chunks::<144>().0 {
        let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
        let sc = &b[4..16];
        for j in 0..4 {
            let (s1, m1) = scale_min_k4(2 * j, sc);
            let (s2, m2) = scale_min_k4(2 * j + 1, sc);
            let (low_a, high_a) = nibbles(load16(b, 16 + 32 * j));
            let (low_b, high_b) = nibbles(load16(b, 32 + 32 * j));
            let signed = vreinterpretq_s8_u8;
            emit(scaled_minus(widen32(signed(low_a), signed(low_b)), d * f32::from(s1), dmin * f32::from(m1)));
            emit(scaled_minus(widen32(signed(high_a), signed(high_b)), d * f32::from(s2), dmin * f32::from(m2)));
        }
    }
}

/// `kquants::dequant_q5_k`: as Q4_K with a fifth bit per value. Byte `l` of `qh` holds the fifth bits of value `l`
/// of all eight sub-blocks, sub-block `s` in bit `s`. The codes are 0 to 31, so reading them as signed changes
/// nothing.
#[inline]
#[target_feature(enable = "neon")]
fn q5_k(bytes: &[u8], mut emit: impl FnMut(Group)) {
    let sixteen = vdupq_n_u8(16);
    for b in bytes.as_chunks::<176>().0 {
        let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
        let sc = &b[4..16];
        let (qh_a, qh_b) = (load16(b, 16), load16(b, 32));
        for j in 0..4 {
            let (s1, m1) = scale_min_k4(2 * j, sc);
            let (s2, m2) = scale_min_k4(2 * j + 1, sc);
            let (low_a, high_a) = nibbles(load16(b, 48 + 32 * j));
            let (low_b, high_b) = nibbles(load16(b, 64 + 32 * j));
            // 16 where bit `sub_block` of the qh byte is set, 0 elsewhere.
            let fifth = |qh: uint8x16_t, sub_block: usize| vandq_u8(vtstq_u8(qh, vdupq_n_u8(1 << sub_block)), sixteen);
            let code = |n: uint8x16_t, qh: uint8x16_t, sub_block: usize| {
                vreinterpretq_s8_u8(vaddq_u8(n, fifth(qh, sub_block)))
            };
            let first = widen32(code(low_a, qh_a, 2 * j), code(low_b, qh_b, 2 * j));
            let second = widen32(code(high_a, qh_a, 2 * j + 1), code(high_b, qh_b, 2 * j + 1));
            emit(scaled_minus(first, d * f32::from(s1), dmin * f32::from(m1)));
            emit(scaled_minus(second, d * f32::from(s2), dmin * f32::from(m2)));
        }
    }
}

/// `kquants::dequant_q6_k`: two halves of 128 values. In each, four groups of 32 six-bit codes: the low four bits
/// from the nibbles of two runs of `ql`, the high two from the four bit pairs of a byte of `qh`. `y = (d * scale)
/// * (code - 32)`, one scale per 16 values. The 32 values `code - 32` of a group are put together as signed bytes.
#[inline]
#[target_feature(enable = "neon")]
fn q6_k(bytes: &[u8], mut emit: impl FnMut(Group)) {
    // Bits 4 and 5 of a byte: where the two high bits of a code go.
    let top = vdupq_n_u8(0x30);
    let thirty_two = vdupq_n_s8(32);
    for b in bytes.as_chunks::<210>().0 {
        let d = f16_at(b, 208);
        for n in 0..2 {
            // The 32 bytes of a run, and of this half's qh, as two registers each (the values' first and last 16).
            let run = |at: usize| (load16(b, at), load16(b, at + 16));
            let (ql_a, ql_b, qh) = (run(64 * n), run(64 * n + 32), run(128 + 32 * n));
            // Bit pair g of every qh byte (bits 2g and 2g + 1), moved to bits 4 and 5.
            let pair = |q: uint8x16_t, g: usize| match g {
                0 => vandq_u8(vshlq_n_u8::<4>(q), top),
                1 => vandq_u8(vshlq_n_u8::<2>(q), top),
                2 => vandq_u8(q, top),
                _ => vandq_u8(vshrq_n_u8::<2>(q), top),
            };
            // q1, q2, q3, q4 of the reference, in the order of the values they produce: the low nibbles of the two
            // runs, then their high nibbles.
            let low_of = |half: usize, g: usize| {
                let (a, b) = if half == 0 { (ql_a.0, ql_b.0) } else { (ql_a.1, ql_b.1) };
                match g {
                    0 => nibbles(a).0,
                    1 => nibbles(b).0,
                    2 => nibbles(a).1,
                    _ => nibbles(b).1,
                }
            };
            for g in 0..4 {
                let codes = |half: usize| {
                    let q = if half == 0 { qh.0 } else { qh.1 };
                    widen(vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(low_of(half, g), pair(q, g))), thirty_two))
                };
                // One scale per 16 values: the scale first, then the code, as the reference multiplies.
                let scaled = |half: usize| {
                    let scale = vdupq_n_f32(d * f32::from(i8_at(b, 192 + 8 * n + 2 * g + half)));
                    codes(half).map(|code| vmulq_f32(scale, code))
                };
                let (first, last) = (scaled(0), scaled(1));
                emit([first[0], first[1], first[2], first[3], last[0], last[1], last[2], last[3]]);
            }
        }
    }
}

/// `KVALUES_FP4[code]` for 16 codes (0..16 each), as signed bytes: one table lookup.
#[inline]
#[target_feature(enable = "neon")]
fn fp4_values(codes: uint8x16_t) -> int8x16_t {
    // SAFETY: the table is 16 readable bytes; the load needs no alignment.
    let table = unsafe { vld1q_s8(KVALUES_FP4.as_ptr()) };
    vqtbl1q_s8(table, codes)
}

/// `small::dequant_mxfp4`: `y = KVALUES_FP4[code] * e8m0_half(e)`. Of the block's 16 code bytes, the low nibbles
/// are values 0..16 and the high nibbles values 16..32, as Q4_0's.
#[inline]
#[target_feature(enable = "neon")]
fn mxfp4(bytes: &[u8], mut emit: impl FnMut(Group)) {
    for b in bytes.as_chunks::<17>().0 {
        let (low, high) = nibbles(load16(b, 1));
        // The table value first, then the scale: the reference's operand order.
        emit(times(widen32(fp4_values(low), fp4_values(high)), e8m0_half(b[0])));
    }
}

/// `small::dequant_nvfp4`: four groups of 16 values, each with its scale `ue4m3_half(d[s])`; of a group's eight
/// bytes, the low nibbles are its values 0..8 and the high nibbles its values 8..16. 32 values are two groups.
#[inline]
#[target_feature(enable = "neon")]
fn nvfp4(bytes: &[u8], mut emit: impl FnMut(Group)) {
    let halves = super::ue4m3_halves();
    for b in bytes.as_chunks::<36>().0 {
        for pair in 0..2 {
            // The two groups' 16 code bytes: bytes 0..8 are the first group's, 8..16 the second's.
            let (low, high) = nibbles(load16(b, 4 + 16 * pair));
            // A group's 16 values in order: its low nibbles, then its high nibbles.
            let first = vcombine_u8(vget_low_u8(low), vget_low_u8(high));
            let second = vcombine_u8(vget_high_u8(low), vget_high_u8(high));
            let scaled = |codes: uint8x16_t, s: usize| {
                let d = vdupq_n_f32(halves[usize::from(b[s])]);
                widen(fp4_values(codes)).map(|value| vmulq_f32(value, d))
            };
            let (a, c) = (scaled(first, 2 * pair), scaled(second, 2 * pair + 1));
            emit([a[0], a[1], a[2], a[3], c[0], c[1], c[2], c[3]]);
        }
    }
}
