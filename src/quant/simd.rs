//! # Stored weights in a matrix product, quickly
//!
//! A matrix product reads every weight of the matrix, in its stored format (see
//! [`crate::linear`]), so this is the hot path of a model on the CPU. This file makes it fast for
//! the formats that real model files are made of. It offers the two things a product needs:
//!
//! ```text
//!   a prompt (many tokens): every weight row is used once per token, so it is decoded once and kept
//!
//!       stored row bytes --> to_f32 --> f32 row --> dot::dot    with each token's activations
//!
//!   one token (each step of a reply): every weight is used once, so nothing is kept
//!
//!       stored row bytes --> dot_rows --> the dot products     decoded and multiplied in one pass
//!
//!   any other dtype, or an older CPU: the caller falls back to `dequantize_into` and `dot::dot`
//! ```
//!
//! ## How it is fast and still the reference
//!
//! The decoders in `legacy.rs` and `kquants.rs` are the reference: plain loops over a block, written to be read beside
//! the formats' reference C code. On a CPU with AVX2 this file does not call them. Its `x86` module has a second
//! decoder for each format, written by hand with 8-wide instructions.
//!
//! DECISION: the formats model files are made of have a hand-written AVX2 decoder each, and every
//! one must return the bits of the reference decoder, which the tests demand on random blocks. The
//! same holds for the fused dot products against `dot::dot_reference` of the reference's values.
//!
//! - Until v0.13 this file compiled the reference decoders a second time with AVX2 enabled and
//!   wrote no decoder by hand, so that no format was transcribed twice. Measured then, decoding cost
//!   three to four times what the dot product did and set the speed of generating a reply.
//! - The hand-written decoders, with the fused dot product, took a one-token step of a 0.5B model
//!   from 27 ms to 21 ms and of a 1B model from 62 ms to 45 ms.
//! - What is given up is the single transcription. What guards it is that the second one is never
//!   trusted: it has no test of its own against the reference code, only the requirement to equal the first.
//!
//! Three things mattered more than the instructions chosen, and are easy to undo by accident. Each
//! has a comment where it lives: values are written into memory that was not zeroed first
//! ([`to_f32`]); nothing is divided by a number unknown to the compiler once per row
//! ([`value_count`]); and each format's fused loop is a function of its own with its block scale
//! loaded into every lane (`x86::fused_dot`, `x86::f16_x8`).
//!
//! The product with the dequantised weights is the reference result. Nothing here adds a definition.
//!
//! ## Not covered
//!
//! - Decoders written by hand for Q2_K, Q3_K, the IQ formats, the ternary ones, Q1_0, Q2_0 and the PrismML fork's
//!   formats. They come through `codes`: a block's integers (its scales, and a signed byte a value) by loops over
//!   bytes that the compiler takes 16 or 32 at a time, and for the grid formats four groups of eight values in a
//!   register; then the reference's multiplications of a value in registers (`coded!`, `coded_single!`). Half to
//!   nearly all of the hand-written decoders' speed for one token on an i7-10700K and an M6 (a 2048 x 2048 matrix
//!   on 8 threads, billions of products a second: Q3_K 6 -> 56 and the IQ2 and IQ3 formats 2.3 -> 31 to 44 in a
//!   run where Q4_K read 71; Q1_0 1.5 -> 53 and Q2_0 4.3 -> 30 in one where it read 43). MXFP4 and NVFP4 (gpt-oss's and Inkling-2's experts) have decoders by
//!   hand since v0.134: through `dequantize_into`, Inkling-2-Mini's experts took 465 ms of a token's 500 on the
//!   CPU; with them, 80.
//! - A way to the 8-bit floats' values other than a table: a load for every value, where the block formats take 8
//!   to 32 values an instruction.
//! - x86-64 CPUs without AVX2, FMA and F16C, and processors that are neither x86-64 nor AArch64: [`to_f32`] runs
//!   the reference decoders, and [`dot_rows`] declines, so a one-token product dequantises each row first.
//!   AArch64 has the same decoders with NEON (`arm`).
//! - AVX-512.

use std::mem::MaybeUninit;
use std::sync::OnceLock;

use super::{iquants, kquants, legacy, prism, small};
use crate::dtype::DTypeId;
use crate::dtype::{bf16_to_f32, f16_to_f32};

/// Bytes and elements of one unit (an element, or a block) of the dtypes with a fast path. Only the
/// tests use it now; the code asks [`value_count`].
#[cfg(test)]
fn geometry(dtype: DTypeId) -> Option<(usize, usize)> {
    Some(match dtype {
        DTypeId::Float32 => (4, 1),
        DTypeId::Float16 | DTypeId::Bfloat16 => (2, 1),
        DTypeId::GgmlQ4_0 => (18, 32),
        DTypeId::GgmlQ5_0 => (22, 32),
        DTypeId::GgmlQ8_0 => (34, 32),
        DTypeId::GgmlQ4K => (144, 256),
        DTypeId::GgmlQ5K => (176, 256),
        DTypeId::GgmlQ6K => (210, 256),
        DTypeId::GgmlMxfp4 => (17, 32),
        DTypeId::GgmlNvfp4 => (36, 64),
        DTypeId::Float8E4m3fn
        | DTypeId::Float8E5m2
        | DTypeId::Float8E4m3fnuz
        | DTypeId::Float8E5m2fnuz
        | DTypeId::Float8E4m3b11fnuz
        | DTypeId::Float8E8m0fnu => (1, 1),
        DTypeId::GgmlQ4_1 => (20, 32),
        DTypeId::GgmlQ5_1 => (24, 32),
        DTypeId::GgmlQ2K => (84, 256),
        DTypeId::GgmlQ3K => (110, 256),
        DTypeId::GgmlIq2Xxs => (66, 256),
        DTypeId::GgmlIq2Xs => (74, 256),
        DTypeId::GgmlIq2S => (82, 256),
        DTypeId::GgmlIq3Xxs => (98, 256),
        DTypeId::GgmlIq3S => (110, 256),
        DTypeId::GgmlIq1S => (50, 256),
        DTypeId::GgmlIq1M => (56, 256),
        DTypeId::GgmlIq4Nl => (18, 32),
        DTypeId::GgmlIq4Xs => (136, 256),
        DTypeId::GgmlTq1_0 => (54, 256),
        DTypeId::GgmlTq2_0 => (66, 256),
        DTypeId::GgmlQ1_0 => (18, 128),
        DTypeId::GgmlQ2_0 => (18, 64),
        DTypeId::GgmlPrismPq2_0 => (34, 128),
        DTypeId::GgmlPrismPtq1_0 => (28, 128),
        DTypeId::GgmlPrismPq1_0 => (10, 64),
        DTypeId::GgmlPrismPq2_0m => (36, 128),
        DTypeId::Float64 => (8, 1),
        DTypeId::GgmlQ8_1 => (36, 32),
        DTypeId::GgmlQ8K => (292, 256),
        _ => return None,
    })
}

/// How many values `byte_len` bytes of `dtype` hold: `None` if the dtype has no fast path here, or
/// the bytes are not a whole number of its units.
///
/// This runs once for every weight row of every product, so it divides by constants only. A
/// division by a number the compiler does not know takes the processor about as long as multiplying
/// a third of a row (measured: 28 ns a row went on two of them, of about 100 in all).
#[inline]
pub(crate) fn value_count(dtype: DTypeId, byte_len: usize) -> Option<usize> {
    /// The values in `len` bytes of units of `BYTES` bytes and `N` values, if `len` is whole units.
    #[inline(always)]
    fn whole<const BYTES: usize, const N: usize>(len: usize) -> Option<usize> {
        len.is_multiple_of(BYTES).then_some(len / BYTES * N)
    }
    // The numbers are those of `geometry`; a test compares the two.
    match dtype {
        DTypeId::Float32 => whole::<4, 1>(byte_len),
        DTypeId::Float16 | DTypeId::Bfloat16 => whole::<2, 1>(byte_len),
        DTypeId::GgmlQ4_0 => whole::<18, 32>(byte_len),
        DTypeId::GgmlQ5_0 => whole::<22, 32>(byte_len),
        DTypeId::GgmlQ8_0 => whole::<34, 32>(byte_len),
        DTypeId::GgmlQ4K => whole::<144, 256>(byte_len),
        DTypeId::GgmlQ5K => whole::<176, 256>(byte_len),
        DTypeId::GgmlQ6K => whole::<210, 256>(byte_len),
        DTypeId::GgmlMxfp4 => whole::<17, 32>(byte_len),
        DTypeId::GgmlNvfp4 => whole::<36, 64>(byte_len),
        DTypeId::Float8E4m3fn
        | DTypeId::Float8E5m2
        | DTypeId::Float8E4m3fnuz
        | DTypeId::Float8E5m2fnuz
        | DTypeId::Float8E4m3b11fnuz
        | DTypeId::Float8E8m0fnu => Some(byte_len),
        DTypeId::GgmlQ4_1 => whole::<20, 32>(byte_len),
        DTypeId::GgmlQ5_1 => whole::<24, 32>(byte_len),
        DTypeId::GgmlQ2K => whole::<84, 256>(byte_len),
        DTypeId::GgmlQ3K | DTypeId::GgmlIq3S => whole::<110, 256>(byte_len),
        DTypeId::GgmlIq2Xxs | DTypeId::GgmlTq2_0 => whole::<66, 256>(byte_len),
        DTypeId::GgmlIq2Xs => whole::<74, 256>(byte_len),
        DTypeId::GgmlIq2S => whole::<82, 256>(byte_len),
        DTypeId::GgmlIq3Xxs => whole::<98, 256>(byte_len),
        DTypeId::GgmlIq1S => whole::<50, 256>(byte_len),
        DTypeId::GgmlIq1M => whole::<56, 256>(byte_len),
        DTypeId::GgmlIq4Nl => whole::<18, 32>(byte_len),
        DTypeId::GgmlIq4Xs => whole::<136, 256>(byte_len),
        DTypeId::GgmlTq1_0 => whole::<54, 256>(byte_len),
        DTypeId::GgmlQ1_0 => whole::<18, 128>(byte_len),
        DTypeId::GgmlQ2_0 => whole::<18, 64>(byte_len),
        DTypeId::GgmlPrismPq2_0 => whole::<34, 128>(byte_len),
        DTypeId::GgmlPrismPtq1_0 => whole::<28, 128>(byte_len),
        DTypeId::GgmlPrismPq1_0 => whole::<10, 64>(byte_len),
        DTypeId::GgmlPrismPq2_0m => whole::<36, 128>(byte_len),
        DTypeId::Float64 => whole::<8, 1>(byte_len),
        DTypeId::GgmlQ8_1 => whole::<36, 32>(byte_len),
        DTypeId::GgmlQ8K => whole::<292, 256>(byte_len),
        _ => None,
    }
}

/// Converts `bytes` of `dtype` to f32, appending to `out`, if this file has a fast path for the dtype
/// and `bytes` is a whole number of its units. Returns false, with `out` untouched, otherwise; the
/// caller then takes the ordinary path, which also reports a wrong length.
///
/// The values are those of [`crate::dtype::to_f32`] without this file, bit for bit.
pub(crate) fn to_f32(dtype: DTypeId, bytes: &[u8], out: &mut Vec<f32>) -> bool {
    let Some(count) = value_count(dtype, bytes.len()) else { return false };
    let start = out.len();
    out.reserve(count);
    // The new values are written straight into the vector's spare room: filling it with zeros first
    // would be a second pass over memory that the conversion is about to overwrite.
    // (Measured: the zero fill cost as much as decoding a Q8_0 row.)
    implementation()(dtype, bytes, &mut out.spare_capacity_mut()[..count]);
    // SAFETY: the `count` values after `start` are inside the capacity reserved above, and every
    // implementation of `ConvertFn` writes each element of the slice it is given: that slice has
    // exactly the values `bytes` holds, as checked above, so none is left out.
    unsafe { out.set_len(start + count) };
    true
}

/// [`to_f32`] into `out`, which must have room for exactly the values `bytes` holds: returns false, with `out`
/// untouched, when `dtype` has no fast path here or the counts differ.
pub(crate) fn to_f32_into(dtype: DTypeId, bytes: &[u8], out: &mut [f32]) -> bool {
    if value_count(dtype, bytes.len()) != Some(out.len()) {
        return false;
    }
    // SAFETY: `MaybeUninit<f32>` has the layout of `f32`, and initialised values may be viewed as possibly
    // uninitialised as long as only initialised values are written through the view, which is all a `ConvertFn`
    // does (it writes every element of the slice it is given). The view covers exactly `out`.
    let room = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<f32>>(), out.len()) };
    implementation()(dtype, bytes, room);
    true
}

/// Converts half-precision values, as the KV cache holds them, to f32: `out[i] = src[i]`, exactly.
/// The shorter of the two slices decides how many.
pub fn halves_to_f32(src: &[half::f16], out: &mut [f32]) {
    let n = src.len().min(out.len());
    if cfg!(target_endian = "little") {
        // SAFETY: `half::f16` is a `repr(transparent)` wrapper of `u16`: two bytes, no padding, every
        // bit pattern valid as bytes, and alignment 1 suffices for `u8`. The byte slice covers exactly
        // the first `n` values and lives no longer than `src`. On a little-endian machine those bytes
        // are the little-endian encoding that the `Float16` conversion reads.
        let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), 2 * n) };
        // SAFETY: `MaybeUninit<f32>` has the layout of `f32`, and values that are initialised may be
        // viewed as possibly uninitialised as long as only initialised values are written through the
        // view, which is all a `ConvertFn` does. The view covers exactly `out[..n]`.
        let room = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<f32>>(), n) };
        implementation()(DTypeId::Float16, bytes, room);
    } else {
        for (h, v) in src.iter().zip(out) {
            *v = h.to_f32();
        }
    }
}

/// The dot products of consecutive stored weight rows with `x`, without storing a dequantised row:
/// `out[i]` becomes the bits of `dot::dot(row i as f32, x)`, where `bytes` is `out.len()` rows of
/// equal size, one after the other.
///
/// Returns false, with `out` untouched, when this build has no such path for the case; the caller
/// then dequantises each row and calls `dot::dot`:
///
/// - the dtype has no fast path here, or a row is not exactly `x.len()` values of it;
/// - `x.len()` is not a whole number of 32, the lanes of the dot product (no model width is not);
/// - the CPU has no AVX2, FMA and F16C.
///
/// This is the kernel of generating a token: one activation row against every weight row of the
/// model. Each weight is used once, so storing the row first, as a prompt's product does to reuse it
/// for every token, would only add a pass over memory. It takes a run of rows, not one, because what
/// has to be looked up for a row (the bytes, the format, the function for this CPU) is the same for
/// all of them, and looking it up per row cost a fifth of a narrow row's time.
pub(crate) fn dot_rows(dtype: DTypeId, bytes: &[u8], x: &[f32], out: &mut [f32]) -> bool {
    if out.is_empty() || !bytes.len().is_multiple_of(out.len()) {
        return false;
    }
    let row_bytes = bytes.len() / out.len();
    if value_count(dtype, row_bytes) != Some(x.len()) || !x.len().is_multiple_of(32) || x.is_empty() {
        return false;
    }
    match dot_rows_implementation() {
        Some(dot_rows) => {
            dot_rows(dtype, bytes, row_bytes, x, out);
            true
        }
        None => false,
    }
}

/// The signature of the fused dot products: dtype, the rows' bytes, the bytes of one row, `x`, `out`.
type DotRowsFn = fn(DTypeId, &[u8], usize, &[f32], &mut [f32]);

/// The fused dot products for this CPU, if there are any, chosen once.
fn dot_rows_implementation() -> Option<DotRowsFn> {
    static CHOSEN: OnceLock<Option<DotRowsFn>> = OnceLock::new();
    *CHOSEN.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma_f16c() {
            return Some(|dtype, bytes, row_bytes, x, out| {
                // SAFETY: the CPU has AVX2, FMA and F16C; this closure is only chosen after checking.
                unsafe { x86::dot_rows_avx2(dtype, bytes, row_bytes, x, out) }
            });
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Some(|dtype, bytes, row_bytes, x, out| {
                // SAFETY: the CPU has NEON; this closure is only chosen after checking.
                unsafe { arm::dot_rows_neon(dtype, bytes, row_bytes, x, out) }
            });
        }
        None
    })
}

/// Whether the CPU has the three instruction sets the x86 paths of this file use.
#[cfg(target_arch = "x86_64")]
fn has_avx2_fma_f16c() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
}

/// A conversion of `bytes` into the slice, which has exactly the values `bytes` holds. The slice may
/// be uninitialised memory: an implementation writes every element and reads none.
type ConvertFn = fn(DTypeId, &[u8], &mut [MaybeUninit<f32>]);

/// [`convert`] for memory that may be uninitialised: zeros first, so that the plain decoders can be
/// given an ordinary slice. The AVX2 decoders write to the memory directly and skip this pass.
fn convert_zeroed(dtype: DTypeId, bytes: &[u8], y: &mut [MaybeUninit<f32>]) {
    for value in y.iter_mut() {
        value.write(0.0);
    }
    // SAFETY: every element was initialised by the loop above; `MaybeUninit<f32>` has the layout of
    // `f32`, and the new slice covers the same elements for the same borrow.
    let y = unsafe { std::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<f32>(), y.len()) };
    convert(dtype, bytes, y);
}

/// The copy of [`convert`] for this CPU, chosen once.
fn implementation() -> ConvertFn {
    static CHOSEN: OnceLock<ConvertFn> = OnceLock::new();
    *CHOSEN.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma_f16c() {
            return |dtype, bytes, y| {
                // SAFETY: the CPU has AVX2, FMA and F16C; this closure is only chosen after checking.
                unsafe { x86::convert_avx2(dtype, bytes, y) }
            };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return |dtype, bytes, y| {
                // SAFETY: the CPU has NEON; this closure is only chosen after checking.
                unsafe { arm::convert_neon(dtype, bytes, y) }
            };
        }
        convert_zeroed
    })
}

/// `ue4m3_half` of every byte, computed by it once: the NVFP4 decoders look a block's four scales up here. Computed
/// per block, its power of two took most of an NVFP4 product's time (Inkling-2-Mini's experts: 8 GB/s of weights
/// read, where BF16 rows go at 31).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn ue4m3_halves() -> &'static [f32; 256] {
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|x| small::ue4m3_half(x as u8)))
}

/// The 256 values of an 8-bit float format, by byte, looked up: F8_E4M3's are `dtype::f8_e4m3_to_f32` of each (all of
/// them exact in f32), the other formats' those `crate::dtype::to_f32` reads them from.
fn f8_values(dtype: DTypeId) -> &'static [f32; 256] {
    static E4M3: OnceLock<[f32; 256]> = OnceLock::new();
    match dtype {
        DTypeId::Float8E4m3fn => E4M3.get_or_init(|| std::array::from_fn(|b| crate::dtype::f8_e4m3_to_f32(b as u8))),
        other => crate::dtype::small_float_table(other),
    }
}

/// Decodes every `BYTES`-byte block of `bytes` into the next `N` values of `y`.
#[inline(always)]
fn blocks<const BYTES: usize, const N: usize>(bytes: &[u8], y: &mut [f32], decode: impl Fn(&[u8], &mut [f32])) {
    for (block, values) in bytes.as_chunks::<BYTES>().0.iter().zip(y.as_chunks_mut::<N>().0) {
        decode(block, values);
    }
}

/// The conversion itself, for the dtypes of [`value_count`]. `y` has exactly the values `bytes` holds.
///
/// `inline(always)`: the body must be compiled inside each caller, so that a caller with more CPU
/// features enabled gets its own, wider copy.
#[inline(always)]
fn convert(dtype: DTypeId, bytes: &[u8], y: &mut [f32]) {
    match dtype {
        DTypeId::Float32 => {
            for (c, v) in bytes.as_chunks::<4>().0.iter().zip(y) {
                *v = f32::from_le_bytes(*c);
            }
        }
        DTypeId::Float16 => {
            for (c, v) in bytes.as_chunks::<2>().0.iter().zip(y) {
                *v = f16_to_f32(*c);
            }
        }
        DTypeId::Bfloat16 => {
            for (c, v) in bytes.as_chunks::<2>().0.iter().zip(y) {
                *v = bf16_to_f32(*c);
            }
        }
        DTypeId::GgmlQ4_0 => blocks::<18, 32>(bytes, y, legacy::dequant_q4_0),
        DTypeId::GgmlQ5_0 => blocks::<22, 32>(bytes, y, legacy::dequant_q5_0),
        DTypeId::GgmlQ8_0 => blocks::<34, 32>(bytes, y, legacy::dequant_q8_0),
        DTypeId::GgmlQ4K => blocks::<144, 256>(bytes, y, kquants::dequant_q4_k),
        DTypeId::GgmlQ5K => blocks::<176, 256>(bytes, y, kquants::dequant_q5_k),
        DTypeId::GgmlQ6K => blocks::<210, 256>(bytes, y, kquants::dequant_q6_k),
        DTypeId::GgmlMxfp4 => blocks::<17, 32>(bytes, y, small::dequant_mxfp4),
        DTypeId::GgmlNvfp4 => blocks::<36, 64>(bytes, y, small::dequant_nvfp4),
        DTypeId::GgmlQ4_1 => blocks::<20, 32>(bytes, y, legacy::dequant_q4_1),
        DTypeId::GgmlQ5_1 => blocks::<24, 32>(bytes, y, legacy::dequant_q5_1),
        DTypeId::GgmlQ2K => blocks::<84, 256>(bytes, y, kquants::dequant_q2_k),
        DTypeId::GgmlQ3K => blocks::<110, 256>(bytes, y, kquants::dequant_q3_k),
        DTypeId::GgmlIq2Xxs => blocks::<66, 256>(bytes, y, iquants::dequant_iq2_xxs),
        DTypeId::GgmlIq2Xs => blocks::<74, 256>(bytes, y, iquants::dequant_iq2_xs),
        DTypeId::GgmlIq2S => blocks::<82, 256>(bytes, y, iquants::dequant_iq2_s),
        DTypeId::GgmlIq3Xxs => blocks::<98, 256>(bytes, y, iquants::dequant_iq3_xxs),
        DTypeId::GgmlIq3S => blocks::<110, 256>(bytes, y, iquants::dequant_iq3_s),
        DTypeId::GgmlIq1S => blocks::<50, 256>(bytes, y, iquants::dequant_iq1_s),
        DTypeId::GgmlIq1M => blocks::<56, 256>(bytes, y, iquants::dequant_iq1_m),
        DTypeId::GgmlIq4Nl => blocks::<18, 32>(bytes, y, iquants::dequant_iq4_nl),
        DTypeId::GgmlIq4Xs => blocks::<136, 256>(bytes, y, iquants::dequant_iq4_xs),
        DTypeId::GgmlTq1_0 => blocks::<54, 256>(bytes, y, small::dequant_tq1_0),
        DTypeId::GgmlTq2_0 => blocks::<66, 256>(bytes, y, small::dequant_tq2_0),
        DTypeId::GgmlQ1_0 => blocks::<18, 128>(bytes, y, small::dequant_q1_0),
        DTypeId::GgmlQ2_0 => blocks::<18, 64>(bytes, y, small::dequant_q2_0),
        DTypeId::GgmlPrismPq2_0 => blocks::<34, 128>(bytes, y, prism::dequant_pq2_0),
        DTypeId::GgmlPrismPtq1_0 => blocks::<28, 128>(bytes, y, prism::dequant_ptq1_0),
        DTypeId::GgmlPrismPq1_0 => blocks::<10, 64>(bytes, y, prism::dequant_pq1_0),
        DTypeId::GgmlPrismPq2_0m => blocks::<36, 128>(bytes, y, prism::dequant_pq2_0m),
        DTypeId::GgmlQ8_1 => blocks::<36, 32>(bytes, y, legacy::dequant_q8_1),
        DTypeId::GgmlQ8K => blocks::<292, 256>(bytes, y, kquants::dequant_q8_k),
        DTypeId::Float64 => {
            for (c, v) in bytes.as_chunks::<8>().0.iter().zip(y) {
                *v = f64::from_le_bytes(*c) as f32;
            }
        }
        DTypeId::Float8E4m3fn
        | DTypeId::Float8E5m2
        | DTypeId::Float8E4m3fnuz
        | DTypeId::Float8E5m2fnuz
        | DTypeId::Float8E4m3b11fnuz
        | DTypeId::Float8E8m0fnu => {
            let table = f8_values(dtype);
            for (&b, v) in bytes.iter().zip(y) {
                *v = table[usize::from(b)];
            }
        }
        // `value_count` lets no other dtype reach this function.
        _ => unreachable!("no fast path for this dtype"),
    }
}

/// For each of 16 bytes, the entry of a table of 16 signed bytes for its low four bits (values `0..16` of the
/// result) and for its high four bits (values `16..32`): the layout of the formats that store two 4-bit codes a
/// byte and look them up (IQ4_NL, IQ4_XS, MXFP4), for `quant::codes`. One instruction looks 16 codes up where the
/// CPU has it (the byte shuffle of SSSE3, or of AVX2 for all 32; NEON's table lookup); the entries are the same
/// either way.
#[inline(always)]
pub(crate) fn nibble_entries(table: &[i8; 16], bytes: &[u8; 16], out: &mut [i8; 32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2 (just checked).
        return unsafe { x86::nibble_entries_avx2(table, bytes, out) };
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("ssse3") {
        // SAFETY: the CPU has SSSE3 (just checked).
        return unsafe { x86::nibble_entries(table, bytes, out) };
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: the CPU has NEON (just checked).
        return unsafe { arm::nibble_entries(table, bytes, out) };
    }
    for (j, &byte) in bytes.iter().enumerate() {
        out[j] = table[usize::from(byte & 0x0F)];
        out[j + 16] = table[usize::from(byte >> 4)];
    }
}

#[cfg(target_arch = "aarch64")]
mod arm;

#[cfg(target_arch = "x86_64")]
mod x86 {
    //! The AVX2 decoders: one hand-written function per format, each a transcription of the
    //! reference decoder of the same name in `legacy.rs` or `kquants.rs`, 8 values at a time.
    //!
    //! ```text
    //!   q4_k(bytes, emit) ... --> emit([8 values; 4])   32 consecutive values of the row, in order
    //!                                  |
    //!                                  +- convert_avx2: stores them            (a row for a prompt)
    //!                                  +- dot_row_avx2: multiply-adds them     (one token: no row
    //!                                     into the four registers of the dot    is ever stored)
    //! ```
    //!
    //! What keeps them the reference, bit for bit:
    //!
    //! - the integer part (which bits make up a weight's code) is exact in any order;
    //! - each code becomes an f32 exactly (codes are small integers);
    //! - the floating-point part is the reference's operations in the reference's order: one
    //!   multiplication, and for Q4_K and Q5_K one subtraction after it. They are separate
    //!   instructions here and are never fused into one, because fusing rounds once where the
    //!   reference rounds twice. The per-sub-block scales (`d * scale`) are computed by the same
    //!   scalar expressions as in the reference.
    //!
    //! The tests check all of that against the reference on blocks of random bytes.
    //!
    //! ## Two ways to get from stored bytes to eight f32, and which format uses which
    //!
    //! A code has to be picked out of its byte and widened to a 32-bit integer before it can become
    //! an f32. Either order works, and the number of instructions decides:
    //!
    //! - Q4_0, Q4_K and Q8_0 widen first, eight stored bytes at a time straight from memory
    //!   ([`bytes8`]), and then pick the code out of each integer. For the two nibble formats one
    //!   widening serves both codes of a byte.
    //! - Q5_0, Q5_K and Q6_K put a code together from two or three places. They do that on 32 bytes
    //!   at once, where one instruction handles 32 codes, and widen the finished codes ([`widen`]).
    //!   Widening first would repeat every step of the assembly for each eight values.
    //!
    //! Counted per 32 values, the second way needs about a third fewer instructions for those three
    //! formats, and timing them shows the difference.

    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;

    use super::ue4m3_halves;
    use super::{DTypeId, convert_zeroed, f16_to_f32};
    use crate::dot::reduce_avx2;
    use crate::quant::kquants::scale_min_k4;
    use crate::quant::small::e8m0_half;

    use crate::generated::ggml_tables::KVALUES_FP4;
    use crate::quant::{i8_at, u32_at};

    /// [`super::nibble_entries`] with AVX2: the low four bits of the 16 bytes in one half of a register and the high
    /// four in the other, looked up together and stored as one. The code that multiplies these values reads them 32
    /// at a time, and a read of 32 bytes right after two stores of 16 waits for both to reach the cache.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn nibble_entries_avx2(table: &[i8; 16], bytes: &[u8; 16], out: &mut [i8; 32]) {
        // SAFETY: each array is 16 readable bytes; the loads need no alignment.
        let (table, bytes) =
            unsafe { (_mm_loadu_si128(table.as_ptr().cast()), _mm_loadu_si128(bytes.as_ptr().cast())) };
        let codes = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16::<4>(bytes), bytes), _mm256_set1_epi8(0x0F));
        let entries = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(table), codes);
        // SAFETY: `out` is 32 writable bytes; the store needs no alignment.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), entries) };
    }

    /// [`super::nibble_entries`] with the byte shuffle of SSSE3.
    #[inline]
    #[target_feature(enable = "ssse3")]
    pub(super) fn nibble_entries(table: &[i8; 16], bytes: &[u8; 16], out: &mut [i8; 32]) {
        // SAFETY: each array is 16 readable bytes; the loads need no alignment.
        let (table, bytes) =
            unsafe { (_mm_loadu_si128(table.as_ptr().cast()), _mm_loadu_si128(bytes.as_ptr().cast())) };
        let low = _mm_and_si128(bytes, _mm_set1_epi8(0x0F));
        let high = _mm_and_si128(_mm_srli_epi16::<4>(bytes), _mm_set1_epi8(0x0F));
        let (first, second) = out.split_at_mut(16);
        // SAFETY: each half of `out` is 16 writable bytes; the stores need no alignment.
        unsafe {
            _mm_storeu_si128(first.as_mut_ptr().cast(), _mm_shuffle_epi8(table, low));
            _mm_storeu_si128(second.as_mut_ptr().cast(), _mm_shuffle_epi8(table, high));
        }
    }

    /// The conversion for a CPU with AVX2. Every branch writes each element of `y`.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2, FMA and F16C.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn convert_avx2(dtype: DTypeId, bytes: &[u8], y: &mut [MaybeUninit<f32>]) {
        let mut at = 0;
        let emit = |v: [__m256; 4]| {
            for (k, eight) in v.into_iter().enumerate() {
                store(y, at + 8 * k, eight);
            }
            at += 32;
        };
        match dtype {
            // The three element types may have a row that is not a whole number of 32 values, so
            // they have loops of their own here.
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

    /// `out[i] = dot::dot(values of row i, x)` without storing the values: each group of 32 goes
    /// from the decoder straight into the multiply-adds of step 1 of the dot product's definition
    /// (`dot.rs`), register `k` taking values `8k .. 8k + 8` of the group as it does there.
    ///
    /// The caller has checked that `bytes` is `out.len()` rows of `row_bytes` bytes, that a row holds
    /// exactly `x.len()` values, and that this is a whole number of 32, so the definition's tail
    /// (step 6) is empty.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2, FMA and F16C.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn dot_rows_avx2(dtype: DTypeId, bytes: &[u8], row_bytes: usize, x: &[f32], out: &mut [f32]) {
        match dtype {
            DTypeId::Float32 => dot_float32(bytes, row_bytes, x, out),
            DTypeId::Float16 => dot_float16(bytes, row_bytes, x, out),
            DTypeId::Bfloat16 => dot_bfloat16(bytes, row_bytes, x, out),
            DTypeId::GgmlQ4_0 => dot_q4_0(bytes, row_bytes, x, out),
            DTypeId::GgmlQ5_0 => dot_q5_0(bytes, row_bytes, x, out),
            DTypeId::GgmlQ8_0 => dot_q8_0(bytes, row_bytes, x, out),
            DTypeId::GgmlQ4K => dot_q4_k(bytes, row_bytes, x, out),
            DTypeId::GgmlQ5K => dot_q5_k(bytes, row_bytes, x, out),
            DTypeId::GgmlQ6K => dot_q6_k(bytes, row_bytes, x, out),
            DTypeId::GgmlMxfp4 => dot_mxfp4(bytes, row_bytes, x, out),
            DTypeId::GgmlNvfp4 => dot_nvfp4(bytes, row_bytes, x, out),
            DTypeId::Float8E4m3fn => dot_float8(bytes, row_bytes, x, out),
            DTypeId::Float8E5m2 => dot_e5m2(bytes, row_bytes, x, out),
            DTypeId::Float8E4m3fnuz => dot_e4m3fnuz(bytes, row_bytes, x, out),
            DTypeId::Float8E5m2fnuz => dot_e5m2fnuz(bytes, row_bytes, x, out),
            DTypeId::Float8E4m3b11fnuz => dot_e4m3b11fnuz(bytes, row_bytes, x, out),
            DTypeId::Float8E8m0fnu => dot_e8m0fnu(bytes, row_bytes, x, out),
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

    /// Defines `$name(bytes, row_bytes, x, out)`: for each row, the dot product of the values
    /// `$decode` produces with `x`.
    ///
    /// Each format gets a function of its own that is never inlined into the `match` above. Compiled
    /// as one function, the nine loops shared one set of registers, and the compiler kept a running
    /// sum of every loop in memory to make room for the constants of the largest; reading it back
    /// each round tripled the time of the simplest formats. (Seen in the disassembly, and measured.)
    macro_rules! fused_dot {
        ($name:ident, $decode:ident) => {
            #[inline(never)]
            #[target_feature(enable = "avx2,fma,f16c")]
            fn $name(bytes: &[u8], row_bytes: usize, x: &[f32], out: &mut [f32]) {
                for (i, (row, product)) in bytes.chunks_exact(row_bytes).zip(out).enumerate() {
                    // The next row asked for now, a cache line at a time, while this one is computed: the
                    // processor's prefetcher alone left a thread waiting on memory for rows read in short runs
                    // (Qwen3-30B-A3B's experts, 8 threads: 21 to 23 GB/s of weights, 26.5 with this).
                    let next = ((i + 1) * row_bytes).min(bytes.len())..((i + 2) * row_bytes).min(bytes.len());
                    for at in next.step_by(64) {
                        // SAFETY: `at` is inside `bytes`; a prefetch reads nothing into the program.
                        unsafe { _mm_prefetch::<_MM_HINT_T0>(bytes.as_ptr().add(at).cast()) };
                    }
                    let (mut r0, mut r1, mut r2, mut r3) =
                        (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
                    let mut at = 0;
                    $decode(row, |v: [__m256; 4]| {
                        let group: &[f32; 32] = x[at..at + 32].try_into().expect("32 values");
                        let activations = |k: usize| {
                            // SAFETY: `group` is 32 readable f32 and `k < 4`; the load needs no
                            // alignment.
                            unsafe { _mm256_loadu_ps(group.as_ptr().add(8 * k)) }
                        };
                        r0 = _mm256_fmadd_ps(v[0], activations(0), r0);
                        r1 = _mm256_fmadd_ps(v[1], activations(1), r1);
                        r2 = _mm256_fmadd_ps(v[2], activations(2), r2);
                        r3 = _mm256_fmadd_ps(v[3], activations(3), r3);
                        at += 32;
                    });
                    *product = reduce_avx2([r0, r1, r2, r3]);
                }
            }
        };
    }
    fused_dot!(dot_float32, float32_groups);
    fused_dot!(dot_float16, float16_groups);
    fused_dot!(dot_bfloat16, bfloat16_groups);
    fused_dot!(dot_q4_0, q4_0);
    fused_dot!(dot_q5_0, q5_0);
    fused_dot!(dot_q8_0, q8_0);
    fused_dot!(dot_q4_k, q4_k);
    fused_dot!(dot_q5_k, q5_k);
    fused_dot!(dot_q6_k, q6_k);
    fused_dot!(dot_mxfp4, mxfp4);
    fused_dot!(dot_nvfp4, nvfp4);
    fused_dot!(dot_float8, float8_groups);
    fused_dot!(dot_e5m2, e5m2_groups);
    fused_dot!(dot_e4m3fnuz, e4m3fnuz_groups);
    fused_dot!(dot_e5m2fnuz, e5m2fnuz_groups);
    fused_dot!(dot_e4m3b11fnuz, e4m3b11fnuz_groups);
    fused_dot!(dot_e8m0fnu, e8m0fnu_groups);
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

    /// Eight signed bytes of `w`, from `at`, as f32: small integers, so exact.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn signed8(w: &[i8], at: usize) -> __m256 {
        let eight: &[i8; 8] = w[at..at + 8].try_into().expect("8 values");
        // SAFETY: `eight` is 8 readable bytes, which is what this load reads; it needs no alignment.
        let bytes = unsafe { _mm_loadl_epi64(eight.as_ptr().cast()) };
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes))
    }

    /// Defines `$name(bytes, emit)` for a format of blocks of `$bytes` bytes that `quant::codes` decodes to a float
    /// scale `d`, 16 integer scales and 256 signed bytes (`$decode`): 32 values at a time, two sub-blocks of 16,
    /// each value `(d * sc) * w`. That expression, in that order, is the format's dequantiser to the bit
    /// (`quant::codes`, module header): the block's integers are found by plain code, and the two
    /// multiplications of a value are the reference's, the second in registers.
    macro_rules! coded {
        ($name:ident, $bytes:literal, $decode:path) => {
            #[inline]
            #[target_feature(enable = "avx2,fma,f16c")]
            fn $name(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
                for block in bytes.as_chunks::<$bytes>().0 {
                    let (d, sc, w) = $decode(block);
                    for pair in 0..8 {
                        let first = _mm256_set1_ps(d * sc[2 * pair] as f32);
                        let second = _mm256_set1_ps(d * sc[2 * pair + 1] as f32);
                        let at = 32 * pair;
                        emit([
                            _mm256_mul_ps(first, signed8(&w, at)),
                            _mm256_mul_ps(first, signed8(&w, at + 8)),
                            _mm256_mul_ps(second, signed8(&w, at + 16)),
                            _mm256_mul_ps(second, signed8(&w, at + 24)),
                        ]);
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
    /// which `quant::codes` decodes to that scale and a signed byte a value (`$decode`): each value `w as f32 * d`,
    /// the dequantiser's expression (for Q1_0 and PQ1_0, whose dequantiser picks `d` or `-d`, the same bits).
    macro_rules! coded_single {
        ($name:ident, $bytes:literal, $n:literal, $decode:path) => {
            #[inline]
            #[target_feature(enable = "avx2,fma,f16c")]
            fn $name(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
                for block in bytes.as_chunks::<$bytes>().0 {
                    let (d, w) = $decode(block);
                    let d = _mm256_set1_ps(d);
                    for at in (0..$n).step_by(32) {
                        emit([
                            _mm256_mul_ps(signed8(&w, at), d),
                            _mm256_mul_ps(signed8(&w, at + 8), d),
                            _mm256_mul_ps(signed8(&w, at + 16), d),
                            _mm256_mul_ps(signed8(&w, at + 24), d),
                        ]);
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
    #[target_feature(enable = "avx2,fma,f16c")]
    fn pq2_0m(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        for block in bytes.as_chunks::<36>().0 {
            let (d, m, w) = crate::quant::codes::iq::single::pq2_0m(block);
            let (d, m) = (_mm256_set1_ps(d), _mm256_set1_ps(m));
            let value = |at: usize| _mm256_add_ps(m, _mm256_mul_ps(signed8(&w, at), d));
            for at in (0..128).step_by(32) {
                emit([value(at), value(at + 8), value(at + 16), value(at + 24)]);
            }
        }
    }

    /// `kquants::dequant_q2_k` from the block's integers (`quant::codes::q2_block`): each value
    /// `(d * sc) * q - dmin * m`, the multiplication and the subtraction each rounded, as the reference rounds them.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn q2_k(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        for block in bytes.as_chunks::<84>().0 {
            let (d, dmin, sc, m, q) = crate::quant::codes::q2_block(block);
            for pair in 0..8 {
                let value = |s: usize, at: usize| {
                    let (dl, ml) = (_mm256_set1_ps(d * sc[s] as f32), _mm256_set1_ps(dmin * m[s] as f32));
                    _mm256_sub_ps(_mm256_mul_ps(dl, signed8(&q, at)), ml)
                };
                let at = 32 * pair;
                emit([
                    value(2 * pair, at),
                    value(2 * pair, at + 8),
                    value(2 * pair + 1, at + 16),
                    value(2 * pair + 1, at + 24),
                ]);
            }
        }
    }

    /// `iquants::dequant_iq4_nl`: `y = d * KVALUES_IQ4NL[code]`. Of the block's 16 code bytes, the low nibbles are
    /// values 0..16 and the high nibbles values 16..32, as Q4_0's.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn iq4_nl(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        use crate::generated::ggml_tables::KVALUES_IQ4NL;
        for b in bytes.as_chunks::<18>().0 {
            let d = f16_x8(b, 0);
            let (first, second) = (bytes8(b, 2), bytes8(b, 10));
            // The scale first, then the table value: the reference's operand order.
            let value = |code: __m256i| _mm256_mul_ps(d, table_values(&KVALUES_IQ4NL, code));
            emit([value(low4(first)), value(low4(second)), value(high4(first)), value(high4(second))]);
        }
    }

    /// An 8-bit float format: each byte's value from the format's table of all 256 (`super::f8_values`), so exact.
    #[target_feature(enable = "avx2")]
    fn float8(table: &[f32; 256], bytes: &[u8], y: &mut [MaybeUninit<f32>]) {
        for (&b, v) in bytes.iter().zip(y) {
            v.write(table[usize::from(b)]);
        }
    }

    /// An 8-bit float format in groups of 32 values: each byte's value loaded from the table, eight to a register.
    /// Not the gather instruction: it is slow on the processors before it was fixed, and several times slower since
    /// the 2023 microcode that closed its leak on the ones after (measured: the plain loop was faster than it).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn table_groups(table: &[f32; 256], bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        for b in bytes.as_chunks::<32>().0 {
            let eight = |at: usize| {
                let v = |k: usize| table[usize::from(b[at + k])];
                _mm256_setr_ps(v(0), v(1), v(2), v(3), v(4), v(5), v(6), v(7))
            };
            emit([eight(0), eight(8), eight(16), eight(24)]);
        }
    }

    /// Defines `$name(bytes, emit)`: [`table_groups`] with the table of `$dtype`, for a fused dot product of its own.
    macro_rules! float8_format {
        ($name:ident, $dtype:expr) => {
            #[inline]
            #[target_feature(enable = "avx2")]
            fn $name(bytes: &[u8], emit: impl FnMut([__m256; 4])) {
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

    /// `float32`: the stored bytes are the values (GGUF and safetensors are little-endian, as x86 is).
    #[target_feature(enable = "avx2")]
    fn float32(bytes: &[u8], y: &mut [MaybeUninit<f32>]) {
        for (c, v) in bytes.as_chunks::<4>().0.iter().zip(y) {
            v.write(f32::from_le_bytes(*c));
        }
    }

    /// `float16`: the F16C instruction, which is exact, as the conversion is.
    #[target_feature(enable = "avx2,fma,f16c")]
    fn float16(bytes: &[u8], y: &mut [MaybeUninit<f32>]) {
        let (eights, rest) = bytes.as_chunks::<16>();
        let (y_eights, y_rest) = y.as_chunks_mut::<8>();
        for (c, v) in eights.iter().zip(y_eights) {
            store(v, 0, halves8(c, 0));
        }
        for (c, v) in rest.as_chunks::<2>().0.iter().zip(y_rest) {
            v.write(f16_to_f32(*c));
        }
    }

    /// `bfloat16`, see [`brains8`].
    #[target_feature(enable = "avx2")]
    fn bfloat16(bytes: &[u8], y: &mut [MaybeUninit<f32>]) {
        let (eights, rest) = bytes.as_chunks::<16>();
        let (y_eights, y_rest) = y.as_chunks_mut::<8>();
        for (c, v) in eights.iter().zip(y_eights) {
            store(v, 0, brains8(c, 0));
        }
        for (c, v) in rest.as_chunks::<2>().0.iter().zip(y_rest) {
            v.write(super::bf16_to_f32(*c));
        }
    }

    /// `float64`: each value rounded to the nearest f32, ties to even, as the definition's `as f32` rounds it. The
    /// compiler takes this loop four values at a time with the instruction of [`float64_groups`].
    #[target_feature(enable = "avx2")]
    fn float64(bytes: &[u8], y: &mut [MaybeUninit<f32>]) {
        for (c, v) in bytes.as_chunks::<8>().0.iter().zip(y) {
            v.write(f64::from_le_bytes(*c) as f32);
        }
    }

    /// `float64` in groups of 32 values: four doubles an instruction, which rounds as `as f32` does (to the
    /// nearest, ties to even: the rounding the processor is left in).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn float64_groups(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        for b in bytes.as_chunks::<256>().0 {
            let eight = |k: usize| {
                // SAFETY: `b` is 256 readable bytes and `64 * k + 64 <= 256`; the loads need no alignment.
                let (low, high) = unsafe {
                    (
                        _mm256_loadu_pd(b.as_ptr().add(64 * k).cast()),
                        _mm256_loadu_pd(b.as_ptr().add(64 * k + 32).cast()),
                    )
                };
                _mm256_set_m128(_mm256_cvtpd_ps(high), _mm256_cvtpd_ps(low))
            };
            emit([eight(0), eight(1), eight(2), eight(3)]);
        }
    }

    /// `float32` in groups of 32 values.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn float32_groups(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        for b in bytes.as_chunks::<128>().0 {
            // SAFETY: `b` is 128 readable bytes and `32 * k + 32 <= 128`; the load needs no alignment.
            emit(std::array::from_fn(|k| unsafe { _mm256_loadu_ps(b.as_ptr().add(32 * k).cast()) }));
        }
    }

    /// `float16` in groups of 32 values.
    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    fn float16_groups(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        for b in bytes.as_chunks::<64>().0 {
            emit(std::array::from_fn(|k| halves8(b, 16 * k)));
        }
    }

    /// `bfloat16` in groups of 32 values.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn bfloat16_groups(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        for b in bytes.as_chunks::<64>().0 {
            emit(std::array::from_fn(|k| brains8(b, 16 * k)));
        }
    }

    /// The eight half-precision floats at `b[at..at + 16]`, widened by the F16C instruction.
    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    fn halves8(b: &[u8], at: usize) -> __m256 {
        let bytes: &[u8; 16] = b[at..at + 16].try_into().expect("16 bytes");
        // SAFETY: `bytes` is 16 readable bytes; the load needs no alignment.
        _mm256_cvtph_ps(unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) })
    }

    /// The eight bfloat16 values at `b[at..at + 16]`: the 16 stored bits are the upper half of the
    /// f32, and the lower half is zero. A signalling NaN becomes the quiet NaN with the same payload,
    /// as in `crate::dtype::bf16_to_f32` (the `half` crate's conversion).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn brains8(b: &[u8], at: usize) -> __m256 {
        let bytes: &[u8; 16] = b[at..at + 16].try_into().expect("16 bytes");
        // SAFETY: `bytes` is 16 readable bytes; the load needs no alignment.
        let stored = unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) };
        let value = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(stored)));
        // A value is a NaN exactly when it is unordered with itself; the quiet bit is the top bit of
        // the fraction.
        let is_nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(value, value);
        let quiet_bit = _mm256_castsi256_ps(_mm256_set1_epi32(0x0040_0000));
        _mm256_or_ps(value, _mm256_and_ps(is_nan, quiet_bit))
    }

    /// The half-precision float at `b[at..at + 2]`, widened to f32 by the F16C instruction, in all
    /// eight lanes. It is the value `crate::quant::f16_at` gives (the conversion is exact, and
    /// `every_float16_value_converts_as_the_reference_does` compares all 65,536 inputs).
    ///
    /// All eight lanes are filled on purpose, also where one would do. Loading the two bytes into one
    /// lane leaves the others undefined, and the compiler then builds the value inside whatever
    /// register is at hand: it chose a running sum of the dot product, so that every block's scale
    /// waited for the previous block's sum. (Seen in the disassembly: a chain of 18 cycles a block.)
    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    fn f16_x8(b: &[u8], at: usize) -> __m256 {
        let bits = i16::from_le_bytes([b[at], b[at + 1]]);
        _mm256_cvtph_ps(_mm_set1_epi16(bits))
    }

    /// The half-precision float at `b[at..at + 2]` as an f32, see [`f16_x8`].
    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    fn f16_at(b: &[u8], at: usize) -> f32 {
        _mm256_cvtss_f32(f16_x8(b, at))
    }

    /// The eight bytes at `b[at..at + 8]`, each as an unsigned 32-bit integer.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn bytes8(b: &[u8], at: usize) -> __m256i {
        let bytes: &[u8; 8] = b[at..at + 8].try_into().expect("8 bytes");
        // SAFETY: `bytes` is 8 readable bytes, which is what this load reads; it needs no alignment.
        _mm256_cvtepu8_epi32(unsafe { _mm_loadl_epi64(bytes.as_ptr().cast()) })
    }

    /// The eight bytes at `b[at..at + 8]`, each as a signed 32-bit integer.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn signed_bytes8(b: &[u8], at: usize) -> __m256i {
        let bytes: &[u8; 8] = b[at..at + 8].try_into().expect("8 bytes");
        // SAFETY: `bytes` is 8 readable bytes, which is what this load reads; it needs no alignment.
        _mm256_cvtepi8_epi32(unsafe { _mm_loadl_epi64(bytes.as_ptr().cast()) })
    }

    /// Writes one vector of eight values to `y[at..at + 8]`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn store(y: &mut [MaybeUninit<f32>], at: usize, v: __m256) {
        let out: &mut [MaybeUninit<f32>; 8] = (&mut y[at..at + 8]).try_into().expect("8 values");
        // SAFETY: `out` is room for 8 f32 (`MaybeUninit<f32>` has the layout of `f32`), and writing
        // to uninitialised memory through a raw pointer is allowed; the store needs no alignment.
        unsafe { _mm256_storeu_ps(out.as_mut_ptr().cast::<f32>(), v) };
    }

    /// The low four bits of each integer.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn low4(v: __m256i) -> __m256i {
        _mm256_and_si256(v, _mm256_set1_epi32(0x0F))
    }

    /// Bits 4 to 7 of each integer, which holds a byte, moved down to bits 0 to 3.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn high4(v: __m256i) -> __m256i {
        _mm256_srli_epi32::<4>(v)
    }

    /// `legacy::dequant_q4_0`: `y = (code - 8) * d`. Of the block's 16 bytes, the low nibbles are
    /// values 0..16 and the high nibbles values 16..32.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn q4_0(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        let eight = _mm256_set1_epi32(8);
        for b in bytes.as_chunks::<18>().0 {
            let d = f16_x8(b, 0);
            let (first, second) = (bytes8(b, 2), bytes8(b, 10));
            let value = |code: __m256i| _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(code, eight)), d);
            emit([value(low4(first)), value(low4(second)), value(high4(first)), value(high4(second))]);
        }
    }

    /// `legacy::dequant_q4_1`: `y = code * d + m`, the multiplication and the addition each rounded, as the reference
    /// rounds them. The nibbles as Q4_0's.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn q4_1(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        for b in bytes.as_chunks::<20>().0 {
            let (d, m) = (f16_x8(b, 0), f16_x8(b, 2));
            let (first, second) = (bytes8(b, 4), bytes8(b, 12));
            let value = |code: __m256i| _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(code), d), m);
            emit([value(low4(first)), value(low4(second)), value(high4(first)), value(high4(second))]);
        }
    }

    /// `legacy::dequant_q5_1`: Q5_0's five-bit codes (the fifth bits at byte 4, the nibbles at byte 8), and
    /// `y = code * d + m` as Q4_1's.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn q5_1(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        let mask = _mm_set1_epi8(0x0F);
        for b in bytes.as_chunks::<24>().0 {
            let (d, m) = (f16_x8(b, 0), f16_x8(b, 2));
            let qs = load16(b, 8);
            let low_bits = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(qs), mask), _mm_and_si128(qs, mask));
            let fifth = spread_bits(_mm256_set1_epi32(u32_at(b, 4) as i32), 0x10);
            let codes = widen(_mm256_or_si256(low_bits, fifth));
            let value = |code: __m256i| _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(code), d), m);
            emit([value(codes[0]), value(codes[1]), value(codes[2]), value(codes[3])]);
        }
    }

    /// The entries of a table of 16 small integers for eight 4-bit codes, as f32 (exactly): the table's two halves
    /// are each picked from by the code's low three bits, and its fourth bit chooses between them.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn table_values(table: &[i8; 16], code: __m256i) -> __m256 {
        let table: [f32; 16] = std::array::from_fn(|i| f32::from(table[i]));
        // SAFETY: `table` is 16 readable f32; the loads need no alignment.
        let (low, high) = unsafe { (_mm256_loadu_ps(table.as_ptr()), _mm256_loadu_ps(table.as_ptr().add(8))) };
        let (first, last) = (_mm256_permutevar8x32_ps(low, code), _mm256_permutevar8x32_ps(high, code));
        let upper = _mm256_cmpgt_epi32(code, _mm256_set1_epi32(7));
        _mm256_blendv_ps(first, last, _mm256_castsi256_ps(upper))
    }

    /// `KVALUES_FP4`'s entries for eight codes ([`table_values`]).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn fp4_values(code: __m256i) -> __m256 {
        table_values(&KVALUES_FP4, code)
    }

    /// `small::dequant_mxfp4`: `y = KVALUES_FP4[code] * e8m0_half(e)`. Of the block's 16 code bytes, the low nibbles
    /// are values 0..16 and the high nibbles values 16..32, as Q4_0's.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn mxfp4(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        for b in bytes.as_chunks::<17>().0 {
            let d = _mm256_set1_ps(e8m0_half(b[0]));
            let (first, second) = (bytes8(b, 1), bytes8(b, 9));
            // The table value first, then the scale: the reference's operand order.
            let value = |code: __m256i| _mm256_mul_ps(fp4_values(code), d);
            emit([value(low4(first)), value(low4(second)), value(high4(first)), value(high4(second))]);
        }
    }

    /// `small::dequant_nvfp4`: four groups of 16 values, each with its scale `ue4m3_half(d[s])`; of a group's eight
    /// bytes, the low nibbles are its values 0..8 and the high nibbles its values 8..16. 32 values are two groups.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn nvfp4(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        let halves = ue4m3_halves();
        for b in bytes.as_chunks::<36>().0 {
            for pair in 0..2 {
                let (s0, s1) = (2 * pair, 2 * pair + 1);
                let (d0, d1) = (_mm256_set1_ps(halves[usize::from(b[s0])]), _mm256_set1_ps(halves[usize::from(b[s1])]));
                let (g0, g1) = (bytes8(b, 4 + 8 * s0), bytes8(b, 4 + 8 * s1));
                let value = |code: __m256i, d: __m256| _mm256_mul_ps(fp4_values(code), d);
                emit([value(low4(g0), d0), value(high4(g0), d0), value(low4(g1), d1), value(high4(g1), d1)]);
            }
        }
    }

    /// The four bits `value` where the bit of `bits` is set: bit `i` of `bits` decides byte `i` of the
    /// result, which is `value` or 0.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn spread_bits(bits: __m256i, value: i8) -> __m256i {
        // `bits` holds the 32 bits in each of its eight 32-bit lanes. Byte i of the result first gets
        // a copy of the byte that holds bit i ...
        let byte_of = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
        );
        let copies = _mm256_shuffle_epi8(bits, byte_of);
        // ... and keeps its own bit of it.
        let own_bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
        let set = _mm256_cmpeq_epi8(_mm256_and_si256(copies, own_bit), own_bit);
        _mm256_and_si256(set, _mm256_set1_epi8(value))
    }

    /// 32 signed bytes as four vectors of eight 32-bit integers, in order.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn widen(v: __m256i) -> [__m256i; 4] {
        let (low, high) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        [
            _mm256_cvtepi8_epi32(low),
            _mm256_cvtepi8_epi32(_mm_srli_si128::<8>(low)),
            _mm256_cvtepi8_epi32(high),
            _mm256_cvtepi8_epi32(_mm_srli_si128::<8>(high)),
        ]
    }

    /// The 16 bytes at `b[at..at + 16]`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn load16(b: &[u8], at: usize) -> __m128i {
        let bytes: &[u8; 16] = b[at..at + 16].try_into().expect("16 bytes");
        // SAFETY: `bytes` is 16 readable bytes; the load needs no alignment.
        unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
    }

    /// The 32 bytes at `b[at..at + 32]`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn load32(b: &[u8], at: usize) -> __m256i {
        let bytes: &[u8; 32] = b[at..at + 32].try_into().expect("32 bytes");
        // SAFETY: `bytes` is 32 readable bytes; the load needs no alignment.
        unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) }
    }

    /// The low and the high four bits of each of 32 bytes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn nibbles(v: __m256i) -> (__m256i, __m256i) {
        let mask = _mm256_set1_epi8(0x0F);
        // There is no 8-bit shift; the 16-bit one lets bits of the neighbouring byte in, and the
        // mask removes them.
        (_mm256_and_si256(v, mask), _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask))
    }

    /// `legacy::dequant_q5_0`: as Q4_0 with a fifth bit per value, bit `i` of `qh` for value `i`,
    /// and `y = (code - 16) * d`. The 32 values `code - 16` are put together as signed bytes.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn q5_0(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        let mask = _mm_set1_epi8(0x0F);
        for b in bytes.as_chunks::<22>().0 {
            let d = f16_x8(b, 0);
            let qs = load16(b, 6);
            // Values 0..16 are the low nibbles and values 16..32 the high nibbles.
            let low_bits = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(qs), mask), _mm_and_si128(qs, mask));
            let fifth = spread_bits(_mm256_set1_epi32(u32_at(b, 2) as i32), 0x10);
            let codes = _mm256_sub_epi8(_mm256_or_si256(low_bits, fifth), _mm256_set1_epi8(16));
            emit(widen(codes).map(|code| _mm256_mul_ps(_mm256_cvtepi32_ps(code), d)));
        }
    }

    /// `legacy::dequant_q8_0`: `y = code * d` with signed 8-bit codes.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn q8_0(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        for b in bytes.as_chunks::<34>().0 {
            let d = f16_x8(b, 0);
            emit(std::array::from_fn(|k| _mm256_mul_ps(_mm256_cvtepi32_ps(signed_bytes8(b, 2 + 8 * k)), d)));
        }
    }

    /// `legacy::dequant_q8_1`: `y = code * d`, Q8_0's values four bytes into a block of 36 (after `d`, a second
    /// half-float that the values do not use).
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn q8_1(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        for b in bytes.as_chunks::<36>().0 {
            let d = f16_x8(b, 0);
            emit(std::array::from_fn(|k| _mm256_mul_ps(_mm256_cvtepi32_ps(signed_bytes8(b, 4 + 8 * k)), d)));
        }
    }

    /// `kquants::dequant_q8_k`: `y = d * code`, a float32 scale and 256 signed 8-bit codes (the sums after them are
    /// not values).
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn q8_k(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        for b in bytes.as_chunks::<292>().0 {
            let d = _mm256_set1_ps(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            for group in 0..8 {
                emit(std::array::from_fn(|k| {
                    _mm256_mul_ps(d, _mm256_cvtepi32_ps(signed_bytes8(b, 4 + 32 * group + 8 * k)))
                }));
            }
        }
    }

    /// 32 values `scale * code - offset`: the multiplication, then the subtraction, each rounded, as
    /// in the reference.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn scaled_minus(codes: [__m256i; 4], scale: f32, offset: f32) -> [__m256; 4] {
        let (scale, offset) = (_mm256_set1_ps(scale), _mm256_set1_ps(offset));
        codes.map(|code| _mm256_sub_ps(_mm256_mul_ps(scale, _mm256_cvtepi32_ps(code)), offset))
    }

    /// `kquants::dequant_q4_k`: four pairs of sub-blocks of 32 values; of each byte the low nibble
    /// belongs to the first sub-block of its pair and the high nibble to the second.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn q4_k(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        for b in bytes.as_chunks::<144>().0 {
            let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
            let sc = &b[4..16];
            for j in 0..4 {
                let (s1, m1) = scale_min_k4(2 * j, sc);
                let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                let qs: [__m256i; 4] = std::array::from_fn(|k| bytes8(b, 16 + 32 * j + 8 * k));
                emit(scaled_minus(qs.map(|q| low4(q)), d * f32::from(s1), dmin * f32::from(m1)));
                emit(scaled_minus(qs.map(|q| high4(q)), d * f32::from(s2), dmin * f32::from(m2)));
            }
        }
    }

    /// `kquants::dequant_q5_k`: as Q4_K with a fifth bit per value. Byte `l` of `qh` holds the
    /// fifth bits of value `l` of all eight sub-blocks, sub-block `s` in bit `s`. The codes are put
    /// together as bytes (0 to 31, so reading them as signed in [`widen`] changes nothing).
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn q5_k(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        let sixteen = _mm256_set1_epi8(16);
        for b in bytes.as_chunks::<176>().0 {
            let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
            let sc = &b[4..16];
            let qh = load32(b, 16);
            for j in 0..4 {
                let (s1, m1) = scale_min_k4(2 * j, sc);
                let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                let (low, high) = nibbles(load32(b, 48 + 32 * j));
                // 16 where bit `sub_block` of the qh byte is set, 0 elsewhere.
                let fifth = |sub_block: usize| {
                    let bit = _mm256_set1_epi8((1u8 << sub_block) as i8);
                    _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bit), bit), sixteen)
                };
                let low = widen(_mm256_add_epi8(low, fifth(2 * j)));
                let high = widen(_mm256_add_epi8(high, fifth(2 * j + 1)));
                emit(scaled_minus(low, d * f32::from(s1), dmin * f32::from(m1)));
                emit(scaled_minus(high, d * f32::from(s2), dmin * f32::from(m2)));
            }
        }
    }

    /// `kquants::dequant_q6_k`: two halves of 128 values. In each, four groups of 32 six-bit codes:
    /// the low four bits from the nibbles of two runs of `ql`, the high two from the four bit pairs
    /// of a byte of `qh`. `y = (d * scale) * (code - 32)`, one scale per 16 values. The 32 values
    /// `code - 32` of a group are put together as signed bytes.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn q6_k(bytes: &[u8], mut emit: impl FnMut([__m256; 4])) {
        // Bits 4 and 5 of a byte: where the two high bits of a code go.
        let top = _mm256_set1_epi8(0x30);
        let thirty_two = _mm256_set1_epi8(32);
        for b in bytes.as_chunks::<210>().0 {
            let d = f16_at(b, 208);
            for n in 0..2 {
                let (low_a, high_a) = nibbles(load32(b, 64 * n));
                let (low_b, high_b) = nibbles(load32(b, 64 * n + 32));
                let qh = load32(b, 128 + 32 * n);
                // Bit pair g of every qh byte (bits 2g and 2g + 1), moved to bits 4 and 5. The 16-bit
                // shifts let bits of the neighbouring byte in, and the mask removes them.
                let pairs = [
                    _mm256_and_si256(_mm256_slli_epi16::<4>(qh), top),
                    _mm256_and_si256(_mm256_slli_epi16::<2>(qh), top),
                    _mm256_and_si256(qh, top),
                    _mm256_and_si256(_mm256_srli_epi16::<2>(qh), top),
                ];
                // q1, q2, q3, q4 of the reference, in the order of the values they produce: the low
                // nibbles of the two runs, then their high nibbles.
                let lows = [low_a, low_b, high_a, high_b];
                for g in 0..4 {
                    let codes = _mm256_sub_epi8(_mm256_or_si256(lows[g], pairs[g]), thirty_two);
                    let codes = widen(codes);
                    emit(std::array::from_fn(|k| {
                        let scale = d * f32::from(i8_at(b, 192 + 8 * n + 2 * g + k / 2));
                        _mm256_mul_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(codes[k]))
                    }));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::dequantize_into;

    /// Bytes that exercise every bit position: an LCG, so the test repeats exactly.
    fn noise(seed: u64, n: usize) -> Vec<u8> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (state >> 56) as u8
            })
            .collect()
    }

    /// The reference: element by element for the float types, block by block through the table.
    fn reference(dtype: DTypeId, bytes: &[u8]) -> Vec<f32> {
        let mut out = Vec::new();
        match dtype {
            DTypeId::Float32 => out.extend(bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c))),
            DTypeId::Float16 => out.extend(bytes.as_chunks::<2>().0.iter().map(|c| f16_to_f32(*c))),
            DTypeId::Bfloat16 => out.extend(bytes.as_chunks::<2>().0.iter().map(|c| bf16_to_f32(*c))),
            DTypeId::Float8E4m3fn => out.extend(bytes.iter().map(|&b| crate::dtype::f8_e4m3_to_f32(b))),
            DTypeId::Float64 => out.extend(bytes.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c) as f32)),
            // The other 8-bit floats, by the definition of each code (a code that is no number is a NaN).
            other if other.info().kind == crate::dtype::DTypeKind::Float => out.extend(
                bytes.iter().map(|&b| crate::dtype::small_float_to_f32(other, b).expect("an 8-bit float format")),
            ),
            _ => dequantize_into(dtype, bytes, &mut out).unwrap(),
        }
        out
    }

    const FAST: [DTypeId; 41] = [
        DTypeId::Float32,
        DTypeId::Float16,
        DTypeId::Bfloat16,
        DTypeId::GgmlQ4_0,
        DTypeId::GgmlQ5_0,
        DTypeId::GgmlQ8_0,
        DTypeId::GgmlQ4K,
        DTypeId::GgmlQ5K,
        DTypeId::GgmlQ6K,
        DTypeId::GgmlMxfp4,
        DTypeId::GgmlNvfp4,
        DTypeId::Float8E4m3fn,
        DTypeId::GgmlQ4_1,
        DTypeId::GgmlQ5_1,
        DTypeId::GgmlQ2K,
        DTypeId::GgmlQ3K,
        DTypeId::GgmlIq2Xxs,
        DTypeId::GgmlIq2Xs,
        DTypeId::GgmlIq2S,
        DTypeId::GgmlIq3Xxs,
        DTypeId::GgmlIq3S,
        DTypeId::GgmlIq1S,
        DTypeId::GgmlIq1M,
        DTypeId::GgmlIq4Nl,
        DTypeId::GgmlIq4Xs,
        DTypeId::GgmlTq1_0,
        DTypeId::GgmlTq2_0,
        DTypeId::GgmlQ1_0,
        DTypeId::GgmlQ2_0,
        DTypeId::GgmlPrismPq2_0,
        DTypeId::GgmlPrismPtq1_0,
        DTypeId::GgmlPrismPq1_0,
        DTypeId::GgmlPrismPq2_0m,
        DTypeId::Float64,
        DTypeId::GgmlQ8_1,
        DTypeId::GgmlQ8K,
        DTypeId::Float8E5m2,
        DTypeId::Float8E4m3fnuz,
        DTypeId::Float8E5m2fnuz,
        DTypeId::Float8E4m3b11fnuz,
        DTypeId::Float8E8m0fnu,
    ];

    #[test]
    fn every_fast_path_gives_the_bits_of_the_reference() {
        for (i, dtype) in FAST.into_iter().enumerate() {
            let (unit, _) = geometry(dtype).unwrap();
            // 1,001 units: not a multiple of any vector width, so the tails are exercised too, and
            // enough random blocks to meet every code with every position.
            let bytes = noise(i as u64 + 1, unit * 1001);
            let mut got = vec![1.0f32];
            assert!(to_f32(dtype, &bytes, &mut got), "{dtype:?}");
            let want = reference(dtype, &bytes);
            assert_eq!(got[0], 1.0, "{dtype:?}: appends");
            assert_eq!(got.len() - 1, want.len(), "{dtype:?}");
            // The first difference only: a failure should not print two thousand numbers. The random blocks hold
            // scales that are not numbers: those values are NaNs in both (`crate::same`).
            let differs = got[1..].iter().zip(&want).position(|(&g, &w)| !crate::same(g, w));
            if let Some(i) = differs {
                panic!(
                    "{dtype:?}: value {i} is {:#010x}, the reference gives {:#010x}",
                    got[1 + i].to_bits(),
                    want[i].to_bits()
                );
            }
        }
    }

    /// The fused dot products are `dot::dot` of the reference's values: the plain-Rust definition
    /// of the dot product on the plain-Rust decoders.
    #[test]
    fn the_fused_dot_products_give_the_bits_of_dequantise_then_dot() {
        if dot_rows_implementation().is_none() {
            return; // A CPU without the fused path: `dot_rows` returns false, checked below.
        }
        // 1,024 values a row: 32 groups of the dot product, and four blocks of the K formats.
        const COLS: usize = 1024;
        const ROWS: usize = 5;
        for (i, dtype) in FAST.into_iter().enumerate() {
            let (unit, elements) = geometry(dtype).unwrap();
            let row_bytes = unit * COLS / elements;
            for seed in 0..40 {
                let mut bytes = noise(1000 * i as u64 + seed, ROWS * row_bytes);
                if matches!(dtype, DTypeId::Float32 | DTypeId::Float16 | DTypeId::Bfloat16 | DTypeId::Float64) {
                    // Random bits are mostly huge numbers whose sum is a NaN at once. Keep the
                    // exponents small (the top byte of each value), so that the sums are compared.
                    for value in bytes.chunks_exact_mut(unit) {
                        value[unit - 1] = 0x3C + (value[unit - 1] & 0x83);
                    }
                }
                if geometry(dtype) == Some((1, 1)) {
                    // The 8-bit floats: no code that is not a number (the largest exponents, and 0x80 where there
                    // is no negative zero), and E8M0's powers of two near 1, so that the sums are compared.
                    for b in bytes.iter_mut() {
                        *b = if dtype == DTypeId::Float8E8m0fnu { 124 + *b % 8 } else { *b & 0xBF };
                        if *b == 0x80 {
                            *b = 0;
                        }
                    }
                }
                if dtype == DTypeId::GgmlQ8K {
                    // Its scale is a float32, the first four bytes of a block: a small exponent for it too.
                    for block in bytes.chunks_exact_mut(unit) {
                        block[3] = 0x3C + (block[3] & 0x83);
                    }
                }
                if dtype == DTypeId::GgmlMxfp4 {
                    // An E8M0 scale byte is a power of two up to 2^127: keep them near 1 for the same reason.
                    for block in bytes.chunks_exact_mut(unit) {
                        block[0] = 124 + (block[0] & 7);
                    }
                }
                let x: Vec<f32> = noise(77 + seed, COLS).iter().map(|&b| (f32::from(b) - 127.0) / 64.0).collect();
                let mut got = [0.0f32; ROWS];
                assert!(dot_rows(dtype, &bytes, &x, &mut got), "{dtype:?}: a fused path");
                for (r, row) in bytes.chunks_exact(row_bytes).enumerate() {
                    let want = crate::dot::dot_reference(&reference(dtype, row), &x);
                    // A row with a scale that is not a number sums to a NaN in both (`crate::same`).
                    assert!(
                        crate::same(got[r], want),
                        "{dtype:?} seed {seed} row {r}: {} ({:#010x}) against {want} ({:#010x})",
                        got[r],
                        got[r].to_bits(),
                        want.to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn the_fused_dot_products_decline_what_they_do_not_cover() {
        let x = vec![1.0f32; 64];
        let mut out = [7.0f32; 2];
        // 48 values a row: not a whole number of the dot product's 32 lanes.
        assert!(!dot_rows(DTypeId::Float32, &[0; 2 * 4 * 48], &x[..48], &mut out));
        // The row length disagrees with `x`, a broken block, a dtype without a fast path, no rows.
        assert!(!dot_rows(DTypeId::GgmlQ8_0, &[0; 2 * 34], &x, &mut out));
        assert!(!dot_rows(DTypeId::GgmlQ8_0, &[0; 2 * 68 + 1], &x, &mut out));
        assert!(!dot_rows(DTypeId::Float6E2m3fn, &[0; 2 * 64], &x, &mut out));
        assert!(!dot_rows(DTypeId::GgmlQ8_0, &[], &x, &mut []));
        assert_eq!(out, [7.0, 7.0]);
    }

    #[test]
    fn every_float16_value_converts_as_the_reference_does() {
        // All 65,536 bit patterns, including subnormals, infinities and every NaN.
        let bytes: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        let mut got = Vec::new();
        assert!(to_f32(DTypeId::Float16, &bytes, &mut got));
        for (h, (g, w)) in got.iter().zip(reference(DTypeId::Float16, &bytes)).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "float16 bits {h:#06x}");
        }
    }

    #[test]
    fn halves_convert_as_their_own_method_does() {
        let src: Vec<half::f16> = (0..=u16::MAX).step_by(7).map(half::f16::from_bits).collect();
        let mut out = vec![0.0f32; src.len()];
        halves_to_f32(&src, &mut out);
        assert!(src.iter().zip(&out).all(|(h, v)| h.to_f32().to_bits() == v.to_bits()));
        // The shorter slice decides.
        let mut short = [9.0f32; 3];
        halves_to_f32(&src[..2], &mut short);
        assert_eq!(short[2], 9.0);
    }

    #[test]
    fn value_counts_are_those_of_the_geometry() {
        for dtype in FAST {
            let (unit_bytes, unit_values) = geometry(dtype).unwrap();
            for units in [0, 1, 7, 28] {
                assert_eq!(value_count(dtype, units * unit_bytes), Some(units * unit_values), "{dtype:?}");
            }
            // A byte past whole units (none for F8_E4M3, a byte a value: every length is whole).
            if unit_bytes > 1 {
                assert_eq!(value_count(dtype, 5 * unit_bytes + 1), None, "{dtype:?}");
            }
        }
        assert_eq!(value_count(DTypeId::Float6E2m3fn, 36), None);
    }

    #[test]
    fn other_dtypes_and_wrong_lengths_are_left_to_the_caller() {
        let mut out = vec![5.0];
        assert!(!to_f32(DTypeId::Float6E2m3fn, &[0; 36], &mut out));
        assert!(!to_f32(DTypeId::GgmlQ8_0, &[0; 33], &mut out));
        assert!(!to_f32(DTypeId::Float16, &[0; 3], &mut out));
        assert_eq!(out, [5.0]);
    }
}
