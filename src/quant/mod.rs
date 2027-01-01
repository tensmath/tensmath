//! # Dequantising GGUF's block formats
//!
//! Quantised GGUF files store most model weights in small integers plus a few floating-point scales, in fixed-size
//! **blocks**. A block holds a group of consecutive elements together with the scales needed to decode them. For
//! example, a Q8_0 block is 34 bytes holding 32 elements:
//!
//! ```text
//!   Q8_0 block:  [ d: f16 ][ q0 q1 ... q31: i8 ]        element i = q_i * d
//! ```
//!
//! The larger formats (the "K-quants" such as Q4_K, and the "IQ" formats) use 256-element
//! super-blocks with several levels of scales, and the IQ formats also look values up in shared
//! tables ("grids") of common patterns.
//!
//! *Dequantising* turns blocks back into f32 values. This module does that for every block type
//! GGUF defines, and the PrismML fork's.
//!
//! ## How the code relates to the formats' definitions
//!
//! The functions here transcribe the formats' reference dequantisers line by line, keeping their variable names,
//! so the two can be read side by side; tests/dequant_oracle.rs checks them against the reference Python decoder.
//! The lookup tables come from [`crate::generated::ggml_tables`].
//!
//! These functions compute in f32, **in the same order of operations as the reference C dequantisers**, so each
//! block decodes to exactly the values its format defines, bit for bit. (The Python decoder computes in 64-bit
//! floats, and agrees after rounding to f32.)
//!
//! | file | formats |
//! |---|---|
//! | [`legacy`] | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1 (32-element blocks) |
//! | [`kquants`] | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K (256-element super-blocks) |
//! | [`iquants`] | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS |
//! | [`small`] | TQ1_0, TQ2_0 (ternary), MXFP4, NVFP4 (4-bit floats), Q1_0, Q2_0 |
//! | [`prism`] | PQ2_0, PTQ1_0, PQ1_0, PQ2_0M (the PrismML fork's own) |
//! | [`correct`] | rows written with each value corrected for the errors already made in its row (IQ4_NL, Q2_0), and Q2_0 with an importance matrix |
//! | [`encode`] | the other direction, for 21 of the formats: float32 values to blocks, as the reference writes them |
//!
//! Each of those files has one function a format, `dequant_<format>(block, out)`: `block` is one block's bytes and
//! `out` room for its values, exactly (the sizes are the format's, in each function's description), and less of
//! either is a panic. [`dequantize`] and [`dequantize_into`] check the sizes and call them for whole tensors.
//!
//! ## Speed
//!
//! These are the *reference* implementations: plain and easy to check against the formats' definitions. `simd.rs` (not
//! part of the API: [`crate::dtype::to_f32`] and [`crate::linear`] call it) decodes whole rows with the CPU's vector
//! instructions, every format on x86-64 with AVX2 and on AArch64; its results are the reference's, bit for bit. A
//! kernel written elsewhere, for a GPU say, can be tested against these in the same way.

// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c dequantize_row_*: the decoders. The reference Python decoder
// is gguf-py, at the same commit.
//
// The decoders index arrays with loop counters (`for j in 0..16 { y[j] = ... qs[j] ... }`) instead of
// iterators, because that keeps them line-for-line comparable with ggml's C code. Readability against it matters
// more here than the iterator style clippy prefers.
#![allow(clippy::needless_range_loop)]

// These three may hold `unsafe` code (AVX2 and NEON; see the crate docs, "Unsafe code").
#[allow(unsafe_code)]
pub(crate) mod codes;
#[allow(unsafe_code)]
pub mod correct;
pub mod encode;
pub mod iquants;
pub mod kquants;
pub mod legacy;
pub mod prism;
#[allow(unsafe_code)]
pub(crate) mod simd;
pub mod small;

use crate::dtype::DTypeId;
use crate::error::{Error, Result};

/// A function that dequantises one block: `block` is exactly the block's bytes, and `out` exactly its
/// elements. The caller guarantees both lengths.
type BlockFn = fn(block: &[u8], out: &mut [f32]);

/// One block format: its dtype, its geometry, and the function that decodes it.
struct BlockFormat {
    dtype: DTypeId,
    elements: usize,
    bytes: usize,
    decode: BlockFn,
}

/// Every block format, with the decoder for each. The geometry is repeated here so the decoders can
/// use fixed sizes; a test checks it against the generated registry.
const FORMATS: &[BlockFormat] = &[
    BlockFormat { dtype: DTypeId::GgmlQ4_0, elements: 32, bytes: 18, decode: legacy::dequant_q4_0 },
    BlockFormat { dtype: DTypeId::GgmlQ4_1, elements: 32, bytes: 20, decode: legacy::dequant_q4_1 },
    BlockFormat { dtype: DTypeId::GgmlQ5_0, elements: 32, bytes: 22, decode: legacy::dequant_q5_0 },
    BlockFormat { dtype: DTypeId::GgmlQ5_1, elements: 32, bytes: 24, decode: legacy::dequant_q5_1 },
    BlockFormat { dtype: DTypeId::GgmlQ8_0, elements: 32, bytes: 34, decode: legacy::dequant_q8_0 },
    BlockFormat { dtype: DTypeId::GgmlQ8_1, elements: 32, bytes: 36, decode: legacy::dequant_q8_1 },
    BlockFormat { dtype: DTypeId::GgmlQ2K, elements: 256, bytes: 84, decode: kquants::dequant_q2_k },
    BlockFormat { dtype: DTypeId::GgmlQ3K, elements: 256, bytes: 110, decode: kquants::dequant_q3_k },
    BlockFormat { dtype: DTypeId::GgmlQ4K, elements: 256, bytes: 144, decode: kquants::dequant_q4_k },
    BlockFormat { dtype: DTypeId::GgmlQ5K, elements: 256, bytes: 176, decode: kquants::dequant_q5_k },
    BlockFormat { dtype: DTypeId::GgmlQ6K, elements: 256, bytes: 210, decode: kquants::dequant_q6_k },
    BlockFormat { dtype: DTypeId::GgmlQ8K, elements: 256, bytes: 292, decode: kquants::dequant_q8_k },
    BlockFormat { dtype: DTypeId::GgmlIq2Xxs, elements: 256, bytes: 66, decode: iquants::dequant_iq2_xxs },
    BlockFormat { dtype: DTypeId::GgmlIq2Xs, elements: 256, bytes: 74, decode: iquants::dequant_iq2_xs },
    BlockFormat { dtype: DTypeId::GgmlIq2S, elements: 256, bytes: 82, decode: iquants::dequant_iq2_s },
    BlockFormat { dtype: DTypeId::GgmlIq3Xxs, elements: 256, bytes: 98, decode: iquants::dequant_iq3_xxs },
    BlockFormat { dtype: DTypeId::GgmlIq3S, elements: 256, bytes: 110, decode: iquants::dequant_iq3_s },
    BlockFormat { dtype: DTypeId::GgmlIq1S, elements: 256, bytes: 50, decode: iquants::dequant_iq1_s },
    BlockFormat { dtype: DTypeId::GgmlIq1M, elements: 256, bytes: 56, decode: iquants::dequant_iq1_m },
    BlockFormat { dtype: DTypeId::GgmlIq4Nl, elements: 32, bytes: 18, decode: iquants::dequant_iq4_nl },
    BlockFormat { dtype: DTypeId::GgmlIq4Xs, elements: 256, bytes: 136, decode: iquants::dequant_iq4_xs },
    BlockFormat { dtype: DTypeId::GgmlTq1_0, elements: 256, bytes: 54, decode: small::dequant_tq1_0 },
    BlockFormat { dtype: DTypeId::GgmlTq2_0, elements: 256, bytes: 66, decode: small::dequant_tq2_0 },
    BlockFormat { dtype: DTypeId::GgmlMxfp4, elements: 32, bytes: 17, decode: small::dequant_mxfp4 },
    BlockFormat { dtype: DTypeId::GgmlNvfp4, elements: 64, bytes: 36, decode: small::dequant_nvfp4 },
    BlockFormat { dtype: DTypeId::GgmlQ1_0, elements: 128, bytes: 18, decode: small::dequant_q1_0 },
    BlockFormat { dtype: DTypeId::GgmlQ2_0, elements: 64, bytes: 18, decode: small::dequant_q2_0 },
    BlockFormat { dtype: DTypeId::GgmlPrismPq2_0, elements: 128, bytes: 34, decode: prism::dequant_pq2_0 },
    BlockFormat { dtype: DTypeId::GgmlPrismPtq1_0, elements: 128, bytes: 28, decode: prism::dequant_ptq1_0 },
    BlockFormat { dtype: DTypeId::GgmlPrismPq1_0, elements: 64, bytes: 10, decode: prism::dequant_pq1_0 },
    BlockFormat { dtype: DTypeId::GgmlPrismPq2_0m, elements: 128, bytes: 36, decode: prism::dequant_pq2_0m },
];

/// The values in `byte_len` bytes of `dtype`, if they are whole blocks (or whole values), for the formats that
/// hold weights: the floats of 8 bits and more, and the block formats of this module. `None` for any other format,
/// where [`DTypeId::values_in`] counts every format's values.
pub fn value_count(dtype: DTypeId, byte_len: usize) -> Option<usize> {
    simd::value_count(dtype, byte_len).or_else(|| {
        let f = format_of(dtype)?;
        byte_len.is_multiple_of(f.bytes).then_some(byte_len / f.bytes * f.elements)
    })
}

fn format_of(dtype: DTypeId) -> Option<&'static BlockFormat> {
    FORMATS.iter().find(|f| f.dtype == dtype)
}

/// True if this module can dequantise `dtype`.
pub fn is_supported(dtype: DTypeId) -> bool {
    format_of(dtype).is_some()
}

/// Dequantises whole blocks of `dtype` from `data`, appending the f32 values to `out`.
///
/// Blocks run along the innermost axis, so the values come out in the tensor's
/// ordinary row-major order.
///
/// NVFP4 note: an NVFP4 tensor also has a separate per-tensor F32 scale, stored as the tensor
/// `<name>.scale`. The values returned here are before that scale is
/// applied; the caller multiplies by it.
///
/// # Errors
///
/// [`Error::Unsupported`] if `dtype` is not a block type this module knows, or `data` is not a whole
/// number of blocks.
pub fn dequantize_into(dtype: DTypeId, data: &[u8], out: &mut Vec<f32>) -> Result<()> {
    let unsupported = |detail: String| Error::Unsupported { detail };
    let format = format_of(dtype).ok_or_else(|| unsupported(format!("{} is not a ggml block type", dtype.name())))?;
    if !data.len().is_multiple_of(format.bytes) {
        return Err(unsupported(format!(
            "{} bytes is not a whole number of {}-byte {} blocks",
            data.len(),
            format.bytes,
            dtype.name()
        )));
    }
    let start = out.len();
    out.resize(start + data.len() / format.bytes * format.elements, 0.0);
    for (block, values) in data.chunks_exact(format.bytes).zip(out[start..].chunks_exact_mut(format.elements)) {
        (format.decode)(block, values);
    }
    Ok(())
}

/// [`dequantize_into`] into a new vector.
///
/// # Errors
///
/// As for [`dequantize_into`].
pub fn dequantize(dtype: DTypeId, data: &[u8]) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    dequantize_into(dtype, data, &mut out)?;
    Ok(out)
}

// ---- Little-endian loads used by every decoder (f16, f32, u16, u32, i8) ----

/// `f16(b, o)`: the IEEE half-precision float at byte offset `o`, widened to f32.
#[inline]
pub(crate) fn f16_at(b: &[u8], o: usize) -> f32 {
    crate::dtype::f16_to_f32([b[o], b[o + 1]])
}

/// `f32(b, o)`: the f32 at byte offset `o`.
#[inline]
fn f32_at(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// `u16(b, o)`.
#[inline]
fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

/// `u32(b, o)`.
#[inline]
pub(crate) fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// `i8(b, o)`: the byte at `o` read as a signed integer.
#[inline]
fn i8_at(b: &[u8], o: usize) -> i8 {
    b[o] as i8
}

/// `grid(name, i)` for the u64 grids: entry `i`, as its eight little-endian bytes.
#[inline]
fn grid8(table: &[u64], i: usize) -> [u8; 8] {
    table[i].to_le_bytes()
}

/// `grid(name, i)` for the u32 grids: entry `i`, as its four little-endian bytes.
#[inline]
fn grid4(table: &[u32], i: usize) -> [u8; 4] {
    table[i].to_le_bytes()
}

/// Whether [`quantize_into`] writes blocks of `dtype`.
pub fn can_quantize(dtype: DTypeId) -> bool {
    encode::encoder(dtype).is_some()
}

/// Quantises f32 values to blocks of `dtype`, appending their bytes to `out`.
///
/// Each block is written as its format's reference quantiser writes it with no importance matrix: Q4_0, Q4_1, Q5_0,
/// Q5_1, Q8_0, Q2_K to Q6_K, IQ4_NL, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ1_M, TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0 and Q2_0
/// ([`encode`], which has one function a format and the two places it departs from the reference). IQ2_XXS, IQ2_XS and
/// IQ1_S are written only with an importance matrix ([`quantize_weighted_into`]); Q8_1, Q8_K and the PrismML fork's
/// formats are not written by the reference quantisers.
///
/// Blocks are independent, so a row is written as its blocks in turn; long inputs are spread over the thread pool,
/// which changes no byte.
///
/// # Errors
///
/// [`Error::Unsupported`] if `dtype` is not written here ([`can_quantize`]), or `values` is not a whole number of
/// blocks.
pub fn quantize_into(dtype: DTypeId, values: &[f32], out: &mut Vec<u8>) -> Result<()> {
    let unsupported = |detail: String| Error::Unsupported { detail };
    let Some((elements, bytes, encode)) = encode::encoder(dtype) else {
        return Err(unsupported(format!("quantising to {} is not implemented", dtype.name())));
    };
    if !values.len().is_multiple_of(elements) {
        return Err(unsupported(format!("{} values are not whole blocks of {}", values.len(), dtype.name())));
    }
    let blocks = values.len() / elements;
    let start = out.len();
    out.resize(start + blocks * bytes, 0);
    let written = &mut out[start..];
    // Chunks of whole blocks, a few thousand values each: enough work to be worth a thread.
    let per_chunk = (4096 / elements).max(1);
    let encode_chunk = |c: usize, chunk: &mut [u8]| {
        let first = c * per_chunk;
        for (i, block) in chunk.chunks_exact_mut(bytes).enumerate() {
            let at = (first + i) * elements;
            encode(&values[at..at + elements], block);
        }
    };
    if blocks > per_chunk {
        crate::pool::global().for_each_chunk_mut(written, per_chunk * bytes, encode_chunk);
    } else {
        encode_chunk(0, written);
    }
    Ok(())
}

/// Whether [`quantize_weighted_into`] writes blocks of `dtype`.
pub fn can_quantize_weighted(dtype: DTypeId) -> bool {
    dtype == DTypeId::GgmlQ2_0 || weighted_encoder(dtype).is_some()
}

/// A weighted encoder: a block's values, its columns' weights and its row's `sigma2` (read by the legacy formats only).
type WeightedFn = fn(&[f32], &[f32], f32, &mut [u8]);

fn weighted_encoder(dtype: DTypeId) -> Option<(usize, usize, WeightedFn)> {
    use encode::{iquants, kquants};
    macro_rules! k {
        ($f:path, $n:literal) => {
            |x: &[f32], w: &[f32], _s: f32, out: &mut [u8]| {
                out.copy_from_slice(&$f(x.try_into().expect("a block"), w.try_into().expect("its weights")))
            }
        };
    }
    macro_rules! legacy {
        ($f:path) => {
            |x: &[f32], w: &[f32], s: f32, out: &mut [u8]| {
                out.copy_from_slice(&$f(x.try_into().expect("a block"), w.try_into().expect("its weights"), s))
            }
        };
    }
    Some(match dtype {
        DTypeId::GgmlQ2K => (256, 84, k!(kquants::q2_k_weighted, 256)),
        DTypeId::GgmlQ3K => (256, 110, k!(kquants::q3_k_weighted, 256)),
        DTypeId::GgmlQ4K => (256, 144, k!(kquants::q4_k_weighted, 256)),
        DTypeId::GgmlQ5K => (256, 176, k!(kquants::q5_k_weighted, 256)),
        DTypeId::GgmlQ6K => (256, 210, k!(kquants::q6_k_weighted, 256)),
        DTypeId::GgmlIq4Xs => (256, 136, k!(iquants::iq4_xs_weighted, 256)),
        DTypeId::GgmlIq4Nl => (32, 18, k!(iquants::iq4_nl_weighted, 32)),
        DTypeId::GgmlIq3Xxs => (256, 98, k!(iquants::iq3_xxs_weighted, 256)),
        DTypeId::GgmlIq3S => (256, 110, k!(iquants::iq3_s_weighted, 256)),
        DTypeId::GgmlIq2S => (256, 82, k!(iquants::iq2_s_weighted, 256)),
        DTypeId::GgmlIq2Xxs => (256, 66, k!(iquants::iq2_xxs_weighted, 256)),
        DTypeId::GgmlIq2Xs => (256, 74, k!(iquants::iq2_xs_weighted, 256)),
        DTypeId::GgmlIq1S => (256, 50, k!(iquants::iq1_s_weighted, 256)),
        DTypeId::GgmlIq1M => (256, 56, k!(iquants::iq1_m_weighted, 256)),
        DTypeId::GgmlQ4_0 => (32, 18, legacy!(encode::q4_0_weighted)),
        DTypeId::GgmlQ4_1 => (32, 20, legacy!(encode::q4_1_weighted)),
        DTypeId::GgmlQ5_0 => (32, 22, legacy!(encode::q5_0_weighted)),
        DTypeId::GgmlQ5_1 => (32, 24, legacy!(encode::q5_1_weighted)),
        _ => return None,
    })
}

/// Quantises rows of `row_len` f32 values to blocks of `dtype` with an importance matrix, appending their bytes to
/// `out`: `weights` holds one weight a column (`row_len` of them, the matrix's entry for the tensor), the same for
/// every row. Each block is written as its format's quantiser with `quant_weights` writes it
/// (`quantize_<type>(..., quant_weights)`, what llama-quantize writes with `--imatrix`): Q2_K to Q6_K, IQ4_XS, IQ4_NL,
/// Q4_0, Q4_1, Q5_0, Q5_1 ([`encode`]). Q2_0 has no such quantiser there (an importance matrix changes nothing); here its scales are searched for
/// ([`correct`]). The legacy four weigh each value with its whole row's `sigma2`, so rows are
/// the unit of work; rows are spread over the thread pool, which changes no byte.
///
/// # Errors
///
/// [`Error::Unsupported`] if `dtype` has no weighted encoder here ([`can_quantize_weighted`]), a row is not whole
/// blocks, `values` is not whole rows, or `weights` is not one a column.
pub fn quantize_weighted_into(
    dtype: DTypeId,
    values: &[f32],
    row_len: usize,
    weights: &[f32],
    out: &mut Vec<u8>,
) -> Result<()> {
    let unsupported = |detail: String| Error::Unsupported { detail };
    if dtype == DTypeId::GgmlQ2_0 {
        if row_len == 0
            || !row_len.is_multiple_of(64)
            || !values.len().is_multiple_of(row_len)
            || weights.len() != row_len
        {
            return Err(unsupported(format!(
                "{} values in rows of {row_len} with {} weights",
                values.len(),
                weights.len()
            )));
        }
        correct::q2_0_weighted_into(values, weights, out);
        return Ok(());
    }
    let Some((elements, bytes, encode)) = weighted_encoder(dtype) else {
        return Err(unsupported(format!(
            "quantising to {} with an importance matrix is not implemented",
            dtype.name()
        )));
    };
    if row_len == 0 || !row_len.is_multiple_of(elements) || !values.len().is_multiple_of(row_len) {
        return Err(unsupported(format!("rows of {row_len} values are not whole blocks of {}", dtype.name())));
    }
    if weights.len() != row_len {
        return Err(unsupported(format!("{} weights for rows of {row_len} values", weights.len())));
    }
    let row_bytes = row_len / elements * bytes;
    let rows = values.len() / row_len;
    let start = out.len();
    out.resize(start + rows * row_bytes, 0);
    let legacy = elements == 32 && dtype != DTypeId::GgmlIq4Nl;
    crate::pool::global().for_each_chunk_mut(&mut out[start..], row_bytes, |r, written| {
        let row = &values[r * row_len..(r + 1) * row_len];
        let sigma2 = if legacy { encode::row_sigma2(row) } else { 0.0 };
        for (b, block) in written.chunks_exact_mut(bytes).enumerate() {
            let at = b * elements;
            encode(&row[at..at + elements], &weights[at..at + elements], sigma2, block);
        }
    });
    Ok(())
}

/// [`quantize_into`] into a new vector.
///
/// # Errors
///
/// As for [`quantize_into`].
pub fn quantize(dtype: DTypeId, values: &[f32]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    quantize_into(dtype, values, &mut out)?;
    Ok(out)
}

/// `-1.0` if bit `j` of the sign byte `s` is set, else `1.0`, using the `kmask_iq2xs` table
/// (whose entry `j` is `1 << j`).
#[inline]
fn sign(s: u8, j: usize) -> f32 {
    use crate::generated::ggml_tables::KMASK_IQ2XS;
    if s & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DTypeKind;

    /// The geometry repeated in FORMATS matches the generated registry, and every GGUF block type in
    /// the registry has a decoder.
    #[test]
    fn every_block_type_has_a_decoder_with_the_registry_geometry() {
        for id in DTypeId::ALL {
            let info = id.info();
            if info.kind != DTypeKind::Block || info.family != Some("ggml") {
                continue;
            }
            let format = format_of(id).unwrap_or_else(|| panic!("no decoder for {}", id.name()));
            let block = info.block.unwrap();
            assert_eq!(
                (format.elements, format.bytes),
                (block.elements as usize, block.bytes as usize),
                "{}",
                id.name()
            );
        }
    }

    #[test]
    fn q8_0_by_hand() {
        // d = 0.5 (f16 0x3800), q = 0, 1, 2, ..., 31.
        let mut block = vec![0x00, 0x38];
        block.extend((0..32).map(|i| i as u8));
        let values = dequantize(DTypeId::GgmlQ8_0, &block).unwrap();
        assert_eq!(values[0], 0.0);
        assert_eq!(values[31], 15.5);
        assert!(dequantize(DTypeId::GgmlQ8_0, &block[..33]).is_err());
    }
}
