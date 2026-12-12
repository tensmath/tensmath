//! # The number formats, and converting them to f32
//!
//! Model weights come in many number formats: 32-bit floats, 16-bit floats (IEEE `float16` and
//! Google's `bfloat16`), and the quantised block formats of GGUF files. [`DTypeId`] names each one, and its
//! [`info`](DTypeId::info) gives the format's kind, its size and, for a block format, how many values and bytes a
//! block holds (the list and its facts are generated tables: [`crate::generated`]).
//!
//! Computation is done in f32, so every format needs a way to f32 ([`to_f32`]). This module handles the plain
//! formats (floats of every width, integers, the packed formats of fewer than 8 bits) and hands the block formats
//! to [`crate::quant`].
//!
//! The other way, [`from_f32`] writes the formats whose encoding is defined here: the floats down to FP8 E4M3, and
//! Q8_0.
//!
//! A program that reads model files knows a tensor's format by the file's name for it: a GGUF type code, the format's
//! name in GGUF (`Q4_K`), or a safetensors `dtype` string. [`DTypeId::from_ggml_type`], [`DTypeId::from_ggml_name`] and
//! [`DTypeId::from_safetensors`] give the format, and [`DTypeId::bytes_for`] the bytes its values take.
//!
//! ## The two 16-bit formats
//!
//! ```text
//!   float16   s eeeee mmmmmmmmmm          1 sign, 5 exponent, 10 mantissa bits (IEEE binary16)
//!   bfloat16  s eeeeeeee mmmmmmm          1 sign, 8 exponent, 7 mantissa bits (top half of an f32)
//! ```
//!
//! Both widen to f32 exactly. Narrowing an f32 *to* them rounds to nearest, ties to even, as torch and numpy do;
//! simply dropping the low bits of an f32 to get a bfloat16 gives a different, wrong answer. The `half` crate rounds
//! correctly.

use crate::error::{Error, Result};
use crate::quant;

pub use crate::generated::dtypes::{DTYPES, DTypeId};
pub use crate::quant::simd::halves_to_f32;

/// The broad kind of a number format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DTypeKind {
    /// One byte, 0 or 1.
    Bool,
    /// Signed two's-complement integer.
    Int,
    /// Unsigned integer.
    Uint,
    /// Floating point; see [`FloatLayout`].
    Float,
    /// A pair of floats, real part first.
    Complex,
    /// A quantised *block* type: values are stored in fixed-size blocks that each hold a group of
    /// elements together with the scales needed to decode them. GGUF's Q4_K is an example.
    Block,
}

/// The bit layout of a floating-point dtype: `[sign, exponent, mantissa]` bits and the exponent bias,
/// as the format list gives them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FloatLayout {
    /// Sign bits: 1, or 0 for unsigned formats such as `float8_e8m0fnu`.
    pub sign_bits: u32,
    /// Exponent bits.
    pub exponent_bits: u32,
    /// Mantissa (fraction) bits.
    pub mantissa_bits: u32,
    /// Exponent bias.
    pub bias: i32,
    /// True if the format has no infinities (the `fn` in names like `float8_e4m3fn`).
    pub finite_only: bool,
    /// True if the format has no negative zero (the `uz` in `float8_e4m3fnuz`).
    pub unsigned_zero: bool,
}

/// The block geometry of a [`DTypeKind::Block`] dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockGeometry {
    /// How many elements one block encodes.
    pub elements: u32,
    /// How many bytes one block takes.
    pub bytes: u32,
}

/// One entry of the list of number formats.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DTypeInfo {
    /// The registry id, for example `"bfloat16"` or `"ggml_q4_k"`. Unique.
    pub name: &'static str,
    /// The broad kind.
    pub kind: DTypeKind,
    /// Bits per element. For block types this is an average, for example 4.5 for Q4_K
    /// (144 bytes * 8 / 256 elements).
    pub bits: f64,
    /// Present for floats.
    pub float_layout: Option<FloatLayout>,
    /// Present for block types.
    pub block: Option<BlockGeometry>,
    /// The byte-swap unit in bits, when it differs from `bits` (complex types swap each part).
    pub swap_bits: Option<u32>,
    /// For block types, the family that defines them (`"ggml"`).
    pub family: Option<&'static str>,
    /// How sub-byte values are packed, in the registry's words.
    pub packing: Option<&'static str>,
    /// The registry's notes, if any.
    pub notes: Option<&'static str>,
}

/// Decodes one little-endian IEEE `float16` (two bytes) to f32. Exact.
#[inline]
pub fn f16_to_f32(bytes: [u8; 2]) -> f32 {
    half::f16::from_le_bytes(bytes).to_f32()
}

/// Decodes one little-endian `bfloat16` (two bytes) to f32. Exact: a bfloat16 is the top 16 bits of
/// an f32.
#[inline]
pub fn bf16_to_f32(bytes: [u8; 2]) -> f32 {
    half::bf16::from_le_bytes(bytes).to_f32()
}

/// Rounds an f32 to the nearest `float16`, ties to even. Values too large become +-inf, and
/// NaN stays NaN.
#[inline]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    half::f16::from_f32(value).to_bits()
}

/// Rounds an f32 to the nearest `bfloat16`, ties to even. NaN becomes a quiet NaN.
#[inline]
pub fn f32_to_bf16_bits(value: f32) -> u16 {
    half::bf16::from_f32(value).to_bits()
}

/// One OCP FP8 E4M3 value (`float8_e4m3fn`) as f32: [`to_f32`]'s decoder.
pub(crate) fn f8_e4m3_to_f32(x: u8) -> f32 {
    let ax = x & 0x7F;
    if ax == 0x7F {
        return f32::NAN;
    }
    let (e, m) = (i32::from(ax >> 3), f32::from(ax & 7));
    // The powers of two are exact, their exponent fields set directly.
    let v = if e == 0 { m * crate::math::pow2(-9) } else { (1.0 + m / 8.0) * crate::math::pow2(e - 7) };
    if x & 0x80 != 0 { -v } else { v }
}

/// One f32 as OCP FP8 E4M3 (`float8_e4m3fn`), rounded to the nearest value, ties to even, and saturating: the
/// inverse of [`small_float_to_f32`] for that format.
///
/// NaN is 0x7F; a zero keeps its sign;
/// infinity and every magnitude of 448 or more is the largest value of its sign, 448 (0x7E, or 0xFE); a magnitude
/// below 2^-6 is a multiple of 2^-9 (`rne(a * 512)`, which reaches 2^-6 itself at 8); any other is `(1 + m / 8) *
/// 2^(e - 7)` with `m = rne((mantissa - 1) * 8)`, carried into the exponent at 8. The arithmetic is exact but for
/// the one rounding of each value.
// As ggml's ggml_fp32_to_f8_e4m3.
pub fn f32_to_f8_e4m3(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    let a = x.abs();
    if a.is_nan() {
        return 0x7F;
    }
    if a == 0.0 {
        return sign;
    }
    if a >= 448.0 {
        return sign | 0x7E;
    }
    if a < 0.015625 {
        // Below 2^-6: `a * 512` is exact in f64, at most 8, and its rounding is the code (8 is 2^-6's own code).
        return sign | (f64::from(a) * 512.0).round_ties_even() as u8;
    }
    // a = mantissa * 2^exponent with the mantissa in [1, 2): a normal f32 here, so its fields say both.
    let bits = a.to_bits();
    let exponent = (bits >> 23) as i32 - 127;
    // (mantissa - 1) * 8 is the 23 fraction bits over 2^20: exact in f64.
    let mut m = (f64::from(bits & 0x007F_FFFF) / f64::from(1u32 << 20)).round_ties_even() as u8;
    let mut e = exponent + 7;
    if m == 8 {
        m = 0;
        e += 1;
    }
    // 448 is e = 15, m = 6; the code with m = 7 is NaN. (Not reached: `a` is below 448, and rounds to it at most.)
    if e > 15 || (e == 15 && m > 6) {
        return sign | 0x7E;
    }
    sign | ((e as u8) << 3) | m
}

/// Converts f32 values to the canonical bytes of `dtype`, appending them to `out`: the other direction of
/// [`to_f32`], for the formats that have a defined one here.
///
/// - `float32` and `float64`: exactly.
/// - `float16` and `bfloat16`: the nearest value, ties to even; too large a value becomes an infinity.
/// - `float8_e4m3fn`: the nearest value, ties to even, saturating at 448 ([`f32_to_f8_e4m3`]).
/// - the block formats whose reference quantiser needs no importance matrix: whole blocks, as it writes them
///   ([`crate::quant::quantize_into`]).
///
/// # Errors
///
/// [`Error::Unsupported`] for any other format: the integers (whose rounding and range no reference
/// fixes), the other small floats, and the block formats that are not written ([`crate::quant::can_quantize`]); and for values
/// that are not whole blocks of a block format.
pub fn from_f32(dtype: DTypeId, values: &[f32], out: &mut Vec<u8>) -> Result<()> {
    match dtype {
        DTypeId::Float32 => out.extend(values.iter().flat_map(|v| v.to_le_bytes())),
        DTypeId::Float64 => out.extend(values.iter().flat_map(|&v| f64::from(v).to_le_bytes())),
        DTypeId::Float16 => out.extend(values.iter().flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())),
        DTypeId::Bfloat16 => out.extend(values.iter().flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())),
        DTypeId::Float8E4m3fn => out.extend(values.iter().map(|&v| f32_to_f8_e4m3(v))),
        other if other.info().kind == DTypeKind::Block => quant::quantize_into(other, values, out)?,
        other => {
            return Err(Error::Unsupported { detail: format!("{} has no conversion from f32 here", other.name()) });
        }
    }
    Ok(())
}

/// One value of a float format of 8 bits or fewer, from its code (the value's bits, in the low bits of `code`), or
/// `None` if `dtype` is not such a format. Every value of these formats is exact in f32.
///
/// Each format's layout (sign, exponent and mantissa bits) and exponent bias give
///
/// ```text
///   e = 0, and the format has mantissa bits:   (-1)^s * m * 2^(1 - bias - mantissa_bits)        (subnormal)
///   otherwise:                                 (-1)^s * (2^mantissa_bits + m) * 2^(e - bias - mantissa_bits)
/// ```
///
/// and the registry says which codes are not numbers:
///
/// - `float8_e5m2` is IEEE-like: the largest exponent is an infinity (m = 0) or a NaN.
/// - `float8_e4m3fn` (`nan: S.1111.111`): the code with every exponent and mantissa bit set, of either sign, is NaN;
///   there is no infinity.
/// - the `fnuz` formats (`nan: 0x80`): the code that would be negative zero is NaN; there is no infinity and no
///   negative zero.
/// - `float8_e8m0fnu` has no sign and no mantissa: 2^(e - 127), never zero, and 0xFF is NaN.
/// - `float4_e2m1fn` and the two `float6` formats are numbers throughout, with a negative zero.
pub fn small_float_to_f32(dtype: DTypeId, code: u8) -> Option<f32> {
    let layout = dtype.info().float_layout.filter(|_| dtype.info().bits <= 8.0)?;
    let (e_bits, m_bits) = (layout.exponent_bits, layout.mantissa_bits);
    let code = u32::from(code) & ((1 << (layout.sign_bits + e_bits + m_bits)) - 1);
    let m = code & ((1 << m_bits) - 1);
    let e = (code >> m_bits) & ((1 << e_bits) - 1);
    let negative = layout.sign_bits == 1 && code >> (e_bits + m_bits) == 1;
    let all_ones = e == (1 << e_bits) - 1;
    // The codes that are not numbers.
    match dtype {
        DTypeId::Float8E5m2 if all_ones && m != 0 => return Some(f32::NAN),
        DTypeId::Float8E5m2 if all_ones => return Some(if negative { f32::NEG_INFINITY } else { f32::INFINITY }),
        DTypeId::Float8E4m3fn if all_ones && m == (1 << m_bits) - 1 => return Some(f32::NAN),
        DTypeId::Float8E8m0fnu if all_ones => return Some(f32::NAN),
        _ if layout.unsigned_zero && negative && e == 0 && m == 0 => return Some(f32::NAN),
        _ => {}
    }
    // In f64, where every step is exact (2^-127, E8M0's smallest, is below f32's normal range); the power of two is
    // made by setting its exponent field. The result is one of f32's values.
    let (mantissa, exponent) =
        if e == 0 && m_bits > 0 { (m, 1 - layout.bias) } else { ((1 << m_bits) + m, e as i32 - layout.bias) };
    let value = (f64::from(mantissa) * crate::math::pow2_64(exponent - m_bits as i32)) as f32;
    Some(if negative { -value } else { value })
}

/// The 256 values of an 8-bit float format, by code: [`small_float_to_f32`] of each, made once.
pub(crate) fn small_float_table(dtype: DTypeId) -> &'static [f32; 256] {
    static TABLES: std::sync::OnceLock<Vec<[f32; 256]>> = std::sync::OnceLock::new();
    let tables = TABLES.get_or_init(|| {
        DTypeId::ALL
            .iter()
            .map(|&id| std::array::from_fn(|code| small_float_to_f32(id, code as u8).unwrap_or(f32::NAN)))
            .collect()
    });
    &tables[dtype as usize]
}

/// The values of a packed format (one continuous stream of `bits`-bit codes) as codes, in order.
///
/// Packed formats of fewer than 8 bits are one continuous bit stream in C order, element i at bit i*bits
/// (LSB-first, element 0 in the low bits of byte 0), rows not padded, the last byte zero-padded. The bytes do
/// not say where the stream ends, so every whole code in them is given: up to 7 bits of padding can make one code
/// too many (or three, of 2-bit codes), which the caller, who knows the tensor's shape, drops.
fn packed_codes(bytes: &[u8], bits: usize) -> impl Iterator<Item = u8> + '_ {
    (0..bytes.len() * 8 / bits).map(move |i| {
        let at = i * bits;
        let low = u16::from(bytes[at / 8]);
        let high = bytes.get(at / 8 + 1).map_or(0, |&b| u16::from(b));
        (((high << 8 | low) >> (at % 8)) & ((1 << bits) - 1)) as u8
    })
}

/// One type code of a GGUF file: the code for a tensor's format, with the format's name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgmlType {
    /// The code in a GGUF tensor-info entry.
    pub code: u32,
    /// The format's name in GGUF, for example `"Q4_K"`.
    pub name: &'static str,
    /// The format it names.
    pub dtype: DTypeId,
    /// False for a code only the PrismML fork writes: GGUF gives
    /// it no meaning and may give the number another, so a reader should take it only from a file it knows to come
    /// from that fork.
    pub upstream: bool,
}

impl DTypeId {
    /// The format a GGUF file's type code names, with its GGUF name, or `None` for a code that names none (one
    /// GGUF has removed, or does not define). A file reader should look at [`GgmlType::upstream`].
    pub fn from_ggml_type(code: u32) -> Option<&'static GgmlType> {
        crate::generated::names::GGML_TYPES.iter().find(|t| t.code == code)
    }

    /// The format GGUF calls `name` (`"Q4_K"`, `"F16"`: the names quantisation tools and file names use).
    pub fn from_ggml_name(name: &str) -> Option<&'static GgmlType> {
        crate::generated::names::GGML_TYPES.iter().find(|t| t.name == name)
    }

    /// This format's type code in a GGUF file, with its GGUF name, if GGUF can store it.
    pub fn ggml_type(self) -> Option<&'static GgmlType> {
        crate::generated::names::GGML_TYPES.iter().find(|t| t.dtype == self)
    }

    /// The format a safetensors header's `dtype` string names (`"F16"`, `"BF16"`, `"I8"`; the names are
    /// case-sensitive).
    pub fn from_safetensors(name: &str) -> Option<DTypeId> {
        crate::generated::names::SAFETENSORS_DTYPES.iter().find(|(n, _)| *n == name).map(|&(_, id)| id)
    }

    /// This format's `dtype` string in a safetensors header, if safetensors can store it.
    pub fn safetensors_name(self) -> Option<&'static str> {
        crate::generated::names::SAFETENSORS_DTYPES.iter().find(|&&(_, id)| id == self).map(|&(n, _)| n)
    }

    /// How many bytes hold `values` values of this format, as the canonical model stores them, or `None` for a block
    /// format when `values` is not a whole number of blocks. A packed format's last byte may be partly padding.
    pub fn bytes_for(self, values: usize) -> Option<usize> {
        let info = self.info();
        match info.block {
            Some(block) => values
                .is_multiple_of(block.elements as usize)
                .then(|| values / block.elements as usize * block.bytes as usize),
            None => Some((values * info.bits as usize).div_ceil(8)),
        }
    }

    /// How many values `byte_len` bytes of this format hold, or `None` when they are not a whole number of values
    /// or blocks. For a packed format (fewer than 8 bits a value) it is every whole value that fits: the last of
    /// them may be padding, which only the tensor's shape tells.
    pub fn values_in(self, byte_len: usize) -> Option<usize> {
        let info = self.info();
        match info.block {
            Some(block) => byte_len
                .is_multiple_of(block.bytes as usize)
                .then(|| byte_len / block.bytes as usize * block.elements as usize),
            None if info.bits < 8.0 => Some(byte_len * 8 / info.bits as usize),
            None => byte_len.is_multiple_of(info.bits as usize / 8).then(|| byte_len / (info.bits as usize / 8)),
        }
    }
}

/// Converts canonical tensor bytes of `dtype` to f32 values into `out`: [`to_f32`]'s values, the same bits, written
/// into a slice the caller has (part of a larger array, say, so that threads can each decode a part of one tensor,
/// or a buffer used again for tensor after tensor) rather than appended to a vector.
///
/// `out` must hold exactly the values in `bytes` ([`DTypeId::values_in`]). The formats with a fast path decode
/// straight into it; the others are decoded as [`to_f32`] decodes them and copied.
///
/// # Errors
///
/// As [`to_f32`]'s, and [`Error::Unsupported`] when `out` is not exactly the values in `bytes`.
pub fn to_f32_into(dtype: DTypeId, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    if quant::simd::to_f32_into(dtype, bytes, out) {
        return Ok(());
    }
    let count = dtype.values_in(bytes.len());
    if count.is_some_and(|c| c != out.len()) {
        return Err(Error::Unsupported {
            detail: format!(
                "{} bytes of {} are {} values, not {}",
                bytes.len(),
                dtype.name(),
                count.unwrap_or(0),
                out.len()
            ),
        });
    }
    let mut values = Vec::with_capacity(out.len());
    to_f32(dtype, bytes, &mut values)?;
    out.copy_from_slice(&values);
    Ok(())
}

/// Converts canonical tensor bytes of `dtype` to f32 values, appending them to `out`.
///
/// `bytes` must hold whole elements (or whole blocks, for block types), little-endian, as the
/// canonical model stores them. Every format of the registry converts but the two complex ones:
///
/// - the floats: float32, float16 and bfloat16 exactly, float64 rounded to the nearest f32, and the formats of 8
///   bits and fewer exactly ([`small_float_to_f32`]);
/// - the integers and `bool`: the nearest f32 (every integer of 16 bits and fewer is exact);
/// - the packed formats (2-, 4- and 6-bit values in one stream of bits): every whole value in `bytes`, of which
///   the last may be padding ([`DTypeId::values_in`]);
/// - every GGUF block format, by [`crate::quant`].
///
/// # Errors
///
/// [`Error::Unsupported`] for the complex formats, and for a byte count that is not a whole number of elements or
/// blocks. The error names no file, because this function does not know which one the bytes came from; callers
/// that do should say.
pub fn to_f32(dtype: DTypeId, bytes: &[u8], out: &mut Vec<f32>) -> Result<()> {
    let unsupported = |detail: String| Error::Unsupported { detail };
    let whole = |size: usize| -> Result<()> {
        if bytes.len().is_multiple_of(size) {
            Ok(())
        } else {
            Err(unsupported(format!("{} bytes is not a whole number of {} values", bytes.len(), dtype.name())))
        }
    };
    // The formats model files mostly use have a fast path that gives the same bits.
    if quant::simd::to_f32(dtype, bytes, out) {
        return Ok(());
    }
    match dtype {
        DTypeId::Float32 => {
            whole(4)?;
            out.extend(bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)));
        }
        DTypeId::Float16 => {
            whole(2)?;
            out.extend(bytes.as_chunks::<2>().0.iter().map(|&c| f16_to_f32(c)));
        }
        DTypeId::Bfloat16 => {
            whole(2)?;
            out.extend(bytes.as_chunks::<2>().0.iter().map(|&c| bf16_to_f32(c)));
        }
        // F8_E4M3 (ggml type 43, also safetensors' F8_E4M3) is OCP FP8 rev. 1.1: 0x7F and 0xFF are NaN, there are no
        // infinities; a code decodes as e = (x & 0x7F) >> 3,
        // m = x & 7, v = m * 2^-9 when e == 0, else (1 + m / 8) * 2^(e - 7), negated for the sign bit.
        // Every value is exact in f32.
        DTypeId::Float8E4m3fn => out.extend(bytes.iter().map(|&x| f8_e4m3_to_f32(x))),
        DTypeId::Float64 => {
            whole(8)?;
            // Rust's `as` from f64 to f32 rounds to nearest, ties to even.
            out.extend(bytes.as_chunks::<8>().0.iter().map(|&c| f64::from_le_bytes(c) as f32));
        }
        other if other.info().kind == DTypeKind::Block => quant::dequantize_into(other, bytes, out)?,
        // The other floats of 8 bits (FP8's variants): a table of each format's 256 values.
        other if other.info().kind == DTypeKind::Float && other.info().bits == 8.0 => {
            let table = small_float_table(other);
            out.extend(bytes.iter().map(|&code| table[usize::from(code)]));
        }
        // FP6 and FP4, packed.
        other if other.info().kind == DTypeKind::Float => {
            let table = small_float_table(other);
            out.extend(packed_codes(bytes, other.info().bits as usize).map(|code| table[usize::from(code)]));
        }
        // A bool is one byte, 0x00 or 0x01. Any other byte is read as true, as C and numpy read it.
        DTypeId::Bool => out.extend(bytes.iter().map(|&b| f32::from(u8::from(b != 0)))),
        DTypeId::Int8 => out.extend(bytes.iter().map(|&b| f32::from(b as i8))),
        DTypeId::Uint8 => out.extend(bytes.iter().map(|&b| f32::from(b))),
        DTypeId::Int16 => {
            whole(2)?;
            out.extend(bytes.as_chunks::<2>().0.iter().map(|&c| f32::from(i16::from_le_bytes(c))));
        }
        DTypeId::Uint16 => {
            whole(2)?;
            out.extend(bytes.as_chunks::<2>().0.iter().map(|&c| f32::from(u16::from_le_bytes(c))));
        }
        // From 32 bits on an integer may not be an f32: Rust's `as` rounds to the nearest, ties to even.
        DTypeId::Int32 => {
            whole(4)?;
            out.extend(bytes.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c) as f32));
        }
        DTypeId::Uint32 => {
            whole(4)?;
            out.extend(bytes.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c) as f32));
        }
        DTypeId::Int64 => {
            whole(8)?;
            out.extend(bytes.as_chunks::<8>().0.iter().map(|&c| i64::from_le_bytes(c) as f32));
        }
        DTypeId::Uint64 => {
            whole(8)?;
            out.extend(bytes.as_chunks::<8>().0.iter().map(|&c| u64::from_le_bytes(c) as f32));
        }
        // The packed integers: 4 per byte, LSB first; 2 per byte, low nibble first, two's complement -8..7: one
        // stream of bits.
        DTypeId::Uint2 => out.extend(packed_codes(bytes, 2).map(f32::from)),
        DTypeId::Uint4 => out.extend(packed_codes(bytes, 4).map(f32::from)),
        DTypeId::Int2 => out.extend(packed_codes(bytes, 2).map(|c| f32::from(((c << 6) as i8) >> 6))),
        DTypeId::Int4 => out.extend(packed_codes(bytes, 4).map(|c| f32::from(((c << 4) as i8) >> 4))),
        other => return Err(unsupported(format!("{} has no conversion to f32", other.name()))),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every code of every format of 8 bits and fewer decodes to what ml_dtypes, the registry's reference for
    /// them, gives (tests/fixtures/small-values.json, written by tools/make_small_float_fixture.py): the same
    /// bits, or NaN where it gives NaN. The packed formats are read through [`to_f32`], so their packing is
    /// checked too.
    #[test]
    fn small_formats_are_ml_dtypes() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/small-values.json");
        let fixture: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let formats = fixture["formats"].as_object().unwrap();
        assert_eq!(formats.len(), 13);
        for (name, format) in formats {
            let id = DTypeId::from_name(name).unwrap_or_else(|| panic!("{name} is not in the registry"));
            let bits = format["bits"].as_u64().unwrap() as usize;
            assert_eq!(id.info().bits, bits as f64, "{name}");
            let hex = format["f32_bits_hex"].as_str().unwrap();
            let expected: Vec<f32> = (0..hex.len() / 8)
                .map(|i| f32::from_bits(u32::from_str_radix(&hex[8 * i..8 * i + 8], 16).unwrap()))
                .collect();
            assert_eq!(expected.len(), 1 << bits, "{name}");
            // Every code once, packed as the format packs them.
            let mut bytes = vec![0u8; (expected.len() * bits).div_ceil(8)];
            for code in 0..expected.len() {
                let at = code * bits;
                bytes[at / 8] |= (code << (at % 8)) as u8;
                if at % 8 + bits > 8 {
                    bytes[at / 8 + 1] |= (code >> (8 - at % 8)) as u8;
                }
            }
            assert_eq!(id.bytes_for(expected.len()), Some(bytes.len()), "{name}");
            assert_eq!(id.values_in(bytes.len()), Some(expected.len()), "{name}");
            let mut got = Vec::new();
            to_f32(id, &bytes, &mut got).unwrap();
            assert_eq!(got.len(), expected.len(), "{name}");
            for (code, (g, e)) in got.iter().zip(&expected).enumerate() {
                assert!(g.to_bits() == e.to_bits() || (g.is_nan() && e.is_nan()), "{name} code {code}: {g} for {e}");
                if id.info().kind == DTypeKind::Float {
                    let one = small_float_to_f32(id, code as u8).unwrap();
                    assert!(one.to_bits() == g.to_bits() || (one.is_nan() && g.is_nan()), "{name} code {code}");
                }
            }
        }
        // The decoder the fast paths and the GPU kernels are written to is the same function.
        for code in 0..=255u8 {
            let (a, b) = (f8_e4m3_to_f32(code), small_float_to_f32(DTypeId::Float8E4m3fn, code).unwrap());
            assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()), "code {code}");
        }
        assert_eq!(small_float_to_f32(DTypeId::Float16, 0), None);
    }

    /// Every format of the registry converts to f32 but the complex ones, and the sizes agree with the conversion.
    #[test]
    fn every_format_converts_but_the_complex_ones() {
        for id in DTypeId::ALL {
            let values = id.info().block.map_or(24, |b| b.elements as usize);
            let bytes = vec![0u8; id.bytes_for(values).unwrap()];
            let mut out = Vec::new();
            let converted = to_f32(id, &bytes, &mut out);
            if id.info().kind == DTypeKind::Complex {
                assert!(converted.is_err(), "{}", id.name());
                continue;
            }
            converted.unwrap_or_else(|e| panic!("{}: {e}", id.name()));
            assert_eq!(out.len(), values, "{}", id.name());
            assert_eq!(id.values_in(bytes.len()), Some(values), "{}", id.name());
        }
        // Not a whole value, or a whole block.
        assert_eq!(DTypeId::Float32.values_in(6), None);
        assert_eq!(DTypeId::GgmlQ4K.values_in(100), None);
        assert_eq!(DTypeId::GgmlQ4K.bytes_for(100), None);
        assert_eq!(DTypeId::GgmlQ4K.bytes_for(512), Some(288));
        // Five 4-bit values take three bytes, which hold six.
        assert_eq!((DTypeId::Int4.bytes_for(5), DTypeId::Int4.values_in(3)), (Some(3), Some(6)));
    }

    /// [`to_f32_into`] gives [`to_f32`]'s bits in every format, the fast paths' and the others', and refuses a slice
    /// of the wrong length without touching it.
    #[test]
    fn decoding_into_a_slice_gives_the_vectors_bits() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut noise = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 24) as u8
                })
                .collect()
        };
        for id in DTypeId::ALL {
            if id.info().kind == DTypeKind::Complex {
                continue;
            }
            // Three blocks, or 40 elements: random bytes, scales of every kind (NaN and infinity included).
            let values = id.info().block.map_or(40, |b| 3 * b.elements as usize);
            let bytes = noise(id.bytes_for(values).unwrap());
            let mut want = Vec::new();
            to_f32(id, &bytes, &mut want).unwrap();
            let mut got = vec![7.0f32; want.len()];
            to_f32_into(id, &bytes, &mut got).unwrap_or_else(|e| panic!("{}: {e}", id.name()));
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&want), "{}", id.name());
            let mut short = vec![7.0f32; want.len() - 1];
            assert!(to_f32_into(id, &bytes, &mut short).is_err(), "{}", id.name());
            assert!(short.iter().all(|&v| v == 7.0), "{}: a refused slice is left as it was", id.name());
        }
    }

    #[test]
    fn file_formats_names_are_looked_up_both_ways() {
        let q4k = DTypeId::from_ggml_type(12).unwrap();
        assert_eq!((q4k.name, q4k.dtype, q4k.upstream), ("Q4_K", DTypeId::GgmlQ4K, true));
        assert_eq!(DTypeId::from_ggml_name("Q4_K"), Some(q4k));
        assert_eq!(DTypeId::GgmlQ4K.ggml_type(), Some(q4k));
        // A removed code (Q4_2 was 4) names nothing; the fork's own codes are marked.
        assert_eq!(DTypeId::from_ggml_type(4), None);
        assert!(!DTypeId::from_ggml_name("PQ2_0").unwrap().upstream);
        assert_eq!(DTypeId::Complex64.ggml_type(), None);
        assert_eq!(DTypeId::from_safetensors("BF16"), Some(DTypeId::Bfloat16));
        assert_eq!(DTypeId::from_safetensors("bf16"), None);
        assert_eq!(DTypeId::Bfloat16.safetensors_name(), Some("BF16"));
        assert_eq!(DTypeId::GgmlQ4K.safetensors_name(), None);
        // Each code and each name once.
        let types = &crate::generated::names::GGML_TYPES;
        for (i, t) in types.iter().enumerate() {
            assert!(
                types[..i].iter().all(|u| u.code != t.code && u.name != t.name && u.dtype != t.dtype),
                "{}",
                t.name
            );
        }
    }

    #[test]
    fn integers_convert() {
        let mut out = Vec::new();
        to_f32(DTypeId::Int16, &[0xFE, 0xFF, 0x00, 0x80], &mut out).unwrap();
        to_f32(DTypeId::Uint16, &[0xFE, 0xFF], &mut out).unwrap();
        to_f32(DTypeId::Int8, &[0x80], &mut out).unwrap();
        to_f32(DTypeId::Bool, &[0, 1], &mut out).unwrap();
        assert_eq!(out, [-2.0, -32768.0, 65534.0, -128.0, 0.0, 1.0]);
        // 2^24 + 1 is not an f32: the nearest, ties to even, is 2^24.
        out.clear();
        to_f32(DTypeId::Int32, &16_777_217i32.to_le_bytes(), &mut out).unwrap();
        to_f32(DTypeId::Uint64, &u64::MAX.to_le_bytes(), &mut out).unwrap();
        to_f32(DTypeId::Int64, &(-3i64).to_le_bytes(), &mut out).unwrap();
        assert_eq!(out, [16_777_216.0, 18_446_744_073_709_551_616.0, -3.0]);
        assert!(to_f32(DTypeId::Int32, &[0; 6], &mut out).is_err());
    }

    #[test]
    fn half_formats_round_trip() {
        assert_eq!(f16_to_f32(f32_to_f16_bits(1.5).to_le_bytes()), 1.5);
        assert_eq!(bf16_to_f32(f32_to_bf16_bits(-2.0).to_le_bytes()), -2.0);
        // 1 + 2^-8 lies exactly between two bfloat16 values (1 and 1 + 2^-7); ties go to the even one, 1.
        assert_eq!(f32_to_bf16_bits(1.0 + 1.0 / 256.0), f32_to_bf16_bits(1.0));
    }

    #[test]
    fn converts_element_types() {
        let mut out = Vec::new();
        to_f32(DTypeId::Float16, &f32_to_f16_bits(0.25).to_le_bytes(), &mut out).unwrap();
        to_f32(DTypeId::Float32, &3.0f32.to_le_bytes(), &mut out).unwrap();
        assert_eq!(out, [0.25, 3.0]);
        assert!(to_f32(DTypeId::Float32, &[0; 3], &mut out).is_err());
        assert!(to_f32(DTypeId::Complex64, &[0; 8], &mut out).is_err());
    }
}

#[cfg(test)]
mod f8_tests {
    use super::*;

    #[test]
    fn f8_e4m3_codes_decode_as_the_spec_says() {
        let decode = |b: u8| {
            let mut out = Vec::new();
            to_f32(DTypeId::Float8E4m3fn, &[b], &mut out).unwrap();
            out[0]
        };
        // The largest finite value, the smallest subnormal and normal, one, signed zero, NaN.
        assert_eq!((decode(0x7E), decode(0xFE)), (448.0, -448.0));
        assert_eq!((decode(0x01), decode(0x08), decode(0x38)), (2f32.powi(-9), 2f32.powi(-6), 1.0));
        assert!(decode(0x80) == 0.0 && decode(0x80).is_sign_negative());
        assert!(decode(0x7F).is_nan() && decode(0xFF).is_nan());
    }
}
