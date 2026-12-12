//! # Ternary, 4-bit float, and 1/2-bit formats
//!
//! - **TQ1_0, TQ2_0**: ternary weights (-1, 0, +1 times a scale), for "1.58-bit" models such as
//!   BitNet. TQ1_0 packs five trits into one byte as a base-3 number; TQ2_0 uses 2 bits per trit.
//! - **MXFP4**: the OCP microscaling format: 4-bit floats (E2M1) sharing one 8-bit power-of-two scale
//!   (E8M0) per 32 elements.
//! - **NVFP4**: NVIDIA's variant: E2M1 values with an 8-bit float scale (UE4M3) per 16 elements.
//! - **Q1_0, Q2_0**: 1-bit and 2-bit codes with one f16 scale per block.
//!
//! As the formats define them, with the helpers `e8m0_half` and `ue4m3_half` (below).
//!
//! ## The "half" scale convention
//!
//! The FP4 table holds the values doubled: `KVALUES_FP4` holds 0, 1, 2, 3, 4, 6, 8, 12 (and negatives), twice
//! the E2M1 values 0, 0.5, 1, 1.5, 2, 3, 4, 6, so they fit in integers. The scale decoders below halve
//! the scale to compensate, so `kvalue * half-scale` is the true value.

use super::f16_at;
use crate::generated::ggml_tables::KVALUES_FP4;

/// `e8m0_half(x)`: an E8M0 scale byte decoded to `2^(x - 128)`, i.e. half of the standard value
/// `2^(x - 127)`.
///
/// ```text
///   bits = (0x00200000 << x) if x < 2 else ((x - 1) << 23);  float32_from_bits(bits)
/// ```
///
/// For `x >= 2` this builds the f32 with exponent field `x - 1` directly. For `x` of 0 and 1 the
/// result is below the normal f32 range, so it is built as a subnormal.
pub(crate) fn e8m0_half(x: u8) -> f32 {
    let bits = if x < 2 { 0x0020_0000u32 << x } else { u32::from(x - 1) << 23 };
    f32::from_bits(bits)
}

/// `ue4m3_half(x)`: an unsigned E4M3 scale byte (4 exponent bits, 3 mantissa bits, bias 7) decoded and
/// halved. 0 and 0x7F decode to 0.
///
/// ```text
///   exp = (x >> 3) & 15;  man = x & 7
///   value = man * 2^-9                    if exp == 0   (subnormal)
///           (1 + man/8) * 2^(exp - 7)     otherwise
///   result = value * 0.5
/// ```
pub(crate) fn ue4m3_half(x: u8) -> f32 {
    ue4m3_half_computed(x)
}

/// [`ue4m3_half`] of every byte, computed once: a lookup for the kernels that convert a scale for every 16 values
/// (NEON's; AVX2's convert eight at once in a register).
#[cfg(target_arch = "aarch64")]
pub(crate) fn ue4m3_half_table() -> &'static [f32; 256] {
    static TABLE: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|x| ue4m3_half_computed(x as u8)))
}

fn ue4m3_half_computed(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let exp = i32::from((x >> 3) & 15);
    let man = f32::from(x & 7);
    // The powers of two are exact, their exponent fields set directly.
    let value = if exp == 0 { man * crate::math::pow2(-9) } else { (1.0 + man / 8.0) * crate::math::pow2(exp - 7) };
    value * 0.5
}

/// One base-3 digit of a TQ1_0 byte: digit `n` (0..5) of the five trits packed in `byte`, as -1, 0 or
/// +1.
///
/// The trits are stored as a fixed-point fraction, so digit `n` is read by multiplying by `3^n`
/// (dropping the overflow out of the byte) and taking the top "third" of the result:
///
/// ```text
///   q = (byte * 3^n) & 0xFF;   trit = ((q * 3) >> 8) - 1
/// ```
pub(super) fn trit(byte: u8, n: usize) -> i32 {
    const POW3: [u32; 6] = [1, 3, 9, 27, 81, 243];
    let q = (u32::from(byte) * POW3[n]) & 0xFF;
    ((q * 3) >> 8) as i32 - 1
}

/// TQ1_0: 54 bytes, `u8 qs[48]; u8 qh[4]; f16 d`. Element = trit * d.
///
/// The first 32 bytes of `qs` give five trits each for 160 elements, the next 16 give five each for 80
/// more, and `qh` gives four each for the last 16. Within each run, digit `n` of every byte comes
/// before digit `n + 1` of any byte.
pub fn dequant_tq1_0(b: &[u8], y: &mut [f32]) {
    let qs = &b[0..48];
    let qh = &b[48..52];
    let d = f16_at(b, 52);
    let mut out = 0;
    let mut emit = |t: i32| {
        y[out] = t as f32 * d;
        out += 1;
    };
    for n in 0..5 {
        for &byte in &qs[0..32] {
            emit(trit(byte, n));
        }
    }
    for n in 0..5 {
        for &byte in &qs[32..48] {
            emit(trit(byte, n));
        }
    }
    for n in 0..4 {
        for &byte in qh {
            emit(trit(byte, n));
        }
    }
}

/// TQ2_0: 66 bytes, `u8 qs[64]; f16 d`. Four 2-bit codes per byte; element = `(code - 1) * d`.
pub fn dequant_tq2_0(b: &[u8], y: &mut [f32]) {
    let qs = &b[0..64];
    let d = f16_at(b, 64);
    let mut out = 0;
    for j in [0, 32] {
        for l in 0..4 {
            for m in 0..32 {
                y[out] = (i32::from((qs[j + m] >> (2 * l)) & 3) - 1) as f32 * d;
                out += 1;
            }
        }
    }
}

/// MXFP4: 17 bytes, `u8 e; u8 qs[16]`. Element = `KVALUES_FP4[nibble] * e8m0_half(e)`.
///
/// Elements 0..16 are the low nibbles and 16..32 the high nibbles. (Hugging Face's MXFP4 checkpoints
/// order nibbles differently; that matters only when converting between the two.)
pub fn dequant_mxfp4(b: &[u8], y: &mut [f32]) {
    let d = e8m0_half(b[0]);
    for j in 0..16 {
        y[j] = f32::from(KVALUES_FP4[usize::from(b[1 + j] & 0xF)]) * d;
        y[j + 16] = f32::from(KVALUES_FP4[usize::from(b[1 + j] >> 4)]) * d;
    }
}

/// NVFP4: 36 bytes, `u8 d[4]; u8 qs[32]`: four UE4M3 scales, one per 16 elements, then the nibbles.
/// Within each group of 16, elements 0..8 are low nibbles and 8..16 high nibbles.
///
/// The tensor's second-level F32 scale (the separate tensor `<name>.scale`) is not applied here; see
/// [`super::dequantize_into`].
pub fn dequant_nvfp4(b: &[u8], y: &mut [f32]) {
    for s in 0..4 {
        let dd = ue4m3_half(b[s]);
        for j in 0..8 {
            let q = b[4 + 8 * s + j];
            y[16 * s + j] = f32::from(KVALUES_FP4[usize::from(q & 0xF)]) * dd;
            y[16 * s + j + 8] = f32::from(KVALUES_FP4[usize::from(q >> 4)]) * dd;
        }
    }
}

/// Q1_0: 18 bytes, `f16 d; u8 qs[16]`. Bit `j` (least significant bit first) set means `+d`, clear
/// means `-d`.
pub fn dequant_q1_0(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    for (j, out) in y.iter_mut().enumerate().take(128) {
        *out = if (b[2 + j / 8] >> (j % 8)) & 1 != 0 { d } else { -d };
    }
}

/// Q2_0: 18 bytes, `f16 d; u8 qs[16]`. Four 2-bit codes per byte, least significant first; element =
/// `(code - 1) * d`, so the codes mean -1, 0, +1, +2.
pub fn dequant_q2_0(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    for (j, out) in y.iter_mut().enumerate().take(64) {
        *out = (i32::from((b[2 + j / 4] >> ((j % 4) * 2)) & 3) - 1) as f32 * d;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_decoders() {
        // e8m0: 2^(x - 128).
        assert_eq!(e8m0_half(128), 1.0);
        assert_eq!(e8m0_half(127), 0.5);
        // 2^-127 and 2^-128 are subnormal f32 values. Compute them in f64, where they are normal, because
        // f32::powi underflows to 0 on the way there.
        assert_eq!(e8m0_half(1), 2f64.powi(-127) as f32);
        assert_eq!(e8m0_half(0), 2f64.powi(-128) as f32);
        // ue4m3: exponent 7 and mantissa 0 is 1.0, halved.
        assert_eq!(ue4m3_half(7 << 3), 0.5);
        assert_eq!(ue4m3_half(0x7F), 0.0);
    }

    #[test]
    fn trits() {
        // 0 encodes all -1; the largest byte values approach all +1.
        assert!((0..5).all(|n| trit(0, n) == -1));
        assert_eq!(trit(255, 0), 1);
    }
}
