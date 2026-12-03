//! # The PrismML fork's formats
//!
//! Four block formats that only PrismML's fork of llama.cpp writes (its Ternary-Bonsai files) and that upstream
//! llama.cpp does not know: the codecs of Q2_0, TQ1_0 and Q1_0 with blocks of another size, and a 2-bit format with
//! a minimum for the KV cache.
//!
//! PQ2_0, PTQ1_0, PQ1_0 and PQ2_0M as the PrismML fork of llama.cpp defines them, transcribed with its names.
//!
//! Which files hold these formats is a file reader's question, not this library's: upstream gives these type codes
//! no meaning and may give them another, so a reader takes them only from a file it knows to come from the fork. The arithmetic is defined whoever decides that, and is here for a reader that has decided.

use super::f16_at;

/// PQ2_0: 34 bytes, `f16 d; u8 qs[32]`. Q2_0's codes (four 2-bit codes per byte, least significant first; element =
/// `(code - 1) * d`) with one scale for 128 elements.
pub fn dequant_pq2_0(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    for (j, out) in y.iter_mut().enumerate().take(128) {
        *out = (i32::from((b[2 + j / 4] >> ((j % 4) * 2)) & 3) - 1) as f32 * d;
    }
}

/// PTQ1_0: 28 bytes, `u8 qs[24]; u8 qh[2]; f16 d`. TQ1_0's trits (element = trit * d) with one scale for 128
/// elements.
///
/// The first 16 bytes of `qs` give five trits each for 80 elements, the next 8 give five each for 40 more, and `qh`
/// gives four each for the last 8. Within each run, digit `n` of every byte comes before digit `n + 1` of any byte.
pub fn dequant_ptq1_0(b: &[u8], y: &mut [f32]) {
    let qs = &b[0..24];
    let qh = &b[24..26];
    let d = f16_at(b, 26);
    let mut out = 0;
    let mut emit = |t: i32| {
        y[out] = t as f32 * d;
        out += 1;
    };
    for n in 0..5 {
        for &byte in &qs[0..16] {
            emit(super::small::trit(byte, n));
        }
    }
    for n in 0..5 {
        for &byte in &qs[16..24] {
            emit(super::small::trit(byte, n));
        }
    }
    for n in 0..4 {
        for &byte in qh {
            emit(super::small::trit(byte, n));
        }
    }
}

/// PQ1_0: 10 bytes, `f16 d; u8 qs[8]`. Q1_0's codes (bit `j`, least significant first, set means `+d`, clear `-d`)
/// with blocks of 64 elements.
pub fn dequant_pq1_0(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    for (j, out) in y.iter_mut().enumerate().take(64) {
        *out = if (b[2 + j / 8] >> (j % 8)) & 1 != 0 { d } else { -d };
    }
}

/// PQ2_0M: 36 bytes, `f16 d; f16 m; u8 qs[32]`. Four 2-bit codes per byte, least significant first; element =
/// `m + code * d`, the product rounded before the sum. A KV-cache type: the fork's tools write it to no model file.
pub fn dequant_pq2_0m(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let m = f16_at(b, 2);
    for (j, out) in y.iter_mut().enumerate().take(128) {
        *out = m + f32::from((b[4 + j / 4] >> ((j % 4) * 2)) & 3) * d;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bytes of the f16 `x`.
    fn half(x: f32) -> [u8; 2] {
        crate::dtype::f32_to_f16_bits(x).to_le_bytes()
    }

    #[test]
    fn the_two_bit_formats_by_hand() {
        // Codes 0, 1, 2, 3 in every byte (0b11_10_01_00), d = 0.5: -0.5, 0, 0.5, 1.
        let mut block = half(0.5).to_vec();
        block.extend([0b1110_0100u8; 32]);
        let mut y = [0.0f32; 128];
        dequant_pq2_0(&block, &mut y);
        assert_eq!(y[..4], [-0.5, 0.0, 0.5, 1.0]);
        assert_eq!(y[124..], [-0.5, 0.0, 0.5, 1.0]);
        // With a minimum m = -1: -1, -0.5, 0, 0.5.
        let mut block = [half(0.5), half(-1.0)].concat();
        block.extend([0b1110_0100u8; 32]);
        dequant_pq2_0m(&block, &mut y);
        assert_eq!(y[..4], [-1.0, -0.5, 0.0, 0.5]);
        assert_eq!(y[124..], [-1.0, -0.5, 0.0, 0.5]);
    }

    #[test]
    fn the_one_bit_format_by_hand() {
        // The bits of 0b0000_0101: elements 0 and 2 are +d, the rest -d.
        let mut block = half(2.0).to_vec();
        block.extend([0b0000_0101u8; 8]);
        let mut y = [0.0f32; 64];
        dequant_pq1_0(&block, &mut y);
        assert_eq!(y[..4], [2.0, -2.0, 2.0, -2.0]);
        assert_eq!(y[56..60], [2.0, -2.0, 2.0, -2.0]);
    }

    /// PTQ1_0 is TQ1_0's packing with shorter runs: a block made of one TQ1_0 block's bytes in the same roles
    /// decodes to the same values, run by run.
    #[test]
    fn the_trit_format_is_tq1_0s_with_shorter_runs() {
        let qs: Vec<u8> = (0..24u32).map(|i| (i * 37 + 11) as u8).collect();
        let qh = [200u8, 77];
        let mut block = qs.clone();
        block.extend(qh);
        block.extend(half(0.25));
        let mut y = [0.0f32; 128];
        dequant_ptq1_0(&block, &mut y);
        // By the definition, element by element.
        let trit = super::super::small::trit;
        for n in 0..5 {
            for m in 0..16 {
                assert_eq!(y[n * 16 + m], trit(qs[m], n) as f32 * 0.25);
            }
            for m in 0..8 {
                assert_eq!(y[80 + n * 8 + m], trit(qs[16 + m], n) as f32 * 0.25);
            }
        }
        for n in 0..4 {
            for h in 0..2 {
                assert_eq!(y[120 + n * 2 + h], trit(qh[h], n) as f32 * 0.25);
            }
        }
        assert!(y.iter().all(|v| [-0.25, 0.0, 0.25].contains(v)));
    }
}
