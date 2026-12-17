//! # Writing block formats with an importance matrix, against ggml's own quantisers
//!
//! `tests/fixtures/ggml-quantize-weighted.json` holds 40 rows of 256 float32 values, 256 weights for each row (an
//! importance matrix's values for the row's columns: spread over seven decades, with zeros and a run of equal ones),
//! and the blocks libggml-base, built at the llama.cpp commit this library follows (a9d9b7e28652), writes for each
//! with `quantize_<type>(..., quant_weights)`, one row a call (`tools/make_ggml_quantize_weighted_fixture.py`). The
//! weighted encoders must give the same bytes.
//!
//! One departure is expected, as without a matrix: IQ3_S, for a row with an all-zero block of 32 before a block with a
//! value, where ggml writes the later groups at the wrong places (quant/encode/iquants.rs, `iq3_s`). There the test
//! asks instead that this library's blocks decode close to the values, and that ggml's do not.

use serde_json::Value;
use tensmath::quant::encode::{self, iquants, kquants};

fn unhex(text: &str) -> Vec<u8> {
    (0..text.len()).step_by(2).map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap()).collect()
}

fn floats(text: &str) -> Vec<f32> {
    unhex(text).as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
}

/// The root mean square of `got - want` over that of `want`.
fn relative_rms(got: &[f32], want: &[f32]) -> f64 {
    let err: f64 = got.iter().zip(want).map(|(g, w)| f64::from(g - w).powi(2)).sum();
    let norm: f64 = want.iter().map(|w| f64::from(*w).powi(2)).sum();
    (err / norm).sqrt()
}

/// Whether `name`'s bytes `got` for `row` differ from ggml's `theirs` by IQ3_S's expected departure (some block of 32
/// all zeros while a later one is not): then ours decode close to the row and ggml's do not.
fn iq3_s_departure(name: &str, row: &[f32], got: &[u8], theirs: &[u8]) -> bool {
    let zero: Vec<bool> = row.chunks(32).map(|b| b.iter().all(|&v| v == 0.0)).collect();
    if name != "IQ3_S" || !(0..zero.len()).any(|i| zero[i] && zero[i + 1..].iter().any(|z| !z)) {
        return false;
    }
    let dtype = tensmath::DTypeId::GgmlIq3S;
    let ours = relative_rms(&tensmath::quant::dequantize(dtype, got).unwrap(), row);
    let ggml = relative_rms(&tensmath::quant::dequantize(dtype, theirs).unwrap(), row);
    assert!(ours < 0.5 && ggml > 2.0 * ours, "IQ3_S: ours {ours}, ggml's {ggml}");
    true
}

type Encode = fn(&[f32; 256], &[f32; 256]) -> Vec<u8>;

/// A row of 256 as eight blocks of 32, each given its values, its weights and the row's `sigma2`.
fn by_32(x: &[f32; 256], w: &[f32; 256], block: fn(&[f32; 32], &[f32; 32], f32) -> Vec<u8>) -> Vec<u8> {
    let sigma2 = encode::row_sigma2(x);
    (0..8)
        .flat_map(|b| {
            block(x[32 * b..32 * b + 32].try_into().unwrap(), w[32 * b..32 * b + 32].try_into().unwrap(), sigma2)
        })
        .collect()
}

#[test]
fn every_weighted_format_gives_ggmls_bytes() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ggml-quantize-weighted.json");
    let fixture: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let values = floats(fixture["values_f32_hex"].as_str().unwrap());
    let weights = floats(fixture["weights_f32_hex"].as_str().unwrap());
    let rows = fixture["rows"].as_u64().unwrap() as usize;
    assert_eq!((values.len(), weights.len()), (256 * rows, 256 * rows));
    let encoders: [(&str, Encode); 18] = [
        ("Q2_K", |x, w| kquants::q2_k_weighted(x, w).to_vec()),
        ("Q3_K", |x, w| kquants::q3_k_weighted(x, w).to_vec()),
        ("Q4_K", |x, w| kquants::q4_k_weighted(x, w).to_vec()),
        ("Q5_K", |x, w| kquants::q5_k_weighted(x, w).to_vec()),
        ("Q6_K", |x, w| kquants::q6_k_weighted(x, w).to_vec()),
        ("IQ4_XS", |x, w| iquants::iq4_xs_weighted(x, w).to_vec()),
        ("IQ3_XXS", |x, w| iquants::iq3_xxs_weighted(x, w).to_vec()),
        ("IQ3_S", |x, w| iquants::iq3_s_weighted(x, w).to_vec()),
        ("IQ2_S", |x, w| iquants::iq2_s_weighted(x, w).to_vec()),
        ("IQ2_XXS", |x, w| iquants::iq2_xxs_weighted(x, w).to_vec()),
        ("IQ2_XS", |x, w| iquants::iq2_xs_weighted(x, w).to_vec()),
        ("IQ1_S", |x, w| iquants::iq1_s_weighted(x, w).to_vec()),
        ("IQ1_M", |x, w| iquants::iq1_m_weighted(x, w).to_vec()),
        ("IQ4_NL", |x, w| by_32(x, w, |b, q, _| iquants::iq4_nl_weighted(b, q).to_vec())),
        ("Q4_0", |x, w| by_32(x, w, |b, q, s| encode::q4_0_weighted(b, q, s).to_vec())),
        ("Q4_1", |x, w| by_32(x, w, |b, q, s| encode::q4_1_weighted(b, q, s).to_vec())),
        ("Q5_0", |x, w| by_32(x, w, |b, q, s| encode::q5_0_weighted(b, q, s).to_vec())),
        ("Q5_1", |x, w| by_32(x, w, |b, q, s| encode::q5_1_weighted(b, q, s).to_vec())),
    ];
    let mut departures = 0;
    for (name, encode) in encoders {
        let want = unhex(fixture["formats"][name]["bytes_hex"].as_str().unwrap());
        let row_bytes = want.len() / rows;
        for r in 0..rows {
            let x: &[f32; 256] = values[256 * r..256 * (r + 1)].try_into().unwrap();
            let w: &[f32; 256] = weights[256 * r..256 * (r + 1)].try_into().unwrap();
            let got = encode(x, w);
            let theirs = &want[r * row_bytes..(r + 1) * row_bytes];
            if got != theirs && iq3_s_departure(name, x, &got, theirs) {
                departures += 1;
                continue;
            }
            if let Some(i) = got.iter().zip(theirs).position(|(g, t)| g != t) {
                panic!("{name} row {r}: byte {i} is {:#04x}, ggml writes {:#04x}", got[i], theirs[i]);
            }
        }
    }
    // Rows 14 (one value, after two zero blocks), 16 and 17 at least.
    assert!(departures >= 3, "{departures}");
}

#[test]
fn the_public_entry_gives_the_same_bytes() {
    use tensmath::DTypeId;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ggml-quantize-weighted.json");
    let fixture: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let values = floats(fixture["values_f32_hex"].as_str().unwrap());
    let weights = floats(fixture["weights_f32_hex"].as_str().unwrap());
    let rows = fixture["rows"].as_u64().unwrap() as usize;
    let mut checked = 0;
    for (name, format) in fixture["formats"].as_object().unwrap() {
        let dtype = DTypeId::from_ggml_name(name).unwrap().dtype;
        if !tensmath::quant::can_quantize_weighted(dtype) {
            continue;
        }
        let want = unhex(format["bytes_hex"].as_str().unwrap());
        let row_bytes = want.len() / rows;
        for r in 0..rows {
            let mut got = Vec::new();
            let (x, w) = (&values[256 * r..256 * (r + 1)], &weights[256 * r..256 * (r + 1)]);
            tensmath::quant::quantize_weighted_into(dtype, x, 256, w, &mut got).unwrap();
            let theirs = &want[r * row_bytes..(r + 1) * row_bytes];
            assert!(got == theirs || iq3_s_departure(name, x, &got, theirs), "{name} row {r}");
        }
        checked += 1;
    }
    assert_eq!(checked, 18);
    // Whole rows of whole blocks, and one weight a column.
    assert!(
        tensmath::quant::quantize_weighted_into(
            DTypeId::GgmlQ4K,
            &values[..256],
            128,
            &weights[..128],
            &mut Vec::new()
        )
        .is_err()
    );
    assert!(
        tensmath::quant::quantize_weighted_into(
            DTypeId::GgmlQ4K,
            &values[..256],
            256,
            &weights[..255],
            &mut Vec::new()
        )
        .is_err()
    );
}

/// IQ1_M without a matrix (`quantize_iq1_m(..., NULL)`, weights x^2): what llama-quantize writes for an IQ1_M tensor
/// the matrix has no entry for; also `quant::quantize`'s IQ1_M.
#[test]
fn iq1_m_without_a_matrix_gives_ggmls_bytes() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ggml-quantize-weighted.json");
    let fixture: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let values = floats(fixture["values_f32_hex"].as_str().unwrap());
    let rows = fixture["rows"].as_u64().unwrap() as usize;
    let want = unhex(fixture["plain"]["IQ1_M"]["bytes_hex"].as_str().unwrap());
    for r in 0..rows {
        let x: &[f32; 256] = values[256 * r..256 * (r + 1)].try_into().unwrap();
        let theirs = &want[56 * r..56 * (r + 1)];
        assert_eq!(iquants::iq1_m(x).as_slice(), theirs, "row {r}");
        let got = tensmath::quant::quantize(tensmath::DTypeId::GgmlIq1M, x).unwrap();
        assert_eq!(got.as_slice(), theirs, "quant::quantize row {r}");
    }
}
