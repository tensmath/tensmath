//! # Writing block formats against ggml's own quantisers
//!
//! `tests/fixtures/ggml-quantize.json` holds 40 rows of 256 float32 values and the blocks libggml-base, built at the
//! llama.cpp commit this library follows (f6d944f6d5d3), writes for each in 21 formats (`tools/make_ggml_quantize_fixture.py`): its
//! `quantize_row_<type>_ref`, and for IQ4_NL `quantize_iq4_nl` with no importance matrix, which is what llama-quantize
//! writes. `quant::quantize` must give the same bytes.
//!
//! One departure is expected: IQ3_S, for a row with an all-zero block of 32 before a block with a value, where ggml
//! writes the later groups at the wrong places (quant/encode/iquants.rs, `iq3_s`). There the test asks instead that
//! this library's blocks decode close to the values, and that ggml's do not.

use serde_json::Value;
use tensmath::{DTypeId, quant};

fn unhex(text: &str) -> Vec<u8> {
    (0..text.len()).step_by(2).map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap()).collect()
}

/// The root mean square of `got - want` over that of `want`.
fn relative_rms(got: &[f32], want: &[f32]) -> f64 {
    let err: f64 = got.iter().zip(want).map(|(g, w)| f64::from(g - w).powi(2)).sum();
    let norm: f64 = want.iter().map(|w| f64::from(*w).powi(2)).sum();
    (err / norm).sqrt()
}

/// Whether some block of 32 of `row` is all zeros while a later one is not.
fn zero_block_before_values(row: &[f32]) -> bool {
    let zero: Vec<bool> = row.chunks(32).map(|b| b.iter().all(|&v| v == 0.0)).collect();
    (0..zero.len()).any(|i| zero[i] && zero[i + 1..].iter().any(|z| !z))
}

#[test]
fn every_written_format_gives_ggmls_bytes() {
    // TENSMATH_QUANTIZE_FIXTURE names a larger set made by the same tool, checked the same way.
    let path = std::env::var_os("TENSMATH_QUANTIZE_FIXTURE").map_or_else(
        || std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ggml-quantize.json"),
        std::path::PathBuf::from,
    );
    let fixture: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let values: Vec<f32> = unhex(fixture["values_f32_hex"].as_str().unwrap())
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let rows = values.chunks(256).collect::<Vec<_>>();
    assert_eq!(fixture["rows"].as_u64().unwrap() as usize, rows.len());
    let formats = fixture["formats"].as_object().unwrap();
    assert_eq!(formats.len(), 21);
    let mut departures = 0;
    for (name, format) in formats {
        let dtype = DTypeId::from_ggml_name(name).unwrap_or_else(|| panic!("{name} is no ggml type")).dtype;
        assert!(quant::can_quantize(dtype), "{name}");
        let want = unhex(format["bytes_hex"].as_str().unwrap());
        let row_bytes = want.len() / rows.len();
        for (r, row) in rows.iter().enumerate() {
            let got = quant::quantize(dtype, row).unwrap();
            let theirs = &want[r * row_bytes..(r + 1) * row_bytes];
            if got == theirs {
                continue;
            }
            if dtype == DTypeId::GgmlIq3S && zero_block_before_values(row) {
                let ours = relative_rms(&quant::dequantize(dtype, &got).unwrap(), row);
                let ggml = relative_rms(&quant::dequantize(dtype, theirs).unwrap(), row);
                assert!(ours < 0.5 && ggml > 2.0 * ours, "IQ3_S row {r}: ours {ours}, ggml's {ggml}");
                departures += 1;
                continue;
            }
            let i = got.iter().zip(theirs).position(|(g, w)| g != w).unwrap();
            panic!("{name} row {r}: byte {i} is {:#04x}, ggml writes {:#04x}", got[i], theirs[i]);
        }
    }
    // Rows 14 (one value, after two zero blocks), 16 and 17 at least.
    assert!(departures >= 3, "{departures}");
}

#[test]
fn a_long_input_spread_over_the_pool_gives_the_same_bytes() {
    let values: Vec<f32> = (0..256 * 64).map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0).collect();
    for dtype in [DTypeId::GgmlQ4_0, DTypeId::GgmlQ4K, DTypeId::GgmlIq3S] {
        let whole = quant::quantize(dtype, &values).unwrap();
        let in_rows: Vec<u8> = values.chunks(256).flat_map(|row| quant::quantize(dtype, row).unwrap()).collect();
        assert_eq!(whole, in_rows, "{dtype:?}");
    }
}
