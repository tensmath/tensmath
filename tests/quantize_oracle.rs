//! # Encoding against gguf-py and ml_dtypes
//!
//! `tests/fixtures/quantize.json` holds float32 values and the bytes the reference libraries encode them to:
//! gguf-py 0.19.0 for Q8_0, F16 and BF16, ml_dtypes for FP8 E4M3 (`tools/make_quantize_fixture.py`). This library's
//! `dtype::from_f32` must give the same bytes, and decoding them must give back what the references' formats
//! hold.

use serde_json::Value;
use tensmath::{DTypeId, dtype};

fn unhex(text: &str) -> Vec<u8> {
    (0..text.len()).step_by(2).map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap()).collect()
}

#[test]
fn every_encoder_gives_the_references_bytes() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/quantize.json");
    let fixture: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let formats = fixture["formats"].as_object().unwrap();
    assert_eq!(formats.len(), 4);
    for (name, format) in formats {
        let id = DTypeId::from_ggml_name(name).unwrap_or_else(|| panic!("{name} is no ggml type")).dtype;
        let values: Vec<f32> = unhex(format["values_f32_hex"].as_str().unwrap())
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let want = unhex(format["bytes_hex"].as_str().unwrap());
        let mut got = Vec::new();
        dtype::from_f32(id, &values, &mut got).unwrap();
        assert_eq!(got.len(), want.len(), "{name}");
        if let Some(i) = got.iter().zip(&want).position(|(g, w)| g != w) {
            panic!("{name}: byte {i} is {:#04x}, the reference gives {:#04x}", got[i], want[i]);
        }
        // What was written reads back as that many values.
        let mut back = Vec::new();
        dtype::to_f32(id, &got, &mut back).unwrap();
        assert_eq!(back.len(), values.len(), "{name}");
    }
}

/// FP8 at the ends: every code is its own value's code (but the NaNs, which are one code), a tie goes to the even
/// code, and what is too large is the largest value, not an infinity or a NaN.
#[test]
fn fp8_round_trips_and_saturates() {
    for code in 0..=255u8 {
        let value = dtype::small_float_to_f32(DTypeId::Float8E4m3fn, code).unwrap();
        let again = dtype::f32_to_f8_e4m3(value);
        if value.is_nan() {
            assert_eq!(again, 0x7F, "code {code:#04x}");
        } else {
            assert_eq!(again, code, "code {code:#04x} ({value})");
        }
    }
    let code = dtype::f32_to_f8_e4m3;
    // 1.0625 is halfway between 1 (code 0x38, mantissa 0) and 1.125 (0x39): to the even mantissa, 0x38; 1.1875,
    // between 0x39 and 0x3A, to 0x3A.
    assert_eq!((code(1.0625), code(1.1875)), (0x38, 0x3A));
    // 2^-10 is halfway between 0 and the smallest value, 2^-9: to 0, with its sign.
    assert_eq!((code(0.000_976_562_5), code(-0.000_976_562_5)), (0x00, 0x80));
    assert_eq!((code(448.0), code(1e30), code(f32::INFINITY), code(-5000.0)), (0x7E, 0x7E, 0x7E, 0xFE));
    assert_eq!((code(f32::NAN), code(-0.0), code(0.0)), (0x7F, 0x80, 0x00));
}

#[test]
fn what_has_no_encoder_says_so() {
    let mut out = Vec::new();
    assert!(dtype::from_f32(DTypeId::GgmlIq2Xxs, &[0.0; 256], &mut out).is_err());
    assert!(dtype::from_f32(DTypeId::Int8, &[0.0; 4], &mut out).is_err());
    assert!(dtype::from_f32(DTypeId::GgmlQ8_0, &[0.0; 31], &mut out).is_err());
    assert!(out.is_empty());
    assert!(tensmath::quant::can_quantize(DTypeId::GgmlQ4_0) && !tensmath::quant::can_quantize(DTypeId::GgmlIq1S));
}
