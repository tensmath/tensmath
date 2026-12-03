//! # Dequantisation against gguf-py
//!
//! `tests/fixtures/ggml-dequant.json` holds random blocks of every ggml block type and the SHA-256 of
//! what gguf-py 0.19.0 (llama.cpp's Python library, its reference dequantisers) dequantises
//! them to.
//!
//! This checks this library's transcriptions of ggml's dequantisers bit for bit. Four types
//! gguf-py cannot decode (Q8_1, Q8_K, Q1_0, Q2_0) are listed in the fixture under `not_checked`; they
//! are not checked here.

use serde_json::Value;
use sha2::{Digest, Sha256};
use tensmath::DTypeId;

fn fixture() -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ggml-dequant.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The ggml type name (as gguf-py spells it) to the dtype id.
fn dtype_of(name: &str) -> DTypeId {
    let name = format!("ggml_{}", name.to_ascii_lowercase());
    DTypeId::from_name(&name).unwrap_or_else(|| panic!("{name} is not in the dtype registry"))
}

fn unhex(text: &str) -> Vec<u8> {
    (0..text.len()).step_by(2).map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap()).collect()
}

#[test]
fn every_checkable_type_matches_gguf_py_bit_for_bit() {
    let fixture = fixture();
    let types = fixture["types"].as_object().unwrap();
    assert!(types.len() >= 23, "expected at least 23 checked types, found {}", types.len());
    let mut failures = Vec::new();
    for (name, entry) in types {
        let dtype = dtype_of(name);
        let blocks = unhex(entry["blocks_hex"].as_str().unwrap());
        let values = tensmath::quant::dequantize(dtype, &blocks).unwrap();
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let hash: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
        if hash != entry["dequantized_f32_sha256"] {
            let first: Vec<f64> =
                entry["first_values"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            failures.push(format!("{name}: first values {:?}, gguf-py {:?}", &values[..4], first));
        }
    }
    assert!(failures.is_empty(), "dequantisation differs from gguf-py:\n{}", failures.join("\n"));
}

#[test]
fn unchecked_types_are_exactly_the_ones_gguf_py_lacks() {
    let fixture = fixture();
    let mut unchecked: Vec<&str> = fixture["not_checked"].as_object().unwrap().keys().map(String::as_str).collect();
    unchecked.sort();
    assert_eq!(unchecked, ["Q1_0", "Q2_0", "Q8_1", "Q8_K"]);
}
