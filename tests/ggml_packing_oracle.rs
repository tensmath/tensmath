//! # The fast mode's packings against ggml's own
//!
//! `tests/fixtures/ggml-packing.json` holds the 40 rows of 256 float32 values of `ggml-quantize.json` and what
//! libggml-base's reference packings write for them (`tools/make_ggml_packing_fixture.py`): `quantize_row_q8_0_ref`,
//! `quantize_row_q8_1_ref` and `quantize_row_q8_K_ref`. [`PackedRows::pack`] must give the same values, scales and
//! sums: Q8_0's f16 scale, Q8_1's f16 scale and f16 sum, Q8_K's f32 scale and its 16 sums of 16 values.

use serde_json::Value;
use tensmath::packing::{PackedRows, Packing};

fn unhex(text: &str) -> Vec<u8> {
    (0..text.len()).step_by(2).map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap()).collect()
}

/// The f16 bits of `v`, which holds an f16 value exactly.
fn f16_bits(v: f32) -> [u8; 2] {
    let h = half::f16::from_f32(v);
    assert_eq!(h.to_f32().to_bits(), v.to_bits(), "{v} is no f16 value");
    h.to_bits().to_le_bytes()
}

/// A packed row as ggml lays its blocks out.
fn ggml_bytes(p: &PackedRows, packing: Packing) -> Vec<u8> {
    let (qs, d, sums) = p.row(0);
    let mut out = Vec::new();
    match packing {
        Packing::Q8_0 => {
            for (b, q) in qs.as_chunks::<32>().0.iter().enumerate() {
                out.extend(f16_bits(d[b]));
                out.extend(q.iter().map(|&v| v as u8));
            }
        }
        Packing::Q8_1 => {
            let s = p.q8_1_sums(0);
            for (b, q) in qs.as_chunks::<32>().0.iter().enumerate() {
                out.extend(f16_bits(d[b]));
                out.extend(f16_bits(s[b]));
                out.extend(q.iter().map(|&v| v as u8));
            }
        }
        Packing::Q8K => {
            for (b, q) in qs.as_chunks::<256>().0.iter().enumerate() {
                out.extend(d[b].to_le_bytes());
                out.extend(q.iter().map(|&v| v as u8));
                // ggml's bsums: the first 16 of the 24 sums a block keeps.
                for &sum in &sums[PackedRows::SUMS_Q8K * b..PackedRows::SUMS_Q8K * b + 16] {
                    out.extend(sum.to_le_bytes());
                }
            }
        }
    }
    out
}

#[test]
fn every_packing_gives_ggmls_bytes() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ggml-packing.json");
    let fixture: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let values: Vec<f32> = unhex(fixture["values_f32_hex"].as_str().unwrap())
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let rows: Vec<&[f32]> = values.chunks(256).collect();
    assert_eq!(fixture["rows"].as_u64().unwrap() as usize, rows.len());
    let packings = fixture["packings"].as_object().unwrap();
    assert_eq!(packings.len(), 3);
    for (name, entry) in packings {
        let packing = match name.as_str() {
            "Q8_0" => Packing::Q8_0,
            "Q8_1" => Packing::Q8_1,
            "Q8_K" => Packing::Q8K,
            other => panic!("{other} is no packing"),
        };
        let want = unhex(entry["bytes_hex"].as_str().unwrap());
        let row_bytes = want.len() / rows.len();
        for (r, row) in rows.iter().enumerate() {
            let got = ggml_bytes(&PackedRows::pack(row, 1, 256, packing), packing);
            let theirs = &want[r * row_bytes..(r + 1) * row_bytes];
            if let Some(i) = got.iter().zip(theirs).position(|(g, w)| g != w) {
                panic!("{name} row {r}: byte {i} is {:#04x}, ggml writes {:#04x}", got[i], theirs[i]);
            }
            assert_eq!(got.len(), theirs.len(), "{name} row {r}");
        }
    }
}
