#!/usr/bin/env python3
"""Write tests/fixtures/quantize.json: float32 values and what the reference libraries encode them to.

src/dtype.rs and src/quant/mod.rs convert f32 values to stored formats (`dtype::from_f32`, `quant::quantize_into`).
This writes random values, with zeros, ties and values out of range among them, and the bytes the references give:
gguf-py's `quants.quantize` for Q8_0, F16 and BF16, and ml_dtypes' conversion for FP8 E4M3 (for values it and ggml
treat alike: magnitudes below 448, which ggml saturates at and ml_dtypes does not). tests/quantize_oracle.rs
compares byte for byte.

Usage: python3 tools/make_quantize_fixture.py        (needs numpy, gguf and ml_dtypes)
"""

import json
import pathlib

import gguf
import ml_dtypes
import numpy as np
from gguf import quants

OUT = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "quantize.json"
SEED = 20261202


def values(rng, blocks):
    """`blocks` rows of 32 float32: normal values of several sizes, a row of zeros, rows of ties, one large value."""
    x = rng.standard_normal((blocks, 32)).astype(np.float32)
    x[1::4] *= np.float32(1e-3)
    x[2::4] *= np.float32(41.5)
    x[3::8] = np.round(x[3::8] * 8) / 8
    x[0] = 0
    x[5, 7] = np.float32(300.0)
    return x


def hex32(x):
    return x.astype("<f4").tobytes().hex()


def main():
    rng = np.random.default_rng(SEED)
    formats = {}
    x = values(rng, 64)
    for name in ("Q8_0", "F16", "BF16"):
        encoded = quants.quantize(x, gguf.GGMLQuantizationType[name])
        formats[name] = {"values_f32_hex": hex32(x), "bytes_hex": encoded.tobytes().hex()}
    # FP8: magnitudes below 448 only, down to the subnormal codes and halfway points between codes.
    y = values(rng, 48).ravel()
    y[::3] *= np.float32(0.01)
    codes = np.arange(256, dtype=np.uint8).view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    finite = np.sort(codes[np.isfinite(codes)])
    halfway = (finite[:-1] + finite[1:]) / np.float32(2)
    y = np.concatenate([y, finite, halfway]).astype(np.float32)
    y = y[np.abs(y) < 448]
    with np.errstate(all="ignore"):
        encoded = y.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    formats["F8_E4M3"] = {"values_f32_hex": hex32(y), "bytes_hex": encoded.tobytes().hex()}
    doc = {
        "note": "values_f32_hex: little-endian float32 values; bytes_hex: what the oracle encodes them to.",
        "oracle": {"gguf-py": "0.19.0", "ml_dtypes": ml_dtypes.__version__, "numpy": np.__version__, "seed": SEED},
        "formats": formats,
    }
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
