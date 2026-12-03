#!/usr/bin/env python3
"""Write tests/fixtures/small-values.json: every code of the small float and integer formats, as ml_dtypes reads it.

The formats of 8 bits and fewer (the FP8 family, FP6, FP4, and the 2- and 4-bit integers) are decoded in
src/dtype.rs from the registry's layout of each. ml_dtypes is the reference implementation the registry names for
them, so this writes what it gives for every code: the float32 bits of each value, in code order. The test
`small_formats_are_ml_dtypes` in src/dtype.rs compares bit for bit (any NaN counts as NaN).

Usage: python3 tools/make_small_float_fixture.py        (needs numpy and ml_dtypes)
"""

import json
import pathlib

import ml_dtypes
import numpy as np

# The registry's id, ml_dtypes' type, and the bits of a value.
FORMATS = [
    ("float8_e4m3fn", ml_dtypes.float8_e4m3fn, 8),
    ("float8_e5m2", ml_dtypes.float8_e5m2, 8),
    ("float8_e4m3fnuz", ml_dtypes.float8_e4m3fnuz, 8),
    ("float8_e5m2fnuz", ml_dtypes.float8_e5m2fnuz, 8),
    ("float8_e4m3b11fnuz", ml_dtypes.float8_e4m3b11fnuz, 8),
    ("float8_e8m0fnu", ml_dtypes.float8_e8m0fnu, 8),
    ("float6_e2m3fn", ml_dtypes.float6_e2m3fn, 6),
    ("float6_e3m2fn", ml_dtypes.float6_e3m2fn, 6),
    ("float4_e2m1fn", ml_dtypes.float4_e2m1fn, 4),
    ("int4", ml_dtypes.int4, 4),
    ("uint4", ml_dtypes.uint4, 4),
    ("int2", ml_dtypes.int2, 2),
    ("uint2", ml_dtypes.uint2, 2),
]
OUT = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "small-values.json"


def main():
    formats = {}
    for name, dtype, bits in FORMATS:
        # ml_dtypes keeps one value a byte, its code in the low bits.
        codes = np.arange(1 << bits, dtype=np.uint8)
        with np.errstate(all="ignore"):
            values = codes.view(dtype).astype(np.float32)
        formats[name] = {"bits": bits, "f32_bits_hex": "".join(f"{int(v):08x}" for v in values.view(np.uint32))}
    doc = {
        "note": "f32_bits_hex: for each code 0, 1, 2, ... of the format, the float32 bits (8 hex digits) of the value "
        "ml_dtypes gives it.",
        "oracle": {"library": "ml_dtypes", "version": ml_dtypes.__version__, "numpy": np.__version__},
        "formats": formats,
    }
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
