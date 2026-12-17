#!/usr/bin/env python3
"""Write tests/fixtures/ggml-quantize-weighted.json: rows of float32 values with an importance weight for each value,
and the blocks ggml's quantisers write for them with those weights.

The quantisers with an importance matrix (`quantize_<type>(src, dst, nrow, n_per_row, quant_weights)`, what
llama-quantize calls with `--imatrix`) are run from a libggml-base shared library built at the llama.cpp commit this
library follows, on the rows of make_ggml_quantize_fixture.py (the same seed) and, for each row, weights spread over
seven decades with exact zeros and runs of equal values. Each row is one call of one row (n_per_row 256), so the
legacy formats' row statistics are the row's own. tests/ggml_quantize_weighted_oracle.rs compares byte for byte.

Usage: GGML_QUANTS_LIB=<build>/bin/libggml-base.so python3 tools/make_ggml_quantize_weighted_fixture.py   (needs numpy)
"""
import ctypes
import json
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from make_ggml_quantize_fixture import rows  # noqa: E402

OUT = pathlib.Path(os.environ.get("OUT", pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures"
                                  / "ggml-quantize-weighted.json"))
SEED = int(os.environ.get("SEED", 20261203))

# name: (values a block, bytes a block, ggml function, ggml type id for ggml_quantize_init or None)
FORMATS = {
    "Q4_0": (32, 18, "quantize_q4_0", None),
    "Q4_1": (32, 20, "quantize_q4_1", None),
    "Q5_0": (32, 22, "quantize_q5_0", None),
    "Q5_1": (32, 24, "quantize_q5_1", None),
    "Q2_K": (256, 84, "quantize_q2_K", None),
    "Q3_K": (256, 110, "quantize_q3_K", None),
    "Q4_K": (256, 144, "quantize_q4_K", None),
    "Q5_K": (256, 176, "quantize_q5_K", None),
    "Q6_K": (256, 210, "quantize_q6_K", None),
    "IQ4_NL": (32, 18, "quantize_iq4_nl", None),
    "IQ4_XS": (256, 136, "quantize_iq4_xs", None),
    "IQ3_XXS": (256, 98, "quantize_iq3_xxs", 18),
    "IQ3_S": (256, 110, "quantize_iq3_s", 21),
    "IQ2_S": (256, 82, "quantize_iq2_s", 22),
    "IQ2_XXS": (256, 66, "quantize_iq2_xxs", 16),
    "IQ2_XS": (256, 74, "quantize_iq2_xs", 17),
    "IQ1_S": (256, 50, "quantize_iq1_s", 19),
    "IQ1_M": (256, 56, "quantize_iq1_m", 29),
}


# The formats also written without a matrix by the same function (quant_weights NULL).
PLAIN = ("IQ1_M",)


def weights(rng, n_rows):
    """For each row 256 weights: 10^u, u uniform over seven decades; a tenth exactly zero; one run of 32 equal."""
    w = (10.0 ** rng.uniform(-3.5, 3.5, (n_rows, 256))).astype(np.float32)
    w[rng.random((n_rows, 256)) < 0.1] = 0
    for r in range(n_rows):
        start = int(rng.integers(0, 224))
        w[r, start:start + 32] = w[r, start]
    w[0] = 1.0                                                # one row of plain weights
    return w.astype(np.float32)


def main():
    lib = ctypes.CDLL(os.environ["GGML_QUANTS_LIB"])
    rng = np.random.default_rng(SEED)
    x = rows(rng)
    w = weights(np.random.default_rng(SEED + 1), x.shape[0])
    formats = {}
    for name, (values, size, fn_name, init) in FORMATS.items():
        if init is not None:
            lib.ggml_quantize_init(ctypes.c_int(init))
        fn = getattr(lib, fn_name)
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        blocks = bytearray()
        for r in range(x.shape[0]):
            row = np.ascontiguousarray(x[r])
            qw = np.ascontiguousarray(w[r])
            out = ctypes.create_string_buffer(256 // values * size)
            fn(row.ctypes.data, out, ctypes.c_int64(1), ctypes.c_int64(256), qw.ctypes.data)
            blocks += out.raw
        formats[name] = {"function": fn_name, "bytes_hex": blocks.hex()}
    # IQ1_M without a matrix (quant_weights NULL: weights x^2), what llama-quantize writes for an IQ1_M tensor the
    # matrix has no entry for.
    plain = {}
    for name in PLAIN:
        values, size, fn_name, init = FORMATS[name]
        lib.ggml_quantize_init(ctypes.c_int(init))
        fn = getattr(lib, fn_name)
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        blocks = bytearray()
        for r in range(x.shape[0]):
            row = np.ascontiguousarray(x[r])
            out = ctypes.create_string_buffer(256 // values * size)
            fn(row.ctypes.data, out, ctypes.c_int64(1), ctypes.c_int64(256), None)
            blocks += out.raw
        plain[name] = {"function": fn_name + " (quant_weights NULL)", "bytes_hex": blocks.hex()}
    fixture = {
        "note": "Rows of 256 float32 values and 256 float32 weights each (little-endian), and what libggml-base's "
        "quantisers write for them with the weights as quant_weights, every row one call of one row. Made by "
        "tools/make_ggml_quantize_weighted_fixture.py.",
        "oracle": "libggml-base at llama.cpp a9d9b7e28652, built shared without FMA",
        "rows": int(x.shape[0]),
        "values_f32_hex": x.astype("<f4").tobytes().hex(),
        "weights_f32_hex": w.astype("<f4").tobytes().hex(),
        "formats": formats,
        "plain": plain,
    }
    OUT.write_text(json.dumps(fixture, indent=1) + "\n")
    print(f"wrote {OUT}: {x.shape[0]} rows, {len(formats)} formats")


if __name__ == "__main__":
    main()
