#!/usr/bin/env python3
"""Write tests/fixtures/ggml-quantize.json: rows of float32 values and the blocks ggml's own quantisers write for them.

src/quant/encode/ transcribes ggml's reference quantisers. This runs those quantisers themselves, from a libggml-base shared library built at the llama.cpp commit this library
follows (f6d944f6d5d3), on rows chosen to reach their edges (zero rows and zero sub-blocks, constant rows, ties, one value,
a largest value just below a power of two, tiny and large scales) and on random rows. tests/ggml_quantize_oracle.rs
compares byte for byte.

For each format the function is `quantize_row_<type>_ref`, which is what llama-quantize calls without an importance
matrix, except IQ4_NL, where llama-quantize calls `quantize_iq4_nl(..., NULL)`, which tensmath writes. IQ3_XXS, IQ3_S
and IQ2_S need `ggml_quantize_init` first.

Usage: GGML_QUANTS_LIB=<build>/bin/libggml-base.so python3 tools/make_ggml_quantize_fixture.py   (needs numpy)
ROWS, SEED and OUT change the number of rows, the seed and the file: a larger set, checked by
TENSMATH_QUANTIZE_FIXTURE=<file> cargo test --release --test ggml_quantize_oracle.
A shared libggml-base: cmake -S <llama.cpp> -B <build> -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF, target ggml-base.
"""

import ctypes
import json
import os
import pathlib

import numpy as np

OUT = pathlib.Path(os.environ.get("OUT", pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "ggml-quantize.json"))
SEED = int(os.environ.get("SEED", 20261203))
ROWS = int(os.environ.get("ROWS", 40))

# name: (values a block, bytes a block, ggml function, ggml type id for ggml_quantize_init or None)
FORMATS = {
    "Q4_0": (32, 18, "quantize_row_q4_0_ref", None),
    "Q4_1": (32, 20, "quantize_row_q4_1_ref", None),
    "Q5_0": (32, 22, "quantize_row_q5_0_ref", None),
    "Q5_1": (32, 24, "quantize_row_q5_1_ref", None),
    "Q8_0": (32, 34, "quantize_row_q8_0_ref", None),
    "Q2_K": (256, 84, "quantize_row_q2_K_ref", None),
    "Q3_K": (256, 110, "quantize_row_q3_K_ref", None),
    "Q4_K": (256, 144, "quantize_row_q4_K_ref", None),
    "Q5_K": (256, 176, "quantize_row_q5_K_ref", None),
    "Q6_K": (256, 210, "quantize_row_q6_K_ref", None),
    "IQ2_S": (256, 82, "quantize_row_iq2_s_ref", 22),
    "IQ3_XXS": (256, 98, "quantize_row_iq3_xxs_ref", 18),
    "IQ3_S": (256, 110, "quantize_row_iq3_s_ref", 21),
    "IQ4_NL": (32, 18, "quantize_iq4_nl", None),
    "IQ4_XS": (256, 136, "quantize_row_iq4_xs_ref", None),
    "TQ1_0": (256, 54, "quantize_row_tq1_0_ref", None),
    "TQ2_0": (256, 66, "quantize_row_tq2_0_ref", None),
    "MXFP4": (32, 17, "quantize_row_mxfp4_ref", None),
    "NVFP4": (64, 36, "quantize_row_nvfp4_ref", None),
    "Q1_0": (128, 18, "quantize_row_q1_0_ref", None),
    "Q2_0": (64, 18, "quantize_row_q2_0_ref", None),
}


def rows(rng):
    """ROWS rows of 256 float32 values: the chosen ones first, then random ones of varied size."""
    x = rng.standard_normal((ROWS, 256)).astype(np.float32)
    x[0] = 0                                                  # all zero
    x[1] = np.float32(0.75)                                   # constant
    x[2:6] *= np.float32(1e-3)
    x[6:10] *= np.float32(37.5)
    x[10:14] = np.round(x[10:14] * 4) / 4                     # a quarter grid: ties
    x[14] = 0
    x[14, 77] = np.float32(2.5)                               # one value
    x[15] /= np.abs(x[15]).max()
    x[15, 3] = np.nextafter(np.float32(4), np.float32(0))     # the largest just below a power of two
    x[16, :32] = 0                                            # a zero block of 32 first (IQ3_S)
    x[17, 96:128] = 0                                         # one in the middle
    x[18, 224:] = 0                                           # and last
    x[19][rng.random(256) < 0.9] = 0                          # mostly zeros
    x[20] = x[20] / np.sqrt(rng.random(256) + 1e-3)          # heavy tails
    x[21] = -np.abs(x[21])                                    # all negative
    x[22] = rng.random(256)                                   # all positive
    x[23] *= np.float32(1e-12)                                # below several formats' smallest scales
    x[24] *= np.float32(1e4)
    x[25, ::2] = 0
    x[26] = np.round(x[26] * 2)                               # small integers
    for r in range(27, ROWS):                                 # random rows of random size
        x[r] *= np.float32(10 ** rng.uniform(-4, 3))
    return x.astype(np.float32)


def main():
    lib = ctypes.CDLL(os.environ["GGML_QUANTS_LIB"])
    rng = np.random.default_rng(SEED)
    x = rows(rng)
    flat = np.ascontiguousarray(x.reshape(-1))
    src = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    formats = {}
    for name, (values, size, fn_name, init) in FORMATS.items():
        n = flat.size
        out = ctypes.create_string_buffer(n // values * size)
        if init is not None:
            lib.ggml_quantize_init(ctypes.c_int(init))
        fn = getattr(lib, fn_name)
        if fn_name == "quantize_iq4_nl":
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
            fn(src, out, ctypes.c_int64(ROWS), ctypes.c_int64(256), None)
        else:
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
            fn(src, out, ctypes.c_int64(n))
        formats[name] = {"function": fn_name, "bytes_hex": out.raw.hex()}
    fixture = {
        "note": "Rows of 256 float32 values (little-endian) and what libggml-base's quantisers write for them, "
        "every row written as one call. Made by tools/make_ggml_quantize_fixture.py.",
        "oracle": "libggml-base at llama.cpp f6d944f6d5d3, built shared without FMA",
        "rows": ROWS,
        "values_f32_hex": flat.astype("<f4").tobytes().hex(),
        "formats": formats,
    }
    OUT.write_text(json.dumps(fixture, indent=1) + "\n")
    print(f"wrote {OUT}: {ROWS} rows, {len(formats)} formats")


if __name__ == "__main__":
    main()
