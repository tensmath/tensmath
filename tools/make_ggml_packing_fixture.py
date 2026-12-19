#!/usr/bin/env python3
"""Write tests/fixtures/ggml-packing.json: rows of float32 values and the packed blocks ggml's own reference packings
write for them (the fast mode's activations: src/packing.rs).

The rows are tools/make_ggml_quantize_fixture.py's (the same seed and edges). The functions are `quantize_row_q8_0_ref`
(blocks of 32: an f16 scale, 32 values), `quantize_row_q8_1_ref` (an f16 scale, an f16 sum, 32 values) and
`quantize_row_q8_K_ref` (blocks of 256: an f32 scale, 256 values, 16 sums of 16 as int16), from a libggml-base shared
library. tests/ggml_packing_oracle.rs compares byte for byte.

Usage: GGML_QUANTS_LIB=<build>/bin/libggml-base.so python3 tools/make_ggml_packing_fixture.py   (needs numpy)
ORACLE names the build in the file (default: llama.cpp a9d9b7e28652).
"""

import ctypes
import importlib.util
import json
import os
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
OUT = pathlib.Path(os.environ.get("OUT", HERE.parent / "tests" / "fixtures" / "ggml-packing.json"))

loader = importlib.util.spec_from_file_location("quantize_fixture", HERE / "make_ggml_quantize_fixture.py")
quantize_fixture = importlib.util.module_from_spec(loader)
loader.loader.exec_module(quantize_fixture)

# name: (values a block, bytes a block, ggml function)
PACKINGS = {
    "Q8_0": (32, 34, "quantize_row_q8_0_ref"),
    "Q8_1": (32, 36, "quantize_row_q8_1_ref"),
    "Q8_K": (256, 292, "quantize_row_q8_K_ref"),
}


def main():
    lib = ctypes.CDLL(os.environ["GGML_QUANTS_LIB"])
    rng = np.random.default_rng(quantize_fixture.SEED)
    x = quantize_fixture.rows(rng)
    flat = np.ascontiguousarray(x.reshape(-1))
    src = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    packings = {}
    for name, (values, size, fn_name) in PACKINGS.items():
        out = ctypes.create_string_buffer(flat.size // values * size)
        fn = getattr(lib, fn_name)
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        fn(src, out, ctypes.c_int64(flat.size))
        packings[name] = {"function": fn_name, "bytes_hex": out.raw.hex()}
    fixture = {
        "note": "Rows of 256 float32 values (little-endian) and what libggml-base's reference packings write for them, "
        "all rows as one call. Made by tools/make_ggml_packing_fixture.py.",
        "oracle": os.environ.get("ORACLE", "libggml-base at llama.cpp a9d9b7e28652"),
        "rows": len(x),
        "values_f32_hex": flat.astype("<f4").tobytes().hex(),
        "packings": packings,
    }
    OUT.write_text(json.dumps(fixture, indent=1) + "\n")
    print(f"wrote {OUT}: {len(x)} rows, {len(packings)} packings")


if __name__ == "__main__":
    main()
