# tensmath

The CPU arithmetic for running language models, with full-precision or quantised weights, every result defined bit
for bit.

Model files store their weights as floats (F32, F16, BF16, as safetensors files and full-precision GGUF files hold
them) or in the compact block formats of quantised GGUF files (Q4_K, Q8_0, IQ2_XS, ...). tensmath decodes those
formats, multiplies weights with activations while they are still in their stored form, and computes the other
operations a model's graph is made of, on its own thread pool. It has
AVX2 code for x86-64 and NEON code for AArch64, and both give the same bits as the plain scalar code that defines
each result.

- **Every format decoded:** all 31 GGUF block formats, from Q4_0 to IQ1_M, MXFP4 and NVFP4, and every plain
  format a model file can hold (the floats from 64 bits down to FP8, FP6 and FP4, the integers, packed or not), to
  float32, to exactly the values ggml and ml_dtypes give.
- **Formats written:** float32 values to F16, BF16 and FP8 (E4M3), byte for byte what gguf-py and ml_dtypes
  write, and to 21 of the block formats (the legacy ones, Q2_K to Q6_K, IQ4_NL, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_S, the
  ternary and FP4 ones, Q1_0 and Q2_0), byte for byte what llama-quantize writes without an importance matrix. The
  four IQ formats that need one (IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M) are read only.
- **The file formats' names:** a GGUF type code, its name (`Q4_K`) or a safetensors `dtype` string gives the
  format, and a format gives the bytes its values take.
- **Products in a defined order:** a dot product, and matrix products of stored weight rows with rows of
  activations, whose float32 operations and their order are fixed. The result does not depend on the CPU or on the
  number of threads.
- **Fast products:** activations packed to 8-bit blocks and multiplied with the stored weights as integers, as
  llama.cpp does on the CPU, in an order fixed here so that every CPU still gives the same bits.
- **A model's other operations:** RMS and layer normalisation, softmax, GELU and the gated activations, rotary
  positions, and `exp`, `tanh`, `cos`, `sin`, `ln` and powers that give the same bits on every CPU and operating
  system, where the C library's do not.
- **A thread pool** made for many short jobs, which counts physical cores and knows a CPU's faster cores from its
  efficiency cores.
- **Small:** two small dependencies, `half` and `libm` (and `libc` on macOS). No BLAS, no build script, no C.

It is a library of kernels, not a model runner: it reads no files and knows no model. A program that reads a GGUF
or safetensors file hands tensmath the bytes of a tensor and the name of their format.

```toml
[dependencies]
tensmath = "0.1"
```

## An example

```rust
use tensmath::linear::{self, Precision, StoredRows};
use tensmath::{DTypeId, dot, dtype, quant};

# fn main() -> Result<(), tensmath::Error> {
// Two rows of 32 weights as a GGUF file stores Q8_0: for each block of 32, a half-float scale and 32 signed bytes.
let mut bytes = Vec::new();
for row in 0..2u8 {
    bytes.extend(dtype::f32_to_f16_bits(0.5).to_le_bytes());
    bytes.extend((0..32).map(|i| i + row));
}

// Decoded to float32: each weight is its byte times the block's scale.
let weights = quant::dequantize(DTypeId::GgmlQ8_0, &bytes)?;
assert_eq!(&weights[..4], [0.0, 0.5, 1.0, 1.5]);

// The same rows multiplied with a row of activations as they are stored (34 bytes and 32 values a row), on the
// thread pool. The exact product is the decoded weights summed in `dot`'s order, on every CPU.
let stored = StoredRows::new(DTypeId::GgmlQ8_0, &bytes, 34, 32);
let activations = vec![1.0f32; 32];
let exact = linear::products(&activations, 1, &stored, Precision::Exact, 0, 2)?;
assert_eq!(exact, [dot::dot(&weights[..32], &activations), dot::dot(&weights[32..], &activations)]);
assert_eq!(exact, [248.0, 264.0]);

// The fast product is llama.cpp's: the activations rounded to 8 bits too, and integer sums. Close, not equal.
let fast = linear::products(&activations, 1, &stored, Precision::Fast, 0, 2)?;
assert!((fast[0] - exact[0]).abs() < 0.5);
# Ok(())
# }
```

## The modules

| module | what |
|---|---|
| `dtype` | the list of number formats (`DTypeId`) with their sizes and their names in GGUF and safetensors files; any stored format as f32 (`to_f32` onto a vector, `to_f32_into` into a slice), and f32 as the formats that can be written |
| `quant` | the block formats decoded by their definitions, block by block (`dtype::to_f32` and `linear` use the AVX2 and NEON decoders behind them), and written (`quant::encode`) |
| `dot` | the dot product, its three-row form and attention's weighted sum, each in one fixed order |
| `packing`, `packed` | the fast products: activations packed to 8-bit blocks as llama.cpp packs them, and integer products with them |
| `linear` | matrix products: weight rows as stored (`StoredRows`) times rows of activations, exactly or fast (`Precision`), tiled for the caches and spread over the thread pool |
| `ops` | RMS and layer normalisation, GELU and the feed-forward activations, softmax, rotary positions |
| `math` | `exp`, `tanh`, `sigmoid`, `cos` and `sin`, `ln` and powers, the same bits on every CPU and operating system (none is the C library's) |
| `hadamard` | the transforms of Hadamard-folded weights |
| `pool` | the thread pool: short jobs on the faster cores, passes over several rows on every core |

## Every result is defined

Each computation has a definition in plain scalar code: which float32 operations, in which order. The code written
for a CPU must give the definition's bits, and a test beside it demands that on the machine the tests run on. So a
result does not depend on the CPU, the thread count or the build, and a kernel written elsewhere to the same
definition (for a GPU, say) can be checked against it value for value.

Two kinds of product with quantised weights are defined, and the caller chooses (`linear::Precision`):

- **Exact:** the weights decoded to float32, times the activations, summed in `dot`'s order: 32 running sums of
  fused multiply-adds, combined in a fixed tree. Nothing is rounded but the float32 operations themselves.
- **Fast:** the activations are rounded to 8-bit integers in blocks of 32 or 256 values, each block with a scale,
  and multiplied with the stored weights as integers, so that a block costs one float32 step. It is several
  times faster than the exact product, and differs from it in the low bits.

The fast product follows llama.cpp's CPU code wherever that affects the result: how the activations are packed,
which integers are multiplied, and how each block is scaled. So its results are close to llama.cpp's own.
The rest is this library's:

- **The order of the sums.** llama.cpp leaves the order in which a row's blocks are added to each kernel; here
  they are added in order, on every CPU, so the fast product is defined bit for bit too.
- **How it is computed.** Decoding blocks in registers, eight weight rows at a time against four tokens, or for
  one token a block decoded and summed in one step: none of it changes a bit of the result.
- **The formats with no integer kernel here.** NVFP4, Q1_0 and Q2_0 multiply the packed activations, decoded back,
  with the decoded weights: the same terms, summed in another order. Q4_1 and Q5_1, whose packing (Q8_1) is not
  implemented, take the exact product.

For F32 and F16 weights llama.cpp packs nothing, and for BF16 it rounds the activations to bfloat16: the fast
product is then the exact one, of those activations.

## What each format gets

Every format is decoded and multiplied correctly on every CPU, and each has code for the vector instructions of
x86-64 (AVX2) and AArch64 (NEON); how fast depends on how much of a format's decoding those instructions can do.
`cargo run --release --example formats` measures all of them on the machine it runs on, and `--example ops` the
operations applied to each activation between the products.

| formats | decoding and exact products | fast products |
|---|---|---|
| F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, MXFP4 | AVX2 and NEON, written by hand | AVX2 and NEON integer kernels (the floats: exact) |
| Q4_1, Q5_1, Q8_1, Q8_K, NVFP4, F64 | AVX2 and NEON, written by hand | exact, but for NVFP4: packed activations with decoded weights |
| Q2_K, Q3_K, the other eight IQ formats, TQ1_0, TQ2_0 | the block's integers by loops the compiler vectorises (the IQ grids four groups to a register), their scaling in AVX2 and NEON registers | for several rows of activations the first row's kernels, over those integers; for one, AVX2 and NEON integer sums of each block as it is decoded |
| Q1_0, Q2_0, the PrismML fork's four | as the row above | exact (the fork's), packed activations with decoded weights (Q1_0, Q2_0) |
| the six 8-bit floats (E4M3, E5M2, E8M0 and the FNUZ variants) | each value from a table of the format's 256, into AVX2 and NEON registers | exact |

For one row of activations the formats of the third and fourth rows run at half to nearly all of the first row's
speed (the IQ1, IQ2 and IQ3 formats at the low end, since their values are looked up in tables), and the 8-bit
floats at a quarter to a half. For many rows the decoding is shared: the exact product is as fast as any, and the
fast one about three quarters of the first row's.

A result that is not a number is the one thing with no defined bits: a block whose scale is a NaN decodes to NaNs
on every path, with a sign and payload that depend on how the code was compiled.

## CPUs and threads

| CPU | code |
|---|---|
| x86-64 with AVX2 and FMA | decoders, dot products, packing, integer products, and `exp`, `tanh` and the activations made of them |
| AArch64 (NEON) | decoders, dot products, integer products (with the dot-product and 8-bit matrix instructions where the CPU has them), and `exp`, `tanh` and the activations made of them; the packing is the compiler's |
| any other | the definitions themselves: correct, and slow |

The CPU's features are asked at run time, never assumed from the build, so one binary runs everywhere its
architecture does. The library builds for 32-bit and 64-bit x86 and ARM, RISC-V, WebAssembly and big-endian
machines, on Linux, macOS and Windows; its tests are run on x86-64 Linux and on Apple silicon only.

The kernels compute on one pool (`pool::global()`), started at first use. `pool::set_threads` chooses its size
before that; the default is a thread per physical core, or per faster core on a chip that mixes fast cores with
efficiency cores (macOS says which they are, and Linux does for Intel's hybrid chips and for ARM's; where the
system says neither, half the logical CPUs on x86 and all of them elsewhere). Work over several rows at once (`pool::wide`) may use every core.

To add code for another instruction set: a module with CPU-specific code holds the definition, chooses an
implementation once, and keeps each CPU's code apart in `x86` and `arm` modules. Another instruction set is another
module of that kind and a branch in the choice. The tests compare whatever was chosen with the definition, so they
cover it as they are; a variant the test machine would not choose is called by name in a test of its own.

## Thanks

This library exists because of the open work of others, and uses code and ideas from it:
[Hugging Face](https://huggingface.co), [ggml](https://github.com/ggml-org/ggml) and
[llama.cpp](https://github.com/ggml-org/llama.cpp), their maintainers and contributors, and of course everyone
involved in producing the amazing open-weight models gifted to the community.

The block formats, their lookup tables and the fast products come from ggml and llama.cpp, and tensmath is checked
against them.

## Where the definitions come from

tensmath follows ggml and llama.cpp at commit f6d944f6d5d3: each definition is stated in the comments of its plain
reference function, and the code names the upstream source it transcribes. Where upstream leaves an order to the
runtime, the choice made here is marked `DECISION` and explained.

The list of formats and the lookup tables (`src/generated/`) are generated and committed; nothing but this
repository is needed to build. `tests/dequant_oracle.rs` checks every decoder against gguf-py's
results for random blocks, and `tests/ggml_quantize_oracle.rs` every encoder against the bytes ggml itself writes,
built at that commit.

At the time of writing there is one known difference from ggml: in its IQ3_S quantiser, after a block of 32 values
that are all zero, the later groups of that 256 are written to the wrong places, so they decode wrongly. tensmath
writes them where they are read. This has been reported to llama.cpp by somebody
([issue #32401](https://github.com/ggml-org/llama.cpp/issues/32401), with a fix waiting in
[PR #32676](https://github.com/ggml-org/llama.cpp/pull/32676)), and once the fix is merged the two should give the
same bytes again.

## Unsafe code

The crate denies `unsafe` code except in the modules that hold SIMD code or lend parts of one buffer to the
threads; the crate documentation lists them, and a test keeps the list true. Each `unsafe` block says why it is
sound, and the API those modules give is safe.

## Checks

```bash
make check                       # formatting, clippy, docs and tests (a plain build and an optimised one)
make targets                     # clippy for seven other targets, which compile none of the AVX2 or NEON code
make asan                        # the tests under AddressSanitizer (a nightly toolchain), for the unsafe code
```

CI (`.github/workflows/check.yml`) runs `make check` for each push and pull request on x86-64 Linux, which
compiles and tests the AVX2 code, and on AArch64 Linux and macOS on Apple silicon, which compile and test the NEON
code; it also runs `make targets`. `make asan` needs a nightly toolchain and is run by hand.

Comments follow `COMMENTING.md`.

## Where it is used

tensmath is the arithmetic of the tens libraries, which run language models from GGUF and safetensors files:
tenslib builds its matrices, its models and its GPU kernels on it, and its GPU kernels are checked against these
definitions bit for bit. Nothing here depends on them.

## Licence

Copyright (c) 2026 goldnode and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.

The lookup tables in `src/generated/ggml_tables.rs` are ggml's, under the MIT licence: NOTICE.md has its
copyright notice, which goes with them.
