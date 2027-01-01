# tensmath

The arithmetic behind running a language model on an ordinary processor, in Rust.

Running a model is mostly multiplying very big tables of numbers. To make them fit, the numbers are usually squeezed into formats with names
like Q4_K or IQ2_XS. tensmath reads those formats, does the multiplying without unpacking the whole table first, and has the other sums a
model needs.

What's different about it is that **every answer is defined, down to the last bit**. Computers don't normally agree on that: add the same
numbers in a different order and the end of the answer changes. Here the order is fixed, so you get the same result on any processor, with
any number of threads.

It's part of a spare time project I started to learn how language models work, by building every part of one. I wanted to understand what each step really does, and being able to check every bit turned out to be a good way to find out.

It's only the arithmetic: it doesn't open files, and doesn't know what a model is. For that, see
[tenslib](https://github.com/tenslib/tenslib).

```toml
[dependencies]
tensmath = "0.2"
```

## What it can do

- **Read every GGUF format:** all 31 block formats, from Q4_0 to IQ1_M, MXFP4 and NVFP4 included. It also reads every plain format a model file
  can have: floats from 64 bits down to FP8, FP6 and FP4, and integers, packed or not.
- **Write many of them:** F16, BF16, FP8 (E4M3) and 21 of the block formats, byte for byte the same as ggml's own encoder. 18 can use an
  importance matrix, with one weight for each column. IQ2_XXS, IQ2_XS and IQ1_S need one.
- **Multiply, exactly or fast.** Exact doesn't round anything beyond ordinary float32. Fast rounds one side to 8 bits first, which is
  several times quicker.
- **The other steps of a model:** RMS and layer norms, softmax, GELU and the gated activations, rotary positions, and `exp`, `tanh`, `cos`,
  `sin`, `ln` and powers. Those last ones are its own, because the C library's differ from one system to the next.
- **Use your threads well:** its thread pool is made for lots of short jobs. It counts real cores, and knows the fast ones from the
  efficient ones.
- **Stay small:** it needs `half` and `libm` (and `libc` on macOS). There's no BLAS, build script or C.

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

// The fast product rounds the activations to 8 bits too, and sums integers. Close, not equal.
let fast = linear::products(&activations, 1, &stored, Precision::Fast, 0, 2)?;
assert!((fast[0] - exact[0]).abs() < 0.5);
# Ok(())
# }
```

## The modules

| Module | What's in it |
|---|---|
| `dtype` | the list of formats (`DTypeId`), with their sizes and their names in GGUF and safetensors files. Turns any of them into f32 (`to_f32`, or `to_f32_into` for a slice you already have), and f32 into the ones it can write |
| `quant` | the block formats read block by block, straight from their definitions, and written (`quant::encode`). `quant::correct` writes IQ4_NL and Q2_0 so that their errors cancel in the products, given a few numbers about a matrix's inputs. `dtype::to_f32` and `linear` use faster AVX2 and NEON code |
| `dot` | the dot product, a version for three rows at once, and attention's weighted sum |
| `packing`, `packed` | the fast products: rounding to 8-bit blocks, and multiplying with them |
| `linear` | whole matrix products, exact or fast (`Precision`), with the weights as they're stored (`StoredRows`), spread over your threads |
| `ops` | norms, GELU and the other activations, softmax, rotary positions |
| `math` | `exp`, `tanh`, `sigmoid`, `cos`, `sin`, `ln` and powers |
| `hadamard` | the transforms for Hadamard-folded weights |
| `pool` | the thread pool |

## What "defined to the bit" means

For every operation there's a plain, slow version that says exactly what to do and in which order. The faster code for each processor has to
give the same bits as that, and there's a test next to it that checks. So if you write a version for something else, such as a graphics card,
you can check it number by number. [tensmath-cuda](https://github.com/tensmath/tensmath-cuda) and
[tensmath-metal](https://github.com/tensmath/tensmath-metal) do just that.

There are two kinds of product, and you choose with `linear::Precision`:

- **Exact:** the weights are turned into float32, multiplied, and added up in `dot`'s order: 32 running sums of fused multiply-adds, combined
  in a fixed tree.
- **Fast:** the activations are rounded to 8-bit integers, in blocks of 32 or 256 with a scale each, and multiplied with the stored weights as
  whole numbers. Each block then only needs one float32 step. The answer is close to the exact one, but not equal.

Fast is defined to the bit too: how each format is rounded, what's multiplied, how blocks are scaled, and the order they're added in. Ways of
going faster, like doing eight rows of weights against four tokens at once, never change the answer.

A few formats are special:

- **Q1_0** has no whole-number code. The rounded activations are turned back into floats and multiplied with the decoded weights.
- **F32 and F16** aren't rounded, so fast is the same as exact.
- **BF16** rounds the activations to bfloat16, and does the exact product with those.

The one thing that isn't defined is a result that's not a number. If a block's scale is a NaN you get NaNs, but their sign and payload depend on
how the code was compiled.

## How fast each format is

They all work on every processor, and they all have some AVX2 (x86-64) and NEON (ARM) code. How much that helps depends on the format:

| formats | decoding and exact products | fast products |
|---|---|---|
| F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, MXFP4 | AVX2 and NEON, written by hand | AVX2 and NEON integer kernels (the floats: exact) |
| NVFP4 | AVX2 and NEON, written by hand | AVX2 and NEON integer kernels, each sub-block of 16 summed apart |
| Q4_1, Q5_1 | AVX2 and NEON, written by hand | AVX2 and NEON integer kernels |
| Q2_0 | as Q2_K's row below | AVX2 and NEON integer kernels |
| Q8_1, Q8_K, F64 | AVX2 and NEON, written by hand | exact |
| Q2_K, Q3_K, the other eight IQ formats, TQ1_0, TQ2_0 | the block's integers by loops the compiler vectorises (the IQ grids four groups to a register), their scaling in AVX2 and NEON registers | for several rows of activations the first row's kernels, over those integers; for one, AVX2 and NEON integer sums of each block as it is decoded |
| Q1_0, the PrismML fork's four | as the row above | exact (the fork's), packed activations with decoded weights (Q1_0) |
| the six 8-bit floats (E4M3, E5M2, E8M0 and the FNUZ variants) | each value from a table of the format's 256, into AVX2 and NEON registers | exact |

For one row of activations (writing a reply), Q4_1, Q5_1 and the row that starts with Q2_K run at half to nearly all of the first row's speed. The
IQ1, IQ2 and IQ3 formats are the slowest of those, as their values are looked up in tables. The 8-bit floats run at a quarter to a half.

For many rows (reading a prompt) the decoding is shared. Exact is then as fast as for any format, and fast is about three quarters of the first
row's speed.

To try it on your own computer, run `cargo run --release --example formats`. `--example ops` times the other operations.

## Processors and threads

| Processor | What it uses |
|---|---|
| x86-64 with AVX2 and FMA | AVX2 for decoding, products, rounding, `exp`, `tanh` and the activations made from them |
| ARM, 64-bit (NEON) | NEON for the same, except the rounding, which is left to the compiler. It uses the dot-product and 8-bit matrix instructions if there are any |
| anything else | the plain versions: right, but slow |

It checks what your processor can do when it runs, so one program works everywhere. It builds for 32-bit and 64-bit x86 and ARM, RISC-V,
WebAssembly and big-endian machines, on Linux, macOS and Windows. I can only test it on x86-64 Linux and Apple silicon, though.

There's one thread pool (`pool::global()`), which starts when it's first needed. It uses a thread for each real core, or for each fast core if
the chip has two kinds. If the system won't say, it uses half the logical processors on x86, and all of them elsewhere. `pool::set_threads`
changes that, if you call it first. Work on several rows at once (`pool::wide`) may use every core.

**Adding another instruction set:** each module with processor-specific code has the plain version, picks the best one once, and keeps the rest
in `x86` and `arm` modules. Add another module beside those, and a branch where it picks. The tests already compare whatever was picked with the
plain version. If yours wouldn't be picked on the test machine, add a test that calls it by name.

## Thanks

This library exists because of the open work of others, and uses code and ideas from it:
[Hugging Face](https://huggingface.co), [ggml](https://github.com/ggml-org/ggml) and
[llama.cpp](https://github.com/ggml-org/llama.cpp), their maintainers and contributors, and of course everyone
involved in producing the amazing open-weight models gifted to the community.

## Compared with ggml

The block formats and their tables are as ggml and llama.cpp define them, at commit f6d944f6d5d3, and so is what the fast products work out. The
comments say what each one does and which code it came from. Where the original leaves the order of adding up open, I had to choose, and those
places are marked `DECISION`.

`tests/dequant_oracle.rs` checks every decoder against the reference Python one, and `tests/ggml_quantize_oracle.rs` checks every encoder against
the bytes ggml writes. The tables in `src/generated/` are already made, so you don't need anything else to build it.

There's one difference I know of. In ggml's IQ3_S encoder, after a block of 32 values that are all zero, the later groups of that 256 go in the
wrong places, and come out wrong when they're read. tensmath puts them where they're read from. Somebody has already reported it
([issue #32401](https://github.com/ggml-org/llama.cpp/issues/32401)), and there's a fix waiting
([PR #32676](https://github.com/ggml-org/llama.cpp/pull/32676)). Once that's in, the two should match again.

## Unsafe code

`unsafe` is only allowed in the modules with processor-specific code, and the ones that share a buffer between threads. The crate's documentation
lists them, and a test keeps the list honest. Each `unsafe` block says why it's all right, and what those modules offer the rest is safe.

## Working on it

```bash
make check                       # formatting, clippy, docs and tests (a plain build and an optimised one)
make targets                     # clippy for seven other targets, which compile none of the AVX2 or NEON code
make asan                        # the tests under AddressSanitizer (a nightly toolchain), for the unsafe code
```

`make check` and `make targets` also run on every push and pull request, on x86-64 Linux, ARM Linux and an Apple silicon Mac. `make asan` is run
by hand. How comments are written is in [COMMENTING.md](COMMENTING.md).

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.

The lookup tables in `src/generated/ggml_tables.rs` are ggml's, under the MIT licence: NOTICE.md has its
copyright notice, which goes with them.
