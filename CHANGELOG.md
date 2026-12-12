# Changes

## 0.1.2

- NVFP4 in the fast mode's integer products: per sub-block of 16 the exact sum of the values' table entries times
  the packed activations, then `y = fma(scale * da, I, y)`, as for the other formats of 4-bit values in a table.
  It was the decoded weights times the decoded packed activations, the same terms in another order, so NVFP4's
  fast results move in their last bits; integer sums also make way for GPU kernels that give the same bits.
- AVX2 and NEON kernels for those products (NEON's 8-bit matrix instruction for several tokens where the CPU has
  it): two to three times the speed of the decoded way, one token and many.

## 0.1.1

- `dtype::to_f32_into`: decoding into a slice the caller has, with `to_f32`'s values and speed, so that threads
  can each decode a part of one array, or a buffer can be used again tensor after tensor.
- The crate's homepage, https://tensmath.org, and its keywords (gguf, quantization, llm, tensor, inference).
- A GitHub Release for each version, made from this file.

## 0.1.0

The first release.

- Decoding of every GGUF block format (31, from Q4_0 to IQ1_M, MXFP4 and NVFP4) and every plain format a model
  file holds, to float32, to exactly the values ggml and ml_dtypes give.
- Encoding to F16, BF16, FP8 (E4M3) and 21 block formats, byte for byte what llama-quantize writes without an
  importance matrix.
- Dot and matrix products in a defined order, exact or with llama.cpp's packed 8-bit activations, the same bits on
  every CPU and thread count; AVX2 and NEON code.
- A model's other operations (normalisation, softmax, the activations, rotary positions, `exp`, `tanh`, `sin`,
  `cos`, `ln`, powers) and a thread pool for many short jobs.

Not yet: encoders for IQ2_XXS, IQ2_XS, IQ1_S and IQ1_M (they need an importance matrix); AVX-512 and SVE code.
