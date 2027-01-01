# Changes

## 0.2.2

- `quant::correct`: rows of IQ4_NL and Q2_0 written with each value corrected for the errors already made in its row, so that the errors cancel in the
  products (the idea of GPTQ). What it needs to know of a matrix's inputs is a few numbers a column (`InputDirections`): each one's size, its own share of it, and
  a few dozen directions in which the inputs move together. About 160 million values a second with 64 directions on a desktop of 2014 with 4 cores,
  four times the rate of IQ4_NL's usual search. The same bytes on every CPU.
- Q2_0 with an importance matrix (`quantize_weighted_into`): its scales, of both signs, are searched for with the matrix's weights. Without one it stays
  the reference quantiser's, whose scale is the block's largest value. The weighted error is about a quarter of that one's.

## 0.2.1

- Q2_0 in the fast mode's integer products (Q8_0 packing): for each half of a block of 64, `I = sum (q - 1)*a`, then
  `y = fma(dw * da, I, y)`. It was the packed activations, decoded, times the decoded weights: the same sum rounded in other places,
  so its fast results change in their last bits (by about 2 parts in 10 million). AVX2 and NEON kernels, the 8-bit matrix instruction
  among them: one row of activations is 2.6 to 3 times as fast as it was, 64 rows 3.2 to 3.6 times (2048 x 2048, a desktop with AVX2
  and an M6).

## 0.2.0

- Q4_1 and Q5_1 in the fast mode's integer products. Their activations are packed as llama.cpp's CPU packs them,
  Q8_1: Q8_0's values and scale and each block's f16 sum `s`. Per block, `I = sum q*a` over the unsigned codes, then
  `y = fma(dw * da, I, fma(mw, sa, y))` with the block's minimum `mw`. They were the exact product, so their fast
  results change. AVX2 and NEON kernels (NEON's 8-bit matrix instruction does not take them; several tokens take the
  dot-product way).
- Breaking: `packing::Packing` has a third variant, `Q8_1`; `packing::vec_dot_packing` gives it for Q4_1 and Q5_1, and
  `packed::kernel_packing` too. `packing::quantize_row_q8_1` and `PackedQ8_1` write it; `PackedRows::q8_1_sums` gives
  a packed row's block sums.
- `tests/ggml_packing_oracle.rs`: the three packings against libggml-base's reference packings, byte for byte
  (`tools/make_ggml_packing_fixture.py`).

## 0.1.4

- The four formats that exist only with an importance matrix: IQ2_XXS, IQ2_XS, IQ1_S and IQ1_M, written by
  `quant::quantize_weighted_into` (and `quant::encode::iquants::<format>_weighted`) byte for byte as llama-quantize
  writes them with `--imatrix`. Every block format with a reference quantiser can now be written with a matrix (18).
- IQ1_M without a matrix (`quant::quantize`, `iquants::iq1_m`: weights x^2), as llama-quantize writes an IQ1_M tensor
  its matrix has no entry for.
- A fix in the weighted K formats' scale search shared with IQ2_XXS: its final sums take the signed level. The K
  formats never pass a negative value, so their bytes are unchanged.

## 0.1.3

- Encoding with an importance matrix: `quant::quantize_weighted_into(dtype, values, row_len, weights, out)` writes
  whole rows with one weight for each column, byte for byte what llama-quantize writes with `--imatrix`, for 14 block
  formats: Q4_0, Q4_1, Q5_0, Q5_1, Q2_K to Q6_K, IQ4_NL, IQ4_XS, IQ3_XXS, IQ3_S and IQ2_S.
  `quant::can_quantize_weighted` says which formats can; each block's encoder is `quant::encode::<format>_weighted`
  (`kquants` and `iquants` for the K and IQ formats). IQ3_S writes each block's groups where they are read, as it
  does without a matrix.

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
