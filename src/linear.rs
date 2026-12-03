//! Matrix products on the CPU: weight rows as a model file stores them, times rows of activations.
//!
//! ```text
//!   StoredRows (dtype, bytes) --+
//!                               +--> products / group_products --> by output: row r's n values together
//!   activations [n, cols] ------+         |                              |
//!                                         |                              +--> lay_out --> [n, out], token by token
//!                 exact: each row dequantised (`quant`), `dot` of every pair, tiled for the caches
//!                 fast:  activations packed (`packing`), integer products per block (`packed`)
//! ```
//!
//! Which mode a product is computed in is the caller's choice ([`Precision`]); what each mode computes is defined
//! by [`mod@crate::dot`] and [`crate::packed`], and the loops here change only the order in which whole dot products
//! are taken, never a value. A caller wraps the bytes of a tensor it has read from a model file as [`StoredRows`]
//! (no copy is made) and asks for its products.

use crate::dot::{self, dot};
use crate::dtype::DTypeId;
use crate::error::{Error, Result};
use crate::packing::{self, PackedRows, Packing};
use crate::{packed, pool};

/// How the products with a weight matrix are computed: the two modes this library defines.
///
/// - `Exact` (the default): the exact float32 product of the activations with the dequantised weights,
///   summed in the order [`mod@crate::dot`] defines. Every device gives the same bits, and the result
///   is within float32 rounding of the model's graph computed exactly.
/// - `Fast`: llama.cpp's CPU arithmetic where it changes the result. Before a product with
///   quantised weights the activations are packed into 8-bit blocks (`packing`), and the product sums integer
///   products per block; with BF16 weights they are rounded to bfloat16; F32 and F16 weights are multiplied
///   exactly. The packing moves each product by a fraction of a percent. The order of the per-block float
///   steps, which llama.cpp leaves to each kernel, is fixed here (`packed`), so every CPU gives the same bits.
///
/// On the CPU the fast mode has integer products for every format of [`packed::kernel_packing`]; NVFP4, Q1_0
/// and Q2_0 multiply the packed activations, decoded, with the decoded weights; Q4_1 and Q5_1, whose packing
/// (Q8_1) is not implemented, are multiplied exactly ([`FastCpu`]). This library has no GPU code: the mode is
/// defined here for a runtime that has both (tenslib's GPU kernels follow these definitions where they can).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Precision {
    /// The exact product, the same bits on every device.
    #[default]
    Exact,
    /// llama.cpp's packed 8-bit products: faster, results a little different.
    Fast,
}

impl std::str::FromStr for Precision {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "exact" => Ok(Precision::Exact),
            "fast" => Ok(Precision::Fast),
            _ => Err(Error::Unsupported { detail: format!("{text:?} is not a mode; give exact or fast") }),
        }
    }
}

/// How a fast product with one matrix is computed on the CPU (by its weights' format:
/// [`StoredRows::fast_cpu`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastCpu {
    /// Packed activations and integer products (`packed`).
    Integer(Packing),
    /// Packed activations, dequantised again, and the exact product: a format with a packing but no
    /// integer products here. The same sums in another order.
    Dequantised(Packing),
    /// The activations rounded to bfloat16, then the exact product.
    Bf16,
    /// No packing (F32, F16), or none implemented (Q4_1, Q5_1): the exact product.
    Exact,
}

/// Weight rows as a model file stores them: `bytes` is whole rows of `row_bytes` bytes, each `cols` values of
/// `dtype`. Rows are dequantised as they are used, so a quantised model stays quantised in memory.
#[derive(Debug, Clone, Copy)]
pub struct StoredRows<'a> {
    dtype: DTypeId,
    bytes: &'a [u8],
    row_bytes: usize,
    cols: usize,
}

impl<'a> StoredRows<'a> {
    /// Rows of `cols` values of `dtype`, `row_bytes` bytes each.
    ///
    /// # Panics
    ///
    /// If `bytes` is not a whole number of rows.
    pub fn new(dtype: DTypeId, bytes: &'a [u8], row_bytes: usize, cols: usize) -> Self {
        assert!(bytes.len().is_multiple_of(row_bytes.max(1)), "not a whole number of rows of {row_bytes} bytes");
        StoredRows { dtype, bytes, row_bytes, cols }
    }

    /// The format of the weights.
    pub fn dtype(&self) -> DTypeId {
        self.dtype
    }

    /// How many rows there are.
    pub fn rows(&self) -> usize {
        self.bytes.len().checked_div(self.row_bytes).unwrap_or(0)
    }

    /// Values per row.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Bytes per row.
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// The stored bytes, row after row.
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// How a fast product with these weights is computed on the CPU.
    pub fn fast_cpu(&self) -> FastCpu {
        fast_cpu(self.dtype, self.row_bytes, self.cols)
    }

    /// Dequantises row `r` into `out` (cleared first).
    ///
    /// # Errors
    ///
    /// If the dtype cannot be converted to f32 (see [`crate::dtype::to_f32`]).
    pub fn row(&self, r: usize, out: &mut Vec<f32>) -> Result<()> {
        out.clear();
        self.append_row(r, out)
    }

    /// Dequantises row `r` and appends its values to `out`.
    ///
    /// # Errors
    ///
    /// As for [`StoredRows::row`].
    pub fn append_row(&self, r: usize, out: &mut Vec<f32>) -> Result<()> {
        crate::dtype::to_f32(self.dtype, &self.bytes[r * self.row_bytes..(r + 1) * self.row_bytes], out)
    }

    /// Every value as f32, row after row (for small tensors such as norm weights).
    ///
    /// # Errors
    ///
    /// As for [`StoredRows::row`].
    pub fn to_vec(&self) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(self.rows() * self.cols);
        crate::dtype::to_f32(self.dtype, self.bytes, &mut out)?;
        Ok(out)
    }

    /// The dot products of rows `first .. first + out.len()` with `x`: `out[i]` is the bits of [`dot()`]
    /// of the dequantised row `first + i` and `x`.
    ///
    /// When the stored format and the CPU allow, the weights are multiplied as they are decoded and
    /// no row is ever stored (`quant::simd::dot_rows`); otherwise each row is dequantised into
    /// `scratch` first. Either way the result is the same.
    ///
    /// # Errors
    ///
    /// As for [`StoredRows::row`].
    pub fn dot_rows(&self, first: usize, x: &[f32], out: &mut [f32], scratch: &mut Vec<f32>) -> Result<()> {
        let bytes = &self.bytes[first * self.row_bytes..(first + out.len()) * self.row_bytes];
        if crate::quant::simd::dot_rows(self.dtype, bytes, x, out) {
            return Ok(());
        }
        for (row, product) in bytes.chunks_exact(self.row_bytes.max(1)).zip(out) {
            scratch.clear();
            crate::dtype::to_f32(self.dtype, row, scratch)?;
            *product = dot(x, scratch);
        }
        Ok(())
    }

    /// The fast products of rows `first ..` with every packed row of `input`, `out.len() / input.n()` rows
    /// in the layout of [`products`] ([`packed::products`]).
    ///
    /// # Panics
    ///
    /// As for [`packed::products`]: the format must have integer products ([`FastCpu::Integer`]) with `input`'s
    /// packing.
    pub fn packed_rows(&self, first: usize, input: &PackedRows, out: &mut [f32]) {
        let count = out.len() / input.n().max(1);
        packed::products(
            self.dtype,
            &self.bytes[first * self.row_bytes..(first + count) * self.row_bytes],
            self.row_bytes,
            input,
            out,
        );
    }
}

/// How a fast product with rows of `cols` values of `dtype`, `row_bytes` bytes each, is computed on the CPU.
pub fn fast_cpu(dtype: DTypeId, row_bytes: usize, cols: usize) -> FastCpu {
    // The integer products read a row as whole blocks of exactly `cols` values.
    let whole = crate::quant::value_count(dtype, row_bytes) == Some(cols);
    match (packed::kernel_packing(dtype), packing::vec_dot_packing(dtype)) {
        (Some(p), _) if whole => FastCpu::Integer(p),
        (_, Some(p)) if cols.is_multiple_of(p.block()) => FastCpu::Dequantised(p),
        _ if dtype == DTypeId::Bfloat16 => FastCpu::Bf16,
        _ => FastCpu::Exact,
    }
}

/// The products of rows `row_offset .. row_offset + out` of `w` with the `n` rows of `x`, exactly or fast as
/// `precision` says: the `n` values of a weight row together, row after row ([`lay_out`] turns them token by
/// token).
///
/// # Errors
///
/// If a weight row cannot be dequantised.
pub fn products(
    x: &[f32],
    n: usize,
    w: &StoredRows<'_>,
    precision: Precision,
    row_offset: usize,
    out: usize,
) -> Result<Vec<f32>> {
    if precision == Precision::Fast {
        match w.fast_cpu() {
            FastCpu::Integer(packing) => {
                let input = PackedRows::pack(x, n, w.cols, packing);
                return packed_products(n, out, |first, values| {
                    w.packed_rows(row_offset + first, &input, values);
                    Ok(())
                });
            }
            FastCpu::Dequantised(packing) => {
                let values = PackedRows::pack(x, n, w.cols, packing).values();
                return exact_products(&values, n, w, row_offset, out);
            }
            FastCpu::Bf16 => return exact_products(&packing::round_bf16(x), n, w, row_offset, out),
            FastCpu::Exact => {}
        }
    }
    exact_products(x, n, w, row_offset, out)
}

/// [`products`] of several matrices that read the same `x`, as one: every row of the first, then of the second,
/// and so on, in the layout of [`products`]. Each value is the one [`products`] gives for its matrix alone.
///
/// One pass over all the parts wakes the worker threads once, and in the fast mode packs the activations once
/// for all the parts that read the same packing. Parts that are computed in different ways (some exactly, some
/// from packed activations) are computed one after another.
///
/// # Errors
///
/// As for [`products`].
pub fn group_products(x: &[f32], n: usize, parts: &[(StoredRows<'_>, Precision)]) -> Result<Vec<f32>> {
    let cols = parts.first().map_or(0, |(w, _)| w.cols);
    debug_assert!(parts.iter().all(|(w, _)| w.cols == cols));
    // Global row r belongs to the part whose range contains it.
    let mut starts = Vec::with_capacity(parts.len() + 1);
    let mut total = 0;
    for (w, _) in parts {
        starts.push(total);
        total += w.rows();
    }
    starts.push(total);
    // Global row `r` is row `r - starts[part]` of `part`.
    let locate = |r: usize| {
        let part = starts.partition_point(|&s| s <= r) - 1;
        (&parts[part].0, r - starts[part])
    };
    // In the fast mode: each part's way ([`StoredRows::fast_cpu`]), and when every part has integer products, one
    // pass over them all with each packing made once.
    let fast: Vec<FastCpu> =
        parts.iter().map(|(w, p)| if *p == Precision::Fast { w.fast_cpu() } else { FastCpu::Exact }).collect();
    let packed_input =
        |packing: Packing| fast.contains(&FastCpu::Integer(packing)).then(|| PackedRows::pack(x, n, cols, packing));
    if fast.iter().all(|f| matches!(f, FastCpu::Integer(_))) && !parts.is_empty() {
        let (q8_0, q8k) = (packed_input(Packing::Q8_0), packed_input(Packing::Q8K));
        packed_products(n, total, |first, out| {
            // A run of rows can cross from one part into the next.
            let mut done = 0;
            while done < out.len() / n {
                let (w, row) = locate(first + done);
                let take = (w.rows() - row).min(out.len() / n - done);
                let input = match w.fast_cpu() {
                    FastCpu::Integer(Packing::Q8_0) => q8_0.as_ref(),
                    _ => q8k.as_ref(),
                };
                let input = input.ok_or_else(|| Error::Unsupported {
                    detail: format!("no packed activations for weights of {:?}", w.dtype),
                })?;
                w.packed_rows(row, input, &mut out[done * n..(done + take) * n]);
                done += take;
            }
            Ok(())
        })
    } else if fast.iter().any(|f| *f != FastCpu::Exact) {
        // Parts computed in different ways: each as it is alone, laid out as one pass would.
        let mut by_output = Vec::with_capacity(total * n);
        for (w, precision) in parts {
            by_output.extend(products(x, n, w, *precision, 0, w.rows())?);
        }
        Ok(by_output)
    } else {
        row_products(
            x,
            n,
            cols,
            total,
            |r, rows| {
                let (w, row) = locate(r);
                w.append_row(row, rows)
            },
            |first, x, out, scratch| {
                // A run of rows can cross from one part into the next.
                let mut done = 0;
                while done < out.len() {
                    let (w, row) = locate(first + done);
                    let take = (w.rows() - row).min(out.len() - done);
                    w.dot_rows(row, x, &mut out[done..done + take], scratch)?;
                    done += take;
                }
                Ok(())
            },
        )
    }
}

/// Activations made ready once (packed, or rounded to bfloat16) for many products with matrices that take the
/// same form, such as a mixture's experts: [`PreparedInput::products`]. The form is the one [`products`] makes for
/// every call, so the values are the same.
///
/// A one-token product of an expert's rows takes a few microseconds; packing its input again for each piece
/// of rows cost about as much (Qwen3-30B-A3B's experts on the CPU, fast mode: 22 GB/s of weights read in pieces
/// of 128 rows, 2.5 GB/s in pieces of 32, against 26 in the exact mode).
pub struct PreparedInput {
    x: Vec<f32>,
    n: usize,
    /// `None` for the exact product, else the fast form made.
    form: Option<FastCpu>,
    data: PreparedData,
}

enum PreparedData {
    None,
    Packed(PackedRows),
    Values(Vec<f32>),
}

impl PreparedInput {
    /// `x`, `n` rows of `cols` values, made ready for products in `form`: `None` for the exact mode, a matrix's
    /// [`StoredRows::fast_cpu`] for the fast mode.
    pub fn new(x: Vec<f32>, n: usize, cols: usize, form: Option<FastCpu>) -> Self {
        let data = match form {
            Some(FastCpu::Integer(packing)) => PreparedData::Packed(PackedRows::pack(&x, n, cols, packing)),
            Some(FastCpu::Dequantised(packing)) => {
                PreparedData::Values(PackedRows::pack(&x, n, cols, packing).values())
            }
            Some(FastCpu::Bf16) => PreparedData::Values(packing::round_bf16(&x)),
            Some(FastCpu::Exact) | None => PreparedData::None,
        };
        PreparedInput { x, n, form, data }
    }

    /// The activations as given.
    pub fn values(&self) -> &[f32] {
        &self.x
    }

    /// How many rows of activations there are.
    pub fn n(&self) -> usize {
        self.n
    }

    /// The form the activations were made ready for.
    pub fn form(&self) -> Option<FastCpu> {
        self.form
    }

    /// [`products`] of rows `row_offset .. row_offset + out` of `w` with these activations, for a matrix that takes
    /// the form they were made ready for ([`PreparedInput::form`]): the same values, without making it again.
    ///
    /// # Errors
    ///
    /// As for [`products`].
    ///
    /// # Panics
    ///
    /// If `w` has integer products with another packing than the one made.
    pub fn products(&self, w: &StoredRows<'_>, row_offset: usize, out: usize) -> Result<Vec<f32>> {
        match &self.data {
            PreparedData::Packed(packed) => packed_products(self.n, out, |first, values| {
                w.packed_rows(row_offset + first, packed, values);
                Ok(())
            }),
            PreparedData::Values(values) => exact_products(values, self.n, w, row_offset, out),
            PreparedData::None => exact_products(&self.x, self.n, w, row_offset, out),
        }
    }
}

/// Rows `ids` of `w`, dequantised, one after another: what [`StoredRows::row`] gives for each, shared out over the
/// thread pool a few rows a task. Gathering a prompt's embeddings one row after another on one thread took
/// about a third of gemma-4-E2B's 512-token prompt on the GPU (its per-layer table, 8,960 values a token).
///
/// # Errors
///
/// As for [`StoredRows::row`].
pub fn gather(w: &StoredRows<'_>, ids: &[u32]) -> Result<Vec<f32>> {
    const ROWS_PER_TASK: usize = 8;
    let width = w.cols;
    let mut out = vec![0.0f32; ids.len() * width];
    if out.is_empty() {
        return Ok(out);
    }
    let failed = FirstError::default();
    pool::global().for_each_chunk_mut(&mut out, ROWS_PER_TASK * width, |task, chunk| {
        let mut row = Vec::with_capacity(width);
        for (i, dst) in chunk.chunks_mut(width).enumerate() {
            if let Err(error) = w.row(ids[task * ROWS_PER_TASK + i] as usize, &mut row) {
                return failed.set(error);
            }
            dst.copy_from_slice(&row);
        }
    });
    failed.into_result()?;
    Ok(out)
}

/// The stored bytes of rows `ids` of `w`, one after another, gathered on the thread pool: what a GPU that decodes
/// the format turns into [`gather`]'s values there, a fraction of the bytes of f32.
pub fn gather_stored(w: &StoredRows<'_>, ids: &[u32]) -> Vec<u8> {
    const ROWS_PER_TASK: usize = 8;
    let (width, bytes) = (w.row_bytes, w.bytes);
    let mut out = vec![0u8; ids.len() * width];
    if out.is_empty() {
        return out;
    }
    pool::global().for_each_chunk_mut(&mut out, ROWS_PER_TASK * width, |task, chunk| {
        for (i, dst) in chunk.chunks_mut(width).enumerate() {
            let r = ids[task * ROWS_PER_TASK + i] as usize;
            dst.copy_from_slice(&bytes[r * width..(r + 1) * width]);
        }
    });
    out
}

/// [`lay_out`] of all `out` rows with the affine step of `linear(x, w, b, s)`: `v * s + b` where a
/// scale or bias is given, the value as it is otherwise.
pub fn lay_out_affine(by_output: &[f32], n: usize, out: usize, bias: Option<&[f32]>, scale: Option<f32>) -> Vec<f32> {
    let (s, plain) = (scale.unwrap_or(1.0), scale.is_none() && bias.is_none());
    lay_out(by_output, 0, n, out, |o, v| if plain { v } else { v * s + bias.map_or(0.0, |b| b[o]) })
}

/// Rows `first .. first + out` of products in the layout of [`products`] (the `n` values of a weight row
/// together), laid out token by token as a model reads them, `affine(o, v)` applied to the value of
/// output `o`: `y[t * out + o] = affine(o, by_output[(first + o) * n + t])`.
///
/// On the thread pool, a block of tokens per task and the outputs in runs of 64 (`LAY_OUT_RUN`), so that both
/// sides are read and written a cache line at a time; one thread going output by output, as before,
/// wrote a different cache line at every step and took about a fifth of a long prompt on the CPU. Each
/// value is computed as before.
pub fn lay_out(
    by_output: &[f32],
    first: usize,
    n: usize,
    out: usize,
    affine: impl Fn(usize, f32) -> f32 + Sync,
) -> Vec<f32> {
    let mut y = vec![0.0f32; n * out];
    if n == 1 {
        for (o, v) in y.iter_mut().enumerate() {
            *v = affine(o, by_output[first + o]);
        }
        return y;
    }
    const TOKENS: usize = 16;
    pool::global().for_each_chunk_mut(&mut y, TOKENS * out, |task, chunk| {
        let t0 = task * TOKENS;
        let tokens = chunk.len() / out;
        for o0 in (0..out).step_by(LAY_OUT_RUN) {
            for o in o0..(o0 + LAY_OUT_RUN).min(out) {
                let row = &by_output[(first + o) * n + t0..(first + o) * n + t0 + tokens];
                for (i, &v) in row.iter().enumerate() {
                    chunk[i * out + o] = affine(o, v);
                }
            }
        }
    });
    y
}

/// Outputs laid out together by [`lay_out`]: 64 values of one token are a cache line's worth four times.
const LAY_OUT_RUN: usize = 64;

/// [`row_products`] of rows `row_offset .. row_offset + out` of `w`: the exact product.
fn exact_products(x: &[f32], n: usize, w: &StoredRows<'_>, row_offset: usize, out: usize) -> Result<Vec<f32>> {
    row_products(
        x,
        n,
        w.cols,
        out,
        |r, rows| w.append_row(row_offset + r, rows),
        |first, x, out, scratch| w.dot_rows(row_offset + first, x, out, scratch),
    )
}

/// How many f32 values of dequantised weight rows one thread holds at a time in [`row_products`]: 96 KiB.
/// Together with one token's activations that fits the 256 KiB or more of second-level cache each
/// core has to itself on current CPUs.
const BLOCK_VALUES: usize = 24 * 1024;

/// f32 values whose first one sits at an address that is a multiple of 64 bytes, a cache line.
///
/// The dot-product kernels load 32 bytes at a time. From a buffer that starts at an odd multiple of
/// 16 bytes, which is what the allocator returns about half the time, every second load straddles
/// two cache lines, and the kernel was measured 50% slower. Rows of a multiple of 8 values, which
/// model widths are, then all start on a 32-byte boundary.
///
/// Built from safe code: a `Vec` with room to spare, and as many unused values in front as it takes
/// to reach the boundary.
struct Aligned {
    values: Vec<f32>,
    /// How many unused values come first.
    start: usize,
}

impl Aligned {
    /// An empty buffer with room for `capacity` values. Staying within that room keeps the alignment;
    /// going beyond it is still correct, and only loses the speed.
    fn with_capacity(capacity: usize) -> Self {
        const LINE: usize = 64;
        let mut values: Vec<f32> = Vec::with_capacity(capacity + LINE / size_of::<f32>());
        let start = (LINE - values.as_ptr() as usize % LINE) % LINE / size_of::<f32>();
        values.resize(start, 0.0);
        Aligned { values, start }
    }

    /// A copy of `values`.
    fn copy_of(values: &[f32]) -> Self {
        let mut aligned = Self::with_capacity(values.len());
        aligned.values.extend_from_slice(values);
        aligned
    }

    fn clear(&mut self) {
        self.values.truncate(self.start);
    }

    /// The vector to append values to.
    fn tail(&mut self) -> &mut Vec<f32> {
        &mut self.values
    }

    fn as_slice(&self) -> &[f32] {
        &self.values[self.start..]
    }
}

/// The widest row for which three token rows are taken together in [`row_products`]: three such rows are
/// 24 KiB, which with the weight row passing by just about fits a 32 KiB first-level cache.
const TOKENS_IN_L1_COLS: usize = 2048;

/// The dot product of every weight row with every token row, the core of the exact product.
///
/// `append_row(r, out)` appends the `cols` values of weight row `r` (of `total`) to `out`, and
/// `rows_dot(first, x, out, scratch)` sets `out[i]` to the dot product of weight row `first + i` with
/// `x` ([`StoredRows::dot_rows`]). The result is column-major: the `n` values of weight row `r` are at
/// `r * n ..`.
///
/// One token (`n == 1`, every step of generating a reply) uses each weight once, so nothing is kept:
///
/// ```text
///   for each run of weight rows:      rows_dot(rows, the token)      decoded and multiplied in one pass
/// ```
///
/// A prompt uses every weight row `n` times, so rows are dequantised once and kept for a while:
///
/// ```text
///   for each block of weight rows (dequantised once, small enough to stay in the core's own cache):
///       for each three token rows:                 they stay in the first-level cache
///           for each weight row of the block:      dot3(weight row, the three token rows)
/// ```
///
/// The order of these loops, and taking three products at a time, is for speed only. Measured, the
/// product of a prompt is limited by memory, not by arithmetic: the plain order (for each weight
/// row, every token row) moves four bytes between cache levels for every multiplication, and the
/// order above about a third of that. Every value is the same [`dot`] of the same two rows in any
/// order; `dot3` returns the bits of three `dot`s.
fn row_products(
    x: &[f32],
    n: usize,
    cols: usize,
    total: usize,
    append_row: impl Fn(usize, &mut Vec<f32>) -> Result<()> + Sync,
    rows_dot: impl Fn(usize, &[f32], &mut [f32], &mut Vec<f32>) -> Result<()> + Sync,
) -> Result<Vec<f32>> {
    // Each task takes ROWS_PER_TASK consecutive weight rows, so that one parallel task is not created
    // per row: with a single token, a 150,000-row output layer would otherwise spend more time
    // handing out work than computing.
    // A multiple of three, as is `block_rows`, so that the three-at-once kernel takes all the rows
    // but the last one or two of the matrix.
    const ROWS_PER_TASK: usize = 30;
    let block_rows = (BLOCK_VALUES / cols.max(1)).clamp(3, ROWS_PER_TASK) / 3 * 3;
    // Inside a chunk of another job the tasks run one after another on this thread anyway: one token's rows
    // then go in one call, which reads ahead across all of them (`quant::simd::dot_rows`).
    let rows_per_task = if n == 1 && pool::in_chunk() { total.max(1) } else { ROWS_PER_TASK };
    let mut by_output = vec![0.0f32; total * n];
    let (dot, dot3) = (dot::implementation(), dot::implementation3());
    let x = Aligned::copy_of(x);
    let x = x.as_slice();
    let failed = FirstError::default();
    pool::global().for_each_chunk_mut(&mut by_output, n * rows_per_task, |task, chunk| {
        if n == 1 {
            if let Err(error) = rows_dot(task * rows_per_task, x, chunk, &mut Vec::new()) {
                failed.set(error);
            }
            return;
        }
        let mut rows = Aligned::with_capacity(block_rows * cols);
        for (block, values) in chunk.chunks_mut(n * block_rows).enumerate() {
            let first = task * ROWS_PER_TASK + block * block_rows;
            rows.clear();
            for r in first..first + values.len() / n {
                if let Err(error) = append_row(r, rows.tail()) {
                    return failed.set(error);
                }
            }
            let rows = rows.as_slice();
            let block = rows.len() / cols;
            let row = |i: usize| &rows[i * cols..(i + 1) * cols];
            let token = |t: usize| &x[t * cols..(t + 1) * cols];
            if n >= 3 && cols <= TOKENS_IN_L1_COLS {
                // Three token rows at a time stay in the first-level cache while every weight row of
                // the block passes by once: a weight row is read from the slower cache once per three
                // tokens, not once per token.
                for t in (0..n - n % 3).step_by(3) {
                    for i in 0..block {
                        let [a, b, c] = dot3(row(i), [token(t), token(t + 1), token(t + 2)]);
                        values[i * n + t..i * n + t + 3].copy_from_slice(&[a, b, c]);
                    }
                }
                for t in n - n % 3..n {
                    for i in 0..block {
                        values[i * n + t] = dot(token(t), row(i));
                    }
                }
            } else {
                // One token row at a time against three weight rows: for rows so wide that three
                // token rows do not fit the first-level cache.
                for t in 0..n {
                    for i in (0..block - block % 3).step_by(3) {
                        let [a, b, c] = dot3(token(t), [row(i), row(i + 1), row(i + 2)]);
                        (values[i * n + t], values[(i + 1) * n + t], values[(i + 2) * n + t]) = (a, b, c);
                    }
                    for i in block - block % 3..block {
                        values[i * n + t] = dot(token(t), row(i));
                    }
                }
            }
        }
    });
    failed.into_result()?;
    Ok(by_output)
}

/// The fast products of `total` weight rows with `n` packed tokens, in the layout of [`row_products`]:
/// `rows_packed(first, values)` fills `values` with rows `first .. first + values.len() / n`, each with
/// its `n` tokens ([`StoredRows::packed_rows`]).
///
/// The rows are shared out in whole groups of eight, which `packed` decodes together, and in enough tasks
/// to keep every thread busy even for a matrix of few rows and many tokens.
fn packed_products(
    n: usize,
    total: usize,
    rows_packed: impl Fn(usize, &mut [f32]) -> Result<()> + Sync,
) -> Result<Vec<f32>> {
    let pool = pool::global();
    // Inside a chunk of another job (a mixture's pieces of experts, `Model::moe`) the tasks would run one after
    // another on this thread anyway: one call then takes all the rows, so that the kernel reads ahead across
    // all of them (`packed::products`).
    let rows_per_task = match pool::in_chunk() {
        true => total.max(1),
        false => (total / (4 * pool.threads().max(1)) / 8 * 8).clamp(8, 64),
    };
    let mut by_output = vec![0.0f32; total * n];
    if by_output.is_empty() {
        return Ok(by_output);
    }
    let failed = FirstError::default();
    pool.for_each_chunk_mut(&mut by_output, n * rows_per_task, |task, chunk| {
        if let Err(error) = rows_packed(task * rows_per_task, chunk) {
            failed.set(error);
        }
    });
    failed.into_result()?;
    Ok(by_output)
}

/// The first error of the chunks of one parallel job. A chunk function cannot return an error to the
/// caller of the pool, so it leaves it here and stops; the caller looks when the job is done.
#[derive(Default)]
struct FirstError(std::sync::Mutex<Option<Error>>);

impl FirstError {
    fn set(&self, error: Error) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(error);
    }

    fn into_result(self) -> Result<()> {
        self.0.into_inner().unwrap_or_else(|e| e.into_inner()).map_or(Ok(()), Err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `rows` random rows of `cols` values of a block format, their block scales finite and modest (random bytes
    /// elsewhere), and the bytes of one row.
    fn random_rows(dtype: DTypeId, rows: usize, cols: usize, seed: u64) -> (Vec<u8>, usize) {
        let (block_bytes, values, scales): (usize, usize, &[usize]) = match dtype {
            DTypeId::GgmlQ4_0 => (18, 32, &[0]),
            DTypeId::GgmlQ5_0 => (22, 32, &[0]),
            DTypeId::GgmlQ8_0 => (34, 32, &[0]),
            DTypeId::GgmlQ4K => (144, 256, &[0, 2]),
            DTypeId::GgmlQ5K => (176, 256, &[0, 2]),
            DTypeId::GgmlQ6K => (210, 256, &[208]),
            _ => unreachable!("a block format of the fast mode"),
        };
        let mut state = seed;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let mut bytes: Vec<u8> = (0..rows * cols / values * block_bytes).map(|_| next() as u8).collect();
        for blk in bytes.chunks_exact_mut(block_bytes) {
            for &at in scales {
                let scale = (next() % 1000) as f32 / 1e4;
                blk[at..at + 2].copy_from_slice(&crate::dtype::f32_to_f16_bits(scale).to_le_bytes());
            }
        }
        (bytes, cols / values * block_bytes)
    }

    const FAST_FORMATS: [DTypeId; 6] =
        [DTypeId::GgmlQ4_0, DTypeId::GgmlQ5_0, DTypeId::GgmlQ8_0, DTypeId::GgmlQ4K, DTypeId::GgmlQ5K, DTypeId::GgmlQ6K];

    /// The fast products of stored rows are `packed::products` of the same rows and the packed activations, for
    /// all the rows, for a run of them (as an expert's rows are taken), with the activations made ready beforehand,
    /// and in a group of all six formats; the exact products are `dot` of the dequantised rows.
    #[test]
    fn products_of_stored_rows_are_the_packed_products_and_the_dots() {
        let (cols, n, rows) = (512, 3, 19);
        let x: Vec<f32> = (0..n * cols).map(|i| ((i * 7919) % 211) as f32 / 50.0 - 2.0).collect();
        let stored: Vec<(DTypeId, Vec<u8>, usize)> = FAST_FORMATS
            .into_iter()
            .enumerate()
            .map(|(k, dtype)| {
                let (bytes, row_bytes) = random_rows(dtype, rows, cols, k as u64);
                (dtype, bytes, row_bytes)
            })
            .collect();
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let (mut all_fast, mut all_exact) = (Vec::new(), Vec::new());
        for (dtype, bytes, row_bytes) in &stored {
            let w = StoredRows::new(*dtype, bytes, *row_bytes, cols);
            assert_eq!((w.rows(), w.cols()), (rows, cols));
            let FastCpu::Integer(packing) = w.fast_cpu() else { panic!("{dtype:?} has integer products") };
            let input = PackedRows::pack(&x, n, cols, packing);
            let mut want = vec![0.0f32; rows * n];
            packed::products(*dtype, bytes, *row_bytes, &input, &mut want);
            assert_eq!(bits(&products(&x, n, &w, Precision::Fast, 0, rows).unwrap()), bits(&want), "{dtype:?}");
            // Rows 5 .. 12.
            let some = products(&x, n, &w, Precision::Fast, 5, 7).unwrap();
            assert_eq!(bits(&some), bits(&want[5 * n..12 * n]), "{dtype:?} rows from 5");
            let ready = PreparedInput::new(x.clone(), n, cols, Some(w.fast_cpu()));
            assert_eq!(bits(&ready.products(&w, 5, 7).unwrap()), bits(&want[5 * n..12 * n]), "{dtype:?} made ready");
            all_fast.extend_from_slice(&want);
            // Exactly: the dot product of each dequantised row with each token's activations.
            let exact = products(&x, n, &w, Precision::Exact, 0, rows).unwrap();
            let mut row = Vec::new();
            for r in 0..rows {
                w.row(r, &mut row).unwrap();
                for t in 0..n {
                    let want = dot::dot_reference(&x[t * cols..(t + 1) * cols], &row);
                    assert_eq!(exact[r * n + t].to_bits(), want.to_bits(), "{dtype:?} exact, row {r} token {t}");
                }
            }
            all_exact.extend_from_slice(&exact);
        }
        // All six formats in one group: each part as it is alone, in either mode and in a mixture of the two.
        let group = |precision: &dyn Fn(usize) -> Precision| {
            let parts: Vec<(StoredRows<'_>, Precision)> = stored
                .iter()
                .enumerate()
                .map(|(k, (dtype, bytes, row_bytes))| (StoredRows::new(*dtype, bytes, *row_bytes, cols), precision(k)))
                .collect();
            group_products(&x, n, &parts).unwrap()
        };
        assert_eq!(bits(&group(&|_| Precision::Fast)), bits(&all_fast));
        assert_eq!(bits(&group(&|_| Precision::Exact)), bits(&all_exact));
        let mixed = group(&|k| if k % 2 == 0 { Precision::Fast } else { Precision::Exact });
        for k in 0..stored.len() {
            let part = k * rows * n..(k + 1) * rows * n;
            let want = if k % 2 == 0 { &all_fast[part.clone()] } else { &all_exact[part.clone()] };
            assert_eq!(bits(&mixed[part]), bits(want), "part {k} of a mixed group");
        }
        // Laid out token by token, with a scale and a bias.
        let w = StoredRows::new(stored[0].0, &stored[0].1, stored[0].2, cols);
        let by_output = products(&x, n, &w, Precision::Fast, 0, rows).unwrap();
        let bias: Vec<f32> = (0..rows).map(|o| o as f32).collect();
        let y = lay_out_affine(&by_output, n, rows, Some(&bias), Some(0.5));
        assert_eq!(y[2 * rows + 7], by_output[7 * n + 2] * 0.5 + 7.0);
        assert_eq!(lay_out_affine(&by_output, n, rows, None, None)[rows + 3], by_output[3 * n + 1]);
        // Rows gathered by index, as values and as stored.
        let ids = [3u32, 0, 18, 3];
        let (values, raw) = (gather(&w, &ids).unwrap(), gather_stored(&w, &ids));
        let mut row = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            w.row(id as usize, &mut row).unwrap();
            assert_eq!(bits(&values[i * cols..(i + 1) * cols]), bits(&row));
            let at = id as usize * w.row_bytes();
            assert_eq!(raw[i * w.row_bytes()..(i + 1) * w.row_bytes()], w.bytes()[at..at + w.row_bytes()]);
        }
    }

    #[test]
    fn products_are_the_reference_dot_of_every_pair_in_every_loop_order() {
        // Deterministic values of mixed size and sign.
        let values = |seed: usize, n: usize| -> Vec<f32> {
            (0..n).map(|i| (((i * 2_654_435_761 + seed * 40_503) >> 7) % 2001) as f32 / 37.0 - 27.0).collect()
        };
        // Narrow rows take three tokens at a time; rows wider than TOKENS_IN_L1_COLS take three weight
        // rows at a time; one token takes the row-by-row path. Counts that are not multiples of three
        // exercise the leftovers, and 67 rows span three tasks.
        for (total, cols) in [(1, 40), (7, 40), (67, 96), (5, TOKENS_IN_L1_COLS + 8)] {
            let w = values(1, total * cols);
            for n in [1, 2, 3, 4, 7] {
                let x = values(2 + n, n * cols);
                let got = row_products(
                    &x,
                    n,
                    cols,
                    total,
                    |r, out| {
                        out.extend_from_slice(&w[r * cols..(r + 1) * cols]);
                        Ok(())
                    },
                    |first, x, out, _| {
                        for (i, product) in out.iter_mut().enumerate() {
                            *product = dot(x, &w[(first + i) * cols..(first + i + 1) * cols]);
                        }
                        Ok(())
                    },
                )
                .unwrap();
                for r in 0..total {
                    for t in 0..n {
                        let want = dot::dot_reference(&x[t * cols..(t + 1) * cols], &w[r * cols..(r + 1) * cols]);
                        assert_eq!(
                            got[r * n + t].to_bits(),
                            want.to_bits(),
                            "{total}x{cols}, {n} tokens: row {r}, token {t}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn an_aligned_buffer_starts_on_a_cache_line() {
        for capacity in [0, 1, 100, 4096] {
            let mut buffer = Aligned::with_capacity(capacity);
            buffer.tail().extend((0..capacity).map(|i| i as f32));
            assert_eq!(buffer.as_slice().as_ptr() as usize % 64, 0);
            assert_eq!(buffer.as_slice().len(), capacity);
            buffer.clear();
            assert!(buffer.as_slice().is_empty());
        }
        assert_eq!(Aligned::copy_of(&[1.0, 2.0]).as_slice(), [1.0, 2.0]);
    }
}
