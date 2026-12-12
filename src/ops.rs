//! The operations a model's graph is made of besides its matrix products: normalisation, the
//! activations of a feed-forward block, softmax and the rotary position embedding, on rows of f32 on the CPU.
//!
//! Each is the graph's expression, value by value; a GPU kernel that computes one of them gives the same bits. Long
//! inputs (a prompt's rows) are spread over the thread pool ([`crate::pool`]); how they are spread changes no
//! value.

use crate::dot::{self, dot};
use crate::{math, pool};

/// `rms_norm(x, eps) * w` over each row of `width` values (the normalisation, then the weight):
///
/// ```text
///   y_i = x_i / sqrt(mean(x^2) + eps) * w_i
/// ```
// As ggml_rms_norm, then the weight.
pub fn rms_norm(x: &mut [f32], width: usize, eps: f32, w: &[f32]) {
    // Rows spread over the thread pool for a prompt (each row as before).
    for_rows(x, width, |row| {
        // The sum of squares is the dot product of the row with itself, by its definition
        // (`dot.rs`), so that a GPU kernel written to that definition computes the same bits.
        let mean = dot(row, row) / width as f32;
        let scale = 1.0 / (mean + eps).sqrt();
        for (v, wi) in row.iter_mut().zip(w) {
            *v = *v * scale * wi;
        }
    });
}

/// `f` for each row of `width` values of `x`: on the calling thread for a few rows (a generated token's), spread
/// over the thread pool for more (a prompt's), about 16,384 values a task so that handing out a task costs little
/// beside computing it.
fn for_rows(x: &mut [f32], width: usize, f: impl Fn(&mut [f32]) + Sync) {
    let per_task = (16_384 / width.max(1)).max(1) * width;
    if x.len() <= per_task {
        x.chunks_exact_mut(width).for_each(f);
    } else {
        pool::global().for_each_chunk_mut(x, per_task, |_, piece| piece.chunks_exact_mut(width).for_each(&f));
    }
}

/// SITU of inkling2_loop's experts, written into `g`: "situ_beta * tanh(gate / situ_beta) * sigmoid(gate) *
/// (situ_lb * tanh(up / situ_lb) if situ_lb > 0 else up)", in that order.
// llama.cpp's LLM_FFN_SITU.
pub fn situ(g: &mut [f32], u: &[f32], beta: f32, linear_beta: f32) {
    for (gi, &ui) in g.iter_mut().zip(u) {
        let up = if linear_beta > 0.0 { linear_beta * math::tanh(ui / linear_beta) } else { ui };
        *gi = beta * math::tanh(*gi / beta) * math::sigmoid(*gi) * up;
    }
}

/// `silu(g) * u`, the SwiGLU gate: `g / (1 + exp(-g)) * u`, written into `g`.
///
/// Spread over the thread pool: for a prompt this is millions of `exp` calls, which on one thread
/// took a fifteenth of the whole prompt's time. Each value is computed as before.
pub fn swiglu(g: &mut [f32], u: &[f32]) {
    // Values per task: enough that handing out a task costs little beside computing it.
    const PER_TASK: usize = 2048;
    debug_assert_eq!(g.len(), u.len());
    pool::global().for_each_chunk_mut(g, PER_TASK, |task, piece| math::swiglu_slice(piece, &u[task * PER_TASK..]));
}

/// gpt-oss's activation, written into `g`:
/// `x = min(g, 7); y = clip(u, -7, 7); x / (1 + exp(-1.702 x)) * (y + 1)`.
pub fn swiglu_oai(g: &mut [f32], u: &[f32]) {
    const PER_TASK: usize = 2048;
    const ALPHA: f32 = 1.702;
    const LIMIT: f32 = 7.0;
    debug_assert_eq!(g.len(), u.len());
    pool::global().for_each_chunk_mut(g, PER_TASK, |task, piece| {
        for (gi, ui) in piece.iter_mut().zip(&u[task * PER_TASK..]) {
            let x = gi.min(LIMIT);
            let y = ui.clamp(-LIMIT, LIMIT);
            *gi = x / (1.0 + math::exp(-ALPHA * x)) * (y + 1.0);
        }
    });
}

/// `gelu_tanh(g) * u`, the gate of Gemma's feed-forward, written into `g`:
///
/// ```text
///   gelu_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2 / pi) * x * (1 + 0.044715 * x * x)))
/// ```
///
/// The formula is evaluated in f32 for each value, not looked up in a table.
///
/// Spread over the thread pool, as [`swiglu`] is.
// ggml's CPU backend looks the result up in a table of F16 values instead; using that table brought results no
// closer to llama.cpp's in the comparisons made.
pub fn geglu(g: &mut [f32], u: &[f32]) {
    const PER_TASK: usize = 2048;
    debug_assert_eq!(g.len(), u.len());
    pool::global().for_each_chunk_mut(g, PER_TASK, |task, piece| {
        let u = &u[task * PER_TASK..];
        gelu_tanh_with(piece, |i, gelu| gelu * u[i]);
    });
}

/// `x[i] = finish(i, gelu_tanh(x[i]))` for every i, the formula of [`gelu_tanh`] operation for operation: its
/// `tanh` for a run of values at once ([`math::tanh_slice`], the bits of [`math::tanh`]), the arithmetic around it
/// as written there.
fn gelu_tanh_with(x: &mut [f32], finish: impl Fn(usize, f32) -> f32) {
    /// Values a run: their tanh arguments stay on the stack.
    const RUN: usize = 256;
    let k = (2.0 / std::f32::consts::PI).sqrt();
    let mut t = [0.0f32; RUN];
    for (run, values) in x.chunks_mut(RUN).enumerate() {
        let t = &mut t[..values.len()];
        for (t, &v) in t.iter_mut().zip(values.iter()) {
            *t = k * v * (1.0 + 0.044715 * v * v);
        }
        math::tanh_slice(t);
        for (i, (v, &t)) in values.iter_mut().zip(t.iter()).enumerate() {
            *v = finish(RUN * run + i, 0.5 * *v * (1.0 + t));
        }
    }
}

/// `gelu_tanh(x)` in place, the GELU of `torch.nn.GELU(approximate="tanh")`:
///
/// ```text
///   y = 0.5 * x * (1 + tanh(sqrt(2 / pi) * x * (1 + 0.044715 * x * x)))
/// ```
///
/// evaluated in f32 for each value, with [`math::tanh`], not looked up in a table. [`geglu`] is this times a second
/// row.
pub fn gelu_tanh(x: &mut [f32]) {
    pool::global().for_each_chunk_mut(x, 4096, |_, piece| gelu_tanh_with(piece, |_, gelu| gelu));
}

/// `gelu_erf(x)` in place, the exact GELU (`torch.nn.GELU()`):
///
/// ```text
///   y = 0.5 * x * (1 + erf(x / sqrt(2)))
/// ```
///
/// erf in float64, rounded once to float32. The error function is
/// the `libm` crate's (FreeBSD's), the same on every CPU.
pub fn gelu_erf(x: &mut [f32]) {
    pool::global().for_each_chunk_mut(x, 4096, |_, piece| {
        for v in piece {
            let t = f64::from(*v);
            *v = (0.5 * t * (1.0 + libm::erf(t / std::f64::consts::SQRT_2))) as f32;
        }
    });
}

/// `layer_norm(x, w, b, eps)` over each row of `width` values, in place, in the order PyTorch's arithmetic takes:
///
/// ```text
///   mean = sum(x) / width;   c = x - mean;   var = dot(c, c) / width
///   y_i = c_i / sqrt(var + eps) * w_i + b_i
/// ```
///
/// The sums are the defined ones ([`dot::sum`], [`dot()`]). A model's graph gives the expression and leaves its
/// rounding to the runtime; the order that scales by the reciprocal instead is [`layer_norm_scaled`], whose
/// results differ from these in the last bits.
pub fn layer_norm(x: &mut [f32], width: usize, eps: f32, w: &[f32], b: &[f32]) {
    for_rows(x, width, |row| {
        let mean = dot::sum(row) / width as f32;
        for v in row.iter_mut() {
            *v -= mean;
        }
        let variance = dot(row, row) / width as f32;
        let scale = (variance + eps).sqrt();
        for ((v, w), b) in row.iter_mut().zip(w).zip(b) {
            *v = *v / scale * w + b;
        }
    });
}

/// `layer_norm(x, w, b, eps)` over each row of `width` values, in place, normalised first, then the weight and the
/// bias: the centred values are multiplied by one reciprocal a row,
///
/// ```text
///   mean = sum(x) / width;   c = x - mean;   var = dot(c, c) / width
///   y_i = c_i * (1 / sqrt(var + eps)) * w_i + b_i
/// ```
///
/// BERT's layer norm, computed this way. [`layer_norm`] divides each value instead.
// As ggml_norm, then the weight and the bias: BERT's layer norm as llama.cpp computes it.
pub fn layer_norm_scaled(x: &mut [f32], width: usize, eps: f32, w: &[f32], b: &[f32]) {
    for_rows(x, width, |row| {
        let mean = dot::sum(row) / width as f32;
        for v in row.iter_mut() {
            *v -= mean;
        }
        let variance = dot(row, row) / width as f32;
        let scale = 1.0 / (variance + eps).sqrt();
        for ((v, w), b) in row.iter_mut().zip(w).zip(b) {
            *v = *v * scale * w + b;
        }
    });
}

/// `silu(x)` in place.
pub fn silu(x: &mut [f32]) {
    // Spread over the thread pool, as [`swiglu`] is (Qwen3.5's convolution output on the CPU: about 6,000
    // values a token and layer, on one thread a fifth of a prompt's time); a task large enough that one token's
    // values stay on the calling thread.
    const PER_TASK: usize = 8192;
    if x.len() <= PER_TASK {
        math::silu_slice(x);
    } else {
        pool::global().for_each_chunk_mut(x, PER_TASK, |_, piece| math::silu_slice(piece));
    }
}

/// `softmax` over a slice in place: `exp(s - max) / sum(exp(s - max))`.
pub fn softmax(s: &mut [f32]) {
    let max = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    // exp(v - max): the difference rounded, then `exp` (eight at a time, the same bits).
    for v in s.iter_mut() {
        *v -= max;
    }
    math::exp_slice(s);
    // The defined sum (`dot::sum`), which a GPU can compute in the same order.
    let sum = dot::sum(s);
    for v in s.iter_mut() {
        *v /= sum;
    }
}

/// [`softmax`] with one more logit, `sink`, which counts in the maximum and the sum and carries no value
/// (gpt-oss's attention sinks: `m = max(s + [sinks[hh]]); e =
/// [exp(x - m) for x in s]; tot = sum(e) + exp(sinks[hh] - m)`). The sum of `e` is the defined one, then the
/// sink's term is added.
pub fn softmax_with_sink(s: &mut [f32], sink: f32) {
    let max = s.iter().copied().fold(sink, f32::max);
    for v in s.iter_mut() {
        *v -= max;
    }
    math::exp_slice(s);
    let sum = dot::sum(s) + math::exp(sink - max);
    for v in s.iter_mut() {
        *v /= sum;
    }
}

/// The RoPE parameters of a model's graph, with no user overrides.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeParams {
    /// Base frequency.
    pub freq_base: f32,
    /// Frequency scale (1 / scaling factor).
    pub freq_scale: f32,
    /// YaRN extrapolation mix; 0 turns YaRN off.
    pub ext_factor: f32,
    /// Attention scale applied to cos and sin.
    pub attn_factor: f32,
    /// YaRN high-frequency boundary.
    pub beta_fast: f32,
    /// YaRN low-frequency boundary.
    pub beta_slow: f32,
    /// YaRN original context length.
    pub n_ctx_orig: usize,
}

/// YaRN's correction dimensions: the pairs from `beta_fast`'s (rounded down, at least 0) to `beta_slow`'s (rounded
/// up, at most `n_dims - 1`), over which it mixes the two angles.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml.c ggml_rope_yarn_corr_dims
fn yarn_corr_dims(n_dims: usize, n_ctx_orig: usize, freq_base: f32, beta_fast: f32, beta_slow: f32) -> [f32; 2] {
    let dim = |r: f32| {
        n_dims as f32 * math::ln(n_ctx_orig as f32 / (r * 2.0 * std::f32::consts::PI)) / (2.0 * math::ln(freq_base))
    };
    [dim(beta_fast).floor().max(0.0), dim(beta_slow).ceil().min(n_dims as f32 - 1.0)]
}

/// YaRN's angle for one pair: `theta = freq_scale * theta_extrap`, mixed back
/// towards `theta_extrap` over the pairs between the two limits when YaRN is on.
fn yarn_theta(theta_extrap: f32, freq_scale: f32, corr: [f32; 2], i0: usize, ext_factor: f32) -> f32 {
    let theta = freq_scale * theta_extrap;
    if ext_factor == 0.0 {
        return theta;
    }
    let ramp = 1.0 - (((i0 / 2) as f32 - corr[0]) / (corr[1] - corr[0]).max(0.001)).clamp(0.0, 1.0);
    let mix = ramp * ext_factor;
    theta * (1.0 - mix) + theta_extrap * mix
}

/// What YaRN multiplies every cos and sin by: the attention factor, times `1 + 0.1 ln(1 / freq_scale)` when
/// YaRN is on. The same for every pair of a table.
fn yarn_mscale(p: &RopeParams) -> f32 {
    if p.ext_factor == 0.0 { p.attn_factor } else { p.attn_factor * (1.0 + 0.1 * math::ln(1.0 / p.freq_scale)) }
}

/// A position's row of a rotary table from its pairs' angles: `[cos, sin]` of each ([`math::cos_sin_slice`]: this
/// library's own cos and sin, the same bits on every machine), each times `mscale`.
fn turns(angles: &[f32], mscale: f32, row: &mut [f32]) {
    math::cos_sin_slice(angles, row);
    for v in row {
        *v *= mscale;
    }
}

/// The rotary position embedding (RoPE) of `x`, in place.
///
/// `x` is `[n, heads, d]`. In each head, the first `n_rot` values are rotated in pairs; NORM pairs
/// `(i0, i0 + 1)`, NEOX pairs `(i0/2, i0/2 + n_rot/2)`. For pair `i0/2` at position `p`:
///
/// ```text
///   theta = p * base^(-i0/n_rot)          built by repeated f32 multiplication
///   (x0, x1) -> (x0 cos - x1 sin, x0 sin + x1 cos)
/// ```
///
/// `freq_factors` (Llama 3's `rope_freqs`) divide theta per pair.
// As ggml_rope_ext(x, pos, n_rot, mode, p, freq_factors).
#[allow(clippy::too_many_arguments)]
pub fn rope(
    x: &mut [f32],
    pos: &[usize],
    heads: usize,
    d: usize,
    n_rot: usize,
    neox: bool,
    p: &RopeParams,
    freq_factors: Option<&[f32]>,
) {
    rope_apply(x, &rope_table(pos, n_rot, p, freq_factors), heads, d, n_rot, neox);
}

/// The rotation of [`rope`] with a table already made ([`rope_table`] or [`rope_table_multi`]): for
/// each token of `x`, its row of `n_rot / 2` (cos, sin) pairs.
pub fn rope_apply(x: &mut [f32], table: &[f32], heads: usize, d: usize, n_rot: usize, neox: bool) {
    let pairs = n_rot / 2;
    for t in 0..table.len() / n_rot.max(1) {
        // The cos/sin for this position, one per pair, shared by every head.
        let cos_sin = &table[t * 2 * pairs..(t + 1) * 2 * pairs];
        for h in 0..heads {
            let head = &mut x[(t * heads + h) * d..(t * heads + h + 1) * d];
            for i0 in (0..n_rot).step_by(2) {
                let (c, s) = (cos_sin[i0], cos_sin[i0 + 1]);
                let (a, b) = if neox { (i0 / 2, i0 / 2 + n_rot / 2) } else { (i0, i0 + 1) };
                let (x0, x1) = (head[a], head[b]);
                head[a] = x0 * c - x1 * s;
                head[b] = x0 * s + x1 * c;
            }
        }
    }
}

/// The cos and sin of multi-section RoPE (Qwen 3.5's IMROPE when `interleaved`), for tokens
/// with four positions each (t, h, w, e): pair `i` takes its angle from the one its section names.
/// The rotation itself is NEOX's ([`rope_apply`] with `neox`).
///
/// Step by step: the four angles start at the four positions and are all multiplied by `theta_scale` at every
/// pair, in f32.
// As ggml's rope_multi, step for step.
pub fn rope_table_multi(
    pos4: &[[usize; 4]],
    n_rot: usize,
    sections: [usize; 4],
    p: &RopeParams,
    interleaved: bool,
) -> Vec<f32> {
    let n_sect: usize = sections.iter().sum();
    if n_rot == 0 || n_sect == 0 {
        return vec![0.0; 0];
    }
    let theta_scale = math::powf(p.freq_base, -2.0 / n_rot as f32);
    let corr = yarn_corr_dims(n_rot, p.n_ctx_orig, p.freq_base, p.beta_fast, p.beta_slow);
    let mscale = yarn_mscale(p);
    let [s0, s1, s2, _] = sections;
    let mut table = vec![0.0f32; pos4.len() * n_rot];
    // Each position's row alone, rows shared out over the threads (as `rope_table`).
    pool::global().for_each_chunk_mut(&mut table, ROPE_POSITIONS_PER_TASK * n_rot, |task, rows| {
        let mut angles = vec![0.0f32; n_rot / 2];
        for (k, row) in rows.chunks_mut(n_rot).enumerate() {
            let four = &pos4[task * ROPE_POSITIONS_PER_TASK + k];
            let mut theta = four.map(|v| v as f32);
            for (angle, i0) in angles.iter_mut().zip((0..n_rot).step_by(2)) {
                let s = (i0 / 2) % n_sect;
                let which = if interleaved {
                    if s % 3 == 1 && s < 3 * s1 {
                        1
                    } else if s % 3 == 2 && s < 3 * s2 {
                        2
                    } else if s.is_multiple_of(3) && s < 3 * s0 {
                        0
                    } else {
                        3
                    }
                } else if s < s0 {
                    0
                } else if s < s0 + s1 {
                    1
                } else if s < s0 + s1 + s2 {
                    2
                } else {
                    3
                };
                *angle = yarn_theta(theta[which], p.freq_scale, corr, i0, p.ext_factor);
                theta = theta.map(|v| v * theta_scale);
            }
            turns(&angles, mscale, &mut row[..2 * angles.len()]);
        }
    });
    table
}

/// The l2 norm over each row of `width` values, in place:
/// `x / sqrt(sum(x * x) + eps)`, the sum being the defined dot product of the row with itself.
pub fn l2_norm(x: &mut [f32], width: usize, eps: f32) {
    // Rows spread over the thread pool for a prompt, as in [`rms_norm`].
    for_rows(x, width, |row| {
        let root = (dot(row, row) + eps).sqrt();
        for v in row.iter_mut() {
            *v /= root;
        }
    });
}

/// The cos and sin [`rope`] multiplies by: for each position of `pos` and each of the `n_rot / 2`
/// pairs, cos then sin, one position after the other.
///
/// The `cos`, `sin`, power and `ln` are [`math`]'s, defined there, so the table is the same bits on every machine
/// (the platform's own gave Linux and macOS different last bits). A GPU pass that must give the CPU's bits rotates
/// with this table too, computed here and sent to it (tenslib's does): a GPU's functions differ again, and a table
/// of a few thousand values per batch costs nothing to send.
pub fn rope_table(pos: &[usize], n_rot: usize, p: &RopeParams, freq_factors: Option<&[f32]>) -> Vec<f32> {
    if n_rot == 0 {
        return Vec::new();
    }
    let theta_scale = math::powf(p.freq_base, -2.0 / n_rot as f32);
    let corr = yarn_corr_dims(n_rot, p.n_ctx_orig, p.freq_base, p.beta_fast, p.beta_slow);
    let mscale = yarn_mscale(p);
    let mut table = vec![0.0f32; pos.len() * n_rot];
    // Each position's row alone, rows shared out over the threads: a prompt's tables are a few hundred thousand
    // cos and sin, which took gemma-4-E2B 2.3 ms of a 512-token prompt on one thread.
    pool::global().for_each_chunk_mut(&mut table, ROPE_POSITIONS_PER_TASK * n_rot, |task, rows| {
        let mut angles = vec![0.0f32; n_rot / 2];
        for (k, row) in rows.chunks_mut(n_rot).enumerate() {
            let mut theta = pos[task * ROPE_POSITIONS_PER_TASK + k] as f32;
            for (angle, i0) in angles.iter_mut().zip((0..n_rot).step_by(2)) {
                let ff = freq_factors.map_or(1.0, |f| f[i0 / 2]);
                *angle = yarn_theta(theta / ff, p.freq_scale, corr, i0, p.ext_factor);
                theta *= theta_scale;
            }
            turns(&angles, mscale, &mut row[..2 * angles.len()]);
        }
    });
    table
}

/// Positions a task of [`rope_table`] and [`rope_table_multi`] computes.
const ROPE_POSITIONS_PER_TASK: usize = 16;

#[cfg(test)]
mod tests {
    use super::*;

    /// Both layer norms give rows of mean `b` and spread `w` (to rounding) and differ from each other by rounding
    /// only; a prompt's rows, spread over the pool, are a single row's values.
    #[test]
    fn layer_norms_centre_and_scale_each_row() {
        let width = 48;
        let row: Vec<f32> = (0..width).map(|i| ((i * 37 % 19) as f32 - 7.5) * 0.31).collect();
        let (w, b) = (vec![2.0f32; width], vec![0.5f32; width]);
        let (mut divided, mut scaled) = (row.clone(), row.clone());
        layer_norm(&mut divided, width, 1e-12, &w, &b);
        layer_norm_scaled(&mut scaled, width, 1e-12, &w, &b);
        let mean = divided.iter().sum::<f32>() / width as f32;
        let var = divided.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
        assert!((mean - 0.5).abs() < 1e-5 && (var - 4.0).abs() < 1e-4, "{mean} {var}");
        assert!(divided.iter().zip(&scaled).all(|(a, b)| (a - b).abs() <= 4.0 * f32::EPSILON * a.abs().max(1.0)));
        // 600 rows: over the pool, the same bits for each.
        let mut many: Vec<f32> = row.iter().cycle().take(600 * width).copied().collect();
        layer_norm(&mut many, width, 1e-12, &w, &b);
        assert!(many.chunks(width).all(|r| r.iter().zip(&divided).all(|(a, b)| a.to_bits() == b.to_bits())));
    }

    /// The two GELUs at points with known values, their agreement to the tanh form's error, and GEGLU as the tanh
    /// form times its second row, bit for bit.
    #[test]
    fn gelus() {
        let x = [-3.0f32, -1.0, -0.25, 0.0, 0.5, 1.0, 2.0, 6.0];
        let (mut tanh_form, mut exact) = (x.to_vec(), x.to_vec());
        gelu_tanh(&mut tanh_form);
        gelu_erf(&mut exact);
        // 0.5 x (1 + erf(x / sqrt(2))): 0 at 0, 0.8413447 at 1 (the normal distribution's 0.8413447 there), x far out.
        assert_eq!(exact[3], 0.0);
        assert!((exact[5] - 0.841_344_7).abs() < 1e-7 && (exact[7] - 6.0).abs() < 1e-6, "{exact:?}");
        assert!(tanh_form.iter().zip(&exact).all(|(a, b)| (a - b).abs() < 1e-3), "{tanh_form:?} {exact:?}");
        let u = [1.5f32; 8];
        let mut gated = x.to_vec();
        geglu(&mut gated, &u);
        assert!(gated.iter().zip(&tanh_form).all(|(g, t)| g.to_bits() == (t * 1.5).to_bits()));
    }

    /// gpt-oss's sink softmax: a sink of -inf is the plain softmax, bit for bit; a finite sink takes its
    /// share of the sum and no value. swiglu_oai clamps the gate above and the up value both ways.
    #[test]
    fn the_sink_softmax_and_swiglu_oai() {
        let s = [0.3f32, -1.2, 2.5, 0.0, 1.1];
        let (mut plain, mut sunk) = (s.to_vec(), s.to_vec());
        softmax(&mut plain);
        softmax_with_sink(&mut sunk, f32::NEG_INFINITY);
        assert_eq!(
            plain.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            sunk.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let mut sunk = s.to_vec();
        softmax_with_sink(&mut sunk, 3.0);
        let total: f32 = sunk.iter().sum();
        let sink_share = 1.0 / (1.0 + s.iter().map(|v| (v - 3.0).exp()).sum::<f32>());
        assert!((total + sink_share - 1.0).abs() < 1e-6, "{total} {sink_share}");
        let (mut g, u) = (vec![9.0f32, 1.0, -2.0], vec![9.0f32, -9.0, 0.5]);
        swiglu_oai(&mut g, &u);
        let f = |x: f32, y: f32| x / (1.0 + math::exp(-1.702 * x)) * (y + 1.0);
        assert_eq!(g, vec![f(7.0, 7.0), f(1.0, -7.0), f(-2.0, 0.5)]);
    }

    #[test]
    fn rms_norm_and_softmax() {
        let mut x = vec![3.0, 4.0];
        rms_norm(&mut x, 2, 0.0, &[1.0, 2.0]);
        let r = (12.5f32).sqrt();
        assert!((x[0] - 3.0 / r).abs() < 1e-6 && (x[1] - 8.0 / r).abs() < 1e-6);
        let mut s = vec![0.0, 0.0];
        softmax(&mut s);
        assert_eq!(s, [0.5, 0.5]);
    }

    /// Both tanh GELUs, over more values than a task and not a whole number of runs or of registers, are the
    /// formula with [`math::tanh`] for each value, bit for bit.
    #[test]
    fn the_tanh_gelus_are_the_formula_value_by_value() {
        let n = 2 * 4096 + 259;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.618_034).fract() * 24.0 - 12.0).collect();
        let u: Vec<f32> = (0..n).map(|i| 1.5 - (i % 7) as f32 * 0.4).collect();
        let k = (2.0 / std::f32::consts::PI).sqrt();
        let formula = |v: f32| 0.5 * v * (1.0 + math::tanh(k * v * (1.0 + 0.044715 * v * v)));
        let (mut plain, mut gated) = (x.clone(), x.clone());
        gelu_tanh(&mut plain);
        geglu(&mut gated, &u);
        for i in 0..n {
            assert_eq!(plain[i].to_bits(), formula(x[i]).to_bits(), "gelu_tanh({})", x[i]);
            assert_eq!(gated[i].to_bits(), (formula(x[i]) * u[i]).to_bits(), "geglu({}, {})", x[i], u[i]);
        }
    }

    #[test]
    fn geglu_is_the_tanh_form_of_gelu() {
        // gelu(0) = 0; for large x it is x; for very negative x it is 0; gelu(1) = 0.841192 (tanh form).
        let mut g = vec![0.0, 1.0, 12.0, -12.0, 1.0];
        geglu(&mut g, &[1.0, 1.0, 1.0, 1.0, 2.0]);
        assert_eq!((g[0], g[2], g[3]), (0.0, 12.0, 0.0));
        assert!((g[1] - 0.841_192).abs() < 1e-6, "{}", g[1]);
        assert_eq!(g[4], g[1] * 2.0);
    }

    #[test]
    fn swiglu_gates_every_value() {
        // More values than one task, and not a whole number of tasks.
        let n = 5000;
        let mut g: Vec<f32> = (0..n).map(|i| i as f32 / 500.0 - 5.0).collect();
        let u: Vec<f32> = (0..n).map(|i| 1.0 + i as f32).collect();
        let want: Vec<f32> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + math::exp(-g)) * u).collect();
        swiglu(&mut g, &u);
        assert_eq!(g, want);
    }

    #[test]
    fn rope_rotates_pairs() {
        let p = RopeParams {
            freq_base: 10000.0,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            n_ctx_orig: 4096,
        };
        // Position 0 leaves values unchanged.
        let mut x = vec![1.0, 2.0, 3.0, 4.0];
        rope(&mut x, &[0], 1, 4, 4, false, &p, None);
        assert_eq!(x, [1.0, 2.0, 3.0, 4.0]);
        // Position 1, NORM: pair (0,1) rotates by 1 radian.
        let mut x = vec![1.0, 0.0, 1.0, 0.0];
        rope(&mut x, &[1], 1, 4, 4, false, &p, None);
        assert!((x[0] - 1f32.cos()).abs() < 1e-6 && (x[1] - 1f32.sin()).abs() < 1e-6);
        // NEOX pairs (0, 2) instead.
        let mut x = vec![1.0, 1.0, 0.0, 0.0];
        rope(&mut x, &[1], 1, 4, 4, true, &p, None);
        assert!((x[0] - 1f32.cos()).abs() < 1e-6 && (x[2] - 1f32.sin()).abs() < 1e-6);
    }
}
