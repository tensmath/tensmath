//! How fast the element-wise operations are on the CPU this runs on: the functions a model applies to every
//! activation between its matrix products.
//!
//! ```text
//!   cargo run --release --example ops
//! ```
//!
//! Each is timed on one thread over rows of 4096 values that stay in the cache, and the figure is nanoseconds a
//! value (the best of a few runs). A matrix product costs a fraction of a nanosecond for each weight and
//! activation (`--example formats`), and reads thousands of weights for each activation: these operations matter
//! where one of them is many times slower than the others.

use std::time::Instant;

use tensmath::packing::{PackedRows, Packing};
use tensmath::{math, ops, pool};

const WIDTH: usize = 4096;
const ROWS: usize = 64;

/// Nanoseconds a value for one call of `f` over `values` values: the best of many, after a fifth of a second of
/// calls to warm up (a system that has just started a thread may run it slowly, or on a slower core, at first).
fn nanoseconds(values: usize, mut f: impl FnMut()) -> f64 {
    let started = Instant::now();
    while started.elapsed().as_secs_f64() < 0.2 {
        f();
    }
    let mut best = f64::INFINITY;
    for _ in 0..25 {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    best * 1e9 / values as f64
}

fn main() {
    pool::set_threads(1);
    // Activations of the size a model's are: within a few units of zero, both signs.
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let x: Vec<f32> = (0..ROWS * WIDTH)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 12.0
        })
        .collect();
    let weights = vec![1.0f32; WIDTH];
    let n = ROWS * WIDTH;
    let mut work = x.clone();
    let mut report = |name: &str, f: &mut dyn FnMut(&mut [f32])| {
        let ns = nanoseconds(n, || {
            work.copy_from_slice(&x);
            f(&mut work);
        });
        // The copy that restores the input is in every figure, and small beside any of them.
        println!("{name:<30} {ns:>7.2} ns a value");
    };
    println!("{}, one thread", std::env::consts::ARCH);
    report("copy only", &mut |_| {});
    // The platform's own functions, for comparison: what code that does not need the same bits everywhere calls.
    report("the platform's exp", &mut |w| w.iter_mut().for_each(|v| *v = v.exp()));
    report("the platform's ln (of |x|)", &mut |w| w.iter_mut().for_each(|v| *v = v.abs().ln()));
    report("math::ln_slice (of |x|)", &mut |w| {
        w.iter_mut().for_each(|v| *v = v.abs());
        math::ln_slice(w);
    });
    report("math::exp, value by value", &mut |w| w.iter_mut().for_each(|v| *v = math::exp(*v)));
    report("math::exp_slice", &mut |w| math::exp_slice(w));
    report("math::tanh, value by value", &mut |w| w.iter_mut().for_each(|v| *v = math::tanh(*v)));
    report("math::tanh_slice", &mut |w| math::tanh_slice(w));
    report("math::silu_slice", &mut |w| math::silu_slice(w));
    report("math::swiglu_slice", &mut |w| math::swiglu_slice(w, &x));
    report("ops::gelu_tanh", &mut |w| ops::gelu_tanh(w));
    report("ops::gelu_erf", &mut |w| ops::gelu_erf(w));
    report("ops::softmax (rows)", &mut |w| w.as_chunks_mut::<WIDTH>().0.iter_mut().for_each(|row| ops::softmax(row)));
    report("ops::rms_norm (rows)", &mut |w| {
        w.as_chunks_mut::<WIDTH>().0.iter_mut().for_each(|row| ops::rms_norm(row, WIDTH, 1e-6, &weights));
    });
    report("ops::layer_norm (rows)", &mut |w| {
        let rows = w.as_chunks_mut::<WIDTH>().0.iter_mut();
        rows.for_each(|row| ops::layer_norm(row, WIDTH, 1e-6, &weights, &weights));
    });
    report("packing to Q8_0 (rows)", &mut |w| {
        w.as_chunks::<WIDTH>().0.iter().for_each(|row| {
            std::hint::black_box(PackedRows::pack(row, 1, WIDTH, Packing::Q8_0));
        });
    });
    report("packing to Q8_K (rows)", &mut |w| {
        w.as_chunks::<WIDTH>().0.iter().for_each(|row| {
            std::hint::black_box(PackedRows::pack(row, 1, WIDTH, Packing::Q8K));
        });
    });
    // The rotary tables: a cos and a sin for each position and pair, as a model with heads of 128 values makes
    // them for a prompt of 512 tokens.
    let positions: Vec<usize> = (0..512).collect();
    let params = ops::RopeParams {
        freq_base: 500_000.0,
        freq_scale: 1.0,
        ext_factor: 0.0,
        attn_factor: 1.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
        n_ctx_orig: 4096,
    };
    let pairs = positions.len() * 64;
    let ns = nanoseconds(pairs, || {
        std::hint::black_box(ops::rope_table(&positions, 128, &params, None));
    });
    println!("{:<30} {ns:>7.2} ns a pair", "ops::rope_table (cos, sin)");
}
