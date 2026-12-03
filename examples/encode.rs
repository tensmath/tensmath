//! How fast float32 values are written to each block format this library writes, on the CPU this runs on.
//!
//! ```text
//!   cargo run --release --example encode [threads]
//! ```
//!
//! Each format writes 4096 rows of 4096 values (a 16M-value matrix, as a model's larger tensors are) on the thread
//! pool, `threads` threads (all of the default pool's when not given); the figure is millions of values a second, and
//! the time a 7-billion-value model would take at that rate.

use std::time::Instant;

use tensmath::{DTypeId, pool, quant};

fn main() {
    if let Some(threads) = std::env::args().nth(1).and_then(|t| t.parse().ok()) {
        pool::set_threads(threads);
    }
    let n = 4096 * 4096;
    // Values of a spread like a model's weights, made without a random number generator.
    let values: Vec<f32> =
        (0..n).map(|i| (((i as u64 * 2_654_435_761) % 10_007) as f32 / 5003.5 - 1.0).powi(3)).collect();
    let formats = [
        "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_NL", "IQ4_XS", "IQ3_XXS",
        "IQ3_S", "IQ2_S", "TQ1_0", "TQ2_0", "MXFP4", "NVFP4", "Q1_0", "Q2_0",
    ];
    println!("{} threads, {} values", pool::global().threads(), n);
    println!("{:>8}  {:>12}  {:>14}", "format", "Mvalues/s", "7B model, s");
    for name in formats {
        let dtype: DTypeId = DTypeId::from_ggml_name(name).expect("a ggml type").dtype;
        let started = Instant::now();
        let bytes = quant::quantize(dtype, &values).expect("written");
        let seconds = started.elapsed().as_secs_f64();
        std::hint::black_box(bytes);
        let rate = n as f64 / seconds / 1e6;
        println!("{name:>8}  {rate:>12.1}  {:>14.0}", 7e9 / (rate * 1e6));
    }
}
