//! What this library does with each stored format on the CPU it runs on, and how fast.
//!
//! ```text
//!   cargo run --release --example formats            every format, the pool's default threads
//!   cargo run --release --example formats -- 4       on 4 threads
//!   cargo run --release --example formats -- 1 iq    on 1 thread, the formats with "iq" in their names
//! ```
//!
//! For each format that converts to f32, a matrix of 2048 x 2048 random weights is decoded and multiplied with one
//! row of activations and with 64, exactly and fast ([`tensmath::linear::Precision`]). The figures are billions of
//! weight-activation products a second (the decoder's: billions of values a second); "how" says what a fast product
//! is for that format on this CPU ([`tensmath::linear::FastCpu`]).

use std::time::Instant;

use tensmath::linear::{self, FastCpu, Precision, StoredRows};
use tensmath::{DTypeId, DTypeKind, dtype, pool};

const ROWS: usize = 2048;
const COLS: usize = 2048;

/// Random bytes, the same for every run (a xorshift generator).
fn random_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        })
        .collect()
}

/// `len` bytes of weights of a format: random codes, with scales of the size a model's have. Left to chance, a
/// 32-bit float or a power-of-two scale would often be near the smallest or the largest number there is, and the
/// products with it would overflow or fall below the normal range, which a processor computes many times more
/// slowly than the numbers of a model.
fn weights(id: DTypeId, len: usize) -> Vec<u8> {
    let mut bytes = random_bytes(len, 1 + id as u64);
    let modest = |b: &[u8]| (f32::from(b[0]) - 127.5) / 512.0;
    match id {
        DTypeId::Float32 => bytes.as_chunks_mut::<4>().0.iter_mut().for_each(|c| *c = modest(c).to_le_bytes()),
        DTypeId::Float64 => {
            bytes.as_chunks_mut::<8>().0.iter_mut().for_each(|c| *c = f64::from(modest(c)).to_le_bytes());
        }
        DTypeId::Bfloat16 => {
            bytes.as_chunks_mut::<2>().0.iter_mut().for_each(|c| *c = dtype::f32_to_bf16_bits(modest(c)).to_le_bytes());
        }
        // Powers of two near 1: E8M0 values, and MXFP4's scale, the first byte of each block of 17.
        DTypeId::Float8E8m0fnu => bytes.iter_mut().for_each(|b| *b = 120 + *b % 8),
        DTypeId::GgmlMxfp4 => bytes.as_chunks_mut::<17>().0.iter_mut().for_each(|c| c[0] = 120 + c[0] % 8),
        // Q8_K's scale is a 32-bit float, the first four bytes of each block of 292.
        DTypeId::GgmlQ8K => {
            bytes.as_chunks_mut::<292>().0.iter_mut().for_each(|c| c[..4].copy_from_slice(&0.01f32.to_le_bytes()));
        }
        _ => {}
    }
    bytes
}

/// The seconds one call of `f` takes: the best of a few, after one to warm up.
fn seconds(mut f: impl FnMut()) -> f64 {
    f();
    let mut best = f64::INFINITY;
    let started = Instant::now();
    let mut runs = 0;
    while runs < 3 || (started.elapsed().as_secs_f64() < 0.3 && runs < 50) {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
        runs += 1;
    }
    best
}

fn main() {
    if let Some(threads) = std::env::args().nth(1).and_then(|t| t.parse().ok()) {
        pool::set_threads(threads);
    }
    let only = std::env::args().nth(2).unwrap_or_default();
    let (threads, wide) = pool::thread_counts();
    println!("{} threads ({} for several rows at once), {}", threads, wide, std::env::consts::ARCH);
    println!(
        "{:<20} {:>8}  {:>9} {:>9}  {:>9} {:>9}  how",
        "format", "decode", "exact x1", "exact x64", "fast x1", "fast x64"
    );
    let x: Vec<f32> = random_bytes(64 * COLS, 7).iter().map(|&b| (f32::from(b) - 127.5) / 64.0).collect();
    for id in DTypeId::ALL.into_iter().filter(|id| id.name().contains(&only)) {
        let info = id.info();
        let row_bytes = match info.block {
            Some(block) if COLS.is_multiple_of(block.elements as usize) => {
                COLS / block.elements as usize * block.bytes as usize
            }
            Some(_) => continue,
            None if info.kind == DTypeKind::Float && info.bits >= 8.0 => COLS * info.bits as usize / 8,
            None => continue,
        };
        let bytes = weights(id, ROWS * row_bytes);
        let mut out = Vec::with_capacity(ROWS * COLS);
        if dtype::to_f32(id, &bytes[..row_bytes], &mut out).is_err() {
            println!("{:<20} no conversion to f32", id.name());
            continue;
        }
        let decode = seconds(|| {
            out.clear();
            dtype::to_f32(id, &bytes, &mut out).expect("a format that converts");
        });
        let w = StoredRows::new(id, &bytes, row_bytes, COLS);
        let product = |n: usize, precision| {
            let t = seconds(|| {
                std::hint::black_box(linear::products(&x[..n * COLS], n, &w, precision, 0, ROWS).expect("a product"));
            });
            (ROWS * COLS * n) as f64 / t / 1e9
        };
        let how = match w.fast_cpu() {
            FastCpu::Integer(_) => "integer products",
            FastCpu::Dequantised(_) => "packed activations, decoded weights",
            FastCpu::Bf16 => "activations rounded to bf16",
            FastCpu::Exact => "the exact product",
        };
        println!(
            "{:<20} {:>8.2}  {:>9.1} {:>9.1}  {:>9.1} {:>9.1}  {how}",
            id.name(),
            (ROWS * COLS) as f64 / decode / 1e9,
            product(1, Precision::Exact),
            product(64, Precision::Exact),
            product(1, Precision::Fast),
            product(64, Precision::Fast),
        );
    }
}
