//! # Hadamard-folded weights
//!
//! A Hadamard-folded file (PrismML's Bonsai files, `prism.hadamard.*` keys) stores some weights as
//! `W_f = W P^T D H`: the weight with a sign vector `D`, a normalised block Hadamard matrix `H` and, for one
//! weight kind, a permutation `P` folded into its inputs. `H` and `D` are their own inverses, so the product of the
//! original weight equals the stored one's with a transformed input:
//!
//! ```text
//!   W x = W_f input_transform(x),    input_transform(x) = H D P x      (per row of x)
//!   token_embd (latent):  row z of the table  ->  embedding_transform(z) = s * (H z)
//! ```
//!
//! `input_transform` and `embedding_transform` compute `H x` with a fast Walsh-Hadamard transform: every value times
//! `1.0f / sqrtf(n)` first, then the butterflies (u, v) -> (u + v, u - v) of span 1, 2, 4, ..., n/2, in float32, in
//! both modes.

// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-cpu/ops.cpp ggml_compute_forward_fwht (and the PrismML fork): the
// transform; the CUDA backend's fwht_cuda takes the same steps.

use std::sync::Arc;

use crate::error::{Error, Result};

use super::pool;

/// The transform shared by a file's folded weights: the block size and the sign vectors.
#[derive(Debug)]
pub struct Hadamard {
    /// The block size `n` of `H`, a power of two.
    block: usize,
    /// `1.0f / sqrtf(n)`, in float32.
    scale: f32,
    /// `sign_mode` explicit: one vector of +-1 per input width. `None` for identity (all +1).
    signs: Option<Vec<(usize, Vec<f32>)>>,
}

impl Hadamard {
    /// A transform of block size `block` (a power of two), with one sign vector per input width, or none when the
    /// signs are all +1.
    ///
    /// # Panics
    ///
    /// If `block` is not a power of two (the reader checks it first).
    pub fn new(block: usize, signs: Option<Vec<(usize, Vec<f32>)>>) -> Self {
        assert!(block.is_power_of_two(), "a Hadamard block of {block}");
        Hadamard { block, scale: 1.0 / (block as f32).sqrt(), signs }
    }

    /// The block size.
    pub fn block(&self) -> usize {
        self.block
    }

    /// Whether the file gives a sign vector for inputs `width` values wide (always, for identity signs).
    pub fn has_signs_for(&self, width: usize) -> bool {
        self.signs.as_ref().is_none_or(|signs| signs.iter().any(|(w, _)| *w == width))
    }

    fn signs_for(&self, width: usize) -> Result<Option<&[f32]>> {
        match &self.signs {
            None => Ok(None),
            Some(signs) => {
                signs.iter().find(|(w, _)| *w == width).map(|(_, s)| Some(&s[..])).ok_or_else(|| Error::Unsupported {
                    detail: format!(
                        "prism.hadamard has no sign vector for width {width} (a folded file gives one per input width)"
                    ),
                })
            }
        }
    }

    /// `H` applied to each block of `row` in place, by the fast Walsh-Hadamard transform (module docs).
    fn blocks(&self, row: &mut [f32]) {
        let n = self.block;
        for block in row.chunks_exact_mut(n) {
            block.iter_mut().for_each(|v| *v *= self.scale);
            let mut len = 1;
            while len < n {
                for start in (0..n).step_by(2 * len) {
                    for j in start..start + len {
                        let (u, v) = (block[j], block[j + len]);
                        block[j] = u + v;
                        block[j + len] = u - v;
                    }
                }
                len *= 2;
            }
        }
    }
}

/// What a folded weight's input goes through before the product: [`Hadamard`], after the grouped value-head order
/// for a GDN `ssm_out` (`gdn_v_grouped`).
#[derive(Debug, Clone)]
pub struct InputTransform {
    hadamard: Arc<Hadamard>,
    /// `(n_v, n_k)`: the value and key head counts of a GDN `ssm_out` whose input is read in grouped order.
    grouped: Option<(usize, usize)>,
}

impl PartialEq for InputTransform {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.hadamard, &other.hadamard) && self.grouped == other.grouped
    }
}

impl InputTransform {
    /// The transform of an ordinary folded weight.
    pub fn new(hadamard: Arc<Hadamard>) -> Self {
        InputTransform { hadamard, grouped: None }
    }

    /// The transform of a GDN `ssm_out` with `n_v` value heads and `n_k` key heads, whose input is read in the
    /// grouped value-head order. None when the heads do not divide its `width` inputs evenly.
    pub fn grouped(hadamard: Arc<Hadamard>, width: usize, n_v: usize, n_k: usize) -> Option<Self> {
        (n_v > 0 && n_k > 0 && width.is_multiple_of(n_v) && n_v.is_multiple_of(n_k))
            .then_some(InputTransform { hadamard, grouped: Some((n_v, n_k)) })
    }

    /// The transform's block size.
    pub fn block(&self) -> usize {
        self.hadamard.block
    }

    /// `input_transform(x)` of `algorithms.hadamard` for each of the `n` rows of `x`: the grouped order (a GDN
    /// `ssm_out` only), then the signs of the row's width, then `H` per block.
    ///
    /// # Errors
    ///
    /// If the file has no sign vector for the row width.
    pub fn apply(&self, x: &[f32], n: usize) -> Result<Vec<f32>> {
        let width = x.len().checked_div(n).unwrap_or(0);
        let signs = self.hadamard.signs_for(width)?;
        let mut out = vec![0.0f32; x.len()];
        if out.is_empty() {
            return Ok(out);
        }
        pool::global().for_each_chunk_mut(&mut out, width, |r, row| {
            let src = &x[r * width..(r + 1) * width];
            match self.grouped {
                // The grouped linear-attention order: "tiled value-head order [hd, n_k, rep]
                // -> grouped [hd, rep, n_k]": out[h + hd (r + rep k)] = x[h + hd (k + n_k r)].
                Some((n_v, n_k)) => {
                    let (hd, rep) = (width / n_v, n_v / n_k);
                    let mut i = 0;
                    for k in 0..n_k {
                        for r in 0..rep {
                            row[i..i + hd].copy_from_slice(&src[hd * (k + n_k * r)..][..hd]);
                            i += hd;
                        }
                    }
                }
                None => row.copy_from_slice(src),
            }
            if let Some(s) = signs {
                row.iter_mut().zip(s).for_each(|(v, s)| *v *= s);
            }
            self.hadamard.blocks(row);
        });
        Ok(out)
    }
}

/// `embedding_transform(z)` of `algorithms.hadamard` for each row of `rows` (`width` values each), in place: `H`
/// per block, then the signs (the product with `H`, then an elementwise product with the signs).
// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-graph.cpp build_inp_embd (ggml_mul by the signs).
///
/// # Errors
///
/// If the file has no sign vector for the width.
pub fn latent_rows(hadamard: &Hadamard, rows: &mut [f32], width: usize) -> Result<()> {
    let signs = hadamard.signs_for(width)?;
    if rows.is_empty() {
        return Ok(());
    }
    pool::global().for_each_chunk_mut(rows, width, |_, row| {
        hadamard.blocks(row);
        if let Some(s) = signs {
            row.iter_mut().zip(s).for_each(|(v, s)| *v *= s);
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `algorithms.hadamard` written out: the matrix `H` and the sums in f64, for comparison with the butterflies.
    fn by_matrix(x: &[f64], n: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(x.len());
        for block in x.chunks(n) {
            for i in 0..n {
                let sum: f64 =
                    (0..n).map(|j| if (i & j).count_ones() % 2 == 1 { -block[j] } else { block[j] }).sum::<f64>();
                out.push(sum / (n as f64).sqrt());
            }
        }
        out
    }

    #[test]
    fn the_butterflies_are_the_spec_s_matrix_product() {
        let n = 16;
        let signs: Vec<f32> = (0..2 * n).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect();
        let h = Arc::new(Hadamard::new(n, Some(vec![(2 * n, signs.clone())])));
        let x: Vec<f32> = (0..2 * n).map(|i| (i as f32 * 0.37).sin()).collect();
        let ours = InputTransform::new(Arc::clone(&h)).apply(&x, 1).unwrap();
        let signed: Vec<f64> = x.iter().zip(&signs).map(|(a, s)| f64::from(a * s)).collect();
        for (a, b) in ours.iter().zip(by_matrix(&signed, n)) {
            assert!((f64::from(*a) - b).abs() < 1e-6, "{a} {b}");
        }
        // H and D are their own inverses: the latent row of a folded embedding comes back.
        let mut back = ours.clone();
        latent_rows(&h, &mut back, 2 * n).unwrap();
        for (a, b) in back.iter().zip(&x) {
            assert!((a - b).abs() < 1e-6, "{a} {b}");
        }
        // A width with no sign vector is refused.
        assert!(InputTransform::new(h).apply(&x[..n], 1).is_err());
    }

    #[test]
    fn the_grouped_order_is_the_spec_s() {
        // hd 2, n_k 2, rep 2 (n_v 4): tiled [hd, n_k, rep] -> grouped [hd, rep, n_k]. With block 1 and no signs the
        // transform is the order alone.
        let h = Arc::new(Hadamard::new(1, None));
        let t = InputTransform::grouped(h, 8, 4, 2).unwrap();
        let x: Vec<f32> = (0..8).map(|i| i as f32).collect();
        // out = [x[h + 2 (k + 2 r)] for k in 0..2 for r in 0..2 for h in 0..2]
        assert_eq!(t.apply(&x, 1).unwrap(), [0.0, 1.0, 4.0, 5.0, 2.0, 3.0, 6.0, 7.0]);
        assert!(InputTransform::grouped(Arc::new(Hadamard::new(1, None)), 8, 3, 2).is_none());
    }
}
