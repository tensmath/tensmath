//! The IQ types written: IQ4_NL and IQ4_XS (a table of 16 values), and IQ3_XXS, IQ3_S and IQ2_S (groups of levels
//! that must be points of a grid).
//!
//! The reference quantisers for IQ4_NL, IQ4_XS, IQ3_XXS, IQ3_S and IQ2_S, and their grid searches.
//!
//! ## The grids
//!
//! IQ3_XXS, IQ3_S and IQ2_S store each group of values (4 values for the IQ3 types, 8 for IQ2_S) as the index of a
//! point of a fixed grid, the dequantisation table of the format. A point is a group of levels: the positions of its
//! bytes among the table's distinct byte values (8 for the IQ3 grids, so 3 bits a level; 3 for IQ2_S's, 2 bits), with
//! search values `2 l + 1`. A trial scale gives each value a level; where a group's levels are no grid point, the
//! group takes the best of the grid points nearest it (its neighbours: those at the `nwant` nearest distinct squared
//! distances, by distance and then index). Each pattern's neighbours are computed the first time they are needed,
//! once, and kept.

// ggml computes every pattern's neighbours at ggml_quantize_init.

use std::sync::OnceLock;

use super::search::GROUP_MAX_EPS;
use super::{clamp, nearest_int, pack_f16};
use crate::generated::ggml_tables::{IQ2S_GRID, IQ3S_GRID, IQ3XXS_GRID, KVALUES_IQ4NL};

/// The index of the IQ4 table value nearest `v`: 15 minus the number of the 15 midpoints between neighbouring table
/// values that lie above `v` (the reference's `best_index_int8`).
fn iq4_index(v: f32) -> usize {
    static MID: OnceLock<[f32; 15]> = OnceLock::new();
    let mid = MID
        .get_or_init(|| std::array::from_fn(|k| 0.5 * (f32::from(KVALUES_IQ4NL[k]) + f32::from(KVALUES_IQ4NL[k + 1]))));
    15 - mid.iter().filter(|&&m| v < m).count()
}

/// The search of IQ4_NL and IQ4_XS over one block of values: the first guess `d = -mx / kvalues[0]` and 15 more inverse
/// scales `(t - 8 + kvalues[0]) / mx`, each with weights `x^2` refitted to `sum w q x / sum w q q`; the best by
/// `sumqx^2 > best * sumq2`. Returns the scale, 0 for a block whose largest |x| is below 1e-15.
fn iq4_scale(xb: &[f32]) -> f32 {
    iq4_scale_weighted(xb, None)
}

/// [`iq4_scale`] with weights `wb` in place of `x^2` where given (the quantisers with an importance matrix).
fn iq4_scale_weighted(xb: &[f32], wb: Option<&[f32]>) -> f32 {
    let kv0 = f32::from(KVALUES_IQ4NL[0]);
    let (amax, mx) = largest_strict(xb);
    if amax < GROUP_MAX_EPS {
        return 0.0;
    }
    let d = -mx / kv0;
    let mut idt = [0.0f32; 16];
    idt[0] = 1.0 / d;
    for t in 1..16 {
        idt[t] = (t as f32 - 8.0 + kv0) / mx;
    }
    let (mut sqx, mut sq2) = ([0.0f32; 16], [0.0f32; 16]);
    for (i, &v) in xb.iter().enumerate() {
        let w = match wb {
            Some(wb) => wb[i],
            None => v * v,
        };
        for t in 0..16 {
            let q = f32::from(KVALUES_IQ4NL[iq4_index(idt[t] * v)]);
            sqx[t] += w * q * v;
            sq2[t] += w * q * q;
        }
    }
    let mut d = if sq2[0] > 0.0 { sqx[0] / sq2[0] } else { 0.0 };
    let mut best = d * sqx[0];
    for t in 1..16 {
        if sq2[t] > 0.0 && sqx[t] * sqx[t] > best * sq2[t] {
            d = sqx[t] / sq2[t];
            best = d * sqx[t];
        }
    }
    d
}

/// The first value of largest magnitude by `if abs(v) > amax` (the IQ4 quantisers' loop), and that magnitude.
fn largest_strict(x: &[f32]) -> (f32, f32) {
    let (mut amax, mut mx) = (0.0f32, 0.0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            mx = v;
        }
    }
    (amax, mx)
}

/// IQ4_NL, 32 values to 18 bytes: the scale of `iq4_scale`, then each value the index of the table value nearest
/// it at that scale.
///
/// IQ4_NL as model files are written: with the 15 extra trial scales. DECISION: that quantiser, not the reference
/// one that keeps the first guess only, because model files are made with it; it also gives a block below 1e-15 the
/// index of 0 everywhere, where the reference leaves whatever the previous block wrote.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c quantize_iq4_nl(..., NULL), what llama-quantize writes, not
// quantize_row_iq4_nl_ref.
pub fn iq4_nl(x: &[f32; 32]) -> [u8; 18] {
    let d = iq4_scale(x);
    let idd = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut b = [0u8; 18];
    b[..2].copy_from_slice(&pack_f16(d));
    for j in 0..16 {
        b[2 + j] = (iq4_index(idd * x[j]) | (iq4_index(idd * x[j + 16]) << 4)) as u8;
    }
    b
}

/// IQ4_XS, 256 values to 136 bytes: each block of 32 its own scale by `iq4_scale`; `d` = minus the scale of largest
/// magnitude (the first) over 32, each block's scale stored as `clamp(nearest_int(scale / d), -32, 31) + 32` (low four
/// bits as nibbles of `scales_l`, high two in `scales_h`), and each value's index from `d` times that.
///
/// The reference quantiser for IQ4_XS.
pub fn iq4_xs(x: &[f32; 256]) -> [u8; 136] {
    iq4_xs_impl(x, None)
}

fn iq4_xs_impl(x: &[f32; 256], w: Option<&[f32; 256]>) -> [u8; 136] {
    let mut scales = [0.0f32; 8];
    let (mut max_scale, mut amax_scale) = (0.0f32, 0.0f32);
    for ib in 0..8 {
        let d = iq4_scale_weighted(&x[32 * ib..32 * ib + 32], w.map(|w| &w[32 * ib..32 * ib + 32]));
        scales[ib] = d;
        if d.abs() > amax_scale {
            amax_scale = d.abs();
            max_scale = d;
        }
    }
    let d = -max_scale / 32.0;
    let idd = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut b = [0u8; 136];
    let mut sh = 0u16;
    for ib in 0..8 {
        let l = clamp(nearest_int(idd * scales[ib]), -32, 31);
        let dl = d * l as f32;
        let idl = if dl != 0.0 { 1.0 / dl } else { 0.0 };
        for j in 0..16 {
            let lo = iq4_index(idl * x[32 * ib + j]);
            let hi = iq4_index(idl * x[32 * ib + 16 + j]);
            b[8 + 16 * ib + j] = (lo | (hi << 4)) as u8;
        }
        let l = (l + 32) as u8;
        b[4 + ib / 2] |= (l & 0xF) << (4 * (ib % 2));
        sh |= u16::from(l >> 4) << (2 * ib);
    }
    b[..2].copy_from_slice(&pack_f16(d));
    b[2..4].copy_from_slice(&sh.to_le_bytes());
    b
}

/// The IQ4 quantisers' weights with an importance matrix: `qw * sqrtf(s2 + x^2)`, `s2 = sum x^2 * (2 / n)` over the
/// `n` values given (IQ4_NL's block of 32, IQ4_XS's 256).
fn iq4_weights(x: &[f32], qw: &[f32], w: &mut [f32]) {
    let mut s2 = 0.0f32;
    for &v in x {
        s2 += v * v;
    }
    s2 *= 2.0 / x.len() as f32;
    for i in 0..x.len() {
        w[i] = qw[i] * (s2 + x[i] * x[i]).sqrt();
    }
}

/// IQ4_NL with an importance matrix (`quantize_iq4_nl(..., quant_weights)`): [`iq4_nl`] with `iq4_weights`.
// UPSTREAM llama.cpp a9d9b7e28652 ggml/src/ggml-quants.c quantize_iq4_nl, quantize_row_iq4_nl_impl
pub fn iq4_nl_weighted(x: &[f32; 32], qw: &[f32; 32]) -> [u8; 18] {
    let mut w = [0.0f32; 32];
    iq4_weights(x, qw, &mut w);
    let d = iq4_scale_weighted(x, Some(&w));
    let idd = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut b = [0u8; 18];
    b[..2].copy_from_slice(&pack_f16(d));
    for j in 0..16 {
        b[2 + j] = (iq4_index(idd * x[j]) | (iq4_index(idd * x[j + 16]) << 4)) as u8;
    }
    b
}

/// IQ4_XS with an importance matrix (`quantize_iq4_xs(..., quant_weights)`): [`iq4_xs`] with `iq4_weights` over the
/// 256 values.
// UPSTREAM llama.cpp a9d9b7e28652 ggml/src/ggml-quants.c quantize_iq4_xs, quantize_row_iq4_nl_impl
pub fn iq4_xs_weighted(x: &[f32; 256], qw: &[f32; 256]) -> [u8; 136] {
    let mut w = [0.0f32; 256];
    iq4_weights(x, qw, &mut w);
    iq4_xs_impl(x, Some(&w))
}

/// A grid of algorithms.quantize_iq_grids: its points as levels, the index of each pattern that is a point, and each
/// other pattern's neighbours, made when first asked for.
struct Grid {
    /// Bits a level.
    bits: u32,
    /// Levels a point.
    k: usize,
    /// How many of the nearest distinct distances give a pattern's neighbours.
    nwant: usize,
    /// Each point's levels.
    points: Vec<[u8; 8]>,
    /// For each pattern (`sum l_i << (bits i)`), its point's index, or -1.
    map: Vec<i16>,
    /// For each pattern off the grid, its neighbours.
    neighbours: Vec<OnceLock<Box<[u16]>>>,
}

impl Grid {
    /// The grid of a dequantisation table, each entry's `k` bytes given by `entry`.
    fn new(entries: usize, entry: impl Fn(usize) -> [u8; 8], k: usize, bits: u32, nwant: usize) -> Grid {
        let mut values: Vec<u8> = (0..entries).flat_map(|i| entry(i)[..k].to_vec()).collect();
        values.sort_unstable();
        values.dedup();
        let patterns = 1usize << (bits as usize * k);
        let mut points = Vec::with_capacity(entries);
        let mut map = vec![-1i16; patterns];
        for i in 0..entries {
            let bytes = entry(i);
            let mut levels = [0u8; 8];
            for (l, b) in levels.iter_mut().zip(&bytes[..k]) {
                *l = values.binary_search(b).expect("a value of the table") as u8;
            }
            map[pattern(&levels[..k], bits)] = i as i16;
            points.push(levels);
        }
        Grid { bits, k, nwant, points, map, neighbours: (0..patterns).map(|_| OnceLock::new()).collect() }
    }

    /// The grid index of the pattern of `levels`, if it is a point.
    fn index(&self, levels: &[i32]) -> Option<usize> {
        usize::try_from(self.map[pattern(levels, self.bits)]).ok()
    }

    /// The grid index of a group the search has left: always a point, since the search replaces every group that is
    /// not by its best neighbour (were it not, its first neighbour, so that nothing panics).
    fn point(&self, levels: &[i32]) -> usize {
        self.index(levels).unwrap_or_else(|| usize::from(self.neighbours(pattern(levels, self.bits))[0]))
    }

    /// The neighbours of pattern `u`: the points at its `nwant` nearest distinct squared distances, by distance and
    /// then index.
    fn neighbours(&self, u: usize) -> &[u16] {
        self.neighbours[u].get_or_init(|| {
            let mask = (1 << self.bits) - 1;
            let pos: Vec<i32> = (0..self.k).map(|i| 2 * ((u >> (self.bits as usize * i)) & mask) as i32 + 1).collect();
            let mut by_distance: Vec<(i32, u16)> = self
                .points
                .iter()
                .enumerate()
                .map(|(j, p)| {
                    let d2 = (0..self.k).map(|i| (2 * i32::from(p[i]) + 1 - pos[i]).pow(2)).sum();
                    (d2, j as u16)
                })
                .collect();
            by_distance.sort_unstable();
            let mut out = Vec::new();
            let (mut seen, mut last) = (0, None);
            for (d2, j) in by_distance {
                if Some(d2) != last {
                    if seen == self.nwant {
                        break;
                    }
                    seen += 1;
                    last = Some(d2);
                }
                out.push(j);
            }
            out.into_boxed_slice()
        })
    }

    /// `iq_best_neighbour`: of the neighbours of the pattern of `levels`, the first of least float32 error
    /// `sum waux (scale (2 l + 1) - xval)^2`, with its index; its levels are written into `levels`.
    fn best_neighbour(&self, levels: &mut [i32], xval: &[f32], waux: &[f32], scale: f32) -> usize {
        let u = pattern(levels, self.bits);
        let (mut best, mut gi) = (f32::MAX, None);
        for &j in self.neighbours(u) {
            let mut d2 = 0.0f32;
            for i in 0..self.k {
                let diff = scale * (2 * i32::from(self.points[j as usize][i]) + 1) as f32 - xval[i];
                d2 += waux[i] * diff * diff;
            }
            if d2 < best {
                best = d2;
                gi = Some(j as usize);
            }
        }
        // Every pattern has neighbours; a NaN error everywhere leaves the first.
        let gi = gi.unwrap_or(self.neighbours(u)[0] as usize);
        for (l, &p) in levels.iter_mut().zip(&self.points[gi][..self.k]) {
            *l = i32::from(p);
        }
        gi
    }
}

/// The IQ3_XXS grid: 256 points of 4 levels of 3 bits, neighbours at the 2 nearest distances.
fn iq3xxs_grid() -> &'static Grid {
    static GRID: OnceLock<Grid> = OnceLock::new();
    GRID.get_or_init(|| Grid::new(256, |i| u64::from(IQ3XXS_GRID[i]).to_le_bytes(), 4, 3, 2))
}

/// The IQ3_S grid: 512 points of 4 levels of 3 bits, neighbours at the 3 nearest distances.
fn iq3s_grid() -> &'static Grid {
    static GRID: OnceLock<Grid> = OnceLock::new();
    GRID.get_or_init(|| Grid::new(512, |i| u64::from(IQ3S_GRID[i]).to_le_bytes(), 4, 3, 3))
}

/// The IQ2_S grid: 1024 points of 8 levels of 2 bits, neighbours at the nearest distance.
fn iq2s_grid() -> &'static Grid {
    static GRID: OnceLock<Grid> = OnceLock::new();
    GRID.get_or_init(|| Grid::new(1024, |i| IQ2S_GRID[i].to_le_bytes(), 8, 2, 1))
}

/// `iq_pattern(levels, bits)`: `sum l_i << (bits i)`.
fn pattern<L: Copy + Into<i64>>(levels: &[L], bits: u32) -> usize {
    levels.iter().enumerate().fold(0, |u, (i, &l)| u | ((l.into() as usize) << (bits as usize * i)))
}

/// The settings of a grid type's scale search (the reference's `kMaxQ`, ... as named here: `KMAX, KM2, NS, STEP, ...,
/// ON0`).
struct GridSearch {
    grid: &'static Grid,
    /// Levels go from 0 to `kmax - 1`.
    kmax: i32,
    /// The first trial's inverse scale is `km2 / max`.
    km2: f32,
    /// Trials `s = -ns ..= ns`, inverse scale `(km2 + s step) / max`.
    ns: i32,
    step: f32,
    /// Whether a group counts as on the grid before any trial is kept (IQ3_XXS and IQ2_S yes, IQ3_S no).
    on0: bool,
    /// After the trials, search again every group (IQ3_S) or only those off the grid.
    refit_all: bool,
}

/// `sum w xval q` and `sum w q q` with `q = 2 l + 1`.
fn fit(levels: &[i32], w: &[f32], xval: &[f32]) -> (f32, f32) {
    let (mut sqx, mut sq2) = (0.0f32, 0.0f32);
    for i in 0..levels.len() {
        let q = (2 * levels[i] + 1) as f32;
        sqx += w[i] * xval[i] * q;
        sq2 += w[i] * q * q;
    }
    (sqx, sq2)
}

/// A level from an inverse scale: `clamp(nearest_int(0.5 (id xval - 1)), 0, kmax - 1)`.
#[inline]
fn grid_level(id: f32, xval: f32, kmax: i32) -> i32 {
    clamp(nearest_int(0.5 * (id * xval - 1.0)), 0, kmax - 1)
}

/// The scale search of the grid types over one block of `xval` (magnitudes) with weights `w` and `waux = sqrt(w)`,
/// groups of `grid.k`: returns the scale and writes each value's level, every group a grid point. `mx` is the block's
/// largest `xval`.
fn grid_scale(p: &GridSearch, xval: &[f32], w: &[f32], waux: &[f32], mx: f32, levels: &mut [i32]) -> f32 {
    let g = p.grid;
    let (bs, gs) = (xval.len(), g.k);
    let ng = bs / gs;
    let mut best = 0.0f32;
    let mut scale = mx / p.km2;
    let mut on = [p.on0; 8];
    let mut trial = [0i32; 32];
    let mut trial_on = [true; 8];
    for st in -p.ns..=p.ns {
        let idd = (p.km2 + st as f32 * p.step) / mx;
        let ts = 1.0 / idd;
        let la = &mut trial[..bs];
        trial_on[..ng].fill(true);
        for k in 0..ng {
            let group = k * gs..(k + 1) * gs;
            for i in group.clone() {
                la[i] = grid_level(idd, xval[i], p.kmax);
            }
            if g.index(&la[group.clone()]).is_none() {
                trial_on[k] = false;
                g.best_neighbour(&mut la[group.clone()], &xval[group.clone()], &waux[group.clone()], ts);
            }
        }
        let (sqx, sq2) = fit(la, w, xval);
        if sq2 > 0.0 && sqx * sqx > best * sq2 {
            scale = sqx / sq2;
            best = scale * sqx;
            levels.copy_from_slice(la);
            on[..ng].copy_from_slice(&trial_on[..ng]);
        }
    }
    if on[..ng].iter().any(|&o| !o) && scale > 0.0 {
        let idd = 1.0 / scale;
        for k in 0..ng {
            if on[k] && !p.refit_all {
                continue;
            }
            let group = k * gs..(k + 1) * gs;
            for i in group.clone() {
                levels[i] = grid_level(idd, xval[i], p.kmax);
            }
            if g.index(&levels[group.clone()]).is_none() {
                g.best_neighbour(&mut levels[group.clone()], &xval[group.clone()], &waux[group.clone()], scale);
            }
        }
        let (sqx, sq2) = fit(levels, w, xval);
        if sq2 > 0.0 {
            scale = sqx / sq2;
        }
    }
    scale
}

/// A block's 4-bit scale, `clamp(nearest_int(0.5 (scale / d - 1)), 0, 15)` with `idd = 1 / d`.
#[inline]
fn four_bit_scale(idd: f32, scale: f32) -> u8 {
    clamp(nearest_int(0.5 * (idd * scale - 1.0)), 0, 15) as u8
}

/// The largest of `xval` by `if (v > mx) mx = v` from the first.
fn largest_of(xval: &[f32]) -> f32 {
    xval[1..].iter().fold(xval[0], |mx, &v| if v > mx { v } else { mx })
}

/// IQ3_XXS, 256 values to 98 bytes: blocks of 32 with weights `x^2`; the signs of each 8 made even (when odd, the
/// value of least `w x^2`, the first, keeps its sign) and 7 of them stored; 31 trial scales `(15 + 0.2 s) / max`;
/// each group of 4 a point of the 256-point grid. The block's 4-bit scale and its 28 sign bits make a word, and `d`
/// is stored times 1.0125.
///
/// The reference quantiser for IQ3_XXS.
pub fn iq3_xxs(x: &[f32; 256]) -> [u8; 98] {
    iq3_xxs_impl(x, None)
}

/// IQ3_XXS with an importance matrix (`quantize_iq3_xxs(..., quant_weights)`): [`iq3_xxs`] with the weights
/// `qw * sqrtf(sigma2 + x^2)` (`grid_weights`) in place of `x^2`.
pub fn iq3_xxs_weighted(x: &[f32; 256], qw: &[f32; 256]) -> [u8; 98] {
    iq3_xxs_impl(x, Some(qw))
}

/// The weights of the grid types with an importance matrix: `qw * sqrtf(sigma2 + x^2)` for the values `xb` of a group
/// and their columns' `qw`, `sigma2 = 2 sum x^2 / 256` over the whole 256 values `x` (summed in order).
fn grid_weights<const N: usize>(x: &[f32; 256], xb: &[f32], qw: &[f32]) -> [f32; N] {
    let sigma2 = 2.0 * x.iter().fold(0.0f32, |s, v| s + v * v) / 256.0;
    std::array::from_fn(|i| qw[i] * (sigma2 + xb[i] * xb[i]).sqrt())
}

fn iq3_xxs_impl(x: &[f32; 256], qw: Option<&[f32; 256]>) -> [u8; 98] {
    let p = GridSearch { grid: iq3xxs_grid(), kmax: 8, km2: 15.0, ns: 15, step: 0.2, on0: true, refit_all: false };
    let mut b = [0u8; 98];
    let mut sas = [0u32; 8];
    let mut scales = [0.0f32; 8];
    let mut max_scale = 0.0f32;
    for ib in 0..8 {
        let xb = &x[32 * ib..32 * ib + 32];
        let w: [f32; 32] = match qw {
            Some(qw) => grid_weights(x, xb, &qw[32 * ib..]),
            None => std::array::from_fn(|i| xb[i] * xb[i]),
        };
        let waux: [f32; 32] = std::array::from_fn(|i| w[i].sqrt());
        let mut xval = [0.0f32; 32];
        let mut bsig = [0u32; 4];
        for k in 0..4 {
            let (mut nflip, mut sg) = (0, 0u32);
            for i in 0..8 {
                let v = xb[8 * k + i];
                if v >= 0.0 {
                    xval[8 * k + i] = v;
                } else {
                    xval[8 * k + i] = -v;
                    nflip += 1;
                    sg |= 1 << i;
                }
            }
            if nflip % 2 == 1 {
                let mut imin = 0;
                let mut mn = w[8 * k] * xb[8 * k] * xb[8 * k];
                for i in 1..8 {
                    let ax = w[8 * k + i] * xb[8 * k + i] * xb[8 * k + i];
                    if ax < mn {
                        mn = ax;
                        imin = i;
                    }
                }
                xval[8 * k + imin] = -xval[8 * k + imin];
                sg ^= 1 << imin;
            }
            bsig[k] = sg & 127;
        }
        let mx = largest_of(&xval);
        if mx < 1e-8 {
            continue;
        }
        let mut levels = [0i32; 32];
        let mut scale = grid_scale(&p, &xval, &w, &waux, mx, &mut levels);
        if scale < 0.0 {
            scale = -scale;
            bsig = bsig.map(|s| !s & 127);
        }
        for k in 0..8 {
            b[2 + 8 * ib + k] = p.grid.point(&levels[4 * k..4 * k + 4]) as u8;
        }
        sas[ib] = bsig[0] | (bsig[1] << 7) | (bsig[2] << 14) | (bsig[3] << 21);
        scales[ib] = scale;
        max_scale = max_scale.max(scale);
    }
    if max_scale == 0.0 {
        return [0u8; 98];
    }
    let d = max_scale / 31.0;
    let idd = 1.0 / d;
    for ib in 0..8 {
        sas[ib] |= u32::from(four_bit_scale(idd, scales[ib])) << 28;
        b[66 + 4 * ib..70 + 4 * ib].copy_from_slice(&sas[ib].to_le_bytes());
    }
    b[..2].copy_from_slice(&pack_f16(d * 1.0125));
    b
}

/// The sign bits of each 8 values of `xb`, as they are: bit i set where `not x >= 0`.
fn sign_bytes<const N: usize>(xb: &[f32]) -> [u8; N] {
    std::array::from_fn(|k| (0..8).fold(0u8, |s, i| if xb[8 * k + i] >= 0.0 { s } else { s | (1 << i) }))
}

/// IQ3_S, 256 values to 110 bytes: as IQ3_XXS except that the 8 sign bits of each 8 are stored as they are, a block is
/// skipped only when it is all zeros, 19 trial scales `(15 + 0.2 s) / max`, every group searched again when any of
/// the choice is off the 512-point grid, `d` stored times 1.033 and the 4-bit scales as nibbles. Grid index bits 0..7
/// go to `qs`, bit 8 of group k of block ib to bit k of `qh[ib]`.
///
/// The reference quantiser for IQ3_S, with one DECISION: group ib's indices and signs are written at qs[8 ib ..]
/// and signs[4 ib ..], leaving a skipped group's bytes 0. So block ib's groups and signs are written at its own
/// positions, where the dequantiser reads them. The reference advances its write positions only after a block that
/// is not skipped, so after an all-zero block of 32 that is not the last, it writes the later groups 8 bytes and
/// their signs 4 bytes early while their `qh` bits stay in place, and they decode wrongly. The bytes here are the
/// reference's for every block with no all-zero block of 32 before a block with a value.
pub fn iq3_s(x: &[f32; 256]) -> [u8; 110] {
    iq3_s_impl(x, None)
}

/// IQ3_S with an importance matrix (`quantize_iq3_s(..., quant_weights)`): [`iq3_s`] (its DECISION included) with the
/// weights `qw * sqrtf(sigma2 + x^2)` in place of `x^2`.
pub fn iq3_s_weighted(x: &[f32; 256], qw: &[f32; 256]) -> [u8; 110] {
    iq3_s_impl(x, Some(qw))
}

fn iq3_s_impl(x: &[f32; 256], qw: Option<&[f32; 256]>) -> [u8; 110] {
    let p = GridSearch { grid: iq3s_grid(), kmax: 8, km2: 15.0, ns: 9, step: 0.2, on0: false, refit_all: true };
    let mut b = [0u8; 110];
    let mut scales = [0.0f32; 8];
    let mut max_scale = 0.0f32;
    for ib in 0..8 {
        let xb = &x[32 * ib..32 * ib + 32];
        let w: [f32; 32] = match qw {
            Some(qw) => grid_weights(x, xb, &qw[32 * ib..]),
            None => std::array::from_fn(|i| xb[i] * xb[i]),
        };
        let waux: [f32; 32] = std::array::from_fn(|i| w[i].sqrt());
        let xval: [f32; 32] = std::array::from_fn(|i| xb[i].abs());
        let mut bsig: [u8; 4] = sign_bytes(xb);
        let mx = largest_of(&xval);
        if mx == 0.0 {
            continue;
        }
        let mut levels = [0i32; 32];
        let mut scale = grid_scale(&p, &xval, &w, &waux, mx, &mut levels);
        if scale < 0.0 {
            scale = -scale;
            bsig = bsig.map(|s| !s);
        }
        for k in 0..8 {
            let gi = p.grid.point(&levels[4 * k..4 * k + 4]);
            b[2 + 8 * ib + k] = gi as u8;
            b[66 + ib] |= ((gi >> 8) as u8) << k;
        }
        b[74 + 4 * ib..78 + 4 * ib].copy_from_slice(&bsig);
        scales[ib] = scale;
        max_scale = max_scale.max(scale);
    }
    let mut d = 0.0f32;
    if max_scale != 0.0 {
        d = max_scale / 31.0;
        let idd = 1.0 / d;
        for ib in (0..8).step_by(2) {
            b[106 + ib / 2] = four_bit_scale(idd, scales[ib]) | (four_bit_scale(idd, scales[ib + 1]) << 4);
        }
        d *= 1.033;
    }
    b[..2].copy_from_slice(&pack_f16(d));
    b
}

/// IQ2_S, 256 values to 82 bytes: blocks of 16 with weights `0.25 sigma2 + x^2` (sigma2 = 2 sum x^2 / 256); sign bits
/// stored as they are; a block whose largest |x| is below 1e-8 skipped; 19 trial scales `(5 + 0.1 s) / max`; each
/// group of 8 a point of the 1024-point grid. Group i8 = 2 ib + k: index bits 0..7 in `qs[i8]`, bits 8 and 9 in
/// `qh[i8 / 4]` at bit 2 (i8 % 4), its signs in `qs[32 + i8]`. `d = max_scale / 31` stored times 0.9875, and the 4-bit
/// scales as nibbles.
///
/// The reference quantiser for IQ2_S.
pub fn iq2_s(x: &[f32; 256]) -> [u8; 82] {
    iq2_s_impl(x, None)
}

/// IQ2_S with an importance matrix (`quantize_iq2_s(..., quant_weights)`): [`iq2_s`] with the weights
/// `qw * sqrtf(sigma2 + x^2)` in place of `0.25 sigma2 + x^2`.
pub fn iq2_s_weighted(x: &[f32; 256], qw: &[f32; 256]) -> [u8; 82] {
    iq2_s_impl(x, Some(qw))
}

fn iq2_s_impl(x: &[f32; 256], qw: Option<&[f32; 256]>) -> [u8; 82] {
    let p = GridSearch { grid: iq2s_grid(), kmax: 3, km2: 5.0, ns: 9, step: 0.1, on0: true, refit_all: false };
    let mut b = [0u8; 82];
    let mut scales = [0.0f32; 16];
    let mut max_scale = 0.0f32;
    let sx2 = x.iter().fold(0.0f32, |s, v| s + v * v);
    let sigma2 = 2.0 * sx2 / 256.0;
    for ib in 0..16 {
        let xb = &x[16 * ib..16 * ib + 16];
        let w: [f32; 16] = match qw {
            Some(qw) => grid_weights(x, xb, &qw[16 * ib..]),
            None => std::array::from_fn(|i| 0.25 * sigma2 + xb[i] * xb[i]),
        };
        let waux: [f32; 16] = std::array::from_fn(|i| w[i].sqrt());
        let xval: [f32; 16] = std::array::from_fn(|i| xb[i].abs());
        let mut bsig: [u8; 2] = sign_bytes(xb);
        let mx = largest_of(&xval);
        if mx < 1e-8 {
            continue;
        }
        let mut levels = [0i32; 16];
        let mut scale = grid_scale(&p, &xval, &w, &waux, mx, &mut levels);
        if scale < 0.0 {
            scale = -scale;
            bsig = bsig.map(|s| !s);
        }
        for k in 0..2 {
            let gi = p.grid.point(&levels[8 * k..8 * k + 8]);
            let i8 = 2 * ib + k;
            b[2 + i8] = gi as u8;
            b[66 + i8 / 4] |= ((gi >> 8) as u8) << (2 * (i8 % 4));
            b[2 + 32 + i8] = bsig[k];
        }
        scales[ib] = scale;
        max_scale = max_scale.max(scale);
    }
    let mut d = 0.0f32;
    if max_scale != 0.0 {
        d = max_scale / 31.0;
        let idd = 1.0 / d;
        for ib in 0..16 {
            b[74 + ib / 2] |= four_bit_scale(idd, scales[ib]) << (4 * (ib % 2));
        }
        d *= 0.9875;
    }
    b[..2].copy_from_slice(&pack_f16(d));
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_grids_have_their_points_and_levels() {
        for (g, points, levels) in [(iq3xxs_grid(), 256, 8), (iq3s_grid(), 512, 8), (iq2s_grid(), 1024, 3)] {
            assert_eq!(g.points.len(), points);
            assert_eq!(g.map.iter().filter(|&&i| i >= 0).count(), points, "every point its own pattern");
            let top = g.points.iter().flat_map(|p| p[..g.k].iter()).max().copied().unwrap();
            assert_eq!(usize::from(top) + 1, levels);
        }
    }

    #[test]
    fn a_pattern_off_the_grid_has_its_nearest_points_as_neighbours() {
        let g = iq2s_grid();
        let u = g.map.iter().position(|&i| i < 0).unwrap();
        let near = g.neighbours(u);
        assert!(!near.is_empty());
        // All at the one nearest distance, by index.
        assert!(near.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn the_largest_is_the_first_with_its_sign() {
        assert_eq!(super::super::first_largest(&[1.0, -3.0, 3.0]), (3.0, -3.0));
        assert_eq!(largest_strict(&[1.0, -3.0, 3.0]), (3.0, -3.0));
    }

    /// A block's levels start at 0 before any trial is kept, so that pattern must be a point of every grid.
    #[test]
    fn all_zero_levels_are_a_point() {
        for g in [iq3xxs_grid(), iq3s_grid(), iq2s_grid()] {
            assert!(g.index(&[0; 8][..g.k]).is_some());
        }
    }
}
