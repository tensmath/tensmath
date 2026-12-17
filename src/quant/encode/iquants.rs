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

use super::search::{F01, GROUP_MAX_EPS};
use super::{clamp, nearest_int, pack_f16};
use crate::generated::ggml_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KVALUES_IQ4NL,
};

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

/// The IQ2_XXS grid: 256 points of 8 levels of 2 bits, neighbours at the 2 nearest distances.
fn iq2xxs_grid() -> &'static Grid {
    static GRID: OnceLock<Grid> = OnceLock::new();
    GRID.get_or_init(|| Grid::new(256, |i| IQ2XXS_GRID[i].to_le_bytes(), 8, 2, 2))
}

/// The IQ2_XS grid: 512 points of 8 levels of 2 bits, neighbours at the 2 nearest distances.
fn iq2xs_grid() -> &'static Grid {
    static GRID: OnceLock<Grid> = OnceLock::new();
    GRID.get_or_init(|| Grid::new(512, |i| IQ2XS_GRID[i].to_le_bytes(), 8, 2, 2))
}

/// The IQ1_S and IQ1_M grid: 2048 points of 8 levels of 2 bits, neighbours at the 3 nearest distances. The table's
/// signed values -1, 0, 1 are levels 0, 1, 2 (each byte read as a signed number plus one, so that they sort in that
/// order).
fn iq1s_grid() -> &'static Grid {
    static GRID: OnceLock<Grid> = OnceLock::new();
    GRID.get_or_init(|| Grid::new(2048, |i| IQ1S_GRID[i].to_le_bytes().map(|b| (b as i8 + 1) as u8), 8, 2, 3))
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

// ---- the formats that exist only with an importance matrix: IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M ------------------------

/// `iq_sumx2`: `sum x^2` in order.
fn iq_sumx2(x: &[f32]) -> f32 {
    x.iter().fold(0.0f32, |s, v| s + v * v)
}

/// `iq_weights`: `qw sqrtf(sigma2 + x^2)` and their square roots, into `w` and `waux`.
fn iq_weights(xb: &[f32], qw: &[f32], sigma2: f32, w: &mut [f32], waux: &mut [f32]) {
    for i in 0..xb.len() {
        w[i] = qw[i] * (sigma2 + xb[i] * xb[i]).sqrt();
        waux[i] = w[i].sqrt();
    }
}

/// `iq_even_signs`: the magnitudes of `xb` into `xval` and each group of 8's sign bits (7 of them) into `bsig`, the
/// signs of each 8 made even: with an odd count of negative values, the value of least `w x^2` (the first such) keeps
/// its sign and enters `xval` negated.
fn iq_even_signs(xb: &[f32], w: &[f32], xval: &mut [f32], bsig: &mut [u32]) {
    for k in 0..xb.len() / 8 {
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
}

/// Group `k`'s 8 levels at inverse scale `idd` (`lv_round`), moved to their best neighbour (at `scale`) when they are
/// not a point of `g`; returns whether they were.
fn iq2_group(g: &Grid, levels: &mut [i32], xval: &[f32], waux: &[f32], k: usize, idd: f32, scale: f32) -> bool {
    let r = 8 * k..8 * k + 8;
    for i in r.clone() {
        levels[i] = grid_level(idd, xval[i], 3);
    }
    if g.index(&levels[r.clone()]).is_some() {
        return true;
    }
    g.best_neighbour(&mut levels[r.clone()], &xval[r.clone()], &waux[r], scale);
    false
}

/// IQ2_XXS with an importance matrix (`quantize_iq2_xxs(..., quant_weights)`; it has no quantiser without one), 256
/// values to 66 bytes: sigma2 = sum x^2 / 256; blocks of 32 with weights `qw sqrtf(sigma2 + x^2)`; signs made even per
/// 8; a block whose largest magnitude is below 1e-15 skipped; the first scale from `make_qp_quants(32, 4)` of the
/// magnitudes, `eff = 3 scale` (the block skipped unless it is above 0); 13 trial scales `(5 + 0.1 s) / eff`, a trial
/// whose levels equal the previous trial's passed over; then every group again at the chosen scale and the scale
/// refitted. Block ib's words 2 ib (its four grid indices, byte k) and 2 ib + 1 (its four 7-bit sign sets at 7 k, the
/// 4-bit scale at 28); `d = max_scale / 31`.
pub fn iq2_xxs_weighted(x: &[f32; 256], qw: &[f32; 256]) -> [u8; 66] {
    let g = iq2xxs_grid();
    let mut q2 = [0u32; 16];
    let mut scales = [0.0f32; 8];
    let mut max_scale = 0.0f32;
    let sigma2 = iq_sumx2(x) / 256.0;
    for ib in 0..8 {
        let xb = &x[32 * ib..32 * ib + 32];
        let (mut w, mut waux) = ([0.0f32; 32], [0.0f32; 32]);
        iq_weights(xb, &qw[32 * ib..32 * ib + 32], sigma2, &mut w, &mut waux);
        let (mut xval, mut bsig) = ([0.0f32; 32], [0u32; 4]);
        iq_even_signs(xb, &w, &mut xval, &mut bsig);
        if largest_of(&xval) < GROUP_MAX_EPS {
            continue;
        }
        let mut qp = [0u8; 32];
        let mut scale = super::search::make_qp_quants(4, &xval, &w, &mut qp);
        let eff = scale * 3.0;
        if eff <= 0.0 {
            continue;
        }
        let mut best = 0.0f32;
        let mut prev: Option<[i32; 32]> = None;
        // The levels written: the best trial's, unless the scale is positive after the trials and every group is
        // found again at it (`make_qp_quants`'s, which only a block with no positive trial keeps, before that).
        let mut levels: [i32; 32] = qp.map(|l| i32::from(l as i8));
        for st in -6..=6 {
            let idd = (5.0 + st as f32 * F01) / eff;
            let ts = 1.0 / idd;
            let mut la = [0i32; 32];
            for k in 0..4 {
                iq2_group(g, &mut la, &xval, &waux, k, idd, ts);
            }
            if st > -6 && prev == Some(la) {
                continue;
            }
            prev = Some(la);
            let (sqx, sq2) = fit(&la, &w, &xval);
            if sq2 > 0.0 && sqx * sqx > best * sq2 {
                scale = sqx / sq2;
                best = scale * sqx;
                levels = la;
            }
        }
        if scale > 0.0 {
            let idd = 1.0 / scale;
            for k in 0..4 {
                iq2_group(g, &mut levels, &xval, &waux, k, idd, scale);
            }
            let (sqx, sq2) = fit(&levels, &w, &xval);
            if sq2 > 0.0 {
                scale = sqx / sq2;
            }
        }
        if scale < 0.0 {
            scale = -scale;
            bsig = bsig.map(|b| !b & 127);
        }
        for k in 0..4 {
            q2[2 * ib] |= (g.point(&levels[8 * k..8 * k + 8]) as u32) << (8 * k);
            q2[2 * ib + 1] |= bsig[k] << (7 * k);
        }
        scales[ib] = scale;
        max_scale = if max_scale > scale { max_scale } else { scale };
    }
    let mut b = [0u8; 66];
    if max_scale == 0.0 {
        return b;
    }
    let d = max_scale / 31.0;
    let idd = 1.0 / d;
    for ib in 0..8 {
        q2[2 * ib + 1] |= u32::from(four_bit_scale(idd, scales[ib])) << 28;
    }
    b[..2].copy_from_slice(&pack_f16(d));
    for (i, v) in q2.iter().enumerate() {
        b[2 + 4 * i..6 + 4 * i].copy_from_slice(&v.to_le_bytes());
    }
    b
}

/// IQ2_XS with an importance matrix (`quantize_iq2_xs(..., quant_weights)`; no quantiser without one), 256 values to
/// 74 bytes: sigma2 = sum x^2 / 256; blocks of 16 with weights `qw sqrtf(sigma2 + x^2)`; signs made even per 8; a
/// block whose largest magnitude is below 1e-15 skipped; 19 trial scales `(5 + 0.1 s) / max`, a trial with the same
/// levels and on-grid flags as the previous one passed over; the off-grid groups of the choice searched again at the
/// chosen scale and the scale refitted. A u16 per group (grid index | signs << 9), then the 4-bit scales (block 2 j's
/// in the low nibble of byte j, 2 j + 1's in the high); `d = max_scale / 31`.
pub fn iq2_xs_weighted(x: &[f32; 256], qw: &[f32; 256]) -> [u8; 74] {
    let g = iq2xs_grid();
    let mut q2 = [0u16; 32];
    let mut sc = [0u8; 8];
    let mut scales = [0.0f32; 16];
    let mut max_scale = 0.0f32;
    let sigma2 = iq_sumx2(x) / 256.0;
    for ib in 0..16 {
        let xb = &x[16 * ib..16 * ib + 16];
        let (mut w, mut waux) = ([0.0f32; 16], [0.0f32; 16]);
        iq_weights(xb, &qw[16 * ib..16 * ib + 16], sigma2, &mut w, &mut waux);
        let (mut xval, mut bsig) = ([0.0f32; 16], [0u32; 2]);
        iq_even_signs(xb, &w, &mut xval, &mut bsig);
        let mx = largest_of(&xval);
        if mx < GROUP_MAX_EPS {
            continue;
        }
        let mut levels = [0i32; 16];
        let mut best = 0.0f32;
        let mut scale = mx / 5.0;
        let mut on = [true; 2];
        let mut prev: Option<([i32; 16], [bool; 2])> = None;
        for st in -9..=9 {
            let idd = (5.0 + st as f32 * F01) / mx;
            let ts = 1.0 / idd;
            let mut la = [0i32; 16];
            let mut ona = [true; 2];
            for k in 0..2 {
                ona[k] = iq2_group(g, &mut la, &xval, &waux, k, idd, ts);
            }
            if st > -9 && prev == Some((la, ona)) {
                continue;
            }
            prev = Some((la, ona));
            let (sqx, sq2) = fit(&la, &w, &xval);
            if sq2 > 0.0 && sqx * sqx > best * sq2 {
                scale = sqx / sq2;
                best = scale * sqx;
                levels = la;
                on = ona;
            }
        }
        if on.iter().any(|&o| !o) && scale > 0.0 {
            let idd = 1.0 / scale;
            for k in 0..2 {
                if !on[k] {
                    iq2_group(g, &mut levels, &xval, &waux, k, idd, scale);
                }
            }
            let (sqx, sq2) = fit(&levels, &w, &xval);
            if sq2 > 0.0 {
                scale = sqx / sq2;
            }
        }
        if scale < 0.0 {
            scale = -scale;
            bsig = bsig.map(|b| !b & 127);
        }
        for k in 0..2 {
            q2[2 * ib + k] = g.point(&levels[8 * k..8 * k + 8]) as u16 | ((bsig[k] as u16) << 9);
        }
        scales[ib] = scale;
        max_scale = if max_scale > scale { max_scale } else { scale };
    }
    let mut b = [0u8; 74];
    if max_scale == 0.0 {
        return b;
    }
    let d = max_scale / 31.0;
    let idd = 1.0 / d;
    for ib in 0..16 {
        sc[ib / 2] |= four_bit_scale(idd, scales[ib]) << (4 * (ib % 2));
    }
    b[..2].copy_from_slice(&pack_f16(d));
    for (i, v) in q2.iter().enumerate() {
        b[2 + 2 * i..4 + 2 * i].copy_from_slice(&v.to_le_bytes());
    }
    b[66..].copy_from_slice(&sc);
    b
}

/// IQ1's level values: `XP` with the shift +1 (levels 0, 1, 2 at -1 + 1/8, 1/8, 1 + 1/8), `XM` with the shift -1.
const IQ1_XP: [f32; 3] = [-1.0 + 0.125, 0.125, 1.0 + 0.125];
const IQ1_XM: [f32; 3] = [-1.0 - 0.125, -0.125, 1.0 - 0.125];

/// `iq1_value_order`: the indices of `xb` sorted by value, equal values in index order (C's qsort leaves their order
/// open; this is glibc's on every block checked).
fn iq1_value_order(xb: &[f32], order: &mut [usize]) {
    for (i, o) in order.iter_mut().enumerate() {
        *o = i;
    }
    order.sort_by(|&a, &b| xb[a].partial_cmp(&xb[b]).unwrap_or(std::cmp::Ordering::Equal));
}

/// `iq1_find_best_neighbour2`: of the neighbours of pattern `u`, the first of least `sum w (scale xx[l] - x)^2` (the
/// signed values, the weights themselves). Every pattern has neighbours; a NaN error everywhere gives the first.
fn iq1_best_neighbour(g: &Grid, u: usize, xb: &[f32], w: &[f32], scale: f32, xx: &[f32; 3]) -> usize {
    let (mut best, mut gi) = (f32::MAX, None);
    for &j in g.neighbours(u) {
        let mut d2 = 0.0f32;
        for i in 0..8 {
            let diff = scale * xx[usize::from(g.points[j as usize][i])] - xb[i];
            d2 += w[i] * diff * diff;
        }
        if d2 < best {
            best = d2;
            gi = Some(j as usize);
        }
    }
    gi.unwrap_or(usize::from(g.neighbours(u)[0]))
}

/// A group's grid index and whether its levels were a point (else their best neighbour's).
fn iq1_group(g: &Grid, levels: &[i32], xb: &[f32], w: &[f32], scale: f32, xx: &[f32; 3]) -> (usize, bool) {
    match g.index(levels) {
        Some(i) => (i, true),
        None => (iq1_best_neighbour(g, pattern(levels, 2), xb, w, scale, xx), false),
    }
}

/// IQ1_S with an importance matrix (`quantize_iq1_s(..., quant_weights)`; no quantiser without one), 256 values to 50
/// bytes: sigma2 = 2 sum x^2 / 256; blocks of 32 with weights `qw sqrtf(sigma2 + x^2)`; a block whose largest |x| is
/// below 1e-12 skipped; the values sorted and, for every split i1 <= i2 of that order into levels 0, 1, 2, the scale of
/// least weighted error with the level values `XP` (shift +1) and then `XM` (shift -1), the first best kept; a
/// negative scale flips the levels and the shift; off-grid groups take their best neighbour and the scale is refitted
/// when that sum is positive. `qs[4 ib + k]` the low 8 bits of group k's index, `qh[ib]` (u16) the high 3 bits at 3 k,
/// the 3-bit scale at 12 and bit 15 for shift -1; `d = max_scale / 15`, stored times 1.125.
pub fn iq1_s_weighted(x: &[f32; 256], qw: &[f32; 256]) -> [u8; 50] {
    let g = iq1s_grid();
    let mut qs = [0u8; 32];
    let mut qh = [0u16; 8];
    let mut scales = [0.0f32; 8];
    let mut shifts = [1i32; 8];
    let mut max_scale = 0.0f32;
    let sigma2 = 2.0 * iq_sumx2(x) / 256.0;
    for ib in 0..8 {
        let xb = &x[32 * ib..32 * ib + 32];
        let (mut w, mut waux) = ([0.0f32; 32], [0.0f32; 32]);
        iq_weights(xb, &qw[32 * ib..32 * ib + 32], sigma2, &mut w, &mut waux);
        let mx = xb[1..].iter().fold(xb[0].abs(), |mx, v| if mx > v.abs() { mx } else { v.abs() });
        if mx < 1e-12 {
            continue;
        }
        let mut order = [0usize; 32];
        iq1_value_order(xb, &mut order);
        let (mut sx, mut sw) = ([0.0f32; 33], [0.0f32; 33]);
        for (j, &i) in order.iter().enumerate() {
            sx[j + 1] = sx[j] + w[i] * xb[i];
            sw[j + 1] = sw[j] + w[i];
        }
        let (mut best, mut scale) = (-f32::MAX, mx);
        let (mut b1, mut b2, mut shift) = (usize::MAX, usize::MAX, 0i32);
        for i1 in 0..=32 {
            for i2 in i1..=32 {
                for (xx, sh) in [(&IQ1_XP, 1), (&IQ1_XM, -1)] {
                    let sqx = (sx[i1] - sx[0]) * xx[0] + (sx[i2] - sx[i1]) * xx[1] + (sx[32] - sx[i2]) * xx[2];
                    let sq2 = (sw[i1] - sw[0]) * xx[0] * xx[0]
                        + (sw[i2] - sw[i1]) * xx[1] * xx[1]
                        + (sw[32] - sw[i2]) * xx[2] * xx[2];
                    if sq2 > 0.0 && sqx * sqx > best * sq2 {
                        scale = sqx / sq2;
                        best = scale * sqx;
                        (b1, b2, shift) = (i1, i2, sh);
                    }
                }
            }
        }
        if b1 == usize::MAX || shift == 0 {
            continue;
        }
        let mut levels = [0i32; 32];
        for (j, &i) in order.iter().enumerate() {
            levels[i] = if j < b1 {
                0
            } else if j < b2 {
                1
            } else {
                2
            };
        }
        if scale < 0.0 {
            levels = levels.map(|l| 2 - l);
            scale = -scale;
            shift = -shift;
        }
        let xx = if shift == 1 { &IQ1_XP } else { &IQ1_XM };
        let mut index = [0usize; 4];
        let mut on = true;
        for k in 0..4 {
            let r = 8 * k..8 * k + 8;
            let (gi, o) = iq1_group(g, &levels[r.clone()], &xb[r.clone()], &w[r], scale, xx);
            index[k] = gi;
            on &= o;
        }
        if !on {
            let (mut sqx, mut sq2) = (0.0f32, 0.0f32);
            for k in 0..4 {
                for (j, &l) in g.points[index[k]].iter().enumerate() {
                    let q = xx[usize::from(l)];
                    sqx += w[8 * k + j] * q * xb[8 * k + j];
                    sq2 += w[8 * k + j] * q * q;
                }
            }
            if sqx > 0.0 && sq2 > 0.0 {
                scale = sqx / sq2;
            }
        }
        let mut h = 0u16;
        for k in 0..4 {
            qs[4 * ib + k] = index[k] as u8;
            h |= ((index[k] >> 8) as u16) << (3 * k);
        }
        qh[ib] = h;
        scales[ib] = scale;
        shifts[ib] = shift;
        max_scale = if max_scale > scale { max_scale } else { scale };
    }
    let mut dd = 0.0f32;
    if max_scale != 0.0 {
        let d = max_scale / 15.0;
        dd = d * 1.125;
        let idd = 1.0 / d;
        for ib in 0..8 {
            let mut l = clamp(nearest_int(0.5 * (idd * scales[ib] - 1.0)), 0, 7) as u16;
            if shifts[ib] == -1 {
                l |= 8;
            }
            qh[ib] |= l << 12;
        }
    }
    let mut b = [0u8; 50];
    b[..2].copy_from_slice(&pack_f16(dd));
    b[2..34].copy_from_slice(&qs);
    for (i, v) in qh.iter().enumerate() {
        b[34 + 2 * i..36 + 2 * i].copy_from_slice(&v.to_le_bytes());
    }
    b
}

/// IQ1_M, 256 values to 56 bytes, as `quantize_iq1_m`: with weights `qw sqrtf(sigma2 + x^2)` (sigma2 = 2 sum x^2 / 256)
/// where an importance matrix gives `qw`, else `x^2` (what llama-quantize writes for an IQ1_M tensor the matrix has no
/// entry for). Blocks of 16; a block whose largest |x| is below 1e-7 skipped; the values sorted and each split
/// i1 <= i2 tried with the four shift pairs k (the first group of 8 `XP` for k < 2, else `XM`; the second `XP` for even
/// k), the first best kept; a negative scale flips the levels and k (0 <-> 3, 1 <-> 2); off-grid groups take their best
/// neighbour, the scale refitted when that sum is positive. `qs[2 ib + k]` the low 8 bits of the indices, `qh[ib]` the
/// high 3 bits (group 0 at 0, group 1 at 4) and the shift bits (0x08, 0x80); the 3-bit scales (`d0 = max_scale / 15`)
/// at 3 (ib % 4) of u16 ib / 4; then d refitted over the whole super-block (skipped blocks included, with the levels the
/// bytes hold) and its f16 bits, times 1.1125, in the top nibbles of the four u16.
fn iq1_m_impl(x: &[f32; 256], qw: Option<&[f32; 256]>) -> [u8; 56] {
    const MASKS: [u8; 4] = [0x00, 0x80, 0x08, 0x88];
    let g = iq1s_grid();
    let mut qs = [0u8; 32];
    let mut qh = [0u8; 16];
    let mut sc = [0u16; 4];
    let mut scales = [0.0f32; 16];
    let mut shifts = [0usize; 16];
    let mut max_scale = 0.0f32;
    let sigma2 = 2.0 * iq_sumx2(x) / 256.0;
    let weights = |ib: usize| -> [f32; 16] {
        let xb = &x[16 * ib..16 * ib + 16];
        let (mut w, mut waux) = ([0.0f32; 16], [0.0f32; 16]);
        match qw {
            Some(qw) => iq_weights(xb, &qw[16 * ib..16 * ib + 16], sigma2, &mut w, &mut waux),
            None => {
                for i in 0..16 {
                    w[i] = xb[i] * xb[i];
                }
            }
        }
        w
    };
    let xxs = |k: usize, bk: usize| -> &'static [f32; 3] {
        let p = if k == 0 { bk < 2 } else { bk.is_multiple_of(2) };
        if p { &IQ1_XP } else { &IQ1_XM }
    };
    for ib in 0..16 {
        let xb = &x[16 * ib..16 * ib + 16];
        let w = weights(ib);
        let mx = xb[1..].iter().fold(xb[0].abs(), |mx, v| if mx > v.abs() { mx } else { v.abs() });
        if mx < 1e-7 {
            continue;
        }
        let mut order = [0usize; 16];
        iq1_value_order(xb, &mut order);
        let (mut px, mut pw) = ([[0.0f32; 17]; 2], [[0.0f32; 17]; 2]);
        for (j, &i) in order.iter().enumerate() {
            let h = usize::from(i >= 8);
            px[h][j + 1] = px[h][j] + w[i] * xb[i];
            px[1 - h][j + 1] = px[1 - h][j];
            pw[h][j + 1] = pw[h][j] + w[i];
            pw[1 - h][j + 1] = pw[1 - h][j];
        }
        let (txs, tws) = ([px[0][16], px[1][16]], [pw[0][16], pw[1][16]]);
        let (p2, m2) = (IQ1_XP[2], IQ1_XM[2]);
        let cp1 = IQ1_XP[0] * IQ1_XP[0] - IQ1_XP[1] * IQ1_XP[1];
        let cp2 = IQ1_XP[1] * IQ1_XP[1] - IQ1_XP[2] * IQ1_XP[2];
        let cm1 = IQ1_XM[0] * IQ1_XM[0] - IQ1_XM[1] * IQ1_XM[1];
        let cm2 = IQ1_XM[1] * IQ1_XM[1] - IQ1_XM[2] * IQ1_XM[2];
        let (mut best, mut scale) = (-f32::MAX, mx);
        let (mut b1, mut b2, mut bk) = (usize::MAX, usize::MAX, usize::MAX);
        for i1 in 0..=16 {
            for i2 in i1..=16 {
                let (mut qxp, mut qxm, mut q2p, mut q2m) = ([0.0f32; 2], [0.0f32; 2], [0.0f32; 2], [0.0f32; 2]);
                for h in 0..2 {
                    let sxh = px[h][i1] + px[h][i2];
                    qxp[h] = txs[h] * p2 - sxh;
                    qxm[h] = txs[h] * m2 - sxh;
                    q2p[h] = tws[h] * p2 * p2 + pw[h][i1] * cp1 + pw[h][i2] * cp2;
                    q2m[h] = tws[h] * m2 * m2 + pw[h][i1] * cm1 + pw[h][i2] * cm2;
                }
                let sqx = [qxp[0] + qxp[1], qxp[0] + qxm[1], qxm[0] + qxp[1], qxm[0] + qxm[1]];
                let sq2 = [q2p[0] + q2p[1], q2p[0] + q2m[1], q2m[0] + q2p[1], q2m[0] + q2m[1]];
                for k in 0..4 {
                    if sq2[k] > 0.0 && sqx[k] * sqx[k] > best * sq2[k] {
                        scale = sqx[k] / sq2[k];
                        best = scale * sqx[k];
                        (b1, b2, bk) = (i1, i2, k);
                    }
                }
            }
        }
        if b1 == usize::MAX || bk == usize::MAX {
            continue;
        }
        let mut levels = [0i32; 16];
        for (j, &i) in order.iter().enumerate() {
            levels[i] = if j < b1 {
                0
            } else if j < b2 {
                1
            } else {
                2
            };
        }
        if scale < 0.0 {
            levels = levels.map(|l| 2 - l);
            scale = -scale;
            bk = 3 - bk;
        }
        let mut index = [0usize; 2];
        let mut on = true;
        for k in 0..2 {
            let r = 8 * k..8 * k + 8;
            let (gi, o) = iq1_group(g, &levels[r.clone()], &xb[r.clone()], &w[r], scale, xxs(k, bk));
            index[k] = gi;
            on &= o;
        }
        if !on {
            let (mut sqx, mut sq2) = (0.0f32, 0.0f32);
            for k in 0..2 {
                let xx = xxs(k, bk);
                for (j, &l) in g.points[index[k]].iter().enumerate() {
                    let q = xx[usize::from(l)];
                    sqx += w[8 * k + j] * q * xb[8 * k + j];
                    sq2 += w[8 * k + j] * q * q;
                }
            }
            if sqx > 0.0 && sq2 > 0.0 {
                scale = sqx / sq2;
            }
        }
        qs[2 * ib] = index[0] as u8;
        qs[2 * ib + 1] = index[1] as u8;
        qh[ib] = ((index[0] >> 8) | ((index[1] >> 8) << 4)) as u8;
        scales[ib] = scale;
        shifts[ib] = bk;
        max_scale = if max_scale > scale { max_scale } else { scale };
    }
    let mut b = [0u8; 56];
    if max_scale == 0.0 {
        b[..32].copy_from_slice(&qs);
        b[32..48].copy_from_slice(&qh);
        return b;
    }
    let mut d = max_scale / 15.0;
    let idd = 1.0 / d;
    let (mut sqx, mut sq2) = (0.0f32, 0.0f32);
    for ib in 0..16 {
        let l = clamp(nearest_int(0.5 * (idd * scales[ib] - 1.0)), 0, 7);
        sc[ib / 4] |= (l as u16) << (3 * (ib % 4));
        qh[ib] |= MASKS[shifts[ib]];
        let xb = &x[16 * ib..16 * ib + 16];
        let w = weights(ib);
        for k in 0..2 {
            let xx = xxs(k, shifts[ib]);
            let gi = usize::from(qs[2 * ib + k]) + ((usize::from(qh[ib]) << (8 - 4 * k)) & 0x700);
            for (j, &lv) in g.points[gi].iter().enumerate() {
                let q = xx[usize::from(lv)] * (2 * l + 1) as f32;
                sqx += w[8 * k + j] * q * xb[8 * k + j];
                sq2 += w[8 * k + j] * q * q;
            }
        }
    }
    if sq2 > 0.0 {
        d = sqx / sq2;
    }
    let s16 = u16::from_le_bytes(pack_f16(d * 1.1125));
    sc[0] |= (s16 & 0x000F) << 12;
    sc[1] |= (s16 & 0x00F0) << 8;
    sc[2] |= (s16 & 0x0F00) << 4;
    sc[3] |= s16 & 0xF000;
    b[..32].copy_from_slice(&qs);
    b[32..48].copy_from_slice(&qh);
    for (i, v) in sc.iter().enumerate() {
        b[48 + 2 * i..50 + 2 * i].copy_from_slice(&v.to_le_bytes());
    }
    b
}

/// IQ1_M with an importance matrix (`quantize_iq1_m(..., quant_weights)`): [`iq1_m`] with the weights
/// `qw sqrtf(sigma2 + x^2)` in place of `x^2`.
pub fn iq1_m_weighted(x: &[f32; 256], qw: &[f32; 256]) -> [u8; 56] {
    iq1_m_impl(x, Some(qw))
}

/// IQ1_M without an importance matrix (`quantize_iq1_m(..., NULL)`: weights `x^2`), what llama-quantize writes for an
/// IQ1_M tensor its matrix has no entry for.
pub fn iq1_m(x: &[f32; 256]) -> [u8; 56] {
    iq1_m_impl(x, None)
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
