use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::f64::consts::PI;
use std::sync::OnceLock;

use super::consts::AR_COEFFS;
use super::guard::{check_template_guard_with_var_factor, precompute_clump_var_factor};
use super::seeds::FGSE_SEEDS;
use super::template::{ChromaPlane, LUMA_TEMPLATE_COLS, TemplatePlane, chroma_template, luma_template};

const FIELD_SIZE: usize = 512;
const BLOCK_SIZE: usize = 32;
const BLOCKS_PER_SIDE: usize = FIELD_SIZE / BLOCK_SIZE;
const MAX_LAG: usize = 200;
const MIN_LAG_DISTANCE: f64 = 12.0;
const TAIL_QUANTILE: f64 = 0.999;

/// Number of half-plane lag rows (`dy in 0..200`) in the compact autocorrelation buffer.
pub(crate) const HALF_ROWS: usize = MAX_LAG;
/// Number of compact columns per row (`0..200` for `dx >= 0`, `200..399` for `dx in -199..=-1`,
/// `399` padding).
pub(crate) const HALF_COLS: usize = 2 * MAX_LAG;

/// Hard rejection threshold for the directional axis/diagonal streak score.
pub(crate) const MAX_AXIS_STREAK: f64 = 0.08;
/// Hard rejection threshold for 32x32 block grid periodicity.
pub(crate) const MAX_BLOCK_GRID: f64 = 0.12;
/// Hard rejection threshold for luma 1D periodic marginal banding.
pub(crate) const MAX_MARGINAL_BANDING: f64 = 0.08;
/// Hard rejection threshold for 4:2:0 chroma 1D periodic marginal banding.
pub(crate) const MAX_CHROMA_MARGINAL_BANDING: f64 = 0.15;
/// Composite score weight applied to luma 1D marginal banding.
const MARGINAL_BANDING_WEIGHT: f64 = 1.5;

/// Number of top positive lags averaged in each directional streak band.
const STREAK_TOP_K: usize = 8;
/// Maximum passing seeds kept in a vetted fresh-run pool.
const MAX_FRESH_POOL: usize = 64;
/// Minimum passing seeds required before falling back to the top least-bad seeds.
const MIN_FRESH_POOL: usize = 16;

/// Composite quality score and pass/fail verdict for one candidate AV1 film grain seed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeedScore {
    pub seed: u16,
    pub tiling_score: f64,
    pub axis_streak_score: f64,
    pub block_grid_score: f64,
    pub marginal_banding_score: f64,
    pub clump_excess: f64,
    pub score: f64,
    pub passed: bool,
}

/// Scores candidate AV1 film grain seeds via 512x512 2D FFT autocorrelation and template guards.
pub trait SeedScorer {
    /// Scores each seed in `seeds` for the given quantized luma AR parameters, preserving order.
    fn score_seeds(
        &mut self,
        coeffs: &[i32; AR_COEFFS],
        ar_shift: u32,
        grain_scale_shift: u32,
        seeds: &[u16],
    ) -> Result<Vec<SeedScore>, anyhow::Error>;
}

/// Pure-CPU 512x512 2D FFT seed scorer with precomputed twiddles and half-plane inverse FFT.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuSeedScorer;

impl SeedScorer for CpuSeedScorer {
    fn score_seeds(
        &mut self,
        coeffs: &[i32; AR_COEFFS],
        ar_shift: u32,
        grain_scale_shift: u32,
        seeds: &[u16],
    ) -> Result<Vec<SeedScore>, anyhow::Error> {
        if seeds.is_empty() {
            return Ok(Vec::new());
        }

        let plan = Fft512Plan::global();
        let coeffs_f64 = quantized_to_f64(coeffs, ar_shift);
        let var_factor = precompute_clump_var_factor(&coeffs_f64);
        let workers = std::thread::available_parallelism().map_or(1, usize::from);
        let chunk_size = seeds.len().div_ceil(workers).max(1);

        let scored = std::thread::scope(|scope| {
            let handles: Vec<_> = seeds
                .chunks(chunk_size)
                .map(|chunk| {
                    scope.spawn(move || {
                        score_seed_chunk_cpu(plan, coeffs, var_factor, ar_shift, grain_scale_shift, chunk)
                    })
                })
                .collect();

            let mut out = Vec::with_capacity(seeds.len());
            for handle in handles {
                out.extend(handle.join().expect("a seed scoring worker panicked"));
            }

            out
        });

        Ok(scored)
    }
}

fn score_seed_chunk_cpu(
    plan: &Fft512Plan,
    coeffs: &[i32; AR_COEFFS],
    var_factor: f64,
    ar_shift: u32,
    grain_scale_shift: u32,
    chunk: &[u16],
) -> Vec<SeedScore> {
    let mut real = vec![0.0f64; FIELD_SIZE * FIELD_SIZE];
    let mut imag = vec![0.0f64; FIELD_SIZE * FIELD_SIZE];
    let mut col_re = vec![0.0f64; FIELD_SIZE];
    let mut col_im = vec![0.0f64; FIELD_SIZE];
    let mut half_plane = vec![0.0f64; HALF_ROWS * HALF_COLS];
    let mut kept_vals = Vec::with_capacity(80_000);
    let mut band_buf = Vec::with_capacity(HALF_ROWS);

    chunk
        .iter()
        .map(|&seed| {
            score_one_seed_cpu(
                plan,
                coeffs,
                var_factor,
                ar_shift,
                grain_scale_shift,
                seed,
                &mut real,
                &mut imag,
                &mut col_re,
                &mut col_im,
                &mut half_plane,
                &mut kept_vals,
                &mut band_buf,
            )
        })
        .collect()
}

/// Precomputed bit-reversal and twiddle tables for 512-point radix-2 FFTs.
struct Fft512Plan {
    bit_rev: [usize; FIELD_SIZE],
    /// Forward twiddles (`cos, sin`) concatenated across stages `half = 1, 2, ..., 256` (511 total).
    fwd_twiddles: Vec<(f64, f64)>,
    /// Inverse twiddles (`cos, sin`) concatenated across stages `half = 1, 2, ..., 256` (511 total).
    inv_twiddles: Vec<(f64, f64)>,
}

impl Fft512Plan {
    fn global() -> &'static Self {
        static PLAN: OnceLock<Fft512Plan> = OnceLock::new();
        PLAN.get_or_init(Self::new)
    }

    fn new() -> Self {
        let mut bit_rev = [0usize; FIELD_SIZE];
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = (i.reverse_bits()) >> (usize::BITS - 9);
        }

        let mut fwd_twiddles = Vec::with_capacity(FIELD_SIZE - 1);
        let mut inv_twiddles = Vec::with_capacity(FIELD_SIZE - 1);
        let mut half = 1usize;
        while half < FIELD_SIZE {
            let step = PI / half as f64;
            for k in 0..half {
                let phase = step * k as f64;
                let (sin, cos) = phase.sin_cos();
                fwd_twiddles.push((cos, -sin));
                inv_twiddles.push((cos, sin));
            }
            half *= 2;
        }

        Self {
            bit_rev,
            fwd_twiddles,
            inv_twiddles,
        }
    }

    fn fft_512(&self, real: &mut [f64], imag: &mut [f64], inverse: bool) {
        debug_assert_eq!(real.len(), FIELD_SIZE);
        debug_assert_eq!(imag.len(), FIELD_SIZE);

        for (i, &j) in self.bit_rev.iter().enumerate() {
            if i < j {
                real.swap(i, j);
                imag.swap(i, j);
            }
        }

        let twiddles = if inverse {
            &self.inv_twiddles
        } else {
            &self.fwd_twiddles
        };

        let mut half = 1usize;
        let mut tw_offset = 0usize;
        while half < FIELD_SIZE {
            let stage_tw = &twiddles[tw_offset..tw_offset + half];
            let span = half * 2;
            for start in (0..FIELD_SIZE).step_by(span) {
                for (k, &(cos, sin)) in stage_tw.iter().enumerate() {
                    let even = start + k;
                    let odd = even + half;
                    let or = real[odd];
                    let oi = imag[odd];
                    let tr = or * cos - oi * sin;
                    let ti = or * sin + oi * cos;

                    real[odd] = real[even] - tr;
                    imag[odd] = imag[even] - ti;
                    real[even] += tr;
                    imag[even] += ti;
                }
            }
            tw_offset += half;
            half *= 2;
        }

        if inverse {
            let scale = 1.0 / FIELD_SIZE as f64;
            for v in real.iter_mut() {
                *v *= scale;
            }

            for v in imag.iter_mut() {
                *v *= scale;
            }
        }
    }
}

/// Initial 16-bit AV1 LFSR state for block row `row` (AV1 §7.18.3.5).
pub(crate) fn row_seed(seed: u16, row: u32) -> u16 {
    let row = row & 255;
    let mut state = u32::from(seed);
    state ^= ((row * 37 + 178) & 255) << 8;
    state ^= (row * 173 + 105) & 255;

    state as u16
}

/// The template offsets an AV1 decoder picks for the blocks of one row of 32x32 blocks.
pub(crate) fn block_offsets(seed: u16, row: u32, blocks: usize) -> Vec<(usize, usize)> {
    let mut state = u32::from(row_seed(seed, row));

    let mut offsets = Vec::with_capacity(blocks);
    for _ in 0..blocks {
        let bit = (state ^ (state >> 1) ^ (state >> 3) ^ (state >> 12)) & 1;
        state = ((state >> 1) | (bit << 15)) & 0xFFFF;

        let random = (state >> 8) & 255;
        let x = 9 + (random >> 4) * 2;
        let y = 9 + (random & 15) * 2;
        offsets.push((x as usize, y as usize));
    }

    offsets
}

/// An in-place radix-2 FFT. The inverse divides by the length.
#[cfg(test)]
pub(crate) fn fft(real: &mut [f64], imaginary: &mut [f64], inverse: bool) {
    let length = real.len();
    debug_assert!(length.is_power_of_two());
    debug_assert_eq!(length, imaginary.len());

    let mut target = 0;
    for source in 1..length {
        let mut bit = length >> 1;
        while target & bit != 0 {
            target ^= bit;
            bit >>= 1;
        }
        target |= bit;

        if source < target {
            real.swap(source, target);
            imaginary.swap(source, target);
        }
    }

    let direction = if inverse { 1.0 } else { -1.0 };
    let mut half = 1;
    while half < length {
        let angle = direction * PI / half as f64;
        let twiddles: Vec<(f64, f64)> = (0..half)
            .map(|index| {
                let phase = angle * index as f64;
                (phase.cos(), phase.sin())
            })
            .collect();

        for start in (0..length).step_by(half * 2) {
            for (index, &(cos, sin)) in twiddles.iter().enumerate() {
                let even = start + index;
                let odd = even + half;
                let odd_real = real[odd] * cos - imaginary[odd] * sin;
                let odd_imaginary = real[odd] * sin + imaginary[odd] * cos;

                real[odd] = real[even] - odd_real;
                imaginary[odd] = imaginary[even] - odd_imaginary;
                real[even] += odd_real;
                imaginary[even] += odd_imaginary;
            }
        }

        half *= 2;
    }

    if inverse {
        let scale = 1.0 / length as f64;
        real.iter_mut().for_each(|value| *value *= scale);
        imaginary.iter_mut().for_each(|value| *value *= scale);
    }
}

#[cfg(test)]
fn wrapped_offset(index: usize) -> i64 {
    if index < FIELD_SIZE / 2 {
        index as i64
    } else {
        index as i64 - FIELD_SIZE as i64
    }
}

/// The autocorrelation indices that lie far enough from zero lag to count as a repeat.
#[cfg(test)]
pub(crate) fn kept_lags() -> Vec<usize> {
    let mut kept = Vec::new();
    for row in 0..FIELD_SIZE {
        let dy = wrapped_offset(row);
        for column in 0..FIELD_SIZE {
            let dx = wrapped_offset(column);
            let distance = ((dy * dy + dx * dx) as f64).sqrt();
            let in_range = dy.unsigned_abs() < MAX_LAG as u64 && dx.unsigned_abs() < MAX_LAG as u64;
            if in_range && distance > MIN_LAG_DISTANCE {
                kept.push(row * FIELD_SIZE + column);
            }
        }
    }

    kept
}

fn fill_field(template: &[i32], seed: u16, field: &mut [f64]) {
    let scale = 1.0 / 128.0;
    for block_row in 0..BLOCKS_PER_SIDE {
        let offsets = block_offsets(seed, block_row as u32, BLOCKS_PER_SIDE);
        for (block_column, &(x, y)) in offsets.iter().enumerate() {
            for line in 0..BLOCK_SIZE {
                let source = (y + line) * LUMA_TEMPLATE_COLS + x;
                let target = (block_row * BLOCK_SIZE + line) * FIELD_SIZE + block_column * BLOCK_SIZE;
                for offset in 0..BLOCK_SIZE {
                    field[target + offset] = template[source + offset] as f64 * scale;
                }
            }
        }
    }
}

fn quantized_to_f64(coeffs: &[i32; AR_COEFFS], ar_shift: u32) -> [f64; AR_COEFFS] {
    let scale = (1u32 << ar_shift) as f64;
    coeffs.map(|coeff| coeff as f64 / scale)
}

#[expect(
    clippy::too_many_arguments,
    reason = "reuses caller-owned scratch buffers across seeds in a worker thread"
)]
fn score_one_seed_cpu(
    plan: &Fft512Plan,
    coeffs: &[i32; AR_COEFFS],
    var_factor: f64,
    ar_shift: u32,
    grain_scale_shift: u32,
    seed: u16,
    real: &mut [f64],
    imag: &mut [f64],
    col_re: &mut [f64],
    col_im: &mut [f64],
    half_plane: &mut [f64],
    kept_vals: &mut Vec<f64>,
    band_buf: &mut Vec<f64>,
) -> SeedScore {
    let template = luma_template(coeffs, ar_shift, grain_scale_shift, seed);
    let guard =
        check_template_guard_with_var_factor(&template, TemplatePlane::Luma, var_factor, grain_scale_shift);

    fill_field(&template, seed, real);
    imag.fill(0.0);

    // Forward 2D FFT: rows then columns.
    for row in 0..FIELD_SIZE {
        let span = row * FIELD_SIZE..(row + 1) * FIELD_SIZE;
        plan.fft_512(&mut real[span.clone()], &mut imag[span], false);
    }

    let psd_scale = 1.0 / ((FIELD_SIZE * FIELD_SIZE) as f64);
    for col in 0..FIELD_SIZE {
        for row in 0..FIELD_SIZE {
            col_re[row] = real[row * FIELD_SIZE + col];
            col_im[row] = imag[row * FIELD_SIZE + col];
        }
        plan.fft_512(col_re, col_im, false);

        // Exact mean subtraction: zero DC bin `X[0, 0] = 0`, then compute normalized PSD.
        for row in 0..FIELD_SIZE {
            if col == 0 && row == 0 {
                col_re[0] = 0.0;
                col_im[0] = 0.0;
            } else {
                let r = col_re[row];
                let i = col_im[row];
                col_re[row] = (r * r + i * i) * psd_scale;
                col_im[row] = 0.0;
            }
        }

        // Inverse column FFT; only rows `0..HALF_ROWS` are needed for the half-plane.
        plan.fft_512(col_re, col_im, true);
        for row in 0..HALF_ROWS {
            real[row * FIELD_SIZE + col] = col_re[row];
            imag[row * FIELD_SIZE + col] = col_im[row];
        }
    }

    // Half-plane inverse row FFT (`0..HALF_ROWS` only).
    for row in 0..HALF_ROWS {
        let span = row * FIELD_SIZE..(row + 1) * FIELD_SIZE;
        plan.fft_512(&mut real[span.clone()], &mut imag[span], true);

        let src = &real[row * FIELD_SIZE..(row + 1) * FIELD_SIZE];
        let dst = &mut half_plane[row * HALF_COLS..(row + 1) * HALF_COLS];
        dst[..HALF_ROWS].copy_from_slice(&src[..HALF_ROWS]);
        dst[HALF_ROWS..HALF_COLS - 1].copy_from_slice(&src[FIELD_SIZE - (HALF_ROWS - 1)..FIELD_SIZE]);
        dst[HALF_COLS - 1] = 0.0;
    }

    let zero_lag = half_plane[0];
    score_half_plane_autocov_with_scratch(
        seed,
        half_plane,
        zero_lag,
        guard.passed,
        guard.clump_excess,
        guard.marginal_banding,
        kept_vals,
        band_buf,
    )
}

/// Computes the exact tiling, directional streak, 32x32 block-grid, and composite score from a
/// compact `200 x 400` half-plane autocorrelation buffer.
///
/// Layout of `half_plane[dy * 400 + col]`:
/// - `col in 0..200` stores `dx = col` (`0..=199`).
/// - `col in 200..399` stores `dx = -(399 - col)` (`-199..=-1`).
#[cfg(test)]
pub(crate) fn score_half_plane_autocov(
    seed: u16,
    half_plane: &[f64],
    zero_lag: f64,
    template_passed: bool,
    clump_excess: f64,
    marginal_banding_score: f64,
) -> SeedScore {
    let mut kept_vals = Vec::with_capacity(80_000);
    let mut band_buf = Vec::with_capacity(HALF_ROWS);
    score_half_plane_autocov_with_scratch(
        seed,
        half_plane,
        zero_lag,
        template_passed,
        clump_excess,
        marginal_banding_score,
        &mut kept_vals,
        &mut band_buf,
    )
}

fn top_k_mean(vals: &mut [f64]) -> f64 {
    if vals.len() > STREAK_TOP_K {
        let nth = vals.len() - STREAK_TOP_K;
        let (_, pivot, top) = vals.select_nth_unstable_by(nth, f64::total_cmp);
        let sum: f64 = pivot.max(0.0) + top.iter().map(|&val| val.max(0.0)).sum::<f64>();
        sum / STREAK_TOP_K as f64
    } else {
        let sum: f64 = vals.iter().map(|&val| val.max(0.0)).sum();
        sum / STREAK_TOP_K as f64
    }
}

/// Assembles a [SeedScore] from reduced half-plane autocorrelation metrics and template guards.
pub(crate) fn assemble_seed_score(
    seed: u16,
    tiling_score: f64,
    axis_streak_score: f64,
    block_grid_score: f64,
    template_passed: bool,
    clump_excess: f64,
    marginal_banding_score: f64,
) -> SeedScore {
    let score = tiling_score
        + 2.0 * axis_streak_score
        + 1.5 * block_grid_score
        + MARGINAL_BANDING_WEIGHT * marginal_banding_score
        + 0.25 * clump_excess;
    let passed = template_passed
        && axis_streak_score <= MAX_AXIS_STREAK
        && block_grid_score <= MAX_BLOCK_GRID
        && marginal_banding_score <= MAX_MARGINAL_BANDING
        && score.is_finite();

    SeedScore {
        seed,
        tiling_score,
        axis_streak_score,
        block_grid_score,
        marginal_banding_score,
        clump_excess,
        score,
        passed,
    }
}

/// Returns a failing infinite [SeedScore] when zero-lag or autocorrelation values are invalid.
pub(crate) fn invalid_seed_score(seed: u16, clump_excess: f64, marginal_banding_score: f64) -> SeedScore {
    SeedScore {
        seed,
        tiling_score: f64::INFINITY,
        axis_streak_score: f64::INFINITY,
        block_grid_score: f64::INFINITY,
        marginal_banding_score,
        clump_excess,
        score: f64::INFINITY,
        passed: false,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "reuses caller-owned scratch vectors across seeds"
)]
fn score_half_plane_autocov_with_scratch(
    seed: u16,
    half_plane: &[f64],
    zero_lag: f64,
    template_passed: bool,
    clump_excess: f64,
    marginal_banding_score: f64,
    kept_vals: &mut Vec<f64>,
    band_buf: &mut Vec<f64>,
) -> SeedScore {
    debug_assert_eq!(half_plane.len(), HALF_ROWS * HALF_COLS);
    if !zero_lag.is_finite() || zero_lag <= 0.0 {
        return invalid_seed_score(seed, clump_excess, marginal_banding_score);
    }

    let inv_zero = 1.0 / zero_lag;
    let at = |dy: usize, dx: i32| -> f64 {
        let col = if dx >= 0 {
            dx as usize
        } else {
            HALF_ROWS + ((HALF_ROWS as i32 - 1) + dx) as usize
        };

        half_plane[dy * HALF_COLS + col] * inv_zero
    };

    // Half-plane tiling score (`max(r) + 2.0 * p99.9(r)` over kept lags, O(N) selection).
    kept_vals.clear();
    let mut max_r = f64::NEG_INFINITY;
    let min_dist_sq = MIN_LAG_DISTANCE * MIN_LAG_DISTANCE;
    for dy in 0..HALF_ROWS {
        let dy_sq = (dy * dy) as f64;
        let dx_start = if dy == 0 { 0 } else { -(HALF_ROWS as i32 - 1) };
        for dx in dx_start..(HALF_ROWS as i32) {
            let dist_sq = dy_sq + (dx * dx) as f64;
            if dist_sq > min_dist_sq {
                let corr = at(dy, dx);
                if corr > max_r {
                    max_r = corr;
                }
                kept_vals.push(corr);
            }
        }
    }

    let tail_index = (TAIL_QUANTILE * (kept_vals.len() - 1) as f64) as usize;
    let (_, p999_slot, _) = kept_vals.select_nth_unstable_by(tail_index, f64::total_cmp);
    let tiling_score = max_r + 2.0 * *p999_slot;

    // Half-plane directional streak score (mean of top-8 positive `r` in 4 bands).
    band_buf.clear();
    band_buf.extend((13..HALF_ROWS as i32).map(|dx| at(0, dx)));
    let horiz = top_k_mean(band_buf);

    band_buf.clear();
    band_buf.extend((13..HALF_ROWS).map(|dy| at(dy, 0)));
    let vert = top_k_mean(band_buf);

    band_buf.clear();
    band_buf.extend((9..141).map(|dist| at(dist, dist as i32)));
    let diag1 = top_k_mean(band_buf);

    band_buf.clear();
    band_buf.extend((9..141).map(|dist| at(dist, -(dist as i32))));
    let diag2 = top_k_mean(band_buf);
    let axis_streak_score = horiz.max(vert).max(diag1).max(diag2);

    // 32x32 block grid periodicity score over half-plane multiples.
    let mut block_grid_score = 0.0f64;
    for dy in (0..HALF_ROWS).step_by(BLOCK_SIZE) {
        let dx_start = if dy == 0 {
            BLOCK_SIZE as i32
        } else {
            -((HALF_ROWS as i32 - 1) / BLOCK_SIZE as i32) * BLOCK_SIZE as i32
        };
        let mut dx = dx_start;
        while dx < HALF_ROWS as i32 {
            if dy != 0 || dx != 0 {
                let corr = at(dy, dx);
                if corr > block_grid_score {
                    block_grid_score = corr;
                }
            }
            dx += BLOCK_SIZE as i32;
        }
    }

    assemble_seed_score(
        seed,
        tiling_score,
        axis_streak_score,
        block_grid_score,
        template_passed,
        clump_excess,
        marginal_banding_score,
    )
}

/// How strongly a frame of grain built from one seed repeats itself (tiling metric only).
#[cfg(test)]
pub(crate) fn repeat_score(
    coeffs: &[i32; AR_COEFFS],
    ar_shift: u32,
    grain_scale_shift: u32,
    seed: u16,
    _kept: &[usize],
) -> f64 {
    let mut scorer = CpuSeedScorer;
    let scored = scorer
        .score_seeds(coeffs, ar_shift, grain_scale_shift, &[seed])
        .expect("CPU scoring succeeds");
    scored[0].tiling_score
}

/// Quantised luma AR weights, their shift, and grain scale shift.
type LumaWeightsKey = ([i32; AR_COEFFS], u32, u32);
/// Quantised chroma AR weights, their shift, grain scale shift, and chroma plane.
type ChromaWeightsKey = ([i32; AR_COEFFS], u32, u32, ChromaPlane);

/// Cache of 135-seed chroma template-guard pass masks, keyed strictly by each chroma plane's own
/// AR weights so chroma changes never invalidate luma [SeedScores].
#[derive(Debug, Default)]
pub(crate) struct ChromaTemplateCache {
    masks: HashMap<ChromaWeightsKey, [bool; FGSE_SEEDS.len()]>,
}

impl ChromaTemplateCache {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Returns the 135-seed pass mask (in [FGSE_SEEDS] order) for `plane`'s AR weights.
    pub(crate) fn pass_mask(
        &mut self,
        coeffs: &[i32; AR_COEFFS],
        ar_shift: u32,
        grain_scale_shift: u32,
        plane: ChromaPlane,
    ) -> &[bool; FGSE_SEEDS.len()] {
        let key = (*coeffs, ar_shift, grain_scale_shift, plane);
        self.masks.entry(key).or_insert_with(|| {
            let coeffs_f64 = quantized_to_f64(coeffs, ar_shift);
            let var_factor = precompute_clump_var_factor(&coeffs_f64);
            let mut mask = [false; FGSE_SEEDS.len()];
            let workers = std::thread::available_parallelism().map_or(1, usize::from).min(8);
            let chunk_size = mask.len().div_ceil(workers).max(1);

            std::thread::scope(|scope| {
                for (mask_chunk, seed_chunk) in mask.chunks_mut(chunk_size).zip(FGSE_SEEDS.chunks(chunk_size))
                {
                    scope.spawn(move || {
                        eval_chroma_mask_chunk(
                            coeffs,
                            ar_shift,
                            grain_scale_shift,
                            plane,
                            var_factor,
                            seed_chunk,
                            mask_chunk,
                        );
                    });
                }
            });

            mask
        })
    }
}

fn eval_chroma_mask_chunk(
    coeffs: &[i32; AR_COEFFS],
    ar_shift: u32,
    grain_scale_shift: u32,
    plane: ChromaPlane,
    var_factor: f64,
    seeds: &[u16],
    mask_chunk: &mut [bool],
) {
    for (slot, &seed) in mask_chunk.iter_mut().zip(seeds.iter()) {
        let template = chroma_template(coeffs, ar_shift, grain_scale_shift, seed, plane);
        let report = check_template_guard_with_var_factor(
            &template,
            TemplatePlane::Chroma(plane),
            var_factor,
            grain_scale_shift,
        );
        *slot = report.passed && report.marginal_banding <= MAX_CHROMA_MARGINAL_BANDING;
    }
}

/// A cache of every listed seed's composite score, keyed strictly by luma AR weights.
#[derive(Debug, Default)]
pub(crate) struct SeedScores {
    scores: HashMap<LumaWeightsKey, Vec<SeedScore>>,
}

impl SeedScores {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn scores_for(
        &mut self,
        coeffs: &[i32; AR_COEFFS],
        ar_shift: u32,
        grain_scale_shift: u32,
        scorer: &mut dyn SeedScorer,
    ) -> Result<&[SeedScore], anyhow::Error> {
        let key = (*coeffs, ar_shift, grain_scale_shift);
        if let Entry::Vacant(entry) = self.scores.entry(key) {
            let computed = scorer.score_seeds(coeffs, ar_shift, grain_scale_shift, &FGSE_SEEDS)?;
            entry.insert(computed);
        }

        Ok(&self.scores[&key])
    }

    /// The listed seed with the lowest composite score that is not in `taken`, preferring seeds
    /// passing both luma (FFT + template) and `chroma_pass_mask` when provided.
    pub(crate) fn calmest(
        &mut self,
        coeffs: &[i32; AR_COEFFS],
        ar_shift: u32,
        grain_scale_shift: u32,
        taken: &[u16],
        chroma_pass_mask: Option<&[bool]>,
        scorer: &mut dyn SeedScorer,
    ) -> Result<Option<u16>, anyhow::Error> {
        if FGSE_SEEDS.iter().all(|seed| taken.contains(seed)) {
            return Ok(None);
        }

        let scores = self.scores_for(coeffs, ar_shift, grain_scale_shift, scorer)?;

        let mut best_passing: Option<(f64, u16)> = None;
        let mut best_any: Option<(f64, u16)> = None;
        for (index, entry) in scores.iter().enumerate() {
            if taken.contains(&entry.seed) {
                continue;
            }

            if best_any.is_none_or(|(best_score, _)| entry.score < best_score) {
                best_any = Some((entry.score, entry.seed));
            }
            let chroma_ok = chroma_pass_mask.is_none_or(|mask| mask[index]);
            if entry.passed
                && chroma_ok
                && best_passing.is_none_or(|(best_score, _)| entry.score < best_score)
            {
                best_passing = Some((entry.score, entry.seed));
            }
        }

        Ok(best_passing.or(best_any).map(|(_, seed)| seed))
    }

    /// Returns whether `seed` passes both luma (FFT + template) and `chroma_pass_mask` guards for
    /// the given quantized AR parameters.
    pub(crate) fn seed_passes(
        &mut self,
        seed: u16,
        coeffs: &[i32; AR_COEFFS],
        ar_shift: u32,
        grain_scale_shift: u32,
        chroma_pass_mask: Option<&[bool]>,
        scorer: &mut dyn SeedScorer,
    ) -> Result<bool, anyhow::Error> {
        let scores = self.scores_for(coeffs, ar_shift, grain_scale_shift, scorer)?;
        for (index, entry) in scores.iter().enumerate() {
            if entry.seed == seed {
                let chroma_ok = chroma_pass_mask.is_none_or(|mask| mask[index]);
                return Ok(entry.passed && chroma_ok);
            }
        }

        Ok(false)
    }

    /// Returns a vetted, score-sorted pool of seeds for fresh runs: up to 64 seeds passing both
    /// luma and chroma guards, falling back to the top 16 least-bad seeds if fewer than 16 pass.
    pub(crate) fn vetted_fresh_pool(
        &mut self,
        coeffs: &[i32; AR_COEFFS],
        ar_shift: u32,
        grain_scale_shift: u32,
        chroma_pass_mask: Option<&[bool]>,
        scorer: &mut dyn SeedScorer,
    ) -> Result<Vec<u16>, anyhow::Error> {
        let scores = self.scores_for(coeffs, ar_shift, grain_scale_shift, scorer)?;

        let mut passing: Vec<(usize, f64, u16)> = scores
            .iter()
            .enumerate()
            .filter(|&(index, entry)| entry.passed && chroma_pass_mask.is_none_or(|mask| mask[index]))
            .map(|(index, entry)| (index, entry.score, entry.seed))
            .collect();

        if passing.len() >= MIN_FRESH_POOL {
            passing.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            passing.truncate(MAX_FRESH_POOL);
            return Ok(passing.into_iter().map(|(_, _, seed)| seed).collect());
        }

        let mut all: Vec<(usize, f64, u16)> = scores
            .iter()
            .enumerate()
            .map(|(index, entry)| (index, entry.score, entry.seed))
            .collect();
        all.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        all.truncate(MIN_FRESH_POOL);
        Ok(all.into_iter().map(|(_, _, seed)| seed).collect())
    }
}
