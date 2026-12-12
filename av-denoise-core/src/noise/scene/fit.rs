use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::fit_math::{
    dot4,
    fast_exp,
    fast_ln,
    luma_hat,
    luma_hat_pair,
    quantile_finite_in_place,
    quantile_in_place,
    weighted_median,
};
use super::nnls::{MAX_EQUATION_COLUMNS, NormalEquations};

/// The fewest usable cells a window needs for a colour fit, below which its level is flat.
pub(crate) const SCENE_MIN_CELLS: usize = 2048;

/// The luma knots of the hat functions, in 8-bit codes.
pub(super) const LUMA_KNOTS: [f64; 5] = [0.0, 64.0, 128.0, 192.0, 255.0];

/// The design columns of the largest colour group set, 5 luma hats, 2 saturation and 2 hue terms.
const MAX_COLUMNS: usize = MAX_EQUATION_COLUMNS;

/// The frames of a cell stack, whose temporal mean keeps one part in this many of the grain.
const STACK_FRAMES: f64 = 5.0;

/// The quantile of feature per unit of grain that reads as grain alone, the calmest cells' ratio.
const CALM_QUANTILE: f64 = 0.1;

/// The speed, in pixels per frame, past which motion no longer scales the gradient leak.
const MOTION_CAP: f64 = 4.0;

/// The leak features, gradient, detail, gradient times motion and lag growth.
const LEAK_FEATURES: usize = 4;

/// The index of lag growth among the leak features.
const LAG_GROWTH: usize = 3;

/// The rounds of the alternating leak and colour fit.
const ITERATIONS: usize = 6;

/// The pseudo-cells the colour fit's prior holds at each luma knot, and over the saturated hues.
const PRIOR_CELLS: f64 = 75.0;

/// The fully saturated hues of the prior's pseudo-cells, as cosine and sine.
const ANCHOR_HUES: [(f64, f64); 4] = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)];

/// The speed, in pixels per frame, that adds 1 to a cell's leak score.
const LEAK_SCORE_SPEED: f64 = 2.0;

/// The quantile of the cells' leak scores that reads as a typical score.
const TYPICAL_SCORE_QUANTILE: f64 = 0.5;

/// The leak score that halves a cell's calm weight, over the typical score.
const HALVING_SPREAD: f64 = 2.0;

/// The smallest leak score that halves a cell's calm weight.
const HALVING_FLOOR: f64 = 1.0;

/// How steeply the calm weight falls past the halving score.
const HALVING_POWER: i32 = 4;

/// The ridge added to the colour fit's gram diagonal.
const RIDGE: f64 = 1.0e-3;

/// The Huber threshold, in robust spreads.
const HUBER: f64 = 1.5;

/// The median absolute deviation's scale to a Gaussian standard deviation.
const MAD_SCALE: f64 = 1.4826;

/// Added to the robust spread so a perfect fit keeps finite weights.
const SPREAD_FLOOR: f64 = 1.0e-6;

/// The share of the predicted grain a leak-corrected level never drops below.
const CORRECTED_FLOOR: f64 = 0.25;

/// The smallest level the fit takes the log of.
const LEVEL_FLOOR: f64 = 1.0e-6;

/// The cells that share one independent reading, since neighbouring cells correlate.
const CELL_CORRELATION: f64 = 4.0;

/// The smallest effective cell count the BIC uses.
const MIN_COUNT: f64 = 10.0;

/// Added to the residual score before its log in the BIC.
const RSS_FLOOR: f64 = 1.0e-9;

/// The Cb and Cr code of a neutral grey.
const CHROMA_CENTRE: f32 = 128.0;

/// The Cb and Cr distance from grey that reads as full saturation.
pub(super) const CHROMA_RANGE: f32 = 112.0;

/// Background workers for the seven non-constant colour group subsets.
const WORKER_COUNT: usize = ColourGroups::SUBSETS.len() - 1;

/// One cell's grain reading and colour, in 8-bit codes or codes squared.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellSample {
    /// The grain level, NaN when the cell has too few looks.
    pub level: f32,
    /// The mean squared gradient of the temporal mean.
    pub gradient: f32,
    /// The mean squared high-pass of the temporal mean.
    pub detail: f32,
    /// The median member speed, in pixels per frame.
    pub motion: f32,
    /// Half the mean squared difference of members 1 frame apart, NaN with no such pair.
    pub lag1: f32,
    /// Half the mean squared difference of members 2 frames apart, NaN with no such pair.
    pub lag2: f32,
    /// The mean of the temporal mean.
    pub luma: f32,
    /// The darkest pixel of the temporal mean.
    pub luma_min: f32,
    /// The brightest pixel of the temporal mean.
    pub luma_max: f32,
    /// The Cb and Cr distance from grey over 112, at most 1.
    pub saturation: f32,
    /// The saturation times the cosine of the hue angle.
    pub hue_cos: f32,
    /// The saturation times the sine of the hue angle.
    pub hue_sin: f32,
}

impl CellSample {
    /// Sets the colour terms from a mean Cb and Cr in 8-bit codes.
    pub(crate) fn set_chroma(&mut self, cb: f32, cr: f32) {
        let blue = cb - CHROMA_CENTRE;
        let red = cr - CHROMA_CENTRE;
        let distance = (blue * blue + red * red).sqrt();
        let saturation = (distance / CHROMA_RANGE).clamp(0.0, 1.0);

        self.saturation = saturation;
        if distance > 0.0 {
            let scale = saturation / distance;
            self.hue_cos = blue * scale;
            self.hue_sin = red * scale;
        } else {
            self.hue_cos = 0.0;
            self.hue_sin = 0.0;
        }
    }
}

/// One pseudo-cell of the colour fit's prior.
struct PriorRow {
    /// The design row of the pseudo-cell's colour.
    row: [f64; MAX_COLUMNS],
    /// Whether it reads the flat level, or else 0.
    reads_flat: bool,
    /// The cells it counts as.
    weight: f64,
}

/// Compact sparse colour basis for one cell.
#[derive(Clone, Copy)]
struct CellBasis {
    /// Active luma hat segment index in 0..=3, touching columns `luma_seg` and `luma_seg + 1`.
    luma_seg: u8,
    luma_w0: f64,
    luma_w1: f64,
    sat: f64,
    sat2: f64,
    hue_cos: f64,
    hue_sin: f64,
}

impl CellBasis {
    #[inline]
    fn from_sample(sample: &CellSample) -> Self {
        let luma = f64::from(sample.luma);
        let (luma_seg, luma_w0, luma_w1) = luma_hat_pair(luma);
        let sat = f64::from(sample.saturation);
        let hue_cos = f64::from(sample.hue_cos);
        let hue_sin = f64::from(sample.hue_sin);

        Self {
            luma_seg,
            luma_w0,
            luma_w1,
            sat,
            sat2: sat * sat,
            hue_cos,
            hue_sin,
        }
    }
}

/// The colour groups a scene fit keeps.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ColourGroups {
    /// Five luma hat functions instead of one constant.
    pub luma: bool,
    /// Saturation and its square.
    pub saturation: bool,
    /// The saturation-weighted hue cosine and sine.
    pub hue: bool,
}

impl ColourGroups {
    /// Every set of groups, smaller sets first.
    const SUBSETS: [Self; 8] = [
        Self::with(false, false, false),
        Self::with(true, false, false),
        Self::with(false, true, false),
        Self::with(false, false, true),
        Self::with(true, true, false),
        Self::with(true, false, true),
        Self::with(false, true, true),
        Self::with(true, true, true),
    ];

    const fn with(luma: bool, saturation: bool, hue: bool) -> Self {
        Self {
            luma,
            saturation,
            hue,
        }
    }

    fn columns(self) -> usize {
        let luma_columns = self.luma_columns();
        let saturation_columns = if self.saturation { 2 } else { 0 };
        let hue_columns = if self.hue { 2 } else { 0 };

        luma_columns + saturation_columns + hue_columns
    }

    /// Writes the design row of `colour` into `row` and returns its column count.
    fn design_row(self, colour: &Colour, row: &mut [f64; MAX_COLUMNS]) -> usize {
        let mut columns = 0;

        if self.luma {
            for index in 0..LUMA_KNOTS.len() {
                row[columns] = luma_hat(colour.luma, index);
                columns += 1;
            }
        } else {
            row[0] = 1.0;
            columns = 1;
        }

        if self.saturation {
            row[columns] = colour.saturation;
            row[columns + 1] = colour.saturation * colour.saturation;
            columns += 2;
        }

        if self.hue {
            row[columns] = colour.hue_cos;
            row[columns + 1] = colour.hue_sin;
            columns += 2;
        }

        columns
    }

    /// Writes the active design columns from a precomputed sparse basis into `equations`.
    #[inline]
    fn add_basis_row<const LUMA: bool, const SAT: bool, const HUE: bool>(
        equations: &mut NormalEquations,
        basis: &CellBasis,
        target: f64,
        weight: f64,
    ) {
        let mut indices = [0usize; 6];
        let mut values = [0.0f64; 6];

        let mut count = if LUMA {
            let seg = usize::from(basis.luma_seg);
            (indices[0], values[0]) = (seg, basis.luma_w0);
            (indices[1], values[1]) = (seg + 1, basis.luma_w1);
            2
        } else {
            (indices[0], values[0]) = (0, 1.0);
            1
        };

        let mut offset = if LUMA { LUMA_KNOTS.len() } else { 1 };
        if SAT {
            (indices[count], values[count]) = (offset, basis.sat);
            (indices[count + 1], values[count + 1]) = (offset + 1, basis.sat2);
            count += 2;
            offset += 2;
        }

        if HUE {
            (indices[count], values[count]) = (offset, basis.hue_cos);
            (indices[count + 1], values[count + 1]) = (offset + 1, basis.hue_sin);
            count += 2;
        }

        equations.add_sparse_row(&indices[..count], &values[..count], target, weight);
    }

    /// Evaluates the dot product of the active design columns with `beta`.
    #[inline]
    fn eval_eta_const<const LUMA: bool, const SAT: bool, const HUE: bool>(
        basis: &CellBasis,
        beta: &[f64; MAX_COLUMNS],
    ) -> f64 {
        let (mut sum, mut columns) = if LUMA {
            let seg = usize::from(basis.luma_seg);
            let luma_sum = basis.luma_w0 * beta[seg] + basis.luma_w1 * beta[seg + 1];
            (luma_sum, 5)
        } else {
            (beta[0], 1)
        };

        if SAT {
            sum += basis.sat * beta[columns] + basis.sat2 * beta[columns + 1];
            columns += 2;
        }

        if HUE {
            sum += basis.hue_cos * beta[columns] + basis.hue_sin * beta[columns + 1];
        }

        sum
    }

    fn luma_columns(self) -> usize {
        if self.luma { LUMA_KNOTS.len() } else { 1 }
    }

    /// The prior's pseudo-cells.
    ///
    /// [PRIOR_CELLS] grey cells at each luma knot read the flat level. A fit without luma hats puts
    /// all five knots' cells on its constant column. When the fit keeps saturation or hue terms,
    /// [PRIOR_CELLS] more, spread over the fully saturated [ANCHOR_HUES], cover those terms alone and
    /// read 0. A colour far from the calm cells then takes the level of its luma.
    fn prior_rows(self) -> Vec<PriorRow> {
        let mut rows = Vec::with_capacity(LUMA_KNOTS.len() + ANCHOR_HUES.len());

        for luma in LUMA_KNOTS {
            let grey = Colour {
                luma,
                saturation: 0.0,
                hue_cos: 0.0,
                hue_sin: 0.0,
            };
            let mut row = [0.0; MAX_COLUMNS];
            self.design_row(&grey, &mut row);

            let pseudo = PriorRow {
                row,
                reads_flat: true,
                weight: PRIOR_CELLS,
            };
            rows.push(pseudo);
        }

        if !self.saturation && !self.hue {
            return rows;
        }

        let luma_columns = self.luma_columns();
        for (hue_cos, hue_sin) in ANCHOR_HUES {
            let saturated = Colour {
                luma: 0.0,
                saturation: 1.0,
                hue_cos,
                hue_sin,
            };
            let mut row = [0.0; MAX_COLUMNS];
            self.design_row(&saturated, &mut row);
            row[..luma_columns].fill(0.0);

            let pseudo = PriorRow {
                row,
                reads_flat: false,
                weight: PRIOR_CELLS / ANCHOR_HUES.len() as f64,
            };
            rows.push(pseudo);
        }

        rows
    }
}

/// A cell's colour, the inputs of the colour curve.
#[derive(Debug, Clone, Copy)]
struct Colour {
    luma: f64,
    saturation: f64,
    hue_cos: f64,
    hue_sin: f64,
}

impl Colour {
    fn new(luma: f32, saturation: f32, hue_cos: f32, hue_sin: f32) -> Self {
        Self {
            luma: f64::from(luma),
            saturation: f64::from(saturation),
            hue_cos: f64::from(hue_cos),
            hue_sin: f64::from(hue_sin),
        }
    }
}

/// A scene's grain level as a function of colour.
///
/// The level is `exp(eta)`, with `eta` linear in the kept groups' design columns. A flat fit holds
/// one level for every colour.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneFit {
    pub(crate) groups: ColourGroups,
    /// The weight of each design column in `eta`.
    pub(crate) beta: Vec<f32>,
    /// The weight of each leak feature, which prediction leaves out.
    pub(crate) gamma: [f32; LEAK_FEATURES],
    /// The level of a window with too few usable cells for a colour fit.
    pub(crate) flat_level: Option<f32>,
}

impl SceneFit {
    /// A fit with `groups` and design column weights `beta`, and no leak.
    #[cfg(test)]
    pub(crate) fn with_groups(groups: ColourGroups, beta: Vec<f32>) -> Self {
        Self {
            groups,
            beta,
            gamma: [0.0; LEAK_FEATURES],
            flat_level: None,
        }
    }

    pub(crate) fn flat(level: f32) -> Self {
        Self {
            groups: ColourGroups::default(),
            beta: Vec::new(),
            gamma: [0.0; LEAK_FEATURES],
            flat_level: Some(level),
        }
    }

    /// The grain level of a cell of this colour with no leak, in 8-bit codes squared.
    pub fn predict(&self, luma: f32, saturation: f32, hue_cos: f32, hue_sin: f32) -> f32 {
        if let Some(level) = self.flat_level {
            return level;
        }

        let colour = Colour::new(luma, saturation, hue_cos, hue_sin);
        let mut row = [0.0; MAX_COLUMNS];
        let columns = self.groups.design_row(&colour, &mut row);
        let eta: f64 = row[..columns]
            .iter()
            .zip(&self.beta)
            .map(|(value, weight)| value * f64::from(*weight))
            .sum();

        eta.exp() as f32
    }
}

/// Fits a scene's grain level to the cells of its window.
///
/// Cells with a NaN or infinite level are dropped. Cells touching `limits`, the clip limits in 8-bit codes,
/// take no part in the colour fit. Cells count in the colour fit by how calm they are, and
/// pseudo-cells at the calm cells' level pull every colour towards it, so a colour that few calm
/// cells support predicts that level. Each colour group is kept only when it lowers the BIC. A window
/// with fewer than [SCENE_MIN_CELLS] usable cells is flat at its median level, and an empty one
/// reads 0.
pub fn fit_scene(samples: &[CellSample], limits: (f32, f32)) -> SceneFit {
    let pool = fit_pool();
    pool.fit_scene(samples, limits)
}

/// Reusable scratch buffers for preparing [SceneCells] without per-frame allocations.
#[derive(Default)]
struct PrepScratch {
    grain_in_mean: Vec<f64>,
    gradients: Vec<f64>,
    details: Vec<f64>,
    growth: Vec<f64>,
    speeds: Vec<f64>,
    still: Vec<f64>,
    scores: Vec<f64>,
    scratch_f64: Vec<f64>,
    pairs: Vec<(f64, f64)>,
}

/// Reusable per-worker scratch buffers for [fit_groups].
#[derive(Default)]
struct GroupScratch {
    eta: Vec<f64>,
    grain: Vec<f64>,
    inv_grain: Vec<f64>,
    targets: Vec<f64>,
    weights: Vec<f64>,
    deviations: Vec<f64>,
    median_buf: Vec<f64>,
}

impl GroupScratch {
    fn reset(&mut self, len: usize, start_eta: f64, start_median: f64, trust: &[f64]) {
        self.eta.clear();
        self.eta.resize(len, start_eta);
        self.grain.clear();
        self.grain.resize(len, start_median);
        self.inv_grain.clear();
        self.inv_grain.resize(len, 1.0 / start_median);
        self.targets.resize(len, 0.0);
        self.weights.clear();
        self.weights.extend_from_slice(trust);
        self.deviations.resize(len, 0.0);
        self.median_buf
            .reserve(len.saturating_sub(self.median_buf.capacity()));
    }
}

/// Coordinator-owned reusable buffers, serialized across concurrent callers.
struct CoordinatorState {
    prep: PrepScratch,
    cells: Option<SceneCells>,
    main_scratch: GroupScratch,
}

/// Shared job state between the coordinator and the seven persistent worker threads.
struct DispatchState {
    generation: u64,
    cells: Option<Arc<SceneCells>>,
    remaining: usize,
    results: [Option<GroupFit>; WORKER_COUNT],
}

/// Shared dispatch channel for [FitPool].
struct SharedDispatch {
    state: Mutex<DispatchState>,
    work_ready: Condvar,
    all_done: Condvar,
}

/// Persistent worker pool and scratch cache for [fit_scene].
struct FitPool {
    coordinator: Mutex<CoordinatorState>,
    dispatch: Arc<SharedDispatch>,
}

impl FitPool {
    fn new() -> Self {
        let state = DispatchState {
            generation: 0,
            cells: None,
            remaining: 0,
            results: std::array::from_fn(|_| None),
        };
        let dispatch = Arc::new(SharedDispatch {
            state: Mutex::new(state),
            work_ready: Condvar::new(),
            all_done: Condvar::new(),
        });

        for worker_index in 0..WORKER_COUNT {
            let worker_dispatch = Arc::clone(&dispatch);
            let groups = ColourGroups::SUBSETS[worker_index + 1];
            let name = format!("scene-fit-{worker_index}");
            let spawn = std::thread::Builder::new()
                .name(name)
                .spawn(move || fit_worker_loop(worker_dispatch, worker_index, groups));
            spawn.expect("scene fit worker thread spawns");
        }

        let coordinator = CoordinatorState {
            prep: PrepScratch::default(),
            cells: Some(SceneCells::default()),
            main_scratch: GroupScratch::default(),
        };

        Self {
            coordinator: Mutex::new(coordinator),
            dispatch,
        }
    }

    fn fit_scene(&self, samples: &[CellSample], limits: (f32, f32)) -> SceneFit {
        let mut coordinator = self.coordinator.lock().expect("scene fit coordinator poisoned");
        let mut cells = coordinator.cells.take().unwrap_or_default();
        let populated = cells.populate(samples, limits, &mut coordinator.prep);

        let PreparedOutcome::Ready = populated else {
            coordinator.cells = Some(cells);
            return match populated {
                PreparedOutcome::Empty => SceneFit::flat(0.0),
                PreparedOutcome::Flat(level) => SceneFit::flat(level),
                PreparedOutcome::Ready => unreachable!(),
            };
        };

        let usable = cells.usable as f64;
        let count = (usable / CELL_CORRELATION).max(MIN_COUNT);
        let cells_arc = Arc::new(cells);

        {
            let mut state = self.dispatch.state.lock().expect("scene fit dispatch poisoned");
            state.cells = Some(Arc::clone(&cells_arc));
            state.remaining = WORKER_COUNT;
            state.generation += 1;
            self.dispatch.work_ready.notify_all();
        }

        let first_fit = fit_groups(
            &cells_arc,
            ColourGroups::SUBSETS[0],
            &mut coordinator.main_scratch,
        );

        let worker_fits = {
            let mut state = self.dispatch.state.lock().expect("scene fit dispatch poisoned");
            while state.remaining > 0 {
                state = self
                    .dispatch
                    .all_done
                    .wait(state)
                    .expect("scene fit dispatch poisoned");
            }
            state.cells = None;
            std::array::from_fn::<Option<GroupFit>, WORKER_COUNT, _>(|index| state.results[index].take())
        };

        let recovered = Arc::try_unwrap(cells_arc)
            .ok()
            .expect("all scene fit workers dropped their cells reference");
        coordinator.cells = Some(recovered);
        drop(coordinator);

        let mut best: Option<(f64, ColourGroups, GroupFit)> = None;
        let all_fits = std::iter::once(first_fit).chain(
            worker_fits
                .into_iter()
                .map(|result| result.expect("every scene fit worker produced a result")),
        );

        for (groups, fitted) in ColourGroups::SUBSETS.into_iter().zip(all_fits) {
            let parameters = (groups.columns() + LEAK_FEATURES) as f64;
            let score = fitted.rss + RSS_FLOOR;
            let bic = count * score.ln() + parameters * count.ln();

            let better = best.as_ref().is_none_or(|(best_bic, ..)| bic < *best_bic);
            if better {
                best = Some((bic, groups, fitted));
            }
        }

        let (_, groups, fitted) = best.expect("at least one group set is fitted");
        let beta = fitted.beta[..fitted.columns]
            .iter()
            .map(|weight| *weight as f32)
            .collect();
        let gamma = fitted.gamma.map(|weight| weight as f32);

        SceneFit {
            groups,
            beta,
            gamma,
            flat_level: None,
        }
    }
}

fn fit_pool() -> &'static FitPool {
    static POOL: OnceLock<FitPool> = OnceLock::new();
    POOL.get_or_init(FitPool::new)
}

fn fit_worker_loop(dispatch: Arc<SharedDispatch>, worker_index: usize, groups: ColourGroups) {
    let mut seen_generation = 0;
    let mut scratch = GroupScratch::default();

    loop {
        let cells = {
            let mut state = dispatch.state.lock().expect("scene fit dispatch poisoned");
            while state.generation == seen_generation {
                state = dispatch
                    .work_ready
                    .wait(state)
                    .expect("scene fit dispatch poisoned");
            }

            seen_generation = state.generation;
            let cells_ref = state.cells.as_ref().expect("cells present for generation");
            Arc::clone(cells_ref)
        };

        let fitted = fit_groups(&cells, groups, &mut scratch);
        drop(cells);

        let mut state = dispatch.state.lock().expect("scene fit dispatch poisoned");
        state.results[worker_index] = Some(fitted);
        state.remaining -= 1;
        if state.remaining == 0 {
            dispatch.all_done.notify_one();
        }
    }
}

/// Outcome of preparing [SceneCells] from raw window samples.
enum PreparedOutcome {
    Empty,
    Flat(f32),
    Ready,
}

/// The finite cells of a window, prepared for the fit.
#[derive(Default)]
struct SceneCells {
    /// Each level, floored so its log is finite.
    values: Vec<f64>,
    /// Precomputed sparse colour basis for each cell.
    basis: Vec<CellBasis>,
    leak: Vec<[f64; LEAK_FEATURES]>,
    /// 1 for a usable cell, 0 for one that touches the clip limits or reads 0.
    trust: Vec<f64>,
    usable: usize,
    /// Each cell's calm weight, 1 for the calmest and near 0 for a leaking one.
    calm: Vec<f64>,
    /// The log level of the calm cells, which colours without calm support predict.
    flat_eta: f64,
    /// Median of `values`, shared as the starting grain across every subset.
    start_median: f64,
    /// Natural log of `start_median`.
    start_eta: f64,
}

impl SceneCells {
    /// Populates `self` from `samples` using reusable `prep` scratch buffers.
    fn populate(
        &mut self,
        samples: &[CellSample],
        limits: (f32, f32),
        prep: &mut PrepScratch,
    ) -> PreparedOutcome {
        let (low, high) = limits;
        self.values.clear();
        self.trust.clear();
        self.basis.clear();
        prep.scratch_f64.clear();
        prep.grain_in_mean.clear();
        prep.gradients.clear();
        prep.details.clear();
        prep.growth.clear();
        prep.speeds.clear();

        let mut usable = 0usize;
        for sample in samples {
            if !sample.level.is_finite() {
                continue;
            }

            let raw_level = f64::from(sample.level);
            let floored = raw_level.max(LEVEL_FLOOR);
            prep.scratch_f64.push(raw_level);
            self.values.push(floored);

            let inside = sample.luma_min > low && sample.luma_max < high;
            let cell_usable = inside && sample.level > 0.0;
            if cell_usable {
                self.trust.push(1.0);
                usable += 1;
            } else {
                self.trust.push(0.0);
            }

            let basis_row = CellBasis::from_sample(sample);
            self.basis.push(basis_row);
            prep.grain_in_mean.push(floored / STACK_FRAMES);
            prep.gradients.push(f64::from(sample.gradient));
            prep.details.push(f64::from(sample.detail));
            prep.growth.push(f64::from(sample.lag2) - f64::from(sample.lag1));

            let motion = f64::from(sample.motion);
            let speed = if motion.is_finite() {
                motion / LEAK_SCORE_SPEED
            } else {
                f64::INFINITY
            };
            prep.speeds.push(speed);
        }

        if self.values.is_empty() {
            return PreparedOutcome::Empty;
        }

        if usable < SCENE_MIN_CELLS {
            let level = quantile_in_place(&mut prep.scratch_f64, 0.5);
            return PreparedOutcome::Flat(level as f32);
        }

        populate_leak_features(samples, prep, &mut self.leak);
        populate_calm_weights(&self.values, &self.leak, &self.trust, prep, &mut self.calm);

        let flat_level = weighted_median(&self.values, &self.calm, &self.trust, &mut prep.pairs);
        self.flat_eta = flat_level.ln();
        self.usable = usable;

        prep.scratch_f64.clear();
        prep.scratch_f64.extend_from_slice(&self.values);
        self.start_median = quantile_finite_in_place(&mut prep.scratch_f64, 0.5);
        self.start_eta = self.start_median.ln();

        PreparedOutcome::Ready
    }
}

/// Populates each finite cell's non-negative leak features.
fn populate_leak_features(
    samples: &[CellSample],
    prep: &mut PrepScratch,
    out: &mut Vec<[f64; LEAK_FEATURES]>,
) {
    let grad_per_unit = signal_ratio_quantile(&prep.gradients, &prep.grain_in_mean, &mut prep.scratch_f64);
    let detail_per_unit = signal_ratio_quantile(&prep.details, &prep.grain_in_mean, &mut prep.scratch_f64);

    prep.scratch_f64.clear();
    for &value in &prep.growth {
        if value.is_finite() {
            prep.scratch_f64.push(value);
        }
    }
    let growth_median = if prep.scratch_f64.is_empty() {
        0.0
    } else {
        quantile_finite_in_place(&mut prep.scratch_f64, 0.5)
    };

    out.clear();
    out.reserve(prep.grain_in_mean.len().saturating_sub(out.capacity()));

    let mut index = 0usize;
    for sample in samples {
        if !sample.level.is_finite() {
            continue;
        }

        let grain_mean = prep.grain_in_mean[index];
        let gradient = (prep.gradients[index] - grad_per_unit * grain_mean).max(0.0);
        let detail = (prep.details[index] - detail_per_unit * grain_mean).max(0.0);
        let motion = f64::from(sample.motion).min(MOTION_CAP);
        let excess = prep.growth[index] - growth_median;
        let lag_growth = if excess.is_finite() { excess.max(0.0) } else { 0.0 };

        out.push([gradient, detail, gradient * motion, lag_growth]);
        index += 1;
    }
}

/// Computes the calm quantile of `feature / grain_in_mean` using reusable `scratch`.
fn signal_ratio_quantile(feature: &[f64], grain_in_mean: &[f64], scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    scratch.reserve(feature.len().saturating_sub(scratch.capacity()));
    for (&value, &grain) in feature.iter().zip(grain_in_mean) {
        scratch.push(value / grain);
    }

    quantile_in_place(scratch, CALM_QUANTILE)
}

/// Populates each cell's calm weight into `out`.
fn populate_calm_weights(
    values: &[f64],
    leak: &[[f64; LEAK_FEATURES]],
    trust: &[f64],
    prep: &mut PrepScratch,
    out: &mut Vec<f64>,
) {
    prep.still.clear();
    prep.still
        .reserve(prep.speeds.len().saturating_sub(prep.still.capacity()));
    for &speed in &prep.speeds {
        prep.still.push(1.0 / (1.0 + speed * speed));
    }

    let level = weighted_median(values, &prep.still, trust, &mut prep.pairs);

    prep.scores.clear();
    prep.scores
        .reserve(prep.speeds.len().saturating_sub(prep.scores.capacity()));
    prep.scratch_f64.clear();

    for ((&speed, features), &cell_trust) in prep.speeds.iter().zip(leak).zip(trust) {
        let score = speed * speed + features[LAG_GROWTH] / level;
        prep.scores.push(score);
        if cell_trust > 0.0 && score.is_finite() {
            prep.scratch_f64.push(score);
        }
    }

    let typical = quantile_finite_in_place(&mut prep.scratch_f64, TYPICAL_SCORE_QUANTILE);
    let halving = (HALVING_SPREAD * typical).max(HALVING_FLOOR);
    let inv_halving = 1.0 / halving;

    out.clear();
    out.reserve(prep.scores.len().saturating_sub(out.capacity()));
    for &score in &prep.scores {
        let relative = score * inv_halving;
        out.push(1.0 / (1.0 + relative.powi(HALVING_POWER)));
    }
}

/// One colour group set's fit.
struct GroupFit {
    beta: [f64; MAX_COLUMNS],
    columns: usize,
    gamma: [f64; LEAK_FEATURES],
    /// The weighted mean squared log residual.
    rss: f64,
}

/// Alternately fits the non-negative leak weights and the Huber-weighted colour curve.
fn fit_groups(cells: &SceneCells, groups: ColourGroups, scratch: &mut GroupScratch) -> GroupFit {
    match (groups.luma, groups.saturation, groups.hue) {
        (false, false, false) => fit_groups_const::<false, false, false>(cells, groups, scratch),
        (true, false, false) => fit_groups_const::<true, false, false>(cells, groups, scratch),
        (false, true, false) => fit_groups_const::<false, true, false>(cells, groups, scratch),
        (false, false, true) => fit_groups_const::<false, false, true>(cells, groups, scratch),
        (true, true, false) => fit_groups_const::<true, true, false>(cells, groups, scratch),
        (true, false, true) => fit_groups_const::<true, false, true>(cells, groups, scratch),
        (false, true, true) => fit_groups_const::<false, true, true>(cells, groups, scratch),
        (true, true, true) => fit_groups_const::<true, true, true>(cells, groups, scratch),
    }
}

fn fit_groups_const<const LUMA: bool, const SAT: bool, const HUE: bool>(
    cells: &SceneCells,
    groups: ColourGroups,
    scratch: &mut GroupScratch,
) -> GroupFit {
    let columns = groups.columns();
    let len = cells.values.len();
    scratch.reset(len, cells.start_eta, cells.start_median, &cells.trust);

    let mut gamma = [0.0; LEAK_FEATURES];
    let mut beta = [0.0; MAX_COLUMNS];
    let prior = groups.prior_rows();

    for _ in 0..ITERATIONS {
        gamma = fit_leak(cells, &scratch.grain, &scratch.inv_grain);

        let mut equations = NormalEquations::new(columns);

        for index in 0..len {
            let features = &cells.leak[index];
            let leak = dot4(features, &gamma);
            let grain = scratch.grain[index];
            let floor = CORRECTED_FLOOR * grain;
            let corrected = (cells.values[index] - leak).max(floor);
            let target = fast_ln(corrected);
            scratch.targets[index] = target;

            let weight = scratch.weights[index];
            if weight == 0.0 {
                continue;
            }

            let share = leak * scratch.inv_grain[index];
            let solve_weight = weight / (1.0 + share * share) * cells.calm[index];
            if solve_weight == 0.0 {
                continue;
            }

            ColourGroups::add_basis_row::<LUMA, SAT, HUE>(
                &mut equations,
                &cells.basis[index],
                target,
                solve_weight,
            );
        }

        for pseudo in &prior {
            let target = if pseudo.reads_flat { cells.flat_eta } else { 0.0 };
            equations.add_row(&pseudo.row[..columns], target, pseudo.weight);
        }

        equations.solve_ridge_into(RIDGE, &mut beta);

        if !LUMA && !SAT && !HUE {
            let constant_eta = beta[0];
            let constant_grain = fast_exp(constant_eta);
            let constant_inv = 1.0 / constant_grain;
            for index in 0..len {
                scratch.eta[index] = constant_eta;
                scratch.grain[index] = constant_grain;
                scratch.inv_grain[index] = constant_inv;
                scratch.deviations[index] = (scratch.targets[index] - constant_eta).abs();
            }
        } else {
            for index in 0..len {
                let fitted = ColourGroups::eval_eta_const::<LUMA, SAT, HUE>(&cells.basis[index], &beta);
                let cell_grain = fast_exp(fitted);
                scratch.eta[index] = fitted;
                scratch.grain[index] = cell_grain;
                scratch.inv_grain[index] = 1.0 / cell_grain;
                scratch.deviations[index] = (scratch.targets[index] - fitted).abs();
            }
        }

        scratch.median_buf.clear();
        scratch.median_buf.extend_from_slice(&scratch.deviations);
        let spread = MAD_SCALE * quantile_finite_in_place(&mut scratch.median_buf, 0.5) + SPREAD_FLOOR;
        let inv_threshold = 1.0 / (HUBER * spread);

        for index in 0..len {
            let scaled = scratch.deviations[index] * inv_threshold;
            let huber = if scaled <= 1.0 { 1.0 } else { 1.0 / scaled };
            scratch.weights[index] = cells.trust[index] * huber;
        }
    }

    let mut weighted_sum = 0.0;
    let mut weight_total = 0.0;
    for index in 0..len {
        let weight = scratch.weights[index];
        if weight == 0.0 {
            continue;
        }

        let features = &cells.leak[index];
        let leak = dot4(features, &gamma);
        let grain = scratch.grain[index];
        let floor = CORRECTED_FLOOR * grain;
        let corrected = (cells.values[index] - leak).max(floor);
        let target = fast_ln(corrected);
        let share = leak * scratch.inv_grain[index];
        let score_weight = weight / (1.0 + share * share) * cells.calm[index];
        let residual = target - scratch.eta[index];

        weighted_sum += score_weight * residual * residual;
        weight_total += score_weight;
    }

    GroupFit {
        beta,
        columns,
        gamma,
        rss: weighted_sum / weight_total,
    }
}

/// The leak weights, a non-negative least squares fit of each level's excess over the grain.
///
/// Rows are divided by the grain, so every cell counts by its relative excess.
fn fit_leak(cells: &SceneCells, grain: &[f64], inv_grain: &[f64]) -> [f64; LEAK_FEATURES] {
    let mut equations = NormalEquations::new(LEAK_FEATURES);

    for index in 0..cells.values.len() {
        let trust = cells.trust[index];
        if trust == 0.0 {
            continue;
        }

        let features = &cells.leak[index];
        let scale = inv_grain[index];
        let row = [
            features[0] * scale,
            features[1] * scale,
            features[2] * scale,
            features[3] * scale,
        ];
        let excess = (cells.values[index] - grain[index]) * scale;
        equations.add_row_4(&row, excess, trust);
    }

    let mut solution = [0.0; MAX_COLUMNS];
    equations.solve_nonnegative_into(&mut solution);

    [solution[0], solution[1], solution[2], solution[3]]
}
