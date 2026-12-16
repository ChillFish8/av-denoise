use std::sync::{Arc, Condvar, Mutex, OnceLock};

#[cfg(target_arch = "x86_64")]
use super::fit_accum::has_avx2_fma;
use super::fit_accum::{PrepStats, finalize_prep, run_fit_groups};
use super::fit_math::{
    f32_total_key,
    luma_hat,
    luma_hat_pair_f32,
    quantile_u32_in_place,
    sat_hat_pair,
    weighted_median_keys,
};
use super::nnls::MAX_EQUATION_COLUMNS;

/// The fewest usable cells a window needs for a colour fit, below which its level is flat.
pub(crate) const SCENE_MIN_CELLS: usize = 2048;

/// Maximum standard deviation ratio a colour curve may predict above the scene's flat sigma.
const MAX_CURVE_SIGMA_RATIO: f64 = 3.0;

/// Maximum level ratio a colour curve may predict above the scene's flat level.
const MAX_CURVE_LEVEL_RATIO: f64 = MAX_CURVE_SIGMA_RATIO * MAX_CURVE_SIGMA_RATIO;

/// Absolute ceiling on predicted grain standard deviation, in 8-bit codes.
pub(crate) const MAX_SIGMA_CODES: f32 = 48.0;

/// Absolute ceiling on predicted grain level, in 8-bit codes squared.
pub(crate) const MAX_LEVEL: f32 = MAX_SIGMA_CODES * MAX_SIGMA_CODES;

/// The luma knots of the hat functions, in 8-bit codes.
pub(super) const LUMA_KNOTS: [f64; 5] = [0.0, 64.0, 128.0, 192.0, 255.0];

/// The design columns of the largest colour group set, 5 luma hats, 2 saturation and 2 hue terms.
const MAX_COLUMNS: usize = MAX_EQUATION_COLUMNS;

/// The frames of a cell stack, whose temporal mean keeps one part in this many of the grain.
pub(super) const STACK_FRAMES: f64 = 5.0;

/// The quantile of feature per unit of grain that reads as grain alone, the calmest cells' ratio.
const CALM_QUANTILE: f64 = 0.1;

/// The speed, in pixels per frame, past which motion no longer scales the gradient leak.
const MOTION_CAP: f64 = 4.0;

/// The leak features, gradient, detail, gradient times motion and lag growth.
pub(super) const LEAK_FEATURES: usize = 4;

/// The rounds of the Huber-weighted colour curve fit.
pub(super) const ITERATIONS: usize = 6;

/// The rounds of initial Huber-weighted leak estimation against the flat baseline.
pub(super) const LEAK_IRLS_ROUNDS: usize = 3;

/// The rounds of luma-anchored Huber-weighted leak refinement.
pub(super) const LUMA_REFINE_ROUNDS: usize = 2;

/// Multiplier above the scene's median lag ratio before excess lag-2 variance counts as temporal drift.
pub(super) const LAG_GROWTH_DEADZONE: f32 = 1.20;

/// The minimum pseudo-cells the colour fit's prior holds at each luma knot.
pub(super) const PRIOR_CELLS: f64 = 75.0;

/// The minimum pseudo-cells the colour fit's prior holds across all chroma anchors.
const PRIOR_CHROMA_CELLS: f64 = 50.0;

/// Share of usable cells assigned to each luma knot prior.
pub(super) const PRIOR_LUMA_FRACTION: f64 = 0.002;

/// Share of usable cells assigned across all chroma anchor priors.
const PRIOR_CHROMA_FRACTION: f64 = 0.01;

/// The fully saturated hues of the prior's pseudo-cells, as cosine and sine.
const ANCHOR_HUES: [(f64, f64); 4] = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)];

/// The speed, in pixels per frame, that adds 1 to a cell's leak score.
const LEAK_SCORE_SPEED: f64 = 2.0;

/// The ridge added to the colour fit's gram diagonal.
pub(super) const RIDGE: f64 = 1.0e-3;

/// The Huber threshold, in robust spreads.
pub(super) const HUBER: f64 = 1.5;

/// The median absolute deviation's scale to a Gaussian standard deviation.
pub(super) const MAD_SCALE: f64 = 1.4826;

/// Added to the robust spread so a perfect fit keeps finite weights.
pub(super) const SPREAD_FLOOR: f64 = 1.0e-6;

/// The share of the predicted grain a leak-corrected level never drops below.
pub(super) const CORRECTED_FLOOR: f64 = 0.25;

/// The smallest level the fit takes the log of.
pub(super) const LEVEL_FLOOR: f64 = 1.0e-6;

/// Minimum variance scale for leak-scaled texture flatness.
pub(super) const CALM_SCALE_FLOOR: f32 = 0.25;

/// The flat-calm cell weight that counts as one independent reading for BIC model selection.
const EFFECTIVE_CELL_GROUP: f64 = 64.0;

/// The smallest effective cell count the BIC uses.
const MIN_COUNT: f64 = 10.0;

/// Added to the residual score before its log in the BIC.
const RSS_FLOOR: f64 = 1.0e-9;

/// The Cb and Cr code of a neutral grey.
const CHROMA_CENTRE: f32 = 128.0;

/// The Cb and Cr distance from grey that reads as full saturation.
pub(super) const CHROMA_RANGE: f32 = 112.0;

/// Saturation below which a cell counts as neutral for chroma covariate balance.
const CHROMA_NEUTRAL_SAT: f32 = 0.1;

/// Saturation at or above which a cell counts as saturated for chroma covariate balance.
const CHROMA_SAT_THRESHOLD: f32 = 0.2;

/// Minimum ratio of saturated to neutral mean solve weight required to allow chroma terms.
const CHROMA_BALANCE_RATIO: f64 = 0.5;

/// Background workers for the seven non-constant colour group subsets.
const WORKER_COUNT: usize = ColourGroups::SUBSETS.len() - 1;

/// Number of workers participating in parallel quantile preparation.
const PREP_WORKERS: usize = 3;

/// One cell's grain reading and colour, in 8-bit codes or codes squared.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellSample {
    /// The grain level, NaN when the cell has too few looks.
    pub level: f32,
    /// The mean squared gradient of the centre frame.
    pub gradient: f32,
    /// The mean squared high-pass of the centre frame.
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
pub(super) struct PriorRow {
    /// The design row of the pseudo-cell's colour.
    pub(super) row: [f64; MAX_COLUMNS],
    /// Whether it reads the flat level, or else 0.
    pub(super) reads_flat: bool,
    /// The cells it counts as.
    pub(super) weight: f64,
}

/// The colour groups a scene fit keeps.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ColourGroups {
    /// Five luma hat functions instead of one constant.
    pub luma: bool,
    /// Piecewise-linear saturation hats at knots 0.5 and 1.0.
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
            let (mid, high) = sat_hat_pair(colour.saturation);
            row[columns] = mid;
            row[columns + 1] = high;
            columns += 2;
        }

        if self.hue {
            row[columns] = colour.hue_cos;
            row[columns + 1] = colour.hue_sin;
            columns += 2;
        }

        columns
    }

    fn luma_columns(self) -> usize {
        if self.luma { LUMA_KNOTS.len() } else { 1 }
    }

    /// The prior's pseudo-cells scaled to `usable_cells`.
    ///
    /// Grey pseudo-cells at each luma knot pull towards the flat level, and mid- and
    /// full-saturation anchor pseudo-cells pull unsupported chroma terms towards zero.
    fn prior_rows(self, usable_cells: f64) -> Vec<PriorRow> {
        let prior_luma = PRIOR_CELLS.max(PRIOR_LUMA_FRACTION * usable_cells);
        let prior_chroma = PRIOR_CHROMA_CELLS.max(PRIOR_CHROMA_FRACTION * usable_cells);
        let mut rows = Vec::with_capacity(LUMA_KNOTS.len() + ANCHOR_HUES.len() * 2);

        if self.luma {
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
                    weight: prior_luma,
                };
                rows.push(pseudo);
            }
        } else {
            let mut row = [0.0; MAX_COLUMNS];
            row[0] = 1.0;
            let pseudo = PriorRow {
                row,
                reads_flat: true,
                weight: prior_luma,
            };
            rows.push(pseudo);
        }

        if !self.saturation && !self.hue {
            return rows;
        }

        let luma_columns = self.luma_columns();
        let anchor_weight = prior_chroma / (ANCHOR_HUES.len() * 2) as f64;
        for saturation in [0.5, 1.0] {
            for (cos_unit, sin_unit) in ANCHOR_HUES {
                let anchor = Colour {
                    luma: 0.0,
                    saturation,
                    hue_cos: saturation * cos_unit,
                    hue_sin: saturation * sin_unit,
                };
                let mut row = [0.0; MAX_COLUMNS];
                self.design_row(&anchor, &mut row);
                row[..luma_columns].fill(0.0);

                let pseudo = PriorRow {
                    row,
                    reads_flat: false,
                    weight: anchor_weight,
                };
                rows.push(pseudo);
            }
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
    /// Upper bound on predicted level, or `None` when uncapped.
    pub(crate) max_level: Option<f32>,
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
            max_level: None,
        }
    }

    pub(crate) fn flat(level: f32) -> Self {
        Self {
            groups: ColourGroups::default(),
            beta: Vec::new(),
            gamma: [0.0; LEAK_FEATURES],
            flat_level: Some(level),
            max_level: None,
        }
    }

    /// The grain level of a cell of this colour with no leak, in 8-bit codes squared.
    pub fn predict(&self, luma: f32, saturation: f32, hue_cos: f32, hue_sin: f32) -> f32 {
        if let Some(level) = self.flat_level {
            return level;
        }

        let (mut eta, mut column) = if self.groups.luma {
            let (seg, w0, w1) = luma_hat_pair_f32(luma);
            let seg = usize::from(seg);
            let luma_eta =
                f64::from(w0) * f64::from(self.beta[seg]) + f64::from(w1) * f64::from(self.beta[seg + 1]);
            (luma_eta, LUMA_KNOTS.len())
        } else {
            (f64::from(self.beta[0]), 1)
        };

        if self.groups.saturation {
            let (mid, high) = sat_hat_pair(f64::from(saturation));
            eta += mid * f64::from(self.beta[column]) + high * f64::from(self.beta[column + 1]);
            column += 2;
        }

        if self.groups.hue {
            eta += f64::from(hue_cos) * f64::from(self.beta[column])
                + f64::from(hue_sin) * f64::from(self.beta[column + 1]);
        }

        let mut level = eta.exp() as f32;
        if let Some(cap) = self.max_level {
            level = level.min(cap);
        }

        level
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

/// Reusable per-worker scratch buffers for fitting one colour group subset.
#[derive(Default)]
pub(super) struct GroupScratch {
    pub(super) eta: Vec<f32>,
    pub(super) grain: Vec<f32>,
    pub(super) inv_grain: Vec<f32>,
    pub(super) targets: Vec<f32>,
    pub(super) solve_weights: Vec<f32>,
    pub(super) weights: Vec<f32>,
    pub(super) deviations: Vec<f32>,
    pub(super) median_buf: Vec<u32>,
    pub(super) pairs: Vec<(u32, f32)>,
}

impl GroupScratch {
    pub(super) fn prepare(&mut self, len: usize, usable: usize) {
        self.eta.resize(usable, 0.0);
        self.grain.resize(len, 0.0);
        self.inv_grain.resize(usable, 0.0);
        self.targets.resize(len, 0.0);
        self.solve_weights.resize(usable, 0.0);
        self.weights.resize(usable, 0.0);
        self.deviations.resize(usable, 0.0);
        self.median_buf.resize(len, 0);
    }
}

/// Reusable scratch buffers for preparing [SceneCells] without per-frame allocations.
#[derive(Default)]
struct PrepScratch {
    seg_indices: [Vec<u32>; 4],
    untrusted_indices: Vec<u32>,
    scores: Vec<f32>,
    scratch_u32: Vec<u32>,
    pairs: Vec<(u32, f32)>,
}

/// Coordinator-owned reusable buffers, serialized across concurrent callers.
struct CoordinatorState {
    prep: PrepScratch,
    cells: Option<SceneCells>,
    main_scratch: GroupScratch,
}

/// Phase executed by persistent worker threads on each generation.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DispatchJob {
    PrepQuantiles,
    FitGroups,
}

/// Shared job state between the coordinator and the seven persistent worker threads.
struct DispatchState {
    generation: u64,
    job: DispatchJob,
    cells: Option<Arc<SceneCells>>,
    remaining: usize,
    prep_detail: f32,
    prep_lag_ratio: f32,
    prep_level: f32,
    prep_start_median: f64,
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
            job: DispatchJob::FitGroups,
            cells: None,
            remaining: 0,
            prep_detail: 0.0,
            prep_lag_ratio: 1.0,
            prep_level: 0.0,
            prep_start_median: 0.0,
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
        let ingested = cells.ingest_samples(samples, limits, &mut coordinator.prep);

        let PreparedOutcome::Ready = ingested else {
            coordinator.cells = Some(cells);
            return match ingested {
                PreparedOutcome::Empty => SceneFit::flat(0.0),
                PreparedOutcome::Flat(level) => SceneFit::flat(level.min(MAX_LEVEL)),
                PreparedOutcome::Ready => unreachable!(),
            };
        };

        let prep_arc = Arc::new(cells);
        {
            let mut state = self.dispatch.state.lock().expect("scene fit dispatch poisoned");
            state.job = DispatchJob::PrepQuantiles;
            state.cells = Some(Arc::clone(&prep_arc));
            state.remaining = PREP_WORKERS;
            state.generation += 1;
            self.dispatch.work_ready.notify_all();
        }

        let grad_per_unit = ratio_quantile(
            &prep_arc.gradients,
            &prep_arc.grain_in_mean,
            CALM_QUANTILE,
            &mut coordinator.prep.scratch_u32,
        );

        let (detail_per_unit, lag_ratio, level, start_median) = {
            let mut state = self.dispatch.state.lock().expect("scene fit dispatch poisoned");
            while state.remaining > 0 {
                state = self
                    .dispatch
                    .all_done
                    .wait(state)
                    .expect("scene fit dispatch poisoned");
            }
            state.cells = None;
            (
                state.prep_detail,
                state.prep_lag_ratio,
                state.prep_level,
                state.prep_start_median,
            )
        };

        let mut cells = Arc::try_unwrap(prep_arc)
            .ok()
            .expect("all scene fit prep workers dropped their cells reference");
        let stats = PrepStats {
            grad_per_unit,
            detail_per_unit,
            lag_ratio,
            level,
            start_median,
        };
        let coordinator_ref = &mut *coordinator;
        let prep = &mut coordinator_ref.prep;
        finalize_prep(
            &mut cells,
            stats,
            &mut prep.scores,
            &mut prep.scratch_u32,
            &mut prep.pairs,
            &mut coordinator_ref.main_scratch,
        );

        let count = (cells.total_base_weight / EFFECTIVE_CELL_GROUP).max(MIN_COUNT);
        let usable = cells.usable;
        let corrected_flat_level = cells.corrected_flat_level;
        let balance = chroma_balance(&cells);
        let allow_chroma = balance.allow_chroma;
        let cells_arc = Arc::new(cells);

        {
            let mut state = self.dispatch.state.lock().expect("scene fit dispatch poisoned");
            state.job = DispatchJob::FitGroups;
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
            if !allow_chroma && (groups.saturation || groups.hue) {
                continue;
            }

            let parameters = groups.columns() as f64;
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

        let base_level = corrected_flat_level.max(0.01);
        let capped_ratio = (base_level * MAX_CURVE_LEVEL_RATIO) as f32;
        let max_level = capped_ratio.min(MAX_LEVEL);

        tracing::debug!(
            usable,
            level,
            corrected_flat_level,
            sat_mean = balance.sat_mean,
            neutral_mean = balance.neutral_mean,
            allow_chroma,
            ?groups,
            ?beta,
            ?gamma,
            "scene fit complete"
        );

        SceneFit {
            groups,
            beta,
            gamma,
            flat_level: None,
            max_level: Some(max_level),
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
        let (job, cells) = {
            let mut state = dispatch.state.lock().expect("scene fit dispatch poisoned");
            while state.generation == seen_generation {
                state = dispatch
                    .work_ready
                    .wait(state)
                    .expect("scene fit dispatch poisoned");
            }

            seen_generation = state.generation;
            let job = state.job;
            if job == DispatchJob::PrepQuantiles && worker_index >= PREP_WORKERS {
                continue;
            }

            let cells_ref = state.cells.as_ref().expect("cells present for generation");
            (job, Arc::clone(cells_ref))
        };

        match job {
            DispatchJob::PrepQuantiles => match worker_index {
                0 => {
                    let detail = ratio_quantile(
                        &cells.details,
                        &cells.grain_in_mean,
                        CALM_QUANTILE,
                        &mut scratch.median_buf,
                    );
                    drop(cells);
                    let mut state = dispatch.state.lock().expect("scene fit dispatch poisoned");
                    state.prep_detail = detail;
                    state.remaining -= 1;
                    if state.remaining == 0 {
                        dispatch.all_done.notify_one();
                    }
                },
                1 => {
                    let lag_ratio = lag_ratio_median(
                        &cells.lag1[..cells.usable],
                        &cells.lag2[..cells.usable],
                        &mut scratch.median_buf,
                    );
                    drop(cells);
                    let mut state = dispatch.state.lock().expect("scene fit dispatch poisoned");
                    state.prep_lag_ratio = lag_ratio;
                    state.remaining -= 1;
                    if state.remaining == 0 {
                        dispatch.all_done.notify_one();
                    }
                },
                2 => {
                    let (level, start_median) = compute_level_and_start_median(
                        &cells.values,
                        &cells.speeds,
                        cells.usable,
                        &mut scratch,
                    );
                    drop(cells);
                    let mut state = dispatch.state.lock().expect("scene fit dispatch poisoned");
                    state.prep_level = level;
                    state.prep_start_median = start_median;
                    state.remaining -= 1;
                    if state.remaining == 0 {
                        dispatch.all_done.notify_one();
                    }
                },
                _ => unreachable!(),
            },
            DispatchJob::FitGroups => {
                let fitted = fit_groups(&cells, groups, &mut scratch);
                drop(cells);

                let mut state = dispatch.state.lock().expect("scene fit dispatch poisoned");
                state.results[worker_index] = Some(fitted);
                state.remaining -= 1;
                if state.remaining == 0 {
                    dispatch.all_done.notify_one();
                }
            },
        }
    }
}

/// Outcome of preparing [SceneCells] from raw window samples.
enum PreparedOutcome {
    Empty,
    Flat(f32),
    Ready,
}

/// The finite cells of a window in compacted SoA layout, usable cells bucketed by luma segment.
#[derive(Default)]
pub(super) struct SceneCells {
    /// Each level, floored so its log is finite.
    pub(super) values: Vec<f32>,
    /// Contiguous segment boundaries within `0..usable`, where `seg_offsets[4] == usable`.
    pub(super) seg_offsets: [usize; 5],
    pub(super) luma_w0: Vec<f32>,
    pub(super) luma_w1: Vec<f32>,
    pub(super) sat: Vec<f32>,
    pub(super) hue_cos: Vec<f32>,
    pub(super) hue_sin: Vec<f32>,
    pub(super) grain_in_mean: Vec<f32>,
    pub(super) gradients: Vec<f32>,
    pub(super) details: Vec<f32>,
    pub(super) lag1: Vec<f32>,
    pub(super) lag2: Vec<f32>,
    pub(super) motion_capped: Vec<f32>,
    pub(super) speeds: Vec<f32>,
    pub(super) leak0: Vec<f32>,
    pub(super) leak1: Vec<f32>,
    pub(super) leak2: Vec<f32>,
    pub(super) leak3: Vec<f32>,
    /// Number of usable cells stored at indices `0..usable`.
    pub(super) usable: usize,
    /// Calm weights for usable cells `0..usable`.
    pub(super) calm: Vec<f32>,
    /// The log level of the leak-corrected flat-calm cells, which unsupported colours predict.
    pub(super) flat_eta: f64,
    /// Leak-corrected median grain level of calm usable cells.
    pub(super) corrected_flat_level: f64,
    /// Total base weight across usable cells after calm and leak down-weighting.
    pub(super) total_base_weight: f64,
    /// Shared robust spread of log targets around `flat_eta` for BIC Huber loss.
    pub(super) base_spread: f64,
    /// Frozen robust leak weights shared across all colour group subsets.
    pub(super) gamma_0: [f64; LEAK_FEATURES],
    /// Frozen leak-corrected log targets for usable cells `0..usable`.
    pub(super) targets_0: Vec<f32>,
    /// Frozen base solve weights for usable cells `0..usable`.
    pub(super) solve_weights_0: Vec<f32>,
}

impl SceneCells {
    fn resize_cell_arrays(&mut self, len: usize) {
        self.values.resize(len, 0.0);
        self.luma_w0.resize(len, 0.0);
        self.luma_w1.resize(len, 0.0);
        self.sat.resize(len, 0.0);
        self.hue_cos.resize(len, 0.0);
        self.hue_sin.resize(len, 0.0);
        self.grain_in_mean.resize(len, 0.0);
        self.gradients.resize(len, 0.0);
        self.details.resize(len, 0.0);
        self.lag1.resize(len, 0.0);
        self.lag2.resize(len, 0.0);
        self.motion_capped.resize(len, 0.0);
        self.speeds.resize(len, 0.0);
    }

    #[inline(always)]
    fn write_sample(&mut self, dst: usize, sample: &CellSample) {
        let floored = sample.level.max(LEVEL_FLOOR as f32);
        self.values[dst] = floored;

        let (_, w0, w1) = luma_hat_pair_f32(sample.luma);
        self.luma_w0[dst] = w0;
        self.luma_w1[dst] = w1;
        self.sat[dst] = sample.saturation;
        self.hue_cos[dst] = sample.hue_cos;
        self.hue_sin[dst] = sample.hue_sin;

        self.grain_in_mean[dst] = floored * (1.0 / STACK_FRAMES as f32);
        self.gradients[dst] = sample.gradient;
        self.details[dst] = sample.detail;
        self.lag1[dst] = sample.lag1;
        self.lag2[dst] = sample.lag2;

        let motion = sample.motion;
        self.motion_capped[dst] = motion.min(MOTION_CAP as f32);
        self.speeds[dst] = if motion.is_finite() {
            motion * (1.0 / LEAK_SCORE_SPEED as f32)
        } else {
            f32::INFINITY
        };
    }

    /// Ingests finite `samples` into compacted segment-bucketed SoA arrays.
    fn ingest_samples(
        &mut self,
        samples: &[CellSample],
        limits: (f32, f32),
        prep: &mut PrepScratch,
    ) -> PreparedOutcome {
        let (low, high) = limits;
        for bucket in &mut prep.seg_indices {
            bucket.clear();
        }
        prep.untrusted_indices.clear();

        for (index, sample) in samples.iter().enumerate() {
            if !sample.level.is_finite() {
                continue;
            }

            let inside = sample.luma_min > low && sample.luma_max < high;
            if inside && sample.level > 0.0 {
                let seg = if sample.luma <= 0.0 {
                    0
                } else if sample.luma >= 255.0 {
                    3
                } else {
                    ((sample.luma * (1.0 / 64.0)) as usize).min(3)
                };
                prep.seg_indices[seg].push(index as u32);
            } else {
                prep.untrusted_indices.push(index as u32);
            }
        }

        let c0 = prep.seg_indices[0].len();
        let c1 = prep.seg_indices[1].len();
        let c2 = prep.seg_indices[2].len();
        let c3 = prep.seg_indices[3].len();
        let usable = c0 + c1 + c2 + c3;
        let total = usable + prep.untrusted_indices.len();
        if total == 0 {
            return PreparedOutcome::Empty;
        }

        if usable < SCENE_MIN_CELLS {
            prep.scratch_u32.clear();
            for sample in samples {
                if sample.level.is_finite() {
                    prep.scratch_u32.push(f32_total_key(sample.level));
                }
            }

            let level = quantile_u32_in_place(&mut prep.scratch_u32, 0.5);
            return PreparedOutcome::Flat(level as f32);
        }

        self.usable = usable;
        self.seg_offsets = [0, c0, c0 + c1, c0 + c1 + c2, usable];
        self.resize_cell_arrays(total);

        let mut dst = 0usize;
        for bucket in &prep.seg_indices {
            for &raw_index in bucket {
                let sample_index = raw_index as usize;
                self.write_sample(dst, &samples[sample_index]);
                dst += 1;
            }
        }

        for (offset, &raw_index) in prep.untrusted_indices.iter().enumerate() {
            let sample_index = raw_index as usize;
            self.write_sample(usable + offset, &samples[sample_index]);
        }

        PreparedOutcome::Ready
    }
}

/// One colour group set's fit.
pub(super) struct GroupFit {
    pub(super) beta: [f64; MAX_COLUMNS],
    pub(super) columns: usize,
    pub(super) gamma: [f64; LEAK_FEATURES],
    /// The weighted mean Huber log residual.
    pub(super) rss: f64,
}

struct ChromaBalance {
    allow_chroma: bool,
    sat_mean: f64,
    neutral_mean: f64,
}

fn chroma_balance(cells: &SceneCells) -> ChromaBalance {
    let mut neutral_weight_sum = 0.0f64;
    let mut neutral_count = 0usize;
    let mut sat_weight_sum = 0.0f64;
    let mut sat_count = 0usize;

    for i in 0..cells.usable {
        let saturation = cells.sat[i];
        let weight = f64::from(cells.solve_weights_0[i]);

        if saturation < CHROMA_NEUTRAL_SAT {
            neutral_weight_sum += weight;
            neutral_count += 1;
        } else if saturation >= CHROMA_SAT_THRESHOLD {
            sat_weight_sum += weight;
            sat_count += 1;
        }
    }

    let sat_mean = if sat_count > 0 {
        sat_weight_sum / sat_count as f64
    } else {
        0.0
    };
    let neutral_mean = if neutral_count > 0 {
        neutral_weight_sum / neutral_count as f64
    } else {
        0.0
    };

    let allow_chroma = if sat_count == 0 {
        false
    } else if neutral_count == 0 {
        true
    } else {
        sat_mean >= CHROMA_BALANCE_RATIO * neutral_mean
    };

    ChromaBalance {
        allow_chroma,
        sat_mean,
        neutral_mean,
    }
}

/// Fits the Huber-weighted colour curve over frozen leak-corrected targets.
fn fit_groups(cells: &SceneCells, groups: ColourGroups, scratch: &mut GroupScratch) -> GroupFit {
    let columns = groups.columns();
    let prior = groups.prior_rows(cells.usable as f64);

    match (groups.luma, groups.saturation, groups.hue) {
        (false, false, false) => run_fit_groups::<false, false, false>(cells, columns, &prior, scratch),
        (true, false, false) => run_fit_groups::<true, false, false>(cells, columns, &prior, scratch),
        (false, true, false) => run_fit_groups::<false, true, false>(cells, columns, &prior, scratch),
        (false, false, true) => run_fit_groups::<false, false, true>(cells, columns, &prior, scratch),
        (true, true, false) => run_fit_groups::<true, true, false>(cells, columns, &prior, scratch),
        (true, false, true) => run_fit_groups::<true, false, true>(cells, columns, &prior, scratch),
        (false, true, true) => run_fit_groups::<false, true, true>(cells, columns, &prior, scratch),
        (true, true, true) => run_fit_groups::<true, true, true>(cells, columns, &prior, scratch),
    }
}

/// Computes the `quantile` of `feature[i] / grain[i]` using reusable `keys` scratch.
fn ratio_quantile(feature: &[f32], grain: &[f32], quantile: f64, keys: &mut Vec<u32>) -> f32 {
    keys.resize(feature.len(), 0);

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support on this CPU.
        unsafe { fill_ratio_keys_avx2(feature, grain, keys) };
        return quantile_u32_in_place(keys, quantile) as f32;
    }

    for i in 0..feature.len() {
        keys[i] = f32_total_key(feature[i] / grain[i]);
    }
    quantile_u32_in_place(keys, quantile) as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn fill_ratio_keys_avx2(feature: &[f32], grain: &[f32], out: &mut [u32]) {
    let len = feature.len();
    let f_s = &feature[..len];
    let g_s = &grain[..len];
    let o_s = &mut out[..len];

    for i in 0..len {
        o_s[i] = f32_total_key(f_s[i] / g_s[i]);
    }
}

/// Computes the median of `lag2[i] / lag1[i]` over finite usable cells with positive `lag1`, clamped to `1.0..=2.0`.
fn lag_ratio_median(lag1: &[f32], lag2: &[f32], keys: &mut Vec<u32>) -> f32 {
    let min_lag1 = LEVEL_FLOOR as f32;
    keys.clear();
    keys.reserve(lag1.len().saturating_sub(keys.capacity()));
    for (&first, &second) in lag1.iter().zip(lag2.iter()) {
        if first.is_finite() && second.is_finite() && first > min_lag1 {
            let ratio = second / first;
            if ratio.is_finite() {
                keys.push(f32_total_key(ratio));
            }
        }
    }

    if keys.is_empty() {
        1.0
    } else {
        let median = quantile_u32_in_place(keys, 0.5) as f32;
        median.clamp(1.0, 2.0)
    }
}

/// Computes the still-weighted median level and overall starting median in one worker pass.
fn compute_level_and_start_median(
    values: &[f32],
    speeds: &[f32],
    usable: usize,
    scratch: &mut GroupScratch,
) -> (f32, f64) {
    scratch.median_buf.resize(values.len(), 0);
    scratch.weights.resize(usable, 0.0);

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support on this CPU.
        unsafe {
            fill_value_keys_and_still_avx2(
                values,
                speeds,
                usable,
                &mut scratch.median_buf,
                &mut scratch.weights,
            );
        }
    } else {
        fill_value_keys_and_still_scalar(
            values,
            speeds,
            usable,
            &mut scratch.median_buf,
            &mut scratch.weights,
        );
    }

    #[cfg(not(target_arch = "x86_64"))]
    fill_value_keys_and_still_scalar(
        values,
        speeds,
        usable,
        &mut scratch.median_buf,
        &mut scratch.weights,
    );

    let level = weighted_median_keys(
        &scratch.median_buf[..usable],
        &scratch.weights[..usable],
        &mut scratch.pairs,
    ) as f32;
    let start_median = quantile_u32_in_place(&mut scratch.median_buf, 0.5);

    (level, start_median)
}

fn fill_value_keys_and_still_scalar(
    values: &[f32],
    speeds: &[f32],
    usable: usize,
    keys_out: &mut [u32],
    still_out: &mut [f32],
) {
    for i in 0..values.len() {
        keys_out[i] = f32_total_key(values[i]);
    }
    for i in 0..usable {
        let speed = speeds[i];
        still_out[i] = 1.0 / (1.0 + speed * speed);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn fill_value_keys_and_still_avx2(
    values: &[f32],
    speeds: &[f32],
    usable: usize,
    keys_out: &mut [u32],
    still_out: &mut [f32],
) {
    fill_value_keys_and_still_scalar(values, speeds, usable, keys_out, still_out);
}
