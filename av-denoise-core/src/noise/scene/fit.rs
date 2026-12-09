use super::nnls::NormalEquations;

/// The fewest usable cells a window needs for a colour fit, below which its level is flat.
pub(crate) const SCENE_MIN_CELLS: usize = 2048;

/// The luma knots of the hat functions, in 8-bit codes.
pub(super) const LUMA_KNOTS: [f64; 5] = [0.0, 64.0, 128.0, 192.0, 255.0];

/// The design columns of the largest colour group set, 5 luma hats, 2 saturation and 2 hue terms.
const MAX_COLUMNS: usize = 9;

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
        let distance = blue.hypot(red);
        let saturation = (distance / CHROMA_RANGE).clamp(0.0, 1.0);
        let hue = red.atan2(blue);

        self.saturation = saturation;
        self.hue_cos = saturation * hue.cos();
        self.hue_sin = saturation * hue.sin();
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

/// The hat function of luma knot `index` at `luma`, 1 at its knot and 0 at its neighbours.
fn luma_hat(luma: f64, index: usize) -> f64 {
    let knot = LUMA_KNOTS[index];
    let left = match index {
        0 => knot - 1.0,
        _ => LUMA_KNOTS[index - 1],
    };
    let right = LUMA_KNOTS.get(index + 1).copied().unwrap_or(knot + 1.0);

    let rising = (luma - left) / (knot - left);
    let falling = (right - luma) / (right - knot);

    rising.min(falling).clamp(0.0, 1.0)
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
    let finite: Vec<&CellSample> = samples.iter().filter(|sample| sample.level.is_finite()).collect();
    if finite.is_empty() {
        return SceneFit::flat(0.0);
    }

    let Some(cells) = SceneCells::new(&finite, limits) else {
        let levels: Vec<f64> = finite.iter().map(|sample| f64::from(sample.level)).collect();
        let level = median(&levels);
        return SceneFit::flat(level as f32);
    };

    let usable = cells.usable as f64;
    let count = (usable / CELL_CORRELATION).max(MIN_COUNT);
    let fits = fit_every_subset(&cells);
    let mut best: Option<(f64, ColourGroups, GroupFit)> = None;

    for (groups, fitted) in ColourGroups::SUBSETS.into_iter().zip(fits) {
        let parameters = (groups.columns() + LEAK_FEATURES) as f64;
        let score = fitted.rss + RSS_FLOOR;
        let bic = count * score.ln() + parameters * count.ln();

        let better = best.as_ref().is_none_or(|(best_bic, ..)| bic < *best_bic);
        if better {
            best = Some((bic, groups, fitted));
        }
    }

    let (_, groups, fitted) = best.expect("at least one group set is fitted");
    let beta = fitted.beta.iter().map(|weight| *weight as f32).collect();
    let gamma = fitted.gamma.map(|weight| weight as f32);

    SceneFit {
        groups,
        beta,
        gamma,
        flat_level: None,
    }
}

/// The fit of every colour group set, in [ColourGroups::SUBSETS] order, one thread per set.
fn fit_every_subset(cells: &SceneCells) -> Vec<GroupFit> {
    std::thread::scope(|scope| {
        let handles: Vec<_> = ColourGroups::SUBSETS
            .into_iter()
            .map(|groups| scope.spawn(move || fit_groups(cells, groups)))
            .collect();

        handles
            .into_iter()
            .map(|handle| handle.join().expect("a group set fit panicked"))
            .collect()
    })
}

/// The finite cells of a window, prepared for the fit.
struct SceneCells {
    /// Each level, floored so its log is finite.
    values: Vec<f64>,
    colours: Vec<Colour>,
    leak: Vec<[f64; LEAK_FEATURES]>,
    /// 1 for a usable cell, 0 for one that touches the clip limits or reads 0.
    trust: Vec<f64>,
    usable: usize,
    /// Each cell's calm weight, 1 for the calmest and near 0 for a leaking one.
    calm: Vec<f64>,
    /// The log level of the calm cells, which colours without calm support predict.
    flat_eta: f64,
}

impl SceneCells {
    /// The prepared cells, `None` when fewer than [SCENE_MIN_CELLS] are usable.
    fn new(samples: &[&CellSample], limits: (f32, f32)) -> Option<Self> {
        let (low, high) = limits;
        let values: Vec<f64> = samples
            .iter()
            .map(|sample| f64::from(sample.level).max(LEVEL_FLOOR))
            .collect();
        let colours = samples
            .iter()
            .map(|sample| Colour::new(sample.luma, sample.saturation, sample.hue_cos, sample.hue_sin))
            .collect();
        let trust: Vec<f64> = samples
            .iter()
            .map(|sample| {
                let inside = sample.luma_min > low && sample.luma_max < high;
                let usable = inside && sample.level > 0.0;
                if usable { 1.0 } else { 0.0 }
            })
            .collect();
        let usable = trust.iter().filter(|value| **value > 0.0).count();
        if usable < SCENE_MIN_CELLS {
            return None;
        }

        let leak = leak_features(samples);
        let motions: Vec<f64> = samples.iter().map(|sample| f64::from(sample.motion)).collect();
        let calm = calm_weights(&values, &motions, &leak, &trust);
        let flat_level = weighted_median(&values, &calm, &trust);
        let flat_eta = flat_level.ln();

        let cells = Self {
            values,
            colours,
            leak,
            trust,
            usable,
            calm,
            flat_eta,
        };

        Some(cells)
    }
}

/// Each cell's non-negative leak features.
///
/// A shift of `delta` leaks about `delta² * |gradient|²`, so gradient energy leads. Lag growth
/// beyond the window's median reads as content changing over the stack.
fn leak_features(samples: &[&CellSample]) -> Vec<[f64; LEAK_FEATURES]> {
    let grain_in_mean: Vec<f64> = samples
        .iter()
        .map(|sample| f64::from(sample.level).max(LEVEL_FLOOR) / STACK_FRAMES)
        .collect();
    let gradients: Vec<f64> = samples.iter().map(|sample| f64::from(sample.gradient)).collect();
    let details: Vec<f64> = samples.iter().map(|sample| f64::from(sample.detail)).collect();
    let gradient = signal_part(&gradients, &grain_in_mean);
    let detail = signal_part(&details, &grain_in_mean);

    let growth: Vec<f64> = samples
        .iter()
        .map(|sample| f64::from(sample.lag2) - f64::from(sample.lag1))
        .collect();
    let finite_growth: Vec<f64> = growth.iter().copied().filter(|value| value.is_finite()).collect();
    let growth_median = if finite_growth.is_empty() {
        0.0
    } else {
        median(&finite_growth)
    };

    samples
        .iter()
        .enumerate()
        .map(|(index, sample)| {
            let motion = f64::from(sample.motion).min(MOTION_CAP);
            let excess = growth[index] - growth_median;
            let lag_growth = if excess.is_finite() { excess.max(0.0) } else { 0.0 };

            [
                gradient[index],
                detail[index],
                gradient[index] * motion,
                lag_growth,
            ]
        })
        .collect()
}

/// A texture feature of the temporal mean, less the share the mean's own grain gives it.
///
/// The share per unit of grain is read from the calmest cells, where the feature is almost all grain.
fn signal_part(feature: &[f64], grain_in_mean: &[f64]) -> Vec<f64> {
    let ratios: Vec<f64> = feature
        .iter()
        .zip(grain_in_mean)
        .map(|(value, grain)| value / grain)
        .collect();
    let per_unit = quantile(&ratios, CALM_QUANTILE);

    feature
        .iter()
        .zip(grain_in_mean)
        .map(|(value, grain)| (value - per_unit * grain).max(0.0))
        .collect()
}

/// Each cell's calm weight, which falls as its motion and lag growth rise.
///
/// A cell's leak score is its speed over [LEAK_SCORE_SPEED] squared, plus its lag growth over the
/// median level of still cells. A cell with no finite motion reads as leaking. The score that halves
/// the weight is [HALVING_SPREAD] times the [TYPICAL_SCORE_QUANTILE] quantile of the usable cells'
/// finite scores, at least [HALVING_FLOOR]. A scene that moves as a whole keeps most of its cells, and
/// only cells well past the typical score lose their weight.
fn calm_weights(values: &[f64], motions: &[f64], leak: &[[f64; LEAK_FEATURES]], trust: &[f64]) -> Vec<f64> {
    let speeds: Vec<f64> = motions
        .iter()
        .map(|motion| {
            if motion.is_finite() {
                motion / LEAK_SCORE_SPEED
            } else {
                f64::INFINITY
            }
        })
        .collect();
    let still: Vec<f64> = speeds.iter().map(|speed| 1.0 / (1.0 + speed * speed)).collect();
    let level = weighted_median(values, &still, trust);

    let scores: Vec<f64> = speeds
        .iter()
        .zip(leak)
        .map(|(speed, features)| speed * speed + features[LAG_GROWTH] / level)
        .collect();
    let usable_scores: Vec<f64> = scores
        .iter()
        .zip(trust)
        .filter(|(score, trust)| **trust > 0.0 && score.is_finite())
        .map(|(score, _)| *score)
        .collect();
    let typical = quantile(&usable_scores, TYPICAL_SCORE_QUANTILE);
    let halving = (HALVING_SPREAD * typical).max(HALVING_FLOOR);

    scores
        .iter()
        .map(|score| {
            let relative = score / halving;
            1.0 / (1.0 + relative.powi(HALVING_POWER))
        })
        .collect()
}

/// The median of the usable `values`, each counted by its `weights`.
///
/// It is the smallest value whose cumulative weight reaches half the total, and NaN when no value is
/// usable.
fn weighted_median(values: &[f64], weights: &[f64], trust: &[f64]) -> f64 {
    let mut pairs: Vec<(f64, f64)> = values
        .iter()
        .zip(weights)
        .zip(trust)
        .filter(|(_, trust)| **trust > 0.0)
        .map(|((value, weight), _)| (*value, *weight))
        .collect();
    pairs.sort_unstable_by(|left, right| left.0.total_cmp(&right.0));

    let total: f64 = pairs.iter().map(|(_, weight)| weight).sum();
    let half = 0.5 * total;
    let mut cumulative = 0.0;

    for (value, weight) in &pairs {
        cumulative += weight;
        if cumulative >= half {
            return *value;
        }
    }

    pairs.last().map_or(f64::NAN, |(value, _)| *value)
}

/// One colour group set's fit.
struct GroupFit {
    beta: Vec<f64>,
    gamma: [f64; LEAK_FEATURES],
    /// The weighted mean squared log residual.
    rss: f64,
}

/// Alternately fits the non-negative leak weights and the Huber-weighted colour curve.
fn fit_groups(cells: &SceneCells, groups: ColourGroups) -> GroupFit {
    let columns = groups.columns();
    let rows: Vec<[f64; MAX_COLUMNS]> = cells
        .colours
        .iter()
        .map(|colour| {
            let mut row = [0.0; MAX_COLUMNS];
            groups.design_row(colour, &mut row);
            row
        })
        .collect();

    let len = cells.values.len();
    let start = median(&cells.values);
    let mut eta = vec![start.ln(); len];
    let mut grain = vec![start; len];
    let mut gamma = [0.0; LEAK_FEATURES];
    let mut beta = Vec::new();
    let mut weights = cells.trust.clone();
    let prior = groups.prior_rows();

    for _ in 0..ITERATIONS {
        gamma = fit_leak(cells, &grain);

        let corrected = Corrected::new(cells, &grain, &gamma);
        let solve_weights = corrected.solve_weights(&weights, &cells.calm);
        let observations = Observations {
            rows: &rows,
            targets: &corrected.targets,
            weights: &solve_weights,
        };
        beta = fit_colour(&observations, &prior, columns, cells.flat_eta);

        eta = rows.iter().map(|row| dot(&row[..columns], &beta)).collect();
        grain = eta.iter().map(|value| value.exp()).collect();

        let residuals: Vec<f64> = corrected
            .targets
            .iter()
            .zip(&eta)
            .map(|(target, fitted)| target - fitted)
            .collect();
        weights = huber_weights(&cells.trust, &residuals);
    }

    let corrected = Corrected::new(cells, &grain, &gamma);
    let score_weights = corrected.solve_weights(&weights, &cells.calm);
    let mut weighted_sum = 0.0;
    let mut weight_total = 0.0;
    for ((target, fitted), weight) in corrected.targets.iter().zip(&eta).zip(&score_weights) {
        let residual = target - fitted;
        weighted_sum += weight * residual * residual;
        weight_total += weight;
    }

    GroupFit {
        beta,
        gamma,
        rss: weighted_sum / weight_total,
    }
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(left, right)| left * right).sum()
}

/// The leak weights, a non-negative least squares fit of each level's excess over the grain.
///
/// Rows are divided by the grain, so every cell counts by its relative excess.
fn fit_leak(cells: &SceneCells, grain: &[f64]) -> [f64; LEAK_FEATURES] {
    let mut equations = NormalEquations::new(LEAK_FEATURES);

    let observations = cells.values.iter().zip(&cells.leak).zip(&cells.trust);
    for (((value, features), trust), grain) in observations.zip(grain) {
        if *trust == 0.0 {
            continue;
        }

        let scale = 1.0 / grain;
        let row = features.map(|feature| feature * scale);
        let excess = (value - grain) * scale;
        equations.add_row(&row, excess, *trust);
    }

    let solution = equations.solve_nonnegative();
    let mut gamma = [0.0; LEAK_FEATURES];
    gamma.copy_from_slice(&solution);

    gamma
}

/// The weighted log targets of the colour fit, one per cell.
struct Observations<'a> {
    rows: &'a [[f64; MAX_COLUMNS]],
    targets: &'a [f64],
    weights: &'a [f64],
}

/// The colour curve weights, a ridge-weighted least squares fit of the log targets.
///
/// The `prior` pseudo-cells pull a colour with few calm cells towards `flat_eta`, the flat level.
fn fit_colour(observations: &Observations, prior: &[PriorRow], columns: usize, flat_eta: f64) -> Vec<f64> {
    let mut equations = NormalEquations::new(columns);

    let cells = observations.rows.iter().zip(observations.targets);
    for ((row, target), weight) in cells.zip(observations.weights) {
        if *weight == 0.0 {
            continue;
        }

        equations.add_row(&row[..columns], *target, *weight);
    }

    for pseudo in prior {
        let target = if pseudo.reads_flat { flat_eta } else { 0.0 };
        equations.add_row(&pseudo.row[..columns], target, pseudo.weight);
    }

    equations.solve_ridge(RIDGE)
}

/// Each cell's level with its fitted leak taken off, as a log target.
struct Corrected {
    targets: Vec<f64>,
    /// The leak over the grain, which lowers a cell's weight.
    leak_shares: Vec<f64>,
}

impl Corrected {
    fn new(cells: &SceneCells, grain: &[f64], gamma: &[f64; LEAK_FEATURES]) -> Self {
        let len = cells.values.len();
        let mut targets = Vec::with_capacity(len);
        let mut leak_shares = Vec::with_capacity(len);

        let observations = cells.values.iter().zip(&cells.leak);
        for ((value, features), grain) in observations.zip(grain) {
            let leak = dot(features, gamma);
            let floor = CORRECTED_FLOOR * grain;
            let corrected = (value - leak).max(floor);

            targets.push(corrected.ln());
            leak_shares.push(leak / grain);
        }

        Self { targets, leak_shares }
    }

    /// `weights` lowered by `1 / (1 + leak_share²)` and times each cell's `calm` weight.
    fn solve_weights(&self, weights: &[f64], calm: &[f64]) -> Vec<f64> {
        weights
            .iter()
            .zip(&self.leak_shares)
            .zip(calm)
            .map(|((weight, share), calm)| weight / (1.0 + share * share) * calm)
            .collect()
    }
}

/// Huber weights of `residuals` on their robust spread, times each cell's trust.
fn huber_weights(trust: &[f64], residuals: &[f64]) -> Vec<f64> {
    let deviations: Vec<f64> = residuals.iter().map(|residual| residual.abs()).collect();
    let spread = MAD_SCALE * median(&deviations) + SPREAD_FLOOR;
    let threshold = HUBER * spread;

    trust
        .iter()
        .zip(&deviations)
        .map(|(trust, deviation)| {
            let scaled = deviation / threshold;
            let huber = if scaled <= 1.0 { 1.0 } else { 1.0 / scaled };
            trust * huber
        })
        .collect()
}

fn median(values: &[f64]) -> f64 {
    quantile(values, 0.5)
}

/// The `fraction` quantile of `values`, linear between the two nearest ranks, NaN when empty.
fn quantile(values: &[f64], fraction: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }

    let mut sorted = values.to_vec();
    let last = sorted.len() - 1;
    let position = fraction * last as f64;
    let lower = position.floor() as usize;

    let (_, lower_value, above) = sorted.select_nth_unstable_by(lower, f64::total_cmp);
    let lower_value = *lower_value;
    let upper_value = above
        .iter()
        .copied()
        .min_by(f64::total_cmp)
        .unwrap_or(lower_value);
    let blend = position - lower as f64;

    lower_value + (upper_value - lower_value) * blend
}
