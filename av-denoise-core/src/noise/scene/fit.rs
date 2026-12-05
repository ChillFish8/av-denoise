use super::nnls::NormalEquations;

/// The fewest usable cells a window needs for a colour fit, below which its level is flat.
pub(crate) const SCENE_MIN_CELLS: usize = 2048;

/// The luma knots of the hat functions, in 8-bit codes.
const LUMA_KNOTS: [f64; 5] = [0.0, 64.0, 128.0, 192.0, 255.0];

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

/// The rounds of the alternating leak and colour fit.
const ITERATIONS: usize = 6;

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
const CHROMA_RANGE: f32 = 112.0;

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
        let luma_columns = if self.luma { LUMA_KNOTS.len() } else { 1 };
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
/// take no part in the colour fit. Each colour group is kept only when it lowers the BIC. A window
/// with fewer than [SCENE_MIN_CELLS] usable cells is flat at its median level, and an empty one
/// reads 0.
pub fn fit_scene(samples: &[CellSample], limits: (f32, f32)) -> SceneFit {
    let finite: Vec<&CellSample> = samples.iter().filter(|sample| sample.level.is_finite()).collect();
    if finite.is_empty() {
        return SceneFit::flat(0.0);
    }

    let cells = SceneCells::new(&finite, limits);
    if cells.usable < SCENE_MIN_CELLS {
        let levels: Vec<f64> = finite.iter().map(|sample| f64::from(sample.level)).collect();
        let level = median(&levels);
        return SceneFit::flat(level as f32);
    }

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
}

impl SceneCells {
    fn new(samples: &[&CellSample], limits: (f32, f32)) -> Self {
        let (low, high) = limits;
        let values = samples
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
        let leak = leak_features(samples);

        Self {
            values,
            colours,
            leak,
            trust,
            usable,
        }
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

    for _ in 0..ITERATIONS {
        gamma = fit_leak(cells, &grain);

        let corrected = Corrected::new(cells, &grain, &gamma);
        let solve_weights = corrected.leak_weights(&weights);
        beta = fit_colour(&rows, columns, &corrected.targets, &solve_weights);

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
    let score_weights = corrected.leak_weights(&weights);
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

/// The colour curve weights, a ridge-weighted least squares fit of the log targets.
fn fit_colour(rows: &[[f64; MAX_COLUMNS]], columns: usize, targets: &[f64], weights: &[f64]) -> Vec<f64> {
    let mut equations = NormalEquations::new(columns);

    for ((row, target), weight) in rows.iter().zip(targets).zip(weights) {
        if *weight == 0.0 {
            continue;
        }

        equations.add_row(&row[..columns], *target, *weight);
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

    /// `weights` lowered by `1 / (1 + leak_share²)`.
    fn leak_weights(&self, weights: &[f64]) -> Vec<f64> {
        weights
            .iter()
            .zip(&self.leak_shares)
            .map(|(weight, share)| weight / (1.0 + share * share))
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
