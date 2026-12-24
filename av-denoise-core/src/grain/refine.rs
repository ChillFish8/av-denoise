use std::collections::HashMap;
use std::f64::consts::PI;

use super::chroma::{ChromaParts, ChromaTexture, chroma_parts, chroma_texture_of};
use super::chunk::{GrainChunk, TableSums};
use super::consts::{
    AR_COEFFS,
    AUTOCOV_LEN,
    BUCKETS_PER_GROUP,
    CHROMA_PLANES,
    CHROMA_SIGMA_LEN,
    CURVE_KNOTS,
    CURVE_LUMA_KNOTS,
    FRAME_TABLE_LEN,
    LAG_COUNT,
    LAGS,
    MIN_AR_PIXELS,
    STRENGTH_GROUPS,
};
use super::curve_guard::guarded_curve_median;
use super::diff_measure::{DiffClipMargins, DiffUnitMeasurement};
use super::fit::{
    SPECTRUM_STEPS,
    ar_denominators,
    ar_spectrum,
    bucket_edges,
    finest_scaling_shift,
    scaling_peak,
    scaling_points,
    scaling_points_at,
    unbiased_autocov,
    undo_mean_removal,
    yule_walker_ridge,
};
use super::guard::{ReconciledAr, reconcile_ar_and_shift, solve_safe_chroma_ar, solve_safe_luma_ar};
use super::modes::{GrainMode, GrainRun, grain_runs};
use super::repeat::{ChromaTemplateCache, SeedScorer, SeedScores};
use super::seeds::{FGSE_SEEDS, SeedSigmas};
use super::segment::{
    BAND_HIGH,
    BAND_LOW,
    FittedEntry,
    PlaneEntry,
    SceneGrain,
    chunk_luma_sigmas,
    pooled_record,
    segment_scene,
    slice_median,
};
use super::table::FitOptions;
use super::template::{ChromaPlane, TemplatePlane, median_of};

/// Default maximum closed-loop refinement passes for `av1-apply`.
pub const DEFAULT_APPLY_PASSES: u32 = 3;
/// Maximum allowed closed-loop refinement passes for `av1-apply`.
pub const MAX_APPLY_PASSES: u32 = 10;
/// Default representative window length in frames per unconverged unit.
pub const DEFAULT_WINDOW_FRAMES: u32 = 24;
/// Minimum allowed window length in frames.
pub const MIN_WINDOW_FRAMES: u32 = 8;
/// Maximum allowed window length in frames.
pub const MAX_WINDOW_FRAMES: u32 = 48;
/// Default relative luma sigma convergence tolerance.
pub const DEFAULT_TOLERANCE: f64 = 0.05;
/// Minimum allowed relative luma sigma convergence tolerance.
pub const MIN_TOLERANCE: f64 = 0.01;
/// Maximum allowed relative luma sigma convergence tolerance.
pub const MAX_TOLERANCE: f64 = 0.5;

const MIN_KNOT_FRAC: f64 = 0.01;
const SIGMA_FLOOR: f64 = 0.25 / 255.0;
const ABS_SIGMA_TOL: f64 = 0.15 / 255.0;
const AR_LSD_TOL: f64 = 0.15;
const SECANT_MIN_REL_STEP: f64 = 0.05;
const SECANT_MAX_AR_LSD: f64 = 0.15;
const SECANT_GAIN_MIN: f64 = 0.25;
const SECANT_GAIN_MAX: f64 = 4.0;
const SECANT_BETA: f64 = 0.85;
const PASS1_ALPHA: f64 = 0.80;
const FALLBACK_ALPHA: f64 = 0.65;
const ZERO_TRAP_ALPHA: f64 = 0.80;
const DIFF_GAIN_MIN: f64 = 0.35;
const DIFF_GAIN_MAX: f64 = 2.5;
const DIFF_BETA: f64 = 0.85;
const UNBIASED_RIDGES: [f64; 4] = [0.0, 1e-4, 1e-3, 1e-2];
const AR_ETA: f64 = 0.50;
const ANOMALY_HV_RATIO_LIMIT: f64 = 2.5;
const REGRESSION_FACTOR: f64 = 1.05;

/// Closed-loop refinement settings shared between CLI and core.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefineOptions {
    pub max_passes: u32,
    pub window_frames: u32,
    pub tolerance: f64,
}

impl Default for RefineOptions {
    fn default() -> Self {
        Self {
            max_passes: DEFAULT_APPLY_PASSES,
            window_frames: DEFAULT_WINDOW_FRAMES,
            tolerance: DEFAULT_TOLERANCE,
        }
    }
}

/// One active target unit's frame span and representative measurement window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetUnitWindow {
    pub unit_id: usize,
    pub first_frame: u64,
    pub last_frame: u64,
    pub window_first: u64,
    pub window_last: u64,
}

/// Rendered grain measurements returned by `nl4d` for one active target unit's window.
#[derive(Debug, Clone, PartialEq)]
pub struct UnitMeasurement {
    pub unit_id: usize,
    pub luma_chunks: Vec<GrainChunk>,
    pub chroma_chunks: Vec<GrainChunk>,
    pub luma_histogram: [u64; 256],
}

/// Summary of one closed-loop refinement pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PassSummary {
    pub pass: u32,
    pub active_units: usize,
    pub converged_units: usize,
    pub total_units: usize,
    pub median_error: f64,
    pub max_error: f64,
}

#[derive(Debug, Clone)]
struct UnitSnapshot {
    cmd_luma: [f64; CURVE_KNOTS],
    cmd_chroma: Option<[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    luma_weights: [f64; AR_COEFFS],
    chroma_weights: Option<[[f64; AR_COEFFS]; CHROMA_PLANES]>,
    ar_coeffs: [i32; AR_COEFFS],
    chroma_coeffs: Option<[[i32; AR_COEFFS]; CHROMA_PLANES]>,
    ar_shift: u32,
    grain_scale_shift: u32,
    fresh_pool: Vec<u16>,
}

#[derive(Debug, Clone)]
struct FrozenRunSnapshot {
    ar_coeffs: [i32; AR_COEFFS],
    chroma_coeffs: Option<[[i32; AR_COEFFS]; CHROMA_PLANES]>,
    ar_shift: u32,
    grain_scale_shift: u32,
    seed: u16,
}

#[derive(Debug, Clone)]
struct FrozenRunState {
    ar_coeffs: [i32; AR_COEFFS],
    luma_weights: [f64; AR_COEFFS],
    chroma_coeffs: Option<[[i32; AR_COEFFS]; CHROMA_PLANES]>,
    chroma_weights: Option<[[f64; AR_COEFFS]; CHROMA_PLANES]>,
    ar_shift: u32,
    grain_scale_shift: u32,
    seed: u16,
    blacklisted_seeds: Vec<u16>,
    target_luma_spec: Vec<f64>,
    target_luma_hv_ratio: f64,
    target_chroma_spec: Option<[Vec<f64>; CHROMA_PLANES]>,
    best_run_error: f64,
    best_state: FrozenRunSnapshot,
}

impl FrozenRunState {
    fn snapshot(&self) -> FrozenRunSnapshot {
        FrozenRunSnapshot {
            ar_coeffs: self.ar_coeffs,
            chroma_coeffs: self.chroma_coeffs,
            ar_shift: self.ar_shift,
            grain_scale_shift: self.grain_scale_shift,
            seed: self.seed,
        }
    }
}

/// Key identifying one frozen `(run_id, scene)` group sharing a single AR filter and held seed.
type FrozenGroupKey = (usize, usize);

#[derive(Debug, Clone)]
struct TargetUnit {
    unit_id: usize,
    first_frame: u64,
    last_frame: u64,
    window_first: u64,
    window_last: u64,
    frozen_run_id: Option<FrozenGroupKey>,
    target_luma: [f64; CURVE_KNOTS],
    target_chroma: Option<[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    target_luma_spec: Vec<f64>,
    target_chroma_spec: Option<[Vec<f64>; CHROMA_PLANES]>,
    base_luma: [f64; CURVE_KNOTS],
    base_luma_autocov: [f64; LAG_COUNT],
    base_chroma: Option<[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    base_chroma_autocov: Option<[[f64; LAG_COUNT]; CHROMA_PLANES]>,
    cmd_luma: [f64; CURVE_KNOTS],
    cmd_chroma: Option<[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    luma_weights: [f64; AR_COEFFS],
    chroma_weights: Option<[[f64; AR_COEFFS]; CHROMA_PLANES]>,
    ar_coeffs: [i32; AR_COEFFS],
    chroma_coeffs: Option<[[i32; AR_COEFFS]; CHROMA_PLANES]>,
    ar_shift: u32,
    grain_scale_shift: u32,
    fresh_pool: Vec<u16>,
    converged: bool,
    step_scale: f64,
    prev_eff_luma: Option<[f64; CURVE_KNOTS]>,
    prev_meas_luma: Option<[f64; CURVE_KNOTS]>,
    prev_eff_chroma: Option<[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    prev_meas_chroma: Option<[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    prev_cmd_luma_spec: Option<Vec<f64>>,
    prev_cmd_chroma_spec: Option<[Vec<f64>; CHROMA_PLANES]>,
    latest_luma_table: Option<TableSums>,
    latest_luma_sigmas: Vec<f64>,
    latest_chroma_tables: Option<[TableSums; CHROMA_PLANES]>,
    latest_chroma_sigmas: [Vec<f64>; CHROMA_PLANES],
    latest_luma_autocov: Option<([f64; LAG_COUNT], f64)>,
    latest_chroma_autocov: [Option<([f64; LAG_COUNT], f64)>; CHROMA_PLANES],
    latest_error: Option<f64>,
    best_error: f64,
    best_state: UnitSnapshot,
}

impl TargetUnit {
    fn snapshot(&self) -> UnitSnapshot {
        UnitSnapshot {
            cmd_luma: self.cmd_luma,
            cmd_chroma: self.cmd_chroma,
            luma_weights: self.luma_weights,
            chroma_weights: self.chroma_weights,
            ar_coeffs: self.ar_coeffs,
            chroma_coeffs: self.chroma_coeffs,
            ar_shift: self.ar_shift,
            grain_scale_shift: self.grain_scale_shift,
            fresh_pool: self.fresh_pool.clone(),
        }
    }

    fn restore(&mut self, snap: &UnitSnapshot) {
        self.cmd_luma = snap.cmd_luma;
        self.cmd_chroma = snap.cmd_chroma;
        if self.frozen_run_id.is_none() {
            self.luma_weights = snap.luma_weights;
            self.chroma_weights = snap.chroma_weights;
            self.ar_coeffs = snap.ar_coeffs;
            self.chroma_coeffs = snap.chroma_coeffs;
            self.ar_shift = snap.ar_shift;
            self.grain_scale_shift = snap.grain_scale_shift;
            self.fresh_pool = snap.fresh_pool.clone();
        }
    }
}

struct InitPart {
    first_frame: u64,
    last_frame: u64,
    scene: usize,
    table: TableSums,
    sigmas: Vec<f64>,
    strength: Option<[f64; CURVE_KNOTS]>,
    luma_weights: Option<[f64; AR_COEFFS]>,
    chroma: [ChromaParts; CHROMA_PLANES],
}

/// Pure-CPU closed-loop AV1 film grain optimizer state machine.
pub struct ClosedLoopFitter {
    runs: Vec<GrainRun>,
    units: Vec<TargetUnit>,
    frozen_runs: HashMap<FrozenGroupKey, FrozenRunState>,
    refine: RefineOptions,
    edges: [f32; 65],
    scores: SeedScores,
    chroma_cache: ChromaTemplateCache,
    sigmas: SeedSigmas,
}

impl ClosedLoopFitter {
    /// Builds Pass-0 safeguarded open-loop parameters and SNR-guided measurement windows for every
    /// scene/run target unit.
    pub fn new(
        scenes: &[SceneGrain],
        options: &FitOptions,
        refine: &RefineOptions,
        scorer: &mut dyn SeedScorer,
    ) -> Result<Self, anyhow::Error> {
        Self::new_with_progress(scenes, options, refine, scorer, &mut |_, _| {})
    }

    /// Builds Pass-0 safeguarded open-loop parameters and SNR-guided measurement windows for every
    /// scene/run target unit, reporting `(done, total)` progress across frozen-run and fresh-segment
    /// seed-scoring steps.
    pub fn new_with_progress(
        scenes: &[SceneGrain],
        options: &FitOptions,
        refine: &RefineOptions,
        scorer: &mut dyn SeedScorer,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Self, anyhow::Error> {
        let mut sorted: Vec<&SceneGrain> = scenes.iter().collect();
        sorted.sort_by_key(|scene| scene.first_frame);

        let clamped = options.clamped();
        let runs = grain_runs(scenes, &clamped)?;
        let edges = bucket_edges();
        let parts = init_parts(&sorted, &clamped, &edges);

        // Precompute per-frame flat-pixel counts for SNR-guided window selection.
        let frame_flat_pixels = build_frame_flat_pixels(&sorted, &parts, &edges);

        // Collect ordered, deduplicated frozen `(run_id, scene)` groups in part/frame order.
        let mut frozen_groups: Vec<FrozenGroupKey> = Vec::new();
        for part in &parts {
            for (_, _, frozen_run_id) in split_by_runs(part.first_frame, part.last_frame, &runs) {
                if let Some(run_id) = frozen_run_id {
                    let key = (run_id, part.scene);
                    if !frozen_groups.contains(&key) {
                        frozen_groups.push(key);
                    }
                }
            }
        }

        let fresh_pieces_count: usize = (0..parts.len())
            .filter(|&index| {
                borrow_part(&parts, index, |p| p.strength).is_some()
                    && borrow_part(&parts, index, |p| p.luma_weights).is_some()
            })
            .map(|index| {
                let part = &parts[index];
                split_by_runs(part.first_frame, part.last_frame, &runs)
                    .into_iter()
                    .filter(|&(_, _, frozen_run_id)| frozen_run_id.is_none())
                    .count()
            })
            .sum();
        let total = frozen_groups.len() + fresh_pieces_count;
        let mut done = 0usize;
        on_progress(0, total);

        let mut scores = SeedScores::new();
        let mut chroma_cache = ChromaTemplateCache::new();
        let mut frozen_runs: HashMap<FrozenGroupKey, FrozenRunState> = HashMap::new();
        let mut taken_frozen_seeds: Vec<u16> = Vec::new();
        let mut last_frozen_seed: Option<u16> = None;

        // Precompute run-wide pooled fallback weights once per frozen run.
        let mut run_pooled: HashMap<usize, RunPooledWeights> = HashMap::new();
        for (run_id, run) in runs.iter().enumerate() {
            if run.mode == GrainMode::Frozen {
                run_pooled.insert(run_id, pool_run_weights(&parts, run, &clamped, &edges));
            }
        }

        // Build per-`(run_id, scene)` reconciled AR & seed for every frozen scene group.
        for &(run_id, scene) in &frozen_groups {
            let run = &runs[run_id];
            if let Some(state) = build_frozen_run_state(
                &parts,
                run,
                scene,
                run_pooled.get(&run_id),
                &clamped,
                &edges,
                &mut taken_frozen_seeds,
                &mut last_frozen_seed,
                &mut scores,
                &mut chroma_cache,
                scorer,
            )? {
                frozen_runs.insert((run_id, scene), state);
            }
            done += 1;
            on_progress(done, total);
        }

        let mut units = Vec::new();
        for index in 0..parts.len() {
            let Some(strength) = borrow_part(&parts, index, |p| p.strength) else {
                continue;
            };
            let part = &parts[index];
            for (piece_first, piece_last, piece_frozen_run) in
                split_by_runs(part.first_frame, part.last_frame, &runs)
            {
                let frozen_run_id = piece_frozen_run.map(|run_id| (run_id, part.scene));
                let target_luma = scale_curve(&strength, clamped.strength);
                let target_chroma = if clamped.chroma {
                    match (
                        borrow_part(&parts, index, |p| p.chroma[0].target),
                        borrow_part(&parts, index, |p| p.chroma[1].target),
                    ) {
                        (Some(cb), Some(cr)) => Some([
                            scale_curve(&cb, clamped.strength),
                            scale_curve(&cr, clamped.strength),
                        ]),
                        _ => None,
                    }
                } else {
                    None
                };

                let (
                    ar_coeffs,
                    luma_weights,
                    chroma_coeffs,
                    chroma_weights,
                    ar_shift,
                    grain_scale_shift,
                    fresh_pool,
                    target_luma_spec,
                    target_chroma_spec,
                ) = if let Some(run_id) = frozen_run_id {
                    let Some(run_state) = frozen_runs.get(&run_id) else {
                        continue;
                    };
                    let has_chroma = target_chroma.is_some() && run_state.chroma_coeffs.is_some();
                    (
                        run_state.ar_coeffs,
                        run_state.luma_weights,
                        if has_chroma { run_state.chroma_coeffs } else { None },
                        if has_chroma {
                            run_state.chroma_weights
                        } else {
                            None
                        },
                        run_state.ar_shift,
                        run_state.grain_scale_shift,
                        Vec::new(),
                        run_state.target_luma_spec.clone(),
                        if has_chroma {
                            run_state.target_chroma_spec.clone()
                        } else {
                            None
                        },
                    )
                } else {
                    let Some(raw_luma_w) = borrow_part(&parts, index, |p| p.luma_weights) else {
                        continue;
                    };
                    let luma_t = curve_targets(&target_luma);
                    let reconciled = if let Some([cb_c, cr_c]) = target_chroma
                        && let Some(cb_tex) = borrow_part(&parts, index, |p| p.chroma[0].texture)
                        && let Some(cr_tex) = borrow_part(&parts, index, |p| p.chroma[1].texture)
                    {
                        let cb_t = curve_targets(&cb_c);
                        let cr_t = curve_targets(&cr_c);
                        reconcile_ar_and_shift(
                            &raw_luma_w,
                            &luma_t,
                            Some([(&cb_tex.weights, &cb_t), (&cr_tex.weights, &cr_t)]),
                        )
                    } else {
                        reconcile_ar_and_shift(&raw_luma_w, &luma_t, None)
                    };

                    let (c_coeffs, c_weights, c_spec) = match reconciled.chroma {
                        Some([(cb_c, cb_w), (cr_c, cr_w)]) if target_chroma.is_some() => (
                            Some([cb_c, cr_c]),
                            Some([cb_w, cr_w]),
                            Some([normalized_ar_spectrum(&cb_w), normalized_ar_spectrum(&cr_w)]),
                        ),
                        _ => (None, None, None),
                    };
                    let chroma_mask = chroma_pass_mask(
                        c_coeffs.as_ref(),
                        reconciled.ar_shift,
                        reconciled.grain_scale_shift,
                        &mut chroma_cache,
                    );
                    let pool = scores.vetted_fresh_pool(
                        &reconciled.luma_coeffs,
                        reconciled.ar_shift,
                        reconciled.grain_scale_shift,
                        chroma_mask.as_ref().map(|m| m.as_slice()),
                        scorer,
                    )?;
                    done += 1;
                    on_progress(done, total);
                    let luma_spec = normalized_ar_spectrum(&reconciled.luma_weights);

                    (
                        reconciled.luma_coeffs,
                        reconciled.luma_weights,
                        c_coeffs,
                        c_weights,
                        reconciled.ar_shift,
                        reconciled.grain_scale_shift,
                        pool,
                        luma_spec,
                        c_spec,
                    )
                };

                let (window_first, window_last) =
                    select_snr_window(piece_first, piece_last, refine.window_frames, &frame_flat_pixels);
                let unit_id = units.len();
                let cmd_chroma = if chroma_coeffs.is_some() {
                    target_chroma
                } else {
                    None
                };
                let initial_snap = UnitSnapshot {
                    cmd_luma: target_luma,
                    cmd_chroma,
                    luma_weights,
                    chroma_weights,
                    ar_coeffs,
                    chroma_coeffs,
                    ar_shift,
                    grain_scale_shift,
                    fresh_pool: fresh_pool.clone(),
                };

                units.push(TargetUnit {
                    unit_id,
                    first_frame: piece_first,
                    last_frame: piece_last,
                    window_first,
                    window_last,
                    frozen_run_id,
                    target_luma,
                    target_chroma: cmd_chroma,
                    target_luma_spec,
                    target_chroma_spec,
                    base_luma: [0.0; CURVE_KNOTS],
                    base_luma_autocov: [0.0; LAG_COUNT],
                    base_chroma: None,
                    base_chroma_autocov: None,
                    cmd_luma: target_luma,
                    cmd_chroma,
                    luma_weights,
                    chroma_weights,
                    ar_coeffs,
                    chroma_coeffs,
                    ar_shift,
                    grain_scale_shift,
                    fresh_pool,
                    converged: false,
                    step_scale: 1.0,
                    prev_eff_luma: None,
                    prev_meas_luma: None,
                    prev_eff_chroma: None,
                    prev_meas_chroma: None,
                    prev_cmd_luma_spec: None,
                    prev_cmd_chroma_spec: None,
                    latest_luma_table: None,
                    latest_luma_sigmas: Vec::new(),
                    latest_chroma_tables: None,
                    latest_chroma_sigmas: [Vec::new(), Vec::new()],
                    latest_luma_autocov: None,
                    latest_chroma_autocov: [None, None],
                    latest_error: None,
                    best_error: f64::INFINITY,
                    best_state: initial_snap,
                });
            }
        }

        debug_assert_eq!(done, total);

        Ok(Self {
            runs,
            units,
            frozen_runs,
            refine: *refine,
            edges,
            scores,
            chroma_cache,
            sigmas: SeedSigmas::new(),
        })
    }

    /// The fresh/frozen runs covering the clip.
    pub fn runs(&self) -> &[GrainRun] {
        &self.runs
    }

    /// Representative measurement windows of every unconverged target unit.
    pub fn active_windows(&self) -> Vec<TargetUnitWindow> {
        self.units
            .iter()
            .filter(|u| !u.converged)
            .map(|u| TargetUnitWindow {
                unit_id: u.unit_id,
                first_frame: u.first_frame,
                last_frame: u.last_frame,
                window_first: u.window_first,
                window_last: u.window_last,
            })
            .collect()
    }

    /// Current candidate `FittedEntry` list for rendering the next pass.
    pub fn current_entries(&self) -> Vec<FittedEntry> {
        let mut sigmas = SeedSigmas::new();
        self.build_entries(false, &mut sigmas)
    }

    /// Base-only adaptive clip safety margins for `unit_id` derived strictly from its current
    /// commanded curves.
    pub fn diff_margins(&self, unit_id: usize) -> DiffClipMargins {
        let Some(unit) = self.units.get(unit_id) else {
            return DiffClipMargins::default();
        };
        DiffClipMargins::from_commanded(&unit.cmd_luma, unit.cmd_chroma.as_ref())
    }

    /// Applies one-time Pass-0 `nl4d` base-grain measurements from `decoded_without_fgs`,
    /// initializing Pass-1 commanded curves from the exact variance deficit and marking
    /// floor-saturated (zero-FGS) units converged immediately.
    pub fn apply_base_measurements(&mut self, measurements: &[UnitMeasurement]) -> PassSummary {
        for m in measurements {
            let Some(unit) = self.units.get_mut(m.unit_id) else {
                continue;
            };
            let parsed = parse_unit_measurement(m, &self.edges);

            let mut base_luma = [0.0f64; CURVE_KNOTS];
            if let Some(ml) = parsed.meas_luma {
                for (dst, &v) in base_luma.iter_mut().zip(&ml) {
                    if v.is_finite() && v > 0.0 {
                        *dst = v;
                    }
                }
            }
            let med_base_y = slice_median(&parsed.luma_sigmas).unwrap_or(0.0);
            let base_luma_autocov = slice_median(&parsed.luma_sigmas)
                .and_then(|med| pooled_record(&parsed.luma_table, med, &self.edges))
                .and_then(|rec| unbiased_autocov(&rec))
                .unwrap_or_else(|| {
                    let mut cov = [0.0f64; LAG_COUNT];
                    if med_base_y.is_finite() && med_base_y >= SIGMA_FLOOR {
                        cov[0] = med_base_y * med_base_y;
                    }
                    cov
                });

            unit.base_luma = base_luma;
            unit.base_luma_autocov = base_luma_autocov;
            for (dst, (&t, &b)) in unit
                .cmd_luma
                .iter_mut()
                .zip(unit.target_luma.iter().zip(&base_luma))
            {
                *dst = (t * t - b * b).max(0.0).sqrt();
            }

            if let Some(target_c) = unit.target_chroma {
                let mut base_c = [[0.0f64; CURVE_KNOTS]; CHROMA_PLANES];
                if let Some(mc) = parsed.meas_chroma {
                    for p in 0..CHROMA_PLANES {
                        for k in 0..CURVE_KNOTS {
                            let v = mc[p][k];
                            if v.is_finite() && v > 0.0 {
                                base_c[p][k] = v;
                            }
                        }
                    }
                }
                let mut base_c_cov = [[0.0f64; LAG_COUNT]; CHROMA_PLANES];
                for p in 0..CHROMA_PLANES {
                    let med_c = slice_median(&parsed.chroma_sigmas[p]).unwrap_or(0.0);
                    let cov = parsed
                        .chroma_tables
                        .as_ref()
                        .and_then(|tables| {
                            slice_median(&parsed.chroma_sigmas[p])
                                .and_then(|med| pooled_record(&tables[p], med, &self.edges))
                                .and_then(|rec| unbiased_autocov(&rec))
                        })
                        .unwrap_or_else(|| {
                            let mut c = [0.0f64; LAG_COUNT];
                            if med_c.is_finite() && med_c >= SIGMA_FLOOR {
                                c[0] = med_c * med_c;
                            }
                            c
                        });
                    base_c_cov[p] = cov;
                }
                unit.base_chroma = Some(base_c);
                unit.base_chroma_autocov = Some(base_c_cov);

                let mut next_cmd_c = [[0.0f64; CURVE_KNOTS]; CHROMA_PLANES];
                for p in 0..CHROMA_PLANES {
                    for k in 0..CURVE_KNOTS {
                        next_cmd_c[p][k] = (target_c[p][k].powi(2) - base_c[p][k].powi(2)).max(0.0).sqrt();
                    }
                }
                unit.cmd_chroma = Some(next_cmd_c);
            }

            unit.best_state = unit.snapshot();

            if !unit_has_nonzero_cmd(unit) {
                unit.converged = true;
                let overshoot = compute_scalar_error_curves(
                    &unit.target_luma,
                    Some(&unit.base_luma),
                    &parsed.populated_luma,
                    unit.target_chroma.as_ref(),
                    unit.base_chroma.as_ref(),
                    &parsed.populated_chroma,
                    None,
                    [None, None],
                );
                unit.latest_error = Some(overshoot);
                unit.best_error = overshoot;
            }
        }

        build_pass_summary(0, measurements.len(), &self.units)
    }

    /// Processes direct-diff (`decoded_with_fgs - decoded_without_fgs`) measurements from
    /// `pass >= 1`, combining them with Pass-0 base grain via variance and autocovariance
    /// additivity without double-applying `undo_mean_removal`.
    pub fn apply_diff_pass_measurements(
        &mut self,
        pass: u32,
        measurements: &[DiffUnitMeasurement],
        scorer: &mut dyn SeedScorer,
    ) -> Result<PassSummary, anyhow::Error> {
        struct DiffEval {
            total_luma: [f64; CURVE_KNOTS],
            fgs_luma: [f64; CURVE_KNOTS],
            populated_luma: [bool; CURVE_KNOTS],
            luma_meas_spec: Option<Vec<f64>>,
            total_chroma: Option<[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
            fgs_chroma: Option<[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
            populated_chroma: [[bool; CURVE_KNOTS]; CHROMA_PLANES],
            chroma_meas_spec: [Option<Vec<f64>>; CHROMA_PLANES],
        }

        let active_units = measurements.len();
        let mut eval_map: HashMap<usize, DiffEval> = HashMap::with_capacity(measurements.len());
        let mut measured_frozen_runs: Vec<FrozenGroupKey> = Vec::new();

        // 1. Combine base + FGS via variance/autocovariance additivity; handle Pass-1 unmeasurable.
        for m in measurements {
            let Some(unit) = self.units.get_mut(m.unit_id) else {
                continue;
            };

            if pass == 1 && !m.luma.populated.iter().any(|&p| p) {
                unit.converged = true;
                unit.latest_error = Some(0.0);
                continue;
            }

            let mut total_luma = [0.0f64; CURVE_KNOTS];
            for (dst, (&b, &f)) in total_luma
                .iter_mut()
                .zip(unit.base_luma.iter().zip(&m.luma.sigma_curve))
            {
                *dst = (b * b + f * f).sqrt();
            }

            let mut c_total_y = [0.0f64; LAG_COUNT];
            for (dst, (&b, &f)) in c_total_y
                .iter_mut()
                .zip(unit.base_luma_autocov.iter().zip(&m.luma.autocov))
            {
                *dst = b + f;
            }
            let luma_meas_spec = if m.luma.autocov_pixels >= MIN_AR_PIXELS && c_total_y[0] > 0.0 {
                spectrum_from_unbiased_autocov(&c_total_y)
            } else {
                None
            };
            unit.latest_luma_autocov =
                (m.luma.autocov_pixels >= MIN_AR_PIXELS).then_some((c_total_y, m.luma.autocov_pixels));

            let (total_chroma, fgs_chroma, populated_chroma, chroma_meas_spec) =
                if unit.target_chroma.is_some()
                    && let Some(mc) = &m.chroma
                {
                    let base_c = unit.base_chroma.unwrap_or([[0.0; CURVE_KNOTS]; CHROMA_PLANES]);
                    let base_c_cov = unit
                        .base_chroma_autocov
                        .unwrap_or([[0.0; LAG_COUNT]; CHROMA_PLANES]);
                    let mut tot_c = [[0.0f64; CURVE_KNOTS]; CHROMA_PLANES];
                    let mut fgs_c = [[0.0f64; CURVE_KNOTS]; CHROMA_PLANES];
                    let mut pop_c = [[false; CURVE_KNOTS]; CHROMA_PLANES];
                    let mut specs_c = [None, None];
                    for p in 0..CHROMA_PLANES {
                        fgs_c[p] = mc[p].sigma_curve;
                        pop_c[p] = mc[p].populated;
                        for k in 0..CURVE_KNOTS {
                            tot_c[p][k] = (base_c[p][k].powi(2) + mc[p].sigma_curve[k].powi(2)).sqrt();
                        }
                        let mut c_tot = [0.0f64; LAG_COUNT];
                        for l in 0..LAG_COUNT {
                            c_tot[l] = base_c_cov[p][l] + mc[p].autocov[l];
                        }
                        if mc[p].autocov_pixels >= MIN_AR_PIXELS && c_tot[0] > 0.0 {
                            specs_c[p] = spectrum_from_unbiased_autocov(&c_tot);
                        }
                        unit.latest_chroma_autocov[p] =
                            (mc[p].autocov_pixels >= MIN_AR_PIXELS).then_some((c_tot, mc[p].autocov_pixels));
                    }
                    (Some(tot_c), Some(fgs_c), pop_c, specs_c)
                } else {
                    (None, None, [[false; CURVE_KNOTS]; CHROMA_PLANES], [None, None])
                };

            if let Some(run_id) = unit.frozen_run_id
                && !measured_frozen_runs.contains(&run_id)
            {
                measured_frozen_runs.push(run_id);
            }

            eval_map.insert(
                m.unit_id,
                DiffEval {
                    total_luma,
                    fgs_luma: m.luma.sigma_curve,
                    populated_luma: m.luma.populated,
                    luma_meas_spec,
                    total_chroma,
                    fgs_chroma,
                    populated_chroma,
                    chroma_meas_spec,
                },
            );
        }

        // 2. Error, best-state tracking, and regression rollback BEFORE Step 3 mutates frozen runs.
        let mut eff_luma_map: HashMap<usize, [f64; CURVE_KNOTS]> = HashMap::new();
        let mut eff_chroma_map: HashMap<usize, [[f64; CURVE_KNOTS]; CHROMA_PLANES]> = HashMap::new();
        let mut luma_sat_ceil_map: HashMap<usize, [bool; CURVE_KNOTS]> = HashMap::new();
        let mut chroma_sat_ceil_map: HashMap<usize, [[bool; CURVE_KNOTS]; CHROMA_PLANES]> = HashMap::new();
        let mut lsd_y_map: HashMap<usize, Option<f64>> = HashMap::new();
        let mut lsd_c_map: HashMap<usize, [Option<f64>; CHROMA_PLANES]> = HashMap::new();
        let mut rolled_back_map: HashMap<usize, bool> = HashMap::new();

        for (&unit_id, eval) in &eval_map {
            let unit = &self.units[unit_id];
            let (eff_luma, eff_chroma, luma_ceil, chroma_ceil) =
                compute_delivered_eff(unit, &self.frozen_runs, &mut self.sigmas);

            let lsd_y = eval.luma_meas_spec.as_ref().map(|meas_spec| {
                let target_spec = unit
                    .frozen_run_id
                    .map(|id| self.frozen_runs[&id].target_luma_spec.as_slice())
                    .unwrap_or(unit.target_luma_spec.as_slice());
                log_spectral_distance(meas_spec, target_spec)
            });

            let mut lsd_c = [None, None];
            if let Some(target_c_specs) = unit
                .frozen_run_id
                .and_then(|id| self.frozen_runs[&id].target_chroma_spec.as_ref())
                .or(unit.target_chroma_spec.as_ref())
            {
                for p in 0..CHROMA_PLANES {
                    if let Some(meas_spec) = &eval.chroma_meas_spec[p] {
                        lsd_c[p] = Some(log_spectral_distance(meas_spec, &target_c_specs[p]));
                    }
                }
            }

            let error = compute_scalar_error_curves(
                &unit.target_luma,
                Some(&eval.total_luma),
                &eval.populated_luma,
                unit.target_chroma.as_ref(),
                eval.total_chroma.as_ref(),
                &eval.populated_chroma,
                lsd_y,
                lsd_c,
            );
            let unit_mut = &mut self.units[unit_id];
            unit_mut.latest_error = Some(error);
            let mut rolled_back = false;
            if error <= unit_mut.best_error {
                unit_mut.best_error = error;
                unit_mut.best_state = unit_mut.snapshot();
            } else if error > REGRESSION_FACTOR * unit_mut.best_error {
                let best = unit_mut.best_state.clone();
                unit_mut.restore(&best);
                unit_mut.step_scale = (unit_mut.step_scale * 0.5).max(0.125);
                rolled_back = true;
            }

            eff_luma_map.insert(unit_id, eff_luma);
            if let Some(ec) = eff_chroma {
                eff_chroma_map.insert(unit_id, ec);
            }
            luma_sat_ceil_map.insert(unit_id, luma_ceil);
            if let Some(cc) = chroma_ceil {
                chroma_sat_ceil_map.insert(unit_id, cc);
            }
            lsd_y_map.insert(unit_id, lsd_y);
            lsd_c_map.insert(unit_id, lsd_c);
            rolled_back_map.insert(unit_id, rolled_back);
        }

        // Update best-observed frozen-run AR/seed snapshot from aggregate error across its segments.
        measured_frozen_runs.sort_unstable();
        for &run_id in &measured_frozen_runs {
            let mut err_sum = 0.0f64;
            let mut err_cnt = 0usize;
            for unit in &self.units {
                if unit.frozen_run_id == Some(run_id)
                    && let Some(e) = unit.latest_error
                    && e.is_finite()
                {
                    err_sum += e;
                    err_cnt += 1;
                }
            }
            if err_cnt > 0
                && let Some(rs) = self.frozen_runs.get_mut(&run_id)
            {
                let run_error = err_sum / err_cnt as f64;
                if run_error <= rs.best_run_error {
                    rs.best_run_error = run_error;
                    rs.best_state = rs.snapshot();
                }
            }
        }

        // 3. Frozen-run pooled unbiased AR refinement, anomaly blacklisting, and reopening.
        let mut frozen_run_changed: HashMap<FrozenGroupKey, bool> = HashMap::new();
        for run_id in measured_frozen_runs {
            let changed = self.update_frozen_run_diff(run_id, scorer)?;
            frozen_run_changed.insert(run_id, changed);
            if changed {
                for unit in &mut self.units {
                    if unit.frozen_run_id == Some(run_id) {
                        let rs = &self.frozen_runs[&run_id];
                        unit.ar_coeffs = rs.ar_coeffs;
                        unit.luma_weights = rs.luma_weights;
                        unit.ar_shift = rs.ar_shift;
                        unit.grain_scale_shift = rs.grain_scale_shift;
                        if unit.target_chroma.is_some() {
                            unit.chroma_coeffs = rs.chroma_coeffs;
                            unit.chroma_weights = rs.chroma_weights;
                        }
                        if unit_has_nonzero_cmd(unit) {
                            unit.converged = false;
                        }
                    }
                }
            }
        }

        // 4. Per-unit convergence check, fresh AR update, and direct-gain scaling update.
        let mut unit_ids: Vec<usize> = eval_map.keys().copied().collect();
        unit_ids.sort_unstable();
        for unit_id in unit_ids {
            let eval = &eval_map[&unit_id];
            let eff_luma = eff_luma_map[&unit_id];
            let eff_chroma = eff_chroma_map.get(&unit_id).copied();
            let luma_ceil = luma_sat_ceil_map[&unit_id];
            let chroma_ceil = chroma_sat_ceil_map.get(&unit_id).copied();
            let lsd_y = lsd_y_map[&unit_id];
            let lsd_c = lsd_c_map[&unit_id];
            let rolled_back = rolled_back_map[&unit_id];

            let run_changed = self.units[unit_id]
                .frozen_run_id
                .and_then(|id| frozen_run_changed.get(&id).copied())
                .unwrap_or(false);

            let is_converged = !run_changed
                && check_unit_converged_curves(
                    &self.units[unit_id],
                    Some(&eval.total_luma),
                    &eval.populated_luma,
                    eval.total_chroma.as_ref(),
                    &eval.populated_chroma,
                    &eff_luma,
                    eff_chroma.as_ref(),
                    &luma_ceil,
                    chroma_ceil.as_ref(),
                    lsd_y,
                    lsd_c,
                    self.refine.tolerance,
                );

            if is_converged {
                self.units[unit_id].converged = true;
                continue;
            }

            if self.units[unit_id].frozen_run_id.is_none() {
                self.update_fresh_unit_ar_from_specs(
                    unit_id,
                    eval.luma_meas_spec.as_deref(),
                    [
                        eval.chroma_meas_spec[0].as_deref(),
                        eval.chroma_meas_spec[1].as_deref(),
                    ],
                    scorer,
                )?;
            }

            let unit = &mut self.units[unit_id];
            let step_scale = unit.step_scale;
            unit.cmd_luma = update_diff_scaling_curve(
                &unit.target_luma,
                &unit.base_luma,
                &unit.cmd_luma,
                &eff_luma,
                &eval.fgs_luma,
                &eval.populated_luma,
                rolled_back,
                step_scale,
            );

            if let (Some(target_c), Some(cmd_c), Some(eff_c), Some(fgs_c)) =
                (unit.target_chroma, unit.cmd_chroma, eff_chroma, eval.fgs_chroma)
            {
                let base_c = unit.base_chroma.unwrap_or([[0.0; CURVE_KNOTS]; CHROMA_PLANES]);
                let mut next_c = cmd_c;
                for p in 0..CHROMA_PLANES {
                    next_c[p] = update_diff_scaling_curve(
                        &target_c[p],
                        &base_c[p],
                        &cmd_c[p],
                        &eff_c[p],
                        &fgs_c[p],
                        &eval.populated_chroma[p],
                        rolled_back,
                        step_scale,
                    );
                }
                unit.cmd_chroma = Some(next_c);
            }
        }

        Ok(build_pass_summary(pass, active_units, &self.units))
    }

    /// Final best-observed `FittedEntry` list and runs for writing the output IVF / table.
    pub fn finalize(&self) -> (Vec<FittedEntry>, Vec<GrainRun>) {
        let mut sigmas = SeedSigmas::new();
        let entries = self.build_entries(true, &mut sigmas);
        (entries, self.runs.clone())
    }

    fn build_entries(&self, use_best: bool, sigmas: &mut SeedSigmas) -> Vec<FittedEntry> {
        let mut entries = Vec::new();
        for unit in &self.units {
            let cmd_luma = if use_best {
                unit.best_state.cmd_luma
            } else {
                unit.cmd_luma
            };
            let cmd_chroma = if use_best {
                unit.best_state.cmd_chroma
            } else {
                unit.cmd_chroma
            };

            if let Some(run_id) = unit.frozen_run_id {
                let run_state = &self.frozen_runs[&run_id];
                let (seed, ar_coeffs, ar_shift, grain_scale_shift, chroma_coeffs) = if use_best {
                    (
                        run_state.best_state.seed,
                        run_state.best_state.ar_coeffs,
                        run_state.best_state.ar_shift,
                        run_state.best_state.grain_scale_shift,
                        run_state.best_state.chroma_coeffs.as_ref(),
                    )
                } else {
                    (
                        run_state.seed,
                        run_state.ar_coeffs,
                        run_state.ar_shift,
                        run_state.grain_scale_shift,
                        run_state.chroma_coeffs.as_ref(),
                    )
                };
                let entry = make_fitted_entry(
                    unit.first_frame,
                    unit.last_frame,
                    seed,
                    ar_coeffs,
                    ar_shift,
                    grain_scale_shift,
                    &cmd_luma,
                    chroma_coeffs.zip(cmd_chroma.as_ref()),
                    sigmas,
                );
                entries.push(entry);
            } else {
                let (ar_coeffs, ar_shift, grain_scale_shift, chroma_coeffs, pool) = if use_best {
                    (
                        unit.best_state.ar_coeffs,
                        unit.best_state.ar_shift,
                        unit.best_state.grain_scale_shift,
                        unit.best_state.chroma_coeffs.as_ref(),
                        unit.best_state.fresh_pool.as_slice(),
                    )
                } else {
                    (
                        unit.ar_coeffs,
                        unit.ar_shift,
                        unit.grain_scale_shift,
                        unit.chroma_coeffs.as_ref(),
                        unit.fresh_pool.as_slice(),
                    )
                };

                for frame in unit.first_frame..=unit.last_frame {
                    let seed = pool[(frame as usize) % pool.len()];
                    let entry = make_fitted_entry(
                        frame,
                        frame,
                        seed,
                        ar_coeffs,
                        ar_shift,
                        grain_scale_shift,
                        &cmd_luma,
                        chroma_coeffs.zip(cmd_chroma.as_ref()),
                        sigmas,
                    );
                    entries.push(entry);
                }
            }
        }
        entries
    }

    /// Processes `nl4d` measurements from `pass`, updating scaling curves, AR spectra, seeds,
    /// convergence flags, and best-observed snapshots.
    pub fn apply_pass_measurements(
        &mut self,
        pass: u32,
        measurements: &[UnitMeasurement],
        scorer: &mut dyn SeedScorer,
    ) -> Result<PassSummary, anyhow::Error> {
        let active_units = measurements.len();
        let mut parsed_map: HashMap<usize, ParsedMeasurement> = HashMap::with_capacity(measurements.len());
        let mut measured_frozen_runs: Vec<FrozenGroupKey> = Vec::new();

        // 1. Aggregate multi-chunk measurements and handle unmeasurable units on Pass 1.
        for m in measurements {
            let Some(unit) = self.units.get_mut(m.unit_id) else {
                continue;
            };
            let parsed = parse_unit_measurement(m, &self.edges);

            unit.latest_luma_table = Some(parsed.luma_table.clone());
            unit.latest_luma_sigmas = parsed.luma_sigmas.clone();
            if let Some(chroma_tables) = &parsed.chroma_tables {
                unit.latest_chroma_tables = Some(chroma_tables.clone());
                unit.latest_chroma_sigmas = parsed.chroma_sigmas.clone();
            }

            let unmeasurable =
                parsed.luma_sigmas.is_empty() || !parsed.populated_luma.iter().any(|&populated| populated);
            if pass == 1 && unmeasurable {
                unit.converged = true;
                unit.latest_error = Some(0.0);
                continue;
            }

            if let Some(run_id) = unit.frozen_run_id
                && !measured_frozen_runs.contains(&run_id)
            {
                measured_frozen_runs.push(run_id);
            }
            parsed_map.insert(m.unit_id, parsed);
        }

        // 2. Compute actual delivered sigma_eff, rendered AR spectra S_cmd^(t), error E^(pass)(u),
        //    best-state updates, and regression rollback BEFORE Step 3 mutates frozen runs.
        let mut eff_luma_map: HashMap<usize, [f64; CURVE_KNOTS]> = HashMap::new();
        let mut eff_chroma_map: HashMap<usize, [[f64; CURVE_KNOTS]; CHROMA_PLANES]> = HashMap::new();
        let mut luma_sat_ceil_map: HashMap<usize, [bool; CURVE_KNOTS]> = HashMap::new();
        let mut chroma_sat_ceil_map: HashMap<usize, [[bool; CURVE_KNOTS]; CHROMA_PLANES]> = HashMap::new();
        let mut lsd_y_map: HashMap<usize, Option<f64>> = HashMap::new();
        let mut lsd_c_map: HashMap<usize, [Option<f64>; CHROMA_PLANES]> = HashMap::new();
        let mut rendered_luma_spec_map: HashMap<usize, Vec<f64>> = HashMap::new();
        let mut rendered_chroma_spec_map: HashMap<usize, Option<[Vec<f64>; CHROMA_PLANES]>> = HashMap::new();

        for (&unit_id, parsed) in &parsed_map {
            let unit = &self.units[unit_id];
            let (eff_luma, eff_chroma, luma_ceil, chroma_ceil) =
                compute_delivered_eff(unit, &self.frozen_runs, &mut self.sigmas);

            let rendered_luma_w = unit
                .frozen_run_id
                .map(|id| self.frozen_runs[&id].luma_weights)
                .unwrap_or(unit.luma_weights);
            rendered_luma_spec_map.insert(unit_id, normalized_ar_spectrum(&rendered_luma_w));

            let rendered_chroma_w = unit
                .frozen_run_id
                .and_then(|id| self.frozen_runs[&id].chroma_weights)
                .or(unit.chroma_weights);
            rendered_chroma_spec_map.insert(
                unit_id,
                rendered_chroma_w.map(|[cb, cr]| [normalized_ar_spectrum(&cb), normalized_ar_spectrum(&cr)]),
            );

            let lsd_y = parsed.luma_meas_spec.as_ref().map(|meas_spec| {
                let target_spec = unit
                    .frozen_run_id
                    .map(|id| self.frozen_runs[&id].target_luma_spec.as_slice())
                    .unwrap_or(unit.target_luma_spec.as_slice());
                log_spectral_distance(meas_spec, target_spec)
            });

            let mut lsd_c = [None, None];
            if let Some(target_c_specs) = unit
                .frozen_run_id
                .and_then(|id| self.frozen_runs[&id].target_chroma_spec.as_ref())
                .or(unit.target_chroma_spec.as_ref())
            {
                for p in 0..CHROMA_PLANES {
                    if let Some(meas_spec) = &parsed.chroma_meas_spec[p] {
                        lsd_c[p] = Some(log_spectral_distance(meas_spec, &target_c_specs[p]));
                    }
                }
            }

            let error = compute_scalar_error(unit, parsed, lsd_y, lsd_c);
            let unit_mut = &mut self.units[unit_id];
            unit_mut.latest_error = Some(error);
            if error <= unit_mut.best_error {
                unit_mut.best_error = error;
                unit_mut.best_state = unit_mut.snapshot();
            } else if error > REGRESSION_FACTOR * unit_mut.best_error {
                let best = unit_mut.best_state.clone();
                unit_mut.restore(&best);
                unit_mut.step_scale = (unit_mut.step_scale * 0.5).max(0.125);
            }

            eff_luma_map.insert(unit_id, eff_luma);
            if let Some(ec) = eff_chroma {
                eff_chroma_map.insert(unit_id, ec);
            }
            luma_sat_ceil_map.insert(unit_id, luma_ceil);
            if let Some(cc) = chroma_ceil {
                chroma_sat_ceil_map.insert(unit_id, cc);
            }
            lsd_y_map.insert(unit_id, lsd_y);
            lsd_c_map.insert(unit_id, lsd_c);
        }

        // Update best-observed frozen-run AR/seed snapshot from aggregate error across its segments.
        measured_frozen_runs.sort_unstable();
        for &run_id in &measured_frozen_runs {
            let mut err_sum = 0.0f64;
            let mut err_cnt = 0usize;
            for unit in &self.units {
                if unit.frozen_run_id == Some(run_id)
                    && let Some(e) = unit.latest_error
                    && e.is_finite()
                {
                    err_sum += e;
                    err_cnt += 1;
                }
            }
            if err_cnt > 0
                && let Some(rs) = self.frozen_runs.get_mut(&run_id)
            {
                let run_error = err_sum / err_cnt as f64;
                if run_error <= rs.best_run_error {
                    rs.best_run_error = run_error;
                    rs.best_state = rs.snapshot();
                }
            }
        }

        // 3. Frozen-run pooled AR refinement, directional anomaly seed blacklisting, and reopening.
        let mut frozen_run_changed: HashMap<FrozenGroupKey, bool> = HashMap::new();
        for run_id in measured_frozen_runs {
            let changed = self.update_frozen_run(run_id, scorer)?;
            frozen_run_changed.insert(run_id, changed);
            if changed {
                for unit in &mut self.units {
                    if unit.frozen_run_id == Some(run_id) {
                        let rs = &self.frozen_runs[&run_id];
                        unit.ar_coeffs = rs.ar_coeffs;
                        unit.luma_weights = rs.luma_weights;
                        unit.ar_shift = rs.ar_shift;
                        unit.grain_scale_shift = rs.grain_scale_shift;
                        if unit.target_chroma.is_some() {
                            unit.chroma_coeffs = rs.chroma_coeffs;
                            unit.chroma_weights = rs.chroma_weights;
                        }
                        unit.converged = false;
                    }
                }
            }
        }

        // 4. Per-unit convergence check, fresh AR update, and scaling update.
        let mut unit_ids: Vec<usize> = parsed_map.keys().copied().collect();
        unit_ids.sort_unstable();
        for unit_id in unit_ids {
            let parsed = &parsed_map[&unit_id];
            let eff_luma = eff_luma_map[&unit_id];
            let eff_chroma = eff_chroma_map.get(&unit_id).copied();
            let luma_ceil = luma_sat_ceil_map[&unit_id];
            let chroma_ceil = chroma_sat_ceil_map.get(&unit_id).copied();
            let lsd_y = lsd_y_map[&unit_id];
            let lsd_c = lsd_c_map[&unit_id];

            let run_changed = self.units[unit_id]
                .frozen_run_id
                .and_then(|id| frozen_run_changed.get(&id).copied())
                .unwrap_or(false);

            let is_converged = !run_changed
                && check_unit_converged(
                    &self.units[unit_id],
                    parsed,
                    &eff_luma,
                    eff_chroma.as_ref(),
                    &luma_ceil,
                    chroma_ceil.as_ref(),
                    lsd_y,
                    lsd_c,
                    self.refine.tolerance,
                );

            if is_converged {
                self.units[unit_id].converged = true;
                continue;
            }

            // Use the rendered spectrum S_cmd^(t) snapshotted BEFORE Step 3 / fresh AR update.
            let rendered_luma_spec = rendered_luma_spec_map
                .remove(&unit_id)
                .expect("rendered luma spectrum snapshotted");
            let ar_lsd_cmd_luma = self.units[unit_id]
                .prev_cmd_luma_spec
                .as_ref()
                .map_or(0.0, |prev| log_spectral_distance(&rendered_luma_spec, prev));

            let rendered_chroma_spec = rendered_chroma_spec_map
                .remove(&unit_id)
                .expect("rendered chroma spectrum snapshotted");
            let ar_lsd_cmd_chroma = match (
                rendered_chroma_spec.as_ref(),
                self.units[unit_id].prev_cmd_chroma_spec.as_ref(),
            ) {
                (Some([cb, cr]), Some([pcb, pcr])) => {
                    [log_spectral_distance(cb, pcb), log_spectral_distance(cr, pcr)]
                },
                _ => [0.0, 0.0],
            };

            // Fresh-unit AR update (Y, and Cb/Cr if chroma) + joint reconciliation + fresh pool refresh.
            if self.units[unit_id].frozen_run_id.is_none() {
                self.update_fresh_unit_ar(unit_id, parsed, scorer)?;
            }

            // Scaling curve updates (luma and chroma).
            let unit = &mut self.units[unit_id];
            let step_scale = unit.step_scale;
            if let Some(meas_luma) = parsed.meas_luma {
                unit.cmd_luma = update_scaling_curve(
                    pass,
                    &unit.target_luma,
                    &unit.cmd_luma,
                    &eff_luma,
                    &meas_luma,
                    &parsed.populated_luma,
                    unit.prev_eff_luma.as_ref(),
                    unit.prev_meas_luma.as_ref(),
                    ar_lsd_cmd_luma,
                    step_scale,
                );
                unit.prev_eff_luma = Some(eff_luma);
                unit.prev_meas_luma = Some(meas_luma);
            }

            if let (Some(target_c), Some(cmd_c), Some(eff_c), Some(meas_c)) = (
                unit.target_chroma,
                unit.cmd_chroma,
                eff_chroma,
                parsed.meas_chroma,
            ) {
                let mut next_c = cmd_c;
                for p in 0..CHROMA_PLANES {
                    next_c[p] = update_scaling_curve(
                        pass,
                        &target_c[p],
                        &cmd_c[p],
                        &eff_c[p],
                        &meas_c[p],
                        &parsed.populated_chroma[p],
                        unit.prev_eff_chroma.as_ref().map(|e| &e[p]),
                        unit.prev_meas_chroma.as_ref().map(|m| &m[p]),
                        ar_lsd_cmd_chroma[p],
                        step_scale,
                    );
                }
                unit.cmd_chroma = Some(next_c);
                unit.prev_eff_chroma = Some(eff_c);
                unit.prev_meas_chroma = Some(meas_c);
            }

            unit.prev_cmd_luma_spec = Some(rendered_luma_spec);
            unit.prev_cmd_chroma_spec = rendered_chroma_spec;
        }

        // 5. Build PassSummary.
        Ok(build_pass_summary(pass, active_units, &self.units))
    }

    fn update_fresh_unit_ar(
        &mut self,
        unit_id: usize,
        parsed: &ParsedMeasurement,
        scorer: &mut dyn SeedScorer,
    ) -> Result<(), anyhow::Error> {
        self.update_fresh_unit_ar_from_specs(
            unit_id,
            parsed.luma_meas_spec.as_deref(),
            [
                parsed.chroma_meas_spec[0].as_deref(),
                parsed.chroma_meas_spec[1].as_deref(),
            ],
            scorer,
        )
    }

    fn update_fresh_unit_ar_from_specs(
        &mut self,
        unit_id: usize,
        luma_meas_spec: Option<&[f64]>,
        chroma_meas_spec: [Option<&[f64]>; CHROMA_PLANES],
        scorer: &mut dyn SeedScorer,
    ) -> Result<(), anyhow::Error> {
        let unit = &self.units[unit_id];
        let eta = AR_ETA * unit.step_scale;
        let luma_active = curve_median_val(&unit.cmd_luma) >= 0.25 * curve_median_val(&unit.target_luma);
        let next_luma_w = if luma_active && let Some(meas_spec) = luma_meas_spec {
            spectral_ratio_ar_update(&unit.luma_weights, &unit.target_luma_spec, meas_spec, eta)
                .unwrap_or(unit.luma_weights)
        } else {
            unit.luma_weights
        };

        let next_chroma_w = if let (Some(target_c), Some(cmd_c), Some(cur_cw), Some(target_cs)) = (
            unit.target_chroma,
            unit.cmd_chroma,
            unit.chroma_weights,
            unit.target_chroma_spec.as_ref(),
        ) {
            let mut updated = cur_cw;
            for p in 0..CHROMA_PLANES {
                let c_active = curve_median_val(&cmd_c[p]) >= 0.25 * curve_median_val(&target_c[p]);
                if c_active
                    && let Some(meas_spec) = chroma_meas_spec[p]
                    && let Some(w) = spectral_ratio_ar_update(&cur_cw[p], &target_cs[p], meas_spec, eta)
                {
                    updated[p] = w;
                }
            }
            Some(updated)
        } else {
            None
        };

        let luma_t = curve_targets(&unit.cmd_luma);
        let reconciled = if let (Some(cw), Some(cmd_c)) = (next_chroma_w, unit.cmd_chroma) {
            let cb_t = curve_targets(&cmd_c[0]);
            let cr_t = curve_targets(&cmd_c[1]);
            reconcile_ar_and_shift(&next_luma_w, &luma_t, Some([(&cw[0], &cb_t), (&cw[1], &cr_t)]))
        } else {
            reconcile_ar_and_shift(&next_luma_w, &luma_t, None)
        };

        let new_chroma_coeffs = reconciled.chroma.map(|[(cb, _), (cr, _)]| [cb, cr]);
        let new_chroma_weights = reconciled.chroma.map(|[(_, cb_w), (_, cr_w)]| [cb_w, cr_w]);
        let ar_changed = reconciled.luma_coeffs != unit.ar_coeffs
            || reconciled.ar_shift != unit.ar_shift
            || reconciled.grain_scale_shift != unit.grain_scale_shift
            || new_chroma_coeffs != unit.chroma_coeffs;

        let new_pool = if ar_changed {
            let mask = chroma_pass_mask(
                new_chroma_coeffs.as_ref(),
                reconciled.ar_shift,
                reconciled.grain_scale_shift,
                &mut self.chroma_cache,
            );
            Some(self.scores.vetted_fresh_pool(
                &reconciled.luma_coeffs,
                reconciled.ar_shift,
                reconciled.grain_scale_shift,
                mask.as_ref().map(|m| m.as_slice()),
                scorer,
            )?)
        } else {
            None
        };

        let unit = &mut self.units[unit_id];
        unit.luma_weights = reconciled.luma_weights;
        unit.ar_coeffs = reconciled.luma_coeffs;
        unit.ar_shift = reconciled.ar_shift;
        unit.grain_scale_shift = reconciled.grain_scale_shift;
        unit.chroma_coeffs = new_chroma_coeffs;
        unit.chroma_weights = new_chroma_weights;
        if let Some(pool) = new_pool {
            unit.fresh_pool = pool;
        }
        Ok(())
    }

    fn update_frozen_run(
        &mut self,
        run_id: FrozenGroupKey,
        scorer: &mut dyn SeedScorer,
    ) -> Result<bool, anyhow::Error> {
        // Pool latest measurements across ALL segments of `run_id`.
        let mut pooled_luma = TableSums::zeroed();
        let mut pooled_luma_sigmas = Vec::new();
        let mut pooled_chroma = [TableSums::zeroed(), TableSums::zeroed()];
        let mut pooled_chroma_sigmas: [Vec<f64>; CHROMA_PLANES] = [Vec::new(), Vec::new()];
        let mut max_luma_cmd = [0.0f64; CURVE_KNOTS];
        let mut max_cb_cmd = [0.0f64; CURVE_KNOTS];
        let mut max_cr_cmd = [0.0f64; CURVE_KNOTS];
        let mut has_chroma = false;
        let mut any_luma_active = false;
        let mut any_chroma_active = [false; CHROMA_PLANES];
        let mut min_step_scale = 1.0f64;

        for unit in &self.units {
            if unit.frozen_run_id != Some(run_id) {
                continue;
            }
            min_step_scale = min_step_scale.min(unit.step_scale);
            if curve_median_val(&unit.cmd_luma) >= 0.25 * curve_median_val(&unit.target_luma) {
                any_luma_active = true;
            }
            for (slot, &v) in max_luma_cmd.iter_mut().zip(&unit.cmd_luma) {
                *slot = slot.max(v);
            }
            if let Some(tbl) = &unit.latest_luma_table {
                pooled_luma.add(tbl);
            }
            pooled_luma_sigmas.extend_from_slice(&unit.latest_luma_sigmas);

            if let (Some(tc), Some(cc)) = (unit.target_chroma, unit.cmd_chroma) {
                has_chroma = true;
                for p in 0..CHROMA_PLANES {
                    if curve_median_val(&cc[p]) >= 0.25 * curve_median_val(&tc[p]) {
                        any_chroma_active[p] = true;
                    }
                }
                for (slot, &v) in max_cb_cmd.iter_mut().zip(&cc[0]) {
                    *slot = slot.max(v);
                }
                for (slot, &v) in max_cr_cmd.iter_mut().zip(&cc[1]) {
                    *slot = slot.max(v);
                }
            }
            if let Some(ct) = &unit.latest_chroma_tables {
                for p in 0..CHROMA_PLANES {
                    pooled_chroma[p].add(&ct[p]);
                    pooled_chroma_sigmas[p].extend_from_slice(&unit.latest_chroma_sigmas[p]);
                }
            }
        }

        let Some(run_state) = self.frozen_runs.get(&run_id).cloned() else {
            return Ok(false);
        };

        let mut seed_blacklisted = false;
        let mut new_blacklist = run_state.blacklisted_seeds.clone();

        let pooled_luma_record =
            slice_median(&pooled_luma_sigmas).and_then(|med| pooled_record(&pooled_luma, med, &self.edges));

        // Closed-loop directional anomaly check on pooled luma autocovariance.
        if any_luma_active && let Some(ref rec) = pooled_luma_record {
            let meas_hv = hv_lag_ratio(rec);
            let target_hv = run_state.target_luma_hv_ratio;
            let distortion = (meas_hv / target_hv).max(target_hv / meas_hv);
            if distortion.is_finite() && distortion > ANOMALY_HV_RATIO_LIMIT {
                if !new_blacklist.contains(&run_state.seed) {
                    new_blacklist.push(run_state.seed);
                }
                seed_blacklisted = true;
            }
        }

        let eta = AR_ETA * min_step_scale;
        let next_luma_w = if any_luma_active
            && let Some(ref rec) = pooled_luma_record
            && let Some(meas_spec) = spectrum_from_record(rec)
            && log_spectral_distance(&meas_spec, &run_state.target_luma_spec) > AR_LSD_TOL
        {
            spectral_ratio_ar_update(
                &run_state.luma_weights,
                &run_state.target_luma_spec,
                &meas_spec,
                eta,
            )
            .unwrap_or(run_state.luma_weights)
        } else {
            run_state.luma_weights
        };

        let next_chroma_w = if has_chroma
            && let (Some(cur_cw), Some(target_cs)) =
                (run_state.chroma_weights, run_state.target_chroma_spec.as_ref())
        {
            let mut updated = cur_cw;
            for p in 0..CHROMA_PLANES {
                if any_chroma_active[p]
                    && let Some(med) = slice_median(&pooled_chroma_sigmas[p])
                    && let Some(rec) = pooled_record(&pooled_chroma[p], med, &self.edges)
                    && let Some(meas_spec) = spectrum_from_record(&rec)
                    && log_spectral_distance(&meas_spec, &target_cs[p]) > AR_LSD_TOL
                    && let Some(w) = spectral_ratio_ar_update(&cur_cw[p], &target_cs[p], &meas_spec, eta)
                {
                    updated[p] = w;
                }
            }
            Some(updated)
        } else {
            run_state.chroma_weights
        };

        let luma_t = curve_targets(&max_luma_cmd);
        let reconciled = if has_chroma && let Some(cw) = next_chroma_w {
            let cb_t = curve_targets(&max_cb_cmd);
            let cr_t = curve_targets(&max_cr_cmd);
            reconcile_ar_and_shift(&next_luma_w, &luma_t, Some([(&cw[0], &cb_t), (&cw[1], &cr_t)]))
        } else {
            reconcile_ar_and_shift(&next_luma_w, &luma_t, None)
        };

        let new_chroma_coeffs = reconciled.chroma.map(|[(cb, _), (cr, _)]| [cb, cr]);
        let new_chroma_weights = reconciled.chroma.map(|[(_, cb_w), (_, cr_w)]| [cb_w, cr_w]);
        let ar_changed = reconciled.luma_coeffs != run_state.ar_coeffs
            || reconciled.ar_shift != run_state.ar_shift
            || reconciled.grain_scale_shift != run_state.grain_scale_shift
            || new_chroma_coeffs != run_state.chroma_coeffs;

        let mut new_seed = run_state.seed;
        if seed_blacklisted || ar_changed {
            let mask = chroma_pass_mask(
                new_chroma_coeffs.as_ref(),
                reconciled.ar_shift,
                reconciled.grain_scale_shift,
                &mut self.chroma_cache,
            );
            let mut held_by_others: Vec<u16> = self
                .frozen_runs
                .iter()
                .filter(|&(&other_id, _)| other_id != run_id)
                .map(|(_, st)| st.seed)
                .collect();
            held_by_others.extend_from_slice(&new_blacklist);

            // Keep current seed if not blacklisted and still passes under new weights.
            let keep_current = !seed_blacklisted
                && self.seed_still_passes(
                    run_state.seed,
                    &reconciled.luma_coeffs,
                    reconciled.ar_shift,
                    reconciled.grain_scale_shift,
                    mask.as_ref().map(|m| m.as_slice()),
                    scorer,
                )?;

            if !keep_current {
                new_seed = self.pick_frozen_seed(
                    &reconciled.luma_coeffs,
                    reconciled.ar_shift,
                    reconciled.grain_scale_shift,
                    &held_by_others,
                    &new_blacklist,
                    mask.as_ref().map(|m| m.as_slice()),
                    scorer,
                )?;
            }
        }

        let seed_changed = new_seed != run_state.seed;
        let changed = ar_changed || seed_changed;

        let rs = self.frozen_runs.get_mut(&run_id).expect("frozen run exists");
        rs.ar_coeffs = reconciled.luma_coeffs;
        rs.luma_weights = reconciled.luma_weights;
        rs.chroma_coeffs = new_chroma_coeffs;
        rs.chroma_weights = new_chroma_weights;
        rs.ar_shift = reconciled.ar_shift;
        rs.grain_scale_shift = reconciled.grain_scale_shift;
        rs.seed = new_seed;
        rs.blacklisted_seeds = new_blacklist;

        Ok(changed)
    }

    fn update_frozen_run_diff(
        &mut self,
        run_id: FrozenGroupKey,
        scorer: &mut dyn SeedScorer,
    ) -> Result<bool, anyhow::Error> {
        let mut luma_cov_sum = [0.0f64; LAG_COUNT];
        let mut luma_weight_sum = 0.0f64;
        let mut chroma_cov_sum = [[0.0f64; LAG_COUNT]; CHROMA_PLANES];
        let mut chroma_weight_sum = [0.0f64; CHROMA_PLANES];
        let mut max_luma_cmd = [0.0f64; CURVE_KNOTS];
        let mut max_cb_cmd = [0.0f64; CURVE_KNOTS];
        let mut max_cr_cmd = [0.0f64; CURVE_KNOTS];
        let mut has_chroma = false;
        let mut min_step_scale = 1.0f64;

        for unit in &self.units {
            if unit.frozen_run_id != Some(run_id) {
                continue;
            }
            min_step_scale = min_step_scale.min(unit.step_scale);
            for (slot, &v) in max_luma_cmd.iter_mut().zip(&unit.cmd_luma) {
                *slot = slot.max(v);
            }
            let luma_active = curve_median_val(&unit.cmd_luma) >= 0.25 * curve_median_val(&unit.target_luma);
            if luma_active && let Some((cov, px)) = unit.latest_luma_autocov {
                for l in 0..LAG_COUNT {
                    luma_cov_sum[l] += cov[l] * px;
                }
                luma_weight_sum += px;
            }

            if let (Some(tc), Some(cc)) = (unit.target_chroma, unit.cmd_chroma) {
                has_chroma = true;
                for (slot, &v) in max_cb_cmd.iter_mut().zip(&cc[0]) {
                    *slot = slot.max(v);
                }
                for (slot, &v) in max_cr_cmd.iter_mut().zip(&cc[1]) {
                    *slot = slot.max(v);
                }
                for p in 0..CHROMA_PLANES {
                    let c_active = curve_median_val(&cc[p]) >= 0.25 * curve_median_val(&tc[p]);
                    if c_active && let Some((cov, px)) = unit.latest_chroma_autocov[p] {
                        for l in 0..LAG_COUNT {
                            chroma_cov_sum[p][l] += cov[l] * px;
                        }
                        chroma_weight_sum[p] += px;
                    }
                }
            }
        }

        let Some(run_state) = self.frozen_runs.get(&run_id).cloned() else {
            return Ok(false);
        };

        let pooled_luma_cov =
            (luma_weight_sum >= MIN_AR_PIXELS).then(|| luma_cov_sum.map(|v| v / luma_weight_sum));

        let mut seed_blacklisted = false;
        let mut new_blacklist = run_state.blacklisted_seeds.clone();

        if let Some(ref cov) = pooled_luma_cov {
            let meas_hv = hv_lag_ratio(cov);
            let target_hv = run_state.target_luma_hv_ratio;
            let distortion = (meas_hv / target_hv).max(target_hv / meas_hv);
            if distortion.is_finite() && distortion > ANOMALY_HV_RATIO_LIMIT {
                if !new_blacklist.contains(&run_state.seed) {
                    new_blacklist.push(run_state.seed);
                }
                seed_blacklisted = true;
            }
        }

        let eta = AR_ETA * min_step_scale;
        let next_luma_w = if let Some(ref cov) = pooled_luma_cov
            && let Some(meas_spec) = spectrum_from_unbiased_autocov(cov)
            && log_spectral_distance(&meas_spec, &run_state.target_luma_spec) > AR_LSD_TOL
        {
            spectral_ratio_ar_update(
                &run_state.luma_weights,
                &run_state.target_luma_spec,
                &meas_spec,
                eta,
            )
            .unwrap_or(run_state.luma_weights)
        } else {
            run_state.luma_weights
        };

        let next_chroma_w = if has_chroma
            && let (Some(cur_cw), Some(target_cs)) =
                (run_state.chroma_weights, run_state.target_chroma_spec.as_ref())
        {
            let mut updated = cur_cw;
            for p in 0..CHROMA_PLANES {
                if chroma_weight_sum[p] >= MIN_AR_PIXELS {
                    let cov = chroma_cov_sum[p].map(|v| v / chroma_weight_sum[p]);
                    if let Some(meas_spec) = spectrum_from_unbiased_autocov(&cov)
                        && log_spectral_distance(&meas_spec, &target_cs[p]) > AR_LSD_TOL
                        && let Some(w) = spectral_ratio_ar_update(&cur_cw[p], &target_cs[p], &meas_spec, eta)
                    {
                        updated[p] = w;
                    }
                }
            }
            Some(updated)
        } else {
            run_state.chroma_weights
        };

        let luma_t = curve_targets(&max_luma_cmd);
        let reconciled = if has_chroma && let Some(cw) = next_chroma_w {
            let cb_t = curve_targets(&max_cb_cmd);
            let cr_t = curve_targets(&max_cr_cmd);
            reconcile_ar_and_shift(&next_luma_w, &luma_t, Some([(&cw[0], &cb_t), (&cw[1], &cr_t)]))
        } else {
            reconcile_ar_and_shift(&next_luma_w, &luma_t, None)
        };

        let new_chroma_coeffs = reconciled.chroma.map(|[(cb, _), (cr, _)]| [cb, cr]);
        let new_chroma_weights = reconciled.chroma.map(|[(_, cb_w), (_, cr_w)]| [cb_w, cr_w]);
        let ar_changed = reconciled.luma_coeffs != run_state.ar_coeffs
            || reconciled.ar_shift != run_state.ar_shift
            || reconciled.grain_scale_shift != run_state.grain_scale_shift
            || new_chroma_coeffs != run_state.chroma_coeffs;

        let mut new_seed = run_state.seed;
        if seed_blacklisted || ar_changed {
            let mask = chroma_pass_mask(
                new_chroma_coeffs.as_ref(),
                reconciled.ar_shift,
                reconciled.grain_scale_shift,
                &mut self.chroma_cache,
            );
            let mut held_by_others: Vec<u16> = self
                .frozen_runs
                .iter()
                .filter(|&(&other_id, _)| other_id != run_id)
                .map(|(_, st)| st.seed)
                .collect();
            held_by_others.extend_from_slice(&new_blacklist);

            let keep_current = !seed_blacklisted
                && self.seed_still_passes(
                    run_state.seed,
                    &reconciled.luma_coeffs,
                    reconciled.ar_shift,
                    reconciled.grain_scale_shift,
                    mask.as_ref().map(|m| m.as_slice()),
                    scorer,
                )?;

            if !keep_current {
                new_seed = self.pick_frozen_seed(
                    &reconciled.luma_coeffs,
                    reconciled.ar_shift,
                    reconciled.grain_scale_shift,
                    &held_by_others,
                    &new_blacklist,
                    mask.as_ref().map(|m| m.as_slice()),
                    scorer,
                )?;
            }
        }

        let seed_changed = new_seed != run_state.seed;
        let changed = ar_changed || seed_changed;

        let rs = self.frozen_runs.get_mut(&run_id).expect("frozen run exists");
        rs.ar_coeffs = reconciled.luma_coeffs;
        rs.luma_weights = reconciled.luma_weights;
        rs.chroma_coeffs = new_chroma_coeffs;
        rs.chroma_weights = new_chroma_weights;
        rs.ar_shift = reconciled.ar_shift;
        rs.grain_scale_shift = reconciled.grain_scale_shift;
        rs.seed = new_seed;
        rs.blacklisted_seeds = new_blacklist;

        Ok(changed)
    }

    fn seed_still_passes(
        &mut self,
        seed: u16,
        coeffs: &[i32; AR_COEFFS],
        ar_shift: u32,
        grain_scale_shift: u32,
        chroma_mask: Option<&[bool]>,
        scorer: &mut dyn SeedScorer,
    ) -> Result<bool, anyhow::Error> {
        self.scores
            .seed_passes(seed, coeffs, ar_shift, grain_scale_shift, chroma_mask, scorer)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "forwards reconciled AR keys, exclusions, and scorer to SeedScores::calmest"
    )]
    fn pick_frozen_seed(
        &mut self,
        coeffs: &[i32; AR_COEFFS],
        ar_shift: u32,
        grain_scale_shift: u32,
        excluded: &[u16],
        blacklist: &[u16],
        chroma_mask: Option<&[bool]>,
        scorer: &mut dyn SeedScorer,
    ) -> Result<u16, anyhow::Error> {
        if let Some(seed) =
            self.scores
                .calmest(coeffs, ar_shift, grain_scale_shift, excluded, chroma_mask, scorer)?
        {
            return Ok(seed);
        }
        if let Some(seed) = self.scores.calmest(
            coeffs,
            ar_shift,
            grain_scale_shift,
            blacklist,
            chroma_mask,
            scorer,
        )? {
            return Ok(seed);
        }
        Ok(self
            .scores
            .calmest(coeffs, ar_shift, grain_scale_shift, &[], chroma_mask, scorer)?
            .expect("FGSE_SEEDS is non-empty"))
    }
}

struct ParsedMeasurement {
    luma_table: TableSums,
    luma_sigmas: Vec<f64>,
    meas_luma: Option<[f64; CURVE_KNOTS]>,
    populated_luma: [bool; CURVE_KNOTS],
    luma_meas_spec: Option<Vec<f64>>,
    chroma_tables: Option<[TableSums; CHROMA_PLANES]>,
    chroma_sigmas: [Vec<f64>; CHROMA_PLANES],
    meas_chroma: Option<[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    populated_chroma: [[bool; CURVE_KNOTS]; CHROMA_PLANES],
    chroma_meas_spec: [Option<Vec<f64>>; CHROMA_PLANES],
}

fn parse_unit_measurement(m: &UnitMeasurement, edges: &[f32]) -> ParsedMeasurement {
    let mut luma_table = TableSums::zeroed();
    let mut luma_sigmas = Vec::new();
    let mut luma_curves = Vec::new();
    for chunk in &m.luma_chunks {
        luma_table.add(&chunk.summed_table());
        let (s, c) = chunk_luma_sigmas(chunk);
        luma_sigmas.extend(s);
        luma_curves.extend(c);
    }

    let meas_luma = guarded_curve_median(&luma_curves, &luma_sigmas);
    let luma_meas_spec = slice_median(&luma_sigmas)
        .and_then(|med| pooled_record(&luma_table, med, edges))
        .and_then(|rec| spectrum_from_record(&rec));

    let hist_total: u64 = m.luma_histogram.iter().sum();
    let mut knot_hist_ok = [false; CURVE_KNOTS];
    if hist_total > 0 {
        for (k, &luma) in CURVE_LUMA_KNOTS.iter().enumerate() {
            let lo = usize::from(luma.saturating_sub(32));
            let hi = usize::from(luma.saturating_add(32));
            let count: u64 = m.luma_histogram[lo..=hi].iter().sum();
            knot_hist_ok[k] = (count as f64 / hist_total as f64) >= MIN_KNOT_FRAC;
        }
    }

    let mut populated_luma = [false; CURVE_KNOTS];
    if let Some(ml) = meas_luma {
        for k in 0..CURVE_KNOTS {
            populated_luma[k] = knot_hist_ok[k] && ml[k].is_finite() && ml[k] > 0.0;
        }
    }

    let (chroma_tables, chroma_sigmas, meas_chroma, populated_chroma, chroma_meas_spec) =
        if !m.chroma_chunks.is_empty() {
            let mut tables = [TableSums::zeroed(), TableSums::zeroed()];
            let mut sigmas = [Vec::new(), Vec::new()];
            let mut curves = [Vec::new(), Vec::new()];
            for chunk in &m.chroma_chunks {
                for (p, table) in tables.iter_mut().enumerate() {
                    table.add(&chunk.summed_chroma_table(p));
                }
                let (frames, _) = chunk.frame_sigma.as_chunks::<CHROMA_SIGMA_LEN>();
                for frame in frames {
                    for p in 0..CHROMA_PLANES {
                        let s = f64::from(frame[p]);
                        let start = CHROMA_PLANES + p * CURVE_KNOTS;
                        let mut c = [0.0f64; CURVE_KNOTS];
                        for (slot, &v) in c.iter_mut().zip(&frame[start..start + CURVE_KNOTS]) {
                            *slot = f64::from(v);
                        }
                        let s_pos = s.is_finite() && s > 0.0;
                        let c_pos = c.iter().all(|v| v.is_finite()) && c.iter().any(|&v| v > 0.0);
                        if s_pos {
                            sigmas[p].push(s);
                        }
                        if s_pos || c_pos {
                            curves[p].push(c);
                        }
                    }
                }
            }
            let cb_med = guarded_curve_median(&curves[0], &sigmas[0]);
            let cr_med = guarded_curve_median(&curves[1], &sigmas[1]);
            let meas_c = cb_med.zip(cr_med).map(|(cb, cr)| [cb, cr]);
            let mut pop_c = [[false; CURVE_KNOTS]; CHROMA_PLANES];
            if let Some(mc) = meas_c {
                for p in 0..CHROMA_PLANES {
                    for k in 0..CURVE_KNOTS {
                        pop_c[p][k] = knot_hist_ok[k] && mc[p][k].is_finite() && mc[p][k] > 0.0;
                    }
                }
            }
            let mut specs = [None, None];
            for p in 0..CHROMA_PLANES {
                specs[p] = slice_median(&sigmas[p])
                    .and_then(|med| pooled_record(&tables[p], med, edges))
                    .and_then(|rec| spectrum_from_record(&rec));
            }
            (Some(tables), sigmas, meas_c, pop_c, specs)
        } else {
            (
                None,
                [Vec::new(), Vec::new()],
                None,
                [[false; CURVE_KNOTS]; 2],
                [None, None],
            )
        };

    ParsedMeasurement {
        luma_table,
        luma_sigmas,
        meas_luma,
        populated_luma,
        luma_meas_spec,
        chroma_tables,
        chroma_sigmas,
        meas_chroma,
        populated_chroma,
        chroma_meas_spec,
    }
}

#[expect(
    clippy::type_complexity,
    reason = "internal helper returning delivered luma/chroma sigma curves and ceiling flags"
)]
fn compute_delivered_eff(
    unit: &TargetUnit,
    frozen_runs: &HashMap<FrozenGroupKey, FrozenRunState>,
    sigmas: &mut SeedSigmas,
) -> (
    [f64; CURVE_KNOTS],
    Option<[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    [bool; CURVE_KNOTS],
    Option<[[bool; CURVE_KNOTS]; CHROMA_PLANES]>,
) {
    if let Some(run_id) = unit.frozen_run_id {
        let rs = &frozen_runs[&run_id];
        let entry = make_fitted_entry(
            unit.first_frame,
            unit.last_frame,
            rs.seed,
            rs.ar_coeffs,
            rs.ar_shift,
            rs.grain_scale_shift,
            &unit.cmd_luma,
            rs.chroma_coeffs.as_ref().zip(unit.cmd_chroma.as_ref()),
            sigmas,
        );
        return entry_delivered_eff(&entry, sigmas);
    }

    let mut luma_per_knot: [Vec<f64>; CURVE_KNOTS] = std::array::from_fn(|_| Vec::new());
    let mut cb_per_knot: [Vec<f64>; CURVE_KNOTS] = std::array::from_fn(|_| Vec::new());
    let mut cr_per_knot: [Vec<f64>; CURVE_KNOTS] = std::array::from_fn(|_| Vec::new());
    let mut luma_ceil = [true; CURVE_KNOTS];
    let mut chroma_ceil = [[true; CURVE_KNOTS]; CHROMA_PLANES];
    let has_chroma = unit.chroma_coeffs.is_some() && unit.cmd_chroma.is_some();

    for frame in unit.window_first..=unit.window_last {
        let seed = unit.fresh_pool[(frame as usize) % unit.fresh_pool.len()];
        let entry = make_fitted_entry(
            frame,
            frame,
            seed,
            unit.ar_coeffs,
            unit.ar_shift,
            unit.grain_scale_shift,
            &unit.cmd_luma,
            unit.chroma_coeffs.as_ref().zip(unit.cmd_chroma.as_ref()),
            sigmas,
        );
        let (el, ec, lc, cc) = entry_delivered_eff(&entry, sigmas);
        for k in 0..CURVE_KNOTS {
            luma_per_knot[k].push(el[k]);
            luma_ceil[k] &= lc[k];
        }
        if let (Some(ec), Some(cc)) = (ec, cc) {
            for k in 0..CURVE_KNOTS {
                cb_per_knot[k].push(ec[0][k]);
                cr_per_knot[k].push(ec[1][k]);
                chroma_ceil[0][k] &= cc[0][k];
                chroma_ceil[1][k] &= cc[1][k];
            }
        }
    }

    let mut eff_luma = [0.0f64; CURVE_KNOTS];
    for k in 0..CURVE_KNOTS {
        eff_luma[k] = median_of(&mut luma_per_knot[k]);
    }
    let eff_chroma = if has_chroma {
        let mut cb = [0.0f64; CURVE_KNOTS];
        let mut cr = [0.0f64; CURVE_KNOTS];
        for k in 0..CURVE_KNOTS {
            cb[k] = median_of(&mut cb_per_knot[k]);
            cr[k] = median_of(&mut cr_per_knot[k]);
        }
        Some([cb, cr])
    } else {
        None
    };

    (eff_luma, eff_chroma, luma_ceil, has_chroma.then_some(chroma_ceil))
}

#[expect(
    clippy::type_complexity,
    reason = "internal helper returning delivered luma/chroma sigma curves and ceiling flags"
)]
fn entry_delivered_eff(
    entry: &FittedEntry,
    sigmas: &mut SeedSigmas,
) -> (
    [f64; CURVE_KNOTS],
    Option<[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    [bool; CURVE_KNOTS],
    Option<[[bool; CURVE_KNOTS]; CHROMA_PLANES]>,
) {
    let denom = 255.0 * (1u32 << entry.scaling_shift) as f64;
    let luma_tmpl = sigmas.sigma(
        &entry.ar_coeffs,
        entry.ar_shift,
        entry.grain_scale_shift,
        TemplatePlane::Luma,
        entry.seed,
    );
    let mut eff_luma = [0.0f64; CURVE_KNOTS];
    let mut luma_ceil = [false; CURVE_KNOTS];
    for (k, &(_, s)) in entry.points.iter().enumerate() {
        eff_luma[k] = f64::from(s) * luma_tmpl / denom;
        luma_ceil[k] = s == 255 && entry.scaling_shift == 8;
    }

    let Some(chroma) = &entry.chroma else {
        return (eff_luma, None, luma_ceil, None);
    };

    let mut eff_chroma = [[0.0f64; CURVE_KNOTS]; CHROMA_PLANES];
    let mut chroma_ceil = [[false; CURVE_KNOTS]; CHROMA_PLANES];
    for (p, plane) in [ChromaPlane::Cb, ChromaPlane::Cr].into_iter().enumerate() {
        let tmpl = sigmas.sigma(
            &chroma[p].ar_coeffs,
            entry.ar_shift,
            entry.grain_scale_shift,
            TemplatePlane::Chroma(plane),
            entry.seed,
        );
        for (k, &(_, s)) in chroma[p].points.iter().enumerate() {
            eff_chroma[p][k] = f64::from(s) * tmpl / denom;
            chroma_ceil[p][k] = s == 255 && entry.scaling_shift == 8;
        }
    }

    (eff_luma, Some(eff_chroma), luma_ceil, Some(chroma_ceil))
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks all convergence criteria defined in Section 5.4.6"
)]
fn check_unit_converged(
    unit: &TargetUnit,
    parsed: &ParsedMeasurement,
    eff_luma: &[f64; CURVE_KNOTS],
    eff_chroma: Option<&[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    luma_ceil: &[bool; CURVE_KNOTS],
    chroma_ceil: Option<&[[bool; CURVE_KNOTS]; CHROMA_PLANES]>,
    lsd_y: Option<f64>,
    lsd_c: [Option<f64>; CHROMA_PLANES],
    tol: f64,
) -> bool {
    check_unit_converged_curves(
        unit,
        parsed.meas_luma.as_ref(),
        &parsed.populated_luma,
        parsed.meas_chroma.as_ref(),
        &parsed.populated_chroma,
        eff_luma,
        eff_chroma,
        luma_ceil,
        chroma_ceil,
        lsd_y,
        lsd_c,
        tol,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared convergence check across nl4d and direct-diff measurement paths"
)]
fn check_unit_converged_curves(
    unit: &TargetUnit,
    meas_luma: Option<&[f64; CURVE_KNOTS]>,
    populated_luma: &[bool; CURVE_KNOTS],
    meas_chroma: Option<&[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    populated_chroma: &[[bool; CURVE_KNOTS]; CHROMA_PLANES],
    eff_luma: &[f64; CURVE_KNOTS],
    eff_chroma: Option<&[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    luma_ceil: &[bool; CURVE_KNOTS],
    chroma_ceil: Option<&[[bool; CURVE_KNOTS]; CHROMA_PLANES]>,
    lsd_y: Option<f64>,
    lsd_c: [Option<f64>; CHROMA_PLANES],
    tol: f64,
) -> bool {
    let Some(meas_luma) = meas_luma else {
        return false;
    };
    if !curve_converged(
        &unit.target_luma,
        meas_luma,
        eff_luma,
        populated_luma,
        luma_ceil,
        tol,
    ) {
        return false;
    }

    if let (Some(target_c), Some(meas_c), Some(eff_c), Some(ceil_c)) =
        (unit.target_chroma, meas_chroma, eff_chroma, chroma_ceil)
    {
        let tol_c = (1.6 * tol).max(0.08);
        for p in 0..CHROMA_PLANES {
            if !curve_converged(
                &target_c[p],
                &meas_c[p],
                &eff_c[p],
                &populated_chroma[p],
                &ceil_c[p],
                tol_c,
            ) {
                return false;
            }
        }
    }

    let luma_active = curve_median_val(&unit.cmd_luma) >= 0.25 * curve_median_val(&unit.target_luma);
    if luma_active
        && let Some(lsd) = lsd_y
        && lsd > AR_LSD_TOL
    {
        return false;
    }

    if let (Some(target_c), Some(cmd_c)) = (unit.target_chroma, unit.cmd_chroma) {
        for p in 0..CHROMA_PLANES {
            let active = curve_median_val(&cmd_c[p]) >= 0.25 * curve_median_val(&target_c[p]);
            if active
                && let Some(lsd) = lsd_c[p]
                && lsd > AR_LSD_TOL
            {
                return false;
            }
        }
    }

    true
}

fn curve_converged(
    target: &[f64; CURVE_KNOTS],
    meas: &[f64; CURVE_KNOTS],
    eff: &[f64; CURVE_KNOTS],
    populated: &[bool; CURVE_KNOTS],
    at_ceiling: &[bool; CURVE_KNOTS],
    tol: f64,
) -> bool {
    for k in 0..CURVE_KNOTS {
        if !populated[k] || target[k] < SIGMA_FLOOR {
            continue;
        }
        // Saturated at floor or ceiling counts as converged.
        if eff[k] == 0.0 && meas[k] > target[k] {
            continue;
        }
        if at_ceiling[k] && meas[k] < target[k] {
            continue;
        }
        let abs_err = (meas[k] - target[k]).abs();
        let rel_err = abs_err / target[k].max(SIGMA_FLOOR);
        if rel_err > tol && abs_err > ABS_SIGMA_TOL {
            return false;
        }
    }
    true
}

fn compute_scalar_error(
    unit: &TargetUnit,
    parsed: &ParsedMeasurement,
    lsd_y: Option<f64>,
    lsd_c: [Option<f64>; CHROMA_PLANES],
) -> f64 {
    compute_scalar_error_curves(
        &unit.target_luma,
        parsed.meas_luma.as_ref(),
        &parsed.populated_luma,
        unit.target_chroma.as_ref(),
        parsed.meas_chroma.as_ref(),
        &parsed.populated_chroma,
        lsd_y,
        lsd_c,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared scalar error computation across nl4d, Pass-0 base, and direct-diff paths"
)]
fn compute_scalar_error_curves(
    target_luma: &[f64; CURVE_KNOTS],
    meas_luma: Option<&[f64; CURVE_KNOTS]>,
    populated_luma: &[bool; CURVE_KNOTS],
    target_chroma: Option<&[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    meas_chroma: Option<&[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    populated_chroma: &[[bool; CURVE_KNOTS]; CHROMA_PLANES],
    lsd_y: Option<f64>,
    lsd_c: [Option<f64>; CHROMA_PLANES],
) -> f64 {
    let rms_y = meas_luma.map_or(0.0, |ml| curve_rms_rel(target_luma, ml, populated_luma));
    let rms_cbcr = match (target_chroma, meas_chroma) {
        (Some(tc), Some(mc)) => {
            let r0 = curve_rms_rel(&tc[0], &mc[0], &populated_chroma[0]);
            let r1 = curve_rms_rel(&tc[1], &mc[1], &populated_chroma[1]);
            0.5 * (r0 + r1)
        },
        _ => 0.0,
    };
    let lsd_y_val = lsd_y.unwrap_or(0.0);
    let lsd_c_val = match lsd_c {
        [Some(a), Some(b)] => 0.5 * (a + b),
        [Some(a), None] | [None, Some(a)] => a,
        [None, None] => 0.0,
    };
    rms_y + 0.5 * rms_cbcr + 0.35 * lsd_y_val + 0.15 * lsd_c_val
}

fn unit_has_nonzero_cmd(unit: &TargetUnit) -> bool {
    if unit.cmd_luma.iter().any(|&v| v > 0.0) {
        return true;
    }
    if let Some(cmd_c) = unit.cmd_chroma {
        return cmd_c.iter().any(|curve| curve.iter().any(|&v| v > 0.0));
    }
    false
}

fn build_pass_summary(pass: u32, active_units: usize, units: &[TargetUnit]) -> PassSummary {
    let total_units = units.len();
    let converged_units = units.iter().filter(|u| u.converged).count();
    let mut errors: Vec<f64> = units
        .iter()
        .filter_map(|u| u.latest_error.filter(|e| e.is_finite()))
        .collect();
    let max_error = errors.iter().copied().fold(0.0f64, f64::max);
    let median_error = if errors.is_empty() {
        0.0
    } else {
        median_of(&mut errors)
    };

    PassSummary {
        pass,
        active_units,
        converged_units,
        total_units,
        median_error,
        max_error,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "implements direct per-knot gain scaling with rollback anchor and knot propagation"
)]
fn update_diff_scaling_curve(
    target: &[f64; CURVE_KNOTS],
    base: &[f64; CURVE_KNOTS],
    cmd: &[f64; CURVE_KNOTS],
    eff: &[f64; CURVE_KNOTS],
    fgs: &[f64; CURVE_KNOTS],
    populated: &[bool; CURVE_KNOTS],
    rolled_back: bool,
    step_scale: f64,
) -> [f64; CURVE_KNOTS] {
    let mut next = *cmd;
    let mut ratios = Vec::with_capacity(CURVE_KNOTS);

    for k in 0..CURVE_KNOTS {
        if !populated[k] {
            continue;
        }
        let t = target[k];
        let want = (t * t - base[k] * base[k]).max(0.0).sqrt();
        let anchor = if rolled_back { cmd[k] } else { eff[k] };

        let updated = if want == 0.0 {
            0.0
        } else if anchor == 0.0 || eff[k] == 0.0 {
            (ZERO_TRAP_ALPHA * step_scale) * want
        } else if fgs[k] > 1e-5 {
            let g_hat = (fgs[k] / eff[k]).clamp(DIFF_GAIN_MIN, DIFF_GAIN_MAX);
            let cmd_star = want / g_hat;
            let beta = DIFF_BETA * step_scale;
            ((1.0 - beta) * anchor + beta * cmd_star).clamp(0.0, 2.5 * t)
        } else {
            damped_ratio_update(anchor, want, fgs[k], FALLBACK_ALPHA * step_scale)
        };

        next[k] = updated;
        if anchor > 1e-5 {
            ratios.push(updated / anchor);
        }
    }

    if !ratios.is_empty() {
        let med_ratio = median_of(&mut ratios);
        for k in 0..CURVE_KNOTS {
            if !populated[k] {
                next[k] = (cmd[k] * med_ratio).clamp(0.0, 2.5 * target[k]);
            }
        }
    }

    next
}

/// Solves a unit-mean normalized AR spectrum directly from an unbiased 46-lag autocovariance
/// `C_total = C_base + C_fgs` WITHOUT calling `undo_mean_removal`, stepping through diagonal
/// ridge values to guard against slightly indefinite finite-window estimates.
fn spectrum_from_unbiased_autocov(autocov: &[f64; LAG_COUNT]) -> Option<Vec<f64>> {
    if !autocov[0].is_finite() || autocov[0] <= 0.0 || !autocov.iter().all(|v| v.is_finite()) {
        return None;
    }

    let mut rec = [0.0f64; LAG_COUNT + 1];
    rec[..LAG_COUNT].copy_from_slice(autocov);
    rec[LAG_COUNT] = 1.0;

    for ridge in UNBIASED_RIDGES {
        let Some(weights) = yule_walker_ridge(&rec, ridge) else {
            continue;
        };
        let denoms = ar_denominators(&weights);
        if !denoms.iter().all(|&d| d.is_finite() && d > 1e-6) {
            continue;
        }
        let spec: Vec<f64> = denoms.into_iter().map(|d| 1.0 / d).collect();
        let mean = spec.iter().sum::<f64>() / spec.len() as f64;
        if !mean.is_finite() || mean <= 0.0 {
            continue;
        }
        let normalized: Vec<f64> = spec.into_iter().map(|s| s / mean).collect();
        if normalized.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Some(normalized);
        }
    }

    None
}

fn curve_rms_rel(
    target: &[f64; CURVE_KNOTS],
    meas: &[f64; CURVE_KNOTS],
    populated: &[bool; CURVE_KNOTS],
) -> f64 {
    let mut sum_sq = 0.0;
    let mut count = 0usize;
    for k in 0..CURVE_KNOTS {
        if !populated[k] || target[k] < SIGMA_FLOOR {
            continue;
        }
        let rel = (meas[k] - target[k]).abs() / target[k].max(SIGMA_FLOOR);
        sum_sq += rel * rel;
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        (sum_sq / count as f64).sqrt()
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "implements quantized-sigma_eff variance-secant, zero-trap recovery, and knot propagation"
)]
fn update_scaling_curve(
    pass: u32,
    target: &[f64; CURVE_KNOTS],
    cmd: &[f64; CURVE_KNOTS],
    eff: &[f64; CURVE_KNOTS],
    meas: &[f64; CURVE_KNOTS],
    populated: &[bool; CURVE_KNOTS],
    prev_eff: Option<&[f64; CURVE_KNOTS]>,
    prev_meas: Option<&[f64; CURVE_KNOTS]>,
    ar_lsd_cmd: f64,
    step_scale: f64,
) -> [f64; CURVE_KNOTS] {
    let mut next = *cmd;
    let mut ratios = Vec::with_capacity(CURVE_KNOTS);

    for k in 0..CURVE_KNOTS {
        if !populated[k] {
            continue;
        }
        let t = target[k];
        let m = meas[k];
        let c = cmd[k];
        let e = eff[k];

        let updated = if (c == 0.0 || e == 0.0) && m < t {
            // Zero-trap recovery directly from variance deficit.
            (ZERO_TRAP_ALPHA * step_scale) * (t * t - m * m).max(0.0).sqrt()
        } else if pass >= 2
            && ar_lsd_cmd <= SECANT_MAX_AR_LSD
            && let (Some(pe), Some(pm)) = (prev_eff, prev_meas)
            && ((e - pe[k]).abs() / e.max(pe[k]).max(SIGMA_FLOOR)) >= SECANT_MIN_REL_STEP
        {
            let denom = e * e - pe[k] * pe[k];
            let g2 = if denom.abs() > 1e-18 {
                (m * m - pm[k] * pm[k]) / denom
            } else {
                f64::NAN
            };
            if g2.is_finite() && (SECANT_GAIN_MIN..=SECANT_GAIN_MAX).contains(&g2) {
                let base2 = (m * m - g2 * e * e).max(0.0);
                let cmd_star = ((t * t - base2).max(0.0) / g2).sqrt();
                let beta = SECANT_BETA * step_scale;
                let blended = ((1.0 - beta) * e + beta * cmd_star).clamp(0.0, 2.5 * t);
                if cmd_star == 0.0 && blended < 0.5 * SIGMA_FLOOR {
                    0.0
                } else {
                    blended
                }
            } else {
                damped_ratio_update(c, t, m, FALLBACK_ALPHA * step_scale)
            }
        } else {
            let alpha = if pass == 1 {
                PASS1_ALPHA * step_scale
            } else {
                FALLBACK_ALPHA * step_scale
            };
            damped_ratio_update(c, t, m, alpha)
        };

        next[k] = updated;
        if c > 1e-5 {
            ratios.push(updated / c);
        }
    }

    // Propagate median effective ratio to unpopulated knots.
    if !ratios.is_empty() {
        let med_ratio = median_of(&mut ratios);
        for k in 0..CURVE_KNOTS {
            if !populated[k] {
                next[k] = (cmd[k] * med_ratio).clamp(0.0, 2.5 * target[k]);
            }
        }
    }

    next
}

fn damped_ratio_update(cmd: f64, target: f64, meas: f64, alpha: f64) -> f64 {
    let ratio = (target / meas.max(1e-5)).clamp(0.25, 2.5).powf(alpha);
    (cmd * ratio).clamp(0.0, 2.5 * target)
}

fn spectral_ratio_ar_update(
    cur_weights: &[f64; AR_COEFFS],
    target_spec: &[f64],
    meas_spec: &[f64],
    eta: f64,
) -> Option<[f64; AR_COEFFS]> {
    let cur_spec = ar_spectrum(cur_weights);
    let mut next_spec = vec![0.0f64; SPECTRUM_STEPS * SPECTRUM_STEPS];
    for i in 0..next_spec.len() {
        let ratio = (target_spec[i] / meas_spec[i].max(1e-4)).clamp(0.5, 2.0);
        next_spec[i] = cur_spec[i] * ratio.powf(eta);
    }

    let r_new = ifft2_64(&next_spec);
    let mut record = vec![0.0f64; LAG_COUNT + 1];
    for (idx, &(dy, dx)) in LAGS.iter().enumerate() {
        let row = dy as usize;
        let col = if dx >= 0 {
            dx as usize
        } else {
            (SPECTRUM_STEPS as i32 + dx) as usize
        };
        record[idx] = r_new[row * SPECTRUM_STEPS + col];
    }
    record[LAG_COUNT] = 1.0;

    solve_safe_chroma_ar(&record)
}

fn spectrum_from_record(record: &[f64]) -> Option<Vec<f64>> {
    let corrected = undo_mean_removal(record);
    let weights = yule_walker_ridge(&corrected, 0.0)?;
    let spec = ar_spectrum(&weights);
    let mean = spec.iter().sum::<f64>() / spec.len() as f64;
    if !mean.is_finite() || mean <= 0.0 {
        return None;
    }
    let normalized: Vec<f64> = spec.into_iter().map(|s| s / mean).collect();
    normalized
        .iter()
        .all(|v| v.is_finite() && *v > 0.0)
        .then_some(normalized)
}

fn normalized_ar_spectrum(weights: &[f64; AR_COEFFS]) -> Vec<f64> {
    let spec = ar_spectrum(weights);
    let mean = spec.iter().sum::<f64>() / spec.len() as f64;
    if !mean.is_finite() || mean <= 0.0 {
        return vec![1.0; SPECTRUM_STEPS * SPECTRUM_STEPS];
    }
    spec.into_iter().map(|s| s / mean).collect()
}

fn log_spectral_distance(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let sum_sq: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&sa, &sb)| {
            let d = sa.max(1e-6).ln() - sb.max(1e-6).ln();
            d * d
        })
        .sum();
    (sum_sq / a.len() as f64).sqrt()
}

fn hv_lag_ratio(record: &[f64]) -> f64 {
    let mut h3 = 0.0f64;
    let mut h6 = 0.0f64;
    let mut v3 = 0.0f64;
    for (i, &(dy, dx)) in LAGS.iter().enumerate() {
        if dy == 0 && dx == 3 {
            h3 = record[i].abs();
        } else if dy == 0 && dx == 6 {
            h6 = record[i].abs();
        } else if dy == 3 && dx == 0 {
            v3 = record[i].abs();
        }
    }
    let zero = record[0].abs().max(1e-12);
    let h = ((h3 + 0.5 * h6) / zero).max(0.01);
    let v = (v3 / zero).max(0.01);
    h / v
}

fn hv_ratio_from_spectrum(spec: &[f64]) -> f64 {
    let r = ifft2_64(spec);
    let mut rec = vec![0.0f64; LAG_COUNT + 1];
    for (i, &(dy, dx)) in LAGS.iter().enumerate() {
        let row = dy as usize;
        let col = if dx >= 0 {
            dx as usize
        } else {
            (SPECTRUM_STEPS as i32 + dx) as usize
        };
        rec[i] = r[row * SPECTRUM_STEPS + col];
    }
    rec[LAG_COUNT] = 1.0;
    hv_lag_ratio(&rec)
}

/// 64x64 2D inverse FFT returning the real part of the autocovariance field.
fn ifft2_64(spectrum: &[f64]) -> Vec<f64> {
    debug_assert_eq!(spectrum.len(), SPECTRUM_STEPS * SPECTRUM_STEPS);
    let mut re = spectrum.to_vec();
    let mut im = vec![0.0f64; SPECTRUM_STEPS * SPECTRUM_STEPS];

    for row in 0..SPECTRUM_STEPS {
        let span = row * SPECTRUM_STEPS..(row + 1) * SPECTRUM_STEPS;
        ifft_64(&mut re[span.clone()], &mut im[span]);
    }

    let mut col_re = [0.0f64; SPECTRUM_STEPS];
    let mut col_im = [0.0f64; SPECTRUM_STEPS];
    for col in 0..SPECTRUM_STEPS {
        for row in 0..SPECTRUM_STEPS {
            col_re[row] = re[row * SPECTRUM_STEPS + col];
            col_im[row] = im[row * SPECTRUM_STEPS + col];
        }
        ifft_64(&mut col_re, &mut col_im);
        for row in 0..SPECTRUM_STEPS {
            re[row * SPECTRUM_STEPS + col] = col_re[row];
        }
    }

    re
}

fn ifft_64(re: &mut [f64], im: &mut [f64]) {
    let n = SPECTRUM_STEPS;
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - 6);
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut half = 1usize;
    while half < n {
        let step = PI / half as f64;
        let span = half * 2;
        for start in (0..n).step_by(span) {
            for k in 0..half {
                let (sin, cos) = (step * k as f64).sin_cos();
                let even = start + k;
                let odd = even + half;
                let or = re[odd];
                let oi = im[odd];
                let tr = or * cos - oi * sin;
                let ti = or * sin + oi * cos;
                re[odd] = re[even] - tr;
                im[odd] = im[even] - ti;
                re[even] += tr;
                im[even] += ti;
            }
        }
        half *= 2;
    }

    let inv_n = 1.0 / n as f64;
    for v in re.iter_mut() {
        *v *= inv_n;
    }
    for v in im.iter_mut() {
        *v *= inv_n;
    }
}

fn scale_curve(curve: &[f64; CURVE_KNOTS], strength: f64) -> [f64; CURVE_KNOTS] {
    curve.map(|v| v * strength)
}

fn curve_targets(curve: &[f64; CURVE_KNOTS]) -> Vec<(u8, f64)> {
    CURVE_LUMA_KNOTS
        .iter()
        .zip(curve.iter())
        .map(|(&luma, &sigma)| (luma, sigma))
        .collect()
}

fn curve_median_val(curve: &[f64; CURVE_KNOTS]) -> f64 {
    let mut copy = *curve;
    median_of(&mut copy)
}

type ChromaEntryInput<'a> = (
    &'a [[i32; AR_COEFFS]; CHROMA_PLANES],
    &'a [[f64; CURVE_KNOTS]; CHROMA_PLANES],
);

#[expect(
    clippy::too_many_arguments,
    reason = "constructs one FittedEntry from reconciled AR params and commanded sigma curves"
)]
fn make_fitted_entry(
    first_frame: u64,
    last_frame: u64,
    seed: u16,
    ar_coeffs: [i32; AR_COEFFS],
    ar_shift: u32,
    grain_scale_shift: u32,
    cmd_luma: &[f64; CURVE_KNOTS],
    chroma: Option<ChromaEntryInput<'_>>,
    sigmas: &mut SeedSigmas,
) -> FittedEntry {
    let luma_targets = curve_targets(cmd_luma);
    let luma_sigma = sigmas.sigma(&ar_coeffs, ar_shift, grain_scale_shift, TemplatePlane::Luma, seed);

    let Some((c_coeffs, c_curves)) = chroma else {
        let (points, scaling_shift) = scaling_points(&luma_targets, luma_sigma);
        return FittedEntry {
            first_frame,
            last_frame,
            seed,
            ar_coeffs,
            ar_shift,
            grain_scale_shift,
            scaling_shift,
            points,
            chroma: None,
        };
    };

    let cb_targets = curve_targets(&c_curves[0]);
    let cr_targets = curve_targets(&c_curves[1]);
    let cb_sigma = sigmas.sigma(
        &c_coeffs[0],
        ar_shift,
        grain_scale_shift,
        TemplatePlane::Chroma(ChromaPlane::Cb),
        seed,
    );
    let cr_sigma = sigmas.sigma(
        &c_coeffs[1],
        ar_shift,
        grain_scale_shift,
        TemplatePlane::Chroma(ChromaPlane::Cr),
        seed,
    );

    let peak = scaling_peak(&luma_targets, luma_sigma)
        .max(scaling_peak(&cb_targets, cb_sigma))
        .max(scaling_peak(&cr_targets, cr_sigma));
    let scaling_shift = finest_scaling_shift(peak);
    let points = scaling_points_at(&luma_targets, luma_sigma, scaling_shift);
    let cb_points = scaling_points_at(&cb_targets, cb_sigma, scaling_shift);
    let cr_points = scaling_points_at(&cr_targets, cr_sigma, scaling_shift);

    FittedEntry {
        first_frame,
        last_frame,
        seed,
        ar_coeffs,
        ar_shift,
        grain_scale_shift,
        scaling_shift,
        points,
        chroma: Some([
            PlaneEntry {
                ar_coeffs: c_coeffs[0],
                points: cb_points,
            },
            PlaneEntry {
                ar_coeffs: c_coeffs[1],
                points: cr_points,
            },
        ]),
    }
}

fn init_parts(scenes: &[&SceneGrain], options: &FitOptions, edges: &[f32]) -> Vec<InitPart> {
    let mut parts = Vec::new();
    for (scene_idx, scene) in scenes.iter().enumerate() {
        for segment in segment_scene(scene) {
            let strength = guarded_curve_median(&segment.curves, &segment.sigmas);
            let median = slice_median(&segment.sigmas);
            let luma_weights = median.and_then(|med| {
                let rec = pooled_record(&segment.table, med, edges)?;
                let corrected = undo_mean_removal(&rec);
                solve_safe_luma_ar(&corrected, options.fine_noise)
            });
            let chroma = if options.chroma {
                let covered = scene
                    .chroma_chunks
                    .get(segment.chunks.clone())
                    .unwrap_or_default();
                chroma_parts(covered, edges)
            } else {
                Default::default()
            };
            parts.push(InitPart {
                first_frame: segment.first_frame,
                last_frame: segment.last_frame,
                scene: scene_idx,
                table: segment.table,
                sigmas: segment.sigmas,
                strength,
                luma_weights,
                chroma,
            });
        }
    }
    parts
}

fn borrow_part<T>(parts: &[InitPart], index: usize, value: impl Fn(&InitPart) -> Option<T>) -> Option<T> {
    if let Some(own) = value(&parts[index]) {
        return Some(own);
    }
    let scene = parts[index].scene;
    for same_scene_only in [true, false] {
        for distance in 1..parts.len() {
            for candidate in [index.checked_sub(distance), index.checked_add(distance)]
                .into_iter()
                .flatten()
            {
                let Some(part) = parts.get(candidate) else {
                    continue;
                };
                if same_scene_only && part.scene != scene {
                    continue;
                }
                if let Some(found) = value(part) {
                    return Some(found);
                }
            }
        }
    }
    None
}

fn split_by_runs(first_frame: u64, last_frame: u64, runs: &[GrainRun]) -> Vec<(u64, u64, Option<usize>)> {
    runs.iter()
        .enumerate()
        .filter(|(_, run)| run.first_frame <= last_frame && run.last_frame >= first_frame)
        .map(|(run_id, run)| {
            let frozen = (run.mode == GrainMode::Frozen).then_some(run_id);
            (
                run.first_frame.max(first_frame),
                run.last_frame.min(last_frame),
                frozen,
            )
        })
        .collect()
}

struct RunPooledWeights {
    luma: Option<[f64; AR_COEFFS]>,
    chroma: [Option<ChromaTexture>; CHROMA_PLANES],
}

fn pool_run_weights(
    parts: &[InitPart],
    run: &GrainRun,
    options: &FitOptions,
    edges: &[f32],
) -> RunPooledWeights {
    let in_run = |p: &InitPart| p.first_frame <= run.last_frame && p.last_frame >= run.first_frame;
    let mut luma = TableSums::zeroed();
    let mut luma_sigmas = Vec::new();
    let mut chroma_sums = [TableSums::zeroed(), TableSums::zeroed()];
    let mut chroma_sigmas: [Vec<f64>; CHROMA_PLANES] = [Vec::new(), Vec::new()];

    for part in parts.iter().filter(|p| in_run(p)) {
        luma.add(&part.table);
        luma_sigmas.extend_from_slice(&part.sigmas);
        for (slot, plane) in part.chroma.iter().enumerate() {
            chroma_sums[slot].add(&plane.table);
            chroma_sigmas[slot].extend_from_slice(&plane.sigmas);
        }
    }

    let pooled_luma_w = slice_median(&luma_sigmas).and_then(|med| {
        let rec = pooled_record(&luma, med, edges)?;
        let corrected = undo_mean_removal(&rec);
        solve_safe_luma_ar(&corrected, options.fine_noise)
    });
    let cb = slice_median(&chroma_sigmas[0]).and_then(|med| chroma_texture_of(&chroma_sums[0], med, edges));
    let cr = slice_median(&chroma_sigmas[1]).and_then(|med| chroma_texture_of(&chroma_sums[1], med, edges));

    RunPooledWeights {
        luma: pooled_luma_w,
        chroma: [cb, cr],
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "initializes one frozen (run, scene) group's AR weights, reconciled shift, and initial calmest seed"
)]
fn build_frozen_run_state(
    parts: &[InitPart],
    run: &GrainRun,
    scene: usize,
    run_pooled: Option<&RunPooledWeights>,
    options: &FitOptions,
    edges: &[f32],
    taken: &mut Vec<u16>,
    last_seed: &mut Option<u16>,
    scores: &mut SeedScores,
    chroma_cache: &mut ChromaTemplateCache,
    scorer: &mut dyn SeedScorer,
) -> Result<Option<FrozenRunState>, anyhow::Error> {
    let in_group =
        |p: &InitPart| p.scene == scene && p.first_frame <= run.last_frame && p.last_frame >= run.first_frame;
    let mut luma = TableSums::zeroed();
    let mut luma_sigmas = Vec::new();
    let mut chroma_sums = [TableSums::zeroed(), TableSums::zeroed()];
    let mut chroma_sigmas: [Vec<f64>; CHROMA_PLANES] = [Vec::new(), Vec::new()];
    let mut max_luma = [0.0f64; CURVE_KNOTS];
    let mut max_cb = [0.0f64; CURVE_KNOTS];
    let mut max_cr = [0.0f64; CURVE_KNOTS];
    let mut has_chroma_targets = false;

    for (index, part) in parts.iter().enumerate() {
        if !in_group(part) {
            continue;
        }
        luma.add(&part.table);
        luma_sigmas.extend_from_slice(&part.sigmas);
        for (slot, plane) in part.chroma.iter().enumerate() {
            chroma_sums[slot].add(&plane.table);
            chroma_sigmas[slot].extend_from_slice(&plane.sigmas);
        }
        if let Some(curve) = borrow_part(parts, index, |p| p.strength) {
            for (slot, &v) in max_luma.iter_mut().zip(&curve) {
                *slot = slot.max(v);
            }
        }
        if options.chroma
            && let Some(cb) = borrow_part(parts, index, |p| p.chroma[0].target)
            && let Some(cr) = borrow_part(parts, index, |p| p.chroma[1].target)
        {
            has_chroma_targets = true;
            for (slot, &v) in max_cb.iter_mut().zip(&cb) {
                *slot = slot.max(v);
            }
            for (slot, &v) in max_cr.iter_mut().zip(&cr) {
                *slot = slot.max(v);
            }
        }
    }

    let first_part = parts.iter().position(in_group);
    let scene_luma_w = slice_median(&luma_sigmas).and_then(|med| {
        let rec = pooled_record(&luma, med, edges)?;
        let corrected = undo_mean_removal(&rec);
        solve_safe_luma_ar(&corrected, options.fine_noise)
    });
    let luma_w = scene_luma_w
        .or_else(|| run_pooled.and_then(|rp| rp.luma))
        .or_else(|| first_part.and_then(|first| borrow_part(parts, first, |p| p.luma_weights)));
    let Some(luma_w) = luma_w else {
        return Ok(None);
    };

    let cb_tex = slice_median(&chroma_sigmas[0])
        .and_then(|med| chroma_texture_of(&chroma_sums[0], med, edges))
        .or_else(|| run_pooled.and_then(|rp| rp.chroma[0]))
        .or_else(|| first_part.and_then(|f| borrow_part(parts, f, |p| p.chroma[0].texture)));
    let cr_tex = slice_median(&chroma_sigmas[1])
        .and_then(|med| chroma_texture_of(&chroma_sums[1], med, edges))
        .or_else(|| run_pooled.and_then(|rp| rp.chroma[1]))
        .or_else(|| first_part.and_then(|f| borrow_part(parts, f, |p| p.chroma[1].texture)));

    let luma_t = curve_targets(&scale_curve(&max_luma, options.strength));
    let reconciled: ReconciledAr = if options.chroma
        && has_chroma_targets
        && let (Some(cb), Some(cr)) = (cb_tex, cr_tex)
    {
        let cb_t = curve_targets(&scale_curve(&max_cb, options.strength));
        let cr_t = curve_targets(&scale_curve(&max_cr, options.strength));
        reconcile_ar_and_shift(
            &luma_w,
            &luma_t,
            Some([(&cb.weights, &cb_t), (&cr.weights, &cr_t)]),
        )
    } else {
        reconcile_ar_and_shift(&luma_w, &luma_t, None)
    };

    let (chroma_coeffs, chroma_weights, target_chroma_spec) = match reconciled.chroma {
        Some([(cb_c, cb_w), (cr_c, cr_w)]) => (
            Some([cb_c, cr_c]),
            Some([cb_w, cr_w]),
            Some([normalized_ar_spectrum(&cb_w), normalized_ar_spectrum(&cr_w)]),
        ),
        None => (None, None, None),
    };

    let mask = chroma_pass_mask(
        chroma_coeffs.as_ref(),
        reconciled.ar_shift,
        reconciled.grain_scale_shift,
        chroma_cache,
    );
    let seed = if let Some(seed) = scores.calmest(
        &reconciled.luma_coeffs,
        reconciled.ar_shift,
        reconciled.grain_scale_shift,
        taken,
        mask.as_ref().map(|m| m.as_slice()),
        scorer,
    )? {
        seed
    } else {
        taken.clear();
        if let Some(prev) = *last_seed {
            taken.push(prev);
        }
        match scores.calmest(
            &reconciled.luma_coeffs,
            reconciled.ar_shift,
            reconciled.grain_scale_shift,
            taken,
            mask.as_ref().map(|m| m.as_slice()),
            scorer,
        )? {
            Some(seed) => seed,
            None => scores
                .calmest(
                    &reconciled.luma_coeffs,
                    reconciled.ar_shift,
                    reconciled.grain_scale_shift,
                    &[],
                    mask.as_ref().map(|m| m.as_slice()),
                    scorer,
                )?
                .expect("FGSE_SEEDS is non-empty"),
        }
    };
    taken.push(seed);
    *last_seed = Some(seed);

    let target_luma_spec = normalized_ar_spectrum(&reconciled.luma_weights);
    let target_luma_hv_ratio = hv_ratio_from_spectrum(&target_luma_spec);

    let initial_snapshot = FrozenRunSnapshot {
        ar_coeffs: reconciled.luma_coeffs,
        chroma_coeffs,
        ar_shift: reconciled.ar_shift,
        grain_scale_shift: reconciled.grain_scale_shift,
        seed,
    };

    Ok(Some(FrozenRunState {
        ar_coeffs: reconciled.luma_coeffs,
        luma_weights: reconciled.luma_weights,
        chroma_coeffs,
        chroma_weights,
        ar_shift: reconciled.ar_shift,
        grain_scale_shift: reconciled.grain_scale_shift,
        seed,
        blacklisted_seeds: Vec::new(),
        target_luma_spec,
        target_luma_hv_ratio,
        target_chroma_spec,
        best_run_error: f64::INFINITY,
        best_state: initial_snapshot,
    }))
}

fn chroma_pass_mask(
    chroma_coeffs: Option<&[[i32; AR_COEFFS]; CHROMA_PLANES]>,
    ar_shift: u32,
    grain_scale_shift: u32,
    cache: &mut ChromaTemplateCache,
) -> Option<[bool; FGSE_SEEDS.len()]> {
    let [cb, cr] = chroma_coeffs?;
    let cb_mask = *cache.pass_mask(cb, ar_shift, grain_scale_shift, ChromaPlane::Cb);
    let cr_mask = *cache.pass_mask(cr, ar_shift, grain_scale_shift, ChromaPlane::Cr);
    let mut combined = [false; FGSE_SEEDS.len()];
    for i in 0..FGSE_SEEDS.len() {
        combined[i] = cb_mask[i] && cr_mask[i];
    }
    Some(combined)
}

fn build_frame_flat_pixels(scenes: &[&SceneGrain], parts: &[InitPart], edges: &[f32]) -> HashMap<u64, f64> {
    let mut out = HashMap::new();
    for scene in scenes {
        let mut frame = scene.first_frame;
        for chunk in &scene.chunks {
            let (tables, _) = chunk.frame_tables.as_chunks::<FRAME_TABLE_LEN>();
            for frame_table in tables {
                let median = parts
                    .iter()
                    .find(|p| p.first_frame <= frame && p.last_frame >= frame)
                    .and_then(|p| slice_median(&p.sigmas));
                let mut px = 0.0f64;
                let (records, _) = frame_table.as_chunks::<AUTOCOV_LEN>();
                for (group, record) in records.iter().enumerate().take(STRENGTH_GROUPS) {
                    let include = match median {
                        Some(med) if med.is_finite() && med > 0.0 => {
                            let group_low = edges[group * BUCKETS_PER_GROUP] as f64;
                            let group_high = edges[(group + 1) * BUCKETS_PER_GROUP] as f64;
                            group_high >= BAND_LOW * med && group_low <= BAND_HIGH * med
                        },
                        _ => true,
                    };
                    if include {
                        px += f64::from(record[LAG_COUNT]);
                    }
                }
                out.insert(frame, px);
                frame += 1;
            }
            if tables.is_empty() {
                frame += u64::from(chunk.frames);
            }
        }
    }
    out
}

fn select_snr_window(
    first_frame: u64,
    last_frame: u64,
    window_frames: u32,
    flat_pixels: &HashMap<u64, f64>,
) -> (u64, u64) {
    let len = (last_frame - first_frame + 1) as usize;
    let w = (window_frames as usize).min(len).max(1);
    if w >= len {
        return (first_frame, last_frame);
    }

    let (min_start, max_start) = if len >= w + 4 {
        (2usize, len - w - 2)
    } else {
        (0usize, len - w)
    };
    let mid = (len - w) / 2;

    let mut best_start = min_start;
    let mut best_sum = f64::NEG_INFINITY;
    for start in min_start..=max_start {
        let mut sum = 0.0f64;
        for offset in 0..w {
            sum += flat_pixels
                .get(&(first_frame + (start + offset) as u64))
                .copied()
                .unwrap_or(0.0);
        }
        let better = sum > best_sum + 1e-9
            || ((sum - best_sum).abs() <= 1e-9 && start.abs_diff(mid) < best_start.abs_diff(mid));
        if better {
            best_sum = sum;
            best_start = start;
        }
    }

    let w_first = first_frame + best_start as u64;
    let w_last = w_first + w as u64 - 1;
    (w_first, w_last)
}
