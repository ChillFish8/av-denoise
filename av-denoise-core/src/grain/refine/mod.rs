mod diff_pass;
mod frozen;
mod init;
mod nl4d_pass;
mod spectrum;
mod update;

use std::collections::HashMap;
use std::sync::Mutex;

pub(crate) use self::init::pick_calmest_seed;
use self::update::make_fitted_entry;
use super::chunk::{GrainChunk, TableSums};
use super::consts::{AR_COEFFS, CHROMA_PLANES, CURVE_KNOTS, LAG_COUNT};
use super::diff_measure::DiffClipMargins;
use super::modes::GrainRun;
use super::repeat::{ChromaTemplateCache, SeedScores};
use super::seeds::SeedSigmas;
use super::segment::FittedEntry;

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
/// Minimum Pass-0 base sigma (`0.35` 8-bit codes) treated as real residual grain rather than
/// 8-bit quantization / codec floor noise.
const BASE_SIGMA_FLOOR: f64 = 0.35 / 255.0;
/// Minimum median base sigma (`0.50` 8-bit codes) before fabricating a white-noise fallback
/// `C_base` when both Pass-0 `TEMP(8x8)` and `SPAT(16x16)` tables lack `MIN_AR_PIXELS`.
const BASE_WHITE_FALLBACK_FLOOR: f64 = 0.50 / 255.0;
/// Lag-1 correlation thresholds for `TEMP(8x8)` `unbiased_autocov` smooth-gradient rejection.
const BASE_TEMP_GRAIN_RHO1_FULL: f64 = 0.72;
const BASE_TEMP_GRAIN_RHO1_ZERO: f64 = 0.80;
/// Lag-1 correlation thresholds for `SPAT(16x16)` `unbiased_spatial_autocov_16` fallback.
const BASE_SPAT_GRAIN_RHO1_FULL: f64 = 0.82;
const BASE_SPAT_GRAIN_RHO1_ZERO: f64 = 0.90;
const ABS_SIGMA_TOL: f64 = 0.15 / 255.0;
const AR_LSD_TOL: f64 = 0.15;
/// Log-spectral-distance convergence tolerance for 4:2:0 chroma AR spectra.
const CHROMA_AR_LSD_TOL: f64 = 0.32;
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
    chroma_active: [bool; CHROMA_PLANES],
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
    luma_absent: bool,
    chroma_active: [bool; CHROMA_PLANES],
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

/// Pure-CPU closed-loop AV1 film grain optimizer state machine.
pub struct ClosedLoopFitter {
    runs: Vec<GrainRun>,
    units: Vec<TargetUnit>,
    frozen_runs: HashMap<FrozenGroupKey, FrozenRunState>,
    refine: RefineOptions,
    edges: [f32; 65],
    scores: SeedScores,
    chroma_cache: ChromaTemplateCache,
    sigmas: Mutex<SeedSigmas>,
}

impl ClosedLoopFitter {
    /// The fresh/frozen runs covering the clip.
    pub fn runs(&self) -> &[GrainRun] {
        &self.runs
    }

    /// Representative measurement windows of every unconverged target unit.
    pub fn active_windows(&self) -> Vec<TargetUnitWindow> {
        self.units
            .iter()
            .filter(|unit| !unit.converged)
            .map(|unit| TargetUnitWindow {
                unit_id: unit.unit_id,
                first_frame: unit.first_frame,
                last_frame: unit.last_frame,
                window_first: unit.window_first,
                window_last: unit.window_last,
            })
            .collect()
    }

    /// Current candidate `FittedEntry` list for rendering the next pass.
    pub fn current_entries(&self) -> Vec<FittedEntry> {
        let mut sigmas = self.sigmas.lock().expect("seed sigma cache lock poisoned");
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

    /// Final best-observed `FittedEntry` list and runs for writing the output IVF / table.
    pub fn finalize(&self) -> (Vec<FittedEntry>, Vec<GrainRun>) {
        let mut sigmas = self.sigmas.lock().expect("seed sigma cache lock poisoned");
        let entries = self.build_entries(true, &mut sigmas);
        (entries, self.runs.clone())
    }

    #[cfg(test)]
    pub(crate) fn sigmas_cache_len(&self) -> usize {
        self.sigmas.lock().expect("seed sigma cache lock poisoned").len()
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
                let (seed, ar_coeffs, ar_shift, grain_scale_shift, chroma_coeffs) =
                    frozen_run_entry_params(run_state, use_best);
                let entry = make_fitted_entry(
                    unit.first_frame,
                    unit.last_frame,
                    seed,
                    ar_coeffs,
                    ar_shift,
                    grain_scale_shift,
                    unit.luma_absent,
                    unit.chroma_active,
                    &cmd_luma,
                    chroma_coeffs.zip(cmd_chroma.as_ref()),
                    sigmas,
                );
                entries.push(entry);
            } else {
                let (ar_coeffs, ar_shift, grain_scale_shift, chroma_coeffs, pool) =
                    fresh_unit_entry_params(unit, use_best);

                for frame in unit.first_frame..=unit.last_frame {
                    let seed = pool[(frame as usize) % pool.len()];
                    let entry = make_fitted_entry(
                        frame,
                        frame,
                        seed,
                        ar_coeffs,
                        ar_shift,
                        grain_scale_shift,
                        unit.luma_absent,
                        unit.chroma_active,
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
}

#[expect(
    clippy::type_complexity,
    reason = "internal helper unpacking frozen-run entry parameters"
)]
fn frozen_run_entry_params(
    run_state: &FrozenRunState,
    use_best: bool,
) -> (
    u16,
    [i32; AR_COEFFS],
    u32,
    u32,
    Option<&[[i32; AR_COEFFS]; CHROMA_PLANES]>,
) {
    if use_best {
        return (
            run_state.best_state.seed,
            run_state.best_state.ar_coeffs,
            run_state.best_state.ar_shift,
            run_state.best_state.grain_scale_shift,
            run_state.best_state.chroma_coeffs.as_ref(),
        );
    }

    (
        run_state.seed,
        run_state.ar_coeffs,
        run_state.ar_shift,
        run_state.grain_scale_shift,
        run_state.chroma_coeffs.as_ref(),
    )
}

#[expect(
    clippy::type_complexity,
    reason = "internal helper unpacking fresh-unit entry parameters"
)]
fn fresh_unit_entry_params(
    unit: &TargetUnit,
    use_best: bool,
) -> (
    [i32; AR_COEFFS],
    u32,
    u32,
    Option<&[[i32; AR_COEFFS]; CHROMA_PLANES]>,
    &[u16],
) {
    if use_best {
        return (
            unit.best_state.ar_coeffs,
            unit.best_state.ar_shift,
            unit.best_state.grain_scale_shift,
            unit.best_state.chroma_coeffs.as_ref(),
            unit.best_state.fresh_pool.as_slice(),
        );
    }

    (
        unit.ar_coeffs,
        unit.ar_shift,
        unit.grain_scale_shift,
        unit.chroma_coeffs.as_ref(),
        unit.fresh_pool.as_slice(),
    )
}
