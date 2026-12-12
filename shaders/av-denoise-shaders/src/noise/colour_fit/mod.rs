mod solve;
mod table;

use core::f32::consts::{LN_2, PI, TAU};

use spirv_std::glam::UVec3;
use spirv_std::spirv;

use self::solve::solve_knots;
use self::table::{COLOUR_SATURATION_CENTRES, SATURATION_LEVELS};
pub use self::table::{ColourTableDivisors, colour_gain_pair, colour_table_value};
use super::colour::{
    COLOUR_BRIGHTNESS_BINS,
    COLOUR_BRIGHTNESS_STEP,
    COLOUR_CELL_CB_SUM,
    COLOUR_CELL_COUNT,
    COLOUR_CELL_CR_SUM,
    COLOUR_CELL_HISTOGRAM,
    COLOUR_CELL_LUMA_SUM,
    COLOUR_CELL_WORDS,
    COLOUR_CELLS,
    COLOUR_CELLS_PER_BRIGHTNESS,
    COLOUR_HISTOGRAM_BINS,
    COLOUR_HISTOGRAM_LOG_MIN,
    COLOUR_HISTOGRAM_LOG_STEP,
    COLOUR_HUE_BINS,
    COLOUR_LEVEL_FIELDS,
    HUE_SECTORS,
};
use crate::helpers::{
    clamp_fast,
    fcos,
    fexp,
    ffloor,
    ffma,
    flog,
    fmax,
    fmin,
    fsin,
    fsqrt,
    read_unchecked,
    sync_cube,
    to_u32_fast,
    unroll,
    write_unchecked,
};

/// The angle one hue sector spans.
const SECTOR_ANGLE: f32 = TAU / HUE_SECTORS;

/// The threads of one workgroup of the per-plane fit kernels.
const COLOUR_FIT_THREADS: u32 = 256;

/// The threads of one workgroup of the wide-kernel launch.
const COLOUR_FIT_KERNEL_THREADS: u32 = 256;

/// The threads that share one query of the wide-kernel launch, each summing a share of the cells.
const COLOUR_FIT_KERNEL_LANES: u32 = 8;

/// The knots of the brightness base, evenly spaced over luma 0 to 255.
const COLOUR_FIT_KNOTS: u32 = 17;

/// The last knot of the brightness base.
const LAST_KNOT: u32 = COLOUR_FIT_KNOTS - 1;

/// The weight of the brightness base's second-difference penalty.
const COLOUR_FIT_KNOT_PENALTY: f32 = 2.0;

/// The fewest kept blocks a cell needs to join the fit.
const COLOUR_FIT_MIN_BLOCKS: f32 = 8.0;

/// The bandwidth of the wide-kernel base, in kernel units.
const COLOUR_FIT_BANDWIDTH: f32 = 1.0;

/// The kernel's exponent factor, `-1 / (2 h²)`.
const KERNEL_EXPONENT: f32 = -0.5 / (COLOUR_FIT_BANDWIDTH * COLOUR_FIT_BANDWIDTH);

/// The luma codes of one kernel unit.
const COLOUR_KERNEL_LUMA_STEP: f32 = 32.0;

/// The kernel prior's weight, as a share of the plane's kept blocks.
const COLOUR_FIT_PRIOR_SHARE: f32 = 0.002;

/// The kept blocks at which a cell sits halfway between the base and its own level.
const COLOUR_FIT_PULL: f32 = 15.0;

/// The log grain gap the luma table ignores before a cell moves off the base.
const COLOUR_FIT_LUMA_DEAD_ZONE: f32 = 0.1;

/// The kept blocks at which a plane's gains reach half their fitted log size.
const COLOUR_GAIN_BLOCK_RAMP: f32 = 256.0;

/// The fit record word of the cell's mean luma.
const COLOUR_FIT_LUMA: u32 = 0;

/// The fit record word of the cell's mean Cb.
const COLOUR_FIT_CB: u32 = 1;

/// The fit record word of the cell's mean Cr.
const COLOUR_FIT_CR: u32 = 2;

/// The fit record word of the cell's kept blocks when populated, else 0.
const COLOUR_FIT_WEIGHT: u32 = 3;

/// The fit record word of the cell's level less the brightness base.
const COLOUR_FIT_RESIDUAL: u32 = 4;

/// The words of one cell's fit record.
const COLOUR_FIT_CELL_FIELDS: u32 = 5;

/// The plane header word of the kernel prior, after the knots.
const COLOUR_FIT_PLANE_PRIOR: u32 = COLOUR_FIT_KNOTS;

/// The plane header word that is 1 when a cell is populated.
const COLOUR_FIT_PLANE_POPULATED: u32 = COLOUR_FIT_PLANE_PRIOR + 1;

/// The plane header word of the blocks every cell keeps.
const COLOUR_FIT_PLANE_BLOCKS: u32 = COLOUR_FIT_PLANE_POPULATED + 1;

/// The plane header word of the lowest mean luma of a populated cell.
const COLOUR_FIT_PLANE_LUMA_LOW: u32 = COLOUR_FIT_PLANE_BLOCKS + 1;

/// The plane header word of the highest mean luma of a populated cell.
const COLOUR_FIT_PLANE_LUMA_HIGH: u32 = COLOUR_FIT_PLANE_LUMA_LOW + 1;

/// The words of one plane's fit header.
const COLOUR_FIT_PLANE_WORDS: u32 = COLOUR_FIT_PLANE_LUMA_HIGH + 1;

/// The base queries of one plane, every cell's mean colour then every cell's centre.
const COLOUR_FIT_QUERIES: u32 = 2 * COLOUR_CELLS;

/// The first base fit sum of the normal equations' diagonal.
const SUM_DIAGONAL: u32 = 0;

/// The first base fit sum of the normal equations' first off-diagonal.
const SUM_OFF_DIAGONAL: u32 = SUM_DIAGONAL + COLOUR_FIT_KNOTS;

/// The first base fit sum of the normal equations' right-hand side.
const SUM_RIGHT: u32 = SUM_OFF_DIAGONAL + LAST_KNOT;

/// The base fit sum of the square roots of the populated cells' counts.
const SUM_ROOT_COUNT: u32 = SUM_RIGHT + COLOUR_FIT_KNOTS;

/// The base fit sum of the populated cells.
const SUM_POPULATED: u32 = SUM_ROOT_COUNT + 1;

/// The base fit sum of the kept blocks.
const SUM_BLOCKS: u32 = SUM_POPULATED + 1;

/// The sums of the base fit.
const SUM_QUANTITIES: u32 = SUM_BLOCKS + 1;

/// The bin edges of the histogram the gain normaliser reads, which are its breakpoints.
const HISTOGRAM_EDGES: u32 = COLOUR_HISTOGRAM_BINS + 1;

/// One value per knot of the brightness base.
type Knots = [f32; COLOUR_FIT_KNOTS as usize];

/// The mean luma, Cb and Cr of the colour at the centre of cell `cell`.
///
/// Neutral centres sit at no colour. Other centres sit at the middle of their hue sector.
#[inline(always)]
fn cell_centre(cell: u32) -> (f32, f32, f32) {
    let brightness = cell / COLOUR_CELLS_PER_BRIGHTNESS;
    let ring = cell % COLOUR_CELLS_PER_BRIGHTNESS;
    let luma = (brightness as f32 + 0.5) * COLOUR_BRIGHTNESS_STEP;

    let centres = COLOUR_SATURATION_CENTRES;
    let coloured_index = ring.max(1) - 1;
    let level = coloured_index / COLOUR_HUE_BINS + 1;
    let sector = coloured_index % COLOUR_HUE_BINS;
    let level_1 = if level == 1 { centres[1] } else { 0.0 };
    let level_2 = if level == 2 { centres[2] } else { 0.0 };
    let level_3 = if level == 3 { centres[3] } else { 0.0 };
    let level_4 = if level == 4 { centres[4] } else { 0.0 };
    let level_5 = if level == 5 { centres[5] } else { 0.0 };
    let coloured_saturation = level_1 + level_2 + level_3 + level_4 + level_5;
    let saturation = if ring == 0 { 0.0 } else { coloured_saturation };

    let sector_centre = sector as f32 + 0.5;
    let angle = ffma(sector_centre, SECTOR_ANGLE, -PI);
    let cosine = fcos(angle);
    let sine = fsin(angle);
    let cb = saturation * cosine;
    let cr = saturation * sine;

    (luma, cb, cr)
}

/// The fractional knot position of mean luma `luma` on the brightness base, clamped to its knots.
///
/// `knot_step` is the codes between two knots, from the host.
#[inline(always)]
fn knot_position(luma: f32, knot_step: f32) -> f32 {
    let position = luma / knot_step;

    clamp_fast(position, 0.0, LAST_KNOT as f32)
}

/// The lower knot of a knot position, which is never the last knot.
#[inline(always)]
fn knot_low(position: f32) -> u32 {
    let floor = ffloor(position);
    let knot = to_u32_fast(floor);

    knot.min(LAST_KNOT - 1)
}

/// The brightness base of plane header `header` in `planes` at mean luma `luma`.
///
/// The base holds flat past the populated cells' luma span.
#[inline(always)]
fn brightness_base(planes: &[f32], header: u32, luma: f32, knot_step: f32) -> f32 {
    let span_low = read_unchecked(planes, header + COLOUR_FIT_PLANE_LUMA_LOW);
    let span_high = read_unchecked(planes, header + COLOUR_FIT_PLANE_LUMA_HIGH);
    let held = clamp_fast(luma, span_low, span_high);
    let position = knot_position(held, knot_step);
    let low = knot_low(position);
    let fraction = position - low as f32;
    let low_value = read_unchecked(planes, header + low);
    let high_value = read_unchecked(planes, header + low + 1);
    let rise = high_value - low_value;

    ffma(rise, fraction, low_value)
}

/// `value` moved towards 0 by `dead_zone`, stopping at 0.
#[inline(always)]
fn shrink(value: f32, dead_zone: f32) -> f32 {
    let magnitude = value.abs();
    let size = fmax(magnitude - dead_zone, 0.0);

    if value < 0.0 { -size } else { size }
}

/// One colour cell's window sums and level, as the base fit reads them.
#[derive(Copy, Clone)]
struct CellReading {
    /// The cell's block count in the window.
    count: f32,
    /// The cell's summed block luma.
    luma_sum: f32,
    /// The cell's summed block Cb.
    cb_sum: f32,
    /// The cell's summed block Cr.
    cr_sum: f32,
    /// The blocks the cell keeps under its ceiling.
    kept_blocks: f32,
    /// The cell's level.
    level: f32,
}

/// Reads cell `cell` of every plane's cells from the window's sums and the levels.
#[inline(always)]
fn read_cell(window: &[f32], levels: &[f32], cell: u32) -> CellReading {
    let record = cell * COLOUR_CELL_WORDS;
    let level_base = cell * COLOUR_LEVEL_FIELDS;

    CellReading {
        count: read_unchecked(window, record + COLOUR_CELL_COUNT),
        luma_sum: read_unchecked(window, record + COLOUR_CELL_LUMA_SUM),
        cb_sum: read_unchecked(window, record + COLOUR_CELL_CB_SUM),
        cr_sum: read_unchecked(window, record + COLOUR_CELL_CR_SUM),
        kept_blocks: read_unchecked(levels, level_base),
        level: read_unchecked(levels, level_base + 1),
    }
}

/// Fits each plane's brightness base to its cell levels and writes every cell's fit record.
///
/// Workgroup `p` takes plane `p`. A cell is populated when it keeps at least 8 blocks. The base is
/// a 17-knot piecewise-linear curve over luma 0 to 255, fitted to the populated cells' levels at
/// their mean luma by least squares. Each cell weighs the square root of its count, and a
/// second-difference penalty keeps empty brightness bins defined. The plane header holds the knots,
/// the kernel prior, whether any cell is populated, the kept blocks and the populated cells' luma
/// span, past which the base holds flat. Each cell's record holds its mean colour, its count when
/// populated and 0 otherwise, and its level less the base. Every sum runs in a fixed order, so the
/// fit is the same on every run.
///
/// `knot_step_bits` holds the codes between two knots and `ridge_bits` the ridge on the scaled
/// normal equations, both as `f32` bits so the divides they feed stay divides.
#[cfg(feature = "core-noise")]
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or shared memory"
)]
pub fn noise_colour_fit_base(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_index)] thread_id: u32,
    #[spirv(spec_constant(id = 0))] knot_step_bits: u32,
    #[spirv(spec_constant(id = 1))] ridge_bits: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] window: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] levels: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] fit_cells: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] fit_planes: &mut [f32],
    #[spirv(workgroup)] lows: &mut [u32; COLOUR_CELLS as usize],
    #[spirv(workgroup)] fractions: &mut [f32; COLOUR_CELLS as usize],
    #[spirv(workgroup)] weights: &mut [f32; COLOUR_CELLS as usize],
    #[spirv(workgroup)] cell_levels: &mut [f32; COLOUR_CELLS as usize],
    #[spirv(workgroup)] root_partials: &mut [f32; COLOUR_FIT_THREADS as usize],
    #[spirv(workgroup)] populated_partials: &mut [f32; COLOUR_FIT_THREADS as usize],
    #[spirv(workgroup)] block_partials: &mut [f32; COLOUR_FIT_THREADS as usize],
    #[spirv(workgroup)] low_partials: &mut [f32; COLOUR_FIT_THREADS as usize],
    #[spirv(workgroup)] high_partials: &mut [f32; COLOUR_FIT_THREADS as usize],
    #[spirv(workgroup)] sums: &mut [f32; SUM_QUANTITIES as usize],
    #[spirv(workgroup)] knots: &mut Knots,
) {
    let knot_step = f32::from_bits(knot_step_bits);
    let plane = workgroup_id.x;
    let plane_cells = plane * COLOUR_CELLS;
    let header = plane * COLOUR_FIT_PLANE_WORDS;

    let mut root_sum = 0.0;
    let mut populated_sum = 0.0;
    let mut block_sum = 0.0;
    let mut span_low = f32::MAX;
    let mut span_high = f32::MIN;

    // Every thread takes at least one cell, so the first read sits ahead of the loop.
    let mut cell = thread_id;
    let mut reading = read_cell(window, levels, plane_cells + cell);
    loop {
        let divisor = fmax(reading.count, 1.0);
        let luma = reading.luma_sum / divisor;
        let cb = reading.cb_sum / divisor;
        let cr = reading.cr_sum / divisor;

        let kept_blocks = reading.kept_blocks;
        let populated = kept_blocks >= COLOUR_FIT_MIN_BLOCKS;
        let position = knot_position(luma, knot_step);
        let low = knot_low(position);

        let weight = if populated { kept_blocks } else { 0.0 };
        write_unchecked(lows, cell, low);
        write_unchecked(fractions, cell, position - low as f32);
        write_unchecked(weights, cell, weight);
        write_unchecked(cell_levels, cell, reading.level);

        root_sum += fsqrt(weight);
        populated_sum += if populated { 1.0 } else { 0.0 };
        block_sum += kept_blocks;
        if populated {
            span_low = fmin(span_low, luma);
            span_high = fmax(span_high, luma);
        }

        let fit_record = (plane_cells + cell) * COLOUR_FIT_CELL_FIELDS;
        write_unchecked(fit_cells, fit_record + COLOUR_FIT_LUMA, luma);
        write_unchecked(fit_cells, fit_record + COLOUR_FIT_CB, cb);
        write_unchecked(fit_cells, fit_record + COLOUR_FIT_CR, cr);
        write_unchecked(fit_cells, fit_record + COLOUR_FIT_WEIGHT, weight);

        cell += COLOUR_FIT_THREADS;

        if cell >= COLOUR_CELLS {
            break;
        }

        reading = read_cell(window, levels, plane_cells + cell);
    }

    write_unchecked(root_partials, thread_id, root_sum);
    write_unchecked(populated_partials, thread_id, populated_sum);
    write_unchecked(block_partials, thread_id, block_sum);
    write_unchecked(low_partials, thread_id, span_low);
    write_unchecked(high_partials, thread_id, span_high);

    sync_cube();

    unroll!(ROUND in 0..8 => {
        let half = (COLOUR_FIT_THREADS / 2) >> ROUND;
        if thread_id < half {
            let partner = thread_id + half;
            let root_own = read_unchecked(root_partials, thread_id);
            let root_partner = read_unchecked(root_partials, partner);
            let populated_own = read_unchecked(populated_partials, thread_id);
            let populated_partner = read_unchecked(populated_partials, partner);
            let block_own = read_unchecked(block_partials, thread_id);
            let block_partner = read_unchecked(block_partials, partner);
            let low_own = read_unchecked(low_partials, thread_id);
            let low_partner = read_unchecked(low_partials, partner);
            let high_own = read_unchecked(high_partials, thread_id);
            let high_partner = read_unchecked(high_partials, partner);
            write_unchecked(root_partials, thread_id, root_own + root_partner);
            write_unchecked(populated_partials, thread_id, populated_own + populated_partner);
            write_unchecked(block_partials, thread_id, block_own + block_partner);

            let low_pair = fmin(low_own, low_partner);
            write_unchecked(low_partials, thread_id, low_pair);

            let high_pair = fmax(high_own, high_partner);
            write_unchecked(high_partials, thread_id, high_pair);
        }

        sync_cube();
    });

    // A cell of brightness bin `b` has its mean luma inside the bin, so its lower knot is `b` or
    // `b + 1`. Knot `k` therefore only gathers the cells of bins `k - 2` to `k`, which always
    // hold some cells.
    if thread_id < COLOUR_FIT_KNOTS {
        let knot = thread_id;
        let first_bin = knot.max(2) - 2;
        let last_bin = (knot + 1).min(COLOUR_BRIGHTNESS_BINS);
        let end_cell = last_bin * COLOUR_CELLS_PER_BRIGHTNESS;

        let mut diagonal = 0.0;
        let mut off_diagonal = 0.0;
        let mut right = 0.0;
        let mut index = first_bin * COLOUR_CELLS_PER_BRIGHTNESS;
        loop {
            let low = read_unchecked(lows, index);
            let fraction = read_unchecked(fractions, index);
            let weight = read_unchecked(weights, index);
            let level = read_unchecked(cell_levels, index);
            let low_share = 1.0 - fraction;
            let is_low = low == knot;
            let is_high = low + 1 == knot;

            let low_square = if is_low { low_share * low_share } else { 0.0 };
            let high_square = if is_high { fraction * fraction } else { 0.0 };
            let low_tent = if is_low { low_share } else { 0.0 };
            let high_tent = if is_high { fraction } else { 0.0 };
            let cross = if is_low { low_share * fraction } else { 0.0 };

            let squares = low_square + high_square;
            diagonal = ffma(weight, squares, diagonal);
            off_diagonal = ffma(weight, cross, off_diagonal);

            let weighted_level = weight * level;
            let tents = low_tent + high_tent;
            right = ffma(weighted_level, tents, right);
            index += 1;

            if index >= end_cell {
                break;
            }
        }

        write_unchecked(sums, SUM_DIAGONAL + knot, diagonal);
        write_unchecked(sums, SUM_RIGHT + knot, right);
        if knot < LAST_KNOT {
            write_unchecked(sums, SUM_OFF_DIAGONAL + knot, off_diagonal);
        }
    }

    if thread_id == 0 {
        let root_total = read_unchecked(root_partials, 0);
        let populated_total = read_unchecked(populated_partials, 0);
        let block_total = read_unchecked(block_partials, 0);
        write_unchecked(sums, SUM_ROOT_COUNT, root_total);
        write_unchecked(sums, SUM_POPULATED, populated_total);
        write_unchecked(sums, SUM_BLOCKS, block_total);
    }

    sync_cube();

    if thread_id == 0 {
        let populated = read_unchecked(sums, SUM_POPULATED);
        let has_cells = populated > 0.0;
        let populated_divisor = fmax(populated, 1.0);
        let root_count = read_unchecked(sums, SUM_ROOT_COUNT);
        let mean_root = root_count / populated_divisor;
        let penalty = COLOUR_FIT_KNOT_PENALTY * COLOUR_FIT_KNOT_PENALTY * mean_root;

        let ridge = f32::from_bits(ridge_bits);
        let solution = solve_knots(sums, penalty, ridge);

        unroll!(KNOT in 0..17 => {
            let value = if has_cells { solution[KNOT as usize] } else { 0.0 };
            write_unchecked(knots, KNOT, value);
            write_unchecked(fit_planes, header + KNOT, value);
        });

        let blocks = read_unchecked(sums, SUM_BLOCKS);
        let span_low = read_unchecked(low_partials, 0);
        let span_high = read_unchecked(high_partials, 0);
        let held_low = if has_cells { span_low } else { 0.0 };
        let held_high = if has_cells { span_high } else { 255.0 };
        let populated_flag = if has_cells { 1.0 } else { 0.0 };
        let prior_word = header + COLOUR_FIT_PLANE_PRIOR;
        let prior = COLOUR_FIT_PRIOR_SHARE * blocks;
        write_unchecked(fit_planes, prior_word, prior);
        write_unchecked(fit_planes, header + COLOUR_FIT_PLANE_POPULATED, populated_flag);
        write_unchecked(fit_planes, header + COLOUR_FIT_PLANE_BLOCKS, blocks);
        write_unchecked(fit_planes, header + COLOUR_FIT_PLANE_LUMA_LOW, held_low);
        write_unchecked(fit_planes, header + COLOUR_FIT_PLANE_LUMA_HIGH, held_high);
    }

    sync_cube();

    let mut cell = thread_id;
    loop {
        let low = read_unchecked(lows, cell);
        let fraction = read_unchecked(fractions, cell);
        let weight = read_unchecked(weights, cell);
        let level = read_unchecked(cell_levels, cell);
        let low_value = read_unchecked(knots, low);
        let high_value = read_unchecked(knots, low + 1);
        let rise = high_value - low_value;
        let base = ffma(rise, fraction, low_value);
        let residual = if weight > 0.0 { level - base } else { 0.0 };

        let fit_record = (plane_cells + cell) * COLOUR_FIT_CELL_FIELDS;
        write_unchecked(fit_cells, fit_record + COLOUR_FIT_RESIDUAL, residual);

        cell += COLOUR_FIT_THREADS;

        if cell >= COLOUR_CELLS {
            break;
        }
    }
}

/// One colour cell's fit record, as the wide kernel stages it.
#[derive(Copy, Clone)]
struct FitRecord {
    /// The cell's mean luma.
    luma: f32,
    /// The cell's mean Cb.
    cb: f32,
    /// The cell's mean Cr.
    cr: f32,
    /// The cell's kept blocks when populated, else 0.
    weight: f32,
    /// The cell's level less the brightness base.
    residual: f32,
}

/// Reads cell `cell` of every plane's fit records.
#[inline(always)]
fn read_fit_record(fit_cells: &[f32], cell: u32) -> FitRecord {
    let record = cell * COLOUR_FIT_CELL_FIELDS;

    FitRecord {
        luma: read_unchecked(fit_cells, record + COLOUR_FIT_LUMA),
        cb: read_unchecked(fit_cells, record + COLOUR_FIT_CB),
        cr: read_unchecked(fit_cells, record + COLOUR_FIT_CR),
        weight: read_unchecked(fit_cells, record + COLOUR_FIT_WEIGHT),
        residual: read_unchecked(fit_cells, record + COLOUR_FIT_RESIDUAL),
    }
}

/// Writes each plane's wide-kernel base at every cell's mean colour, then at every cell's centre.
///
/// Workgroup row `p` takes plane `p`. Each query is shared by [COLOUR_FIT_KERNEL_LANES]
/// neighbouring threads, which each take every lanes-th cell. The base is the brightness base plus
/// a Gaussian-weighted average of the populated cells' residuals, each weighted by its count.
/// Distances count 32 luma codes and 12 chroma codes as one unit. The plane's prior joins the
/// weights' sum, so the base falls back to the brightness base where cells are far away. Every sum
/// runs in a fixed order, so the base is the same on every run.
///
/// `knot_step_bits` and `chroma_step_bits` hold the codes between two knots and the chroma codes of
/// one kernel unit as `f32` bits, so their divides stay divides.
#[cfg(feature = "core-noise")]
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or shared memory"
)]
pub fn noise_colour_fit_kernel(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_index)] thread_id: u32,
    #[spirv(spec_constant(id = 0))] knot_step_bits: u32,
    #[spirv(spec_constant(id = 1))] chroma_step_bits: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] fit_cells: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] fit_planes: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bases: &mut [f32],
    #[spirv(workgroup)] numerators: &mut [f32; COLOUR_FIT_KERNEL_THREADS as usize],
    #[spirv(workgroup)] denominators: &mut [f32; COLOUR_FIT_KERNEL_THREADS as usize],
    #[spirv(workgroup)] cell_lumas: &mut [f32; COLOUR_CELLS as usize],
    #[spirv(workgroup)] cell_cbs: &mut [f32; COLOUR_CELLS as usize],
    #[spirv(workgroup)] cell_crs: &mut [f32; COLOUR_CELLS as usize],
    #[spirv(workgroup)] cell_weights: &mut [f32; COLOUR_CELLS as usize],
    #[spirv(workgroup)] cell_lifts: &mut [f32; COLOUR_CELLS as usize],
) {
    let knot_step = f32::from_bits(knot_step_bits);
    let chroma_step = f32::from_bits(chroma_step_bits);
    let plane = workgroup_id.y;
    let lane = thread_id % COLOUR_FIT_KERNEL_LANES;
    let query = global_id.x / COLOUR_FIT_KERNEL_LANES;
    let plane_cells = plane * COLOUR_CELLS;
    let header = plane * COLOUR_FIT_PLANE_WORDS;

    // Every workgroup stages the plane's cells in kernel units, with each cell's weighted
    // residual. Every thread takes at least one cell, so the first read sits ahead of the loop.
    let mut staged = thread_id;
    let mut record = read_fit_record(fit_cells, plane_cells + staged);
    loop {
        write_unchecked(cell_lumas, staged, record.luma / COLOUR_KERNEL_LUMA_STEP);
        write_unchecked(cell_cbs, staged, record.cb / chroma_step);
        write_unchecked(cell_crs, staged, record.cr / chroma_step);
        write_unchecked(cell_weights, staged, record.weight);
        write_unchecked(cell_lifts, staged, record.weight * record.residual);

        staged += COLOUR_FIT_KERNEL_THREADS;

        if staged >= COLOUR_CELLS {
            break;
        }

        record = read_fit_record(fit_cells, plane_cells + staged);
    }

    sync_cube();

    let in_range = query < COLOUR_FIT_QUERIES;
    let is_centre = query >= COLOUR_CELLS;
    let query_cell = query % COLOUR_CELLS;
    let query_record = read_fit_record(fit_cells, plane_cells + query_cell);
    let (centre_luma, centre_cb, centre_cr) = cell_centre(query_cell);
    let mean_luma = if in_range { query_record.luma } else { 0.0 };
    let mean_cb = if in_range { query_record.cb } else { 0.0 };
    let mean_cr = if in_range { query_record.cr } else { 0.0 };
    let luma = if is_centre { centre_luma } else { mean_luma };
    let cb = if is_centre { centre_cb } else { mean_cb };
    let cr = if is_centre { centre_cr } else { mean_cr };

    let query_luma = luma / COLOUR_KERNEL_LUMA_STEP;
    let query_cb = cb / chroma_step;
    let query_cr = cr / chroma_step;

    let mut numerator = 0.0;
    let mut denominator = 0.0;
    let mut cell = lane;
    loop {
        let weight = read_unchecked(cell_weights, cell);

        if weight > 0.0 {
            let cell_luma = read_unchecked(cell_lumas, cell);
            let cell_cb = read_unchecked(cell_cbs, cell);
            let cell_cr = read_unchecked(cell_crs, cell);
            let lift = read_unchecked(cell_lifts, cell);
            let luma_gap = query_luma - cell_luma;
            let cb_gap = query_cb - cell_cb;
            let cr_gap = query_cr - cell_cr;
            let cb_square = cb_gap * cb_gap;
            let near_distance = ffma(luma_gap, luma_gap, cb_square);
            let distance = ffma(cr_gap, cr_gap, near_distance);
            let kernel = fexp(KERNEL_EXPONENT * distance);

            numerator = ffma(kernel, lift, numerator);
            denominator = ffma(kernel, weight, denominator);
        }

        cell += COLOUR_FIT_KERNEL_LANES;

        if cell >= COLOUR_CELLS {
            break;
        }
    }

    write_unchecked(numerators, thread_id, numerator);
    write_unchecked(denominators, thread_id, denominator);

    sync_cube();

    if in_range & (lane == 0) {
        let mut query_numerator = 0.0;
        let mut query_denominator = 0.0;
        unroll!(OFFSET in 0..8 => {
            let partial = thread_id + OFFSET;
            query_numerator += read_unchecked(numerators, partial);
            query_denominator += read_unchecked(denominators, partial);
        });

        let prior = read_unchecked(fit_planes, header + COLOUR_FIT_PLANE_PRIOR);
        let total = query_denominator + prior;
        let divisor = fmax(total, 1.0e-30);
        let lift = if total > 0.0 {
            query_numerator / divisor
        } else {
            0.0
        };
        let brightness = brightness_base(fit_planes, header, luma, knot_step);

        write_unchecked(bases, plane * COLOUR_FIT_QUERIES + query, brightness + lift);
    }
}

/// One colour cell's inputs to its move off the base.
#[derive(Copy, Clone)]
struct MoveInputs {
    /// The cell's kept blocks when populated, else 0.
    weight: f32,
    /// The cell's level.
    level: f32,
    /// The base at the cell's mean colour.
    base: f32,
}

/// Reads cell `cell` of plane `plane`'s weight, level and base at its mean colour.
#[inline(always)]
fn read_move_inputs(levels: &[f32], fit_cells: &[f32], bases: &[f32], plane: u32, cell: u32) -> MoveInputs {
    let plane_cell = plane * COLOUR_CELLS + cell;
    let fit_record = plane_cell * COLOUR_FIT_CELL_FIELDS;

    MoveInputs {
        weight: read_unchecked(fit_cells, fit_record + COLOUR_FIT_WEIGHT),
        level: read_unchecked(levels, plane_cell * COLOUR_LEVEL_FIELDS + 1),
        base: read_unchecked(bases, plane * COLOUR_FIT_QUERIES + cell),
    }
}

/// Writes each plane's log grain table, one value at every cell's centre.
///
/// Workgroup `p` takes plane `p`. A populated cell moves from the base at its mean colour towards
/// its own level by `n / (n + 15)` of the gap, with `n` its kept blocks. With `luma_flag` the gap
/// first shrinks towards 0 by a small dead zone. An empty cell takes the mean move of its populated
/// neighbours one step along brightness, saturation and hue, or 0 with none. A neutral cell's
/// saturation neighbour is the mean of the populated cells of the first saturation level. Each
/// centre's value is the base there plus its move.
#[cfg(feature = "core-noise")]
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or shared memory"
)]
pub fn noise_colour_fit_table(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_index)] thread_id: u32,
    #[spirv(spec_constant(id = 0))] luma_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] levels: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] fit_cells: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bases: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] table: &mut [f32],
    #[spirv(workgroup)] moves: &mut [f32; COLOUR_CELLS as usize],
    #[spirv(workgroup)] populated: &mut [f32; COLOUR_CELLS as usize],
) {
    let plane = workgroup_id.x;
    let plane_cells = plane * COLOUR_CELLS;
    let centre_bases = plane * COLOUR_FIT_QUERIES + COLOUR_CELLS;
    let dead_zone = if luma_flag != 0 {
        COLOUR_FIT_LUMA_DEAD_ZONE
    } else {
        0.0
    };

    // Every thread takes at least one cell, so the first read sits ahead of the loop.
    let mut cell = thread_id;
    let mut inputs = read_move_inputs(levels, fit_cells, bases, plane, cell);
    loop {
        let weight = inputs.weight;
        let pull = weight / (weight + COLOUR_FIT_PULL);
        let gap = shrink(inputs.level - inputs.base, dead_zone);
        let has_cell = weight > 0.0;

        let cell_move = if has_cell { pull * gap } else { 0.0 };
        let cell_populated = if has_cell { 1.0 } else { 0.0 };
        write_unchecked(moves, cell, cell_move);
        write_unchecked(populated, cell, cell_populated);

        cell += COLOUR_FIT_THREADS;

        if cell >= COLOUR_CELLS {
            break;
        }

        inputs = read_move_inputs(levels, fit_cells, bases, plane, cell);
    }

    sync_cube();

    let mut cell = thread_id;
    let mut centre_base = read_unchecked(bases, centre_bases + cell);
    loop {
        let brightness = cell / COLOUR_CELLS_PER_BRIGHTNESS;
        let ring = cell % COLOUR_CELLS_PER_BRIGHTNESS;
        let mut sum = 0.0;
        let mut count = 0.0;

        if brightness > 0 {
            let darker = cell - COLOUR_CELLS_PER_BRIGHTNESS;
            sum += read_unchecked(moves, darker);
            count += read_unchecked(populated, darker);
        }

        if brightness + 1 < COLOUR_BRIGHTNESS_BINS {
            let brighter = cell + COLOUR_CELLS_PER_BRIGHTNESS;
            sum += read_unchecked(moves, brighter);
            count += read_unchecked(populated, brighter);
        }

        let row = brightness * COLOUR_CELLS_PER_BRIGHTNESS;
        if ring == 0 {
            let mut ring_sum = 0.0;
            let mut ring_count = 0.0;
            unroll!(SECTOR in 0..12 => {
                let neighbour = row + 1 + SECTOR;
                ring_sum += read_unchecked(moves, neighbour);
                ring_count += read_unchecked(populated, neighbour);
            });

            if ring_count > 0.0 {
                sum += ring_sum / ring_count;
                count += 1.0;
            }
        } else {
            let coloured_index = ring - 1;
            let level = coloured_index / COLOUR_HUE_BINS;
            let sector = coloured_index % COLOUR_HUE_BINS;
            let less_saturated = if level == 0 { row } else { cell - COLOUR_HUE_BINS };
            sum += read_unchecked(moves, less_saturated);
            count += read_unchecked(populated, less_saturated);

            if level + 2 < SATURATION_LEVELS {
                let more_saturated = cell + COLOUR_HUE_BINS;
                sum += read_unchecked(moves, more_saturated);
                count += read_unchecked(populated, more_saturated);
            }

            let level_start = row + 1 + level * COLOUR_HUE_BINS;
            let next_sector = (sector + 1) % COLOUR_HUE_BINS;
            let previous_sector = (sector + COLOUR_HUE_BINS - 1) % COLOUR_HUE_BINS;
            let next = level_start + next_sector;
            let previous = level_start + previous_sector;
            let next_move = read_unchecked(moves, next);
            let previous_move = read_unchecked(moves, previous);
            let next_populated = read_unchecked(populated, next);
            let previous_populated = read_unchecked(populated, previous);
            sum += next_move + previous_move;
            count += next_populated + previous_populated;
        }

        let divisor = fmax(count, 1.0);
        let filled = if count > 0.0 { sum / divisor } else { 0.0 };
        let has_cell = read_unchecked(populated, cell) > 0.0;
        let own_move = read_unchecked(moves, cell);
        let cell_move = if has_cell { own_move } else { filled };

        write_unchecked(table, plane_cells + cell, centre_base + cell_move);

        cell += COLOUR_FIT_THREADS;

        if cell >= COLOUR_CELLS {
            break;
        }

        centre_base = read_unchecked(bases, centre_bases + cell);
    }
}

/// Writes every cell's outlier ceiling, the table at the cell's mean colour plus log 2.
///
/// Thread `i` takes cell `i` of the `cells` cells of every plane. A cell with no blocks keeps every
/// block. `tau_bits` and `span_bits_*` hold the table lookup's divisors as `f32` bits, so their
/// divides stay divides.
#[cfg(feature = "core-noise")]
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn noise_colour_fit_ceilings(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(spec_constant(id = 0))] cells: u32,
    #[spirv(spec_constant(id = 1))] tau_bits: u32,
    #[spirv(spec_constant(id = 2))] span_bits_1: u32,
    #[spirv(spec_constant(id = 3))] span_bits_2: u32,
    #[spirv(spec_constant(id = 4))] span_bits_3: u32,
    #[spirv(spec_constant(id = 5))] span_bits_4: u32,
    #[spirv(spec_constant(id = 6))] span_bits_5: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] window: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] table: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ceilings: &mut [f32],
) {
    let span_bits = [span_bits_1, span_bits_2, span_bits_3, span_bits_4, span_bits_5];
    let divisors = ColourTableDivisors::from_bits(tau_bits, span_bits);
    let index = global_id.x;

    // Every thread reads its cell from a clamped index, so the descriptor loads first.
    let read_index = index.min(cells - 1);
    let record = read_index * COLOUR_CELL_WORDS;
    let count = read_unchecked(window, record + COLOUR_CELL_COUNT);
    let luma_sum = read_unchecked(window, record + COLOUR_CELL_LUMA_SUM);
    let cb_sum = read_unchecked(window, record + COLOUR_CELL_CB_SUM);
    let cr_sum = read_unchecked(window, record + COLOUR_CELL_CR_SUM);
    let plane = read_index / COLOUR_CELLS;

    if index < cells {
        let divisor = fmax(count, 1.0);
        let luma = luma_sum / divisor;
        let cb = cb_sum / divisor;
        let cr = cr_sum / divisor;
        let model = colour_table_value(table, plane * COLOUR_CELLS, luma, cb, cr, divisors);
        let ceiling = if count > 0.0 { model + LN_2 } else { f32::MAX };

        write_unchecked(ceilings, index, ceiling);
    }
}

/// The blocks of the histogram whose log grain lies below `position`.
///
/// `cumulative` holds the histogram's blocks below each bin edge, and a bin's blocks spread evenly
/// across it.
#[inline(always)]
fn histogram_share(
    histogram: &[f32; COLOUR_HISTOGRAM_BINS as usize],
    cumulative: &[f32; HISTOGRAM_EDGES as usize],
    position: f32,
) -> f32 {
    let offset = position - COLOUR_HISTOGRAM_LOG_MIN;
    let bin_position = offset / COLOUR_HISTOGRAM_LOG_STEP;
    let clamped = clamp_fast(bin_position, 0.0, COLOUR_HISTOGRAM_BINS as f32);
    let floor = ffloor(clamped);
    let floor_bin = to_u32_fast(floor);
    let bin = floor_bin.min(COLOUR_HISTOGRAM_BINS - 1);
    let fraction = clamped - bin as f32;
    let below_bin = read_unchecked(cumulative, bin);
    let bin_count = read_unchecked(histogram, bin);

    ffma(fraction, bin_count, below_bin)
}

/// Writes each chroma plane's log gain table from its log grain table.
///
/// Workgroup `p` takes plane `p` of `planes`. The gain is the model's grain over the median grain
/// of all the plane's blocks, taken from the plane record, clamped between 0.4 and 3. Each log gain
/// then scales by `n / (n + 256)` of the plane's kept blocks, so thin windows stay near 1. A plane
/// with no populated cell or no blocks to normalise by gets gains of 1.
///
/// `gain_min_bits` and `gain_max_bits` hold the gain bounds as `f32` bits, so the driver takes
/// their logarithms.
#[cfg(feature = "core-noise")]
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or shared memory"
)]
pub fn noise_colour_fit_gains(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_index)] thread_id: u32,
    #[spirv(spec_constant(id = 0))] planes: u32,
    #[spirv(spec_constant(id = 1))] gain_min_bits: u32,
    #[spirv(spec_constant(id = 2))] gain_max_bits: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] window: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] table: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] fit_planes: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] gains: &mut [f32],
    #[spirv(workgroup)] histogram: &mut [f32; COLOUR_HISTOGRAM_BINS as usize],
    #[spirv(workgroup)] cumulative: &mut [f32; HISTOGRAM_EDGES as usize],
    #[spirv(workgroup)] below_points: &mut [f32; COLOUR_FIT_THREADS as usize],
    #[spirv(workgroup)] above_points: &mut [f32; COLOUR_FIT_THREADS as usize],
    #[spirv(workgroup)] normaliser: &mut [f32; 2],
) {
    let plane = workgroup_id.x;
    let plane_cells = plane * COLOUR_CELLS;
    let header = plane * COLOUR_FIT_PLANE_WORDS;
    let populated_flag = read_unchecked(fit_planes, header + COLOUR_FIT_PLANE_POPULATED);
    let populated = populated_flag > 0.0;

    // The plane record follows every plane's cells. Every thread reads a bin from a clamped index,
    // so the descriptor loads first.
    let plane_record = planes * COLOUR_CELLS + plane;
    let histogram_base = plane_record * COLOUR_CELL_WORDS + COLOUR_CELL_HISTOGRAM;
    let read_bin = thread_id.min(COLOUR_HISTOGRAM_BINS - 1);
    let bin_count = read_unchecked(window, histogram_base + read_bin);
    if thread_id < COLOUR_HISTOGRAM_BINS {
        write_unchecked(histogram, thread_id, bin_count);
    }

    sync_cube();

    if thread_id == 0 {
        let mut running = 0.0;
        write_unchecked(cumulative, 0, running);

        unroll!(BIN in 0..64 => {
            running += read_unchecked(histogram, BIN);
            write_unchecked(cumulative, BIN + 1, running);
        });
    }

    sync_cube();

    // The median lies between the last breakpoint below half the blocks and the first at or above
    // it, where the share below grows linearly.
    let total = read_unchecked(cumulative, COLOUR_HISTOGRAM_BINS);
    let target = total * 0.5;
    let mut best_below = f32::MIN;
    let mut best_above = f32::MAX;
    if thread_id < HISTOGRAM_EDGES {
        let edge = thread_id as f32;
        let position = ffma(edge, COLOUR_HISTOGRAM_LOG_STEP, COLOUR_HISTOGRAM_LOG_MIN);
        let share = histogram_share(histogram, cumulative, position);

        if share < target {
            best_below = fmax(best_below, position);
        } else {
            best_above = fmin(best_above, position);
        }
    }

    write_unchecked(below_points, thread_id, best_below);
    write_unchecked(above_points, thread_id, best_above);

    sync_cube();

    unroll!(ROUND in 0..8 => {
        let half = (COLOUR_FIT_THREADS / 2) >> ROUND;
        if thread_id < half {
            let partner = thread_id + half;
            let below_own = read_unchecked(below_points, thread_id);
            let below_partner = read_unchecked(below_points, partner);
            let above_own = read_unchecked(above_points, thread_id);
            let above_partner = read_unchecked(above_points, partner);
            let below_pair = fmax(below_own, below_partner);
            write_unchecked(below_points, thread_id, below_pair);

            let above_pair = fmin(above_own, above_partner);
            write_unchecked(above_points, thread_id, above_pair);
        }

        sync_cube();
    });

    if thread_id == 0 {
        let below = read_unchecked(below_points, 0);
        let above = read_unchecked(above_points, 0);
        let below_share = histogram_share(histogram, cumulative, below);
        let above_share = histogram_share(histogram, cumulative, above);
        let rise = fmax(above_share - below_share, 1.0e-30);
        let share_step = (target - below_share) / rise;
        let span = above - below;
        let median = ffma(share_step, span, below);
        let has_median = (total > 0.0) & (below > f32::MIN) & (above < f32::MAX);

        let log_normaliser = if has_median { median } else { 0.0 };
        let normalised = if has_median { 1.0 } else { 0.0 };
        write_unchecked(normaliser, 0, log_normaliser);
        write_unchecked(normaliser, 1, normalised);
    }

    sync_cube();

    let normalised = read_unchecked(normaliser, 1);
    let applies = populated & (normalised > 0.0);
    let log_normaliser = read_unchecked(normaliser, 0);
    let gain_min = f32::from_bits(gain_min_bits);
    let gain_max = f32::from_bits(gain_max_bits);
    let log_min = flog(gain_min);
    let log_max = flog(gain_max);

    // The gains ramp in with the evidence behind them.
    let blocks = read_unchecked(fit_planes, header + COLOUR_FIT_PLANE_BLOCKS);
    let ramp = blocks / (blocks + COLOUR_GAIN_BLOCK_RAMP);

    // Every thread takes at least one cell, so the first read sits ahead of the loop.
    let mut cell = thread_id;
    let mut log_grain = read_unchecked(table, plane_cells + cell);
    loop {
        let log_gain = log_grain - log_normaliser;
        let clamped = clamp_fast(log_gain, log_min, log_max);
        let ramped = ramp * clamped;
        let gain = if applies { ramped } else { 0.0 };

        write_unchecked(gains, plane_cells + cell, gain);

        cell += COLOUR_FIT_THREADS;

        if cell >= COLOUR_CELLS {
            break;
        }

        log_grain = read_unchecked(table, plane_cells + cell);
    }
}
