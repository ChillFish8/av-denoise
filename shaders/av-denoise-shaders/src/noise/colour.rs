use core::f32::consts::PI;

use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[cfg(feature = "core-noise")]
use super::sample::{STATIC_GATE, record_len, residual_sigma};
use super::{COLOUR_MEAN_FIELDS, NOISE_BLOCK};
use crate::helpers::{
    atomic_add_relaxed_i32,
    clamp_fast,
    fatan2,
    ffloor,
    flog,
    fmax,
    fround,
    fsqrt,
    plane_sum,
    read_unchecked,
    sync_cube,
    to_i32_fast,
    to_u32_fast,
    udiv_unchecked,
    unroll,
    urem_unchecked,
    write_unchecked,
};

/// The threads of one block-mean workgroup, each summing a stride of the block's pixels.
const COLOUR_MEAN_THREADS: u32 = 64;

/// Maximum subgroups in one block-mean workgroup, sized for 16-wide subgroups.
#[cfg(feature = "core-noise")]
const MAX_MEAN_SUBGROUPS: u32 = COLOUR_MEAN_THREADS / 16;

/// The columns of a block-mean workgroup's thread grid, one block row wide.
const MEAN_COLUMNS: u32 = NOISE_BLOCK;

/// The rows of a block-mean workgroup's thread grid.
const MEAN_ROWS: u32 = COLOUR_MEAN_THREADS / MEAN_COLUMNS;

const _: () = assert!(
    MEAN_COLUMNS == 16 && COLOUR_MEAN_THREADS == 64,
    "the bit shifts and subgroup scratch assume 16 columns and 64 threads"
);

/// The brightness bins of the cell table.
pub(crate) const COLOUR_BRIGHTNESS_BINS: u32 = 16;

/// The codes one brightness bin spans, on the 8-bit scale.
pub(crate) const COLOUR_BRIGHTNESS_STEP: f32 = 16.0;

/// The highest brightness bin.
pub(crate) const LAST_BRIGHTNESS: f32 = (COLOUR_BRIGHTNESS_BINS - 1) as f32;

/// The chroma magnitudes that open each saturation level past neutral, on the 8-bit scale.
const COLOUR_SATURATION_EDGES: [f32; 5] = [6.0, 12.0, 20.0, 30.0, 44.0];

/// The equal hue sectors of every saturation level past neutral.
pub(crate) const COLOUR_HUE_BINS: u32 = 12;

/// The hue sectors as a float.
pub(crate) const HUE_SECTORS: f32 = COLOUR_HUE_BINS as f32;

/// The cells of one brightness bin, one neutral cell then a hue sector at each saturation level.
pub(crate) const COLOUR_CELLS_PER_BRIGHTNESS: u32 =
    1 + COLOUR_SATURATION_EDGES.len() as u32 * COLOUR_HUE_BINS;

/// The colour cells of one plane.
pub(crate) const COLOUR_CELLS: u32 = COLOUR_BRIGHTNESS_BINS * COLOUR_CELLS_PER_BRIGHTNESS;

/// The cell record word of the block count.
pub(crate) const COLOUR_CELL_COUNT: u32 = 0;

/// The cell record word of the summed log grain.
const COLOUR_CELL_LOG_SUM: u32 = 1;

/// The cell record word of the summed block luma.
pub(crate) const COLOUR_CELL_LUMA_SUM: u32 = 2;

/// The cell record word of the summed block Cb.
pub(crate) const COLOUR_CELL_CB_SUM: u32 = 3;

/// The cell record word of the summed block Cr.
pub(crate) const COLOUR_CELL_CR_SUM: u32 = 4;

/// The cell record word of the first histogram bin.
pub(crate) const COLOUR_CELL_HISTOGRAM: u32 = 5;

/// The bins of each cell's histogram of log grain.
pub(crate) const COLOUR_HISTOGRAM_BINS: u32 = 64;

/// The log grain at the low edge of the first histogram bin.
pub(crate) const COLOUR_HISTOGRAM_LOG_MIN: f32 = -3.5;

/// The log grain one histogram bin spans.
pub(crate) const COLOUR_HISTOGRAM_LOG_STEP: f32 = 0.125;

/// The log grain at the high edge of the last histogram bin.
const COLOUR_HISTOGRAM_LOG_MAX: f32 =
    COLOUR_HISTOGRAM_LOG_MIN + COLOUR_HISTOGRAM_BINS as f32 * COLOUR_HISTOGRAM_LOG_STEP;

/// The highest histogram bin.
const LAST_HISTOGRAM_BIN: f32 = (COLOUR_HISTOGRAM_BINS - 1) as f32;

/// The words of one cell record.
pub(crate) const COLOUR_CELL_WORDS: u32 = COLOUR_CELL_HISTOGRAM + COLOUR_HISTOGRAM_BINS;

/// The values each cell's level holds, its kept block count then its level.
pub(crate) const COLOUR_LEVEL_FIELDS: u32 = 2;

/// The chroma code of no colour, on the 8-bit scale.
const COLOUR_CHROMA_CENTRE: f32 = 128.0;

/// The block luma at or below which a block is left out, on the 8-bit scale.
const COLOUR_LUMA_MIN: f32 = 20.0;

/// The block luma at or above which a block is left out, on the 8-bit scale.
const COLOUR_LUMA_MAX: f32 = 240.0;

/// The luma grain at or below which a block carries no measurable grain, on the 8-bit scale.
const COLOUR_LUMA_GRAIN_FLOOR: f32 = 0.05;

/// The chroma grain at or below which a block carries no measurable grain, on the 8-bit scale.
const COLOUR_CHROMA_GRAIN_FLOOR: f32 = 0.03;

/// The fixed-point scale of a frame's log grain sums.
const COLOUR_LOG_FIXED: f32 = 2048.0;

/// The fixed-point scale of a frame's colour sums.
const COLOUR_MEAN_FIXED: f32 = 16.0;

/// The factor that decodes a frame's fixed-point log grain.
const LOG_DECODE: f32 = 1.0 / COLOUR_LOG_FIXED;

/// The factor that decodes a frame's fixed-point colour sums.
const MEAN_DECODE: f32 = 1.0 / COLOUR_MEAN_FIXED;

/// The table index of brightness centre `brightness`, saturation centre `level` and hue sector
/// `sector`.
///
/// The neutral level holds one value for every hue.
#[inline(always)]
pub(crate) fn table_index(brightness: u32, level: u32, sector: u32) -> u32 {
    let coloured = 1 + (level.max(1) - 1) * COLOUR_HUE_BINS + sector;
    let ring = if level == 0 { 0 } else { coloured };

    brightness * COLOUR_CELLS_PER_BRIGHTNESS + ring
}

/// The colour cell of a block with mean luma `luma` and chroma `cb` and `cr`, centred on 0.
///
/// Every value is on the 8-bit scale. Brightness takes one of 16 bins of 16 codes. A block whose
/// chroma magnitude sits below the first saturation edge is neutral and has no hue. Every other
/// block takes its saturation level and one of 12 equal hue sectors. `tau` is a full turn from the
/// host, so the divide stays a divide.
#[inline(always)]
fn colour_cell(luma: f32, cb: f32, cr: f32, tau: f32) -> u32 {
    let brightness = brightness_bin(luma);

    let saturation = fsqrt(cb * cb + cr * cr);
    let level_1 = u32::from(saturation >= COLOUR_SATURATION_EDGES[0]);
    let level_2 = u32::from(saturation >= COLOUR_SATURATION_EDGES[1]);
    let level_3 = u32::from(saturation >= COLOUR_SATURATION_EDGES[2]);
    let level_4 = u32::from(saturation >= COLOUR_SATURATION_EDGES[3]);
    let level_5 = u32::from(saturation >= COLOUR_SATURATION_EDGES[4]);
    let level = level_1 + level_2 + level_3 + level_4 + level_5;

    let hue = fatan2(cr, cb);
    let turn = (hue + PI) / tau;
    let raw_sector = ffloor(turn * HUE_SECTORS);
    let sector_position = fmax(raw_sector, 0.0);
    let sector_index = to_u32_fast(sector_position);
    let sector = sector_index % COLOUR_HUE_BINS;

    table_index(brightness, level, sector)
}

/// The brightness bin of a block with mean luma `luma` on the 8-bit scale, clamped into the table.
#[inline(always)]
fn brightness_bin(luma: f32) -> u32 {
    let scaled = ffloor(luma / COLOUR_BRIGHTNESS_STEP);
    let clamped = clamp_fast(scaled, 0.0, LAST_BRIGHTNESS);

    to_u32_fast(clamped)
}

/// The histogram bin of a block's log grain, clamped into the histogram.
#[inline(always)]
fn histogram_bin(log_grain: f32) -> u32 {
    let offset = log_grain - COLOUR_HISTOGRAM_LOG_MIN;
    let position = ffloor(offset / COLOUR_HISTOGRAM_LOG_STEP);
    let clamped = clamp_fast(position, 0.0, LAST_HISTOGRAM_BIN);

    to_u32_fast(clamped)
}

/// One block's log grain and mean colour, as a cell record adds them.
#[derive(Copy, Clone)]
struct BlockSums {
    /// The block's log grain.
    log_grain: f32,
    /// The block's mean luma.
    luma: f32,
    /// The block's mean Cb.
    cb: f32,
    /// The block's mean Cr.
    cr: f32,
}

/// Adds one block to the cell record that starts at word `base` of `cells`, in fixed point.
///
/// The log grain clamps to the histogram's range, so the sum and the histogram agree on every
/// block.
#[inline(always)]
fn add_block(cells: &mut [i32], base: u32, block: BlockSums) {
    let clamped_log = clamp_fast(
        block.log_grain,
        COLOUR_HISTOGRAM_LOG_MIN,
        COLOUR_HISTOGRAM_LOG_MAX,
    );
    let log_rounded = fround(clamped_log * COLOUR_LOG_FIXED);
    let log_fixed = to_i32_fast(log_rounded);
    let luma_rounded = fround(block.luma * COLOUR_MEAN_FIXED);
    let luma_fixed = to_i32_fast(luma_rounded);
    let cb_rounded = fround(block.cb * COLOUR_MEAN_FIXED);
    let cb_fixed = to_i32_fast(cb_rounded);
    let cr_rounded = fround(block.cr * COLOUR_MEAN_FIXED);
    let cr_fixed = to_i32_fast(cr_rounded);
    let bin = histogram_bin(block.log_grain);

    add_word(cells, base + COLOUR_CELL_COUNT, 1);
    add_word(cells, base + COLOUR_CELL_LOG_SUM, log_fixed);
    add_word(cells, base + COLOUR_CELL_LUMA_SUM, luma_fixed);
    add_word(cells, base + COLOUR_CELL_CB_SUM, cb_fixed);
    add_word(cells, base + COLOUR_CELL_CR_SUM, cr_fixed);
    add_word(cells, base + COLOUR_CELL_HISTOGRAM + bin, 1);
}

/// Atomically adds `value` to word `index` of `cells`.
#[inline(always)]
fn add_word(cells: &mut [i32], index: u32, value: i32) {
    // SAFETY: every cell record word is inside the slot the host binds.
    let target = unsafe { cells.index_unchecked_mut(index as usize) };
    atomic_add_relaxed_i32(target, value);
}

/// How a plane's samples are packed into words.
#[derive(Copy, Clone)]
struct PlaneFormat {
    /// The samples each word holds, 4, 2 or 1.
    samples_per_word: u32,
    /// Whether each word holds one normalised float sample.
    float: bool,
    /// The samples one row of the plane holds.
    stride: u32,
}

/// The rectangle of a plane a block covers, between `left`, `top` and `right`, `bottom`.
#[derive(Copy, Clone)]
struct Rectangle {
    /// The first column inside the rectangle.
    left: u32,
    /// The first row inside the rectangle.
    top: u32,
    /// The first column past the rectangle.
    right: u32,
    /// The first row past the rectangle.
    bottom: u32,
}

impl Rectangle {
    #[inline(always)]
    fn pixels(self) -> u32 {
        (self.right - self.left) * (self.bottom - self.top)
    }
}

/// Reads sample `index` of a plane as a code on its own scale.
///
/// Word-packed planes hold `samples_per_word` codes per word. A float plane holds one normalised
/// sample per word, with chroma centred on 0.
#[inline(always)]
fn read_sample(plane: &[u32], index: u32, format: PlaneFormat) -> f32 {
    let samples_per_word = format.samples_per_word;
    let bits = udiv_unchecked(32, samples_per_word);
    let mask = u32::MAX >> (32 - bits);
    let word_index = udiv_unchecked(index, samples_per_word);
    let word = read_unchecked(plane, word_index);

    if format.float {
        f32::from_bits(word)
    } else {
        let lane = urem_unchecked(index, samples_per_word);
        let shift = lane * bits;
        let code = (word >> shift) & mask;
        code as f32
    }
}

/// The sum of the samples of `plane` inside `rectangle`, taken by every thread of the workgroup.
///
/// The threads hold a grid of [MEAN_COLUMNS] columns by [MEAN_ROWS] rows, which steps over the
/// rectangle row by row. The caller combines the sums across subgroups.
#[inline(always)]
fn rectangle_sum(plane: &[u32], rectangle: Rectangle, format: PlaneFormat, thread_id: u32) -> f32 {
    let mut sum = 0.0;
    let first_x = rectangle.left + (thread_id & (MEAN_COLUMNS - 1));
    let mut y = rectangle.top + (thread_id >> 4);

    let covers = (y < rectangle.bottom) & (first_x < rectangle.right);
    if !covers {
        return sum;
    }

    loop {
        let mut x = first_x;
        loop {
            let index = y * format.stride + x;
            sum += read_sample(plane, index, format);
            x += MEAN_COLUMNS;

            if x >= rectangle.right {
                break;
            }
        }

        y += MEAN_ROWS;

        if y >= rectangle.bottom {
            break;
        }
    }

    sum
}

/// Sums `planes` subgroup partials from `sums`.
#[cfg(feature = "core-noise")]
#[inline(always)]
fn sum_mean_subgroups(sums: &[f32; MAX_MEAN_SUBGROUPS as usize], planes: u32) -> f32 {
    let mut total = 0.0_f32;
    let mut index = 0_u32;
    loop {
        total += read_unchecked(sums, index);
        index += 1;

        if index >= planes {
            break;
        }
    }

    total
}

/// Push constants for [noise_colour_means].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ColourMeansParams {
    /// The factor from a code to the 8-bit scale.
    pub eight_bit_scale: f32,
    /// The offset that brings a chroma sample back onto its code range.
    pub chroma_bias: f32,
}

/// Writes the mean luma, Cb and Cr of every block of the luma and the chroma noise grids.
///
/// Both grids hold 16x16 blocks of their own plane, with ragged edges truncated. Workgroups in the
/// first rows take the luma grid and the rest take the chroma grid. A luma block averages the
/// chroma pixels its area covers, and a chroma block the luma pixels its area covers. Means are on
/// the 8-bit scale, codes times `eight_bit_scale`, with chroma centred on 0. Float chroma is
/// already centred, so `chroma_bias` lifts it back to the code scale first. The sums reduce in a
/// fixed order, so the means are the same on every run.
#[cfg(feature = "core-noise")]
#[spirv(compute(threads(64)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn noise_colour_means(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_index)] thread_id: u32,
    #[spirv(subgroup_size)] plane_dim: u32,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(push_constant)] params: &ColourMeansParams,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] shift_x: u32,
    #[spirv(spec_constant(id = 3))] shift_y: u32,
    #[spirv(spec_constant(id = 4))] samples_per_word: u32,
    #[spirv(spec_constant(id = 5))] float_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] luma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] cb: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] cr: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] luma_means: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] chroma_means: &mut [f32],
    #[spirv(workgroup)] luma_sums: &mut [f32; MAX_MEAN_SUBGROUPS as usize],
    #[spirv(workgroup)] cb_sums: &mut [f32; MAX_MEAN_SUBGROUPS as usize],
    #[spirv(workgroup)] cr_sums: &mut [f32; MAX_MEAN_SUBGROUPS as usize],
) {
    let step_x = 1 << shift_x;
    let step_y = 1 << shift_y;
    let chroma_width = (width + step_x - 1) >> shift_x;
    let chroma_height = (height + step_y - 1) >> shift_y;
    let luma_blocks_x = (width + NOISE_BLOCK - 1) >> 4;
    let luma_blocks_y = (height + NOISE_BLOCK - 1) >> 4;
    let chroma_blocks_x = (chroma_width + NOISE_BLOCK - 1) >> 4;
    let chroma_blocks_y = (chroma_height + NOISE_BLOCK - 1) >> 4;

    let in_luma_grid = workgroup_id.y < luma_blocks_y;
    let block_x = workgroup_id.x;
    let luma_rows = workgroup_id.y.min(luma_blocks_y);
    let chroma_row = workgroup_id.y - luma_rows;
    let block_y = if in_luma_grid { workgroup_id.y } else { chroma_row };
    let blocks_x = if in_luma_grid {
        luma_blocks_x
    } else {
        chroma_blocks_x
    };
    let blocks_y = if in_luma_grid {
        luma_blocks_y
    } else {
        chroma_blocks_y
    };
    let active = (block_x < blocks_x) & (block_y < blocks_y);

    // A luma block's chroma area rounds outwards, and a chroma block's luma area clips to the plane.
    let own_left = block_x * NOISE_BLOCK;
    let own_top = block_y * NOISE_BLOCK;
    let own_width = if in_luma_grid { width } else { chroma_width };
    let own_height = if in_luma_grid { height } else { chroma_height };
    let own_right = (own_left + NOISE_BLOCK).min(own_width);
    let own_bottom = (own_top + NOISE_BLOCK).min(own_height);

    let covered_left = own_left * step_x;
    let covered_top = own_top * step_y;
    let covered_right = (own_right * step_x).min(width);
    let covered_bottom = (own_bottom * step_y).min(height);
    let luma_rectangle = if in_luma_grid {
        Rectangle {
            left: own_left,
            top: own_top,
            right: own_right,
            bottom: own_bottom,
        }
    } else {
        Rectangle {
            left: covered_left,
            top: covered_top,
            right: covered_right,
            bottom: covered_bottom,
        }
    };

    let rounded_right = (own_right + step_x - 1) >> shift_x;
    let rounded_bottom = (own_bottom + step_y - 1) >> shift_y;
    let chroma_rectangle = if in_luma_grid {
        Rectangle {
            left: own_left >> shift_x,
            top: own_top >> shift_y,
            right: rounded_right,
            bottom: rounded_bottom,
        }
    } else {
        Rectangle {
            left: own_left,
            top: own_top,
            right: own_right,
            bottom: own_bottom,
        }
    };

    let float = float_flag != 0;
    let luma_format = PlaneFormat {
        samples_per_word,
        float,
        stride: width,
    };
    let chroma_format = PlaneFormat {
        samples_per_word,
        float,
        stride: chroma_width,
    };

    let mut luma_part = 0.0_f32;
    let mut cb_part = 0.0_f32;
    let mut cr_part = 0.0_f32;
    if active {
        luma_part = rectangle_sum(luma, luma_rectangle, luma_format, thread_id);
        cb_part = rectangle_sum(cb, chroma_rectangle, chroma_format, thread_id);
        cr_part = rectangle_sum(cr, chroma_rectangle, chroma_format, thread_id);
    }

    let raw_planes = udiv_unchecked(COLOUR_MEAN_THREADS, plane_dim);
    let planes = raw_planes.max(1);
    let subgroup = udiv_unchecked(thread_id, plane_dim);
    let luma_plane = plane_sum(luma_part);
    let cb_plane = plane_sum(cb_part);
    let cr_plane = plane_sum(cr_part);

    if plane_lane == 0 {
        write_unchecked(luma_sums, subgroup, luma_plane);
        write_unchecked(cb_sums, subgroup, cb_plane);
        write_unchecked(cr_sums, subgroup, cr_plane);
    }

    sync_cube();

    if active & (thread_id == 0) {
        let luma_pixels = luma_rectangle.pixels() as f32;
        let chroma_pixels = chroma_rectangle.pixels() as f32;
        let luma_sum = sum_mean_subgroups(luma_sums, planes);
        let cb_sum = sum_mean_subgroups(cb_sums, planes);
        let cr_sum = sum_mean_subgroups(cr_sums, planes);
        let mean_luma = luma_sum / luma_pixels * params.eight_bit_scale;
        let raw_cb = cb_sum / chroma_pixels + params.chroma_bias;
        let raw_cr = cr_sum / chroma_pixels + params.chroma_bias;
        let mean_cb = raw_cb * params.eight_bit_scale - COLOUR_CHROMA_CENTRE;
        let mean_cr = raw_cr * params.eight_bit_scale - COLOUR_CHROMA_CENTRE;
        let base = (block_y * blocks_x + block_x) * COLOUR_MEAN_FIELDS;

        if in_luma_grid {
            write_unchecked(luma_means, base, mean_luma);
            write_unchecked(luma_means, base + 1, mean_cb);
            write_unchecked(luma_means, base + 2, mean_cr);
        } else {
            write_unchecked(chroma_means, base, mean_luma);
            write_unchecked(chroma_means, base + 1, mean_cb);
            write_unchecked(chroma_means, base + 2, mean_cr);
        }
    }
}

/// Push constants for [noise_colour_accumulate].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ColourAccumulateParams {
    /// The factor from a normalised residual to the 8-bit scale.
    pub grain_scale: f32,
    /// The first word of the frame's sums in `cells`.
    pub slot_base: u32,
}

/// Adds every measurable block of one slot's stats to one frame's cell sums.
///
/// The frame's sums start at word `slot_base` of `cells`, which [noise_colour_clear] zeroed.
/// Thread `i` takes block `i`. Each channel judges the block on its own residual. A block joins a
/// channel when its mean residual passes the static gate, its mean luma sits between 20 and 240
/// codes and its grain is above the channel's floor. Its grain is the residual's sigma times
/// `grain_scale`, on the 8-bit scale. It then adds its count, log grain, mean colour and a
/// histogram count to channel `c`'s cell of its colour. Without `luma` the block also adds to
/// channel `c`'s plane record past every channel's cells.
///
/// `sqrt_2` and `tau` come from the host as `f32` bits, so their divides stay divides.
#[cfg(feature = "core-noise")]
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn noise_colour_accumulate(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &ColourAccumulateParams,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] channels: u32,
    #[spirv(spec_constant(id = 3))] luma_flag: u32,
    #[spirv(spec_constant(id = 4))] sqrt_2_bits: u32,
    #[spirv(spec_constant(id = 5))] tau_bits: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] records: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] means: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] cells: &mut [i32],
) {
    let luma = luma_flag != 0;
    let sqrt_2 = f32::from_bits(sqrt_2_bits);
    let tau = f32::from_bits(tau_bits);

    let blocks_x = width.div_ceil(NOISE_BLOCK);
    let blocks = blocks_x * height.div_ceil(NOISE_BLOCK);
    let block_len = record_len(channels);
    let grain_floor = if luma {
        COLOUR_LUMA_GRAIN_FLOOR
    } else {
        COLOUR_CHROMA_GRAIN_FLOOR
    };
    let extra_base = channels * COLOUR_CELLS;

    let index = global_id.x;

    // Every thread reads its block from a clamped index, so the descriptors load first.
    let block = index.min(blocks - 1);
    let mean_base = block * COLOUR_MEAN_FIELDS;
    let mean_luma = read_unchecked(means, mean_base);
    let mean_cb = read_unchecked(means, mean_base + 1);
    let mean_cr = read_unchecked(means, mean_base + 2);
    let record_base = block * block_len;
    let sum_d_0 = read_unchecked(records, record_base);
    let sum_d_1 = read_unchecked(records, record_base + 1);
    let sum_d2_0 = read_unchecked(records, record_base + channels);
    let sum_d2_1 = read_unchecked(records, record_base + channels + 1);
    let sums_d = [sum_d_0, sum_d_1];
    let sums_d2 = [sum_d2_0, sum_d2_1];

    if index < blocks {
        let block_x = index % blocks_x;
        let block_y = index / blocks_x;
        let block_width = NOISE_BLOCK.min(width - block_x * NOISE_BLOCK);
        let block_height = NOISE_BLOCK.min(height - block_y * NOISE_BLOCK);
        let pixels = (block_width * block_height) as f32;

        let cell = colour_cell(mean_luma, mean_cb, mean_cr, tau);
        let in_range = (mean_luma > COLOUR_LUMA_MIN) & (mean_luma < COLOUR_LUMA_MAX);

        unroll!(CHANNEL in 0..2 => {
            if CHANNEL < channels {
                let sum_d = sums_d[CHANNEL as usize];
                let sum_d2 = sums_d2[CHANNEL as usize];
                let (mean, _, sigma) = residual_sigma(sum_d, sum_d2, pixels, sqrt_2);
                let grain = sigma * params.grain_scale;
                let static_block = mean.abs() < STATIC_GATE;
                let joins = in_range & static_block & (grain > grain_floor);

                if joins {
                    let log_grain = flog(grain);
                    let sums = BlockSums {
                        log_grain,
                        luma: mean_luma,
                        cb: mean_cb,
                        cr: mean_cr,
                    };
                    let record = CHANNEL * COLOUR_CELLS + cell;
                    let cell_word = params.slot_base + record * COLOUR_CELL_WORDS;
                    add_block(cells, cell_word, sums);

                    if !luma {
                        let plane_record = extra_base + CHANNEL;
                        let plane_word = params.slot_base + plane_record * COLOUR_CELL_WORDS;
                        add_block(cells, plane_word, sums);
                    }
                }
            }
        });
    }
}

/// Push constants for [noise_colour_clear].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ColourClearParams {
    /// The first word of the frame's sums in `cells`.
    pub slot_base: u32,
}

/// Zeroes the `words` words of one frame's cell sums, which start at word `slot_base` of `cells`.
#[cfg(feature = "core-noise")]
#[spirv(compute(threads(256)))]
pub fn noise_colour_clear(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &ColourClearParams,
    #[spirv(spec_constant(id = 0))] words: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] cells: &mut [i32],
) {
    let index = global_id.x;

    if index < words {
        write_unchecked(cells, params.slot_base + index, 0);
    }
}

/// Push constants for [noise_colour_window].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ColourWindowParams {
    /// The oldest stream frame of the window.
    pub first: u32,
    /// The newest stream frame of the window.
    pub last: u32,
    /// The ring slots of `cells`.
    pub capacity: u32,
}

/// Sums the cell sums of the frames `first..=last` into the window's sums.
///
/// Stream frame `frame` holds its sums in ring slot `frame % capacity`, `words` words each. Thread
/// `i` takes word `i`. Fixed-point words decode back to their own units, so the window holds counts,
/// log grain and colour on the 8-bit scale. Frames add from the oldest to the newest, so the same
/// frames give the same sums whatever the stream read before them.
#[cfg(feature = "core-noise")]
#[spirv(compute(threads(256)))]
pub fn noise_colour_window(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &ColourWindowParams,
    #[spirv(spec_constant(id = 0))] words: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] cells: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] window: &mut [f32],
) {
    let index = global_id.x;

    // Every thread reads the first frame's word from a clamped index, so the descriptor loads first.
    let word_index = index.min(words - 1);
    let first_slot = params.first % params.capacity;
    let first_fixed = read_unchecked(cells, first_slot * words + word_index);

    if index < words {
        let word = index % COLOUR_CELL_WORDS;
        let is_log = word == COLOUR_CELL_LOG_SUM;
        let past_log = word >= COLOUR_CELL_LUMA_SUM;
        let before_histogram = word < COLOUR_CELL_HISTOGRAM;
        let is_mean = past_log & before_histogram;
        let mean_scale = if is_mean { MEAN_DECODE } else { 1.0 };
        let scale = if is_log { LOG_DECODE } else { mean_scale };

        let mut sum = 0.0;
        if params.first <= params.last {
            let mut fixed = first_fixed;
            let mut frame = params.first;
            loop {
                sum += fixed as f32 * scale;
                frame += 1;

                if frame > params.last {
                    break;
                }

                let slot = frame % params.capacity;
                fixed = read_unchecked(cells, slot * words + index);
            }
        }

        write_unchecked(window, index, sum);
    }
}

/// Writes every colour cell's level from the window's sums, leaving out the blocks above the cell's
/// ceiling.
///
/// Thread `c` takes colour cell `c` of `cells` cells, and `ceilings[c]` is the highest log grain the
/// cell keeps. A ceiling past the histogram keeps every block. The kept blocks come from the cell's
/// histogram, with a bin the ceiling splits kept in proportion. With `mean_level`, the level is the
/// mean log grain of the kept blocks, taken from the exact sum less the dropped blocks. Otherwise it
/// is the median of the kept blocks' log grain, interpolated within its bin. Each cell writes its
/// kept count, then its level, which is 0 when it keeps nothing.
#[cfg(feature = "core-noise")]
#[spirv(compute(threads(256)))]
pub fn noise_colour_levels(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(spec_constant(id = 0))] cells: u32,
    #[spirv(spec_constant(id = 1))] mean_level_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] window: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ceilings: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] levels: &mut [f32],
) {
    let cell = global_id.x;

    // Every thread reads its cell from a clamped index, so the descriptors load first.
    let read_cell = cell.min(cells - 1);
    let base = read_cell * COLOUR_CELL_WORDS;
    let ceiling = read_unchecked(ceilings, read_cell);
    let count = read_unchecked(window, base + COLOUR_CELL_COUNT);
    let log_sum = read_unchecked(window, base + COLOUR_CELL_LOG_SUM);

    if cell < cells {
        let histogram = base + COLOUR_CELL_HISTOGRAM;

        let mut dropped = 0.0;
        let mut dropped_log = 0.0;
        let mut bin = 0;
        loop {
            let bin_count = read_unchecked(window, histogram + bin);
            let low = COLOUR_HISTOGRAM_LOG_MIN + bin as f32 * COLOUR_HISTOGRAM_LOG_STEP;
            let high = low + COLOUR_HISTOGRAM_LOG_STEP;
            let above_steps = (high - ceiling) / COLOUR_HISTOGRAM_LOG_STEP;
            let above = clamp_fast(above_steps, 0.0, 1.0);
            let cut = fmax(low, ceiling);

            dropped += bin_count * above;
            dropped_log += bin_count * above * (cut + high) * 0.5;
            bin += 1;

            if bin >= COLOUR_HISTOGRAM_BINS {
                break;
            }
        }

        let kept = fmax(count - dropped, 0.0);
        let mut level = 0.0;

        if mean_level_flag != 0 {
            let divisor = fmax(kept, 1.0);
            level = (log_sum - dropped_log) / divisor;
        } else {
            let target = kept * 0.5;
            let mut below = 0.0;
            let mut found = false;

            let mut bin = 0;
            loop {
                let bin_count = read_unchecked(window, histogram + bin);
                let low = COLOUR_HISTOGRAM_LOG_MIN + bin as f32 * COLOUR_HISTOGRAM_LOG_STEP;
                let high = low + COLOUR_HISTOGRAM_LOG_STEP;
                let above_steps = (high - ceiling) / COLOUR_HISTOGRAM_LOG_STEP;
                let above = clamp_fast(above_steps, 0.0, 1.0);
                let kept_share = 1.0 - above;
                let kept_count = bin_count * kept_share;
                let reaches = (below + kept_count >= target) & (kept_count > 0.0);

                if !found & reaches {
                    let fraction = (target - below) / kept_count;
                    level = low + fraction * kept_share * COLOUR_HISTOGRAM_LOG_STEP;
                    found = true;
                }

                below += kept_count;
                bin += 1;

                if bin >= COLOUR_HISTOGRAM_BINS {
                    break;
                }
            }
        }

        let has_blocks = kept > 0.0;
        let output = cell * COLOUR_LEVEL_FIELDS;
        let written_level = if has_blocks { level } else { 0.0 };
        write_unchecked(levels, output, kept);
        write_unchecked(levels, output + 1, written_level);
    }
}
