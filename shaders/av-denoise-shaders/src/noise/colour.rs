use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{COLOUR_MEAN_FIELDS, NOISE_BLOCK};
use crate::helpers::{plane_sum, read_unchecked, sync_cube, udiv_unchecked, urem_unchecked, write_unchecked};

/// The threads of one block-mean workgroup, each summing a stride of the block's pixels.
const COLOUR_MEAN_THREADS: u32 = 64;

/// Maximum subgroups in one block-mean workgroup, sized for 16-wide subgroups.
const MAX_MEAN_SUBGROUPS: u32 = COLOUR_MEAN_THREADS / 16;

/// The columns of a block-mean workgroup's thread grid, one block row wide.
const MEAN_COLUMNS: u32 = NOISE_BLOCK;

/// The rows of a block-mean workgroup's thread grid.
const MEAN_ROWS: u32 = COLOUR_MEAN_THREADS / MEAN_COLUMNS;

const _: () = assert!(
    MEAN_COLUMNS == 16 && COLOUR_MEAN_THREADS == 64,
    "the bit shifts and subgroup scratch assume 16 columns and 64 threads"
);

/// The chroma code of no colour, on the 8-bit scale.
const COLOUR_CHROMA_CENTRE: f32 = 128.0;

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
