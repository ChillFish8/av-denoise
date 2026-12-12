use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::fill::{FrameSize, Threads, TileLayout, fill_center_tile, read_tile_line};
use super::sums::{patch_sum, row_sums};
use super::window_entries;
use crate::helpers::{fadd_unfused, ffma, fmax, read_unchecked, sync_cube, udiv_unchecked, write_unchecked};
use crate::nlmeans::helpers::{
    Line,
    distance_tile_words,
    expanded_tile_words,
    read_clamped_line,
    row_sum_words,
    scaled_sum_sq,
    welsch_weight,
};
use crate::sized::sized_entries;

/// Adds the window sums into the existing accumulator buffers.
pub const WINDOW_MODE_ACCUMULATE: u32 = 0;

/// Writes the window sums directly without reading the accumulator buffers.
pub const WINDOW_MODE_OVERWRITE: u32 = 1;

/// Finishes the spatial pilot directly into the output ring slot.
pub const WINDOW_MODE_FINISH: u32 = 2;

/// Push constants for the single window entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct SingleWindowParams {
    /// The ring slot of the frame weighed against itself.
    pub frame_t: u32,
    /// The word of the derived buffer that holds the strength.
    pub h2_field: u32,
    /// How the epilogue writes results, 0 to accumulate, 1 to overwrite, or 2 to finish.
    pub mode: u32,
    /// Self-weight multiplier used when `mode` is [WINDOW_MODE_FINISH].
    pub wref: f32,
    /// Output ring slot written when `mode` is [WINDOW_MODE_FINISH].
    pub output_frame: u32,
}

/// The pixel one thread weighs and its place in the workgroup.
#[derive(Copy, Clone)]
pub(super) struct WindowPixel {
    /// The column in the workgroup's block.
    pub local_x: u32,
    /// The row in the workgroup's block.
    pub local_y: u32,
    /// The column in the frame.
    pub global_x: u32,
    /// The row in the frame.
    pub global_y: u32,
    /// Whether the pixel lies inside the frame.
    pub in_image: bool,
}

impl WindowPixel {
    #[inline(always)]
    pub(super) fn new<const BX: u32, const BY: u32>(
        group: UVec3,
        local: UVec3,
        size: FrameSize,
    ) -> WindowPixel {
        let global_x = group.x * BX + local.x;
        let global_y = group.y * BY + local.y;
        let in_image = (global_x < size.width) & (global_y < size.height);

        WindowPixel {
            local_x: local.x,
            local_y: local.y,
            global_x,
            global_y,
            in_image,
        }
    }

    /// The pixel's own element in the expanded centre tile.
    #[inline(always)]
    pub(super) fn centre_index(&self, layout: TileLayout) -> u32 {
        let own_x = self.local_x + layout.patch_radius;
        let own_y = self.local_y + layout.patch_radius;

        layout.centre_index(own_x, own_y)
    }

    /// The pixel's expanded tile element shifted by `shift_x`, `shift_y`.
    #[inline(always)]
    pub(super) fn shifted_index(&self, layout: TileLayout, shift_x: u32, shift_y: u32) -> u32 {
        let own_x = self.local_x + layout.patch_radius;
        let own_y = self.local_y + layout.patch_radius;

        layout.shifted_index(own_x, own_y, shift_x, shift_y)
    }
}

/// The running sums of one pixel's weighted neighbours.
#[derive(Copy, Clone)]
pub(super) struct WindowSums {
    /// The weighted neighbour sum, one lane per channel.
    accum: Line,
    /// The sum of the weights.
    weight_sum: f32,
    /// The largest weight.
    max_weight: f32,
}

impl WindowSums {
    #[inline(always)]
    pub(super) fn zero() -> WindowSums {
        let accum = Line {
            first: 0.0,
            second: 0.0,
        };

        WindowSums {
            accum,
            weight_sum: 0.0,
            max_weight: 0.0,
        }
    }

    /// Adds `neighbour` at `weight`, each lane fused into its running sum.
    #[inline(always)]
    pub(super) fn add<const CH: u32>(&mut self, neighbour: Line, weight: f32) {
        self.accum.first = ffma(neighbour.first, weight, self.accum.first);
        if CH == 2 {
            self.accum.second = ffma(neighbour.second, weight, self.accum.second);
        }

        self.weight_sum += weight;
        self.max_weight = fmax(self.max_weight, weight);
    }

    /// Adds a forward and backward neighbour pair at their weights, fusing each lane in order.
    #[inline(always)]
    pub(super) fn add_pair<const CH: u32>(
        &mut self,
        forward: Line,
        weight_fwd: f32,
        backward: Line,
        weight_bwd: f32,
    ) {
        let after_fwd = ffma(forward.first, weight_fwd, self.accum.first);
        self.accum.first = ffma(backward.first, weight_bwd, after_fwd);
        if CH == 2 {
            let after_fwd_second = ffma(forward.second, weight_fwd, self.accum.second);
            self.accum.second = ffma(backward.second, weight_bwd, after_fwd_second);
        }

        let pair_weight = weight_fwd + weight_bwd;
        self.weight_sum += pair_weight;
        let pair_max = fmax(weight_fwd, weight_bwd);
        self.max_weight = fmax(self.max_weight, pair_max);
    }

    /// Adds the sums into the pixel's words of `accum`, `weight_sum` and `max_weight`.
    #[inline(always)]
    pub(super) fn store<const CH: u32>(
        &self,
        accum: &mut [f32],
        weight_sum: &mut [f32],
        max_weight: &mut [f32],
        pixel: u32,
    ) {
        let first_word = pixel * CH;
        let current_first = read_unchecked(accum, first_word);
        let first = current_first + self.accum.first;
        write_unchecked(accum, first_word, first);

        if CH == 2 {
            let current_second = read_unchecked(accum, first_word + 1);
            let second = current_second + self.accum.second;
            write_unchecked(accum, first_word + 1, second);
        }

        let current_sum = read_unchecked(weight_sum, pixel);
        let sum = current_sum + self.weight_sum;
        write_unchecked(weight_sum, pixel, sum);

        let current_max = read_unchecked(max_weight, pixel);
        let max = fmax(current_max, self.max_weight);
        write_unchecked(max_weight, pixel, max);
    }

    /// Writes the sums directly into `accum`, `weight_sum` and `max_weight`.
    #[inline(always)]
    pub(super) fn overwrite<const CH: u32>(
        &self,
        accum: &mut [f32],
        weight_sum: &mut [f32],
        max_weight: &mut [f32],
        pixel: u32,
    ) {
        let first_word = pixel * CH;
        write_unchecked(accum, first_word, self.accum.first);

        if CH == 2 {
            write_unchecked(accum, first_word + 1, self.accum.second);
        }

        write_unchecked(weight_sum, pixel, self.weight_sum);
        write_unchecked(max_weight, pixel, self.max_weight);
    }

    /// Normalises the sums with `original` and writes the denoised pixel to `output`.
    #[inline(always)]
    pub(super) fn finish<const CH: u32>(
        &self,
        output: &mut [f32],
        output_pixel: u32,
        original: Line,
        wref: f32,
    ) {
        let self_weight = wref * self.max_weight;
        let denominator = fadd_unfused(self_weight, self.weight_sum);
        let first_word = output_pixel * CH;

        if denominator > 1e-30 {
            let inv_denominator = 1.0 / denominator;
            let weighted_first = ffma(original.first, self_weight, self.accum.first);
            let value_first = weighted_first * inv_denominator;
            write_unchecked(output, first_word, value_first);

            if CH == 2 {
                let weighted_second = ffma(original.second, self_weight, self.accum.second);
                let value_second = weighted_second * inv_denominator;
                write_unchecked(output, first_word + 1, value_second);
            }
        } else {
            write_unchecked(output, first_word, original.first);

            if CH == 2 {
                write_unchecked(output, first_word + 1, original.second);
            }
        }
    }
}

/// The scaled squared distance between two pixels.
#[inline(always)]
pub(super) fn distance<const CH: u32>(centre: Line, neighbour: Line) -> f32 {
    let diff = centre - neighbour;

    scaled_sum_sq::<CH>(diff)
}

/// Fails to compile unless the workgroup arrays hold the bucket's largest tiles.
#[inline(always)]
pub(super) fn check_array_sizes<
    const CH: u32,
    const BX: u32,
    const BY: u32,
    const SEPARABLE: bool,
    const MAX_P: u32,
    const MAX_R: u32,
    const EXPANDED: usize,
    const TILE: usize,
    const ROW_SUMS: usize,
    const PAIR: bool,
>() {
    const {
        let center_halo = if PAIR { MAX_P } else { MAX_R };
        assert!(EXPANDED == expanded_tile_words(BX, BY, center_halo, CH) as usize);
        assert!(TILE == distance_tile_words(BX, BY, MAX_P) as usize);
        assert!(ROW_SUMS == row_sum_words(SEPARABLE, BX, BY, MAX_P) as usize);
    }
}

/// Waits for the distance tile, then sums its rows into `row_sums` when `SEPARABLE` is set.
///
/// Every thread of the workgroup must call it.
#[inline(always)]
fn finish_distances<
    const BX: u32,
    const BY: u32,
    const SEPARABLE: bool,
    const TILE: usize,
    const ROW_SUMS: usize,
>(
    smem_dist: &[f32; TILE],
    row_sums_out: &mut [f32; ROW_SUMS],
    threads: Threads,
    layout: TileLayout,
) {
    sync_cube();

    if SEPARABLE {
        row_sums::<BX, BY, TILE, ROW_SUMS>(smem_dist, row_sums_out, threads, layout);
        sync_cube();
    }
}

/// The weight of the pixel's neighbour at window offset `lut_index`, from its patch distance.
#[inline(always)]
fn offset_weight<const BX: u32, const SEPARABLE: bool, const TILE: usize, const ROW_SUMS: usize>(
    smem_dist: &[f32; TILE],
    row_sums_in: &[f32; ROW_SUMS],
    pixel: WindowPixel,
    layout: TileLayout,
    offsets: &[f32],
    lut_index: u32,
    h2_inv_norm: f32,
) -> f32 {
    let patch_distance = patch_sum::<BX, SEPARABLE, TILE, ROW_SUMS>(
        smem_dist,
        row_sums_in,
        pixel.local_x,
        pixel.local_y,
        layout,
    );
    let offset = read_unchecked(offsets, lut_index);

    welsch_weight(patch_distance, h2_inv_norm, offset)
}

/// Fills `smem_dist` with per-pixel distances between `smem_center` and its shifted copy.
#[inline(always)]
fn fill_single_distances<const CH: u32, const EXPANDED: usize, const TILE: usize>(
    smem_center: &[f32; EXPANDED],
    smem_dist: &mut [f32; TILE],
    layout: TileLayout,
    threads: Threads,
    shift_x: u32,
    shift_y: u32,
) {
    // Every thread's id lies inside the tile, so the fill runs at least once.
    let mut tile_index = threads.id;

    loop {
        let tile_y = udiv_unchecked(tile_index, layout.tile_width);
        let tile_x = tile_index - tile_y * layout.tile_width;
        let centre_index = layout.centre_index(tile_x, tile_y);
        let centre = read_tile_line::<CH, EXPANDED>(smem_center, centre_index);
        let shifted_index = layout.shifted_index(tile_x, tile_y, shift_x, shift_y);
        let source = read_tile_line::<CH, EXPANDED>(smem_center, shifted_index);
        let tile_distance = distance::<CH>(centre, source);
        write_unchecked(smem_dist, tile_index, tile_distance);
        tile_index += threads.count;

        if tile_index >= layout.tile_elems {
            break;
        }
    }
}

/// Accumulates a frame against itself over the whole search window, the spatial-only case.
///
/// Walks the whole search window, row by row, and skips the zero offset.
///
/// The strength is word `h2_field` of the derived buffer `noise`. `offsets` holds one noise floor
/// offset per window offset, row-major over the window.
///
/// Every offset fills the distance tile from `smem_center`. With `SEPARABLE` set, each distance
/// tile is first summed along its rows, and each pixel then sums a column of those row sums.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
#[inline(always)]
pub(crate) fn nlm_window_single<
    const CH: u32,
    const BX: u32,
    const BY: u32,
    const SEPARABLE: bool,
    const MAX_P: u32,
    const MAX_R: u32,
    const EXPANDED: usize,
    const TILE: usize,
    const ROW_SUMS: usize,
>(
    group: UVec3,
    local: UVec3,
    params: &SingleWindowParams,
    width: u32,
    height: u32,
    patch_radius: u32,
    search_radius: u32,
    input: &[f32],
    accum: &mut [f32],
    weight_sum: &mut [f32],
    max_weight: &mut [f32],
    noise: &[f32],
    offsets: &[f32],
    smem_center: &mut [f32; EXPANDED],
    smem_dist: &mut [f32; TILE],
    row_sums: &mut [f32; ROW_SUMS],
) {
    check_array_sizes::<CH, BX, BY, SEPARABLE, MAX_P, MAX_R, EXPANDED, TILE, ROW_SUMS, false>();

    let size = FrameSize { width, height };
    let layout = TileLayout::new::<BX, BY>(group.x, group.y, patch_radius, search_radius);
    let threads = Threads {
        id: local.y * BX + local.x,
        count: BX * BY,
    };
    let pixel = WindowPixel::new::<BX, BY>(group, local, size);
    let h2_inv_norm = read_unchecked(noise, params.h2_field);
    let frame_t = params.frame_t;

    fill_center_tile::<CH, EXPANDED>(input, smem_center, layout, frame_t, threads, size);
    sync_cube();

    let reach = search_radius as i32;
    let side = 2 * search_radius + 1;
    let mut sums = WindowSums::zero();
    let mut q_y = -reach;

    loop {
        let shift_y = (q_y + reach) as u32;
        let mut q_x = -reach;

        loop {
            let centre_offset = (q_x == 0) & (q_y == 0);

            if !centre_offset {
                let shift_x = (q_x + reach) as u32;
                fill_single_distances::<CH, EXPANDED, TILE>(
                    smem_center,
                    smem_dist,
                    layout,
                    threads,
                    shift_x,
                    shift_y,
                );
                finish_distances::<BX, BY, SEPARABLE, TILE, ROW_SUMS>(smem_dist, row_sums, threads, layout);

                if pixel.in_image {
                    let lut_index = shift_y * side + shift_x;
                    let weight = offset_weight::<BX, SEPARABLE, TILE, ROW_SUMS>(
                        smem_dist,
                        row_sums,
                        pixel,
                        layout,
                        offsets,
                        lut_index,
                        h2_inv_norm,
                    );
                    let neighbour_index = pixel.shifted_index(layout, shift_x, shift_y);
                    let neighbour = read_tile_line::<CH, EXPANDED>(smem_center, neighbour_index);
                    sums.add::<CH>(neighbour, weight);
                }

                if !SEPARABLE {
                    // Direct patch sums read the distance tile that the next offset overwrites.
                    sync_cube();
                }
            }

            q_x += 1;

            if q_x > reach {
                break;
            }
        }

        q_y += 1;

        if q_y > reach {
            break;
        }
    }

    if pixel.in_image {
        if params.mode == WINDOW_MODE_FINISH {
            let centre_index = pixel.centre_index(layout);
            let original = read_tile_line::<CH, EXPANDED>(smem_center, centre_index);
            let output_pixel = (params.output_frame * height + pixel.global_y) * width + pixel.global_x;
            sums.finish::<CH>(accum, output_pixel, original, params.wref);
        } else if params.mode == WINDOW_MODE_OVERWRITE {
            let pixel_index = pixel.global_y * width + pixel.global_x;
            sums.overwrite::<CH>(accum, weight_sum, max_weight, pixel_index);
        } else {
            let pixel_index = pixel.global_y * width + pixel.global_x;
            sums.store::<CH>(accum, weight_sum, max_weight, pixel_index);
        }
    }
}

/// The reference-ring version of [nlm_window_single].
///
/// Distances are read from `reference`, while the accumulated pixels still come from `input`.
/// Every offset fills the whole distance tile from `smem_center`.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
#[inline(always)]
pub(crate) fn nlm_window_single_ref<
    const CH: u32,
    const BX: u32,
    const BY: u32,
    const SEPARABLE: bool,
    const MAX_P: u32,
    const MAX_R: u32,
    const EXPANDED: usize,
    const TILE: usize,
    const ROW_SUMS: usize,
>(
    group: UVec3,
    local: UVec3,
    params: &SingleWindowParams,
    width: u32,
    height: u32,
    patch_radius: u32,
    search_radius: u32,
    input: &[f32],
    reference: &[f32],
    accum: &mut [f32],
    weight_sum: &mut [f32],
    max_weight: &mut [f32],
    noise: &[f32],
    offsets: &[f32],
    smem_center: &mut [f32; EXPANDED],
    smem_dist: &mut [f32; TILE],
    row_sums: &mut [f32; ROW_SUMS],
) {
    check_array_sizes::<CH, BX, BY, SEPARABLE, MAX_P, MAX_R, EXPANDED, TILE, ROW_SUMS, false>();

    let size = FrameSize { width, height };
    let layout = TileLayout::new::<BX, BY>(group.x, group.y, patch_radius, search_radius);
    let threads = Threads {
        id: local.y * BX + local.x,
        count: BX * BY,
    };
    let pixel = WindowPixel::new::<BX, BY>(group, local, size);
    let h2_inv_norm = read_unchecked(noise, params.h2_field);
    let frame_t = params.frame_t;

    fill_center_tile::<CH, EXPANDED>(reference, smem_center, layout, frame_t, threads, size);
    sync_cube();

    let reach = search_radius as i32;
    let side = 2 * search_radius + 1;
    let mut sums = WindowSums::zero();
    let mut q_y = -reach;

    loop {
        let shift_y = (q_y + reach) as u32;
        let mut q_x = -reach;

        loop {
            let centre_offset = (q_x == 0) & (q_y == 0);

            if !centre_offset {
                let shift_x = (q_x + reach) as u32;
                fill_single_distances::<CH, EXPANDED, TILE>(
                    smem_center,
                    smem_dist,
                    layout,
                    threads,
                    shift_x,
                    shift_y,
                );
                finish_distances::<BX, BY, SEPARABLE, TILE, ROW_SUMS>(smem_dist, row_sums, threads, layout);

                if pixel.in_image {
                    let lut_index = shift_y * side + shift_x;
                    let weight = offset_weight::<BX, SEPARABLE, TILE, ROW_SUMS>(
                        smem_dist,
                        row_sums,
                        pixel,
                        layout,
                        offsets,
                        lut_index,
                        h2_inv_norm,
                    );
                    let neighbour_x = pixel.global_x as i32 + q_x;
                    let neighbour_y = pixel.global_y as i32 + q_y;
                    let neighbour =
                        read_clamped_line::<CH>(input, neighbour_x, neighbour_y, frame_t, width, height);
                    sums.add::<CH>(neighbour, weight);
                }

                if !SEPARABLE {
                    // Direct patch sums read the distance tile that the next offset overwrites.
                    sync_cube();
                }
            }

            q_x += 1;

            if q_x > reach {
                break;
            }
        }

        q_y += 1;

        if q_y > reach {
            break;
        }
    }

    if pixel.in_image {
        let pixel_index = pixel.global_y * width + pixel.global_x;
        if params.mode == WINDOW_MODE_OVERWRITE {
            sums.overwrite::<CH>(accum, weight_sum, max_weight, pixel_index);
        } else {
            sums.store::<CH>(accum, weight_sum, max_weight, pixel_index);
        }
    }
}

#[cfg(feature = "nlmeans-window-single")]
window_entries!(
    nlm_window_single SingleWindowParams,
    (
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] accum: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] weight_sum: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] max_weight: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] noise: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] offsets: &[f32],
    )
);

#[cfg(feature = "nlmeans-window-single")]
window_entries!(
    nlm_window_single_ref SingleWindowParams,
    (
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] reference: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] accum: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] weight_sum: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] max_weight: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] noise: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] offsets: &[f32],
    )
);
