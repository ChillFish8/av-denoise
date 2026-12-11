use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::fill::{FrameSize, Threads, TileLayout, fill_center_tile, halo_slot_index, read_tile_line};
use super::sums::{patch_sum, row_sums};
use super::window_entries;
use crate::helpers::{ffma, fmax, read_unchecked, sync_cube, write_unchecked};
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

/// Push constants for the single window entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct SingleWindowParams {
    /// The ring slot of the frame weighed against itself.
    pub frame_t: u32,
    /// The word of the derived buffer that holds the strength.
    pub h2_field: u32,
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

    /// The pixel's distance tile element.
    #[inline(always)]
    pub(super) fn tile_index(&self, layout: TileLayout) -> u32 {
        let own_x = self.local_x + layout.patch_radius;
        let own_y = self.local_y + layout.patch_radius;

        own_y * layout.tile_width + own_x
    }

    /// The pixel's expanded tile element.
    #[inline(always)]
    pub(super) fn centre_index(&self, layout: TileLayout) -> u32 {
        let own_x = self.local_x + layout.patch_radius;
        let own_y = self.local_y + layout.patch_radius;

        layout.centre_index(own_x, own_y)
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
>() {
    const {
        assert!(EXPANDED == expanded_tile_words(BX, BY, MAX_R, CH) as usize);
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

/// Accumulates a frame against itself over the whole search window, the spatial-only case.
///
/// Walks the whole search window, row by row, and skips the zero offset.
///
/// The strength is word `h2_field` of the derived buffer `noise`. `offsets` holds one noise floor
/// offset per window offset, row-major over the window.
///
/// Each thread writes its own pixel's distance, then the workgroup fills the halo around the
/// block. With `SEPARABLE` set, each distance tile is first summed along its rows, and each pixel
/// then sums a column of those row sums.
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
    check_array_sizes::<CH, BX, BY, SEPARABLE, MAX_P, MAX_R, EXPANDED, TILE, ROW_SUMS>();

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

    let own_index = pixel.tile_index(layout);
    let own_centre_index = pixel.centre_index(layout);
    let own_centre = read_tile_line::<CH, EXPANDED>(smem_center, own_centre_index);
    let reach = search_radius as i32;
    let side = 2 * search_radius + 1;
    let mut sums = WindowSums::zero();
    let mut q_y = -reach;

    loop {
        let mut q_x = -reach;

        loop {
            let centre_offset = (q_x == 0) & (q_y == 0);

            if !centre_offset {
                let neighbour_x = pixel.global_x as i32 + q_x;
                let neighbour_y = pixel.global_y as i32 + q_y;
                let neighbour =
                    read_clamped_line::<CH>(input, neighbour_x, neighbour_y, frame_t, width, height);
                let own_distance = distance::<CH>(own_centre, neighbour);
                write_unchecked(smem_dist, own_index, own_distance);

                let mut halo = threads.id;
                if halo < layout.halo_elems {
                    loop {
                        let tile_index = halo_slot_index::<BX, BY>(halo, layout);
                        let tile_x = tile_index % layout.tile_width;
                        let tile_y = tile_index / layout.tile_width;
                        let centre_index = layout.centre_index(tile_x, tile_y);
                        let centre = read_tile_line::<CH, EXPANDED>(smem_center, centre_index);
                        let source_x = layout.tile_x0 + tile_x as i32 + q_x;
                        let source_y = layout.tile_y0 + tile_y as i32 + q_y;
                        let source =
                            read_clamped_line::<CH>(input, source_x, source_y, frame_t, width, height);
                        let halo_distance = distance::<CH>(centre, source);
                        write_unchecked(smem_dist, tile_index, halo_distance);
                        halo += threads.count;

                        if halo >= layout.halo_elems {
                            break;
                        }
                    }
                }

                finish_distances::<BX, BY, SEPARABLE, TILE, ROW_SUMS>(smem_dist, row_sums, threads, layout);

                if pixel.in_image {
                    let lut_row = (q_y + reach) as u32;
                    let lut_column = (q_x + reach) as u32;
                    let lut_index = lut_row * side + lut_column;
                    let weight = offset_weight::<BX, SEPARABLE, TILE, ROW_SUMS>(
                        smem_dist,
                        row_sums,
                        pixel,
                        layout,
                        offsets,
                        lut_index,
                        h2_inv_norm,
                    );
                    sums.add::<CH>(neighbour, weight);
                }

                // The next offset overwrites the distance tile.
                sync_cube();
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
        sums.store::<CH>(accum, weight_sum, max_weight, pixel_index);
    }
}

/// The reference-ring version of [nlm_window_single].
///
/// Distances are read from `reference`, while the accumulated pixels still come from `input`.
/// Every offset fills the whole distance tile from `reference`.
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
    check_array_sizes::<CH, BX, BY, SEPARABLE, MAX_P, MAX_R, EXPANDED, TILE, ROW_SUMS>();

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
        let mut q_x = -reach;

        loop {
            let centre_offset = (q_x == 0) & (q_y == 0);

            if !centre_offset {
                // Every thread's id lies inside the tile, so the fill runs at least once.
                let mut tile_index = threads.id;

                loop {
                    let tile_x = tile_index % layout.tile_width;
                    let tile_y = tile_index / layout.tile_width;
                    let centre_index = layout.centre_index(tile_x, tile_y);
                    let centre = read_tile_line::<CH, EXPANDED>(smem_center, centre_index);
                    let source_x = layout.tile_x0 + tile_x as i32 + q_x;
                    let source_y = layout.tile_y0 + tile_y as i32 + q_y;
                    let source =
                        read_clamped_line::<CH>(reference, source_x, source_y, frame_t, width, height);
                    let tile_distance = distance::<CH>(centre, source);
                    write_unchecked(smem_dist, tile_index, tile_distance);
                    tile_index += threads.count;

                    if tile_index >= layout.tile_elems {
                        break;
                    }
                }

                finish_distances::<BX, BY, SEPARABLE, TILE, ROW_SUMS>(smem_dist, row_sums, threads, layout);

                if pixel.in_image {
                    let lut_row = (q_y + reach) as u32;
                    let lut_column = (q_x + reach) as u32;
                    let lut_index = lut_row * side + lut_column;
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

                // The next offset overwrites the distance tile.
                sync_cube();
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
        sums.store::<CH>(accum, weight_sum, max_weight, pixel_index);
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
