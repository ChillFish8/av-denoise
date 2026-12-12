use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::fill::{FrameSize, Threads, TileLayout, fill_center_tile, read_tile_line};
use super::single::{WINDOW_MODE_OVERWRITE, WindowPixel, WindowSums, check_array_sizes, distance};
use super::sums::{patch_sum, row_sums};
use super::window_pair_entries;
use crate::helpers::{fmax, read_unchecked, sync_cube, udiv_unchecked, write_unchecked};
use crate::nlmeans::helpers::{read_clamped_line, welsch_weight};
use crate::noise::DERIVED_NOISE_OFFSET;
use crate::sized::sized_entries;

/// Push constants for the pair window entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct PairWindowParams {
    /// The ring slot of the centre frame.
    pub frame_t: u32,
    /// The ring slot of the forward neighbour.
    pub frame_fwd: u32,
    /// The ring slot of the backward neighbour.
    pub frame_bwd: u32,
    /// The word of the derived buffer that holds the strength.
    pub h2_field: u32,
    /// How the epilogue writes results, 0 to accumulate or 1 to overwrite.
    pub mode: u32,
}

/// The motion confidence grid spec constants for a pair window.
#[derive(Copy, Clone)]
struct ConfidenceGrid {
    /// Non-zero when confidence weighting is enabled.
    use_confidence: u32,
    /// The pixels between neighbouring motion blocks.
    step: u32,
    /// The motion blocks across the frame.
    blocks_x: u32,
    /// The motion blocks down the frame.
    blocks_y: u32,
}

/// Waits for both distance tiles, then sums their rows when `SEPARABLE` is set.
///
/// Every thread of the workgroup must call it.
#[inline(always)]
fn finish_pair_distances<
    const BX: u32,
    const BY: u32,
    const SEPARABLE: bool,
    const TILE: usize,
    const ROW_SUMS: usize,
>(
    smem_fwd: &[f32; TILE],
    smem_bwd: &[f32; TILE],
    row_sums_fwd: &mut [f32; ROW_SUMS],
    row_sums_bwd: &mut [f32; ROW_SUMS],
    threads: Threads,
    layout: TileLayout,
) {
    sync_cube();

    if SEPARABLE {
        row_sums::<BX, BY, TILE, ROW_SUMS>(smem_fwd, row_sums_fwd, threads, layout);
        row_sums::<BX, BY, TILE, ROW_SUMS>(smem_bwd, row_sums_bwd, threads, layout);
        sync_cube();
    }
}

/// The forward and backward weights of one pixel for the current window offset.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a shared array, confidence binding or scalar setting"
)]
#[inline(always)]
fn pair_weights<const BX: u32, const SEPARABLE: bool, const TILE: usize, const ROW_SUMS: usize>(
    smem_fwd: &[f32; TILE],
    smem_bwd: &[f32; TILE],
    row_sums_fwd: &[f32; ROW_SUMS],
    row_sums_bwd: &[f32; ROW_SUMS],
    conf_fwd: &[f32],
    conf_bwd: &[f32],
    pixel: WindowPixel,
    layout: TileLayout,
    grid: ConfidenceGrid,
    h2_inv_norm: f32,
    noise_offset: f32,
) -> (f32, f32) {
    let sum_fwd = patch_sum::<BX, SEPARABLE, TILE, ROW_SUMS>(
        smem_fwd,
        row_sums_fwd,
        pixel.local_x,
        pixel.local_y,
        layout,
    );
    let sum_bwd = patch_sum::<BX, SEPARABLE, TILE, ROW_SUMS>(
        smem_bwd,
        row_sums_bwd,
        pixel.local_x,
        pixel.local_y,
        layout,
    );
    let mut weight_fwd = welsch_weight(sum_fwd, h2_inv_norm, noise_offset);
    let mut weight_bwd = welsch_weight(sum_bwd, h2_inv_norm, noise_offset);

    if grid.use_confidence != 0 {
        let raw_col = udiv_unchecked(pixel.global_x, grid.step);
        let raw_row = udiv_unchecked(pixel.global_y, grid.step);
        let block_col = raw_col.min(grid.blocks_x - 1);
        let block_row = raw_row.min(grid.blocks_y - 1);
        let block_index = block_row * grid.blocks_x + block_col;
        let raw_fwd = read_unchecked(conf_fwd, block_index);
        let raw_bwd = read_unchecked(conf_bwd, block_index);
        let scale_fwd = fmax(raw_fwd, 0.0);
        let scale_bwd = fmax(raw_bwd, 0.0);
        weight_fwd *= scale_fwd;
        weight_bwd *= scale_bwd;
    }

    (weight_fwd, weight_bwd)
}

/// Fills `smem_fwd` and `smem_bwd` with distances between `smem_center` and shifted neighbours.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a frame buffer, shared tile, layout or offset"
)]
#[inline(always)]
fn fill_pair_distances<const CH: u32, const EXPANDED: usize, const TILE: usize>(
    frames: &[f32],
    smem_center: &[f32; EXPANDED],
    smem_fwd: &mut [f32; TILE],
    smem_bwd: &mut [f32; TILE],
    layout: TileLayout,
    threads: Threads,
    size: FrameSize,
    frame_fwd: u32,
    frame_bwd: u32,
    q_x: i32,
    q_y: i32,
) {
    // Every thread's id lies inside the tile, so the fill runs at least once.
    let mut tile_index = threads.id;

    loop {
        let tile_y = udiv_unchecked(tile_index, layout.tile_width);
        let tile_x = tile_index - tile_y * layout.tile_width;
        let centre = read_tile_line::<CH, EXPANDED>(smem_center, tile_index);
        let src_x = layout.tile_x0 + tile_x as i32;
        let src_y = layout.tile_y0 + tile_y as i32;
        let fwd_neighbour = read_clamped_line::<CH>(
            frames,
            src_x + q_x,
            src_y + q_y,
            frame_fwd,
            size.width,
            size.height,
        );
        let bwd_neighbour = read_clamped_line::<CH>(
            frames,
            src_x - q_x,
            src_y - q_y,
            frame_bwd,
            size.width,
            size.height,
        );
        let fwd_dist = distance::<CH>(centre, fwd_neighbour);
        let bwd_dist = distance::<CH>(centre, bwd_neighbour);
        write_unchecked(smem_fwd, tile_index, fwd_dist);
        write_unchecked(smem_bwd, tile_index, bwd_dist);
        tile_index += threads.count;

        if tile_index >= layout.tile_elems {
            break;
        }
    }
}

/// Accumulates a symmetric temporal pair against the centre frame over the whole search window.
///
/// Walks every window offset row by row, including the zero offset. The forward neighbour is read
/// from `frame_fwd` at `+q` and the backward neighbour from `frame_bwd` at `-q`. When
/// `use_confidence` is non-zero, each weight is scaled by its motion block's confidence.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
#[inline(always)]
pub(crate) fn nlm_window_pair<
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
    params: &PairWindowParams,
    width: u32,
    height: u32,
    patch_radius: u32,
    search_radius: u32,
    use_confidence: u32,
    step: u32,
    blocks_x: u32,
    blocks_y: u32,
    input: &[f32],
    accum: &mut [f32],
    weight_sum: &mut [f32],
    max_weight: &mut [f32],
    conf_fwd: &[f32],
    conf_bwd: &[f32],
    noise: &[f32],
    smem_center: &mut [f32; EXPANDED],
    smem_fwd: &mut [f32; TILE],
    smem_bwd: &mut [f32; TILE],
    row_sums_fwd: &mut [f32; ROW_SUMS],
    row_sums_bwd: &mut [f32; ROW_SUMS],
) {
    check_array_sizes::<CH, BX, BY, SEPARABLE, MAX_P, MAX_R, EXPANDED, TILE, ROW_SUMS, true>();

    let size = FrameSize { width, height };
    let layout = TileLayout::new::<BX, BY>(group.x, group.y, patch_radius, 0);
    let threads = Threads {
        id: local.y * BX + local.x,
        count: BX * BY,
    };
    let pixel = WindowPixel::new::<BX, BY>(group, local, size);
    let grid = ConfidenceGrid {
        use_confidence,
        step,
        blocks_x,
        blocks_y,
    };
    let h2_inv_norm = read_unchecked(noise, params.h2_field);
    let noise_offset = read_unchecked(noise, DERIVED_NOISE_OFFSET);
    let frame_t = params.frame_t;
    let frame_fwd = params.frame_fwd;
    let frame_bwd = params.frame_bwd;

    fill_center_tile::<CH, EXPANDED>(input, smem_center, layout, frame_t, threads, size);
    sync_cube();

    let reach = search_radius as i32;
    let mut sums = WindowSums::zero();
    let mut q_y = -reach;

    loop {
        let mut q_x = -reach;

        loop {
            fill_pair_distances::<CH, EXPANDED, TILE>(
                input,
                smem_center,
                smem_fwd,
                smem_bwd,
                layout,
                threads,
                size,
                frame_fwd,
                frame_bwd,
                q_x,
                q_y,
            );
            finish_pair_distances::<BX, BY, SEPARABLE, TILE, ROW_SUMS>(
                smem_fwd,
                smem_bwd,
                row_sums_fwd,
                row_sums_bwd,
                threads,
                layout,
            );

            if pixel.in_image {
                let (weight_fwd, weight_bwd) = pair_weights::<BX, SEPARABLE, TILE, ROW_SUMS>(
                    smem_fwd,
                    smem_bwd,
                    row_sums_fwd,
                    row_sums_bwd,
                    conf_fwd,
                    conf_bwd,
                    pixel,
                    layout,
                    grid,
                    h2_inv_norm,
                    noise_offset,
                );
                let fwd_x = pixel.global_x as i32 + q_x;
                let fwd_y = pixel.global_y as i32 + q_y;
                let bwd_x = pixel.global_x as i32 - q_x;
                let bwd_y = pixel.global_y as i32 - q_y;
                let fwd_pixel = read_clamped_line::<CH>(input, fwd_x, fwd_y, frame_fwd, width, height);
                let bwd_pixel = read_clamped_line::<CH>(input, bwd_x, bwd_y, frame_bwd, width, height);
                sums.add_pair::<CH>(fwd_pixel, weight_fwd, bwd_pixel, weight_bwd);
            }

            if !SEPARABLE {
                // Direct patch sums read both distance tiles that the next offset overwrites.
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
        if params.mode == WINDOW_MODE_OVERWRITE {
            sums.overwrite::<CH>(accum, weight_sum, max_weight, pixel_index);
        } else {
            sums.store::<CH>(accum, weight_sum, max_weight, pixel_index);
        }
    }
}

/// The reference-ring version of [nlm_window_pair].
///
/// Distances are read from `reference`, while the accumulated pixels still come from `input`.
/// Every offset fills both distance tiles across the whole tile from `reference`.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
#[inline(always)]
pub(crate) fn nlm_window_pair_ref<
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
    params: &PairWindowParams,
    width: u32,
    height: u32,
    patch_radius: u32,
    search_radius: u32,
    use_confidence: u32,
    step: u32,
    blocks_x: u32,
    blocks_y: u32,
    input: &[f32],
    reference: &[f32],
    accum: &mut [f32],
    weight_sum: &mut [f32],
    max_weight: &mut [f32],
    conf_fwd: &[f32],
    conf_bwd: &[f32],
    noise: &[f32],
    smem_center: &mut [f32; EXPANDED],
    smem_fwd: &mut [f32; TILE],
    smem_bwd: &mut [f32; TILE],
    row_sums_fwd: &mut [f32; ROW_SUMS],
    row_sums_bwd: &mut [f32; ROW_SUMS],
) {
    check_array_sizes::<CH, BX, BY, SEPARABLE, MAX_P, MAX_R, EXPANDED, TILE, ROW_SUMS, true>();

    let size = FrameSize { width, height };
    let layout = TileLayout::new::<BX, BY>(group.x, group.y, patch_radius, 0);
    let threads = Threads {
        id: local.y * BX + local.x,
        count: BX * BY,
    };
    let pixel = WindowPixel::new::<BX, BY>(group, local, size);
    let grid = ConfidenceGrid {
        use_confidence,
        step,
        blocks_x,
        blocks_y,
    };
    let h2_inv_norm = read_unchecked(noise, params.h2_field);
    let noise_offset = read_unchecked(noise, DERIVED_NOISE_OFFSET);
    let frame_t = params.frame_t;
    let frame_fwd = params.frame_fwd;
    let frame_bwd = params.frame_bwd;

    fill_center_tile::<CH, EXPANDED>(reference, smem_center, layout, frame_t, threads, size);
    sync_cube();

    let reach = search_radius as i32;
    let mut sums = WindowSums::zero();
    let mut q_y = -reach;

    loop {
        let mut q_x = -reach;

        loop {
            fill_pair_distances::<CH, EXPANDED, TILE>(
                reference,
                smem_center,
                smem_fwd,
                smem_bwd,
                layout,
                threads,
                size,
                frame_fwd,
                frame_bwd,
                q_x,
                q_y,
            );
            finish_pair_distances::<BX, BY, SEPARABLE, TILE, ROW_SUMS>(
                smem_fwd,
                smem_bwd,
                row_sums_fwd,
                row_sums_bwd,
                threads,
                layout,
            );

            if pixel.in_image {
                let (weight_fwd, weight_bwd) = pair_weights::<BX, SEPARABLE, TILE, ROW_SUMS>(
                    smem_fwd,
                    smem_bwd,
                    row_sums_fwd,
                    row_sums_bwd,
                    conf_fwd,
                    conf_bwd,
                    pixel,
                    layout,
                    grid,
                    h2_inv_norm,
                    noise_offset,
                );
                let fwd_x = pixel.global_x as i32 + q_x;
                let fwd_y = pixel.global_y as i32 + q_y;
                let bwd_x = pixel.global_x as i32 - q_x;
                let bwd_y = pixel.global_y as i32 - q_y;
                let fwd_pixel = read_clamped_line::<CH>(input, fwd_x, fwd_y, frame_fwd, width, height);
                let bwd_pixel = read_clamped_line::<CH>(input, bwd_x, bwd_y, frame_bwd, width, height);
                sums.add_pair::<CH>(fwd_pixel, weight_fwd, bwd_pixel, weight_bwd);
            }

            if !SEPARABLE {
                // Direct patch sums read both distance tiles that the next offset overwrites.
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
        if params.mode == WINDOW_MODE_OVERWRITE {
            sums.overwrite::<CH>(accum, weight_sum, max_weight, pixel_index);
        } else {
            sums.store::<CH>(accum, weight_sum, max_weight, pixel_index);
        }
    }
}

window_pair_entries!(
    nlm_window_pair PairWindowParams,
    (
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] accum: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] weight_sum: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] max_weight: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] conf_fwd: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] conf_bwd: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] noise: &[f32],
    )
);

window_pair_entries!(
    nlm_window_pair_ref PairWindowParams,
    (
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] reference: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] accum: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] weight_sum: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] max_weight: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] conf_fwd: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] conf_bwd: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] noise: &[f32],
    )
);
