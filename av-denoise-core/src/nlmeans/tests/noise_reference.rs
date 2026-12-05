use cubecl::prelude::*;

use crate::engine::kernels::read_line;
use crate::noise::{
    BLOCK_MOVED_LANE,
    BLOCK_TEXTURE_LANE,
    IMMERKAER_LANES,
    temporal_stats_record_len,
    texture_lane,
};

/// The single-thread reduction the production kernel must reproduce.
#[cube(launch_unchecked)]
pub(super) fn reference_noise_partial<N: Size>(
    input: &[Vector<f32, N>],
    partials: &mut [f32],
    frame: u32,
    #[comptime] width: u32,
    #[comptime] height: u32,
    #[comptime] channels: u32,
    #[comptime] block_x: u32,
    #[comptime] block_y: u32,
) {
    let threads = comptime!(block_x * block_y);
    let mut scratch = Shared::<[f32]>::new_slice(comptime!(block_x * block_y * IMMERKAER_LANES) as usize);

    let x = ABSOLUTE_POS_X;
    let y = ABSOLUTE_POS_Y;
    let thread_id = UNIT_POS_Y * block_x + UNIT_POS_X;

    let interior = x >= 1 && x < width - 1 && y >= 1 && y < height - 1;

    let mut response = Vector::<f32, N>::empty();
    if interior {
        let centre = read_line(input, x, y, frame, width, height);
        let left = read_line(input, x - 1, y, frame, width, height);
        let right = read_line(input, x + 1, y, frame, width, height);
        let up = read_line(input, x, y - 1, frame, width, height);
        let down = read_line(input, x, y + 1, frame, width, height);
        let up_left = read_line(input, x - 1, y - 1, frame, width, height);
        let up_right = read_line(input, x + 1, y - 1, frame, width, height);
        let down_left = read_line(input, x - 1, y + 1, frame, width, height);
        let down_right = read_line(input, x + 1, y + 1, frame, width, height);
        let four = Vector::<f32, N>::empty().fill(4.0f32);
        let two = Vector::<f32, N>::empty().fill(2.0f32);
        response =
            centre * four - (left + right + up + down) * two + (up_left + up_right + down_left + down_right);
    }

    #[unroll]
    for channel in 0..channels {
        let lane = response.extract(channel as usize);
        scratch[(thread_id * IMMERKAER_LANES + channel) as usize] = f32::abs(lane);
    }

    #[unroll]
    for channel in channels..IMMERKAER_LANES {
        scratch[(thread_id * IMMERKAER_LANES + channel) as usize] = 0.0f32;
    }

    sync_cube();

    if thread_id == 0 {
        let cube_index = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;

        #[unroll]
        for channel in 0..IMMERKAER_LANES {
            let mut sum = 0.0f32;
            for t in 0..threads {
                sum += scratch[(t * IMMERKAER_LANES + channel) as usize];
            }

            partials[(cube_index * IMMERKAER_LANES + channel) as usize] = sum;
        }
    }
}

/// The single-thread reduction the production kernel must reproduce.
#[cube(launch_unchecked)]
pub(super) fn reference_noise_reduce(
    partials: &[f32],
    results: &mut [f32],
    slot: u32,
    num_partials: u32,
    #[comptime] block: u32,
) {
    let mut scratch = Shared::<[f32]>::new_slice(comptime!(block * IMMERKAER_LANES) as usize);
    let thread_id = UNIT_POS_X;

    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut i = thread_id;
    while i < num_partials {
        sum0 += partials[(i * IMMERKAER_LANES) as usize];
        sum1 += partials[(i * IMMERKAER_LANES + 1) as usize];
        i += block;
    }

    scratch[(thread_id * IMMERKAER_LANES) as usize] = sum0;
    scratch[(thread_id * IMMERKAER_LANES + 1) as usize] = sum1;

    sync_cube();

    if thread_id == 0 {
        #[unroll]
        for channel in 0..IMMERKAER_LANES {
            let mut total = 0.0f32;
            for t in 0..block {
                total += scratch[(t * IMMERKAER_LANES + channel) as usize];
            }

            results[(slot * IMMERKAER_LANES + channel) as usize] = total;
        }
    }
}

/// The single-thread reduction the production kernel must reproduce.
#[cube(launch_unchecked)]
pub(super) fn reference_temporal_noise_stats<N: Size>(
    input: &[Vector<f32, N>],
    stats: &mut [f32],
    slot_new: u32,
    slot_prev: u32,
    #[comptime] width: u32,
    #[comptime] height: u32,
    #[comptime] channels: u32,
    #[comptime] block: u32,
) {
    // The scratch is sized by `scratch_len`, not `record_len`, or its unwritten tail would enter
    // the reduction as uninitialised memory.
    let record_len = comptime!(temporal_stats_record_len(channels));
    let scratch_len = comptime!(2 * channels + 1);
    let threads = comptime!(block * block);
    let channel_0_texture = comptime!(2 * channels + BLOCK_TEXTURE_LANE);

    let mut scratch = Shared::<[f32]>::new_slice(comptime!(threads * scratch_len) as usize);
    let mut d0_tile = Shared::<[f32]>::new_slice(threads as usize);
    let mut luma_tile = Shared::<[f32]>::new_slice(threads as usize);
    let mut channel_1_tile = Shared::<[f32]>::new_slice(threads as usize);
    let mut cell_tile = Shared::<[f32]>::new_slice(16usize);

    let local_x = UNIT_POS_X;
    let local_y = UNIT_POS_Y;
    let thread_id = local_y * block + local_x;

    let block_origin_x = CUBE_POS_X * block;
    let block_origin_y = CUBE_POS_Y * block;
    let global_x = block_origin_x + local_x;
    let global_y = block_origin_y + local_y;

    let valid = global_x < width && global_y < height;

    // The in-frame extent of this block, so a pair never reaches past its slice of the frame.
    let block_w = u32::min(block, width - block_origin_x);
    let block_h = u32::min(block, height - block_origin_y);

    let mut residual = Vector::<f32, N>::empty();
    let mut cell_luma = 0.0f32;
    let mut cell_channel_1 = 0.0f32;
    if valid {
        let new_pixel = read_line(input, global_x, global_y, slot_new, width, height);
        let prev_pixel = read_line(input, global_x, global_y, slot_prev, width, height);
        residual = new_pixel - prev_pixel;

        let new_luma = new_pixel.extract(0usize);
        cell_luma = new_luma;

        if comptime!(channels > 1) {
            cell_channel_1 = new_pixel.extract(1usize);
        }
    }

    let d0 = if valid { residual.extract(0usize) } else { 0.0f32 };
    d0_tile[thread_id as usize] = d0;
    luma_tile[thread_id as usize] = cell_luma;
    channel_1_tile[thread_id as usize] = cell_channel_1;

    #[unroll]
    for channel in 0..channels {
        let lane_residual = if valid {
            residual.extract(channel as usize)
        } else {
            0.0f32
        };
        scratch[(thread_id * scratch_len + channel) as usize] = lane_residual;
        scratch[(thread_id * scratch_len + channels + channel) as usize] = lane_residual * lane_residual;
    }

    sync_cube();

    let pair_valid = valid && local_x + 1 < block_w;
    let lag = if pair_valid {
        d0 * d0_tile[(thread_id + 1) as usize]
    } else {
        0.0f32
    };
    scratch[(thread_id * scratch_len + 2 * channels) as usize] = lag;

    sync_cube();

    if thread_id == 0 {
        let block_index = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;
        let out_base = block_index * record_len;

        #[unroll]
        for lane in 0..channel_0_texture {
            let mut total = 0.0f32;
            for t in 0..threads {
                total += scratch[(t * scratch_len + lane) as usize];
            }

            stats[(out_base + lane) as usize] = total;
        }

        let texture = reference_texture(&luma_tile, &mut cell_tile, block, block_w, block_h);
        stats[(out_base + channel_0_texture) as usize] = texture;

        if comptime!(channels > 1) {
            let channel_1_texture =
                reference_texture(&channel_1_tile, &mut cell_tile, block, block_w, block_h);
            let channel_1_lane = comptime!(texture_lane(channels, 1));
            stats[(out_base + channel_1_lane) as usize] = channel_1_texture;
        }

        stats[(out_base + 2 * channels + BLOCK_MOVED_LANE) as usize] = 0.0f32;
    }
}

/// The texture of one channel's block tile, read the way the production kernel reads it.
#[cube]
fn reference_texture(
    tile: &Shared<[f32]>,
    cell_tile: &mut Shared<[f32]>,
    #[comptime] block: u32,
    block_w: u32,
    block_h: u32,
) -> f32 {
    for cell_index in 0..16u32 {
        let cell_x = cell_index % 4u32;
        let cell_y = cell_index / 4u32;
        let mut cell = 0.0f32;

        #[unroll]
        for dy in 0..4u32 {
            #[unroll]
            for dx in 0..4u32 {
                let idx = (4u32 * cell_y + dy) * block + (4u32 * cell_x + dx);
                cell += tile[idx as usize];
            }
        }

        cell_tile[cell_index as usize] = cell / 16.0f32;
    }

    let full_cols = block_w / 4u32;
    let full_rows = block_h / 4u32;
    let mut energy = 0.0f32;
    let mut pairs = 0u32;
    for cell_y in 0..full_rows {
        for cell_x in 0..full_cols {
            let here = cell_tile[(cell_y * 4u32 + cell_x) as usize];
            if cell_x + 1u32 < full_cols {
                let right_cell = cell_tile[(cell_y * 4u32 + cell_x + 1u32) as usize];
                let step_x = here - right_cell;
                energy += step_x * step_x;
                pairs += 1u32;
            }

            if cell_y + 1u32 < full_rows {
                let below_cell = cell_tile[((cell_y + 1u32) * 4u32 + cell_x) as usize];
                let step_y = here - below_cell;
                energy += step_y * step_y;
                pairs += 1u32;
            }
        }
    }

    let mut texture = 0.0f32;
    if pairs > 0u32 {
        texture = energy / pairs as f32;
    }

    texture
}
