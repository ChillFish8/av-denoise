use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::FIT_THREADS;
use crate::helpers::{plane_shuffle_xor, read_unchecked, sync_cube, write_unchecked};

/// Threads cooperating on one block mean, matching the 16-pixel block width.
const TEAM_THREADS: u32 = 16;

/// Teams running in parallel inside one workgroup.
const TEAMS: u32 = FIT_THREADS / TEAM_THREADS;

/// Rounds needed for [TEAMS] teams to cover all [FIT_THREADS] blocks of one workgroup.
const ROUNDS: u32 = FIT_THREADS / TEAMS;

const _: () = assert!(
    TEAM_THREADS == 16 && TEAMS * ROUNDS == FIT_THREADS,
    "16 teams of 16 threads cover 256 blocks across 16 rounds"
);

/// Writes each block's mean sample of `plane` to `out`, one `f32` per block in block-row-major order.
///
/// Sixteen threads cooperate on each block so row reads coalesce across the team, and sixteen
/// rounds cover the 256 blocks assigned to each workgroup. A team past the last block sums the
/// last block and drops its result. `blksize` is at least 1, and `inverse_pixels_bits` holds the
/// bits of `1 / blksize²`.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
pub fn mc_block_means(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_index)] thread_id: u32,
    #[spirv(subgroup_size)] plane_dim: u32,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] blksize: u32,
    #[spirv(spec_constant(id = 3))] step: u32,
    #[spirv(spec_constant(id = 4))] blocks_x: u32,
    #[spirv(spec_constant(id = 5))] blocks_y: u32,
    #[spirv(spec_constant(id = 6))] inverse_pixels_bits: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] plane: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [f32],
    #[spirv(workgroup)] team_scratch: &mut [f32; FIT_THREADS as usize],
) {
    let blocks = blocks_x * blocks_y;
    let first_block = workgroup_id.x * FIT_THREADS;
    let team = thread_id / TEAM_THREADS;
    let lane = thread_id % TEAM_THREADS;
    let inverse_pixels = f32::from_bits(inverse_pixels_bits);
    let last_x = width - 1;
    let last_y = height - 1;
    let shuffle_team = plane_dim >= TEAM_THREADS;

    let mut round = 0;
    loop {
        let block = first_block + round * TEAMS + team;
        let read_block = block.min(blocks - 1);
        let origin_x = (read_block % blocks_x) * step;
        let origin_y = (read_block / blocks_x) * step;
        let interior = (origin_x + blksize <= width) & (origin_y + blksize <= height);
        let mut partial = 0.0_f32;

        if lane < blksize {
            if interior {
                let mut row_base = origin_y * width + origin_x;
                let mut pixel_y = 0;

                loop {
                    let mut pixel_x = lane;
                    loop {
                        partial += read_unchecked(plane, row_base + pixel_x);
                        pixel_x += TEAM_THREADS;

                        if pixel_x >= blksize {
                            break;
                        }
                    }

                    row_base += width;
                    pixel_y += 1;

                    if pixel_y >= blksize {
                        break;
                    }
                }
            } else {
                let mut pixel_y = 0;
                loop {
                    let source_y = (origin_y + pixel_y).min(last_y);
                    let row_base = source_y * width;
                    let mut pixel_x = lane;

                    loop {
                        let source_x = (origin_x + pixel_x).min(last_x);
                        partial += read_unchecked(plane, row_base + source_x);
                        pixel_x += TEAM_THREADS;

                        if pixel_x >= blksize {
                            break;
                        }
                    }

                    pixel_y += 1;

                    if pixel_y >= blksize {
                        break;
                    }
                }
            }
        }

        if shuffle_team {
            let sum_1 = partial + plane_shuffle_xor(partial, 1);
            let sum_2 = sum_1 + plane_shuffle_xor(sum_1, 2);
            let sum_4 = sum_2 + plane_shuffle_xor(sum_2, 4);
            let total = sum_4 + plane_shuffle_xor(sum_4, 8);

            if (lane == 0) & (block < blocks) {
                write_unchecked(out, block, total * inverse_pixels);
            }
        } else {
            write_unchecked(team_scratch, thread_id, partial);
            sync_cube();

            if (lane == 0) & (block < blocks) {
                let team_base = team * TEAM_THREADS;
                let mut total = 0.0_f32;
                let mut member = 0;

                loop {
                    total += read_unchecked(team_scratch, team_base + member);
                    member += 1;

                    if member >= TEAM_THREADS {
                        break;
                    }
                }

                write_unchecked(out, block, total * inverse_pixels);
            }

            sync_cube();
        }

        round += 1;

        if round >= ROUNDS {
            break;
        }
    }
}
