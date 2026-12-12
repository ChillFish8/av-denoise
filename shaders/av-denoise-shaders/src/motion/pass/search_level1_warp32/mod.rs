mod stages_f16;
mod stages_f32;

use spirv_std::glam::UVec3;
use spirv_std::spirv;

use self::stages_f16::pass_level1_warp32_f16;
use self::stages_f32::{SAMPLES_F32_WORDS, TILE_F32_WORDS, pass_level1_warp32_f32};
use super::common::{LevelVector, MAX_PLANES, UNSEARCHED_COST, UNSEARCHED_INDEX, clamp_position, sum_planes};
use super::search::{LevelSearchParams, PARENT_CHOICES, ParentPlace, SAMPLE_PIXELS};
use super::search_wide_levels::{CandBatch, PlaneDims, TOP_K, TopEntry, WideScratch};
use crate::helpers::{
    ffma,
    plane_min_f32,
    plane_min_u32,
    plane_sum,
    read_unchecked,
    sync_cube,
    unroll,
    write_unchecked,
};

/// Level-1 block side in pixels.
const BLOCK_SIDE: u32 = 64;

/// Level-1 block step in pixels.
const BLOCK_STEP: u32 = 32;

/// Level-1 search radius in pixels.
const SEARCH_RADIUS: u32 = 12;

/// Level-1 guide scale factor.
const LEVEL_SCALE: u32 = 1;

/// Level-1 coarse parent scale factor.
const PARENT_SCALE: u32 = 4;

/// Number of lanes in a Warp32 subgroup.
const WARP_LANES: u32 = 32;

/// Number of words stored per `TopEntry` in the cross-warp merge buffer.
const ENTRY_WORDS: u32 = 3;

/// Empty `TopEntry` sentinel for unused slots.
#[inline(always)]
fn empty_entry() -> TopEntry {
    TopEntry {
        cost: UNSEARCHED_COST,
        dev: UNSEARCHED_INDEX,
        idx: UNSEARCHED_INDEX,
    }
}

/// Finds the subgroup minimum `TopEntry` in `(cost, dev, idx)` order.
#[inline(always)]
fn plane_min_entry(entry: TopEntry) -> TopEntry {
    let min_cost = plane_min_f32(entry.cost);
    let cand_dev = if entry.cost == min_cost {
        entry.dev
    } else {
        UNSEARCHED_INDEX
    };
    let min_dev = plane_min_u32(cand_dev);
    let cand_idx = if (entry.cost == min_cost) & (entry.dev == min_dev) {
        entry.idx
    } else {
        UNSEARCHED_INDEX
    };
    let min_idx = plane_min_u32(cand_idx);

    TopEntry {
        cost: min_cost,
        dev: min_dev,
        idx: min_idx,
    }
}

/// Reports whether `entry` matches the winning subgroup minimum `best`.
#[inline(always)]
fn entry_matches(entry: TopEntry, best: TopEntry) -> bool {
    (entry.cost == best.cost)
        & (entry.dev == best.dev)
        & (entry.idx == best.idx)
        & (best.idx != UNSEARCHED_INDEX)
}

/// Reduces every lane's sorted `local_top` list into `tile[0..4]` in two workgroup barriers.
#[inline(always)]
fn reduce_top4_w32<const UNITS: u32, const TILE_PIXELS: usize>(
    unit: u32,
    plane_lane: u32,
    mut local: [TopEntry; TOP_K],
    tile: &mut [f32; TILE_PIXELS],
) {
    let warps = UNITS / WARP_LANES;
    let warp_id = unit >> 5;
    let empty = empty_entry();
    let mut warp_top = [empty; TOP_K];

    unroll!(SLOT in 0..3 => {
        let best = plane_min_entry(local[0]);
        if entry_matches(local[0], best) {
            local[0] = local[1];
            local[1] = local[2];
            local[2] = local[3];
            local[3] = empty;
        }

        warp_top[SLOT as usize] = best;
    });

    warp_top[3] = plane_min_entry(local[0]);

    if plane_lane == 0 {
        let warp_base = warp_id * (TOP_K as u32) * ENTRY_WORDS;
        unroll!(SLOT in 0..4 => {
            let entry = warp_top[SLOT as usize];
            let base = warp_base + SLOT * ENTRY_WORDS;
            let dev_bits = f32::from_bits(entry.dev);
            let idx_bits = f32::from_bits(entry.idx);
            write_unchecked(tile, base, entry.cost);
            write_unchecked(tile, base + 1, dev_bits);
            write_unchecked(tile, base + 2, idx_bits);
        });
    }

    sync_cube();

    if warp_id == 0 {
        let total_entries = warps * (TOP_K as u32);
        let mut entry = empty;
        if plane_lane < total_entries {
            let base = plane_lane * ENTRY_WORDS;
            let cost = read_unchecked(tile, base);
            let dev_word = read_unchecked(tile, base + 1);
            let idx_word = read_unchecked(tile, base + 2);
            entry = TopEntry {
                cost,
                dev: dev_word.to_bits(),
                idx: idx_word.to_bits(),
            };
        }

        unroll!(SLOT in 0..3 => {
            let best = plane_min_entry(entry);
            if entry_matches(entry, best) {
                entry = empty;
            }

            if plane_lane == 0 {
                let idx_bits = f32::from_bits(best.idx);
                write_unchecked(tile, SLOT, idx_bits);
            }
        });

        let last = plane_min_entry(entry);
        if plane_lane == 0 {
            let idx_bits = f32::from_bits(last.idx);
            write_unchecked(tile, 3, idx_bits);
        }
    }

    sync_cube();
}

/// Chooses the lowest-SSD scaled vector from the 3x3 parent neighbourhood using fused exact SSD.
#[expect(
    clippy::too_many_arguments,
    reason = "binds centre, neighbour, parent field, placement and shared scratch"
)]
#[inline(always)]
fn closest_parent_fused_w32<const UNITS: u32, const TILE_PIXELS: usize>(
    unit: u32,
    plane_lane: u32,
    centre: &[f32],
    neighbour: &[f32],
    parent: &[i32],
    place: ParentPlace,
    dims: PlaneDims,
    vectors_x: &mut [i32; PARENT_CHOICES],
    vectors_y: &mut [i32; PARENT_CHOICES],
    tile: &mut [f32; TILE_PIXELS],
) -> LevelVector {
    let factor = PARENT_SCALE as i32;
    let planes = UNITS / WARP_LANES;
    if unit < PARENT_CHOICES as u32 {
        let neighbour_index = (unit + 4) % (PARENT_CHOICES as u32);
        let column = place.parent_x as i32 + (neighbour_index % 3) as i32 - 1;
        let row = place.parent_y as i32 + (neighbour_index / 3) as i32 - 1;
        let clamped_col = clamp_position(column, place.parent_blocks_x);
        let clamped_row = clamp_position(row, place.parent_blocks_y);
        let index = (clamped_row * place.parent_blocks_x + clamped_col) * 2;
        let vx = read_unchecked(parent, index) * factor;
        let vy = read_unchecked(parent, index + 1) * factor;
        write_unchecked(vectors_x, unit, vx);
        write_unchecked(vectors_y, unit, vy);
    }

    sync_cube();

    let (mut uniq_x, mut uniq_y) = ([0_i32; PARENT_CHOICES], [0_i32; PARENT_CHOICES]);
    let mut uniq_count = 0_u32;
    let mut choice = 0_u32;
    while choice < PARENT_CHOICES as u32 {
        let vx = read_unchecked(vectors_x, choice);
        let vy = read_unchecked(vectors_y, choice);
        let mut duplicate = false;
        let mut prev = 0_u32;
        while prev < uniq_count {
            let prev_x = read_unchecked(&uniq_x, prev);
            let prev_y = read_unchecked(&uniq_y, prev);
            duplicate |= (prev_x == vx) & (prev_y == vy);
            prev += 1;
        }

        if !duplicate {
            write_unchecked(&mut uniq_x, uniq_count, vx);
            write_unchecked(&mut uniq_y, uniq_count, vy);
            uniq_count += 1;
        }

        choice += 1;
    }

    let mut best_x = read_unchecked(&uniq_x, 0);
    let mut best_y = read_unchecked(&uniq_y, 0);
    if uniq_count <= 1 {
        return LevelVector {
            dx: best_x,
            dy: best_y,
        };
    }

    let mut best_ssd = 0.0_f32;
    let mut batch_start = 0_u32;
    while batch_start < uniq_count {
        let remaining = uniq_count - batch_start;
        let batch_len = if remaining < TOP_K as u32 {
            remaining
        } else {
            TOP_K as u32
        };
        let mut batch = CandBatch {
            xs: [0_i32; TOP_K],
            ys: [0_i32; TOP_K],
            count: batch_len,
        };
        unroll!(SLOT in 0..4 => {
            if SLOT < batch_len {
                batch.xs[SLOT as usize] = read_unchecked(&uniq_x, batch_start + SLOT);
                batch.ys[SLOT as usize] = read_unchecked(&uniq_y, batch_start + SLOT);
            }
        });

        let local_ssds = exact_full_ssd_fused_w32::<UNITS>(
            unit,
            centre,
            neighbour,
            place.origin_x,
            place.origin_y,
            &batch,
            dims,
        );
        if batch_start > 0 {
            sync_cube();
        }

        reduce_fused_ssds_w32::<TILE_PIXELS>(unit, plane_lane, &local_ssds, batch_len, tile);

        let mut slot = 0_u32;
        while slot < batch_len {
            let ssd = sum_tile_planes_w32::<TILE_PIXELS>(tile, slot, planes);
            if ((batch_start == 0) & (slot == 0)) | (ssd < best_ssd) {
                best_ssd = ssd;
                best_x = read_unchecked(&batch.xs, slot);
                best_y = read_unchecked(&batch.ys, slot);
            }

            slot += 1;
        }

        batch_start += TOP_K as u32;
    }

    sync_cube();
    LevelVector {
        dx: best_x,
        dy: best_y,
    }
}

/// Reduces up to four subgroup SSDs into `tile[0..32]` and synchronizes the workgroup.
#[inline(always)]
fn reduce_fused_ssds_w32<const TILE_PIXELS: usize>(
    unit: u32,
    plane_lane: u32,
    local_ssds: &[f32; TOP_K],
    count: u32,
    tile: &mut [f32; TILE_PIXELS],
) {
    let plane = unit >> 5;
    unroll!(SLOT in 0..4 => {
        if SLOT < count {
            let sub_ssd = plane_sum(local_ssds[SLOT as usize]);
            if plane_lane == 0 {
                write_unchecked(tile, SLOT * (MAX_PLANES as u32) + plane, sub_ssd);
            }
        }
    });

    sync_cube();
}

/// Sums the first `planes` subgroup partial sums stored for `slot` in `tile`.
#[inline(always)]
fn sum_tile_planes_w32<const TILE_PIXELS: usize>(tile: &[f32; TILE_PIXELS], slot: u32, planes: u32) -> f32 {
    let base = slot * (MAX_PLANES as u32);
    let mut sum = read_unchecked(tile, base);
    let mut plane = 1_u32;
    while plane < planes {
        let part = read_unchecked(tile, base + plane);
        sum += part;
        plane += 1;
    }

    sum
}

/// Computes this thread's partial exact full-resolution SSDs for up to four candidates in one pass.
#[inline(always)]
fn exact_full_ssd_fused_w32<const UNITS: u32>(
    unit: u32,
    centre: &[f32],
    neighbour: &[f32],
    origin_x: i32,
    origin_y: i32,
    batch: &CandBatch,
    dims: PlaneDims,
) -> [f32; TOP_K] {
    let (width, height) = (dims.width, dims.height);
    let (block_i32, width_i32, height_i32) = (BLOCK_SIDE as i32, width as i32, height as i32);
    let mut all_inside = (origin_x >= 0)
        & (origin_y >= 0)
        & (origin_x + block_i32 <= width_i32)
        & (origin_y + block_i32 <= height_i32);

    let (mut moved_xs, mut moved_ys) = ([origin_x + batch.xs[0]; TOP_K], [origin_y + batch.ys[0]; TOP_K]);
    unroll!(SLOT in 0..4 => {
        if SLOT < batch.count {
            let (mx, my) = (origin_x + batch.xs[SLOT as usize], origin_y + batch.ys[SLOT as usize]);
            moved_xs[SLOT as usize] = mx;
            moved_ys[SLOT as usize] = my;
            all_inside &= (mx >= 0) & (my >= 0) & (mx + block_i32 <= width_i32) & (my + block_i32 <= height_i32);
        }
    });

    let mut local_ssds = [0.0_f32; TOP_K];
    let px = unit % BLOCK_SIDE;
    let py0 = unit / BLOCK_SIDE;
    let row_step = UNITS / BLOCK_SIDE;

    if all_inside {
        let stride = row_step * width;
        let mut c_idx = ((origin_y as u32) + py0) * width + (origin_x as u32) + px;
        let mut m_idx = [0_u32; TOP_K];
        unroll!(SLOT in 0..4 => {
            m_idx[SLOT as usize] =
                ((moved_ys[SLOT as usize] as u32) + py0) * width + (moved_xs[SLOT as usize] as u32) + px;
        });

        let mut py = py0;
        while py < BLOCK_SIDE {
            unroll!(_ROW in 0..2 => {
                let c = read_unchecked(centre, c_idx);
                unroll!(SLOT in 0..4 => {
                    let m = read_unchecked(neighbour, m_idx[SLOT as usize]);
                    let diff = m - c;
                    local_ssds[SLOT as usize] = ffma(diff, diff, local_ssds[SLOT as usize]);
                    m_idx[SLOT as usize] += stride;
                });
                c_idx += stride;
            });

            py += row_step * 2;
        }
    } else {
        let px_i32 = px as i32;
        let cx = clamp_position(origin_x + px_i32, width);
        let mut clamped_mx = [0_u32; TOP_K];
        unroll!(SLOT in 0..4 => {
            clamped_mx[SLOT as usize] = clamp_position(moved_xs[SLOT as usize] + px_i32, width);
        });

        let mut py = py0;
        while py < BLOCK_SIDE {
            let cy = clamp_position(origin_y + py as i32, height);
            let c = read_unchecked(centre, cy * width + cx);
            unroll!(SLOT in 0..4 => {
                let my = clamp_position(moved_ys[SLOT as usize] + py as i32, height);
                let m = read_unchecked(neighbour, my * width + clamped_mx[SLOT as usize]);
                let diff = m - c;
                local_ssds[SLOT as usize] = ffma(diff, diff, local_ssds[SLOT as usize]);
            });

            py += row_step;
        }
    }

    local_ssds
}

/// Sums the first `planes` subgroup partial sums in `scratch`.
#[inline(always)]
fn sum_warp_scratch(scratch: &[f32; MAX_PLANES], planes: u32) -> f32 {
    sum_planes(scratch, planes)
}

/// Emits Warp32 `f32` level-1 search entries.
macro_rules! level1_w32_f32_entries {
    ($(($suffix:ident, $units:literal, $seeded:literal, $starts:literal)),* $(,)?) => {
        $(
            #[expect(
                clippy::too_many_arguments,
                reason = "every argument is a binding, a builtin or a shared array"
            )]
            #[spirv(compute(threads($units)))]
            pub fn ${concat(pass_level_search_level1_w32_, $suffix)}(
                #[spirv(workgroup_id)] block_id: UVec3,
                #[spirv(num_workgroups)] grid: UVec3,
                #[spirv(local_invocation_index)] unit: u32,
                #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
                #[spirv(push_constant)] params: &LevelSearchParams,
                #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] parent: &[i32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] seeds: &[i32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] camera: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] guide_stats: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_vectors: &mut [i32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_costs: &mut [f32],
                #[spirv(workgroup)] samples: &mut [f32; SAMPLES_F32_WORDS],
                #[spirv(workgroup)] tile: &mut [f32; TILE_F32_WORDS],
                #[spirv(workgroup)] parent_x: &mut [i32; PARENT_CHOICES],
                #[spirv(workgroup)] parent_y: &mut [i32; PARENT_CHOICES],
                #[spirv(workgroup)] plane_costs: &mut [f32; MAX_PLANES],
                #[spirv(workgroup)] plane_ssds: &mut [f32; MAX_PLANES],
            ) {
                let scratch = WideScratch {
                    parent_x,
                    parent_y,
                    plane_costs,
                    plane_ssds,
                };
                pass_level1_warp32_f32::<$units, $seeded, $starts>(
                    block_id,
                    grid,
                    unit,
                    plane_lane,
                    params,
                    centre,
                    neighbour,
                    parent,
                    seeds,
                    camera,
                    guide_stats,
                    out_vectors,
                    out_costs,
                    samples,
                    tile,
                    scratch,
                );
            }
        )*
    };
}

/// Emits Warp32 `f16` level-1 search entries.
macro_rules! level1_w32_f16_entries {
    ($(($suffix:ident, $seeded:literal, $starts:literal)),* $(,)?) => {
        $(
            #[expect(
                clippy::too_many_arguments,
                reason = "every argument is a binding, a builtin or a shared array"
            )]
            #[spirv(compute(threads(256)))]
            pub fn ${concat(pass_level_search_level1_w32_, $suffix)}(
                #[spirv(workgroup_id)] block_id: UVec3,
                #[spirv(num_workgroups)] grid: UVec3,
                #[spirv(local_invocation_index)] unit: u32,
                #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
                #[spirv(push_constant)] params: &LevelSearchParams,
                #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] parent: &[i32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] seeds: &[i32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] camera: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] guide_stats: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_vectors: &mut [i32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_costs: &mut [f32],
                #[spirv(workgroup)] samples: &mut [f32; SAMPLE_PIXELS],
                #[spirv(workgroup)] tile: &mut [f32; stages_f16::TILE_F16_WORDS],
                #[spirv(workgroup)] parent_x: &mut [i32; PARENT_CHOICES],
                #[spirv(workgroup)] parent_y: &mut [i32; PARENT_CHOICES],
                #[spirv(workgroup)] plane_costs: &mut [f32; MAX_PLANES],
                #[spirv(workgroup)] plane_ssds: &mut [f32; MAX_PLANES],
            ) {
                let scratch = WideScratch {
                    parent_x,
                    parent_y,
                    plane_costs,
                    plane_ssds,
                };
                pass_level1_warp32_f16::<$seeded, $starts>(
                    block_id,
                    grid,
                    unit,
                    plane_lane,
                    params,
                    centre,
                    neighbour,
                    parent,
                    seeds,
                    camera,
                    guide_stats,
                    out_vectors,
                    out_costs,
                    samples,
                    tile,
                    scratch,
                );
            }
        )*
    };
}

level1_w32_f32_entries!(
    (f32_128, 128, false, 3),
    (f32_128_seeded, 128, true, 4),
    (f32_256, 256, false, 3),
    (f32_256_seeded, 256, true, 4),
);

level1_w32_f16_entries!((f16_256, false, 3), (f16_256_seeded, true, 4),);
