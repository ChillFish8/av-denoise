use super::block_match::{
    ARGMIN_MAX_PLANES,
    BlockSite,
    MAX_ROW_SPAN,
    NO_CANDIDATE,
    OFFSETS_PER_THREAD,
    SearchLevel,
    UNSEARCHED_SAD,
    window_stride,
};
use super::candidates::{BlockVector, WindowBest};
use crate::helpers::{
    plane_min_f32,
    plane_min_u32,
    read_unchecked,
    sclamp,
    sync_cube,
    unroll,
    write_unchecked,
};

/// Loads the block's own pixels into `centre_smem`, clamped to the level.
#[inline(always)]
pub(super) fn stage_centre<const BLKSIZE: u32, const THREADS: u32, const BLOCK_PIXELS: usize>(
    pyramid: &[f32],
    centre_smem: &mut [f32; BLOCK_PIXELS],
    site: &BlockSite,
    level: &SearchLevel,
) {
    let block_pixels = BLOCK_PIXELS as u32;
    let width = level.width as i32;
    let height = level.height as i32;
    let interior_x = (site.origin_x >= 0) & (site.origin_x + BLKSIZE as i32 <= width);
    let interior_y = (site.origin_y >= 0) & (site.origin_y + BLKSIZE as i32 <= height);

    let mut index = site.thread_id;
    if index < block_pixels {
        if interior_x & interior_y {
            let base = site.centre_base + (site.origin_y as u32) * level.width + (site.origin_x as u32);

            loop {
                let pixel_y = index / BLKSIZE;
                let pixel_x = index % BLKSIZE;
                let value = read_unchecked(pyramid, base + pixel_y * level.width + pixel_x);
                write_unchecked(centre_smem, index, value);
                index += THREADS;

                if index >= block_pixels {
                    break;
                }
            }
        } else {
            let last_x = width - 1;
            let last_y = height - 1;

            loop {
                let pixel_y = index / BLKSIZE;
                let pixel_x = index % BLKSIZE;
                let clamped_x = sclamp(site.origin_x + pixel_x as i32, 0, last_x) as u32;
                let clamped_y = sclamp(site.origin_y + pixel_y as i32, 0, last_y) as u32;
                let pixel_index = clamped_y * level.width + clamped_x;
                let value = read_unchecked(pyramid, site.centre_base + pixel_index);
                write_unchecked(centre_smem, index, value);
                index += THREADS;

                if index >= block_pixels {
                    break;
                }
            }
        }
    }
}

/// Scores every offset in the window around `centre` and returns the lowest.
///
/// A tie picks the first offset in row-major order, and the centre itself wins a tie with that
/// pick. With `MEASURE_MEAN`, thread 0 also sums every offset's SAD in row-major order for the
/// window's mean. Only thread 0's result is meaningful, and every thread must call it.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, a position or a shared array the search reads"
)]
#[inline(always)]
pub(super) fn search_window<
    const BLKSIZE: u32,
    const RADIUS: u32,
    const THREADS: u32,
    const MEASURE_MEAN: bool,
    const CANDIDATES: usize,
    const BLOCK_PIXELS: usize,
    const WINDOW_AREA: usize,
>(
    pyramid: &[f32],
    site: &BlockSite,
    level: &SearchLevel,
    centre: BlockVector,
    sad_scratch: &mut [f32; CANDIDATES],
    centre_smem: &[f32; BLOCK_PIXELS],
    window: &mut [f32; WINDOW_AREA],
    plane_sads: &mut [f32; ARGMIN_MAX_PLANES],
    plane_indices: &mut [u32; ARGMIN_MAX_PLANES],
) -> WindowBest {
    let window_side = 2 * RADIUS + 1;
    let candidates = CANDIDATES as u32;
    let reach = RADIUS as i32;

    let window_x0 = site.origin_x + centre.dx - reach;
    let window_y0 = site.origin_y + centre.dy - reach;
    stage_window::<BLKSIZE, RADIUS, THREADS, WINDOW_AREA>(
        pyramid,
        window,
        site.neighbour_base,
        window_x0,
        window_y0,
        site.thread_id,
        level,
    );

    sync_cube();

    blocked_window_sads::<BLKSIZE, RADIUS, THREADS, CANDIDATES, BLOCK_PIXELS, WINDOW_AREA>(
        centre_smem,
        window,
        sad_scratch,
        site.thread_id,
    );

    sync_cube();

    let fills_planes = THREADS.is_multiple_of(level.plane_dim);
    let best_index = parallel_argmin::<THREADS, CANDIDATES>(
        sad_scratch,
        plane_sads,
        plane_indices,
        site.thread_id,
        level,
        fills_planes,
    );

    let mut best_sad = UNSEARCHED_SAD;
    let mut mean_sad = 0.0_f32;
    let mut best_dx = centre.dx;
    let mut best_dy = centre.dy;

    if site.thread_id == 0 {
        if fills_planes {
            let found = best_index < candidates;
            let safe_index = best_index.min(candidates - 1);
            let found_sad = read_unchecked(sad_scratch, safe_index);
            let offset_x = (safe_index % window_side) as i32 - reach;
            let offset_y = (safe_index / window_side) as i32 - reach;
            best_sad = if found { found_sad } else { UNSEARCHED_SAD };
            best_dx = if found { centre.dx + offset_x } else { centre.dx };
            best_dy = if found { centre.dy + offset_y } else { centre.dy };
        } else {
            let mut dy = 0;
            loop {
                let mut dx = 0;
                loop {
                    let candidate_sad = read_unchecked(sad_scratch, dy * window_side + dx);
                    if candidate_sad < best_sad {
                        best_sad = candidate_sad;
                        best_dx = centre.dx + (dx as i32 - reach);
                        best_dy = centre.dy + (dy as i32 - reach);
                    }

                    dx += 1;

                    if dx >= window_side {
                        break;
                    }
                }

                dy += 1;

                if dy >= window_side {
                    break;
                }
            }
        }

        // A tie resolves to the centre. On a flat block every candidate ties at zero, and any other
        // winner would warp in unpreferred pixels with a perfect confidence.
        let centre_sad = read_unchecked(sad_scratch, RADIUS * window_side + RADIUS);
        if centre_sad <= best_sad {
            best_sad = centre_sad;
            best_dx = centre.dx;
            best_dy = centre.dy;
        }

        if MEASURE_MEAN {
            let mut total = 0.0_f32;
            let mut index = 0;
            loop {
                total += read_unchecked(sad_scratch, index);
                index += 1;

                if index >= candidates {
                    break;
                }
            }

            mean_sad = total * level.inverse_candidates;
        }
    }

    WindowBest {
        sad: best_sad,
        mean: mean_sad,
        dx: best_dx,
        dy: best_dy,
    }
}

/// Stages every neighbour pixel the search reaches into `window`, clamped to the level.
///
/// The frame starts `neighbour_base` values into `pyramid`. Window row `window_y` and column
/// `window_x` hold the pixel at `(window_x0 + window_x, window_y0 + window_y)`.
#[inline(always)]
fn stage_window<const BLKSIZE: u32, const RADIUS: u32, const THREADS: u32, const WINDOW_AREA: usize>(
    pyramid: &[f32],
    window: &mut [f32; WINDOW_AREA],
    neighbour_base: u32,
    window_x0: i32,
    window_y0: i32,
    thread_id: u32,
    level: &SearchLevel,
) {
    let stride = const { window_stride(BLKSIZE, RADIUS) };
    let rows = const { BLKSIZE + 2 * RADIUS };
    let area = WINDOW_AREA as u32;
    let width = level.width as i32;
    let height = level.height as i32;
    let interior_x = (window_x0 >= 0) & (window_x0 + stride as i32 <= width);
    let interior_y = (window_y0 >= 0) & (window_y0 + rows as i32 <= height);

    let mut index = thread_id;
    if index < area {
        if interior_x & interior_y {
            let base = neighbour_base + (window_y0 as u32) * level.width + (window_x0 as u32);

            loop {
                let window_y = index / stride;
                let window_x = index % stride;
                let value = read_unchecked(pyramid, base + window_y * level.width + window_x);
                write_unchecked(window, index, value);
                index += THREADS;

                if index >= area {
                    break;
                }
            }
        } else {
            let last_x = width - 1;
            let last_y = height - 1;

            loop {
                let window_y = index / stride;
                let window_x = index % stride;
                let source_x = sclamp(window_x0 + window_x as i32, 0, last_x) as u32;
                let source_y = sclamp(window_y0 + window_y as i32, 0, last_y) as u32;
                let pixel_index = source_y * level.width + source_x;
                let value = read_unchecked(pyramid, neighbour_base + pixel_index);
                write_unchecked(window, index, value);
                index += THREADS;

                if index >= area {
                    break;
                }
            }
        }
    }
}

/// Writes the SAD of every candidate offset into `sad_scratch`, indexed `dy * window_side + dx`.
///
/// Each work item covers one candidate row and [OFFSETS_PER_THREAD] adjacent offsets along it. It
/// loads each window row into registers once and scores all of its offsets from them. Every SAD
/// sums its pixels in row-major order, one block row at a time.
#[inline(always)]
fn blocked_window_sads<
    const BLKSIZE: u32,
    const RADIUS: u32,
    const THREADS: u32,
    const CANDIDATES: usize,
    const BLOCK_PIXELS: usize,
    const WINDOW_AREA: usize,
>(
    centre_smem: &[f32; BLOCK_PIXELS],
    window: &[f32; WINDOW_AREA],
    sad_scratch: &mut [f32; CANDIDATES],
    thread_id: u32,
) {
    let window_side = 2 * RADIUS + 1;
    let groups_per_row = window_side.div_ceil(OFFSETS_PER_THREAD);
    let work_items = window_side * groups_per_row;
    let row_span = BLKSIZE + OFFSETS_PER_THREAD - 1;
    let stride = window_stride(BLKSIZE, RADIUS);

    let mut item = thread_id;
    if item < work_items {
        loop {
            let dy = item / groups_per_row;
            let first_dx = (item % groups_per_row) * OFFSETS_PER_THREAD;

            let mut sads = [0.0_f32; OFFSETS_PER_THREAD as usize];
            let mut iy = 0;
            loop {
                let row_start = (iy + dy) * stride + first_dx;
                let mut row = [0.0_f32; MAX_ROW_SPAN];
                unroll!(I in 0..18 => {
                    if I < row_span {
                        let value = read_unchecked(window, row_start + I);
                        write_unchecked(&mut row, I, value);
                    }
                });

                unroll!(IX in 0..16 => {
                    if IX < BLKSIZE {
                        let centre_value = read_unchecked(centre_smem, iy * BLKSIZE + IX);
                        unroll!(K in 0..3 => {
                            let shifted = read_unchecked(&row, IX + K);
                            let diff = centre_value - shifted;
                            let magnitude = diff.abs();
                            let total = read_unchecked(&sads, K);
                            let sum = total + magnitude;
                            write_unchecked(&mut sads, K, sum);
                        });
                    }
                });

                iy += 1;

                if iy >= BLKSIZE {
                    break;
                }
            }

            unroll!(K in 0..3 => {
                let dx = first_dx + K;
                if dx < window_side {
                    let total = read_unchecked(&sads, K);
                    write_unchecked(sad_scratch, dy * window_side + dx, total);
                }
            });

            item += THREADS;

            if item >= work_items {
                break;
            }
        }
    }
}

/// The index of the lowest SAD in `sad_scratch`, the lowest index on a tie.
///
/// It returns what a row-major scan with a strict `<` returns. Each lane scans every
/// `THREADS`-th candidate, each plane keeps its lowest SAD and then the lowest index holding it, and
/// every lane combines the planes' winners in plane order.
///
/// Plane reductions are only defined on whole planes, so when `fills_planes` is false it skips the
/// search and returns [NO_CANDIDATE]. Every thread of the workgroup must call it with the same
/// `fills_planes`.
#[inline(always)]
fn parallel_argmin<const THREADS: u32, const CANDIDATES: usize>(
    sad_scratch: &[f32; CANDIDATES],
    plane_sads: &mut [f32; ARGMIN_MAX_PLANES],
    plane_indices: &mut [u32; ARGMIN_MAX_PLANES],
    thread_id: u32,
    level: &SearchLevel,
    fills_planes: bool,
) -> u32 {
    let candidates = CANDIDATES as u32;

    if fills_planes {
        let mut lane_sad = UNSEARCHED_SAD;
        let mut lane_index = NO_CANDIDATE;
        let mut index = thread_id;

        if index < candidates {
            loop {
                let sad = read_unchecked(sad_scratch, index);
                if sad < lane_sad {
                    lane_sad = sad;
                    lane_index = index;
                }

                index += THREADS;

                if index >= candidates {
                    break;
                }
            }
        }

        let plane_sad = plane_min_f32(lane_sad);
        let tied_index = if lane_sad == plane_sad {
            lane_index
        } else {
            NO_CANDIDATE
        };
        let plane_index = plane_min_u32(tied_index);

        let plane = thread_id / level.plane_dim;
        if level.plane_lane == 0 {
            write_unchecked(plane_sads, plane, plane_sad);
            write_unchecked(plane_indices, plane, plane_index);
        }
    }

    sync_cube();

    let mut best_index = NO_CANDIDATE;

    if fills_planes {
        let planes = THREADS / level.plane_dim;
        let mut best_sad = read_unchecked(plane_sads, 0);
        best_index = read_unchecked(plane_indices, 0);

        if planes > 1 {
            let mut other = 1;
            loop {
                let sad = read_unchecked(plane_sads, other);
                let candidate_index = read_unchecked(plane_indices, other);
                let lower = sad < best_sad;
                let lower_tie = (sad == best_sad) & (candidate_index < best_index);
                if lower | lower_tie {
                    best_sad = sad;
                    best_index = candidate_index;
                }

                other += 1;

                if other >= planes {
                    break;
                }
            }
        }
    }

    best_index
}
