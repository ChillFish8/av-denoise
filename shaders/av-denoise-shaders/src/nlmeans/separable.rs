use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::helpers::{NeighbourPair, accumulate_pair, clamp_coord, welsch_weight};
use crate::helpers::{ffma, fmax, read_unchecked, sync_cube, udiv_unchecked, unroll, write_unchecked};
use crate::noise::{DERIVED_H2_INV_NORM, DERIVED_NOISE_OFFSET};
use crate::sized::sized_entries;

/// The workgroup width of every separable kernel, in threads.
const BLOCK_X: u32 = 32;

/// The workgroup height of every separable kernel, in threads.
const BLOCK_Y: u32 = 8;

/// The threads of one workgroup.
const THREADS: u32 = BLOCK_X * BLOCK_Y;

/// The largest patch radius of the `p12` bucket.
const P12: u32 = 12;

/// The largest patch radius of the `p16` bucket.
const P16: u32 = 16;

/// The words of a row tile, the block plus `patch_radius` pixels either side of each row.
pub(crate) const fn row_tile_words(patch_radius: u32) -> usize {
    let side_x = BLOCK_X + 2 * patch_radius;

    (side_x * BLOCK_Y) as usize
}

/// The words of a column tile, the block plus `patch_radius` pixels above and below each column.
pub(crate) const fn column_tile_words(patch_radius: u32) -> usize {
    let side_y = BLOCK_Y + 2 * patch_radius;

    (BLOCK_X * side_y) as usize
}

const _: () = assert!(
    row_tile_words(P12) == 448 && column_tile_words(P12) == 1024,
    "the p12 tiles hold 448 and 1024 words"
);

const _: () = assert!(
    row_tile_words(P16) == 512 && column_tile_words(P16) == 1280,
    "the p16 tiles hold 512 and 1280 words"
);

/// Push constants for the `nlm_vweight` entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct VerticalWeightParams {
    /// The entry of the spatial table holding the candidate's noise offset.
    pub offset_index: u32,
}

/// Push constants for the `nlm_vweight_pair_accumulate` entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct VweightPairParams {
    /// The ring slot of the forward neighbour.
    pub frame_fwd: u32,
    /// The ring slot of the backward neighbour.
    pub frame_bwd: u32,
    /// The offset's column.
    pub q_x: i32,
    /// The offset's row.
    pub q_y: i32,
}

/// The block a workgroup covers and where its thread sits in it.
#[derive(Copy, Clone)]
struct BlockSite {
    /// The block's first column.
    left: u32,
    /// The block's first row.
    top: u32,
    /// The thread's column inside the block.
    local_x: u32,
    /// The thread's row inside the block.
    local_y: u32,
}

impl BlockSite {
    #[inline(always)]
    fn new(workgroup_id: UVec3, local_id: UVec3) -> BlockSite {
        BlockSite {
            left: workgroup_id.x * BLOCK_X,
            top: workgroup_id.y * BLOCK_Y,
            local_x: local_id.x,
            local_y: local_id.y,
        }
    }

    #[inline(always)]
    fn thread_id(&self) -> u32 {
        self.local_y * BLOCK_X + self.local_x
    }

    #[inline(always)]
    fn x(&self) -> u32 {
        self.left + self.local_x
    }

    #[inline(always)]
    fn y(&self) -> u32 {
        self.top + self.local_y
    }
}

/// Fills a row tile from `plane`, whose top left pixel is at `origin_x`, `origin_y`.
///
/// Each tile row holds `tile_width` pixels, all read clamped to the frame edges.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "the fill needs the tile shape, the frame size and both buffers"
)]
fn fill_row_tile<const WORDS: usize>(
    plane: &[f32],
    tile: &mut [f32; WORDS],
    thread_id: u32,
    origin_x: i32,
    origin_y: u32,
    tile_width: u32,
    width: u32,
    height: u32,
) {
    let tile_elems = tile_width * BLOCK_Y;
    let mut index = thread_id;
    if index >= tile_elems {
        return;
    }

    loop {
        let tile_y = udiv_unchecked(index, tile_width);
        let tile_x = index - tile_y * tile_width;
        let source_x = origin_x + tile_x as i32;
        let source_y = origin_y + tile_y;
        let clamped_x = clamp_coord(source_x, width);
        let clamped_y = clamp_coord(source_y as i32, height);
        let value = read_unchecked(plane, clamped_y * width + clamped_x);
        write_unchecked(tile, index, value);
        index += THREADS;

        if index >= tile_elems {
            break;
        }
    }
}

/// Fills a column tile from `plane`, whose top left pixel is at `origin_x`, `origin_y`.
///
/// Each tile column holds `tile_height` pixels, all read clamped to the frame edges.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "the fill needs the tile shape, the frame size and both buffers"
)]
fn fill_column_tile<const WORDS: usize>(
    plane: &[f32],
    tile: &mut [f32; WORDS],
    thread_id: u32,
    origin_x: i32,
    origin_y: i32,
    tile_height: u32,
    width: u32,
    height: u32,
) {
    let tile_elems = BLOCK_X * tile_height;
    let mut index = thread_id;
    if index >= tile_elems {
        return;
    }

    loop {
        let tile_x = index % BLOCK_X;
        let tile_y = index / BLOCK_X;
        let source_x = origin_x + tile_x as i32;
        let source_y = origin_y + tile_y as i32;
        let clamped_x = clamp_coord(source_x, width);
        let clamped_y = clamp_coord(source_y, height);
        let value = read_unchecked(plane, clamped_y * width + clamped_x);
        write_unchecked(tile, index, value);
        index += THREADS;

        if index >= tile_elems {
            break;
        }
    }
}

/// Sums `taps` tile words from `first`, each `stride` words after the one before.
#[inline(always)]
fn tile_sum<const WORDS: usize>(tile: &[f32; WORDS], first: u32, stride: u32, taps: u32) -> f32 {
    let mut sum = 0.0_f32;
    let mut tap = 0;

    while tap + 4 <= taps {
        unroll!(LANE in 0..4 => {
            let index = first + (tap + LANE) * stride;
            sum += read_unchecked(tile, index);
        });
        tap += 4;
    }

    while tap < taps {
        let index = first + tap * stride;
        sum += read_unchecked(tile, index);
        tap += 1;
    }

    sum
}

/// The horizontal half of the separable box filter, summing `2 * patch_radius + 1` values per row.
///
/// The workgroup caches its block plus `patch_radius` pixels either side in a row tile.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
fn nlm_hsum<const WORDS: usize>(
    workgroup_id: UVec3,
    local_id: UVec3,
    width: u32,
    height: u32,
    patch_radius: u32,
    input: &[f32],
    output: &mut [f32],
    tile: &mut [f32; WORDS],
) {
    let site = BlockSite::new(workgroup_id, local_id);
    let tile_width = BLOCK_X + 2 * patch_radius;
    let origin_x = site.left as i32 - patch_radius as i32;
    let thread_id = site.thread_id();
    fill_row_tile(
        input, tile, thread_id, origin_x, site.top, tile_width, width, height,
    );

    sync_cube();

    let x = site.x();
    let y = site.y();
    if (x >= width) | (y >= height) {
        return;
    }

    let taps = 2 * patch_radius + 1;
    let first = site.local_y * tile_width + site.local_x;
    let sum = tile_sum(tile, first, 1, taps);
    write_unchecked(output, y * width + x, sum);
}

/// The vertical half of the separable box filter, writing the Welsch weight of each patch total.
///
/// The strength is the derived buffer's `DERIVED_H2_INV_NORM` word, and the noise offset entry
/// `offset_index` of the candidate's spatial table `offsets`.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
fn nlm_vweight<const WORDS: usize>(
    workgroup_id: UVec3,
    local_id: UVec3,
    params: &VerticalWeightParams,
    width: u32,
    height: u32,
    patch_radius: u32,
    input: &[f32],
    output: &mut [f32],
    noise: &[f32],
    offsets: &[f32],
    tile: &mut [f32; WORDS],
) {
    let site = BlockSite::new(workgroup_id, local_id);
    let tile_height = BLOCK_Y + 2 * patch_radius;
    let origin_y = site.top as i32 - patch_radius as i32;
    let thread_id = site.thread_id();
    fill_column_tile(
        input,
        tile,
        thread_id,
        site.left as i32,
        origin_y,
        tile_height,
        width,
        height,
    );

    sync_cube();

    let x = site.x();
    let y = site.y();
    if (x >= width) | (y >= height) {
        return;
    }

    let taps = 2 * patch_radius + 1;
    let first = site.local_y * BLOCK_X + site.local_x;
    let sum = tile_sum(tile, first, BLOCK_X, taps);

    let h2_inv_norm = read_unchecked(noise, DERIVED_H2_INV_NORM);
    let noise_offset = read_unchecked(offsets, params.offset_index);
    let weight = welsch_weight(sum, h2_inv_norm, noise_offset);
    write_unchecked(output, y * width + x, weight);
}

/// The paired version of `nlm_hsum`, sharing one tile pass and barrier for both buffers.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
fn nlm_hsum_pair<const WORDS: usize>(
    workgroup_id: UVec3,
    local_id: UVec3,
    width: u32,
    height: u32,
    patch_radius: u32,
    input_fwd: &[f32],
    input_bwd: &[f32],
    output_fwd: &mut [f32],
    output_bwd: &mut [f32],
    tile_fwd: &mut [f32; WORDS],
    tile_bwd: &mut [f32; WORDS],
) {
    let site = BlockSite::new(workgroup_id, local_id);
    let tile_width = BLOCK_X + 2 * patch_radius;
    let tile_elems = tile_width * BLOCK_Y;
    let origin_x = site.left as i32 - patch_radius as i32;

    let mut index = site.thread_id();
    if index < tile_elems {
        loop {
            let tile_y = udiv_unchecked(index, tile_width);
            let tile_x = index - tile_y * tile_width;
            let source_x = origin_x + tile_x as i32;
            let source_y = site.top + tile_y;
            let clamped_x = clamp_coord(source_x, width);
            let clamped_y = clamp_coord(source_y as i32, height);
            let source = clamped_y * width + clamped_x;
            let value_fwd = read_unchecked(input_fwd, source);
            let value_bwd = read_unchecked(input_bwd, source);
            write_unchecked(tile_fwd, index, value_fwd);
            write_unchecked(tile_bwd, index, value_bwd);
            index += THREADS;

            if index >= tile_elems {
                break;
            }
        }
    }

    sync_cube();

    let x = site.x();
    let y = site.y();
    if (x >= width) | (y >= height) {
        return;
    }

    let taps = 2 * patch_radius + 1;
    let first = site.local_y * tile_width + site.local_x;
    let mut sum_fwd = 0.0_f32;
    let mut sum_bwd = 0.0_f32;
    let mut tap = 0;

    while tap + 4 <= taps {
        unroll!(LANE in 0..4 => {
            let tile_index = first + tap + LANE;
            sum_fwd += read_unchecked(tile_fwd, tile_index);
            sum_bwd += read_unchecked(tile_bwd, tile_index);
        });
        tap += 4;
    }

    while tap < taps {
        let tile_index = first + tap;
        sum_fwd += read_unchecked(tile_fwd, tile_index);
        sum_bwd += read_unchecked(tile_bwd, tile_index);
        tap += 1;
    }

    let pixel = y * width + x;
    write_unchecked(output_fwd, pixel, sum_fwd);
    write_unchecked(output_bwd, pixel, sum_bwd);
}

/// Finishes the paired separable path with the vertical sum, the Welsch weights and accumulation.
///
/// The backward tile is read from `hsum_bwd` shifted by `-q`, so each column sum lands on the
/// backward neighbour's weight.
///
/// When `use_confidence` is 1, each weight is scaled by its block's confidence from `conf_fwd` and
/// `conf_bwd`. `step`, `blocks_x` and `blocks_y` describe the motion block grid. When it is 0 the
/// confidence buffers are never read.
///
/// The strength and the noise offset are the derived buffer's `DERIVED_H2_INV_NORM` and
/// `DERIVED_NOISE_OFFSET` words.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
fn nlm_vweight_pair_accumulate<const CH: u32, const WORDS: usize>(
    workgroup_id: UVec3,
    local_id: UVec3,
    params: &VweightPairParams,
    width: u32,
    height: u32,
    patch_radius: u32,
    use_confidence: u32,
    step: u32,
    blocks_x: u32,
    blocks_y: u32,
    hsum_fwd: &[f32],
    hsum_bwd: &[f32],
    input: &[f32],
    accum: &mut [f32],
    weight_sum: &mut [f32],
    max_weight: &mut [f32],
    conf_fwd: &[f32],
    conf_bwd: &[f32],
    noise: &[f32],
    tile_fwd: &mut [f32; WORDS],
    tile_bwd: &mut [f32; WORDS],
) {
    let site = BlockSite::new(workgroup_id, local_id);
    let tile_height = BLOCK_Y + 2 * patch_radius;
    let tile_elems = BLOCK_X * tile_height;
    let fwd_origin_y = site.top as i32 - patch_radius as i32;
    let bwd_origin_y = fwd_origin_y - params.q_y;
    let bwd_origin_x = site.left as i32 - params.q_x;

    let mut index = site.thread_id();
    if index < tile_elems {
        loop {
            let tile_x = index % BLOCK_X;
            let tile_y = index / BLOCK_X;

            let fwd_source_x = site.left + tile_x;
            let fwd_source_y = fwd_origin_y + tile_y as i32;
            let fwd_clamped_x = clamp_coord(fwd_source_x as i32, width);
            let fwd_clamped_y = clamp_coord(fwd_source_y, height);
            let fwd_value = read_unchecked(hsum_fwd, fwd_clamped_y * width + fwd_clamped_x);
            write_unchecked(tile_fwd, index, fwd_value);

            let bwd_source_x = bwd_origin_x + tile_x as i32;
            let bwd_source_y = bwd_origin_y + tile_y as i32;
            let bwd_clamped_x = clamp_coord(bwd_source_x, width);
            let bwd_clamped_y = clamp_coord(bwd_source_y, height);
            let bwd_value = read_unchecked(hsum_bwd, bwd_clamped_y * width + bwd_clamped_x);
            write_unchecked(tile_bwd, index, bwd_value);

            index += THREADS;

            if index >= tile_elems {
                break;
            }
        }
    }

    sync_cube();

    let x = site.x();
    let y = site.y();
    if (x >= width) | (y >= height) {
        return;
    }

    let taps = 2 * patch_radius + 1;
    let first = site.local_y * BLOCK_X + site.local_x;
    let mut sum_fwd = 0.0_f32;
    let mut sum_bwd = 0.0_f32;
    let mut tap = 0;

    while tap + 4 <= taps {
        unroll!(LANE in 0..4 => {
            let tile_index = first + (tap + LANE) * BLOCK_X;
            sum_fwd += read_unchecked(tile_fwd, tile_index);
            sum_bwd += read_unchecked(tile_bwd, tile_index);
        });
        tap += 4;
    }

    while tap < taps {
        let tile_index = first + tap * BLOCK_X;
        sum_fwd += read_unchecked(tile_fwd, tile_index);
        sum_bwd += read_unchecked(tile_bwd, tile_index);
        tap += 1;
    }

    let h2_inv_norm = read_unchecked(noise, DERIVED_H2_INV_NORM);
    let noise_offset = read_unchecked(noise, DERIVED_NOISE_OFFSET);
    let mut weight_fwd = welsch_weight(sum_fwd, h2_inv_norm, noise_offset);
    let mut weight_bwd = welsch_weight(sum_bwd, h2_inv_norm, noise_offset);

    if use_confidence == 1 {
        let column = udiv_unchecked(x, step);
        let row = udiv_unchecked(y, step);
        let block_col = column.min(blocks_x - 1);
        let block_row = row.min(blocks_y - 1);
        let block = block_row * blocks_x + block_col;
        let raw_fwd = read_unchecked(conf_fwd, block);
        let raw_bwd = read_unchecked(conf_bwd, block);
        let scale_fwd = fmax(raw_fwd, 0.0);
        let scale_bwd = fmax(raw_bwd, 0.0);
        weight_fwd = ffma(weight_fwd, scale_fwd, 0.0);
        weight_bwd = ffma(weight_bwd, scale_bwd, 0.0);
    }

    let pair = NeighbourPair {
        x,
        y,
        q_x: params.q_x,
        q_y: params.q_y,
        frame_fwd: params.frame_fwd,
        frame_bwd: params.frame_bwd,
        weight_fwd,
        weight_bwd,
    };
    let add_in_turn = use_confidence == 1;
    accumulate_pair::<CH>(
        input,
        accum,
        weight_sum,
        max_weight,
        pair,
        add_in_turn,
        width,
        height,
    );
}

/// Emits one `nlm_hsum` entry per `(suffix, patch_radius)` row.
macro_rules! hsum_entries {
    ($(($suffix:ident, $patch:expr)),* $(,)?) => {
        $(
            sized_entries!(
                #[expect(
                    clippy::too_many_arguments,
                    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
                )]
                nlm_hsum(
                    #[spirv(workgroup_id)] workgroup_id: UVec3,
                    #[spirv(local_invocation_id)] local_id: UVec3,
                    #[spirv(spec_constant(id = 0))] width: u32,
                    #[spirv(spec_constant(id = 1))] height: u32,
                    #[spirv(spec_constant(id = 2))] patch_radius: u32,
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
                    #[spirv(workgroup)] tile: &mut [f32; row_tile_words($patch)],
                ),
                [($suffix, (32, 8), { row_tile_words($patch) })],
            );
        )*
    };
}

hsum_entries!((p12, P12), (p16, P16));

/// Emits one `nlm_vweight` entry per `(suffix, patch_radius)` row.
macro_rules! vweight_entries {
    ($(($suffix:ident, $patch:expr)),* $(,)?) => {
        $(
            sized_entries!(
                #[expect(
                    clippy::too_many_arguments,
                    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
                )]
                nlm_vweight(
                    #[spirv(workgroup_id)] workgroup_id: UVec3,
                    #[spirv(local_invocation_id)] local_id: UVec3,
                    #[spirv(push_constant)] params: &VerticalWeightParams,
                    #[spirv(spec_constant(id = 0))] width: u32,
                    #[spirv(spec_constant(id = 1))] height: u32,
                    #[spirv(spec_constant(id = 2))] patch_radius: u32,
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] noise: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] offsets: &[f32],
                    #[spirv(workgroup)] tile: &mut [f32; column_tile_words($patch)],
                ),
                [($suffix, (32, 8), { column_tile_words($patch) })],
            );
        )*
    };
}

vweight_entries!((p12, P12), (p16, P16));

/// Emits one `nlm_hsum_pair` entry per `(suffix, patch_radius)` row.
macro_rules! hsum_pair_entries {
    ($(($suffix:ident, $patch:expr)),* $(,)?) => {
        $(
            sized_entries!(
                #[expect(
                    clippy::too_many_arguments,
                    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
                )]
                nlm_hsum_pair(
                    #[spirv(workgroup_id)] workgroup_id: UVec3,
                    #[spirv(local_invocation_id)] local_id: UVec3,
                    #[spirv(spec_constant(id = 0))] width: u32,
                    #[spirv(spec_constant(id = 1))] height: u32,
                    #[spirv(spec_constant(id = 2))] patch_radius: u32,
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input_fwd: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] input_bwd: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output_fwd: &mut [f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output_bwd: &mut [f32],
                    #[spirv(workgroup)] tile_fwd: &mut [f32; row_tile_words($patch)],
                    #[spirv(workgroup)] tile_bwd: &mut [f32; row_tile_words($patch)],
                ),
                [($suffix, (32, 8), { row_tile_words($patch) })],
            );
        )*
    };
}

hsum_pair_entries!((p12, P12), (p16, P16));

/// Emits one `nlm_vweight_pair_accumulate` entry per `(suffix, channels, patch_radius)` row.
macro_rules! vweight_pair_entries {
    ($(($suffix:ident, $channels:literal, $patch:expr)),* $(,)?) => {
        $(
            sized_entries!(
                #[expect(
                    clippy::too_many_arguments,
                    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
                )]
                nlm_vweight_pair_accumulate(
                    #[spirv(workgroup_id)] workgroup_id: UVec3,
                    #[spirv(local_invocation_id)] local_id: UVec3,
                    #[spirv(push_constant)] params: &VweightPairParams,
                    #[spirv(spec_constant(id = 0))] width: u32,
                    #[spirv(spec_constant(id = 1))] height: u32,
                    #[spirv(spec_constant(id = 2))] patch_radius: u32,
                    #[spirv(spec_constant(id = 3))] use_confidence: u32,
                    #[spirv(spec_constant(id = 4))] step: u32,
                    #[spirv(spec_constant(id = 5))] blocks_x: u32,
                    #[spirv(spec_constant(id = 6))] blocks_y: u32,
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] hsum_fwd: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] hsum_bwd: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] input: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] accum: &mut [f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] weight_sum: &mut [f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] max_weight: &mut [f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] conf_fwd: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] conf_bwd: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] noise: &[f32],
                    #[spirv(workgroup)] tile_fwd: &mut [f32; column_tile_words($patch)],
                    #[spirv(workgroup)] tile_bwd: &mut [f32; column_tile_words($patch)],
                ),
                [($suffix, (32, 8), $channels, { column_tile_words($patch) })],
            );
        )*
    };
}

vweight_pair_entries!(
    (c1_p12, 1, P12),
    (c1_p16, 1, P16),
    (c2_p12, 2, P12),
    (c2_p16, 2, P16),
);
