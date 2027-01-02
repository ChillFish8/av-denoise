use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::cell_shift::{
    CELL_UNITS,
    CODE_SCALE,
    MemberPlace,
    ROW_WORDS,
    SHIFT_MARGIN,
    SHIFT_TAPS,
    SHIFT_TILE,
    ShiftFrame,
    ShiftScratch,
    TILE_PIXELS,
    clamp_to,
    shifted_sample,
    shifted_sample_c2,
};
use super::cell_stats::{FINE_BAND_COEFFS, MID_BAND_COEFFS, dct8_band_energies, spatial_mad_variance};
use super::{
    CB,
    CONF_MEAN,
    CR,
    FIELDS,
    LEVEL,
    LOOKS,
    LUMA,
    LUMA_MAX,
    LUMA_MIN,
    MOTION,
    SPATIAL_FINE,
    SPATIAL_MID,
};
use crate::helpers::{
    ffma,
    fmax,
    fmin,
    fround,
    fsqrt,
    plane_max,
    plane_min_f32,
    plane_sum,
    read_unchecked,
    sync_cube,
    udiv_unchecked,
    unroll,
    write_unchecked,
};
use crate::noise::{CELL_SIZE, STATS_CUT};

/// Members of a cell stack besides its centre.
const STACK_MEMBERS: u32 = 4;

/// Frames of a stack, its members then the centre.
const STACK_FRAMES: u32 = STACK_MEMBERS + 1;

/// The centre's index among the stack's frames.
const CENTRE: u32 = STACK_MEMBERS;

/// Maximum subgroups in one workgroup, sized for 16-wide subgroups.
const MAX_SUBGROUPS: u32 = CELL_UNITS / 16;

const _: () = assert!(
    CELL_UNITS.is_multiple_of(16) && MAX_SUBGROUPS == 4,
    "the reduction scratch fits 16-wide subgroups"
);

/// Sums of the first reduction: each member's difference to centre and to neighbour.
const STACK_SUMS: u32 = 2 * STACK_MEMBERS;

/// Sums of the second reduction: mid-band DCT, fine-band DCT, temporal mean.
const CELL_SUMS: u32 = 3;

/// The second reduction's minimum slot.
const CELL_MIN: u32 = CELL_SUMS;

/// The second reduction's maximum slot.
const CELL_MAX: u32 = CELL_SUMS + 1;

/// The second reduction's slot of the mid-band spatial DCT energy.
const SUM_SPATIAL_MID: u32 = 0;

/// The second reduction's slot of the fine-band spatial DCT energy.
const SUM_SPATIAL_FINE: u32 = 1;

/// The second reduction's slot of the temporal mean.
const SUM_LUMA: u32 = 2;

/// The shared sums both reductions use, [MAX_SUBGROUPS] values per slot.
const REDUCE_SLOTS: u32 = STACK_SUMS;

const _: () = assert!(
    CELL_MAX < REDUCE_SLOTS,
    "the second reduction fits the first one's slots"
);

/// The shared words of the reduction slots.
const SUM_WORDS: usize = (REDUCE_SLOTS * MAX_SUBGROUPS) as usize;

const _: () = assert!(
    STACK_MEMBERS == 4 && STACK_FRAMES == 5 && SHIFT_TILE == 25,
    "the member, frame and tap loops unroll these counts"
);
const _: () = assert!(
    CELL_SIZE == 8 && SHIFT_TAPS == 32 && REDUCE_SLOTS == 8,
    "the bit shifts and reduction loops assume these sizes"
);

/// The words of the push constants' lag table, five per member.
const MEMBER_WORDS: u32 = 5;

/// Minimum noise-independent forward-backward confidence required for a member to join a cell stack.
const CONF_SCENE_MIN: f32 = 0.25;

/// The Cb and Cr each reading holds, neutral grey in 8-bit codes.
const CHROMA_NEUTRAL: f32 = 128.0;

/// A quiet NaN, which marks a field with no value.
const NAN_BITS: u32 = 0x7FC0_0000;

/// The share of `2 * level` a repeated member's residual reaches.
const REPEAT_SHARE: f32 = 0.255_842_8;

/// One member's entry in the lag table.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct StackMemberEntry {
    /// The member's lag from the centre.
    pub lag: i32,
    /// The first word of the member's vectors and offsets in the pass ring.
    pub vector_base: u32,
    /// The first word of the member's confidence plane in the pass ring.
    pub conf_base: u32,
    /// The first word of the member's pair stats in the pass ring.
    pub stats_base: u32,
    /// 1 when the stack holds the member.
    pub present: u32,
}

/// Push constants for [scene_cell_readings].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CellReadingsParams {
    /// The frame's width in pixels.
    pub width: u32,
    /// The frame's height in pixels.
    pub height: u32,
    /// The fine blocks across the frame.
    pub blocks_x: u32,
    /// The fine blocks down the frame.
    pub blocks_y: u32,
    /// Horizontal subsampling shift from the motion field to this plane.
    pub shift_x: u32,
    /// Vertical subsampling shift from the motion field to this plane.
    pub shift_y: u32,
    /// Words between consecutive pixels in the plane buffer.
    pub channel_stride: u32,
    /// Word offset of the sampled channel within each pixel.
    pub channel_offset: u32,
    /// The lag table, one entry per member slot.
    pub members: [StackMemberEntry; STACK_MEMBERS as usize],
}

const _: () = assert!(
    size_of::<StackMemberEntry>() == (MEMBER_WORDS * 4) as usize,
    "a lag table entry holds five words"
);

/// Reads each 8x8 cell's temporal spatial-MAD variance and multi-scale DCT spatial energies from
/// its five-frame stack, writing [FIELDS] values per cell.
#[spirv(compute(threads(64)))]
#[expect(
    clippy::too_many_arguments,
    reason = "the reading binds five frames, the pass ring and its scratch"
)]
pub fn scene_cell_readings(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(num_workgroups)] workgroups: UVec3,
    #[spirv(subgroup_size)] plane_dim: u32,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(spec_constant(id = 0))] tile_size_bits: u32,
    #[spirv(push_constant)] params: &CellReadingsParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] member_0: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] member_1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] member_2: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] member_3: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] vectors: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] offsets: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] stats: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] confidence: &[f32],
    #[spirv(workgroup)] tile: &mut [f32; TILE_PIXELS as usize],
    #[spirv(workgroup)] rows: &mut [f32; ROW_WORDS],
    #[spirv(workgroup)] sums: &mut [f32; SUM_WORDS],
) {
    let tile_size = f32::from_bits(tile_size_bits);
    let width = params.width;
    let height = params.height;

    let unit = local_id.x;
    let cell_x = workgroup_id.x;
    let cell_y = workgroup_id.y;
    let cell = cell_y * workgroups.x + cell_x;
    let origin_x = (cell_x * CELL_SIZE) as i32;
    let origin_y = (cell_y * CELL_SIZE) as i32;
    let local_x = unit & (CELL_SIZE - 1);
    let local_y = unit >> 3;
    let pixel_x = clamp_to(origin_x + local_x as i32, width);
    let pixel_y = clamp_to(origin_y + local_y as i32, height);

    let raw_planes = udiv_unchecked(CELL_UNITS, plane_dim);
    let planes = raw_planes.max(1);
    let subgroup = udiv_unchecked(unit, plane_dim);

    // The fine block whose step cell starts at the cell's origin.
    let step_x = 2_u32 << params.shift_x;
    let step_y = 2_u32 << params.shift_y;
    let block_x = (cell_x * step_x).min(params.blocks_x - 1);
    let block_y = (cell_y * step_y).min(params.blocks_y - 1);
    let block = block_y * params.blocks_x + block_x;

    let mut lags = [0_i32; STACK_FRAMES as usize];
    let mut member_live = [0_u32; STACK_MEMBERS as usize];
    let mut member_still = [0_u32; STACK_MEMBERS as usize];
    let mut places = [MemberPlace::ZERO; STACK_MEMBERS as usize];
    let mut speeds = [0.0_f32; STACK_MEMBERS as usize];
    let mut speed_count = 0_u32;
    let conf_mean = gather_stack_places(
        params,
        block,
        origin_x,
        origin_y,
        vectors,
        offsets,
        stats,
        confidence,
        &mut lags,
        &mut member_live,
        &mut member_still,
        &mut places,
        &mut speeds,
        &mut speed_count,
    );
    let live = [member_live[0], member_live[1], member_live[2], member_live[3], 1];

    let frame = ShiftFrame {
        width,
        height,
        channel_stride: params.channel_stride,
        channel_offset: params.channel_offset,
        tile_size,
    };
    let mut scratch = ShiftScratch { tile, rows };
    let mut aligned = [0.0_f32; STACK_FRAMES as usize];
    let centre_pixel_idx = pixel_y * width + pixel_x;
    let centre_index = centre_pixel_idx * params.channel_stride + params.channel_offset;
    let centre_value = read_unchecked(centre, centre_index);
    aligned[CENTRE as usize] = centre_value * CODE_SCALE;

    if live[0] != 0 {
        aligned[0] = shifted_sample(member_0, &mut scratch, unit, places[0], frame);
    }

    if live[1] != 0 {
        aligned[1] = shifted_sample(member_1, &mut scratch, unit, places[1], frame);
    }

    if live[2] != 0 {
        aligned[2] = shifted_sample(member_2, &mut scratch, unit, places[2], frame);
    }

    if live[3] != 0 {
        aligned[3] = shifted_sample(member_3, &mut scratch, unit, places[3], frame);
    }

    let mut mean_partials = [0.0_f32; STACK_FRAMES as usize];
    unroll!(FRAME in 0..5 => {
        mean_partials[FRAME as usize] = plane_sum(aligned[FRAME as usize]);
    });

    let ctx = CellChannelCtx {
        unit,
        planes,
        subgroup,
        plane_lane,
        lags: &lags,
        live: &live,
        member_still: &member_still,
        conf_mean,
        motion: median_of(&mut speeds, speed_count),
    };
    let fields = compute_cell_fields(&ctx, &aligned, &mean_partials, scratch.rows, sums);
    if unit == 0 {
        write_cell_fields(out, cell * FIELDS, &fields);
    }
}

/// Fused dual-channel variant of [scene_cell_readings] for interleaved 2-channel chroma (`Cb`,
/// `Cr`), reading motion vectors, confidence, and interleaved pixels once and writing both
/// `out_cb` and `out_cr` in a single dispatch.
#[spirv(compute(threads(64)))]
#[expect(
    clippy::too_many_arguments,
    reason = "the fused reading binds five interleaved frames, the pass ring, two outputs and scratch"
)]
pub fn scene_cell_readings_c2(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(num_workgroups)] workgroups: UVec3,
    #[spirv(subgroup_size)] plane_dim: u32,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(spec_constant(id = 0))] tile_size_bits: u32,
    #[spirv(push_constant)] params: &CellReadingsParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] member_0: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] member_1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] member_2: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] member_3: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] vectors: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] offsets: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] stats: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] out_cb: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] out_cr: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] confidence: &[f32],
    #[spirv(workgroup)] tile_cb: &mut [f32; TILE_PIXELS as usize],
    #[spirv(workgroup)] tile_cr: &mut [f32; TILE_PIXELS as usize],
    #[spirv(workgroup)] rows: &mut [f32; ROW_WORDS],
    #[spirv(workgroup)] sums: &mut [f32; SUM_WORDS],
) {
    let tile_size = f32::from_bits(tile_size_bits);
    let width = params.width;
    let height = params.height;

    let unit = local_id.x;
    let cell_x = workgroup_id.x;
    let cell_y = workgroup_id.y;
    let cell = cell_y * workgroups.x + cell_x;
    let origin_x = (cell_x * CELL_SIZE) as i32;
    let origin_y = (cell_y * CELL_SIZE) as i32;
    let local_x = unit & (CELL_SIZE - 1);
    let local_y = unit >> 3;
    let pixel_x = clamp_to(origin_x + local_x as i32, width);
    let pixel_y = clamp_to(origin_y + local_y as i32, height);

    let raw_planes = udiv_unchecked(CELL_UNITS, plane_dim);
    let planes = raw_planes.max(1);
    let subgroup = udiv_unchecked(unit, plane_dim);

    let step_x = 2_u32 << params.shift_x;
    let step_y = 2_u32 << params.shift_y;
    let block_x = (cell_x * step_x).min(params.blocks_x - 1);
    let block_y = (cell_y * step_y).min(params.blocks_y - 1);
    let block = block_y * params.blocks_x + block_x;

    let mut lags = [0_i32; STACK_FRAMES as usize];
    let mut member_live = [0_u32; STACK_MEMBERS as usize];
    let mut member_still = [0_u32; STACK_MEMBERS as usize];
    let mut places = [MemberPlace::ZERO; STACK_MEMBERS as usize];
    let mut speeds = [0.0_f32; STACK_MEMBERS as usize];
    let mut speed_count = 0_u32;
    let conf_mean = gather_stack_places(
        params,
        block,
        origin_x,
        origin_y,
        vectors,
        offsets,
        stats,
        confidence,
        &mut lags,
        &mut member_live,
        &mut member_still,
        &mut places,
        &mut speeds,
        &mut speed_count,
    );
    let motion = median_of(&mut speeds, speed_count);
    let live = [member_live[0], member_live[1], member_live[2], member_live[3], 1];

    let frame = ShiftFrame {
        width,
        height,
        channel_stride: 2,
        channel_offset: 0,
        tile_size,
    };
    let mut aligned_cb = [0.0_f32; STACK_FRAMES as usize];
    let mut aligned_cr = [0.0_f32; STACK_FRAMES as usize];
    let centre_pixel_idx = pixel_y * width + pixel_x;
    let centre_base = centre_pixel_idx * 2;
    aligned_cb[CENTRE as usize] = read_unchecked(centre, centre_base) * CODE_SCALE;
    aligned_cr[CENTRE as usize] = read_unchecked(centre, centre_base + 1) * CODE_SCALE;

    if live[0] != 0 {
        let (cb, cr) = shifted_sample_c2(member_0, tile_cb, tile_cr, rows, unit, places[0], frame);
        aligned_cb[0] = cb;
        aligned_cr[0] = cr;
    }

    if live[1] != 0 {
        let (cb, cr) = shifted_sample_c2(member_1, tile_cb, tile_cr, rows, unit, places[1], frame);
        aligned_cb[1] = cb;
        aligned_cr[1] = cr;
    }

    if live[2] != 0 {
        let (cb, cr) = shifted_sample_c2(member_2, tile_cb, tile_cr, rows, unit, places[2], frame);
        aligned_cb[2] = cb;
        aligned_cr[2] = cr;
    }

    if live[3] != 0 {
        let (cb, cr) = shifted_sample_c2(member_3, tile_cb, tile_cr, rows, unit, places[3], frame);
        aligned_cb[3] = cb;
        aligned_cr[3] = cr;
    }

    // Stage aligned_cb[0..5] and aligned_cr[0..5] in tile_cb/tile_cr (625 floats each, free after
    // shifting) so a single non-unrolled `while ch < 2` loop runs compute_cell_fields once,
    // keeping SGPRs and VGPRs low (0 spills).
    unroll!(FRAME in 0..5 => {
        let slot = FRAME * CELL_UNITS + unit;
        write_unchecked(tile_cb, slot, aligned_cb[FRAME as usize]);
        write_unchecked(tile_cr, slot, aligned_cr[FRAME as usize]);
    });

    let ctx = CellChannelCtx {
        unit,
        planes,
        subgroup,
        plane_lane,
        lags: &lags,
        live: &live,
        member_still: &member_still,
        conf_mean,
        motion,
    };

    let mut ch = 0_u32;
    while ch < 2 {
        let mut aligned = [0.0_f32; STACK_FRAMES as usize];
        unroll!(FRAME in 0..5 => {
            let slot = FRAME * CELL_UNITS + unit;
            aligned[FRAME as usize] = if ch == 0 {
                read_unchecked(tile_cb, slot)
            } else {
                read_unchecked(tile_cr, slot)
            };
        });

        let mut mean_partials = [0.0_f32; STACK_FRAMES as usize];
        unroll!(FRAME in 0..5 => {
            mean_partials[FRAME as usize] = plane_sum(aligned[FRAME as usize]);
        });

        let fields = compute_cell_fields(&ctx, &aligned, &mean_partials, rows, sums);
        if unit == 0 {
            let base = cell * FIELDS;
            if ch == 0 {
                write_cell_fields(out_cb, base, &fields);
            } else {
                write_cell_fields(out_cr, base, &fields);
            }
        }

        sync_cube();
        ch += 1;
    }
}

struct CellChannelCtx<'a> {
    unit: u32,
    planes: u32,
    subgroup: u32,
    plane_lane: u32,
    lags: &'a [i32; STACK_FRAMES as usize],
    live: &'a [u32; STACK_FRAMES as usize],
    member_still: &'a [u32; STACK_MEMBERS as usize],
    conf_mean: f32,
    motion: f32,
}

#[inline(always)]
fn compute_cell_fields(
    ctx: &CellChannelCtx<'_>,
    aligned: &[f32; STACK_FRAMES as usize],
    mean_partials: &[f32; STACK_FRAMES as usize],
    rows: &mut [f32; ROW_WORDS],
    sums: &mut [f32; SUM_WORDS],
) -> [f32; FIELDS as usize] {
    if ctx.plane_lane == 0 {
        unroll!(FRAME in 0..5 => {
            write_unchecked(
                sums,
                FRAME * MAX_SUBGROUPS + ctx.subgroup,
                mean_partials[FRAME as usize],
            );
        });
    }

    sync_cube();

    let pixel_count = CELL_UNITS as f32;
    let bessel_count = (CELL_UNITS - 1) as f32;
    let mut demeaned = [0.0_f32; STACK_FRAMES as usize];
    unroll!(FRAME in 0..5 => {
        let index = FRAME as usize;
        let frame_total = sum_subgroups(sums, FRAME, ctx.planes);
        let frame_mean = frame_total / pixel_count;
        demeaned[index] = aligned[index] - frame_mean;
    });

    sync_cube();

    let mut neighbours = [0_u32; STACK_MEMBERS as usize];
    unroll!(MEMBER in 0..4 => {
        neighbours[MEMBER as usize] = towards_centre(ctx.lags, ctx.live, MEMBER);
    });

    let centre_sample = demeaned[CENTRE as usize];
    let mut stack_partials = [0.0_f32; STACK_SUMS as usize];
    unroll!(MEMBER in 0..4 => {
        let index = MEMBER as usize;
        let neighbour_sample = read_unchecked(&demeaned, neighbours[index]);
        let to_centre = demeaned[index] - centre_sample;
        let to_neighbour = demeaned[index] - neighbour_sample;
        let counted = if ctx.live[index] != 0 { 1.0_f32 } else { 0.0 };
        let centre_square = to_centre * to_centre;
        let neighbour_square = to_neighbour * to_neighbour;
        stack_partials[index] = plane_sum(centre_square * counted);
        stack_partials[(MEMBER + STACK_MEMBERS) as usize] = plane_sum(neighbour_square * counted);
    });

    if ctx.plane_lane == 0 {
        unroll!(SLOT in 0..8 => {
            write_unchecked(
                sums,
                SLOT * MAX_SUBGROUPS + ctx.subgroup,
                stack_partials[SLOT as usize],
            );
        });
    }

    sync_cube();

    let mut neighbour_differences = [0.0_f32; STACK_MEMBERS as usize];
    let mut live_differences = [0.0_f32; STACK_MEMBERS as usize];
    let mut live_count = 0_u32;
    unroll!(MEMBER in 0..4 => {
        let index = MEMBER as usize;
        let centre_total = sum_subgroups(sums, MEMBER, ctx.planes);
        let neighbour_total = sum_subgroups(sums, MEMBER + STACK_MEMBERS, ctx.planes);
        let to_centre = centre_total / bessel_count;
        neighbour_differences[index] = neighbour_total / bessel_count;

        if ctx.live[index] != 0 {
            write_unchecked(&mut live_differences, live_count, to_centre);
            live_count += 1;
        }
    });

    let median_difference = median_of(&mut live_differences, live_count);
    let level_guess = median_difference * 0.5;
    let threshold = 2.0 * level_guess * REPEAT_SHARE;
    let neighbourhood = Neighbourhood {
        lags: ctx.lags,
        live: ctx.live,
        still: ctx.member_still,
        neighbours: &neighbours,
        differences: &neighbour_differences,
    };
    let mut groups = [0_u32; STACK_FRAMES as usize];
    let looks = merge_repeats(&neighbourhood, threshold, &mut groups);
    let pixel_level = group_variance(&demeaned, ctx.live, &groups, looks);

    let mut frame_total = 0.0_f32;
    let mut frame_count = 0.0_f32;
    unroll!(FRAME in 0..5 => {
        if ctx.live[FRAME as usize] != 0 {
            frame_total += aligned[FRAME as usize];
            frame_count += 1.0;
        }
    });
    let temporal_mean = frame_total / frame_count;

    // Unfiltered spatial MAD over per-pixel temporal standard deviations.
    let mad_level = spatial_mad_variance(
        rows,
        ctx.unit,
        ctx.planes,
        ctx.subgroup,
        ctx.plane_lane,
        pixel_level,
        looks,
    );

    // Multi-scale 8x8 orthonormal DCT on the centre frame cell.
    let centre_pixel = aligned[CENTRE as usize];
    write_unchecked(rows, ctx.unit, centre_pixel);
    sync_cube();
    let (mid_energy, fine_energy) = dct8_band_energies(rows, ctx.unit);

    let mid_plane = plane_sum(mid_energy);
    let fine_plane = plane_sum(fine_energy);
    let luma_plane = plane_sum(temporal_mean);
    let min_plane = plane_min_f32(temporal_mean);
    let max_plane = plane_max(temporal_mean);

    if ctx.plane_lane == 0 {
        write_unchecked(sums, SUM_SPATIAL_MID * MAX_SUBGROUPS + ctx.subgroup, mid_plane);
        write_unchecked(sums, SUM_SPATIAL_FINE * MAX_SUBGROUPS + ctx.subgroup, fine_plane);
        write_unchecked(sums, SUM_LUMA * MAX_SUBGROUPS + ctx.subgroup, luma_plane);
        write_unchecked(sums, CELL_MIN * MAX_SUBGROUPS + ctx.subgroup, min_plane);
        write_unchecked(sums, CELL_MAX * MAX_SUBGROUPS + ctx.subgroup, max_plane);
    }

    sync_cube();

    let mut result = [0.0_f32; FIELDS as usize];
    if ctx.unit == 0 {
        let mid_total = sum_subgroups(sums, SUM_SPATIAL_MID, ctx.planes);
        let fine_total = sum_subgroups(sums, SUM_SPATIAL_FINE, ctx.planes);
        let luma_total = sum_subgroups(sums, SUM_LUMA, ctx.planes);
        let luma_min = min_subgroups(sums, CELL_MIN, ctx.planes);
        let luma_max = max_subgroups(sums, CELL_MAX, ctx.planes);

        let level = if looks >= 2 {
            mad_level
        } else {
            f32::from_bits(NAN_BITS)
        };

        result[LEVEL as usize] = level;
        result[SPATIAL_MID as usize] = mid_total / MID_BAND_COEFFS;
        result[SPATIAL_FINE as usize] = fine_total / FINE_BAND_COEFFS;
        result[MOTION as usize] = ctx.motion;
        result[CONF_MEAN as usize] = ctx.conf_mean;
        result[LUMA as usize] = luma_total / pixel_count;
        result[LUMA_MIN as usize] = luma_min;
        result[LUMA_MAX as usize] = luma_max;
        result[CB as usize] = CHROMA_NEUTRAL;
        result[CR as usize] = CHROMA_NEUTRAL;
        result[LOOKS as usize] = looks as f32;
    }

    result
}

#[inline(always)]
fn write_cell_fields(out: &mut [f32], base: u32, fields: &[f32; FIELDS as usize]) {
    unroll!(FIELD in 0..11 => {
        write_unchecked(out, base + FIELD, fields[FIELD as usize]);
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "gathers per-member motion metadata and outputs into caller stack arrays"
)]
#[inline(always)]
fn gather_stack_places(
    params: &CellReadingsParams,
    block: u32,
    origin_x: i32,
    origin_y: i32,
    vectors: &[i32],
    offsets: &[f32],
    stats: &[u32],
    confidence: &[f32],
    lags: &mut [i32; STACK_FRAMES as usize],
    member_live: &mut [u32; STACK_MEMBERS as usize],
    member_still: &mut [u32; STACK_MEMBERS as usize],
    places: &mut [MemberPlace; STACK_MEMBERS as usize],
    speeds: &mut [f32; STACK_MEMBERS as usize],
    speed_count: &mut u32,
) -> f32 {
    let scale_x = (1_u32 << params.shift_x) as f32;
    let scale_y = (1_u32 << params.shift_y) as f32;
    let mut conf_sum = 0.0_f32;
    let mut conf_count = 0_u32;

    unroll!(MEMBER in 0..4 => {
        let index = MEMBER as usize;
        let entry = params.members[index];
        let cut_word = read_unchecked(stats, entry.stats_base + STATS_CUT);
        let source = entry.vector_base + block * 2;
        let vector_x = read_unchecked(vectors, source);
        let vector_y = read_unchecked(vectors, source + 1);
        let offset_x = read_unchecked(offsets, source);
        let offset_y = read_unchecked(offsets, source + 1);

        let present = entry.present != 0;
        let uncut = present & (cut_word == 0);
        let conf = read_unchecked(confidence, entry.conf_base + block);
        if uncut {
            conf_sum += conf;
            conf_count += 1;
        }
        let joins = uncut & (conf >= CONF_SCENE_MIN);
        lags[index] = entry.lag;
        member_live[index] = u32::from(joins);

        if joins {
            let moved_x = (vector_x as f32 + offset_x) / scale_x;
            let moved_y = (vector_y as f32 + offset_y) / scale_y;
            let whole_x = fround(moved_x) as i32;
            let whole_y = fround(moved_y) as i32;
            let frac_x = moved_x - whole_x as f32;
            let frac_y = moved_y - whole_y as f32;
            places[index] = MemberPlace {
                tile_x: origin_x + whole_x - SHIFT_MARGIN as i32,
                tile_y: origin_y + whole_y - SHIFT_MARGIN as i32,
                offset_x: frac_x,
                offset_y: frac_y,
            };

            let moved_y_square = moved_y * moved_y;
            let moved_square = ffma(moved_x, moved_x, moved_y_square);
            let distance = fsqrt(moved_square);
            let lag_frames = entry.lag.abs() as f32;
            member_still[index] = u32::from(distance < 0.5 * lag_frames);
            write_unchecked(speeds, *speed_count, distance / lag_frames);
            *speed_count += 1;
        }
    });

    if conf_count > 0 {
        conf_sum / conf_count as f32
    } else {
        -1.0
    }
}

#[derive(Copy, Clone)]
struct Nearest {
    frame: u32,
    distance: i32,
}

#[inline(always)]
fn towards_centre(lags: &[i32; 5], live: &[u32; 5], member: u32) -> u32 {
    let lag = lags[member as usize];
    let lag_distance = lag.abs();
    let mut nearest = Nearest {
        frame: CENTRE,
        distance: 0,
    };

    unroll!(OTHER in 0..4 => {
        let other_lag = lags[OTHER as usize];
        let distance = other_lag.abs();
        let same_side = other_lag * lag > 0;
        let between = (distance < lag_distance) & (distance > nearest.distance);
        let is_live = live[OTHER as usize] != 0;
        if is_live & same_side & between {
            nearest = Nearest {
                frame: OTHER,
                distance,
            };
        }
    });

    nearest.frame
}

struct Neighbourhood<'a> {
    lags: &'a [i32; 5],
    live: &'a [u32; 5],
    still: &'a [u32; 4],
    neighbours: &'a [u32; 4],
    differences: &'a [f32; 4],
}

#[inline(always)]
fn merge_repeats(neighbourhood: &Neighbourhood, threshold: f32, groups: &mut [u32; 5]) -> u32 {
    let mut furthest = 0_u32;
    unroll!(FRAME in 0..5 => {
        let distance = neighbourhood.lags[FRAME as usize].unsigned_abs();
        if neighbourhood.live[FRAME as usize] != 0 {
            furthest = furthest.max(distance);
        }
    });

    let mut looks = 1_u32;
    if furthest == 0 {
        return looks;
    }

    let mut distance = 1_u32;
    loop {
        unroll!(MEMBER in 0..4 => {
            let index = MEMBER as usize;
            let at_distance = neighbourhood.lags[index].unsigned_abs() == distance;
            let is_live = neighbourhood.live[index] != 0;
            if is_live & at_distance {
                let allow_merge = (threshold > 0.0) || (neighbourhood.still[index] != 0);
                if allow_merge & (neighbourhood.differences[index] <= threshold) {
                    let neighbour = neighbourhood.neighbours[index];
                    groups[index] = read_unchecked(groups, neighbour);
                } else {
                    groups[index] = looks;
                    looks += 1;
                }
            }
        });

        distance += 1;

        if distance > furthest {
            break;
        }
    }

    looks
}

#[inline(always)]
fn has_group(group: u32, looks: u32) -> bool {
    group < looks
}

#[inline(always)]
fn group_variance(aligned: &[f32; 5], live: &[u32; 5], groups: &[u32; 5], looks: u32) -> f32 {
    let mut group_sums = [0.0_f32; STACK_FRAMES as usize];
    let mut group_sizes = [0.0_f32; STACK_FRAMES as usize];

    unroll!(FRAME in 0..5 => {
        if live[FRAME as usize] != 0 {
            let group = groups[FRAME as usize];
            let group_sum = read_unchecked(&group_sums, group);
            let group_size = read_unchecked(&group_sizes, group);
            write_unchecked(&mut group_sums, group, group_sum + aligned[FRAME as usize]);
            write_unchecked(&mut group_sizes, group, group_size + 1.0);
        }
    });

    let mut mean_total = 0.0_f32;
    unroll!(GROUP in 0..5 => {
        if has_group(GROUP, looks) {
            let mean = group_sums[GROUP as usize] / group_sizes[GROUP as usize];
            group_sums[GROUP as usize] = mean;
            mean_total += mean;
        }
    });

    let count = looks as f32;
    let average = mean_total / count;
    let mut spread = 0.0_f32;
    unroll!(GROUP in 0..5 => {
        if has_group(GROUP, looks) {
            let deviation = group_sums[GROUP as usize] - average;
            spread = ffma(deviation, deviation, spread);
        }
    });

    let degrees = fmax(count - 1.0, 1.0);
    let variance = spread / degrees;

    if looks >= 2 { variance } else { 0.0 }
}

#[inline(always)]
fn sum_subgroups(sums: &[f32; SUM_WORDS], slot: u32, planes: u32) -> f32 {
    let base = slot * MAX_SUBGROUPS;
    let mut total = 0.0_f32;
    let mut index = 0_u32;
    loop {
        total += read_unchecked(sums, base + index);
        index += 1;

        if index >= planes {
            break;
        }
    }

    total
}

#[inline(always)]
fn min_subgroups(sums: &[f32; SUM_WORDS], slot: u32, planes: u32) -> f32 {
    let base = slot * MAX_SUBGROUPS;
    let mut low = read_unchecked(sums, base);
    let mut index = 1_u32;
    if index < planes {
        loop {
            let value = read_unchecked(sums, base + index);
            low = fmin(low, value);
            index += 1;

            if index >= planes {
                break;
            }
        }
    }

    low
}

#[inline(always)]
fn max_subgroups(sums: &[f32; SUM_WORDS], slot: u32, planes: u32) -> f32 {
    let base = slot * MAX_SUBGROUPS;
    let mut high = read_unchecked(sums, base);
    let mut index = 1_u32;
    if index < planes {
        loop {
            let value = read_unchecked(sums, base + index);
            high = fmax(high, value);
            index += 1;

            if index >= planes {
                break;
            }
        }
    }

    high
}

#[inline(always)]
fn median_of(values: &mut [f32; 4], count: u32) -> f32 {
    unroll!(PASS in 0..4 => {
        if PASS < count {
            unroll!(INDEX in 1..4 => {
                if INDEX < count {
                    let lower = values[INDEX as usize - 1];
                    let upper = values[INDEX as usize];
                    if lower > upper {
                        values[INDEX as usize - 1] = upper;
                        values[INDEX as usize] = lower;
                    }
                }
            });
        }
    });

    let mut median = f32::from_bits(NAN_BITS);
    if count > 0 {
        let half = count >> 1;
        let odd = count & 1;
        let middle = read_unchecked(values, half);
        let below = read_unchecked(values, half + odd - 1);
        median = (middle + below) * 0.5;
    }

    median
}
