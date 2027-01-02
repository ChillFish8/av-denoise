use super::cells::cell_readings_len;
use super::constants::{CELL_UNITS, COEFF_WORDS, COLOUR_UNITS, MEMBER_WORDS, PREDICT_UNITS, STACK_MEMBERS};
use super::fit::{CHROMA_RANGE, CODE_RANGE};
use crate::collab::geometry::{CELL_SIZE, cell_map_len};
use crate::gpu::shader_index::{
    SCENE_CELL_COLOUR,
    SCENE_CELL_COLOUR_C2,
    SCENE_CELL_READINGS,
    SCENE_CELL_READINGS_C2,
    SCENE_MAP_EB_APPLY,
    SCENE_MAP_EB_BLOCKS,
    SCENE_MAP_PREDICT,
};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, Launch};
use crate::motion::pass::grid::PassGrid;
#[cfg(any(test, feature = "bench-api"))]
use crate::motion::pass::params::FINE;
use crate::motion::pass::ring::{RingLayout, lag_slice};
use crate::noise::colour::COLOUR_MEAN_FIELDS;
use crate::noise::{FrameGeometry, WORD_BYTES, temporal_stats_blocks};

/// The side of a cell reading's shift tile, the period of its phase shift.
const SHIFT_SIDE: u32 = 25;

/// [SHIFT_SIDE] as the shader divides by it.
const SHIFT_TILE: f32 = SHIFT_SIDE as f32;

/// The push constant words of a cell reading that precede its lag table.
const CELL_SHAPE_WORDS: usize = 8;

/// The push constant words of a cell reading, its shape then one lag table entry per member.
const CELL_PUSH_WORDS: usize = CELL_SHAPE_WORDS + (STACK_MEMBERS * MEMBER_WORDS) as usize;

const _: () = assert!(
    2 * (SHIFT_SIDE + CELL_SIZE - 1) == SCENE_CELL_READINGS.workgroup[0],
    "each scene_cell_readings thread computes one shift tap of one axis"
);
const _: () = assert!(
    CELL_PUSH_WORDS * WORD_BYTES as usize == SCENE_CELL_READINGS.push_bytes as usize,
    "the push words fill scene_cell_readings' push constants"
);

const _: () = assert!(
    SCENE_CELL_COLOUR.workgroup[0] == COLOUR_UNITS,
    "scene_cell_colour runs COLOUR_UNITS threads per workgroup"
);
const _: () = assert!(
    SCENE_MAP_PREDICT.workgroup[0] == PREDICT_UNITS,
    "scene_map_predict runs PREDICT_UNITS threads per workgroup"
);
const _: () = assert!(
    SCENE_CELL_READINGS.workgroup[0] == CELL_UNITS,
    "scene_cell_readings runs one thread per pixel of a cell"
);
const _: () = assert!(
    SCENE_CELL_READINGS_C2.workgroup[0] == CELL_UNITS
        && CELL_PUSH_WORDS * WORD_BYTES as usize == SCENE_CELL_READINGS_C2.push_bytes as usize,
    "scene_cell_readings_c2 matches scene_cell_readings workgroup and push layout"
);
const _: () = assert!(
    SCENE_CELL_COLOUR_C2.workgroup[0] == COLOUR_UNITS,
    "scene_cell_colour_c2 runs COLOUR_UNITS threads per workgroup"
);

/// Subsampling shifts and channel stride for reading a plane against a motion ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CellSampling {
    /// Horizontal subsampling shift from the motion field to this plane.
    pub shift_x: u32,
    /// Vertical subsampling shift from the motion field to this plane.
    pub shift_y: u32,
    /// Words between consecutive pixels in the plane buffer.
    pub channel_stride: u32,
    /// Word offset of the sampled channel within each pixel.
    pub channel_offset: u32,
}

#[cfg(any(test, feature = "bench-api"))]
impl CellSampling {
    /// Full-resolution single-channel sampling.
    pub(crate) const LUMA: Self = Self {
        shift_x: 0,
        shift_y: 0,
        channel_stride: 1,
        channel_offset: 0,
    };
}

/// One member of a cell stack, a frame at `lag` from the centre.
pub(crate) struct StackMember<'a> {
    /// The frame's lag from the centre.
    pub lag: i32,
    /// The frame's luma plane.
    pub plane: BufferRange<'a>,
}

/// The frames of one centre's cell stacks, each plane holding values between 0 and 1.
pub(crate) struct CellStack<'a> {
    /// The size of every frame of the stack.
    pub frame: FrameGeometry,
    /// The centre frame's luma plane.
    pub centre: BufferRange<'a>,
    /// At most four members, each at a lag the pass ring holds for the centre.
    pub members: &'a [StackMember<'a>],
}

/// The pass ring a cell reading takes each member's field, confidence and cut flag from.
pub(crate) struct PassRing<'a> {
    /// Each fine block's whole-pixel vector, two `i32` words per block.
    pub vectors: &'a GpuBuffer,
    /// Each fine block's sub-pixel offset, laid out as the vectors.
    pub offsets: &'a GpuBuffer,
    /// Each fine block's forward-backward confidence.
    pub confidence: &'a GpuBuffer,
    /// The pair stats of each centre slot and lag.
    pub stats: &'a GpuBuffer,
    /// Where each centre slot and lag sits in the ring's buffers.
    pub layout: &'a RingLayout,
}

/// Fails unless `members` fit a stack and each reads its own slice of a ring of `span` slices.
fn check_members(members: &[StackMember], span: u32) -> Result<(), GpuError> {
    let name = SCENE_CELL_READINGS.name;
    if members.len() > STACK_MEMBERS as usize {
        return Err(GpuError::LaunchMismatch {
            name,
            what: "or fewer stack members",
            expected: STACK_MEMBERS as usize,
            got: members.len(),
        });
    }

    let mut slices = Vec::with_capacity(members.len());
    for member in members {
        let lag = member.lag;
        let reason = if lag == 0 {
            Some("the centre is not a member")
        } else if lag.unsigned_abs() > span {
            Some("it is past the ring's span")
        } else {
            None
        };

        if let Some(reason) = reason {
            return Err(GpuError::StackLag { name, lag, reason });
        }

        let slice = lag_slice(lag, span);
        if slices.contains(&slice) {
            let reason = "it shares its ring slice with another member";
            return Err(GpuError::StackLag { name, lag, reason });
        }

        slices.push(slice);
    }

    Ok(())
}

/// The push constants of a cell reading, its shape then the lag table of `members`.
///
/// Each table entry holds the member's lag, the first words of its vectors and stats in the ring
/// from `centre_slot`, and 1 when the slot holds a member.
fn cell_push(
    layout: &RingLayout,
    centre_slot: u32,
    members: &[StackMember],
    frame: FrameGeometry,
    grid: &PassGrid,
    sampling: CellSampling,
) -> [u32; CELL_PUSH_WORDS] {
    let mut push = [0_u32; CELL_PUSH_WORDS];
    push[0] = frame.width;
    push[1] = frame.height;
    push[2] = grid.blocks_x;
    push[3] = grid.blocks_y;
    push[4] = sampling.shift_x;
    push[5] = sampling.shift_y;
    push[6] = sampling.channel_stride;
    push[7] = sampling.channel_offset;

    let word = WORD_BYTES as usize;
    for (index, member) in members.iter().enumerate() {
        let entry = CELL_SHAPE_WORDS + index * MEMBER_WORDS as usize;
        let vector_base = layout.vector_offset(centre_slot, member.lag) / word;
        let conf_base = layout.confidence_offset(centre_slot, member.lag) / word;
        let stats_base = layout.stats_offset(centre_slot, member.lag) / word;
        push[entry] = member.lag as u32;
        push[entry + 1] = vector_base as u32;
        push[entry + 2] = conf_base as u32;
        push[entry + 3] = stats_base as u32;
        push[entry + 4] = 1;
    }

    push
}

/// Validates that `range` covers `plane_bytes` and returns a sub-range trimmed to `plane_bytes`.
fn plane_view<'a>(
    name: &'static str,
    range: BufferRange<'a>,
    plane_bytes: u64,
) -> Result<BufferRange<'a>, GpuError> {
    if range.bytes < plane_bytes {
        return Err(GpuError::LaunchMismatch {
            name,
            what: "plane bytes",
            expected: plane_bytes as usize,
            got: range.bytes as usize,
        });
    }

    Ok(range.buffer.range(range.offset, plane_bytes))
}

/// Reads every cell of `stack` into `out`, [cell_readings_len] values.
///
/// Each member moves by the vectors and offsets of the ring's lag to it from `centre_slot`. A
/// member whose lag the pass flagged cut is left out. Unused member slots bind the client's dummy
/// buffer. A frame with no cells queues nothing.
#[cfg(any(test, feature = "bench-api"))]
pub(crate) fn run_scene_cells(
    client: &GpuClient,
    ring: &PassRing,
    centre_slot: u32,
    stack: &CellStack,
    out: &GpuBuffer,
) -> Result<(), GpuError> {
    let grid = PassGrid::for_level(stack.frame.width, stack.frame.height, &FINE);
    run_scene_cells_sampled(client, ring, centre_slot, stack, &grid, CellSampling::LUMA, out)
}

/// Reads every cell of `stack` into `out` using `sampling` against `vector_grid`'s motion ring.
pub(crate) fn run_scene_cells_sampled(
    client: &GpuClient,
    ring: &PassRing,
    centre_slot: u32,
    stack: &CellStack,
    vector_grid: &PassGrid,
    sampling: CellSampling,
    out: &GpuBuffer,
) -> Result<(), GpuError> {
    let members = stack.members;
    let layout = ring.layout;
    let span = layout.span();
    check_members(members, span)?;

    let frame = stack.frame;
    let cells_x = frame.width.div_ceil(CELL_SIZE);
    let cells_y = frame.height.div_ceil(CELL_SIZE);
    if cells_x * cells_y == 0 {
        return Ok(());
    }

    let push = cell_push(layout, centre_slot, members, frame, vector_grid, sampling);
    let spec = [SHIFT_TILE.to_bits()];

    let plane_pixels = u64::from(frame.width) * u64::from(frame.height);
    let plane_bytes = plane_pixels * u64::from(sampling.channel_stride) * WORD_BYTES;
    let kernel_name = SCENE_CELL_READINGS.name;
    let centre = plane_view(kernel_name, stack.centre, plane_bytes)?;
    let dummy = client.dummy_buffer().whole();
    let member_planes: Vec<BufferRange> = (0..STACK_MEMBERS as usize)
        .map(|index| match members.get(index) {
            Some(member) => plane_view(kernel_name, member.plane, plane_bytes),
            None => Ok(dummy),
        })
        .collect::<Result<Vec<_>, _>>()?;

    let vector_bytes = layout.vector_bytes();
    let conf_bytes = layout.confidence_bytes();
    let stats_bytes = layout.stats_bytes();
    let out_words = cell_readings_len(frame.width, frame.height) as u64;
    let out_bytes = out_words * WORD_BYTES;
    let bindings = [
        centre,
        member_planes[0],
        member_planes[1],
        member_planes[2],
        member_planes[3],
        ring.vectors.range(0, vector_bytes),
        ring.offsets.range(0, vector_bytes),
        ring.stats.range(0, stats_bytes),
        out.range(0, out_bytes),
        ring.confidence.range(0, conf_bytes),
    ];
    let launch = Launch {
        kernel: &SCENE_CELL_READINGS,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [cells_x, cells_y, 1],
    };
    client.dispatch(&launch)
}

/// Fused dual-channel variant of [run_scene_cells_sampled] for interleaved 2-channel chroma
/// (`Cb`, `Cr`), reading motion fields and interleaved pixels once and writing both `out_cb` and
/// `out_cr` in a single dispatch.
#[expect(
    clippy::too_many_arguments,
    reason = "binds client, pass ring, centre slot, stack, grid, sampling, and both outputs"
)]
pub(crate) fn run_scene_cells_sampled_c2(
    client: &GpuClient,
    ring: &PassRing,
    centre_slot: u32,
    stack: &CellStack,
    vector_grid: &PassGrid,
    sampling: CellSampling,
    out_cb: &GpuBuffer,
    out_cr: &GpuBuffer,
) -> Result<(), GpuError> {
    debug_assert_eq!(sampling.channel_stride, 2);
    debug_assert_eq!(sampling.channel_offset, 0);

    let members = stack.members;
    let layout = ring.layout;
    let span = layout.span();
    check_members(members, span)?;

    let frame = stack.frame;
    let cells_x = frame.width.div_ceil(CELL_SIZE);
    let cells_y = frame.height.div_ceil(CELL_SIZE);
    if cells_x * cells_y == 0 {
        return Ok(());
    }

    let push = cell_push(layout, centre_slot, members, frame, vector_grid, sampling);
    let spec = [SHIFT_TILE.to_bits()];

    let plane_pixels = u64::from(frame.width) * u64::from(frame.height);
    let plane_bytes = plane_pixels * 2 * WORD_BYTES;
    let kernel_name = SCENE_CELL_READINGS_C2.name;
    let centre = plane_view(kernel_name, stack.centre, plane_bytes)?;
    let dummy = client.dummy_buffer().whole();
    let member_planes: Vec<BufferRange> = (0..STACK_MEMBERS as usize)
        .map(|index| match members.get(index) {
            Some(member) => plane_view(kernel_name, member.plane, plane_bytes),
            None => Ok(dummy),
        })
        .collect::<Result<Vec<_>, _>>()?;

    let vector_bytes = layout.vector_bytes();
    let conf_bytes = layout.confidence_bytes();
    let stats_bytes = layout.stats_bytes();
    let out_words = cell_readings_len(frame.width, frame.height) as u64;
    let out_bytes = out_words * WORD_BYTES;
    let bindings = [
        centre,
        member_planes[0],
        member_planes[1],
        member_planes[2],
        member_planes[3],
        ring.vectors.range(0, vector_bytes),
        ring.offsets.range(0, vector_bytes),
        ring.stats.range(0, stats_bytes),
        out_cb.range(0, out_bytes),
        out_cr.range(0, out_bytes),
        ring.confidence.range(0, conf_bytes),
    ];
    let launch = Launch {
        kernel: &SCENE_CELL_READINGS_C2,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [cells_x, cells_y, 1],
    };
    client.dispatch(&launch)
}

/// Writes the Cb and Cr of every cell in `readings` from `means`, the luma grid's block means of the
/// same frame.
///
/// A frame with no cells queues nothing.
#[cfg(any(test, feature = "bench-api"))]
pub fn run_cell_colour(
    client: &GpuClient,
    means: &GpuBuffer,
    readings: &GpuBuffer,
    frame: FrameGeometry,
) -> Result<(), GpuError> {
    run_cell_colour_with_luma(client, means, readings, frame, false)
}

/// Writes the Cb and Cr (and optionally luma) of every cell in `readings` from `means`.
pub(crate) fn run_cell_colour_with_luma(
    client: &GpuClient,
    means: &GpuBuffer,
    readings: &GpuBuffer,
    frame: FrameGeometry,
    write_luma: bool,
) -> Result<(), GpuError> {
    let cells_x = frame.width.div_ceil(CELL_SIZE);
    let cells_y = frame.height.div_ceil(CELL_SIZE);
    let cells = cells_x * cells_y;
    if cells == 0 {
        return Ok(());
    }

    let (blocks_x, blocks_y) = temporal_stats_blocks(frame.width, frame.height);
    let means_words = blocks_x * blocks_y * COLOUR_MEAN_FIELDS;
    let means_bytes = u64::from(means_words) * WORD_BYTES;
    let readings_words = cell_readings_len(frame.width, frame.height) as u64;
    let readings_bytes = readings_words * WORD_BYTES;

    let push = [cells_x, cells_y, blocks_x, u32::from(write_luma)];
    let bindings = [means.range(0, means_bytes), readings.range(0, readings_bytes)];
    let launch = Launch {
        kernel: &SCENE_CELL_COLOUR,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [cells.div_ceil(COLOUR_UNITS), 1, 1],
    };
    client.dispatch(&launch)
}

/// Fused dual-channel variant of [run_cell_colour_with_luma] that reads `means` once and writes
/// both `readings_cb` and `readings_cr` in a single dispatch.
pub(crate) fn run_cell_colour_with_luma_c2(
    client: &GpuClient,
    means: &GpuBuffer,
    readings_cb: &GpuBuffer,
    readings_cr: &GpuBuffer,
    frame: FrameGeometry,
    write_luma: bool,
) -> Result<(), GpuError> {
    let cells_x = frame.width.div_ceil(CELL_SIZE);
    let cells_y = frame.height.div_ceil(CELL_SIZE);
    let cells = cells_x * cells_y;
    if cells == 0 {
        return Ok(());
    }

    let (blocks_x, blocks_y) = temporal_stats_blocks(frame.width, frame.height);
    let means_words = blocks_x * blocks_y * COLOUR_MEAN_FIELDS;
    let means_bytes = u64::from(means_words) * WORD_BYTES;
    let readings_words = cell_readings_len(frame.width, frame.height) as u64;
    let readings_bytes = readings_words * WORD_BYTES;

    let push = [cells_x, cells_y, blocks_x, u32::from(write_luma)];
    let bindings = [
        means.range(0, means_bytes),
        readings_cb.range(0, readings_bytes),
        readings_cr.range(0, readings_bytes),
    ];
    let launch = Launch {
        kernel: &SCENE_CELL_COLOUR_C2,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [cells.div_ceil(COLOUR_UNITS), 1, 1],
    };
    client.dispatch(&launch)
}

/// Predicts the map of a frame from its cell `readings` into `map`.
///
/// `coefficients` holds [coefficient_words](crate::noise::scene::map::coefficient_words) of the
/// fit. Each cell gets its predicted level as a standard deviation in 8-bit codes. A frame with no
/// cells queues nothing.
#[cfg(any(test, feature = "bench-api"))]
pub fn run_map_predict(
    client: &GpuClient,
    readings: &GpuBuffer,
    coefficients: &GpuBuffer,
    map: &GpuBuffer,
    frame: FrameGeometry,
) -> Result<(), GpuError> {
    run_map_predict_at(client, readings, coefficients, map, 0, frame)
}

/// Predicts the map of a frame from its cell `readings` into `map` starting at `map_offset`.
pub(crate) fn run_map_predict_at(
    client: &GpuClient,
    readings: &GpuBuffer,
    coefficients: &GpuBuffer,
    map: &GpuBuffer,
    map_offset: u32,
    frame: FrameGeometry,
) -> Result<(), GpuError> {
    let cells = cell_map_len(frame.width, frame.height) as u32;
    if cells == 0 {
        return Ok(());
    }

    let readings_words = cell_readings_len(frame.width, frame.height) as u64;
    let readings_bytes = readings_words * WORD_BYTES;
    let coefficients_bytes = u64::from(COEFF_WORDS) * WORD_BYTES;
    let map_words = u64::from(map_offset) + u64::from(cells);
    let map_bytes = map_words * WORD_BYTES;

    let spec = [CHROMA_RANGE.to_bits(), CODE_RANGE.to_bits()];
    let push = [cells, map_offset];
    let bindings = [
        readings.range(0, readings_bytes),
        coefficients.range(0, coefficients_bytes),
        map.range(0, map_bytes),
    ];
    let launch = Launch {
        kernel: &SCENE_MAP_PREDICT,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [cells.div_ceil(PREDICT_UNITS), 1, 1],
    };
    client.dispatch(&launch)
}

/// Number of `f32` words needed in the `32x32` super-block scratch buffer for [run_map_eb_refine].
pub(crate) fn eb_blocks_len(width: u32, height: u32) -> usize {
    let cells_x = width.div_ceil(CELL_SIZE);
    let cells_y = height.div_ceil(CELL_SIZE);
    let sb_x = cells_x.div_ceil(4);
    let sb_y = cells_y.div_ceil(4);

    (sb_x as usize * sb_y as usize * 2).max(2)
}

/// Applies downward-safe `32x32` Empirical-Bayes local refinement in-place to `map` starting at
/// `map_offset`.
#[expect(
    clippy::too_many_arguments,
    reason = "dispatches both Empirical-Bayes super-block reduction and bilinear apply passes"
)]
pub(crate) fn run_map_eb_refine(
    client: &GpuClient,
    readings: &GpuBuffer,
    scratch: &GpuBuffer,
    map: &GpuBuffer,
    map_offset: u32,
    frame: FrameGeometry,
    alpha_spatial: f32,
    limits: (f32, f32),
) -> Result<(), GpuError> {
    let cells_x = frame.width.div_ceil(CELL_SIZE);
    let cells_y = frame.height.div_ceil(CELL_SIZE);
    let cells = cells_x * cells_y;
    if cells == 0 {
        return Ok(());
    }

    let sb_x = cells_x.div_ceil(4);
    let sb_y = cells_y.div_ceil(4);
    let readings_bytes = cell_readings_len(frame.width, frame.height) as u64 * WORD_BYTES;
    let scratch_bytes = eb_blocks_len(frame.width, frame.height) as u64 * WORD_BYTES;
    let map_bytes = (u64::from(map_offset) + u64::from(cells)) * WORD_BYTES;

    let alpha_sq = alpha_spatial * alpha_spatial;
    let blocks_push = [
        cells_x,
        cells_y,
        sb_x,
        alpha_sq.to_bits(),
        limits.0.to_bits(),
        limits.1.to_bits(),
    ];
    let blocks_bindings = [readings.range(0, readings_bytes), scratch.range(0, scratch_bytes)];
    let blocks_launch = Launch {
        kernel: &SCENE_MAP_EB_BLOCKS,
        spec: &[],
        push: bytemuck::cast_slice(&blocks_push),
        bindings: &blocks_bindings,
        groups: [sb_x, sb_y, 1],
    };
    client.dispatch(&blocks_launch)?;

    let apply_push = [cells_x, cells_y, sb_x, sb_y, map_offset];
    let apply_bindings = [scratch.range(0, scratch_bytes), map.range(0, map_bytes)];
    let apply_launch = Launch {
        kernel: &SCENE_MAP_EB_APPLY,
        spec: &[],
        push: bytemuck::cast_slice(&apply_push),
        bindings: &apply_bindings,
        groups: [cells.div_ceil(64), 1, 1],
    };
    client.dispatch(&apply_launch)
}
