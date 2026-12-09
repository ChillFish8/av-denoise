use super::cells::cell_readings_len;
use super::fit::{CHROMA_RANGE, LUMA_KNOTS};
use super::kernels::{CELL_UNITS, COEFF_WORDS, COLOUR_UNITS, MEMBER_WORDS, PREDICT_UNITS, STACK_MEMBERS};
use crate::collab::geometry::{CELL_SIZE, cell_map_len};
use crate::engine::ChromaLayout;
use crate::gpu::shader_index::{SCENE_CELL_COLOUR, SCENE_CELL_READINGS, SCENE_MAP_PREDICT};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, Launch};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::FINE;
use crate::motion::pass::ring::{RingLayout, lag_slice};
use crate::noise::colour::COLOUR_MEAN_FIELDS;
use crate::noise::gpu::FrameGeometry;
use crate::noise::temporal_stats_blocks;

/// The bytes of one `f32` word.
const WORD_BYTES: u64 = size_of::<f32>() as u64;

/// The distance between the last two luma knots.
const TOP_SPAN: f32 = (LUMA_KNOTS[4] - LUMA_KNOTS[3]) as f32;

/// The side of a cell reading's shift tile, the period of its phase shift.
const SHIFT_SIDE: u32 = 25;

/// [SHIFT_SIDE] as the shader divides by it.
const SHIFT_TILE: f32 = SHIFT_SIDE as f32;

/// The side of a cell reading's box mean.
const BOX_SIDE: u32 = 3;

/// The taps of a cell reading's box mean.
const BOX_TAPS: f32 = (BOX_SIDE * BOX_SIDE) as f32;

/// The push constant words of a cell reading that precede its lag table.
const CELL_SHAPE_WORDS: usize = 6;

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

/// One member of a cell stack, a frame at `lag` from the centre.
pub(crate) struct GpuStackMember<'a> {
    /// The frame's lag from the centre.
    pub lag: i32,
    /// The frame's luma plane.
    pub plane: &'a GpuBuffer,
}

/// The interleaved Cb and Cr planes of the centre frame.
pub(crate) struct GpuCentreChroma<'a> {
    /// The Cb and Cr samples, interleaved pixel by pixel.
    pub plane: &'a GpuBuffer,
    /// The subsampling of the chroma planes.
    pub layout: ChromaLayout,
}

/// The frames of one centre's cell stacks, each plane holding values between 0 and 1.
pub(crate) struct GpuCellStack<'a> {
    /// The size of every frame of the stack.
    pub frame: FrameGeometry,
    /// The centre frame's luma plane.
    pub centre: &'a GpuBuffer,
    /// At most four members, each at a lag the pass ring holds for the centre.
    pub members: &'a [GpuStackMember<'a>],
    /// The centre frame's chroma, or none for a luma reading.
    pub chroma: Option<GpuCentreChroma<'a>>,
}

/// The pass ring a cell reading takes each member's field and cut flag from.
pub(crate) struct GpuPassRing<'a> {
    /// Each fine block's whole-pixel vector, two `i32` words per block.
    pub vectors: &'a GpuBuffer,
    /// Each fine block's sub-pixel offset, laid out as the vectors.
    pub offsets: &'a GpuBuffer,
    /// The pair stats of each centre slot and lag.
    pub stats: &'a GpuBuffer,
    /// Where each centre slot and lag sits in the ring's buffers.
    pub layout: &'a RingLayout,
}

/// The chroma binding of a cell reading, the dummy buffer when the stack has no chroma.
struct ChromaBinding<'a> {
    /// The bound chroma samples.
    range: BufferRange<'a>,
    /// The chroma plane's width in pixels.
    width: u32,
    /// The chroma plane's height in pixels.
    height: u32,
    /// The horizontal subsampling, as a right shift.
    shift_x: u32,
    /// The vertical subsampling, as a right shift.
    shift_y: u32,
    /// Whether the stack has chroma.
    present: bool,
}

impl<'a> ChromaBinding<'a> {
    fn new(client: &'a GpuClient, stack: &GpuCellStack<'a>) -> Self {
        let width = stack.frame.width;
        let height = stack.frame.height;
        let chroma = stack.chroma.as_ref();
        let dims = chroma.and_then(|chroma| chroma.layout.chroma_dims(width, height));
        let (Some(chroma), Some((chroma_width, chroma_height))) = (chroma, dims) else {
            let dummy = client.dummy_buffer();

            return Self {
                range: dummy.whole(),
                width,
                height,
                shift_x: 0,
                shift_y: 0,
                present: false,
            };
        };

        let subsampling = chroma.layout.subsampling();
        let samples = u64::from(chroma_width) * u64::from(chroma_height) * 2;
        let bytes = samples * WORD_BYTES;

        Self {
            range: chroma.plane.range(0, bytes),
            width: chroma_width,
            height: chroma_height,
            shift_x: subsampling.shift_x,
            shift_y: subsampling.shift_y,
            present: true,
        }
    }
}

/// Fails unless `members` fit a stack and each reads its own slice of a ring of `span` slices.
fn check_members(members: &[GpuStackMember], span: u32) -> Result<(), GpuError> {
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
    members: &[GpuStackMember],
    grid: &PassGrid,
    chroma: &ChromaBinding,
) -> [u32; CELL_PUSH_WORDS] {
    let mut push = [0_u32; CELL_PUSH_WORDS];
    push[0] = grid.width;
    push[1] = grid.height;
    push[2] = grid.blocks_x;
    push[3] = grid.blocks_y;
    push[4] = chroma.width;
    push[5] = chroma.height;

    let word = size_of::<u32>();
    for (index, member) in members.iter().enumerate() {
        let entry = CELL_SHAPE_WORDS + index * MEMBER_WORDS as usize;
        let vector_base = layout.vector_offset(centre_slot, member.lag) / word;
        let stats_base = layout.stats_offset(centre_slot, member.lag) / word;
        push[entry] = member.lag as u32;
        push[entry + 1] = vector_base as u32;
        push[entry + 2] = stats_base as u32;
        push[entry + 3] = 1;
    }

    push
}

/// Reads every cell of `stack` into `out`, [cell_readings_len] values.
///
/// Each member moves by the vectors and offsets of the ring's lag to it from `centre_slot`. A
/// member whose lag the pass flagged cut is left out. Unused member slots and a missing chroma
/// plane bind the client's dummy buffer. A frame with no cells queues nothing.
pub(crate) fn run_scene_cells(
    client: &GpuClient,
    ring: &GpuPassRing,
    centre_slot: u32,
    stack: &GpuCellStack,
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

    let grid = PassGrid::for_level(frame.width, frame.height, &FINE);
    let chroma = ChromaBinding::new(client, stack);
    let push = cell_push(layout, centre_slot, members, &grid, &chroma);
    let spec = [
        u32::from(chroma.present),
        chroma.shift_x,
        chroma.shift_y,
        SHIFT_TILE.to_bits(),
        BOX_TAPS.to_bits(),
    ];

    let plane_pixels = u64::from(frame.width) * u64::from(frame.height);
    let plane_bytes = plane_pixels * WORD_BYTES;
    let dummy = client.dummy_buffer().whole();
    let member_planes: Vec<BufferRange> = (0..STACK_MEMBERS as usize)
        .map(|index| match members.get(index) {
            Some(member) => member.plane.range(0, plane_bytes),
            None => dummy,
        })
        .collect();

    let vector_bytes = layout.vector_bytes();
    let stats_bytes = layout.stats_bytes();
    let out_words = cell_readings_len(frame.width, frame.height) as u64;
    let out_bytes = out_words * WORD_BYTES;
    let bindings = [
        stack.centre.range(0, plane_bytes),
        member_planes[0],
        member_planes[1],
        member_planes[2],
        member_planes[3],
        ring.vectors.range(0, vector_bytes),
        ring.offsets.range(0, vector_bytes),
        ring.stats.range(0, stats_bytes),
        out.range(0, out_bytes),
        chroma.range,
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

/// Writes the Cb and Cr of every cell in `readings` from `means`, the luma grid's block means of the
/// same frame.
///
/// A frame with no cells queues nothing.
pub fn run_cell_colour(
    client: &GpuClient,
    means: &GpuBuffer,
    readings: &GpuBuffer,
    frame: FrameGeometry,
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

    let push = [cells_x, cells_y, blocks_x];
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

/// Predicts the map of a frame from its cell `readings` into `map`.
///
/// `coefficients` holds [coefficient_words](crate::noise::scene::map::coefficient_words) of the
/// fit. Each cell gets its predicted level as a standard deviation in 8-bit codes. A frame with no
/// cells queues nothing.
pub fn run_map_predict(
    client: &GpuClient,
    readings: &GpuBuffer,
    coefficients: &GpuBuffer,
    map: &GpuBuffer,
    frame: FrameGeometry,
) -> Result<(), GpuError> {
    let cells = cell_map_len(frame.width, frame.height) as u32;
    if cells == 0 {
        return Ok(());
    }

    let readings_words = cell_readings_len(frame.width, frame.height) as u64;
    let readings_bytes = readings_words * WORD_BYTES;
    let coefficients_bytes = u64::from(COEFF_WORDS) * WORD_BYTES;
    let map_bytes = u64::from(cells) * WORD_BYTES;

    let spec = [CHROMA_RANGE.to_bits(), TOP_SPAN.to_bits()];
    let push = [cells];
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
