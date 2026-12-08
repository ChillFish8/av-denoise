use anyhow::ensure;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::kernels::{
    CELL_UNITS,
    COLOUR_UNITS,
    MEMBER_WORDS,
    STACK_MEMBERS,
    scene_cell_colour,
    scene_cell_readings,
};
use crate::collab::geometry::{CELL_SIZE, cell_map_len};
use crate::engine::ChromaLayout;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::FINE;
use crate::motion::pass::ring::{PassRing, lag_slice};
use crate::nlmeans::mirror::MirroredBuffer;
use crate::noise::colour::COLOUR_MEAN_FIELDS;
use crate::noise::temporal_stats_blocks;

/// The values of one cell reading, in 8-bit codes or codes squared.
///
/// A reading holds [FIELDS](crate::noise::scene::cells::cell_fields::FIELDS) values, one per field
/// index below.
pub(crate) mod cell_fields {
    /// The grain level, the per-pixel temporal variance of the merged stack averaged over the cell.
    ///
    /// It is NaN when the cell has fewer than 2 looks.
    pub const LEVEL: u32 = 0;
    /// The mean squared gradient of the temporal mean.
    pub const GRADIENT: u32 = 1;
    /// The mean squared high-pass of the temporal mean, the mean less its 3x3 box blur.
    pub const DETAIL: u32 = 2;
    /// The median member speed, in pixels per frame.
    pub const MOTION: u32 = 3;
    /// Half the mean squared difference of members 1 frame apart.
    pub const LAG1: u32 = 4;
    /// Half the mean squared difference of members 2 frames apart.
    pub const LAG2: u32 = 5;
    /// The mean of the temporal mean.
    pub const LUMA: u32 = 6;
    pub const LUMA_MIN: u32 = 7;
    pub const LUMA_MAX: u32 = 8;
    /// The centre frame's mean Cb over the cell, 128 without chroma.
    pub const CB: u32 = 9;
    /// The centre frame's mean Cr over the cell, 128 without chroma.
    pub const CR: u32 = 10;
    /// The independent members of the stack, the centre included.
    pub const LOOKS: u32 = 11;
    pub const FIELDS: u32 = 12;
}

/// The lowest 8-bit TV code a cell may touch and still join the fit.
const CLIP_LOW_CODE: f64 = 17.0;

/// The highest 8-bit TV code a cell may touch and still join the fit.
const CLIP_HIGH_CODE: f64 = 234.0;

/// The 8-bit TV black level.
const TV_BLACK: f64 = 16.0;

/// The 8-bit TV luma span, from black to white.
const TV_SPAN: f64 = 219.0;

/// The largest 8-bit code, the scale cell readings use.
const CODE_MAX: f64 = 255.0;

/// The clip limits of a `bit_depth`-bit video, in the 8-bit codes cell readings use.
///
/// They are 17 and 234 in 8-bit TV range, the same levels in TV range at other depths, and those
/// levels mapped from TV to full range for full-range video.
pub(crate) fn clip_limits(bit_depth: u32, full_range: bool) -> (f32, f32) {
    let low = clip_level(CLIP_LOW_CODE, bit_depth, full_range);
    let high = clip_level(CLIP_HIGH_CODE, bit_depth, full_range);

    (low as f32, high as f32)
}

fn clip_level(code: f64, bit_depth: u32, full_range: bool) -> f64 {
    if full_range {
        return (code - TV_BLACK) * CODE_MAX / TV_SPAN;
    }

    let depth_scale = 2f64.powi(bit_depth as i32 - 8);
    let depth_max = 2f64.powi(bit_depth as i32) - 1.0;

    code * depth_scale * CODE_MAX / depth_max
}

/// The lags of a cell stack, the four held lags nearest the centre in ascending order.
///
/// A lag nearer the centre wins, and the earlier of two lags as near.
pub(crate) fn stack_lags(held: &[i32]) -> Vec<i32> {
    let mut nearest = held.to_vec();
    nearest.sort_by_key(|lag| (lag.unsigned_abs(), *lag));
    nearest.truncate(STACK_MEMBERS as usize);
    nearest.sort_unstable();

    nearest
}

/// Values in the cell readings of a `width` by `height` frame, cells in row order.
///
/// Each cell holds [FIELDS](crate::noise::scene::cells::cell_fields::FIELDS) values.
pub(crate) fn cell_readings_len(width: u32, height: u32) -> usize {
    cell_map_len(width, height) * cell_fields::FIELDS as usize
}

/// One member of a cell stack, a frame at `lag` from the centre.
pub(crate) struct StackMember<'a> {
    pub lag: i32,
    /// The frame's luma plane.
    pub plane: &'a Handle,
}

/// The interleaved Cb and Cr planes of the centre frame.
pub(crate) struct CentreChroma<'a> {
    pub plane: &'a Handle,
    pub layout: ChromaLayout,
}

/// The frames of one centre's cell stacks, each plane holding values between 0 and 1.
pub(crate) struct CellStack<'a> {
    pub width: u32,
    pub height: u32,
    /// The centre frame's luma plane.
    pub centre: &'a Handle,
    /// At most four members, each at a lag the pass ring holds for the centre.
    pub members: &'a [StackMember<'a>],
    pub chroma: Option<CentreChroma<'a>>,
}

/// The chroma bindings of a launch, the centre's own plane when the stack has no chroma.
struct ChromaBinding {
    plane: Handle,
    width: u32,
    height: u32,
    shift_x: u32,
    shift_y: u32,
    present: bool,
}

impl ChromaBinding {
    fn new(stack: &CellStack) -> Self {
        let chroma = stack.chroma.as_ref();
        let dims = chroma.and_then(|chroma| chroma.layout.chroma_dims(stack.width, stack.height));
        let (Some(chroma), Some((width, height))) = (chroma, dims) else {
            return Self {
                plane: stack.centre.clone(),
                width: stack.width,
                height: stack.height,
                shift_x: 0,
                shift_y: 0,
                present: false,
            };
        };

        let subsampling = chroma.layout.subsampling();

        Self {
            plane: chroma.plane.clone(),
            width,
            height,
            shift_x: subsampling.shift_x,
            shift_y: subsampling.shift_y,
            present: true,
        }
    }

    /// Values in the bound plane.
    fn len(&self) -> usize {
        let channels = if self.present { 2 } else { 1 };

        (self.width * self.height) as usize * channels
    }
}

/// The lag table of a stack, one entry per member slot with the unused slots not live.
fn member_table(ring: &PassRing, centre_slot: u32, members: &[StackMember]) -> Vec<u32> {
    let word = size_of::<u32>();
    let mut table = vec![0u32; (STACK_MEMBERS * MEMBER_WORDS) as usize];
    for (index, member) in members.iter().enumerate() {
        let entry = index * MEMBER_WORDS as usize;
        let vector_base = ring.vector_offset(centre_slot, member.lag) / word;
        let stats_base = ring.stats_offset(centre_slot, member.lag) / word;
        table[entry] = member.lag as u32;
        table[entry + 1] = vector_base as u32;
        table[entry + 2] = stats_base as u32;
        table[entry + 3] = 1;
    }

    table
}

/// The lag table of each pass ring slot, kept on the device between launches.
///
/// A slot's table uploads only when its members' lags change.
pub(crate) struct MemberTables {
    tables: Vec<Option<MirroredBuffer>>,
}

impl MemberTables {
    /// Tables for a ring of `slots` centre slots.
    pub(crate) fn new(slots: u32) -> Self {
        let tables = (0..slots).map(|_| None).collect();
        Self { tables }
    }

    /// The device table of `members` around `centre_slot`.
    fn table(
        &mut self,
        client: &Client,
        ring: &PassRing,
        centre_slot: u32,
        members: &[StackMember],
    ) -> Handle {
        let words = member_table(ring, centre_slot, members);
        let bytes = u32::as_bytes(&words);
        let entry = &mut self.tables[centre_slot as usize];

        match entry {
            Some(table) => table.update(client, bytes),
            None => {
                let table = MirroredBuffer::new(client, bytes);
                *entry = Some(table);
            },
        }

        let table = entry.as_ref().expect("the slot's table was just written");
        table.handle().clone()
    }
}

/// Checks that `members` fit a stack and that each reads its own slice of a ring of `span` slices.
fn check_members(members: &[StackMember], span: u32) -> Result<(), anyhow::Error> {
    ensure!(
        members.len() <= STACK_MEMBERS as usize,
        "a cell stack holds at most {STACK_MEMBERS} members, not {}",
        members.len()
    );

    let mut slices = Vec::with_capacity(members.len());
    for member in members {
        let lag = member.lag;
        ensure!(lag != 0, "a cell stack member cannot be the centre");
        ensure!(
            lag.unsigned_abs() <= span,
            "lag {lag} is outside the ring's {span} frame span"
        );

        let slice = lag_slice(lag, span);
        ensure!(
            !slices.contains(&slice),
            "lag {lag} shares its ring slice with another member"
        );
        slices.push(slice);
    }

    Ok(())
}

/// Reads every cell of `stack` into `out`, [cell_readings_len] values.
///
/// Each member moves by the vectors and offsets of the ring's lag to it from `centre_slot`. A
/// member whose lag the pass flagged cut is left out. `tables` keeps the lag table of each slot.
pub(crate) fn run_scene_cells(
    client: &Client,
    ring: &PassRing,
    centre_slot: u32,
    stack: &CellStack,
    tables: &mut MemberTables,
    out: &Handle,
) -> Result<(), anyhow::Error> {
    let members = stack.members;
    let span = ring.layout().span();
    check_members(members, span)?;

    let width = stack.width;
    let height = stack.height;
    let grid = PassGrid::for_level(width, height, &FINE);
    let table_handle = tables.table(client, ring, centre_slot, members);
    let table_len = (STACK_MEMBERS * MEMBER_WORDS) as usize;
    let chroma = ChromaBinding::new(stack);

    let planes: Vec<Handle> = (0..STACK_MEMBERS as usize)
        .map(|index| match members.get(index) {
            Some(member) => member.plane.clone(),
            None => stack.centre.clone(),
        })
        .collect();

    let word = size_of::<u32>() as u64;
    let layout = ring.layout();
    let vector_len = (layout.vector_bytes() / word) as usize;
    let stats_len = (layout.stats_bytes() / word) as usize;
    let plane_len = (width * height) as usize;
    let out_len = cell_readings_len(width, height);
    let cells_x = width.div_ceil(CELL_SIZE);
    let cells_y = height.div_ceil(CELL_SIZE);
    let cube_count = CubeCount::new_2d(cells_x, cells_y);
    let dim = CubeDim::new_1d(CELL_UNITS);

    unsafe {
        let centre_arg = BufferArg::from_raw_parts(stack.centre.clone(), plane_len);
        let member_0 = BufferArg::from_raw_parts(planes[0].clone(), plane_len);
        let member_1 = BufferArg::from_raw_parts(planes[1].clone(), plane_len);
        let member_2 = BufferArg::from_raw_parts(planes[2].clone(), plane_len);
        let member_3 = BufferArg::from_raw_parts(planes[3].clone(), plane_len);
        let chroma_arg = BufferArg::from_raw_parts(chroma.plane.clone(), chroma.len());
        let vectors_arg = BufferArg::from_raw_parts(ring.vectors.clone(), vector_len);
        let offsets_arg = BufferArg::from_raw_parts(ring.offsets.clone(), vector_len);
        let stats_arg = BufferArg::from_raw_parts(ring.stats.clone(), stats_len);
        let table_arg = BufferArg::from_raw_parts(table_handle, table_len);
        let out_arg = BufferArg::from_raw_parts(out.clone(), out_len);

        scene_cell_readings::launch_unchecked(
            client,
            cube_count,
            dim,
            centre_arg,
            member_0,
            member_1,
            member_2,
            member_3,
            chroma_arg,
            vectors_arg,
            offsets_arg,
            stats_arg,
            table_arg,
            out_arg,
            width,
            height,
            grid.blocks_x,
            grid.blocks_y,
            chroma.width,
            chroma.height,
            chroma.shift_x,
            chroma.shift_y,
            chroma.present,
        );
    }

    Ok(())
}

/// Writes the Cb and Cr of every cell in `readings` from `means`, the luma grid's block means of the
/// same `width` by `height` frame.
pub(crate) fn run_cell_colour(client: &Client, means: &Handle, readings: &Handle, width: u32, height: u32) {
    let cells_x = width.div_ceil(CELL_SIZE);
    let cells_y = height.div_ceil(CELL_SIZE);
    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
    let means_len = (blocks_x * blocks_y * COLOUR_MEAN_FIELDS) as usize;
    let readings_len = cell_readings_len(width, height);
    let cubes = (cells_x * cells_y).div_ceil(COLOUR_UNITS);

    unsafe {
        let means_arg = BufferArg::from_raw_parts(means.clone(), means_len);
        let readings_arg = BufferArg::from_raw_parts(readings.clone(), readings_len);

        scene_cell_colour::launch_unchecked(
            client,
            CubeCount::new_1d(cubes),
            CubeDim::new_1d(COLOUR_UNITS),
            means_arg,
            readings_arg,
            cells_x,
            cells_y,
            blocks_x,
        );
    }
}
