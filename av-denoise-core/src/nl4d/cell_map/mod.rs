pub(crate) mod fields;
mod kernels;

#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
mod tests;

use cubecl::prelude::*;
use cubecl::server::Handle;

use self::fields::{
    CELL_FIELDS,
    KEYS_PER_CELL,
    LAG_BITS,
    LAG_OFFSETS,
    NO_NEIGHBOUR,
    READINGS_MIN_COUNT,
    READINGS_TAGS,
    STATE_FIELDS,
};
pub use self::kernels::cell_map_readings;
use crate::collab::geometry::cell_map_len;
use crate::engine::MAX_GRID_1D;
use crate::noise::colour::ColourGainInputs;
use crate::noise::select::{RankRule, SelectBatch, SelectQuery};
use crate::noise::{DERIVED_WORDS, NOISE_CURVE_BINS};

/// Threads in one readings cube, one cell each.
const READINGS_THREADS: u32 = 64;

/// The motion block grid of a pass's vectors.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MotionGrid {
    /// `i32` values between neighbours in the motion field.
    pub(crate) mv_stride: u32,
    /// The pixels between the top-left corners of neighbouring blocks.
    pub(crate) blk_step: u32,
    /// The blocks along a row of the grid.
    pub(crate) blocks_x: u32,
    /// The blocks along a column of the grid.
    pub(crate) blocks_y: u32,
}

/// The buffers and values one readings launch reads.
pub(crate) struct ReadingsInputs<'a> {
    /// The luma frame ring as single normalised floats, one plane per ring slot.
    pub(crate) ring: &'a Handle,
    /// The floats in `ring`.
    pub(crate) ring_len: usize,
    /// Each neighbour's whole-pixel block vectors, `(dx, dy)` per block, `mv_stride` apart.
    pub(crate) mv_field: &'a Handle,
    /// The `i32` values in `mv_field`.
    pub(crate) mv_len: usize,
    /// The ring slot of each neighbour, oldest first, skipping the centre.
    pub(crate) neighbour_slots: &'a Handle,
    /// The entries in `neighbour_slots`.
    pub(crate) neighbour_count: usize,
    /// The derived noise buffer.
    pub(crate) noise: &'a Handle,
    /// The noise curve's ratio at each luma bin.
    pub(crate) noise_curve: &'a Handle,
    /// The colour gain tables and the centre frame's block means.
    pub(crate) colour: &'a ColourGainInputs,
    /// Whether the table level scales by the luma colour gain.
    pub(crate) colour_on: bool,
    /// The block grid of `mv_field`.
    pub(crate) motion: MotionGrid,
    /// The ring slot of the centre frame.
    pub(crate) centre_slot: u32,
    /// The index into `neighbour_slots` of each lag, packed by [lag_neighbours].
    pub(crate) lag_neighbours: u32,
}

/// The per-cell luma noise readings of a stream, with each cell's history between passes.
pub(crate) struct CellMap {
    width: u32,
    height: u32,
    cells: Handle,
    state: Handle,
    batch: SelectBatch,
    map: Handle,
    stream_start: bool,
}

impl CellMap {
    /// Allocates the buffers of a `width` by `height` luma plane.
    ///
    /// The history starts empty and the map holds no value in any cell.
    pub(crate) fn new(client: &Client, width: u32, height: u32) -> Self {
        let cell_count = cell_map_len(width, height);
        let cell_words = vec![0.0f32; cell_count * CELL_FIELDS as usize];
        let state_words = vec![0.0f32; cell_count * STATE_FIELDS as usize];
        let map_words = vec![f32::NAN; cell_count];
        let keys = cell_count as u32 * KEYS_PER_CELL;
        let min_counts = vec![READINGS_MIN_COUNT; READINGS_TAGS as usize];
        let queries = readings_queries();

        let cells_bytes = f32::as_bytes(&cell_words);
        let state_bytes = f32::as_bytes(&state_words);
        let map_bytes = f32::as_bytes(&map_words);
        let cells = client.create_from_slice(cells_bytes);
        let state = client.create_from_slice(state_bytes);
        let map = client.create_from_slice(map_bytes);
        let batch = SelectBatch::new(client, keys, &min_counts, &queries);

        Self {
            width,
            height,
            cells,
            state,
            batch,
            map,
            stream_start: true,
        }
    }

    /// Starts a new stream, so the next readings drop every cell's history first.
    #[cfg_attr(
        not(all(test, any(feature = "vulkan", feature = "metal"))),
        expect(dead_code, reason = "no stream reset calls it yet")
    )]
    pub(crate) fn reset(&mut self) {
        self.stream_start = true;
    }

    /// The luma noise map, one level per cell in codes.
    #[expect(dead_code, reason = "no pass reads the map yet")]
    pub(crate) fn map_handle(&self) -> &Handle {
        &self.map
    }

    fn cell_count(&self) -> u32 {
        cell_map_len(self.width, self.height) as u32
    }

    /// Queues the readings of every cell against `inputs`.
    pub(crate) fn queue_readings(&mut self, client: &Client, inputs: &ReadingsInputs<'_>) {
        let cell_count = self.cell_count();
        let cubes = cell_count.div_ceil(READINGS_THREADS);
        assert!(cubes <= MAX_GRID_1D, "{cubes} cubes exceed the 1D grid limit");

        let stream_start = u32::from(self.stream_start);
        let colour_on = u32::from(inputs.colour_on);
        let colour = inputs.colour;
        let motion = inputs.motion;
        let cell_words = (cell_count * CELL_FIELDS) as usize;
        let state_words = (cell_count * STATE_FIELDS) as usize;
        let batch = &self.batch;
        let batch_len = batch.len() as usize;
        let histogram_len = batch.histogram_len() as usize;
        let select_state_len = batch.state_len() as usize;

        unsafe {
            cell_map_readings::launch_unchecked(
                client,
                CubeCount::new_1d(cubes),
                CubeDim::new_1d(READINGS_THREADS),
                BufferArg::from_raw_parts(inputs.ring.clone(), inputs.ring_len),
                BufferArg::from_raw_parts(inputs.mv_field.clone(), inputs.mv_len),
                BufferArg::from_raw_parts(inputs.neighbour_slots.clone(), inputs.neighbour_count),
                BufferArg::from_raw_parts(inputs.noise.clone(), DERIVED_WORDS as usize),
                BufferArg::from_raw_parts(inputs.noise_curve.clone(), NOISE_CURVE_BINS),
                BufferArg::from_raw_parts(colour.gains.clone(), colour.gains_len),
                BufferArg::from_raw_parts(colour.means.clone(), colour.means_len),
                BufferArg::from_raw_parts(self.state.clone(), state_words),
                BufferArg::from_raw_parts(self.cells.clone(), cell_words),
                BufferArg::from_raw_parts(batch.keys().clone(), batch_len),
                BufferArg::from_raw_parts(batch.tags().clone(), batch_len),
                BufferArg::from_raw_parts(batch.histogram().clone(), histogram_len),
                BufferArg::from_raw_parts(batch.state().clone(), select_state_len),
                inputs.centre_slot,
                inputs.lag_neighbours,
                colour.scale,
                colour_on,
                stream_start,
                self.width,
                self.height,
                motion.mv_stride,
                motion.blk_step,
                motion.blocks_x,
                motion.blocks_y,
            );
        }

        self.stream_start = false;
    }

    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn cells(&self) -> &Handle {
        &self.cells
    }

    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn state(&self) -> &Handle {
        &self.state
    }

    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn batch(&self) -> &SelectBatch {
        &self.batch
    }
}

/// One median per tag of the readings batch.
fn readings_queries() -> Vec<SelectQuery> {
    (0..READINGS_TAGS)
        .map(|tag| SelectQuery {
            tag,
            rule: RankRule::MedianLow,
        })
        .collect()
}

/// The neighbour index of each lag, packed one byte per lag in the order of
/// [LAG_OFFSETS](self::fields::LAG_OFFSETS).
///
/// `neighbour_frames` holds the stream frame of each neighbour. A lag reads the first neighbour
/// that holds the stream frame its offset names, and holds [NO_NEIGHBOUR](self::fields::NO_NEIGHBOUR)
/// when none does.
pub(crate) fn lag_neighbours(centre_frame: u32, neighbour_frames: &[u32]) -> u32 {
    let mut packed = 0u32;

    for (lag, &offset) in LAG_OFFSETS.iter().enumerate() {
        let wanted = i64::from(centre_frame) + i64::from(offset);
        let found = neighbour_frames
            .iter()
            .position(|&frame| i64::from(frame) == wanted);
        let neighbour = found.map_or(NO_NEIGHBOUR, |index| index as u32);
        let shift = lag as u32 * LAG_BITS;
        packed |= neighbour << shift;
    }

    packed
}
