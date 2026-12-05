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
    LAG_COUNT,
    LAG_OFFSETS,
    NO_NEIGHBOUR,
    POOL_KEYS_PER_CELL,
    POOL_MIN_COUNT,
    POOL_TAGS,
    READINGS_MIN_COUNT,
    READINGS_TAGS,
};
use self::kernels::{MAP_THREADS, cell_map_finish, cell_map_pool, cell_map_readings};
use crate::collab::geometry::cell_map_len;
use crate::engine::MAX_GRID_1D;
use crate::nlmeans::{NlmDenoiser, RingView};
use crate::noise::colour::ColourGainInputs;
use crate::noise::select::{RankRule, SelectBatch, SelectQuery, batch_args};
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
    /// The luma hard-threshold lambda the texture cap divides by, or `None` with the guard off.
    pub(crate) guard_lambda: Option<f32>,
}

/// The per-cell luma noise map of each pass, read from that pass's ring alone.
pub(crate) struct CellMap {
    width: u32,
    height: u32,
    cells: Handle,
    batch: SelectBatch,
    pool_batch: SelectBatch,
    map: Handle,
}

impl CellMap {
    /// Allocates the buffers of a `width` by `height` luma plane, with no value in any map cell.
    pub(crate) fn new(client: &Client, width: u32, height: u32) -> Self {
        let cell_count = cell_map_len(width, height);
        let cell_words = vec![0.0f32; cell_count * CELL_FIELDS as usize];
        let map_words = vec![f32::NAN; cell_count];
        let keys = cell_count as u32 * KEYS_PER_CELL;
        let min_counts = vec![READINGS_MIN_COUNT; READINGS_TAGS as usize];
        let queries = median_queries(READINGS_TAGS);
        let pool_keys = cell_count as u32 * POOL_KEYS_PER_CELL;
        let pool_min_counts = vec![POOL_MIN_COUNT; POOL_TAGS as usize];
        let pool_queries = median_queries(POOL_TAGS);

        let cells_bytes = f32::as_bytes(&cell_words);
        let map_bytes = f32::as_bytes(&map_words);
        let cells = client.create_from_slice(cells_bytes);
        let map = client.create_from_slice(map_bytes);
        let batch = SelectBatch::new(client, keys, &min_counts, &queries);
        let pool_batch = SelectBatch::new(client, pool_keys, &pool_min_counts, &pool_queries);

        Self {
            width,
            height,
            cells,
            batch,
            pool_batch,
            map,
        }
    }

    /// The luma noise map, one level per cell in codes.
    pub(crate) fn map_handle(&self) -> &Handle {
        &self.map
    }

    fn cell_count(&self) -> u32 {
        cell_map_len(self.width, self.height) as u32
    }

    /// Queues the whole map for the pass centred on `view`.
    ///
    /// The readings run first, then the pool and finish steps, each after a select over the step
    /// before it. `colour` holds the colour gains when the table level scales by them. With
    /// `guard_lambda` set, the texture cap at that lambda lowers each cell's level.
    pub(crate) fn queue(
        &self,
        client: &Client,
        view: &RingView,
        front: &NlmDenoiser,
        colour: Option<&ColourGainInputs>,
        guard_lambda: Option<f32>,
    ) {
        let centre_frame = front.slot_frame(view.centre_slot);
        let neighbour_frames: Vec<u32> = view
            .neighbour_slots
            .iter()
            .map(|&slot| front.slot_frame(slot))
            .collect();
        let lag_table = lag_neighbours(centre_frame, &neighbour_frames);
        let lag_frames = present_lags(lag_table);

        let motion_ctx = front.grouping_ctx();
        let motion = MotionGrid {
            mv_stride: view.mv_stride,
            blk_step: motion_ctx.step,
            blocks_x: motion_ctx.blocks_x,
            blocks_y: motion_ctx.blocks_y,
        };

        let placeholder = front.placeholder();
        let unread = ColourGainInputs::unread(placeholder);
        let colour_on = colour.is_some();
        let colour = colour.unwrap_or(&unread);

        let neighbour_count = view.neighbour_slots.len();
        let ring_frames = neighbour_count + 1;
        let ring_len = (self.width * self.height) as usize * ring_frames;
        let mv_len = neighbour_count * view.mv_stride as usize;
        let noise = front.derived_handle();
        let noise_curve = front.noise_curve_handle();

        let inputs = ReadingsInputs {
            ring: &view.input,
            ring_len,
            mv_field: &view.mv_field,
            mv_len: mv_len.max(1),
            neighbour_slots: &view.neighbour_slots_buf,
            neighbour_count: neighbour_count.max(1),
            noise: &noise,
            noise_curve: &noise_curve,
            colour,
            colour_on,
            motion,
            centre_slot: view.centre_slot,
            lag_neighbours: lag_table,
            guard_lambda,
        };
        self.queue_readings(client, &inputs);
        self.queue_pool(client);

        let guard_on = guard_lambda.is_some();
        self.queue_finish(client, lag_frames, guard_on);
    }

    /// Queues the select over the readings, then the pool step.
    pub(crate) fn queue_pool(&self, client: &Client) {
        self.batch.queue(client);
        self.launch_pool(client);
    }

    /// Queues the select over the pool step, then the finish step.
    ///
    /// `lag_frames` counts the lags that have a frame, as [present_lags] gives it.
    pub(crate) fn queue_finish(&self, client: &Client, lag_frames: u32, guard_on: bool) {
        self.pool_batch.queue(client);
        self.launch_finish(client, lag_frames, guard_on);
    }

    fn map_cubes(&self) -> u32 {
        let cubes = self.cell_count().div_ceil(MAP_THREADS);
        assert!(cubes <= MAX_GRID_1D, "{cubes} cubes exceed the 1D grid limit");

        cubes
    }

    /// Launches the pool step over a queued readings batch.
    pub(crate) fn launch_pool(&self, client: &Client) {
        let cubes = self.map_cubes();
        let cell_words = (self.cell_count() * CELL_FIELDS) as usize;
        let readings = batch_args(&self.batch);
        let pool_batch = &self.pool_batch;
        let pool_len = pool_batch.len() as usize;
        let pool_histogram_len = pool_batch.histogram_len() as usize;
        let pool_state_len = pool_batch.state_len() as usize;

        unsafe {
            cell_map_pool::launch_unchecked(
                client,
                CubeCount::new_1d(cubes),
                CubeDim::new_1d(MAP_THREADS),
                BufferArg::from_raw_parts(self.cells.clone(), cell_words),
                readings.histogram,
                readings.state,
                readings.queries,
                readings.tag_ranges,
                BufferArg::from_raw_parts(pool_batch.keys().clone(), pool_len),
                BufferArg::from_raw_parts(pool_batch.tags().clone(), pool_len),
                BufferArg::from_raw_parts(pool_batch.histogram().clone(), pool_histogram_len),
                BufferArg::from_raw_parts(pool_batch.state().clone(), pool_state_len),
                self.width,
                self.height,
            );
        }
    }

    /// Launches the finish step over a queued pool batch, which writes the map.
    pub(crate) fn launch_finish(&self, client: &Client, lag_frames: u32, guard_on: bool) {
        let cubes = self.map_cubes();
        let cell_count = self.cell_count() as usize;
        let cell_words = cell_count * CELL_FIELDS as usize;
        let pooled = batch_args(&self.pool_batch);
        let guard = u32::from(guard_on);

        unsafe {
            cell_map_finish::launch_unchecked(
                client,
                CubeCount::new_1d(cubes),
                CubeDim::new_1d(MAP_THREADS),
                BufferArg::from_raw_parts(self.cells.clone(), cell_words),
                pooled.histogram,
                pooled.state,
                pooled.queries,
                pooled.tag_ranges,
                BufferArg::from_raw_parts(self.map.clone(), cell_count),
                lag_frames,
                guard,
                self.width,
                self.height,
            );
        }
    }

    /// Queues the readings of every cell against `inputs`.
    pub(crate) fn queue_readings(&self, client: &Client, inputs: &ReadingsInputs<'_>) {
        let cell_count = self.cell_count();
        let cubes = cell_count.div_ceil(READINGS_THREADS);
        assert!(cubes <= MAX_GRID_1D, "{cubes} cubes exceed the 1D grid limit");

        let colour_on = u32::from(inputs.colour_on);
        let guard_set = inputs.guard_lambda.is_some();
        let guard_on = u32::from(guard_set);
        let lambda_ht = inputs.guard_lambda.unwrap_or(1.0);
        let colour = inputs.colour;
        let motion = inputs.motion;
        let cell_words = (cell_count * CELL_FIELDS) as usize;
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
                BufferArg::from_raw_parts(self.cells.clone(), cell_words),
                BufferArg::from_raw_parts(batch.keys().clone(), batch_len),
                BufferArg::from_raw_parts(batch.tags().clone(), batch_len),
                BufferArg::from_raw_parts(batch.histogram().clone(), histogram_len),
                BufferArg::from_raw_parts(batch.state().clone(), select_state_len),
                inputs.centre_slot,
                inputs.lag_neighbours,
                colour.scale,
                colour_on,
                guard_on,
                lambda_ht,
                self.width,
                self.height,
                motion.mv_stride,
                motion.blk_step,
                motion.blocks_x,
                motion.blocks_y,
            );
        }
    }

    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn cells(&self) -> &Handle {
        &self.cells
    }

    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn batch(&self) -> &SelectBatch {
        &self.batch
    }

    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn pool_batch(&self) -> &SelectBatch {
        &self.pool_batch
    }
}

/// One median for each of the first `tag_count` tags.
fn median_queries(tag_count: u32) -> Vec<SelectQuery> {
    (0..tag_count)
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

/// How many lags of a table [lag_neighbours] packed have a frame.
pub(crate) fn present_lags(packed: u32) -> u32 {
    (0..LAG_COUNT)
        .filter(|lag| {
            let shift = lag * LAG_BITS;
            let neighbour = (packed >> shift) & NO_NEIGHBOUR;
            neighbour != NO_NEIGHBOUR
        })
        .count() as u32
}
