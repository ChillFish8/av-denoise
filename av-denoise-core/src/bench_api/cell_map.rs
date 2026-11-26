use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::nl4d::Nl4dParams;
use crate::nl4d::cell_map::{CellMap, MotionGrid, ReadingsInputs, lag_neighbours};
use crate::noise::colour::ColourGainInputs;
use crate::noise::{DerivedValues, NOISE_CURVE_BINS};

/// The motion block stride of the readings' vectors.
const BLK_STEP: u32 = 8;

/// The lags with a frame, every one of the four around the centre slot.
const LAG_FRAMES: u32 = 4;

/// The frames of the ring the readings read, the centre and two each side.
const RING_FRAMES: usize = 5;

/// The ring slot of the centre frame.
const CENTRE_SLOT: u32 = 2;

/// The ring slot of each neighbour, oldest first.
///
/// Slot `n` holds stream frame `n`, so these also name the neighbours' frames.
const NEIGHBOUR_SLOTS: [u32; 4] = [0, 1, 3, 4];

/// The frame sigma the readings measure against, normalised.
const SIGMA: f32 = 2.0 / 255.0;

/// The per-cell readings of a five-frame luma ring, with every vector zero and the colour gains
/// off.
pub struct CellMapReadings {
    /// The default luma lambda with the texture guard on, else `None`.
    guard_lambda: Option<f32>,
    cell_map: CellMap,
    ring: Handle,
    ring_len: usize,
    mv_field: Handle,
    mv_len: usize,
    neighbour_slots: Handle,
    noise: Handle,
    noise_curve: Handle,
    colour: ColourGainInputs,
    motion: MotionGrid,
}

impl CellMapReadings {
    /// Readings of `ring`, five `width` by `height` luma frames centred on slot 2.
    ///
    /// With `texture_guard`, the readings measure the texture cap at the default luma lambda.
    pub fn new(client: &Client, width: u32, height: u32, ring: &Handle, texture_guard: bool) -> Self {
        let default_lambda = Nl4dParams::default().lambda_ht;
        let guard_lambda = texture_guard.then_some(default_lambda);
        let blocks_x = width.div_ceil(BLK_STEP);
        let blocks_y = height.div_ceil(BLK_STEP);
        let mv_stride = blocks_x * blocks_y * 2;
        let mv_len = mv_stride as usize * NEIGHBOUR_SLOTS.len();
        let vectors = vec![0i32; mv_len];

        let mut values = DerivedValues::default();
        values.sigma[0] = SIGMA;
        let noise_words = values.to_words();
        let curve = [1.0f32; NOISE_CURVE_BINS];
        let placeholder_words = [0.0f32];

        let vector_bytes = i32::as_bytes(&vectors);
        let slot_bytes = u32::as_bytes(&NEIGHBOUR_SLOTS);
        let noise_bytes = f32::as_bytes(&noise_words);
        let curve_bytes = f32::as_bytes(&curve);
        let placeholder_bytes = f32::as_bytes(&placeholder_words);
        let placeholder = client.create_from_slice(placeholder_bytes);
        let mv_field = client.create_from_slice(vector_bytes);
        let neighbour_slots = client.create_from_slice(slot_bytes);
        let noise = client.create_from_slice(noise_bytes);
        let noise_curve = client.create_from_slice(curve_bytes);
        let colour = ColourGainInputs::unread(&placeholder);
        let cell_map = CellMap::new(client, width, height);

        Self {
            guard_lambda,
            cell_map,
            ring: ring.clone(),
            ring_len: (width * height) as usize * RING_FRAMES,
            mv_field,
            mv_len,
            neighbour_slots,
            noise,
            noise_curve,
            colour,
            motion: MotionGrid {
                mv_stride,
                blk_step: BLK_STEP,
                blocks_x,
                blocks_y,
            },
        }
    }

    /// Queues one readings launch.
    pub fn queue(&mut self, client: &Client) {
        let lag_table = lag_neighbours(CENTRE_SLOT, &NEIGHBOUR_SLOTS);
        let inputs = ReadingsInputs {
            ring: &self.ring,
            ring_len: self.ring_len,
            mv_field: &self.mv_field,
            mv_len: self.mv_len,
            neighbour_slots: &self.neighbour_slots,
            neighbour_count: NEIGHBOUR_SLOTS.len(),
            noise: &self.noise,
            noise_curve: &self.noise_curve,
            colour: &self.colour,
            colour_on: false,
            motion: self.motion,
            centre_slot: CENTRE_SLOT,
            lag_neighbours: lag_table,
            guard_lambda: self.guard_lambda,
        };

        self.cell_map.queue_readings(client, &inputs);
    }

    /// Queues the readings and their select, so [Self::launch_pool] has a batch to read.
    pub fn prime_pool(&mut self, client: &Client) {
        self.queue(client);
        self.cell_map.queue_pool(client);
    }

    /// Launches the pool step alone, over the batch [Self::prime_pool] queued.
    pub fn launch_pool(&self, client: &Client) {
        self.cell_map.launch_pool(client);
    }

    /// Queues every step up to the pool batch's select, so [Self::launch_finish] has a batch to read.
    pub fn prime_finish(&mut self, client: &Client) {
        self.prime_pool(client);

        let guard_on = self.guard_lambda.is_some();
        self.cell_map.queue_finish(client, LAG_FRAMES, guard_on);
    }

    /// Launches the finish step alone, over the batch [Self::prime_finish] queued.
    pub fn launch_finish(&self, client: &Client) {
        let guard_on = self.guard_lambda.is_some();
        self.cell_map.launch_finish(client, LAG_FRAMES, guard_on);
    }
}
