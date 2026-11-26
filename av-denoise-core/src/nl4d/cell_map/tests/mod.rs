mod finish;
mod guard;
mod guard_reference;
mod map_reference;
mod readings;
mod reference;

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{CellMap, MotionGrid, ReadingsInputs, present_lags};
use crate::nl4d::nl4d_default_lambda_ht;
use crate::nlmeans::ChannelMode;
use crate::noise::colour::{COLOUR_CELLS, COLOUR_CELLS_PER_BRIGHTNESS, COLOUR_HUE_BINS, ColourGainInputs};
use crate::noise::{DerivedValues, NOISE_CURVE_BINS};
use crate::tune::tests::fixtures::upload;

/// The 8-bit scale of a normalised sample.
pub(super) const CODE_RANGE: f32 = 255.0;

/// The motion block stride a fixture starts with.
pub(super) const BLK_STEP: u32 = 8;

/// The default luma hard-threshold lambda.
pub(super) fn luma_lambda() -> f32 {
    nl4d_default_lambda_ht(ChannelMode::Luma)
}

/// The colour gain inputs of a fixture, a luma table and the centre frame's block means.
///
/// The table's log gain is `offset + brightness_slope * b + saturation_slope * s`, where `b` and
/// `s` are a cell's brightness and saturation indices. It is the same at every hue, so it reads
/// linearly along brightness and saturation between the cell centres.
#[derive(Clone)]
pub(super) struct FixtureColour {
    pub(super) offset: f32,
    pub(super) brightness_slope: f32,
    pub(super) saturation_slope: f32,
    /// Luma, Cb and Cr per 16x16 block, with Cb and Cr centred on 0.
    pub(super) means: Vec<f32>,
    pub(super) scale: f32,
}

impl FixtureColour {
    /// The luma log gain table, one value per colour cell.
    pub(super) fn table(&self) -> Vec<f32> {
        let per_brightness = COLOUR_CELLS_PER_BRIGHTNESS;

        (0..COLOUR_CELLS)
            .map(|cell| {
                let brightness = (cell / per_brightness) as f32;
                let ring = cell % per_brightness;
                let coloured_level = ring.saturating_sub(1) / COLOUR_HUE_BINS + 1;
                let level = if ring == 0 { 0 } else { coloured_level };
                let brightness_part = self.brightness_slope * brightness;
                let saturation_part = self.saturation_slope * level as f32;

                self.offset + brightness_part + saturation_part
            })
            .collect()
    }
}

/// Everything one readings launch takes.
#[derive(Clone)]
pub(super) struct Fixture {
    pub(super) width: u32,
    pub(super) height: u32,
    /// The ring's slots, each a normalised luma frame.
    pub(super) frames: Vec<Vec<f32>>,
    pub(super) centre_slot: u32,
    pub(super) neighbour_slots: Vec<u32>,
    pub(super) lag_neighbours: u32,
    /// The whole-pixel vector of every motion block, per neighbour.
    pub(super) vectors: Vec<Vec<[i32; 2]>>,
    pub(super) blk_step: u32,
    /// The derived sigma, normalised.
    pub(super) sigma: f32,
    pub(super) sigma_scale: f32,
    pub(super) curve: Option<[f32; NOISE_CURVE_BINS]>,
    pub(super) colour: Option<FixtureColour>,
    /// The lambda the texture cap divides by, or `None` with the guard off.
    pub(super) guard_lambda: Option<f32>,
}

/// The whole motion blocks of `step` along a side of `length` pixels, at least 1.
///
/// A ragged side leaves its last cells past the last block, so they read it clamped.
fn blocks_along(length: u32, step: u32) -> u32 {
    let whole = length / step;

    whole.max(1)
}

impl Fixture {
    pub(super) fn blocks_x(&self) -> u32 {
        blocks_along(self.width, self.blk_step)
    }

    pub(super) fn blocks_y(&self) -> u32 {
        blocks_along(self.height, self.blk_step)
    }

    /// Moves to motion blocks of `step` pixels, every vector zero.
    pub(super) fn set_blk_step(&mut self, step: u32) {
        self.blk_step = step;
        let blocks = (self.blocks_x() * self.blocks_y()) as usize;

        for neighbour in &mut self.vectors {
            *neighbour = vec![[0i32; 2]; blocks];
        }
    }

    pub(super) fn cells_x(&self) -> u32 {
        self.width.div_ceil(8)
    }

    pub(super) fn cells_y(&self) -> u32 {
        self.height.div_ceil(8)
    }

    pub(super) fn cell_count(&self) -> usize {
        (self.cells_x() * self.cells_y()) as usize
    }

    /// Sets the vector of every block of neighbour `neighbour`.
    pub(super) fn set_vector(&mut self, neighbour: usize, vector: [i32; 2]) {
        self.vectors[neighbour].fill(vector);
    }
}

/// What one readings launch writes, read back.
pub(super) struct Readings {
    pub(super) cells: Vec<f32>,
    pub(super) keys: Vec<u32>,
    pub(super) tags: Vec<u32>,
}

/// A five-frame window centred on slot 2, with every lag present and every vector zero.
pub(super) fn window(width: u32, height: u32, frames: Vec<Vec<f32>>, sigma_codes: f32) -> Fixture {
    let blocks_x = blocks_along(width, BLK_STEP);
    let blocks_y = blocks_along(height, BLK_STEP);
    let blocks = (blocks_x * blocks_y) as usize;
    let neighbours = frames.len() - 1;
    let vectors = vec![vec![[0i32; 2]; blocks]; neighbours];
    let neighbour_slots = vec![0u32, 1, 3, 4];
    let lag_neighbours = super::lag_neighbours(2, &[0, 1, 3, 4]);

    Fixture {
        width,
        height,
        frames,
        centre_slot: 2,
        neighbour_slots,
        lag_neighbours,
        vectors,
        blk_step: BLK_STEP,
        sigma: sigma_codes / CODE_RANGE,
        sigma_scale: 1.0,
        curve: None,
        colour: None,
        guard_lambda: None,
    }
}

fn splitmix(value: u64) -> u64 {
    let mut mixed = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);

    mixed ^ (mixed >> 31)
}

/// A uniform sample above 0 and at most 1.
fn unit_uniform(value: u64) -> f64 {
    let mixed = splitmix(value);
    let top = (mixed >> 11) as f64;

    (top + 1.0) / (1u64 << 53) as f64
}

/// A unit Gaussian sample, independent across every `index` and `seed`.
pub(super) fn gaussian(index: u32, seed: u32) -> f32 {
    let high = u64::from(seed) << 32;
    let low = u64::from(index);
    let key = (high | low) * 2;
    let radius_draw = unit_uniform(key);
    let angle_draw = unit_uniform(key + 1);
    let radius = (-2.0 * radius_draw.ln()).sqrt();
    let angle = std::f64::consts::TAU * angle_draw;

    (radius * angle.cos()) as f32
}

/// A frame of `base(x, y)` plus white noise of `sigma_codes`, all in codes, stored normalised.
pub(super) fn noisy_frame(
    width: u32,
    height: u32,
    sigma_codes: f32,
    seed: u32,
    base: impl Fn(u32, u32) -> f32,
) -> Vec<f32> {
    let mut frame = Vec::with_capacity((width * height) as usize);

    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            let unit = gaussian(index, seed);
            let codes = base(x, y) + sigma_codes * unit;
            frame.push(codes / CODE_RANGE);
        }
    }

    frame
}

/// A busy pattern in codes, shifted right by `shift_x` pixels.
pub(super) fn texture(x: u32, y: u32, shift_x: i32) -> f32 {
    let along = x as f32 - shift_x as f32;
    let wave_x = (along * 0.9).sin();
    let wave_y = (y as f32 * 0.7).cos();

    128.0 + 40.0 * wave_x * wave_y
}

/// Five frames of flat grey under fresh white noise each.
pub(super) fn static_noise(width: u32, height: u32, sigma_codes: f32, seed: u32) -> Vec<Vec<f32>> {
    (0..5)
        .map(|frame| noisy_frame(width, height, sigma_codes, seed * 16 + frame, |_, _| 128.0))
        .collect()
}

/// Five frames of [texture] under fresh white noise each, slot `shifted` moved by `shift_x`.
pub(super) fn textured(
    width: u32,
    height: u32,
    sigma_codes: f32,
    seed: u32,
    shifted: usize,
    shift_x: i32,
) -> Vec<Vec<f32>> {
    (0..5)
        .map(|frame| {
            let shift = if frame == shifted { shift_x } else { 0 };
            let frame_seed = seed * 16 + frame as u32;
            noisy_frame(width, height, sigma_codes, frame_seed, |x, y| {
                texture(x, y, shift)
            })
        })
        .collect()
}

fn read_f32(client: &Client, handle: &Handle) -> Vec<f32> {
    let bytes = client.read_one(handle.clone()).expect("readback failed");
    f32::from_bytes(&bytes).to_vec()
}

fn read_u32(client: &Client, handle: &Handle) -> Vec<u32> {
    let bytes = client.read_one(handle.clone()).expect("readback failed");
    u32::from_bytes(&bytes).to_vec()
}

fn upload_words(client: &Client, words: &[u32]) -> Handle {
    let bytes = u32::as_bytes(words);
    client.create_from_slice(bytes)
}

fn upload_vectors(client: &Client, fixture: &Fixture) -> Handle {
    let mut words = Vec::new();
    for neighbour in &fixture.vectors {
        for vector in neighbour {
            words.extend_from_slice(vector);
        }
    }

    let bytes = i32::as_bytes(&words);
    client.create_from_slice(bytes)
}

fn noise_words(fixture: &Fixture) -> Vec<f32> {
    let mut values = DerivedValues {
        curve_valid: fixture.curve.is_some(),
        sigma_scale: fixture.sigma_scale,
        ..DerivedValues::default()
    };
    values.sigma[0] = fixture.sigma;

    values.to_words().to_vec()
}

fn colour_inputs(client: &Client, colour: Option<&FixtureColour>) -> ColourGainInputs {
    let Some(colour) = colour else {
        let placeholder = upload(client, &[0.0]);
        return ColourGainInputs::unread(&placeholder);
    };

    let table = colour.table();
    let gains = upload(client, &table);
    let means = upload(client, &colour.means);

    ColourGainInputs {
        gains,
        gains_len: table.len(),
        means,
        means_len: colour.means.len(),
        scale: colour.scale,
    }
}

/// What each step of one map run writes, read back after that step.
pub(super) struct MapRun {
    pub(super) readings: Readings,
    /// The cells once the pool step has written its pooled lags.
    pub(super) pooled: Vec<f32>,
    pub(super) pool_keys: Vec<u32>,
    pub(super) pool_tags: Vec<u32>,
    pub(super) map: Vec<f32>,
}

/// Queues the readings, pool and finish steps of `fixture` on `cell_map`, reading back after each.
pub(super) fn gpu_map(client: &Client, cell_map: &CellMap, fixture: &Fixture) -> MapRun {
    let readings = gpu_readings(client, cell_map, fixture);

    cell_map.queue_pool(client);

    let pool_batch = cell_map.pool_batch();
    let pooled = read_f32(client, cell_map.cells());
    let pool_keys = read_u32(client, pool_batch.keys());
    let pool_tags = read_u32(client, pool_batch.tags());

    let lag_frames = present_lags(fixture.lag_neighbours);
    let guard_on = fixture.guard_lambda.is_some();
    cell_map.queue_finish(client, lag_frames, guard_on);

    let map = read_f32(client, cell_map.map_handle());

    MapRun {
        readings,
        pooled,
        pool_keys,
        pool_tags,
        map,
    }
}

/// Queues one readings launch of `fixture` on `cell_map` and reads back what it wrote.
pub(super) fn gpu_readings(client: &Client, cell_map: &CellMap, fixture: &Fixture) -> Readings {
    let ring_values = fixture.frames.concat();
    let ring = upload(client, &ring_values);
    let mv_field = upload_vectors(client, fixture);
    let neighbour_slots = upload_words(client, &fixture.neighbour_slots);
    let noise_values = noise_words(fixture);
    let noise = upload(client, &noise_values);
    let curve_values = fixture.curve.unwrap_or([0.0; NOISE_CURVE_BINS]);
    let noise_curve = upload(client, &curve_values);
    let colour = colour_inputs(client, fixture.colour.as_ref());

    let blocks = fixture.blocks_x() * fixture.blocks_y();
    let motion = MotionGrid {
        mv_stride: blocks * 2,
        blk_step: fixture.blk_step,
        blocks_x: fixture.blocks_x(),
        blocks_y: fixture.blocks_y(),
    };
    let inputs = ReadingsInputs {
        ring: &ring,
        ring_len: ring_values.len(),
        mv_field: &mv_field,
        mv_len: (blocks * 2) as usize * fixture.vectors.len(),
        neighbour_slots: &neighbour_slots,
        neighbour_count: fixture.neighbour_slots.len(),
        noise: &noise,
        noise_curve: &noise_curve,
        colour: &colour,
        colour_on: fixture.colour.is_some(),
        motion,
        centre_slot: fixture.centre_slot,
        lag_neighbours: fixture.lag_neighbours,
        guard_lambda: fixture.guard_lambda,
    };
    cell_map.queue_readings(client, &inputs);

    let batch = cell_map.batch();
    let cells = read_f32(client, cell_map.cells());
    let keys = read_u32(client, batch.keys());
    let tags = read_u32(client, batch.tags());

    Readings { cells, keys, tags }
}
