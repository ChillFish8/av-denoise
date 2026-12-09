use av_denoise_core::bench_api::scene_kernels::{
    CELL_FIELDS,
    COEFF_BETA,
    COEFF_HUE,
    COEFF_LUMA,
    COEFF_SATURATION,
    COEFF_WORDS,
    COLOUR_MEAN_FIELDS,
    COLOUR_UNITS,
    PREDICT_UNITS,
    scene_cell_colour,
    scene_map_predict,
};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{HEIGHT, WIDTH, block_sync, make_synthetic_frame, shapes_with_channels};

/// The side of a grain cell, in pixels.
const CELL_SIZE: u32 = 8;

/// The side of a block of colour means, in pixels.
const BLOCK_SIZE: u32 = 16;

/// The design columns of a fit that keeps every colour group.
const FULL_COLUMNS: u32 = 9;

fn cells() -> (u32, u32) {
    let cells_x = WIDTH.div_ceil(CELL_SIZE);
    let cells_y = HEIGHT.div_ceil(CELL_SIZE);

    (cells_x, cells_y)
}

pub fn cell_count() -> u32 {
    let (cells_x, cells_y) = cells();

    cells_x * cells_y
}

fn readings_len() -> usize {
    (cell_count() * CELL_FIELDS) as usize
}

fn blocks() -> (u32, u32) {
    let blocks_x = WIDTH.div_ceil(BLOCK_SIZE);
    let blocks_y = HEIGHT.div_ceil(BLOCK_SIZE);

    (blocks_x, blocks_y)
}

fn means_len() -> usize {
    let (blocks_x, blocks_y) = blocks();

    (blocks_x * blocks_y * COLOUR_MEAN_FIELDS) as usize
}

/// Cell readings of a 1080p frame, every field a code between 0 and 255.
pub fn synthetic_reading_codes() -> Vec<f32> {
    let cell_columns = cell_count() * CELL_FIELDS;
    let values = make_synthetic_frame(cell_columns, 1, 1);

    values.iter().map(|value| value * 255.0).collect()
}

fn synthetic_readings(client: &Client) -> Handle {
    let codes = synthetic_reading_codes();
    let bytes = f32::as_bytes(&codes);

    client.create_from_slice(bytes)
}

/// Block means of a 1080p frame.
pub fn synthetic_means() -> Vec<f32> {
    let (blocks_x, blocks_y) = blocks();
    make_synthetic_frame(blocks_x * COLOUR_MEAN_FIELDS, blocks_y, 1)
}

/// The coefficients of a fit that keeps every colour group.
pub fn full_coefficients() -> Vec<f32> {
    let mut words = vec![0.0f32; COEFF_WORDS as usize];
    words[COEFF_LUMA as usize] = 1.0;
    words[COEFF_SATURATION as usize] = 1.0;
    words[COEFF_HUE as usize] = 1.0;

    for column in 0..FULL_COLUMNS {
        let word = (COEFF_BETA + column) as usize;
        words[word] = 0.1 * column as f32 + 1.0;
    }

    words
}

/// Predicts the map of every 8x8 cell of a 1080p frame from a fit that keeps every colour group.
pub struct ScenePredictBench {
    pub client: Client,
}

#[derive(Clone)]
pub struct ScenePredictInput {
    pub readings: Handle,
    pub coefficients: Handle,
    pub map: Handle,
}

impl Benchmark for ScenePredictBench {
    type Input = ScenePredictInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let readings = synthetic_readings(&self.client);
        let coefficients = full_coefficients();
        let coefficient_bytes = f32::as_bytes(&coefficients);
        let map_bytes = cell_count() as usize * size_of::<f32>();

        ScenePredictInput {
            readings,
            coefficients: self.client.create_from_slice(coefficient_bytes),
            map: self.client.empty(map_bytes),
        }
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let cells = cell_count();
        let cubes = cells.div_ceil(PREDICT_UNITS);

        unsafe {
            let readings = BufferArg::from_raw_parts(input.readings.clone(), readings_len());
            let coefficients = BufferArg::from_raw_parts(input.coefficients.clone(), COEFF_WORDS as usize);
            let map = BufferArg::from_raw_parts(input.map.clone(), cells as usize);

            scene_map_predict::launch_unchecked(
                &self.client,
                CubeCount::new_1d(cubes),
                CubeDim::new_1d(PREDICT_UNITS),
                readings,
                coefficients,
                map,
                cells,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        "scene_map_predict/1080p".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(1)
    }
}

/// Writes the Cb and Cr of every 8x8 cell of a 1080p frame from its 16x16 block means.
pub struct SceneColourBench {
    pub client: Client,
}

#[derive(Clone)]
pub struct SceneColourInput {
    pub means: Handle,
    pub readings: Handle,
}

impl Benchmark for SceneColourBench {
    type Input = SceneColourInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let means = synthetic_means();
        let means_bytes = f32::as_bytes(&means);

        SceneColourInput {
            means: self.client.create_from_slice(means_bytes),
            readings: synthetic_readings(&self.client),
        }
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let (cells_x, cells_y) = cells();
        let (blocks_x, _) = blocks();
        let cubes = cell_count().div_ceil(COLOUR_UNITS);

        unsafe {
            let means = BufferArg::from_raw_parts(input.means.clone(), means_len());
            let readings = BufferArg::from_raw_parts(input.readings.clone(), readings_len());

            scene_cell_colour::launch_unchecked(
                &self.client,
                CubeCount::new_1d(cubes),
                CubeDim::new_1d(COLOUR_UNITS),
                means,
                readings,
                cells_x,
                cells_y,
                blocks_x,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        "scene_cell_colour/1080p".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(1)
    }
}
