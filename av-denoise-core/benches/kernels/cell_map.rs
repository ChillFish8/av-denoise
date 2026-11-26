use std::sync::{Arc, Mutex};

use av_denoise_core::bench_api::cell_map::CellMapReadings;
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{HEIGHT, WIDTH, block_sync, shapes_with_channels};

/// The frames of the ring the readings read.
const RING_FRAMES: u32 = 5;

/// The spread of each frame's uniform grain, normalised, which is about 1.5 codes in sigma.
const GRAIN_SPREAD: f32 = 0.02;

/// A uniform sample between -0.5 and 0.5, fresh for every pixel and frame.
fn hashed_unit(pixel: u32, frame: u32) -> f32 {
    let seed = pixel.wrapping_mul(2654435761) ^ frame.wrapping_mul(0x9E37_79B9);
    let mixed = seed.wrapping_mul(0x85EB_CA6B) ^ (seed >> 13);
    let hash = mixed.wrapping_mul(0xC2B2_AE35) ^ (mixed >> 16);

    hash as f32 / u32::MAX as f32 - 0.5
}

/// A five-frame ring of one smooth luma frame under fresh grain each frame.
///
/// Fresh grain gives the cells calm readings, so the rows time every select's resolve.
fn grain_ring(client: &Client) -> Handle {
    let mut ring = Vec::with_capacity((WIDTH * HEIGHT * RING_FRAMES) as usize);

    for frame in 0..RING_FRAMES {
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let wave_x = (x as f32 * 0.01).sin();
                let wave_y = (y as f32 * 0.01).cos();
                let base = 0.5 + 0.2 * wave_x * wave_y;
                let pixel = y * WIDTH + x;
                let grain = hashed_unit(pixel, frame) * GRAIN_SPREAD;
                ring.push(base + grain);
            }
        }
    }

    let ring_bytes = f32::as_bytes(&ring);
    client.create_from_slice(ring_bytes)
}

/// The per-cell readings of a 1080p luma frame against its four lag frames.
pub struct CellMapReadingsBench {
    pub client: Client,
    /// Whether the readings also measure the texture cap.
    pub texture_guard: bool,
}

#[derive(Clone)]
pub struct CellMapReadingsInput {
    pub readings: Arc<Mutex<CellMapReadings>>,
}

impl Benchmark for CellMapReadingsBench {
    type Input = CellMapReadingsInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let ring = grain_ring(&self.client);
        let readings = CellMapReadings::new(&self.client, WIDTH, HEIGHT, &ring, self.texture_guard);

        CellMapReadingsInput {
            readings: Arc::new(Mutex::new(readings)),
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let mut readings = args.readings.lock().map_err(|error| error.to_string())?;
        readings.queue(&self.client);

        Ok(())
    }

    fn name(&self) -> String {
        if self.texture_guard {
            return "cell_map_readings_guard_1080p_luma".to_string();
        }

        "cell_map_readings_1080p_luma".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(1)
    }
}

/// The cell map step a [CellMapStepBench] launches on its own.
#[derive(Debug, Clone, Copy)]
pub enum CellMapStep {
    Pool,
    Finish,
}

/// One cell map step over a 1080p luma frame, with every step before it queued once.
pub struct CellMapStepBench {
    pub client: Client,
    pub step: CellMapStep,
}

impl Benchmark for CellMapStepBench {
    type Input = CellMapReadingsInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let ring = grain_ring(&self.client);
        let mut readings = CellMapReadings::new(&self.client, WIDTH, HEIGHT, &ring, true);

        match self.step {
            CellMapStep::Pool => readings.prime_pool(&self.client),
            CellMapStep::Finish => readings.prime_finish(&self.client),
        }

        CellMapReadingsInput {
            readings: Arc::new(Mutex::new(readings)),
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let readings = args.readings.lock().map_err(|error| error.to_string())?;

        match self.step {
            CellMapStep::Pool => readings.launch_pool(&self.client),
            CellMapStep::Finish => readings.launch_finish(&self.client),
        }

        Ok(())
    }

    fn name(&self) -> String {
        let step = match self.step {
            CellMapStep::Pool => "pool",
            CellMapStep::Finish => "finish",
        };

        format!("cell_map_{step}_1080p_luma")
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(1)
    }
}
