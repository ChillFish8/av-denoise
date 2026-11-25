use std::sync::{Arc, Mutex};

use av_denoise_core::bench_api::cell_map::CellMapReadings;
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;

use super::{HEIGHT, WIDTH, block_sync, make_synthetic_frame, shapes_with_channels};

/// The frames of the ring the readings read.
const RING_FRAMES: usize = 5;

/// The per-cell readings of a 1080p luma frame against its four lag frames.
pub struct CellMapReadingsBench {
    pub client: Client,
}

#[derive(Clone)]
pub struct CellMapReadingsInput {
    pub readings: Arc<Mutex<CellMapReadings>>,
}

impl Benchmark for CellMapReadingsBench {
    type Input = CellMapReadingsInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let frame = make_synthetic_frame(WIDTH, HEIGHT, 1);
        let ring_frames = frame.repeat(RING_FRAMES);
        let ring_bytes = f32::as_bytes(&ring_frames);
        let ring = self.client.create_from_slice(ring_bytes);
        let readings = CellMapReadings::new(&self.client, WIDTH, HEIGHT, &ring);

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
        "cell_map_readings_1080p_luma".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(1)
    }
}
