use std::sync::Arc;

use av_denoise_core::bench_api::noise_reading::{NoiseReading, ReadingOptions};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{HEIGHT, WIDTH, block_sync, make_synthetic_frame, shapes_with_channels};

/// The band rms of a 1080p luma frame's flattest quarter of 8x8 cells.
///
/// It times the cell transform, the spectrum batch's three passes and the finish.
pub struct NoiseSpectrumBench {
    pub client: Client,
}

#[derive(Clone)]
pub struct NoiseSpectrumInput {
    pub reading: Arc<NoiseReading>,
    pub ring: Handle,
}

impl Benchmark for NoiseSpectrumBench {
    type Input = NoiseSpectrumInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let frame = make_synthetic_frame(WIDTH, HEIGHT, 1);
        let ring_frames = frame.repeat(2);
        let ring_bytes = f32::as_bytes(&ring_frames);
        let ring = self.client.create_from_slice(ring_bytes);
        let options = ReadingOptions {
            frame_spectrum: true,
            ..ReadingOptions::default()
        };
        let reading =
            NoiseReading::new(&self.client, WIDTH, HEIGHT, 1, &ring, options).expect("the stats queue");

        NoiseSpectrumInput {
            reading: Arc::new(reading),
            ring,
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        args.reading.queue_spectrum(&args.ring);

        Ok(())
    }

    fn name(&self) -> String {
        "noise_spectrum_1080p_luma".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(1)
    }
}
