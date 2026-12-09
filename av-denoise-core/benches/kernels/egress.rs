use av_denoise_core::bench_api::engine_kernels::{egress_f32, egress_words};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{BLOCK_1D, block_sync, make_synthetic_frame};

/// How the planes under test are stored.
#[derive(Clone, Copy, Debug)]
pub enum EgressFormat {
    U8,
    U16Ten,
    F32,
}

impl EgressFormat {
    fn samples_per_word(self) -> u32 {
        match self {
            EgressFormat::U8 => 4,
            EgressFormat::U16Ten => 2,
            EgressFormat::F32 => 1,
        }
    }

    fn max(self) -> f32 {
        match self {
            EgressFormat::U8 => 255.0,
            EgressFormat::U16Ten => 1023.0,
            EgressFormat::F32 => 1.0,
        }
    }
}

/// The egress cases every kernel bench times, as width, height, channels, row label and format.
pub const EGRESS_CASES: [(u32, u32, u32, &str, EgressFormat); 3] = [
    (1920, 1080, 1, "luma", EgressFormat::U8),
    (960, 540, 2, "chroma", EgressFormat::U16Ten),
    (1920, 1080, 1, "luma", EgressFormat::F32),
];

#[derive(Clone)]
pub struct EgressInput {
    frame: Handle,
    planes: Vec<Handle>,
    placeholder: Handle,
}

pub struct EgressBench {
    pub client: Client,
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub channel_name: &'static str,
    pub format: EgressFormat,
}

impl EgressBench {
    fn pixels(&self) -> u32 {
        self.width * self.height
    }

    fn words(&self) -> u32 {
        let samples_per_word = self.format.samples_per_word();
        self.pixels().div_ceil(samples_per_word)
    }

    fn frame_len(&self) -> usize {
        self.pixels() as usize * self.channels as usize
    }
}

impl Benchmark for EgressBench {
    type Input = EgressInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let frame_data = make_synthetic_frame(self.width, self.height, self.channels);
        let frame_bytes = f32::as_bytes(&frame_data);
        let frame = self.client.create_from_slice(frame_bytes);
        let plane_bytes = self.words() as usize * size_of::<u32>();
        let planes = (0..self.channels)
            .map(|_| self.client.empty(plane_bytes))
            .collect();
        let placeholder = self.client.empty(size_of::<u32>());

        EgressInput {
            frame,
            planes,
            placeholder,
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let pixels = self.pixels();
        let frame_len = self.frame_len();
        let samples_per_word = self.format.samples_per_word();
        let max = self.format.max();
        let words = self.words();
        let plane_len = match self.format {
            EgressFormat::F32 => pixels as usize,
            _ => words as usize,
        };
        let threads = match self.format {
            EgressFormat::F32 => pixels,
            _ => words,
        };
        let groups = threads.div_ceil(BLOCK_1D).clamp(1, 65535);
        let total_threads = groups * BLOCK_1D;

        // Planes past `channels` bind a distinct placeholder the kernel never writes.
        let plane_0 = args.planes[0].clone();
        let plane_1 = args.planes.get(1).unwrap_or(&args.placeholder).clone();

        unsafe {
            match self.format {
                EgressFormat::F32 => egress_f32::launch_unchecked(
                    &self.client,
                    CubeCount::new_1d(groups),
                    CubeDim::new_1d(BLOCK_1D),
                    BufferArg::from_raw_parts(args.frame.clone(), frame_len),
                    BufferArg::from_raw_parts(plane_0, plane_len),
                    BufferArg::from_raw_parts(plane_1, plane_len),
                    0.5f32,
                    pixels,
                    self.channels,
                    total_threads,
                ),
                EgressFormat::U8 | EgressFormat::U16Ten => egress_words::launch_unchecked(
                    &self.client,
                    CubeCount::new_1d(groups),
                    CubeDim::new_1d(BLOCK_1D),
                    BufferArg::from_raw_parts(args.frame.clone(), frame_len),
                    BufferArg::from_raw_parts(plane_0, plane_len),
                    BufferArg::from_raw_parts(plane_1, plane_len),
                    max,
                    pixels,
                    self.channels,
                    samples_per_word,
                    words,
                    total_threads,
                ),
            }
        }

        Ok(())
    }

    fn name(&self) -> String {
        format!(
            "egress_{}x{}_{:?}_{}",
            self.width, self.height, self.format, self.channel_name
        )
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        vec![vec![
            self.width as usize,
            self.height as usize,
            self.channels as usize,
        ]]
    }
}
