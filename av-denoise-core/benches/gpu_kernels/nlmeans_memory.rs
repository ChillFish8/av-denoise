use av_denoise_core::bench_api::MAX_GRID_1D;
use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError};
use av_denoise_core::bench_api::kernels::gpu_cast_f16;
use av_denoise_core::bench_api::nlmeans_gpu::cast_slot_f16;
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::compare_or_report;
use crate::kernels::{BLOCK_1D, block_sync, make_synthetic_frame};

/// Slots in the benched rings.
const RING_SLOTS: u32 = 5;

/// The slot each cast writes.
const TARGET_SLOT: u32 = 2;

/// The bytes of one f16 value.
const HALF_BYTES: u64 = size_of::<half::f16>() as u64;

/// The frame size and channel count of one benched cast.
#[derive(Debug, Clone, Copy)]
struct CastShape {
    /// The frame width in pixels.
    width: u32,
    /// The frame height in pixels.
    height: u32,
    /// The number of interleaved channels, 1 for luma or 2 for chroma.
    channels: u32,
}

impl CastShape {
    /// Values in one frame.
    fn frame_len(&self) -> u32 {
        self.width * self.height * self.channels
    }

    /// A ring of [RING_SLOTS] synthetic frames.
    fn ring_values(&self) -> Vec<f32> {
        let frame = make_synthetic_frame(self.width, self.height, self.channels);

        frame.repeat(RING_SLOTS as usize)
    }

    /// The bytes of an f16 ring of [RING_SLOTS] frames.
    fn half_ring_bytes(&self) -> u64 {
        let ring_len = u64::from(self.frame_len()) * u64::from(RING_SLOTS);

        ring_len * HALF_BYTES
    }
}

/// The benched cast shapes, 1080p luma and 540p chroma.
const CAST_SHAPES: [CastShape; 2] = [
    CastShape {
        width: 1920,
        height: 1080,
        channels: 1,
    },
    CastShape {
        width: 960,
        height: 540,
        channels: 2,
    },
];

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    for shape in CAST_SHAPES {
        let bench = CastF16Bench {
            client: cubecl.clone(),
            shape,
        };
        let launch = cast_launch(gpu, shape);
        compare_or_report(cubecl, &bench, gpu, launch);
    }
}

/// One rust-gpu [cast_slot_f16] of slot [TARGET_SLOT].
fn cast_launch(
    gpu: &GpuClient,
    shape: CastShape,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let values = shape.ring_values();
    let source = gpu.upload(&values)?;
    let target_bytes = shape.half_ring_bytes();
    let target = gpu.alloc(target_bytes)?;
    let length = shape.frame_len();
    let offset = TARGET_SLOT * length;

    let launch = move |gpu: &GpuClient| cast_slot_f16(gpu, &source, &target, offset, length);

    Ok(launch)
}

/// The two rings one CubeCL cast reads and writes.
#[derive(Clone)]
struct CastRings {
    /// The f32 ring.
    source: Handle,
    /// The f16 ring.
    target: Handle,
}

/// One CubeCL `gpu_cast_f16` of slot [TARGET_SLOT], on the production grid.
struct CastF16Bench {
    /// The CubeCL client the cast runs on.
    client: Client,
    /// The frame the cast covers.
    shape: CastShape,
}

impl Benchmark for CastF16Bench {
    type Input = CastRings;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let values = self.shape.ring_values();
        let bytes = f32::as_bytes(&values);
        let source = self.client.create_from_slice(bytes);
        let target_bytes = self.shape.half_ring_bytes() as usize;
        let target = self.client.empty(target_bytes);

        CastRings { source, target }
    }

    fn execute(&self, rings: Self::Input) -> Result<(), String> {
        let length = self.shape.frame_len();
        let ring_len = (length * RING_SLOTS) as usize;
        let grid = length.div_ceil(BLOCK_1D).min(MAX_GRID_1D);
        let total_threads = grid * BLOCK_1D;
        let cube_count = CubeCount::new_1d(grid);
        let cube_dim = CubeDim::new_1d(BLOCK_1D);

        unsafe {
            let source_arg = BufferArg::from_raw_parts(rings.source, ring_len);
            let target_arg = BufferArg::from_raw_parts(rings.target, ring_len);

            gpu_cast_f16::launch_unchecked(
                &self.client,
                cube_count,
                cube_dim,
                source_arg,
                target_arg,
                TARGET_SLOT * length,
                length,
                total_threads,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        let rows = self.shape.height;
        let channels = self.shape.channels;
        format!("cast_f16/{rows}p_c{channels}")
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}
