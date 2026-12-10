use av_denoise_core::bench_api::MAX_GRID_1D;
use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::kernels::gpu_copy;
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::compare_or_report;
use crate::kernels::{BLOCK_1D, CHANNELS, HEIGHT, WIDTH, block_sync, make_synthetic_frame};

/// Slots in the benched frame ring.
const RING_SLOTS: u32 = 3;

/// The slot each copy reads.
const SOURCE_SLOT: u32 = 2;

/// The slot each copy writes.
const TARGET_SLOT: u32 = 0;

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    for &(channels, _) in CHANNELS {
        let bench = SlotCopyBench {
            client: cubecl.clone(),
            channels,
        };
        let launch = slot_copy_launch(gpu, channels);
        compare_or_report(cubecl, &bench, gpu, launch);
    }
}

/// Values in one 1080p frame of `channels` channels.
fn frame_len(channels: u32) -> u32 {
    WIDTH * HEIGHT * channels
}

/// A ring of [RING_SLOTS] synthetic 1080p frames.
fn ring_values(channels: u32) -> Vec<f32> {
    let frame = make_synthetic_frame(WIDTH, HEIGHT, channels);

    frame.repeat(RING_SLOTS as usize)
}

/// One rust-gpu `copy_range` of slot [SOURCE_SLOT] into slot [TARGET_SLOT] of one ring.
fn slot_copy_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let values = ring_values(channels);
    let ring = gpu.upload(&values)?;
    let slot_bytes = u64::from(frame_len(channels)) * WORD_BYTES;
    let source_offset = u64::from(SOURCE_SLOT) * slot_bytes;
    let target_offset = u64::from(TARGET_SLOT) * slot_bytes;

    let launch = move |gpu: &GpuClient| {
        let source = ring.range(source_offset, slot_bytes);
        let target = ring.range(target_offset, slot_bytes);
        gpu.copy_range(source, target)
    };

    Ok(launch)
}

/// One CubeCL `gpu_copy` of slot [SOURCE_SLOT] into slot [TARGET_SLOT] of one ring, on the
/// production grid.
struct SlotCopyBench {
    /// The CubeCL client the copy runs on.
    client: Client,
    /// The number of interleaved channels, 1 for luma or 2 for chroma.
    channels: u32,
}

impl Benchmark for SlotCopyBench {
    type Input = Handle;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let values = ring_values(self.channels);
        let bytes = f32::as_bytes(&values);

        self.client.create_from_slice(bytes)
    }

    fn execute(&self, ring: Self::Input) -> Result<(), String> {
        let length = frame_len(self.channels);
        let ring_len = (length * RING_SLOTS) as usize;
        let grid = length.div_ceil(BLOCK_1D).min(MAX_GRID_1D);
        let total_threads = grid * BLOCK_1D;
        let cube_count = CubeCount::new_1d(grid);
        let cube_dim = CubeDim::new_1d(BLOCK_1D);

        unsafe {
            let source_arg = BufferArg::from_raw_parts(ring.clone(), ring_len);
            let target_arg = BufferArg::from_raw_parts(ring, ring_len);

            gpu_copy::launch_unchecked(
                &self.client,
                cube_count,
                cube_dim,
                source_arg,
                target_arg,
                SOURCE_SLOT * length,
                TARGET_SLOT * length,
                length,
                total_threads,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        format!("copy_range/slot_1080p_c{}", self.channels)
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}
