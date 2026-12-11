use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError, WORD_BYTES};

use super::{CHANNELS, HEIGHT, WIDTH, make_synthetic_frame, measure_or_report};

/// Slots in the benched frame ring.
const RING_SLOTS: u32 = 3;

/// The slot each copy reads.
const SOURCE_SLOT: u32 = 2;

/// The slot each copy writes.
const TARGET_SLOT: u32 = 0;

pub fn run_all(gpu: &GpuClient) {
    for &(channels, _) in CHANNELS {
        let name = format!("copy_range/slot_1080p_c{channels}");
        let launch = slot_copy_launch(gpu, channels);
        measure_or_report(&name, gpu, launch);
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
