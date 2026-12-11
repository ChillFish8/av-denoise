use std::cell::RefCell;

use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError};
use av_denoise_core::bench_api::motion_producer_gpu::BenchProducer;

use super::{HEIGHT, PAN, WIDTH, grained_plane, measure_or_report};

/// The model ring depth of the producer rows.
const RING_DEPTH: u32 = 8;

pub fn run_all(gpu: &GpuClient) {
    let launch = push_launch(gpu);
    measure_or_report("producer_push", gpu, launch);
}

fn producer_frames() -> [Vec<f32>; 2] {
    let still = grained_plane(0, 1);
    let moved = grained_plane(PAN, 2);

    [still, moved]
}

fn push_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let [still, moved] = producer_frames();
    let frames = [still.as_slice(), moved.as_slice()];
    let producer = BenchProducer::new(gpu, WIDTH, HEIGHT, &frames, RING_DEPTH)?;
    let producer = RefCell::new(producer);

    let launch = move |gpu: &GpuClient| {
        let mut producer = producer.borrow_mut();
        producer.launch(gpu)
    };

    Ok(launch)
}
