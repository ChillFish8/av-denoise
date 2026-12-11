use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError};
use av_denoise_core::bench_api::nlmeans_gpu::cast_slot_f16;

use super::{make_synthetic_frame, measure_or_report};

const RING_SLOTS: u32 = 5;
const TARGET_SLOT: u32 = 2;
const HALF_BYTES: u64 = size_of::<half::f16>() as u64;

#[derive(Debug, Clone, Copy)]
struct CastShape {
    width: u32,
    height: u32,
    channels: u32,
}

impl CastShape {
    fn frame_len(&self) -> u32 {
        self.width * self.height * self.channels
    }

    fn ring_values(&self) -> Vec<f32> {
        let frame = make_synthetic_frame(self.width, self.height, self.channels);

        frame.repeat(RING_SLOTS as usize)
    }

    fn half_ring_bytes(&self) -> u64 {
        let ring_len = u64::from(self.frame_len()) * u64::from(RING_SLOTS);

        ring_len * HALF_BYTES
    }
}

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

pub fn run_all(gpu: &GpuClient) {
    for shape in CAST_SHAPES {
        let rows = shape.height;
        let channels = shape.channels;
        let name = format!("cast_f16/{rows}p_c{channels}");
        let launch = cast_launch(gpu, shape);
        measure_or_report(&name, gpu, launch);
    }
}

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
