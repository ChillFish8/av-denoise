use std::cell::RefCell;

use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError};
use av_denoise_core::bench_api::motion_pass::CutFlagsWords;
use av_denoise_core::bench_api::motion_pass_run_gpu::{BenchCutFlags, BenchPassRun};

use super::{HEIGHT, PAN, WIDTH, grained_plane, measure_or_report};

pub fn run_all(gpu: &GpuClient) {
    let launch = cut_launch(gpu);
    measure_or_report("pass_cut_flags", gpu, launch);

    let cube_threads = gpu.properties().max_workgroup_size[0].min(256);
    let launch = run_launch(gpu, cube_threads);
    measure_or_report("pass_run_centre", gpu, launch);
}

fn cut_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let words = CutFlagsWords::synthetic(WIDTH, HEIGHT);
    let flags = BenchCutFlags::new(gpu, &words)?;

    let launch = move |gpu: &GpuClient| flags.run(gpu);

    Ok(launch)
}

fn run_frames() -> [Vec<f32>; 2] {
    let still = grained_plane(0, 1);
    let moved = grained_plane(PAN, 2);

    [still, moved]
}

fn run_launch(
    gpu: &GpuClient,
    cube_threads: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let [still, moved] = run_frames();
    let frames = [still.as_slice(), moved.as_slice()];
    let built = BenchPassRun::new(gpu, WIDTH, HEIGHT, &frames, cube_threads);
    let run = built.map_err(|error| GpuError::Backend(error.to_string()))?;
    let run = RefCell::new(run);

    let launch = move |gpu: &GpuClient| {
        let mut pass = run.borrow_mut();
        let launched = pass.launch(gpu);
        launched.map_err(|error| GpuError::Backend(error.to_string()))
    };

    Ok(launch)
}
