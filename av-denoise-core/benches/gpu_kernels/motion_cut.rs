use std::cell::RefCell;
use std::sync::{Arc, Mutex};

use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError};
use av_denoise_core::bench_api::motion_pass::{PassCutKind, PassRunFixture};
use av_denoise_core::bench_api::motion_pass_run_gpu::{BenchCutFlags, BenchPassRun};
use av_denoise_core::bench_api::noise_select::resolve_cube_threads;
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;

use super::compare_or_report;
use crate::kernels::pass_search::{PAN, PassCutBench, grained_plane};
use crate::kernels::{HEIGHT, WIDTH, block_sync};

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    let cut_bench = PassCutBench {
        client: cubecl.clone(),
        kind: PassCutKind::Flags,
    };
    let launch = cut_launch(gpu, &cut_bench);
    compare_or_report(cubecl, &cut_bench, gpu, launch);

    let run_bench = PassRunBench {
        client: cubecl.clone(),
    };
    let cube_threads = resolve_cube_threads(cubecl);
    let launch = run_launch(gpu, cube_threads);
    compare_or_report(cubecl, &run_bench, gpu, launch);
}

/// The rust-gpu cut flags over the pair cache the CubeCL row reads.
fn cut_launch(
    gpu: &GpuClient,
    bench: &PassCutBench,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let fixture = bench.prepare();
    let read = fixture.flags_words(&bench.client);
    let words = read.expect("read the cut fixture's pair cache");
    let flags = BenchCutFlags::new(gpu, &words)?;

    let launch = move |gpu: &GpuClient| flags.run(gpu);

    Ok(launch)
}

/// The two grained 1080p frames, [PAN] pixels apart, that the pass run cycles through.
fn run_frames() -> [Vec<f32>; 2] {
    let still = grained_plane(0, 1);
    let moved = grained_plane(PAN, 2);

    [still, moved]
}

/// One rust-gpu `run_centre` per launch, each on the next centre of the stream.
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

/// One CubeCL `run_centre` per launch, in production order, at radius 2 over 1080p frames.
///
/// Each centre blurs one new frame, measures one new adjacent pair, flags cuts and runs every lag.
struct PassRunBench {
    /// The CubeCL client the pass runs on.
    client: Client,
}

impl Benchmark for PassRunBench {
    type Input = Arc<Mutex<PassRunFixture>>;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let [still, moved] = run_frames();
        let frames = [still.as_slice(), moved.as_slice()];
        let built = PassRunFixture::new(&self.client, WIDTH, HEIGHT, &frames);
        let fixture = built.expect("the motion pass builds");

        let shared = Mutex::new(fixture);

        Arc::new(shared)
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let mut fixture = input.lock().map_err(|error| error.to_string())?;
        let launched = fixture.launch(&self.client);

        launched.map_err(|error| error.to_string())
    }

    fn name(&self) -> String {
        "pass_run_centre".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}
