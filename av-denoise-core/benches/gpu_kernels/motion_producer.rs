use std::cell::RefCell;
use std::sync::{Arc, Mutex};

use av_denoise_core::SampleFormat;
use av_denoise_core::bench_api::CubePlane;
use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError};
use av_denoise_core::bench_api::motion::PairModelProducer;
use av_denoise_core::bench_api::motion_producer_gpu::BenchProducer;
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::compare_or_report;
use crate::kernels::pass_search::{PAN, grained_plane};
use crate::kernels::{HEIGHT, WIDTH, block_sync};

/// The model ring depth of the producer rows.
const RING_DEPTH: u32 = 8;

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    let bench = ProducerPushBench {
        client: cubecl.clone(),
    };
    let launch = push_launch(gpu);
    compare_or_report(cubecl, &bench, gpu, launch);
}

/// The two grained 1080p frames, [PAN] pixels apart, that the producer cycles through.
fn producer_frames() -> [Vec<f32>; 2] {
    let still = grained_plane(0, 1);
    let moved = grained_plane(PAN, 2);

    [still, moved]
}

/// One rust-gpu producer push per launch, each the next frame of the stream.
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

/// The CubeCL producer and the frames it cycles through.
struct ProducerFixture {
    /// The producer, fitting into its own ring.
    producer: PairModelProducer,
    /// The luma planes the stream cycles through.
    frames: [Handle; 2],
    /// The stream frame the last launch pushed.
    frame: u32,
}

impl ProducerFixture {
    /// Queues the push of the current stream frame.
    fn push(&mut self) -> Result<(), String> {
        let index = self.frame as usize % self.frames.len();
        let plane = CubePlane::new(&self.frames[index], WIDTH, HEIGHT);
        let pushed = self.producer.push(&plane, self.frame);

        pushed.map_err(|error| error.to_string())
    }
}

/// One CubeCL producer push per launch at 1080p, each the next frame of the stream.
///
/// Each push builds the frame's pyramid, runs the deep match and the first fit, composes the
/// prediction, then runs the refit match and the last fit.
struct ProducerPushBench {
    /// The CubeCL client the producer runs on.
    client: Client,
}

impl Benchmark for ProducerPushBench {
    type Input = Arc<Mutex<ProducerFixture>>;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let [still, moved] = producer_frames();
        let still_bytes = f32::as_bytes(&still);
        let moved_bytes = f32::as_bytes(&moved);
        let still_handle = self.client.create_from_slice(still_bytes);
        let moved_handle = self.client.create_from_slice(moved_bytes);
        let producer = PairModelProducer::new(&self.client, WIDTH, HEIGHT, SampleFormat::F32, RING_DEPTH);

        let mut fixture = ProducerFixture {
            producer,
            frames: [still_handle, moved_handle],
            frame: 0,
        };
        let pushed = fixture.push();
        pushed.expect("the first frame pushes");

        let shared = Mutex::new(fixture);

        Arc::new(shared)
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let mut fixture = input.lock().map_err(|error| error.to_string())?;
        fixture.frame += 1;

        fixture.push()
    }

    fn name(&self) -> String {
        "producer_push".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}
