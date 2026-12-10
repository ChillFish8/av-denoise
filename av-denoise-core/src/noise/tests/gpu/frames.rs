use super::noise_stream::{GpuNoiseStream, STREAM_THREADS};
use crate::gpu::tests::stream::{FrameRing, RingSlot};
use crate::noise::fold::NoiseSettings;
use crate::noise::history::WindowBounds;
use crate::noise::snapshot::NoiseSnapshot;
use crate::noise::spatial::RESULTS_PER_SLOT;
use crate::noise::tests::frames::{
    EDGES,
    GpuSlot,
    Plane,
    RADIUS,
    ReadingStream,
    TEXTURE,
    check_clip,
    check_runs_are_byte_identical,
    check_synthetic_streams,
};
use crate::testing::test_gpu_client;

/// A rust-gpu noise stream over a ring of `2 * radius + 1` slots that reads every pushed frame.
struct RustGpuReadings {
    /// The stream the frames are read on.
    stream: GpuNoiseStream,
    /// The host copy of the input ring, uploaded whole on every push.
    ring: FrameRing,
}

/// Opens a [RustGpuReadings].
pub(super) fn open_rust_gpu(plane: Plane, settings: NoiseSettings) -> Box<dyn ReadingStream> {
    let client = test_gpu_client();
    let frames = 2 * RADIUS + 1;
    let stream = GpuNoiseStream::new(&client, plane, frames, settings, STREAM_THREADS);
    let stream = stream.expect("the stream builds");
    let frame_len = plane.frame_len();
    let ring = FrameRing::new(frames, frame_len);

    Box::new(RustGpuReadings { stream, ring })
}

impl ReadingStream for RustGpuReadings {
    fn plane(&self) -> Plane {
        self.stream.plane()
    }

    fn queue_frame(&mut self, frame: &[f32]) -> u32 {
        let RingSlot { slot, previous } = self.ring.push(frame);
        let samples = self.ring.samples();
        self.stream.upload_input(samples).expect("the ring uploads");

        let queued = match previous {
            Some(previous) => self.stream.queue_still_stats(slot, previous),
            None => self.stream.queue_lone_stats(slot),
        };
        queued.expect("the stats queue");
        self.stream.queue_reading(slot).expect("the reading queues");

        slot
    }

    fn read_gpu(&self, slot: u32) -> GpuSlot {
        let reading = self.stream.read_reading(slot);
        let block_flags = self.stream.read_block_flags();

        GpuSlot { reading, block_flags }
    }

    fn read_slot_stats(&self, slot: u32) -> (Vec<f32>, [f32; RESULTS_PER_SLOT], Vec<f32>) {
        self.stream.read_slot_stats(slot)
    }

    fn record_reading(&mut self, slot: u32, frame: u32) {
        self.stream
            .record_reading(slot, frame)
            .expect("the reading records");
    }

    fn queue_window_fold(&mut self, bounds: WindowBounds) {
        self.stream
            .queue_window_fold(bounds)
            .expect("the window fold queues");
    }

    fn snapshot(&self) -> NoiseSnapshot {
        self.stream.snapshot()
    }

    fn sync(&self) {
        self.stream.sync();
    }
}

#[test]
fn synthetic_streams_agree_with_the_host_reading_on_rust_gpu() {
    check_synthetic_streams(&open_rust_gpu);
}

#[test]
fn texture_agrees_with_the_host_reading_on_rust_gpu() {
    check_clip(&open_rust_gpu, TEXTURE, "texture");
}

#[test]
fn edges_agrees_with_the_host_reading_on_rust_gpu() {
    check_clip(&open_rust_gpu, EDGES, "edges");
}

#[test]
fn the_per_slot_path_is_byte_identical_across_runs_on_rust_gpu() {
    check_runs_are_byte_identical(&open_rust_gpu);
}
