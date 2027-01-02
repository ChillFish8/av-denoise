use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use av_denoise_core::{
    ChromaLayout,
    DenoisingMode,
    DevicePlane,
    EdgePadding,
    Engine,
    EngineTiming,
    GpuClient,
    GrainChunks,
    IndexedGrainChunks,
    PassTimings,
    PlaneSource,
    WindowSpan,
};

use crate::host::{ChannelIntent, DenoiserOptions, HostDenoiser, MAX_PENDING};

fn create_temporal_luma_denoiser() -> HostDenoiser {
    let options = DenoiserOptions::builder()
        .intent(ChannelIntent::Luma)
        .chroma(ChromaLayout::Gray)
        .mode(DenoisingMode::Temporal { radius: 1 })
        .build();
    let accelerator = crate::testing::test_accelerator();
    let device = crate::testing::test_device();
    HostDenoiser::create(&[accelerator], &device, 16, 16, options).expect("denoiser construction failed")
}

#[test]
fn flush_into_reuses_plane_capacities_and_excludes_sink_time_from_submit() {
    let frame_count = 3_usize;
    let plane_bytes = 16 * 16;
    let frames: Vec<Vec<u8>> = (0..frame_count)
        .map(|idx| vec![40_u8.wrapping_add(idx as u8 * 30); plane_bytes])
        .collect();

    let mut reference = create_temporal_luma_denoiser();
    for frame in &frames {
        reference.push(&[frame]).expect("reference push");
    }
    let mut expected = Vec::new();
    reference
        .flush(|planes| expected.push(planes))
        .expect("reference flush");
    assert_eq!(expected.len(), frame_count);

    let mut denoiser = create_temporal_luma_denoiser();
    for frame in &frames {
        denoiser.push(&[frame]).expect("push");
    }

    let mut pool: VecDeque<Vec<Vec<u8>>> = (0..frame_count)
        .map(|_| vec![Vec::with_capacity(plane_bytes)])
        .collect();
    let expected_ptrs: Vec<*const u8> = pool.iter().map(|bufs| bufs[0].as_ptr()).collect();

    let sleep_per_frame = Duration::from_millis(25);
    let total_sleep = sleep_per_frame * frame_count as u32;
    let mut actual = Vec::new();
    let mut actual_ptrs = Vec::new();

    denoiser
        .flush_into(
            || pool.pop_front().expect("pool has preallocated buffer"),
            |planes| {
                actual_ptrs.push(planes[0].as_ptr());
                actual.push(planes);
                thread::sleep(sleep_per_frame);
            },
        )
        .expect("flush_into");

    assert_eq!(actual.len(), frame_count);
    assert_eq!(actual, expected, "flush_into pixels must match flush exactly");
    assert_eq!(
        actual_ptrs, expected_ptrs,
        "flush_into must reuse pre-allocated plane pointers without reallocation"
    );

    let timing = denoiser.timing();
    assert!(
        timing.submit < total_sleep,
        "flush_into must exclude sink time from submit: submit={:?}, total_sleep={:?}",
        timing.submit,
        total_sleep
    );
}

struct RecordingFlushEngine {
    client: GpuClient,
    plane_bytes: usize,
    tail: usize,
    emitted_seq: u8,
    sink_calls: Arc<AtomicUsize>,
    sink_at_finish: Arc<AtomicUsize>,
}

impl Engine for RecordingFlushEngine {
    fn push(&mut self, _planes: &[DevicePlane<'_>]) -> Result<usize, av_denoise_core::Error> {
        Ok(1)
    }

    fn push_from(&mut self, _source: &mut dyn PlaneSource) -> Result<usize, av_denoise_core::Error> {
        Ok(1)
    }

    fn push_context(&mut self, _planes: &[DevicePlane<'_>]) -> Result<(), av_denoise_core::Error> {
        Ok(())
    }

    fn emit_into(&mut self, planes: &[DevicePlane<'_>]) -> Result<(), av_denoise_core::Error> {
        let tag = self.emitted_seq;
        self.emitted_seq = self.emitted_seq.wrapping_add(1);
        let payload = vec![tag; self.plane_bytes];
        self.client.upload_into(planes[0].buffer(), &payload)?;
        Ok(())
    }

    fn emit_discard(&mut self) -> Result<(), av_denoise_core::Error> {
        self.emitted_seq = self.emitted_seq.wrapping_add(1);
        Ok(())
    }

    fn finish(&mut self) -> Result<usize, av_denoise_core::Error> {
        let calls = self.sink_calls.load(Ordering::SeqCst);
        self.sink_at_finish.store(calls, Ordering::SeqCst);
        Ok(self.tail)
    }

    fn reset(&mut self) {}

    fn window_span(&self) -> WindowSpan {
        WindowSpan {
            behind: 0,
            ahead: 0,
            edges: EdgePadding::Repeat,
        }
    }

    fn max_held_frames(&self) -> usize {
        0
    }

    fn drain_grain_chunks(&mut self) -> Result<GrainChunks, av_denoise_core::Error> {
        Ok(GrainChunks::default())
    }

    fn drain_indexed_grain_chunks(&mut self) -> Result<IndexedGrainChunks, av_denoise_core::Error> {
        Ok(IndexedGrainChunks::default())
    }

    fn discard_grain_chunks(&mut self) {}

    fn timing(&mut self) -> PassTimings {
        PassTimings {
            luma: Some(EngineTiming::default()),
            chroma: None,
        }
    }

    fn sample_device_time(&mut self, _every: u32) {}
}

#[test]
fn flush_starts_engine_finish_before_draining_in_flight_pending_in_fifo_order() {
    let plane_bytes = 16 * 16;
    let dummy_frame = vec![0_u8; plane_bytes];

    for tail in [2_usize, 0_usize] {
        let mut denoiser = create_temporal_luma_denoiser();
        let sink_calls = Arc::new(AtomicUsize::new(0));
        let sink_at_finish = Arc::new(AtomicUsize::new(usize::MAX));
        let engine = RecordingFlushEngine {
            client: denoiser.client.clone(),
            plane_bytes,
            tail,
            emitted_seq: 0,
            sink_calls: Arc::clone(&sink_calls),
            sink_at_finish: Arc::clone(&sink_at_finish),
        };
        denoiser.engine = Box::new(engine);

        for _ in 0..MAX_PENDING {
            denoiser.push(&[&dummy_frame]).expect("push pending frame");
        }
        assert_eq!(denoiser.pending.len(), MAX_PENDING);

        let mut received_tags: Vec<u8> = Vec::new();
        denoiser
            .flush(|planes| {
                sink_calls.fetch_add(1, Ordering::SeqCst);
                let tag = planes[0][0];
                assert!(
                    planes[0].iter().all(|&byte| byte == tag),
                    "output plane corrupted during pipelined flush (tail={tail})"
                );
                received_tags.push(tag);
            })
            .expect("flush succeeds");

        assert_eq!(
            sink_at_finish.load(Ordering::SeqCst),
            0,
            "engine.finish() must run before any pre-flush frame is drained to sink (tail={tail})"
        );
        let expected_tags: Vec<u8> = (0..(MAX_PENDING + tail) as u8).collect();
        assert_eq!(
            received_tags, expected_tags,
            "frames must be emitted in strict FIFO order (tail={tail})"
        );
        assert_eq!(
            denoiser.next_output, 0,
            "next_output must reset to 0 after flush (tail={tail})"
        );
    }
}
