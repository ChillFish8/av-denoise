use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use av_denoise_core::{
    DenoisingMode,
    DevicePlane,
    EdgePadding,
    Engine,
    EngineTiming,
    GrainChunks,
    IndexedGrainChunks,
    PassTimings,
    PlaneSource,
    WindowSpan,
};

use super::denoiser::{frame, luma_denoiser};
use crate::host::DenoiserError;

struct CountingDiscardEngine {
    ready_per_push: usize,
    tail_frames: usize,
    discard_emits: Arc<AtomicUsize>,
    finish_calls: Arc<AtomicUsize>,
}

impl Engine for CountingDiscardEngine {
    fn push(&mut self, _planes: &[DevicePlane<'_>]) -> Result<usize, av_denoise_core::Error> {
        Ok(self.ready_per_push)
    }

    fn push_from(&mut self, _source: &mut dyn PlaneSource) -> Result<usize, av_denoise_core::Error> {
        Ok(self.ready_per_push)
    }

    fn push_context(&mut self, _planes: &[DevicePlane<'_>]) -> Result<(), av_denoise_core::Error> {
        Ok(())
    }

    fn emit_into(&mut self, _planes: &[DevicePlane<'_>]) -> Result<(), av_denoise_core::Error> {
        Ok(())
    }

    fn emit_discard(&mut self) -> Result<(), av_denoise_core::Error> {
        self.discard_emits.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn finish(&mut self) -> Result<usize, av_denoise_core::Error> {
        self.finish_calls.fetch_add(1, Ordering::SeqCst);
        Ok(self.tail_frames)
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
fn push_discard_and_flush_discard_enforce_poison_and_pending_guards() {
    let mut denoiser = luma_denoiser(DenoisingMode::Spacial);
    let discard_emits = Arc::new(AtomicUsize::new(0));
    let finish_calls = Arc::new(AtomicUsize::new(0));
    denoiser.engine = Box::new(CountingDiscardEngine {
        ready_per_push: 1,
        tail_frames: 2,
        discard_emits: Arc::clone(&discard_emits),
        finish_calls: Arc::clone(&finish_calls),
    });

    let plane = frame(16, 16);

    // Normal push leaves one unread output in `pending`; push_discard must reject with QueueFull.
    denoiser.push(&[&plane]).expect("normal push succeeds");
    assert_eq!(denoiser.pending.len(), 1);
    let mixed = denoiser.push_discard(&[&plane]);
    assert!(
        matches!(mixed, Err(DenoiserError::QueueFull)),
        "push_discard must reject when normal-mode pending outputs exist, got {mixed:?}"
    );
    assert!(!denoiser.poisoned, "QueueFull must not poison the denoiser");

    // flush_discard drains pre-existing pending, calls finish(), and emits tail via emit_discard.
    denoiser.flush_discard().expect("flush_discard succeeds");
    assert!(denoiser.pending.is_empty());
    assert_eq!(finish_calls.load(Ordering::SeqCst), 1);
    assert_eq!(discard_emits.load(Ordering::SeqCst), 2);

    // Clean discard-mode push + flush advances ready and tail frames with zero pending outputs.
    denoiser.push_discard(&[&plane]).expect("push_discard succeeds");
    assert!(denoiser.pending.is_empty());
    assert_eq!(discard_emits.load(Ordering::SeqCst), 3);

    denoiser.flush_discard().expect("second flush_discard succeeds");
    assert_eq!(finish_calls.load(Ordering::SeqCst), 2);
    assert_eq!(discard_emits.load(Ordering::SeqCst), 5);

    // Poisoned denoiser rejects both push_discard and flush_discard.
    denoiser.poisoned = true;
    assert!(matches!(
        denoiser.push_discard(&[&plane]),
        Err(DenoiserError::Poisoned)
    ));
    assert!(matches!(denoiser.flush_discard(), Err(DenoiserError::Poisoned)));
}
