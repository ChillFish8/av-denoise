use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::engine::align::StorageAlign;
use crate::noise::derived::DerivedValues;
use crate::noise::fold::NoiseSettings;
use crate::noise::history::WindowBounds;
use crate::noise::reading::READING_WORDS;
use crate::noise::snapshot::NoiseSnapshot;
use crate::noise::spatial::RESULTS_PER_SLOT;
use crate::noise::state::{NoiseShape, NoiseState};
use crate::tune::tests::runtime::test_client;

/// The plane, ring and settings one test noise stream folds with.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FoldSetup {
    /// The plane width, which sets the Immerkær scale.
    pub(crate) width: u32,
    /// The plane height, which sets the Immerkær scale.
    pub(crate) height: u32,
    /// The channels of the plane.
    pub(crate) channels: u32,
    /// The ring slots each reading passes through. Half of them, rounded down, is the temporal
    /// radius that sizes the history.
    pub(crate) ring_frames: u32,
    /// The reading and fold settings.
    pub(crate) settings: NoiseSettings,
    /// The derived values before the first fold, which the starting offset tables come from.
    pub(crate) initial: DerivedValues,
}

impl FoldSetup {
    pub(crate) fn temporal_radius(&self) -> u32 {
        self.ring_frames / 2
    }
}

/// What a stream's folds have written, read back.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FoldOutput {
    /// The stream state and the derived values.
    pub(crate) snapshot: NoiseSnapshot,
    /// The spatial offset table, `None` without tables.
    pub(crate) spatial: Option<Vec<f32>>,
    /// The pilot offset table, `None` without tables.
    pub(crate) pilot: Option<Vec<f32>>,
}

/// One test noise stream's history and window folds, on one backend.
pub(crate) trait FoldBackend {
    /// Records the reading words `reading` and the Immerkær abs `sums` as stream frame `frame`.
    fn record(&mut self, frame: u32, reading: &[f32], sums: [f32; RESULTS_PER_SLOT]);

    /// Starts a new stream, so later folds read only frames recorded after it.
    fn reset(&mut self);

    /// Folds the recorded frames `bounds` names.
    fn fold(&mut self, bounds: WindowBounds);

    /// Reads back everything the folds have written.
    fn read(&self) -> FoldOutput;
}

/// Builds a [FoldBackend] for `setup` on one backend.
pub(crate) type FoldMaker = fn(FoldSetup) -> Box<dyn FoldBackend>;

impl FoldBackend for Box<dyn FoldBackend> {
    fn record(&mut self, frame: u32, reading: &[f32], sums: [f32; RESULTS_PER_SLOT]) {
        self.as_mut().record(frame, reading, sums);
    }

    fn reset(&mut self) {
        self.as_mut().reset();
    }

    fn fold(&mut self, bounds: WindowBounds) {
        self.as_mut().fold(bounds);
    }

    fn read(&self) -> FoldOutput {
        self.as_ref().read()
    }
}

/// The CubeCL [FoldBackend], a noise state fed through its own reading ring.
pub(crate) struct CubeclFold {
    /// The client the state runs on.
    pub(crate) client: Client,
    /// The noise state whose history and folds the stream runs.
    pub(crate) state: NoiseState,
    /// The ring slots.
    ring_frames: u32,
    /// The reading words of every ring slot, slot after slot.
    ring: Vec<f32>,
    /// The Immerkær abs sums of every ring slot.
    sums: Vec<[f32; RESULTS_PER_SLOT]>,
}

impl CubeclFold {
    pub(crate) fn new(setup: FoldSetup) -> Self {
        let client = test_client();
        let shape = NoiseShape {
            width: setup.width,
            height: setup.height,
            channels: setup.channels,
            frames: setup.ring_frames,
            ring_radius: setup.temporal_radius(),
            temporal: true,
            align: StorageAlign::from_client(&client),
        };
        let state = NoiseState::new(&client, shape, setup.settings, setup.initial);
        let slots = setup.ring_frames as usize;

        Self {
            client,
            state,
            ring_frames: setup.ring_frames,
            ring: vec![0.0; slots * READING_WORDS as usize],
            sums: vec![[0.0; RESULTS_PER_SLOT]; slots],
        }
    }

    fn read_words(&self, handle: &Handle) -> Vec<f32> {
        let bytes = self
            .client
            .read_one(handle.clone())
            .expect("the buffer reads back");
        f32::from_bytes(&bytes).to_vec()
    }
}

impl FoldBackend for CubeclFold {
    fn record(&mut self, frame: u32, reading: &[f32], sums: [f32; RESULTS_PER_SLOT]) {
        let slot = frame % self.ring_frames;
        let start = slot as usize * READING_WORDS as usize;
        let end = start + READING_WORDS as usize;
        self.ring[start..end].copy_from_slice(reading);
        self.sums[slot as usize] = sums;

        self.state.set_reading_words_for_test(&self.ring, &self.sums);
        self.state.record_reading(slot, frame);

        let recorded = self.state.stream_frame_count();
        assert_eq!(recorded, frame + 1, "one recorded frame per push");
    }

    fn reset(&mut self) {
        self.state.reset_stream();
    }

    fn fold(&mut self, bounds: WindowBounds) {
        let queued = self.state.queue_window_fold(bounds);
        queued.expect("the window fold queues");
    }

    fn read(&self) -> FoldOutput {
        let snapshot = self.state.snapshot().expect("the snapshot reads back");
        let spatial = self.state.spatial_offsets();
        let pilot = self.state.pilot_offsets();

        FoldOutput {
            snapshot,
            spatial: spatial.map(|handle| self.read_words(handle)),
            pilot: pilot.map(|handle| self.read_words(handle)),
        }
    }
}

pub(crate) fn cubecl_fold(setup: FoldSetup) -> Box<dyn FoldBackend> {
    let backend = CubeclFold::new(setup);
    Box::new(backend)
}
