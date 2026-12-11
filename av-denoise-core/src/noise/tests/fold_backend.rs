use crate::noise::derived::DerivedValues;
use crate::noise::fold::NoiseSettings;
use crate::noise::history::WindowBounds;
use crate::noise::snapshot::NoiseSnapshot;
use crate::noise::spatial::RESULTS_PER_SLOT;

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
