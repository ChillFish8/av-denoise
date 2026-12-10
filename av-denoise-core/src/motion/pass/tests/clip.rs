use cubecl::prelude::*;
use cubecl::server::Handle;

use super::levels::{gpu_guide, read_f32, read_i32, upload};
use super::reference::{Affine, Plane, VectorField};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::{LevelSpec, PassParams};
use crate::motion::pass::ring::PAIR_STATS_WORDS;
use crate::motion::pass::run::{MotionPass, WindowFrames};
use crate::testing::test_client;

/// The ring depth of the tests, short enough that centres share slots.
pub(crate) const RING_DEPTH: u32 = 3;

/// The stats word holding the cut flag.
pub(crate) const CUT_WORD: usize = 4;

/// The frames of one centre's window and the camera models its pass reads.
pub(crate) struct CameraWindow<'a> {
    /// The index of the first frame of the window.
    pub first: u64,
    /// The consecutive frames the window holds from `first`.
    pub frames: u32,
    /// The model of each lag of the window, oldest first.
    pub lag_models: &'a [Affine],
    /// The model of each adjacent pair of the window, from the first pair on.
    pub step_models: &'a [Affine],
}

/// One backend's motion pass, as the shared pass tests drive it.
pub(crate) trait PassBackend {
    /// The backend's motion pass.
    type Pass;

    /// A pass over `width` by `height` frames reaching `reach` frames, whose ring holds
    /// [RING_DEPTH] centres.
    fn new_pass(&self, width: u32, height: u32, reach: u32, params: PassParams) -> Self::Pass;

    /// Uploads `plane` and adds it to `pass` as frame `frame`.
    fn add_frame(&self, pass: &mut Self::Pass, frame: u64, plane: &Plane);

    /// Runs the pass of `centre` over `window`.
    fn run_centre(
        &self,
        pass: &mut Self::Pass,
        centre: u64,
        window: &CameraWindow,
    ) -> Result<(), anyhow::Error>;

    /// Forgets every frame and pair `pass` holds.
    fn reset(&self, pass: &mut Self::Pass);

    /// Whether the ring of `pass` holds the lag from `centre` to `neighbour`.
    fn holds_lag(&self, pass: &Self::Pass, centre: u64, neighbour: u64) -> bool;

    /// Reads back every word of the ring of `pass`.
    fn read_ring(&self, pass: &Self::Pass) -> RingWords;

    /// Where the ring slice of `centre` and `lag` starts in each of the ring's buffers.
    fn slice_start(&self, pass: &Self::Pass, centre: u64, lag: i32) -> SliceStart;

    /// Reads back the ring slice of `centre` and `lag`, whose frames have the fine grid `grid`.
    fn read_slice(&self, pass: &Self::Pass, grid: &PassGrid, centre: u64, lag: i32) -> LagSlice {
        let ring = self.read_ring(pass);
        let start = self.slice_start(pass, centre, lag);

        LagSlice::from_ring(grid, &ring, &start)
    }

    /// The guide of `plane` at the blur of `level`, built on the backend.
    fn level_guide(&self, plane: &Plane, level: &LevelSpec) -> Plane;
}

/// One lag's ring slice, read back.
pub(crate) struct LagSlice {
    /// Each fine block's whole-pixel vector.
    pub field: VectorField,
    /// Each fine block's match cost.
    pub costs: Vec<f32>,
    /// Each fine block's sub-pixel offset.
    pub offsets: Vec<[f32; 2]>,
    /// The [PAIR_STATS_WORDS] stats words, the cut word read as a float.
    pub stats: Vec<f32>,
    /// The cut word.
    pub cut: u32,
}

impl LagSlice {
    /// The slice whose words start `start` bytes into each of the ring's buffers.
    pub(crate) fn from_ring(grid: &PassGrid, ring: &RingWords, start: &SliceStart) -> Self {
        let blocks = grid.blocks() as usize;
        let field_words = slice_words(&ring.vectors, start.vectors, blocks * 2);
        let field = VectorField::from_words(grid.blocks_x, grid.blocks_y, &field_words);
        let costs = slice_words(&ring.costs, start.costs, blocks);
        let offset_words = slice_words(&ring.offsets, start.vectors, blocks * 2);
        let (pairs, _) = offset_words.as_chunks::<2>();
        let stats = slice_words(&ring.stats, start.stats, PAIR_STATS_WORDS as usize);
        let cut = stats[CUT_WORD].to_bits();

        Self {
            field,
            costs,
            offsets: pairs.to_vec(),
            stats,
            cut,
        }
    }

    /// Every word of the slice, the vectors, offsets, costs and stats in turn.
    pub(crate) fn words(&self) -> Vec<u32> {
        let vector_bits = self.field.vectors.iter().flatten().map(|word| *word as u32);
        let offset_bits = self.offsets.iter().flatten().map(|value| value.to_bits());
        let cost_bits = self.costs.iter().map(|value| value.to_bits());
        let stats_bits = self.stats.iter().map(|value| value.to_bits());

        let mut words = Vec::new();
        words.extend(vector_bits);
        words.extend(offset_bits);
        words.extend(cost_bits);
        words.extend(stats_bits);

        words
    }
}

/// Every word of a pass ring's four buffers, read back.
pub(crate) struct RingWords {
    /// The whole-pixel vectors.
    pub vectors: Vec<i32>,
    /// The sub-pixel offsets, laid out as the vectors.
    pub offsets: Vec<f32>,
    /// The match costs.
    pub costs: Vec<f32>,
    /// The pair stats.
    pub stats: Vec<f32>,
}

/// Where one ring slice starts in each buffer, in bytes.
pub(crate) struct SliceStart {
    /// The start of the slice's vectors and offsets.
    pub vectors: usize,
    /// The start of the slice's costs.
    pub costs: usize,
    /// The start of the slice's stats.
    pub stats: usize,
}

/// The `count` words of a ring slice that starts `offset` bytes in.
fn slice_words<T: Copy>(words: &[T], offset: usize, count: usize) -> Vec<T> {
    let start = offset / size_of::<T>();

    words[start..start + count].to_vec()
}

/// Every word one centre's pass writes for `lags`, slice after slice.
pub(crate) fn centre_words<B: PassBackend>(
    backend: &B,
    pass: &B::Pass,
    grid: &PassGrid,
    centre: u64,
    lags: &[i32],
) -> Vec<u32> {
    let mut words = Vec::new();
    for lag in lags {
        let slice = backend.read_slice(pass, grid, centre, *lag);
        let slice_words = slice.words();
        words.extend(slice_words);
    }

    words
}

/// A clip of frames and the camera models every centre reads.
pub(crate) struct Clip<'a, B: PassBackend> {
    /// The backend the clip runs on.
    backend: &'a B,
    /// The clip's frames.
    pub frames: Vec<Plane>,
    /// One model per lag of every window the clip runs.
    pub lag_models: Vec<Affine>,
    /// The model of every adjacent pair.
    pub step_model: Affine,
    /// [Self::step_model] once per frame.
    step_models: Vec<Affine>,
}

impl<'a, B: PassBackend> Clip<'a, B> {
    /// A clip of `frames` with one camera model per lag and `step_model` for every adjacent pair.
    pub(crate) fn new(backend: &'a B, frames: &[Plane], lag_models: Vec<Affine>, step_model: Affine) -> Self {
        let step_models = vec![step_model; frames.len()];

        Self {
            backend,
            frames: frames.to_vec(),
            lag_models,
            step_model,
            step_models,
        }
    }

    /// The frames of the clip within `reach` of `centre`.
    fn window_range(&self, centre: u64, reach: u64) -> WindowRange {
        let first = centre.saturating_sub(reach) as usize;
        let end = (centre + reach + 1).min(self.frames.len() as u64) as usize;

        WindowRange { first, end }
    }

    pub(crate) fn run_centre(&self, pass: &mut B::Pass, centre: u64, reach: u64) {
        let range = self.window_range(centre, reach);

        self.run_window(pass, centre, range.first, range.end);
    }

    /// Runs `centre` over the frames from `first` to one before `last`.
    pub(crate) fn run_window(&self, pass: &mut B::Pass, centre: u64, first: usize, last: usize) {
        for (frame, plane) in self.frames.iter().enumerate().take(last).skip(first) {
            self.backend.add_frame(pass, frame as u64, plane);
        }

        let window = CameraWindow {
            first: first as u64,
            frames: (last - first) as u32,
            lag_models: &self.lag_models,
            step_models: &self.step_models,
        };

        let ran = self.backend.run_centre(pass, centre, &window);
        ran.expect("pass failed");
    }
}

/// A run of consecutive clip frames.
#[derive(Debug, Clone, Copy)]
struct WindowRange {
    /// The first frame of the run.
    first: usize,
    /// One past the last frame of the run.
    end: usize,
}

/// The CubeCL motion pass on one client.
pub(crate) struct CubeclPasses {
    /// The client every pass runs on.
    pub client: Client,
}

impl CubeclPasses {
    /// Passes on the test client.
    pub(crate) fn on_test_client() -> Self {
        let client = test_client();

        Self { client }
    }
}

/// Uploads one model after another.
fn upload_models(client: &Client, models: &[Affine]) -> Handle {
    let words: Vec<f32> = models.iter().flatten().copied().collect();

    upload(client, &words)
}

impl PassBackend for CubeclPasses {
    type Pass = MotionPass;

    fn new_pass(&self, width: u32, height: u32, reach: u32, params: PassParams) -> MotionPass {
        let built = MotionPass::new(&self.client, width, height, reach, RING_DEPTH, params);

        built.expect("pass builds")
    }

    fn add_frame(&self, pass: &mut MotionPass, frame: u64, plane: &Plane) {
        let handle = upload(&self.client, &plane.samples);

        pass.add_frame(&self.client, frame, &handle);
    }

    fn run_centre(
        &self,
        pass: &mut MotionPass,
        centre: u64,
        window: &CameraWindow,
    ) -> Result<(), anyhow::Error> {
        let lag_cameras = upload_models(&self.client, window.lag_models);
        let step_cameras = upload_models(&self.client, window.step_models);
        let frames = WindowFrames {
            first: window.first,
            frames: window.frames,
            lag_cameras: &lag_cameras,
            step_cameras: &step_cameras,
        };

        pass.run_centre(&self.client, centre, &frames)
    }

    fn reset(&self, pass: &mut MotionPass) {
        pass.reset();
    }

    fn holds_lag(&self, pass: &MotionPass, centre: u64, neighbour: u64) -> bool {
        pass.holds_lag(centre, neighbour)
    }

    fn read_ring(&self, pass: &MotionPass) -> RingWords {
        let ring = pass.ring();

        RingWords {
            vectors: read_i32(&self.client, &ring.vectors),
            offsets: read_f32(&self.client, &ring.offsets),
            costs: read_f32(&self.client, &ring.costs),
            stats: read_f32(&self.client, &ring.stats),
        }
    }

    fn slice_start(&self, pass: &MotionPass, centre: u64, lag: i32) -> SliceStart {
        let ring = pass.ring();
        let slot = ring.slot(centre);

        SliceStart {
            vectors: ring.vector_offset(slot, lag),
            costs: ring.cost_offset(slot, lag),
            stats: ring.stats_offset(slot, lag),
        }
    }

    fn level_guide(&self, plane: &Plane, level: &LevelSpec) -> Plane {
        let handle = upload(&self.client, &plane.samples);
        let (_, guide) = gpu_guide(&self.client, &handle, plane.width, plane.height, level);

        guide
    }
}
