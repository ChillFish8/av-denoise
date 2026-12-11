use super::fine::RECALC_COST_BOUND;
use super::run::RustGpuPasses;
use crate::gpu::parity::{FieldBound, cubecl_client};
use crate::gpu::tests::stream::{FieldKind, FieldLayout, StreamTwin, run_twins};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::{FINE, PassParams};
use crate::motion::pass::ring::{PAIR_STATS_WORDS, window_lags};
use crate::motion::pass::stats::resolve_cube_threads;
use crate::motion::pass::tests::clip::{
    CUT_WORD,
    CameraWindow,
    CubeclPasses,
    LagSlice,
    PassBackend,
    RING_DEPTH,
};
use crate::motion::pass::tests::reference::{Affine, Plane, translation};
use crate::motion::pass::tests::run::grained_frames;
use crate::nlmeans::denoiser::pass_window;
use crate::testing::test_gpu_client;

/// The frames of the stream parity test.
const STREAM_FRAMES: usize = 40;

/// The pushes the stream parity test starts a new stream on.
///
/// The last stream holds fewer frames than one full window, so each of its centres runs short.
const RESET_PUSHES: [usize; 2] = [17, 37];

/// The first push after the scene cut of the stream parity test.
const CUT_PUSH: usize = 29;

/// The width and height of every stream parity frame.
const STREAM_SIZE: (u32, u32) = (256, 192);

/// How far the camera pans per frame, in pixels.
const STREAM_PAN: (i32, i32) = (3, -2);

/// How far the second scene sits from the first on the plate, in pixels.
const ELSEWHERE: (i32, i32) = (900, -600);

/// The frames either side of a centre the stream's pass reaches.
const STREAM_REACH: u32 = 2;

/// The frames of a full window, the centre and [STREAM_REACH] frames either side.
const FULL_WINDOW: u32 = 2 * STREAM_REACH + 1;

/// The grain seed of the stream's frames.
const STREAM_SEED: u32 = 1100;

/// The ring stats words of a lag before its cut word, `quick_v`, `quick_area`, `v` and `area`.
const MEASURED_WORDS: usize = CUT_WORD;

/// How far a stream offset word may stray from CubeCL's.
///
/// The sub-pixel fit reads costs that already drift, so offsets stray further than in a single
/// fit. The floor is about four times the largest gap seen.
const STREAM_OFFSET_BOUND: FieldBound = FieldBound::with_floor(1.0e-6, 7.0e-6);

/// The bounds of both words of a stream offset.
const STREAM_OFFSET_BOUNDS: [FieldBound; 2] = [STREAM_OFFSET_BOUND; 2];

const _: () = assert!(
    PAIR_STATS_WORDS as usize == CUT_WORD + 1,
    "the measured words and the cut word cover every stats word"
);

/// The names of every field a pass twin reads back.
const PASS_FIELDS: [&str; 5] = ["vectors", "offsets", "costs", "stats", "cut flags"];

/// One ring slice a centre has run.
#[derive(Debug, Clone, Copy)]
struct RanSlice {
    /// The centre frame the slice belongs to.
    centre: u64,
    /// The lag the slice holds.
    lag: i32,
}

/// One backend's motion pass, pushed frame by frame.
///
/// A centre runs once the last frame its window wants has arrived. Before a reset, and on the last
/// push, every centre still waiting runs over the frames added so far, which may leave its window
/// short or off centre.
struct PassTwin<'a, B: PassBackend> {
    /// The backend the pass runs on.
    backend: &'a B,
    /// The backend's pass.
    pass: B::Pass,
    /// The fine grid of the stream's frames.
    grid: PassGrid,
    /// The frames added since the stream started.
    added: u64,
    /// The next centre whose pass has not run.
    next_centre: u64,
    /// The centre each ring slot last ran, across every reset.
    slot_centres: Vec<Option<u64>>,
    /// The pushes so far, across every reset.
    pushes: usize,
    /// The pushes whose newly run centres read a lag as cut, flushed centres left out.
    cut_pushes: Vec<usize>,
    /// The centres that ran over fewer than [FULL_WINDOW] frames.
    short_windows: usize,
}

impl<'a, B: PassBackend> PassTwin<'a, B> {
    fn new(backend: &'a B) -> Self {
        let (width, height) = STREAM_SIZE;
        let params = PassParams::default();
        let pass = backend.new_pass(width, height, STREAM_REACH, params);

        Self {
            backend,
            pass,
            grid: PassGrid::for_level(width, height, &FINE),
            added: 0,
            next_centre: 0,
            slot_centres: vec![None; RING_DEPTH as usize],
            pushes: 0,
            cut_pushes: Vec::new(),
            short_windows: 0,
        }
    }

    /// Whether the last frame the window of `centre` wants has arrived.
    ///
    /// The window wants [STREAM_REACH] frames past the centre, or frame `2 * reach` for a centre
    /// closer than that to the stream's start.
    fn is_ready(&self, centre: u64) -> bool {
        let reach = u64::from(STREAM_REACH);
        let wanted_last = centre.max(reach) + reach;

        wanted_last < self.added
    }

    /// Runs the pass of `centre` over its window of the frames added so far.
    fn run_centre(&mut self, centre: u64) -> Result<(), anyhow::Error> {
        let reach = u64::from(STREAM_REACH);
        let (first, frames) = pass_window(centre, reach, self.added);

        let centre_index = (centre - first) as u32;
        let lags = window_lags(centre_index, frames);
        let lag_models = pan_models(&lags);
        let step_model = pan_model(1);
        let step_models = vec![step_model; frames as usize - 1];
        let window = CameraWindow {
            first,
            frames,
            lag_models: &lag_models,
            step_models: &step_models,
        };
        self.backend.run_centre(&mut self.pass, centre, &window)?;

        let slot = (centre % u64::from(RING_DEPTH)) as usize;
        self.slot_centres[slot] = Some(centre);
        self.next_centre = centre + 1;

        if frames < FULL_WINDOW {
            self.short_windows += 1;
        }

        Ok(())
    }

    /// Runs every centre still waiting over the frames added so far.
    fn flush(&mut self) -> Result<(), anyhow::Error> {
        while self.next_centre < self.added {
            let centre = self.next_centre;
            self.run_centre(centre)?;
        }

        Ok(())
    }

    /// The slices of `centres`, lag by lag.
    fn slices_of(centres: impl Iterator<Item = u64>) -> Vec<RanSlice> {
        let span = 2 * STREAM_REACH as i32;

        centres
            .flat_map(|centre| (1..=span).map(move |lag| RanSlice { centre, lag }))
            .collect()
    }

    /// The lags of every centre slot, slice by slice, the slots no centre has run left out.
    fn ran_slices(&self) -> Vec<RanSlice> {
        let centres = self.slot_centres.iter().flatten().copied();

        Self::slices_of(centres)
    }

    fn read_slices(&self, slices: &[RanSlice]) -> Vec<LagSlice> {
        let ring = self.backend.read_ring(&self.pass);

        slices
            .iter()
            .map(|slice| {
                let start = self.backend.slice_start(&self.pass, slice.centre, slice.lag);
                LagSlice::from_ring(&self.grid, &ring, &start)
            })
            .collect()
    }
}

/// The camera model of a pan across `lag` frames.
fn pan_model(lag: i32) -> Affine {
    let shift_x = (STREAM_PAN.0 * lag) as f32;
    let shift_y = (STREAM_PAN.1 * lag) as f32;

    translation(shift_x, shift_y)
}

fn pan_models(lags: &[i32]) -> Vec<Affine> {
    lags.iter().map(|lag| pan_model(*lag)).collect()
}

impl<B: PassBackend> StreamTwin for PassTwin<'_, B> {
    fn push(&mut self, frame: &[f32]) -> Result<(), anyhow::Error> {
        let (width, height) = STREAM_SIZE;
        let samples = frame.to_vec();
        let plane = Plane::new(width, height, samples);
        self.backend.add_frame(&mut self.pass, self.added, &plane);
        self.added += 1;

        let first_run = self.next_centre;
        while self.is_ready(self.next_centre) {
            let centre = self.next_centre;
            self.run_centre(centre)?;
        }

        let run_centres = first_run..self.next_centre;
        if !run_centres.is_empty() {
            let run_slices = Self::slices_of(run_centres);
            let slices = self.read_slices(&run_slices);
            let any_cut = slices.iter().any(|slice| slice.cut == 1);
            if any_cut {
                self.cut_pushes.push(self.pushes);
            }
        }

        let last_push = self.pushes + 1 == STREAM_FRAMES;
        if last_push {
            self.flush()?;
        }

        self.pushes += 1;

        Ok(())
    }

    fn reset(&mut self) {
        let flushed = self.flush();
        flushed.expect("the waiting centres run before the reset");

        self.backend.reset(&mut self.pass);
        self.added = 0;
        self.next_centre = 0;
    }

    /// Every field of [PASS_FIELDS] in turn, each slot no centre has run read as zeros.
    fn read(&self) -> Vec<u32> {
        let ran = self.ran_slices();
        let slices = self.read_slices(&ran);
        let held = RING_DEPTH as usize * 2 * STREAM_REACH as usize;
        let blocks = self.grid.blocks() as usize;
        assert!(
            slices.len() <= held,
            "{} slices read from a ring of {held}",
            slices.len()
        );

        let mut vectors = Vec::with_capacity(held * blocks * 2);
        let mut offsets = Vec::with_capacity(held * blocks * 2);
        let mut costs = Vec::with_capacity(held * blocks);
        let mut stats = Vec::with_capacity(held * MEASURED_WORDS);
        let mut cuts = Vec::with_capacity(held);
        for slice in &slices {
            let vector_bits = slice.field.vectors.iter().flatten().map(|word| *word as u32);
            let offset_bits = slice.offsets.iter().flatten().map(|value| value.to_bits());
            let cost_bits = slice.costs.iter().map(|value| value.to_bits());
            let measured = &slice.stats[..MEASURED_WORDS];
            let stats_bits = measured.iter().map(|value| value.to_bits());

            vectors.extend(vector_bits);
            offsets.extend(offset_bits);
            costs.extend(cost_bits);
            stats.extend(stats_bits);
            cuts.push(slice.cut);
        }

        vectors.resize(held * blocks * 2, 0);
        offsets.resize(held * blocks * 2, 0);
        costs.resize(held * blocks, 0);
        stats.resize(held * MEASURED_WORDS, 0);
        cuts.resize(held, 0);

        let mut words = vectors;
        words.extend(offsets);
        words.extend(costs);
        words.extend(stats);
        words.extend(cuts);

        words
    }
}

/// The layout of every word a pass twin reads back after a push.
fn pass_fields(grid: &PassGrid) -> Vec<FieldLayout> {
    let [vectors, offsets, costs, stats, cuts] = PASS_FIELDS;
    let slices = RING_DEPTH as usize * 2 * STREAM_REACH as usize;
    let blocks = grid.blocks() as usize;

    vec![
        FieldLayout {
            name: vectors,
            words: slices * blocks * 2,
            kind: FieldKind::Bits,
        },
        FieldLayout {
            name: offsets,
            words: slices * blocks * 2,
            kind: FieldKind::FmaFloats(&STREAM_OFFSET_BOUNDS),
        },
        FieldLayout {
            name: costs,
            words: slices * blocks,
            kind: FieldKind::FmaFloats(&RECALC_COST_BOUND),
        },
        FieldLayout {
            name: stats,
            words: slices * MEASURED_WORDS,
            kind: FieldKind::Floats(MEASURED_WORDS as u32),
        },
        FieldLayout {
            name: cuts,
            words: slices,
            kind: FieldKind::Bits,
        },
    ]
}

/// Every push of the stream, a pan that jumps to another part of the plate at [CUT_PUSH].
fn stream_frames() -> Vec<Vec<f32>> {
    let (width, height) = STREAM_SIZE;
    let shifts: Vec<(i32, i32)> = (0..STREAM_FRAMES as i32)
        .map(|push| {
            let pan_x = STREAM_PAN.0 * push;
            let pan_y = STREAM_PAN.1 * push;
            if push < CUT_PUSH as i32 {
                (pan_x, pan_y)
            } else {
                (ELSEWHERE.0 + pan_x, ELSEWHERE.1 + pan_y)
            }
        })
        .collect();
    let planes = grained_frames(width, height, &shifts, STREAM_SEED);

    planes.into_iter().map(|plane| plane.samples).collect()
}

#[test]
fn motion_pass_stream_matches_cubecl() {
    let cubecl = CubeclPasses {
        client: cubecl_client(),
    };
    let cube_threads = resolve_cube_threads(&cubecl.client);
    let rust_gpu = RustGpuPasses {
        client: test_gpu_client(),
        cube_threads,
    };
    let mut cubecl_twin = PassTwin::new(&cubecl);
    let mut rust_gpu_twin = PassTwin::new(&rust_gpu);
    let frames = stream_frames();
    let fields = pass_fields(&cubecl_twin.grid);
    let api = rust_gpu.client.api();

    run_twins(
        api,
        &mut cubecl_twin,
        &mut rust_gpu_twin,
        &frames,
        &RESET_PUSHES,
        &fields,
    );

    let first_cut = cubecl_twin.cut_pushes.first().copied();
    assert_eq!(
        first_cut,
        Some(CUT_PUSH),
        "the CubeCL pass cuts first at the scene cut"
    );
    assert_eq!(
        rust_gpu_twin.cut_pushes, cubecl_twin.cut_pushes,
        "both passes read cuts on the same pushes"
    );
    assert!(cubecl_twin.short_windows > 0, "no centre ran over a short window");
    assert_eq!(
        rust_gpu_twin.short_windows, cubecl_twin.short_windows,
        "both passes run the same short windows"
    );
}
