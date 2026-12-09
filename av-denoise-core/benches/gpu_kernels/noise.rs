use av_denoise_core::bench_api::gpu_io::{GpuBuffer, GpuClient, GpuError};
use av_denoise_core::bench_api::grain_autocov::GpuGrainAutocov;
use av_denoise_core::bench_api::noise_colour::{ColourStage, GpuColourMeasurement};
use av_denoise_core::bench_api::noise_fold::{GpuWindowFold, HistoryWords};
use av_denoise_core::bench_api::noise_gpu::{
    FrameGeometry,
    GpuReadingHistory,
    GpuReadingScratch,
    GpuSelectBatch,
    MotionFieldShape,
    READING_WORDS,
    ReadingViews,
    StatsSlots,
    WORD_BYTES,
    history_capacity,
    partials_words,
    queue_block_accept,
    queue_block_derive,
    queue_sample_finish,
    queue_spectrum,
    record_reading,
    records_words,
    run_cell_colour,
    run_map_predict,
    run_noise_estimate,
    run_temporal_noise_stats,
    spectrum_batch,
    spectrum_cells_bytes,
    zero_stats_slot,
    zero_temporal_stats_on_cut,
};
use av_denoise_core::bench_api::noise_kernels::{
    nlm_temporal_stats_zero,
    nlm_temporal_stats_zero_on_cut,
    noise_record,
};
use av_denoise_core::bench_api::noise_reading::ReadingStage;
use av_denoise_core::bench_api::noise_select::resolve_cube_threads;
use av_denoise_core::bench_api::scene_cells::{CellStackData, GpuSceneCells};
use av_denoise_core::bench_api::{IMMERKAER_LANES, MAX_GRID_1D};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{compare, print_setup_error};
use crate::kernels::grain_autocov::GrainAutocovBench;
use crate::kernels::noise_gpu::{
    ColourBench,
    FOLD_CHANNELS,
    FoldBench,
    FoldStage,
    ReadingBench,
    SelectBench,
    SelectStage,
    luma_sample,
};
use crate::kernels::noise_partial::NoisePartialBench;
use crate::kernels::noise_spectrum::NoiseSpectrumBench;
use crate::kernels::scene_cells::{
    LAGS,
    SceneCellsBench,
    stack_chroma,
    stack_offsets,
    stack_plane,
    stack_vectors,
};
use crate::kernels::scene_map::{
    SceneColourBench,
    ScenePredictBench,
    cell_count,
    full_coefficients,
    synthetic_means,
    synthetic_reading_codes,
};
use crate::kernels::temporal_noise_stats::{
    MOTION_STEP,
    TemporalNoiseStatsBench,
    motion_blocks,
    motion_vectors,
    stats_len,
    stats_ring,
};
use crate::kernels::temporal_stats_cut_gate::{
    CUT_WORD,
    PAIR_STATS_WORDS,
    TemporalStatsCutGateBench,
    TemporalStatsCutGateInput,
    records_len,
};
use crate::kernels::{BLOCK_1D, BLOCK_X, BLOCK_Y, HEIGHT, WIDTH, block_sync, make_synthetic_frame};

/// The channel count of the chroma frame `NoisePartialBench` measures.
const CHROMA_CHANNELS: u32 = 2;

/// The select histogram passes with a row each.
const BENCHED_SELECT_PASSES: [u32; 2] = [0, 1];

/// The frames of the ring `NoiseSpectrumBench` reads.
const SPECTRUM_RING_FRAMES: u32 = 2;

/// The ring slot `NoiseSpectrumBench` transforms.
const SPECTRUM_SLOT: u32 = 1;

/// The frames of the ring `ReadingBench` reads.
const READING_RING_FRAMES: u32 = 2;

/// The ring slot `ReadingBench` reads, against slot 0.
const READING_SLOT: u32 = 1;

/// The reading launches with a row each.
const BENCHED_READING_STAGES: [ReadingStage; 3] = [
    ReadingStage::BlockDerive,
    ReadingStage::BlockAccept,
    ReadingStage::SampleFinish,
];

/// The colour cell launches with a row each, and whether each row is the chroma pass.
///
/// The block means read all three planes, so they have one row.
const BENCHED_COLOUR_ROWS: [(ColourStage, bool); 9] = [
    (ColourStage::Means, false),
    (ColourStage::Pool, false),
    (ColourStage::Pool, true),
    (ColourStage::Window, false),
    (ColourStage::Window, true),
    (ColourStage::Levels, false),
    (ColourStage::Levels, true),
    (ColourStage::Fit, false),
    (ColourStage::Fit, true),
];

/// The window fold launches with a row each.
const BENCHED_FOLD_STAGES: [FoldStage; 2] = [FoldStage::Window, FoldStage::WindowWithTables];

/// The temporal radius of the history `RecordBench` records into.
const RECORD_RADIUS: u32 = 2;

/// The frames of the ring `RecordBench` copies from.
const RECORD_RING_FRAMES: u32 = 2;

/// The ring slot `RecordBench` copies.
const RECORD_SLOT: u32 = 1;

/// The stream frame whose history slot `RecordBench` fills.
const RECORD_FRAME: u32 = 3;

/// The 1080p frame every scene row reads.
const FRAME: FrameGeometry = FrameGeometry {
    width: WIDTH,
    height: HEIGHT,
};

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    let partial_bench = NoisePartialBench {
        client: cubecl.clone(),
    };
    let launch = noise_estimate_launch(gpu);
    compare_or_report(cubecl, &partial_bench, gpu, launch);

    for chroma in [false, true] {
        let stats_bench = TemporalNoiseStatsBench {
            client: cubecl.clone(),
            chroma,
        };
        let channels = stats_bench.channels();
        let launch = temporal_stats_launch(gpu, channels);
        compare_or_report(cubecl, &stats_bench, gpu, launch);
    }

    let cut_gate_bench = CutGateBench {
        client: cubecl.clone(),
    };
    let launch = cut_gate_launch(gpu);
    compare_or_report(cubecl, &cut_gate_bench, gpu, launch);

    let stats_zero_bench = StatsZeroBench {
        client: cubecl.clone(),
    };
    let launch = stats_zero_launch(gpu);
    compare_or_report(cubecl, &stats_zero_bench, gpu, launch);

    let record_bench = RecordBench {
        client: cubecl.clone(),
    };
    let launch = record_launch(gpu);
    compare_or_report(cubecl, &record_bench, gpu, launch);

    let grain_bench = GrainAutocovBench {
        client: cubecl.clone(),
    };
    let launch = grain_autocov_launch(gpu);
    compare_or_report(cubecl, &grain_bench, gpu, launch);

    let colour_bench = SceneColourBench {
        client: cubecl.clone(),
    };
    let launch = cell_colour_launch(gpu);
    compare_or_report(cubecl, &colour_bench, gpu, launch);

    let predict_bench = ScenePredictBench {
        client: cubecl.clone(),
    };
    let launch = map_predict_launch(gpu);
    compare_or_report(cubecl, &predict_bench, gpu, launch);

    for chroma in [false, true] {
        let cells_bench = SceneCellsBench {
            client: cubecl.clone(),
            chroma,
        };
        let launch = scene_cells_launch(gpu, chroma);
        compare_or_report(cubecl, &cells_bench, gpu, launch);
    }

    for pass in BENCHED_SELECT_PASSES {
        let select_bench = SelectBench {
            client: cubecl.clone(),
            stage: SelectStage::Pass(pass),
        };
        let launch = select_pass_launch(gpu, pass);
        compare_or_report(cubecl, &select_bench, gpu, launch);
    }

    let spectrum_bench = NoiseSpectrumBench {
        client: cubecl.clone(),
    };
    let threads = resolve_cube_threads(cubecl);
    let launch = spectrum_launch(gpu, threads);
    compare_or_report(cubecl, &spectrum_bench, gpu, launch);

    for stage in BENCHED_READING_STAGES {
        for chroma in [false, true] {
            let reading_bench = ReadingBench {
                client: cubecl.clone(),
                stage,
                chroma,
            };
            let launch = reading_launch(gpu, &reading_bench, threads);
            compare_or_report(cubecl, &reading_bench, gpu, launch);
        }
    }

    for (stage, chroma) in BENCHED_COLOUR_ROWS {
        let colour_bench = ColourBench {
            client: cubecl.clone(),
            stage,
            chroma,
        };
        let launch = colour_launch(gpu, stage, chroma);
        compare_or_report(cubecl, &colour_bench, gpu, launch);
    }

    for stage in BENCHED_FOLD_STAGES {
        let fold_bench = FoldBench {
            client: cubecl.clone(),
            stage,
        };
        let launch = window_fold_launch(gpu, &fold_bench);
        compare_or_report(cubecl, &fold_bench, gpu, launch);
    }
}

/// Compares `bench` with `launch`, or prints why `launch` could not be set up.
fn compare_or_report<B>(
    cubecl: &Client,
    bench: &B,
    gpu: &GpuClient,
    launch: Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError>,
) where
    B: Benchmark + Sync,
    B::Input: Send,
{
    let name = bench.name();

    match launch {
        Ok(launch) => compare(&name, cubecl, bench, gpu, launch),
        Err(error) => print_setup_error(&name, error),
    }
}

/// A `run_noise_estimate` launch on the 1080p chroma frame `NoisePartialBench` reads.
fn noise_estimate_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frame_data = make_synthetic_frame(WIDTH, HEIGHT, CHROMA_CHANNELS);
    let input = gpu.upload(&frame_data)?;
    let cubes = WIDTH.div_ceil(BLOCK_X) * HEIGHT.div_ceil(BLOCK_Y);
    let partials_bytes = u64::from(cubes * IMMERKAER_LANES) * WORD_BYTES;
    let partials = gpu.alloc(partials_bytes)?;
    let results_bytes = u64::from(IMMERKAER_LANES) * WORD_BYTES;
    let results = gpu.alloc(results_bytes)?;

    let launch = move |gpu: &GpuClient| {
        run_noise_estimate(
            gpu,
            &input,
            partials.whole(),
            results.whole(),
            FRAME,
            CHROMA_CHANNELS,
            0,
        )
    };

    Ok(launch)
}

/// A compensated `run_temporal_noise_stats` launch on the ring and field `TemporalNoiseStatsBench`
/// reads.
fn temporal_stats_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let ring = stats_ring(channels);
    let input = gpu.upload(&ring)?;
    let vectors = motion_vectors();
    let mv_field = gpu.upload(&vectors)?;
    let stats_bytes = stats_len(channels) as u64 * WORD_BYTES;
    let stats = gpu.alloc(stats_bytes)?;

    let (blocks_x, blocks_y) = motion_blocks();
    let field = MotionFieldShape {
        offset: 0,
        step: MOTION_STEP,
        blocks_x,
        blocks_y,
    };
    let slots = StatsSlots { new: 1, prev: 0 };

    let launch = move |gpu: &GpuClient| {
        let stats_range = stats.whole();
        run_temporal_noise_stats(gpu, &input, &mv_field, stats_range, FRAME, channels, field, slots)
    };

    Ok(launch)
}

/// The cut gate over the records `TemporalStatsCutGateBench` zeroes, with the production grid.
///
/// Production caps the grid at [MAX_GRID_1D], so the slot takes a single pass as it does on
/// rust-gpu.
struct CutGateBench {
    /// The CubeCL client the cut gate runs on.
    client: Client,
}

impl CutGateBench {
    fn inner(&self) -> TemporalStatsCutGateBench {
        TemporalStatsCutGateBench {
            client: self.client.clone(),
        }
    }
}

impl Benchmark for CutGateBench {
    type Input = TemporalStatsCutGateInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let inner = self.inner();
        inner.prepare()
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let records_len = records_len();
        let grid = records_len.div_ceil(BLOCK_1D).min(MAX_GRID_1D);
        let total_threads = grid * BLOCK_1D;

        unsafe {
            let records = BufferArg::from_raw_parts(args.records.clone(), records_len as usize);
            let pair_stats = BufferArg::from_raw_parts(args.pair_stats.clone(), PAIR_STATS_WORDS as usize);

            nlm_temporal_stats_zero_on_cut::launch_unchecked(
                &self.client,
                CubeCount::new_1d(grid),
                CubeDim::new_1d(BLOCK_1D),
                records,
                pair_stats,
                CUT_WORD,
                records_len,
                total_threads,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        "temporal_stats_zero_on_cut_1080p_luma".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// A `zero_temporal_stats_on_cut` launch over the records `CutGateBench` zeroes, with a cut.
fn cut_gate_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let records_words = records_len();
    let records_bytes = u64::from(records_words) * WORD_BYTES;
    let records = gpu.alloc(records_bytes)?;
    let mut pair_stats = [0_u32; PAIR_STATS_WORDS as usize];
    pair_stats[CUT_WORD as usize] = 1;
    let flags = gpu.upload(&pair_stats)?;

    let launch = move |gpu: &GpuClient| zero_temporal_stats_on_cut(gpu, records.whole(), &flags, CUT_WORD);

    Ok(launch)
}

/// The zeroing of one 1080p luma stats slot, with the production grid.
struct StatsZeroBench {
    /// The CubeCL client the zeroing runs on.
    client: Client,
}

impl Benchmark for StatsZeroBench {
    type Input = Handle;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let records_words = records_len() as usize;
        self.client.empty(records_words * size_of::<f32>())
    }

    fn execute(&self, records: Self::Input) -> Result<(), String> {
        let records_len = records_len();
        let grid = records_len.div_ceil(BLOCK_1D).min(MAX_GRID_1D);
        let total_threads = grid * BLOCK_1D;

        unsafe {
            let records = BufferArg::from_raw_parts(records, records_len as usize);

            nlm_temporal_stats_zero::launch_unchecked(
                &self.client,
                CubeCount::new_1d(grid),
                CubeDim::new_1d(BLOCK_1D),
                records,
                records_len,
                total_threads,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        "temporal_stats_zero_1080p_luma".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// A `zero_temporal_stats_slot` launch over the slot `StatsZeroBench` zeroes.
fn stats_zero_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let records_words = records_len();
    let records_bytes = u64::from(records_words) * WORD_BYTES;
    let records = gpu.alloc(records_bytes)?;

    let launch = move |gpu: &GpuClient| zero_stats_slot(gpu, &records, FRAME, 1, 0);

    Ok(launch)
}

/// The buffers one reading record reads and writes.
#[derive(Clone)]
struct RecordInput {
    /// The ring's reading records.
    readings: Handle,
    /// The ring's Immerkær results rows.
    results: Handle,
    /// The history's reading records.
    records: Handle,
    /// The history's Immerkær results rows.
    history_results: Handle,
}

/// The copy of one ring slot's reading into the reading history.
struct RecordBench {
    /// The CubeCL client the copy runs on.
    client: Client,
}

impl Benchmark for RecordBench {
    type Input = RecordInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let capacity = history_capacity(RECORD_RADIUS);
        let readings_words = (RECORD_RING_FRAMES * READING_WORDS) as usize;
        let results_words = (RECORD_RING_FRAMES * IMMERKAER_LANES) as usize;
        let records_words = (capacity * READING_WORDS) as usize;
        let history_results_words = (capacity * IMMERKAER_LANES) as usize;
        let word = size_of::<f32>();

        let readings = self.client.empty(readings_words * word);
        let results = self.client.empty(results_words * word);
        let records = self.client.empty(records_words * word);
        let history_results = self.client.empty(history_results_words * word);

        RecordInput {
            readings,
            results,
            records,
            history_results,
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let capacity = history_capacity(RECORD_RADIUS);
        let history_slot = RECORD_FRAME % capacity;
        let grid = READING_WORDS.div_ceil(BLOCK_1D).clamp(1, MAX_GRID_1D);
        let readings_len = (RECORD_RING_FRAMES * READING_WORDS) as usize;
        let results_len = (RECORD_RING_FRAMES * IMMERKAER_LANES) as usize;
        let records_len = (capacity * READING_WORDS) as usize;
        let history_results_len = (capacity * IMMERKAER_LANES) as usize;

        unsafe {
            let readings = BufferArg::from_raw_parts(args.readings, readings_len);
            let results = BufferArg::from_raw_parts(args.results, results_len);
            let records = BufferArg::from_raw_parts(args.records, records_len);
            let history_results = BufferArg::from_raw_parts(args.history_results, history_results_len);

            noise_record::launch_unchecked(
                &self.client,
                CubeCount::new_1d(grid),
                CubeDim::new_1d(BLOCK_1D),
                readings,
                results,
                records,
                history_results,
                RECORD_SLOT,
                history_slot,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        "noise_record".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// A `record_reading` launch over the ring and history `RecordBench` copies between.
fn record_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let readings_bytes = u64::from(RECORD_RING_FRAMES * READING_WORDS) * WORD_BYTES;
    let readings = gpu.alloc(readings_bytes)?;
    let results_bytes = u64::from(RECORD_RING_FRAMES * IMMERKAER_LANES) * WORD_BYTES;
    let results = gpu.alloc(results_bytes)?;
    let history = GpuReadingHistory::new(gpu, RECORD_RADIUS)?;

    let launch =
        move |gpu: &GpuClient| record_reading(gpu, &readings, &results, &history, RECORD_SLOT, RECORD_FRAME);

    Ok(launch)
}

/// A grain autocovariance launch on the buffers `GrainAutocovBench` reads.
fn grain_autocov_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let autocov = GpuGrainAutocov::new(gpu)?;

    let launch = move |gpu: &GpuClient| autocov.queue(gpu, 0);

    Ok(launch)
}

/// One pass of the select histogram on the luma sample batch `SelectBench` reads.
///
/// The passes before `pass` run once first, so the timed pass reads the rows it reads in production.
fn select_pass_launch(
    gpu: &GpuClient,
    pass: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let data = luma_sample();
    let min_counts = data.min_counts();
    let batch = GpuSelectBatch::from_elements(gpu, &data.keys, &data.tags, &min_counts, &data.queries)?;

    for earlier in 0..pass {
        batch.queue_pass(gpu, earlier)?;
    }

    let launch = move |gpu: &GpuClient| batch.queue_pass(gpu, pass);

    Ok(launch)
}

/// A `queue_spectrum` launch on the ring slot `NoiseSpectrumBench` transforms, with the finish on
/// `threads` threads as CubeCL resolves it.
fn spectrum_launch(
    gpu: &GpuClient,
    threads: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frame = make_synthetic_frame(WIDTH, HEIGHT, 1);
    let ring_frames = frame.repeat(SPECTRUM_RING_FRAMES as usize);
    let input = gpu.upload(&ring_frames)?;
    let cells_bytes = spectrum_cells_bytes(FRAME);
    let cells = gpu.alloc(cells_bytes)?;
    let readings_bytes = u64::from(SPECTRUM_RING_FRAMES * READING_WORDS) * WORD_BYTES;
    let readings = gpu.alloc(readings_bytes)?;
    let batch = spectrum_batch(gpu, FRAME)?;

    let launch = move |gpu: &GpuClient| {
        let queued = queue_spectrum(
            gpu,
            &input,
            cells.whole(),
            readings.whole(),
            &batch,
            FRAME,
            SPECTRUM_SLOT,
            threads,
        );
        queued.map(|_launches| ())
    };

    Ok(launch)
}

/// The stats ring and reading scratch of one `ReadingBench` plane.
struct ReadingRig {
    /// The batches and block scratch the reading is built in.
    scratch: GpuReadingScratch,
    /// Slot 1's Immerkær partials.
    partials: GpuBuffer,
    /// Slot 1's temporal stats records.
    records: GpuBuffer,
    /// One reading per ring slot.
    readings: GpuBuffer,
}

impl ReadingRig {
    /// Measures slot 1 of `bench`'s ring against slot 0, as `NoiseReading` does.
    fn new(gpu: &GpuClient, bench: &ReadingBench) -> Result<Self, GpuError> {
        let (width, height, channels) = bench.plane();
        let geometry = FrameGeometry { width, height };
        let ring_samples = bench.ring_samples();
        let input = gpu.upload(&ring_samples)?;

        let partials_bytes = partials_words(geometry) as u64 * WORD_BYTES;
        let partials = gpu.alloc(partials_bytes)?;
        let results_bytes = u64::from(READING_RING_FRAMES * IMMERKAER_LANES) * WORD_BYTES;
        let results = gpu.alloc(results_bytes)?;
        let records_bytes = records_words(geometry, channels) as u64 * WORD_BYTES;
        let records = gpu.alloc(records_bytes)?;
        let readings_bytes = u64::from(READING_RING_FRAMES * READING_WORDS) * WORD_BYTES;
        let readings = gpu.alloc(readings_bytes)?;
        let still_vector = [0_i32; 2];
        let still_field = gpu.upload(&still_vector)?;

        run_noise_estimate(
            gpu,
            &input,
            partials.whole(),
            results.whole(),
            geometry,
            channels,
            READING_SLOT,
        )?;

        let slots = StatsSlots {
            new: READING_SLOT,
            prev: 0,
        };
        run_temporal_noise_stats(
            gpu,
            &input,
            &still_field,
            records.whole(),
            geometry,
            channels,
            MotionFieldShape::STILL,
            slots,
        )?;

        let scratch = GpuReadingScratch::new(gpu, geometry, channels, true)?;

        Ok(Self {
            scratch,
            partials,
            records,
            readings,
        })
    }

    fn views(&self) -> ReadingViews<'_> {
        ReadingViews {
            partials: self.partials.whole(),
            records: Some(self.records.whole()),
            readings: self.readings.whole(),
        }
    }

    /// Queues the launches of the reading that run before `stage`.
    fn queue_before(&self, gpu: &GpuClient, stage: ReadingStage) -> Result<(), GpuError> {
        if stage == ReadingStage::BlockDerive {
            return Ok(());
        }

        let views = self.views();
        queue_block_derive(gpu, &self.scratch, views)?;
        self.scratch.immerkaer().queue(gpu)?;

        if stage == ReadingStage::BlockAccept {
            return Ok(());
        }

        queue_block_accept(gpu, &self.scratch, views)?;
        if let Some(sample) = self.scratch.sample() {
            sample.batch().queue(gpu)?;
        }

        Ok(())
    }

    /// Queues the launch of `stage`, with the finish on `threads` threads.
    fn queue_stage(&self, gpu: &GpuClient, stage: ReadingStage, threads: u32) -> Result<u32, GpuError> {
        let views = self.views();

        match stage {
            ReadingStage::BlockDerive => queue_block_derive(gpu, &self.scratch, views),
            ReadingStage::BlockAccept => queue_block_accept(gpu, &self.scratch, views),
            ReadingStage::SampleFinish => {
                let readings = self.readings.whole();
                queue_sample_finish(gpu, &self.scratch, readings, READING_SLOT, threads)
            },
        }
    }
}

/// The launch of `bench.stage` on the stats `bench` reads, with the finish on `threads` threads
/// as CubeCL resolves it.
///
/// The stats and the launches before the timed one run once first.
fn reading_launch(
    gpu: &GpuClient,
    bench: &ReadingBench,
    threads: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let stage = bench.stage;
    let rig = ReadingRig::new(gpu, bench)?;
    rig.queue_before(gpu, stage)?;

    let launch = move |gpu: &GpuClient| {
        let queued = rig.queue_stage(gpu, stage, threads);
        queued.map(|_launches| ())
    };

    Ok(launch)
}

/// The launches of `stage` on the frame and stats `ColourBench` measures, for the chroma pass with
/// `chroma`.
///
/// The block means, a full window of pooled frames and its sums run once first, as they do for
/// `ColourBench`.
fn colour_launch(
    gpu: &GpuClient,
    stage: ColourStage,
    chroma: bool,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let measurement = GpuColourMeasurement::new(gpu, WIDTH, HEIGHT, chroma)?;

    let launch = move |gpu: &GpuClient| measurement.queue_stage(gpu, stage);

    Ok(launch)
}

/// A window fold over the full window of recorded readings `bench` folds.
///
/// The CubeCL reading, its recorded window and one fold run once first, and the rust-gpu history
/// holds the words that left in the CubeCL history.
fn window_fold_launch(
    gpu: &GpuClient,
    bench: &FoldBench,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let reading = bench.prepare();
    let history = HistoryWords::read(&bench.client, &reading).expect("the history reads back");
    let fold = GpuWindowFold::new(gpu, &reading, &history, WIDTH, HEIGHT, FOLD_CHANNELS)?;

    let launch = move |gpu: &GpuClient| fold.queue(gpu);

    Ok(launch)
}

/// A `run_cell_colour` launch on the 1080p means and readings `SceneColourBench` reads.
fn cell_colour_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let means_values = synthetic_means();
    let means = gpu.upload(&means_values)?;
    let reading_codes = synthetic_reading_codes();
    let readings = gpu.upload(&reading_codes)?;

    let launch = move |gpu: &GpuClient| run_cell_colour(gpu, &means, &readings, FRAME);

    Ok(launch)
}

/// A `run_map_predict` launch on the 1080p readings and fit `ScenePredictBench` reads.
fn map_predict_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let reading_codes = synthetic_reading_codes();
    let readings = gpu.upload(&reading_codes)?;
    let coefficient_values = full_coefficients();
    let coefficients = gpu.upload(&coefficient_values)?;
    let cells = cell_count();
    let map_bytes = u64::from(cells) * WORD_BYTES;
    let map = gpu.alloc(map_bytes)?;

    let launch = move |gpu: &GpuClient| run_map_predict(gpu, &readings, &coefficients, &map, FRAME);

    Ok(launch)
}

/// A cell reading launch on the 1080p stack `SceneCellsBench` reads, with its 4:2:0 chroma when
/// `chroma` is set.
fn scene_cells_launch(
    gpu: &GpuClient,
    chroma: bool,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let chroma_samples = chroma.then(stack_chroma);
    let data = CellStackData {
        width: WIDTH,
        height: HEIGHT,
        plane: stack_plane(),
        chroma: chroma_samples,
        lags: LAGS.to_vec(),
        vectors: stack_vectors(),
        offsets: stack_offsets(),
    };
    let cells = GpuSceneCells::new(gpu, &data)?;

    let launch = move |gpu: &GpuClient| cells.queue(gpu);

    Ok(launch)
}
