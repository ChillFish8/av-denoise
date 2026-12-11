use av_denoise_core::bench_api::gpu_io::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::grain_autocov::GpuGrainAutocov;
use av_denoise_core::bench_api::motion_pass::PAIR_STATS_WORDS;
use av_denoise_core::bench_api::noise_colour::{ColourStage, GpuColourMeasurement};
use av_denoise_core::bench_api::noise_fold::{GpuWindowFold, HistoryWords};
use av_denoise_core::bench_api::noise_gpu::{
    CELL_FIELDS,
    COEFF_WORDS,
    COLOUR_MEAN_FIELDS,
    FrameGeometry,
    GpuReadingHistory,
    GpuReadingScratch,
    GpuSelectBatch,
    MotionFieldShape,
    READING_WORDS,
    ReadingViews,
    StatsSlots,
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
    temporal_stats_record_len,
    zero_stats_slot,
    zero_temporal_stats_on_cut,
};
use av_denoise_core::bench_api::noise_select::{
    SAMPLE_RUN_ACCEPTED,
    TAG_ACCEPTED,
    order_key_host,
    sample_lanes_per_block,
    sample_queries,
    sample_tags,
};
use av_denoise_core::bench_api::scene_cells::{CellStackData, GpuSceneCells};
use av_denoise_core::bench_api::{BLOCK_X, BLOCK_Y, IMMERKAER_LANES};

use super::{HEIGHT, WIDTH, make_synthetic_frame, measure_or_report};

const CHROMA_CHANNELS: u32 = 2;
const BENCHED_SELECT_PASSES: [u32; 2] = [0, 1];
const SPECTRUM_RING_FRAMES: u32 = 2;
const SPECTRUM_SLOT: u32 = 1;
const READING_RING_FRAMES: u32 = 2;
const READING_SLOT: u32 = 1;
const RECORD_RADIUS: u32 = 2;
const RECORD_RING_FRAMES: u32 = 2;
const RECORD_SLOT: u32 = 1;
const RECORD_FRAME: u32 = 3;
const TEMPORAL_BLOCK: u32 = 16;
const MOTION_STEP: u32 = 8;
const MOTION_VECTOR: [i32; 2] = [3, -2];
const CUT_WORD: u32 = 4;
const CELL_SIZE: u32 = 8;
const FINE_STEP: u32 = 4;
const LAGS: [i32; 4] = [-2, -1, 1, 2];

const FRAME: FrameGeometry = FrameGeometry {
    width: WIDTH,
    height: HEIGHT,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReadingStage {
    BlockDerive,
    BlockAccept,
    SampleFinish,
}

const BENCHED_READING_STAGES: [(ReadingStage, &str); 3] = [
    (ReadingStage::BlockDerive, "block_derive"),
    (ReadingStage::BlockAccept, "block_accept"),
    (ReadingStage::SampleFinish, "sample_finish"),
];

const BENCHED_COLOUR_ROWS: [(ColourStage, bool, &str); 9] = [
    (ColourStage::Means, false, "noise_colour_means"),
    (ColourStage::Pool, false, "noise_colour_pool_luma"),
    (ColourStage::Pool, true, "noise_colour_pool_chroma"),
    (ColourStage::Window, false, "noise_colour_window_luma"),
    (ColourStage::Window, true, "noise_colour_window_chroma"),
    (ColourStage::Levels, false, "noise_colour_levels_luma"),
    (ColourStage::Levels, true, "noise_colour_levels_chroma"),
    (ColourStage::Fit, false, "noise_colour_fit_luma"),
    (ColourStage::Fit, true, "noise_colour_fit_chroma"),
];

pub fn run_all(gpu: &GpuClient) {
    let launch = noise_estimate_launch(gpu);
    measure_or_report("noise_partial_1080p_chroma", gpu, launch);

    for (chroma, label) in [(false, "luma"), (true, "chroma")] {
        let channels = if chroma { 2 } else { 1 };
        let name = format!("temporal_noise_stats_1080p_{label}");
        let launch = temporal_stats_launch(gpu, channels);
        measure_or_report(&name, gpu, launch);
    }

    let launch = cut_gate_launch(gpu);
    measure_or_report("temporal_stats_zero_on_cut_1080p_luma", gpu, launch);

    let launch = stats_zero_launch(gpu);
    measure_or_report("temporal_stats_zero_1080p_luma", gpu, launch);

    let launch = record_launch(gpu);
    measure_or_report("noise_record", gpu, launch);

    let launch = grain_autocov_launch(gpu);
    measure_or_report("grain_autocov", gpu, launch);

    let launch = cell_colour_launch(gpu);
    measure_or_report("scene_cell_colour_1080p", gpu, launch);

    let launch = map_predict_launch(gpu);
    measure_or_report("scene_map_predict_1080p", gpu, launch);

    let launch = scene_cells_launch(gpu);
    measure_or_report("scene_cell_readings_1080p", gpu, launch);

    for pass in BENCHED_SELECT_PASSES {
        let name = format!("noise_select_pass{pass}_1080p_luma");
        let launch = select_pass_launch(gpu, pass);
        measure_or_report(&name, gpu, launch);
    }

    let threads = gpu.properties().max_workgroup_size[0].min(256);
    let launch = spectrum_launch(gpu, threads);
    measure_or_report("noise_spectrum_1080p_luma", gpu, launch);

    for (stage, stage_name) in BENCHED_READING_STAGES {
        for (chroma, label) in [(false, "luma"), (true, "chroma")] {
            let name = format!("noise_reading_{stage_name}_1080p_{label}");
            let launch = reading_launch(gpu, stage, chroma, threads);
            measure_or_report(&name, gpu, launch);
        }
    }

    for (stage, chroma, name) in BENCHED_COLOUR_ROWS {
        let launch = colour_launch(gpu, stage, chroma);
        measure_or_report(name, gpu, launch);
    }

    for (offset_tables, name) in [
        (None, "noise_window_fold_1080p_luma"),
        (Some(2), "noise_window_fold_tables_1080p_luma"),
    ] {
        let launch = window_fold_launch(gpu, offset_tables);
        measure_or_report(name, gpu, launch);
    }
}

fn noise_estimate_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frame_data = make_synthetic_frame(WIDTH, HEIGHT, CHROMA_CHANNELS);
    let input = gpu.upload(&frame_data)?;
    let cubes = WIDTH.div_ceil(BLOCK_X) * HEIGHT.div_ceil(BLOCK_Y);
    let partials = gpu.alloc(u64::from(cubes * IMMERKAER_LANES) * WORD_BYTES)?;
    let results = gpu.alloc(u64::from(IMMERKAER_LANES) * WORD_BYTES)?;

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

fn temporal_stats_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frame = make_synthetic_frame(WIDTH, HEIGHT, channels);
    let mut ring = frame.clone();
    ring.extend_from_slice(&frame);
    let input = gpu.upload(&ring)?;

    let blocks_x = WIDTH.div_ceil(MOTION_STEP);
    let blocks_y = HEIGHT.div_ceil(MOTION_STEP);
    let vectors = MOTION_VECTOR.repeat((blocks_x * blocks_y) as usize);
    let mv_field = gpu.upload(&vectors)?;

    let stat_blocks_x = WIDTH.div_ceil(TEMPORAL_BLOCK);
    let stat_blocks_y = HEIGHT.div_ceil(TEMPORAL_BLOCK);
    let record_len = temporal_stats_record_len(channels);
    let stats_bytes = u64::from(stat_blocks_x * stat_blocks_y * record_len) * WORD_BYTES;
    let stats = gpu.alloc(stats_bytes)?;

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

fn luma_records_len() -> u32 {
    let blocks_x = WIDTH.div_ceil(TEMPORAL_BLOCK);
    let blocks_y = HEIGHT.div_ceil(TEMPORAL_BLOCK);
    blocks_x * blocks_y * temporal_stats_record_len(1)
}

fn cut_gate_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let records = gpu.alloc(u64::from(luma_records_len()) * WORD_BYTES)?;
    let mut pair_stats = [0_u32; PAIR_STATS_WORDS];
    pair_stats[CUT_WORD as usize] = 1;
    let flags = gpu.upload(&pair_stats)?;

    let launch = move |gpu: &GpuClient| zero_temporal_stats_on_cut(gpu, records.whole(), &flags, CUT_WORD);

    Ok(launch)
}

fn stats_zero_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let records = gpu.alloc(u64::from(luma_records_len()) * WORD_BYTES)?;

    let launch = move |gpu: &GpuClient| zero_stats_slot(gpu, &records, FRAME, 1, 0);

    Ok(launch)
}

fn record_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let readings = gpu.alloc(u64::from(RECORD_RING_FRAMES * READING_WORDS) * WORD_BYTES)?;
    let results = gpu.alloc(u64::from(RECORD_RING_FRAMES * IMMERKAER_LANES) * WORD_BYTES)?;
    let history = GpuReadingHistory::new(gpu, RECORD_RADIUS)?;

    let launch =
        move |gpu: &GpuClient| record_reading(gpu, &readings, &results, &history, RECORD_SLOT, RECORD_FRAME);

    Ok(launch)
}

fn grain_autocov_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let autocov = GpuGrainAutocov::new(gpu)?;

    let launch = move |gpu: &GpuClient| autocov.queue(gpu, 0);

    Ok(launch)
}

fn select_pass_launch(
    gpu: &GpuClient,
    pass: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let blocks_x = WIDTH.div_ceil(TEMPORAL_BLOCK);
    let blocks_y = HEIGHT.div_ceil(TEMPORAL_BLOCK);
    let blocks = (blocks_x * blocks_y) as usize;
    let lanes = sample_lanes_per_block(1) as usize;
    let elements = blocks * lanes;
    let mut keys = Vec::with_capacity(elements);
    let mut tags = vec![0_u32; elements];

    for (index, tag) in tags.iter_mut().enumerate() {
        let value = (index % 1024) as f32 / 1024.0;
        keys.push(order_key_host(value));
        if index % lanes == SAMPLE_RUN_ACCEPTED as usize {
            *tag = TAG_ACCEPTED;
        }
    }

    let queries = sample_queries(1);
    let min_counts = vec![1_u32; sample_tags(1) as usize];
    let batch = GpuSelectBatch::from_elements(gpu, &keys, &tags, &min_counts, &queries)?;

    for earlier in 0..pass {
        batch.queue_pass(gpu, earlier)?;
    }

    let launch = move |gpu: &GpuClient| batch.queue_pass(gpu, pass);

    Ok(launch)
}

fn spectrum_launch(
    gpu: &GpuClient,
    threads: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frame = make_synthetic_frame(WIDTH, HEIGHT, 1);
    let ring_frames = frame.repeat(SPECTRUM_RING_FRAMES as usize);
    let input = gpu.upload(&ring_frames)?;
    let cells = gpu.alloc(spectrum_cells_bytes(FRAME))?;
    let readings = gpu.alloc(u64::from(SPECTRUM_RING_FRAMES * READING_WORDS) * WORD_BYTES)?;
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

struct ReadingRig {
    scratch: GpuReadingScratch,
    partials: GpuBuffer,
    records: GpuBuffer,
    readings: GpuBuffer,
}

impl ReadingRig {
    fn new(gpu: &GpuClient, chroma: bool) -> Result<Self, GpuError> {
        let (width, height, channels) = if chroma {
            (WIDTH / 2, HEIGHT / 2, 2)
        } else {
            (WIDTH, HEIGHT, 1)
        };
        let geometry = FrameGeometry { width, height };
        let frame = make_synthetic_frame(width, height, channels);
        let ring_samples = frame.repeat(READING_RING_FRAMES as usize);
        let input = gpu.upload(&ring_samples)?;

        let partials = gpu.alloc(partials_words(geometry) as u64 * WORD_BYTES)?;
        let results = gpu.alloc(u64::from(READING_RING_FRAMES * IMMERKAER_LANES) * WORD_BYTES)?;
        let records = gpu.alloc(records_words(geometry, channels) as u64 * WORD_BYTES)?;
        let readings = gpu.alloc(u64::from(READING_RING_FRAMES * READING_WORDS) * WORD_BYTES)?;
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

fn reading_launch(
    gpu: &GpuClient,
    stage: ReadingStage,
    chroma: bool,
    threads: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let rig = ReadingRig::new(gpu, chroma)?;
    rig.queue_before(gpu, stage)?;

    let launch = move |gpu: &GpuClient| {
        let queued = rig.queue_stage(gpu, stage, threads);
        queued.map(|_launches| ())
    };

    Ok(launch)
}

fn colour_launch(
    gpu: &GpuClient,
    stage: ColourStage,
    chroma: bool,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let measurement = GpuColourMeasurement::new(gpu, WIDTH, HEIGHT, chroma)?;

    let launch = move |gpu: &GpuClient| measurement.queue_stage(gpu, stage);

    Ok(launch)
}

fn window_fold_launch(
    gpu: &GpuClient,
    offset_tables: Option<u32>,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let history = HistoryWords::synthetic();
    let fold = GpuWindowFold::new(gpu, WIDTH, HEIGHT, 1, offset_tables, &history)?;

    let launch = move |gpu: &GpuClient| fold.queue(gpu);

    Ok(launch)
}

fn cell_count() -> u32 {
    WIDTH.div_ceil(CELL_SIZE) * HEIGHT.div_ceil(CELL_SIZE)
}

fn synthetic_reading_codes() -> Vec<f32> {
    let cell_columns = cell_count() * CELL_FIELDS;
    let values = make_synthetic_frame(cell_columns, 1, 1);

    values.iter().map(|value| value * 255.0).collect()
}

fn cell_colour_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let blocks_x = WIDTH.div_ceil(TEMPORAL_BLOCK);
    let blocks_y = HEIGHT.div_ceil(TEMPORAL_BLOCK);
    let means_len = (blocks_x * blocks_y * COLOUR_MEAN_FIELDS) as usize;
    let means_values = vec![128.0_f32; means_len];
    let means = gpu.upload(&means_values)?;
    let reading_codes = synthetic_reading_codes();
    let readings = gpu.upload(&reading_codes)?;

    let launch = move |gpu: &GpuClient| run_cell_colour(gpu, &means, &readings, FRAME);

    Ok(launch)
}

fn map_predict_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let reading_codes = synthetic_reading_codes();
    let readings = gpu.upload(&reading_codes)?;
    let coefficient_values = vec![0.1_f32; COEFF_WORDS as usize];
    let coefficients = gpu.upload(&coefficient_values)?;
    let map = gpu.alloc(u64::from(cell_count()) * WORD_BYTES)?;

    let launch = move |gpu: &GpuClient| run_map_predict(gpu, &readings, &coefficients, &map, FRAME);

    Ok(launch)
}

fn scene_cells_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let blocks_x = WIDTH.div_ceil(FINE_STEP);
    let blocks_y = HEIGHT.div_ceil(FINE_STEP);
    let member_words = (blocks_x * blocks_y * 2) as usize;
    let total_words = LAGS.len() * member_words;
    let data = CellStackData {
        width: WIDTH,
        height: HEIGHT,
        plane: make_synthetic_frame(WIDTH, HEIGHT, 1),
        lags: LAGS.to_vec(),
        vectors: vec![0_i32; total_words],
        offsets: vec![0.0_f32; total_words],
    };
    let cells = GpuSceneCells::new(gpu, &data)?;

    let launch = move |gpu: &GpuClient| cells.queue(gpu);

    Ok(launch)
}
