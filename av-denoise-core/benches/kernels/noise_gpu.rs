use std::ops::Range;
use std::sync::Arc;

use av_denoise_core::bench_api::noise_colour::{ColourMeasurement, ColourStage};
use av_denoise_core::bench_api::noise_kernels::{noise_select_histogram, noise_select_resolve};
use av_denoise_core::bench_api::noise_reading::{NoiseReading, ReadingOptions, ReadingStage};
use av_denoise_core::bench_api::noise_select::{
    RankRule,
    SELECT_CUBE_THREADS,
    SELECT_QUERY_WORDS,
    SELECT_TAG_WORDS,
    SelectQuery,
    UNTAGGED,
    histogram_len,
    order_key_host,
    pass_rows,
    query_table,
    read_pass,
    resolve_cube_threads,
    state_len,
    tag_table,
};
use av_denoise_core::bench_api::{
    MAX_GRID_1D,
    NOISE_CHANNELS,
    SAMPLE_RUN_QUARTERS,
    SAMPLE_RUN_RHO,
    TAG_QUARTER,
    TAG_RHO,
    TEMPORAL_QUARTERS,
};
use cubecl::benchmark::{Benchmark, ProfileDuration};
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{HEIGHT, WIDTH, block_sync, make_synthetic_frame};

/// The 16x16 noise blocks of a 1080p plane.
const BLOCKS: u32 = (WIDTH / 16) * (HEIGHT / 16);
/// Noise blocks across one 1080p row.
const BLOCKS_X: u32 = WIDTH / 16;
/// Luma bins of the noise curve.
const CURVE_BINS: u32 = 16;

const PERCENTILE_RULES: [RankRule; 4] = [
    RankRule::MedianLow,
    RankRule::MedianHigh,
    RankRule::QuartileLow,
    RankRule::QuartileHigh,
];

const MEDIAN_RULES: [RankRule; 2] = [RankRule::MedianLow, RankRule::MedianHigh];

/// Copies `length` words of `source` over `target`.
#[cube(launch_unchecked)]
fn refill_words(source: &[u32], target: &mut [u32], #[comptime] length: u32, #[comptime] total_threads: u32) {
    let mut index = ABSOLUTE_POS_X;
    while index < length {
        target[index as usize] = source[index as usize];
        index += total_threads;
    }
}

/// Which launch of a select batch a row times.
#[derive(Clone, Copy)]
pub enum SelectStage {
    /// One histogram pass, 0, 1 or 2.
    Pass(u32),
    /// The one-cube resolve of every query's last digit.
    Resolve,
}

/// The batch a row selects over.
#[derive(Clone, Copy)]
pub enum SelectShape {
    /// The luma sample batch, with 8 lanes per block, 5 tags and 16 queries.
    LumaSample,
    /// The curve batch, with 4 quarters per block over a luma gradient, 16 tags and 32 queries.
    ///
    /// Every minimum count is 0, so every bin walks its rows.
    Curve,
}

/// One launch of the radix select on a 1080p batch shape.
///
/// Values are sigma-like, between 2 and 12 out of 255, with rho between 0 and 0.6, so most keys share
/// a few pass-0 bins and same-address contention shows. The histogram and state are refilled from
/// the batch as it stood before the timed launch, outside the timed span.
pub struct SelectBench {
    pub client: Client,
    pub stage: SelectStage,
    pub shape: SelectShape,
}

/// The arrays of one batch and the copies its histogram and state are refilled from.
#[derive(Clone)]
pub struct SelectInput {
    pub keys: Handle,
    pub tags: Handle,
    pub queries: Handle,
    pub tag_ranges: Handle,
    pub histogram: Handle,
    pub state: Handle,
    pub values: Handle,
    pub counts: Handle,
    pub histogram_source: Handle,
    pub state_source: Handle,
}

/// The elements and queries of one batch shape.
struct BatchData {
    values: Vec<f32>,
    tags: Vec<u32>,
    tag_count: u32,
    queries: Vec<SelectQuery>,
}

impl BatchData {
    fn len(&self) -> u32 {
        self.values.len() as u32
    }

    fn query_count(&self) -> u32 {
        self.queries.len() as u32
    }

    fn histogram_len(&self) -> u32 {
        histogram_len(self.tag_count, self.query_count())
    }

    fn state_len(&self) -> u32 {
        state_len(self.query_count())
    }

    /// The query table and the tag table, with every minimum count at 0.
    fn tables(&self) -> (Vec<u32>, Vec<u32>) {
        let min_counts = vec![0u32; self.tag_count as usize];
        let query_words = query_table(&self.queries, self.tag_count);
        let tag_words = tag_table(&self.queries, &min_counts);

        (query_words, tag_words)
    }
}

/// Every rule in `rules` for every tag in `tags`, grouped by tag.
fn queries_for(tags: Range<u32>, rules: &[RankRule]) -> Vec<SelectQuery> {
    let mut queries = Vec::new();

    for tag in tags {
        for &rule in rules {
            queries.push(SelectQuery { tag, rule });
        }
    }

    queries
}

/// A value between 0 and 1 from a hash of `index`.
fn hashed_unit(index: u32) -> f32 {
    let mut hash = index.wrapping_mul(0x9E37_79B9);
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x2C1B_3C6D);
    hash ^= hash >> 12;

    (hash >> 8) as f32 / (1u32 << 24) as f32
}

fn sigma_like(index: u32) -> f32 {
    let unit = hashed_unit(index);
    (2.0 + 10.0 * unit) / 255.0
}

/// The luma sample batch of each accepted block's sigma, rho and four quarter sigmas.
fn luma_sample() -> BatchData {
    let quarter_base = (SAMPLE_RUN_QUARTERS * BLOCKS) as usize;
    let lanes = quarter_base + (TEMPORAL_QUARTERS * BLOCKS) as usize;
    let mut values = vec![0.0f32; lanes];
    let mut tags = vec![UNTAGGED; lanes];

    for block in 0..BLOCKS {
        let accepted = block % 10 != 0;
        if !accepted {
            continue;
        }

        let sigma_lane = block as usize;
        values[sigma_lane] = sigma_like(block);
        tags[sigma_lane] = 0;

        let rho_lane = (SAMPLE_RUN_RHO * BLOCKS + block) as usize;
        let rho_unit = hashed_unit(block + BLOCKS);
        values[rho_lane] = 0.6 * rho_unit;
        tags[rho_lane] = TAG_RHO;

        for quarter in 0..TEMPORAL_QUARTERS {
            let quarter_index = TEMPORAL_QUARTERS * block + quarter;
            let quarter_lane = quarter_base + quarter_index as usize;
            values[quarter_lane] = sigma_like(quarter_index + 2 * BLOCKS);
            tags[quarter_lane] = TAG_QUARTER;
        }
    }

    let mut queries = queries_for(0..NOISE_CHANNELS, &PERCENTILE_RULES);
    let median_queries = queries_for(TAG_RHO..TAG_QUARTER + 1, &MEDIAN_RULES);
    queries.extend(median_queries);

    BatchData {
        values,
        tags,
        tag_count: TAG_QUARTER + 1,
        queries,
    }
}

/// The curve batch of every flat quarter's sigma, tagged with its bin on a horizontal luma gradient.
fn curve() -> BatchData {
    let lanes = (4 * BLOCKS) as usize;
    let mut values = vec![0.0f32; lanes];
    let mut tags = vec![UNTAGGED; lanes];
    let quarters_x = 2 * BLOCKS_X;

    for block in 0..BLOCKS {
        for quarter in 0..4 {
            let lane = 4 * block + quarter;
            let flat = lane % 7 != 0;
            if !flat {
                continue;
            }

            let quarter_x = 2 * (block % BLOCKS_X) + quarter % 2;
            let luma = (quarter_x as f32 + 0.5) / quarters_x as f32;
            let bin = (luma * CURVE_BINS as f32) as u32;
            values[lane as usize] = sigma_like(lane);
            tags[lane as usize] = bin.min(CURVE_BINS - 1);
        }
    }

    let queries = queries_for(0..CURVE_BINS, &MEDIAN_RULES);

    BatchData {
        values,
        tags,
        tag_count: CURVE_BINS,
        queries,
    }
}

impl SelectBench {
    fn data(&self) -> BatchData {
        match self.shape {
            SelectShape::LumaSample => luma_sample(),
            SelectShape::Curve => curve(),
        }
    }

    fn upload_words(&self, words: &[u32]) -> Handle {
        let bytes = u32::as_bytes(words);
        self.client.create_from_slice(bytes)
    }

    fn queue_pass(&self, input: &SelectInput, data: &BatchData, pass: u32) {
        let len = data.len();
        let cubes = len.div_ceil(SELECT_CUBE_THREADS);
        let query_words = (data.query_count() * SELECT_QUERY_WORDS) as usize;
        let tag_words = (data.tag_count * SELECT_TAG_WORDS) as usize;
        let query_count = data.query_count();
        let reads = read_pass(pass);
        let (rows_in, rows_in_len) = pass_rows(&input.histogram, data.tag_count, query_count, reads);
        let (rows_out, rows_out_len) = pass_rows(&input.histogram, data.tag_count, query_count, pass);

        unsafe {
            noise_select_histogram::launch_unchecked(
                &self.client,
                CubeCount::new_1d(cubes),
                CubeDim::new_1d(SELECT_CUBE_THREADS),
                BufferArg::from_raw_parts(input.keys.clone(), len as usize),
                BufferArg::from_raw_parts(input.tags.clone(), len as usize),
                BufferArg::from_raw_parts(input.queries.clone(), query_words),
                BufferArg::from_raw_parts(input.tag_ranges.clone(), tag_words),
                BufferArg::from_raw_parts(rows_in, rows_in_len),
                BufferArg::from_raw_parts(rows_out, rows_out_len),
                BufferArg::from_raw_parts(input.state.clone(), data.state_len() as usize),
                pass,
                len,
                data.tag_count,
                data.query_count(),
            );
        }
    }

    fn queue_resolve(&self, input: &SelectInput, data: &BatchData) {
        let threads = resolve_cube_threads(&self.client);
        let query_count = data.query_count();
        let query_words = (query_count * SELECT_QUERY_WORDS) as usize;
        let tag_words = (data.tag_count * SELECT_TAG_WORDS) as usize;

        unsafe {
            noise_select_resolve::launch_unchecked(
                &self.client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(threads),
                BufferArg::from_raw_parts(input.histogram.clone(), data.histogram_len() as usize),
                BufferArg::from_raw_parts(input.state.clone(), data.state_len() as usize),
                BufferArg::from_raw_parts(input.queries.clone(), query_words),
                BufferArg::from_raw_parts(input.tag_ranges.clone(), tag_words),
                BufferArg::from_raw_parts(input.values.clone(), query_count as usize),
                BufferArg::from_raw_parts(input.counts.clone(), query_count as usize),
                data.tag_count,
                query_count,
                threads,
            );
        }
    }

    fn refill(&self, source: &Handle, target: &Handle, length: u32) {
        let dim = 256u32;
        let grid = length.div_ceil(dim).min(MAX_GRID_1D);
        let source_arg = unsafe { BufferArg::from_raw_parts(source.clone(), length as usize) };
        let target_arg = unsafe { BufferArg::from_raw_parts(target.clone(), length as usize) };

        unsafe {
            refill_words::launch_unchecked(
                &self.client,
                CubeCount::new_1d(grid),
                CubeDim::new_1d(dim),
                source_arg,
                target_arg,
                length,
                grid * dim,
            );
        }
    }

    fn queue_stage(&self, input: &SelectInput, data: &BatchData) {
        match self.stage {
            SelectStage::Pass(pass) => self.queue_pass(input, data, pass),
            SelectStage::Resolve => self.queue_resolve(input, data),
        }
    }

    /// The passes that run before the timed stage.
    fn passes_before(&self) -> u32 {
        match self.stage {
            SelectStage::Pass(pass) => pass,
            SelectStage::Resolve => 3,
        }
    }
}

impl Benchmark for SelectBench {
    type Input = SelectInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let data = self.data();
        let keys: Vec<u32> = data.values.iter().copied().map(order_key_host).collect();
        let (query_words, tag_words) = data.tables();
        let histogram_zeros = vec![0u32; data.histogram_len() as usize];
        let state_zeros = vec![0u32; data.state_len() as usize];
        let result_zeros = vec![0u32; data.query_count() as usize];

        let input = SelectInput {
            keys: self.upload_words(&keys),
            tags: self.upload_words(&data.tags),
            queries: self.upload_words(&query_words),
            tag_ranges: self.upload_words(&tag_words),
            histogram: self.upload_words(&histogram_zeros),
            state: self.upload_words(&state_zeros),
            values: self.upload_words(&result_zeros),
            counts: self.upload_words(&result_zeros),
            histogram_source: self.upload_words(&histogram_zeros),
            state_source: self.upload_words(&state_zeros),
        };

        for pass in 0..self.passes_before() {
            self.queue_pass(&input, &data, pass);
        }

        self.refill(&input.histogram, &input.histogram_source, data.histogram_len());
        self.refill(&input.state, &input.state_source, data.state_len());
        self.sync();

        input
    }

    /// Refills the histogram and state, then times the stage on the device with the refill
    /// outside the span.
    fn profile_full(&self, args: Self::Input) -> Result<ProfileDuration, String> {
        let data = self.data();
        self.refill(&args.histogram_source, &args.histogram, data.histogram_len());
        self.refill(&args.state_source, &args.state, data.state_len());
        self.sync();

        let profiled = self
            .client
            .profile(|| self.queue_stage(&args, &data), "noise_select");
        let (_, duration) = profiled.map_err(|error| format!("profile failed: {error:?}"))?;

        Ok(duration)
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let data = self.data();
        self.queue_stage(&args, &data);

        Ok(())
    }

    fn name(&self) -> String {
        let stage = match self.stage {
            SelectStage::Pass(pass) => format!("histogram_pass{pass}"),
            SelectStage::Resolve => "resolve".to_string(),
        };
        let shape = match self.shape {
            SelectShape::LumaSample => "luma",
            SelectShape::Curve => "curve",
        };

        format!("noise_select/{stage}/1080p_{shape}")
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        let data = self.data();
        let len = data.len() as usize;
        let tag_count = data.tag_count as usize;
        let query_count = data.queries.len();

        vec![vec![len, tag_count, query_count]]
    }
}

/// One launch of a slot's noise reading on a 1080p luma or chroma plane.
///
/// The stats come from the real stats kernels over a frame and a copy with hashed noise added, so
/// most blocks are static noise. The launches before the timed one run in `prepare`. The luma rows
/// measure the quarter fields, as nl4d does, except the plain finish row, which leaves the curve
/// out. The curve batch's passes add to its histogram, so it is refilled from a copy outside the
/// timed span.
pub struct ReadingBench {
    pub client: Client,
    pub stage: ReadingStage,
    pub chroma: bool,
    /// Whether a luma row reads a smooth luma gradient, whose quarters fill every curve bin, and
    /// builds the curve.
    pub curve: bool,
}

/// A prepared reading and the copies of its batch buffers.
#[derive(Clone)]
pub struct ReadingInput {
    pub reading: Arc<NoiseReading>,
    /// Each batch buffer, its copy and its length in words.
    pub buffers: Vec<(Handle, Handle, u32)>,
}

impl ReadingBench {
    /// The width, height and channels of the plane.
    fn plane(&self) -> (u32, u32, u32) {
        if self.chroma {
            (WIDTH / 2, HEIGHT / 2, 2)
        } else {
            (WIDTH, HEIGHT, 1)
        }
    }

    /// Whether the stats carry the luma quarter fields.
    fn luma_fields(&self) -> bool {
        let finish = self.stage == ReadingStage::SampleFinish;
        let plain_finish = finish && !self.curve;

        !self.chroma && !plain_finish
    }

    /// A horizontal luma gradient between 0.05 and 0.95, gently bent along each column.
    fn gradient_frame(&self) -> Vec<f32> {
        let mut frame = Vec::with_capacity((WIDTH * HEIGHT) as usize);
        let span = (WIDTH - 1) as f32;

        for y in 0..HEIGHT {
            let bend = 0.02 * (y as f32 * 0.01).sin();

            for x in 0..WIDTH {
                let ramp = 0.05 + 0.9 * x as f32 / span;
                let sample = (ramp + bend).clamp(0.05, 0.95);
                frame.push(sample);
            }
        }

        frame
    }

    /// Two frames, the second with up to 0.02 of hashed noise added to every sample.
    fn ring(&self) -> Handle {
        let (width, height, channels) = self.plane();
        let frame = if self.curve {
            self.gradient_frame()
        } else {
            make_synthetic_frame(width, height, channels)
        };
        let mut ring = frame.clone();

        for (index, &sample) in frame.iter().enumerate() {
            let unit = hashed_unit(index as u32);
            let noisy = sample + 0.04 * (unit - 0.5);
            ring.push(noisy);
        }

        let bytes = f32::as_bytes(&ring);
        self.client.create_from_slice(bytes)
    }

    fn refill_buffers(&self, buffers: &[(Handle, Handle, u32)], restore: bool) {
        for (buffer, copy, length) in buffers {
            if restore {
                self.refill(copy, buffer, *length);
            } else {
                self.refill(buffer, copy, *length);
            }
        }
    }

    fn refill(&self, source: &Handle, target: &Handle, length: u32) {
        let dim = 256u32;
        let grid = length.div_ceil(dim).min(MAX_GRID_1D);
        let source_arg = unsafe { BufferArg::from_raw_parts(source.clone(), length as usize) };
        let target_arg = unsafe { BufferArg::from_raw_parts(target.clone(), length as usize) };

        unsafe {
            refill_words::launch_unchecked(
                &self.client,
                CubeCount::new_1d(grid),
                CubeDim::new_1d(dim),
                source_arg,
                target_arg,
                length,
                grid * dim,
            );
        }
    }
}

impl Benchmark for ReadingBench {
    type Input = ReadingInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let (width, height, channels) = self.plane();
        let ring = self.ring();
        let options = ReadingOptions {
            luma_fields: self.luma_fields(),
            offset_tables: None,
            frame_spectrum: false,
        };
        let reading = NoiseReading::new(&self.client, width, height, channels, &ring, options)
            .expect("the stats queue");
        reading.queue_before(self.stage);

        let mut buffers = Vec::new();
        if self.stage == ReadingStage::CurveBatch {
            for (buffer, length) in reading.curve_batch_buffers() {
                let bytes = length as usize * size_of::<u32>();
                let copy = self.client.empty(bytes);
                buffers.push((buffer, copy, length));
            }
        }

        self.refill_buffers(&buffers, false);
        self.sync();

        ReadingInput {
            reading: Arc::new(reading),
            buffers,
        }
    }

    /// Refills the curve batch's buffers, then times the stage on the device with the refill
    /// outside the span.
    fn profile_full(&self, args: Self::Input) -> Result<ProfileDuration, String> {
        self.refill_buffers(&args.buffers, true);
        self.sync();

        let profiled = self
            .client
            .profile(|| args.reading.queue_stage(self.stage), "noise_reading");
        let (_, duration) = profiled.map_err(|error| format!("profile failed: {error:?}"))?;

        Ok(duration)
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        args.reading.queue_stage(self.stage);

        Ok(())
    }

    fn name(&self) -> String {
        let stage = match (self.stage, self.curve) {
            (ReadingStage::BlockDerive, _) => "block_derive",
            (ReadingStage::BlockAccept, _) => "block_accept",
            (ReadingStage::CurveBins, _) => "curve_bins",
            (ReadingStage::CurveBatch, _) => "curve_batch",
            (ReadingStage::SampleFinish, false) => "sample_finish",
            (ReadingStage::SampleFinish, true) => "sample_finish_curve",
        };
        let plane = if self.chroma { "chroma" } else { "luma" };

        format!("noise_reading/{stage}/1080p_{plane}")
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        let (width, height, channels) = self.plane();

        vec![vec![width as usize, height as usize, channels as usize]]
    }
}

/// Which launch of the stream state a fold row times.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FoldStage {
    /// A window fold over a full window of one reading with a sample and a curve.
    Window,
    /// A window fold that also writes the offset tables of a radius 2 search window.
    WindowWithTables,
    /// The copy of one reading into the history.
    Record,
}

/// The search radius the offset table fold row writes tables for.
const FOLD_TABLE_RADIUS: u32 = 2;

/// Times one launch of the stream state on a 1080p luma plane.
///
/// `prepare` measures a reading of the smooth gradient into slot 1, which has a sample and a
/// curve, records it as every frame of a full window and folds that window once.
pub struct FoldBench {
    pub client: Client,
    pub stage: FoldStage,
}

impl FoldBench {
    fn queue_stage(&self, reading: &NoiseReading) {
        match self.stage {
            FoldStage::Record => reading.queue_record(),
            FoldStage::Window | FoldStage::WindowWithTables => {
                reading.queue_window_fold().expect("the window fold queues")
            },
        }
    }
}

impl Benchmark for FoldBench {
    type Input = Arc<NoiseReading>;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let gradient = ReadingBench {
            client: self.client.clone(),
            stage: ReadingStage::SampleFinish,
            chroma: false,
            curve: true,
        };
        let ring = gradient.ring();
        let offset_tables = (self.stage == FoldStage::WindowWithTables).then_some(FOLD_TABLE_RADIUS);
        let options = ReadingOptions {
            luma_fields: true,
            offset_tables,
            frame_spectrum: false,
        };
        let reading =
            NoiseReading::new(&self.client, WIDTH, HEIGHT, 1, &ring, options).expect("the stats queue");

        reading.queue_reading();
        reading.record_window();
        reading.queue_window_fold().expect("the window fold queues");

        self.sync();

        Arc::new(reading)
    }

    fn profile_full(&self, args: Self::Input) -> Result<ProfileDuration, String> {
        let profiled = self.client.profile(|| self.queue_stage(&args), "noise_fold");
        let (_, duration) = profiled.map_err(|error| format!("profile failed: {error:?}"))?;

        Ok(duration)
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        self.queue_stage(&args);

        Ok(())
    }

    fn name(&self) -> String {
        let stage = match self.stage {
            FoldStage::Window => "window",
            FoldStage::WindowWithTables => "window_with_tables",
            FoldStage::Record => "record",
        };

        format!("noise_fold/{stage}/1080p_luma")
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        vec![vec![WIDTH as usize, HEIGHT as usize, 1]]
    }
}

/// Times one stage of the colour cell measurement on a 1080p 4:2:0 frame.
///
/// The planes drift smoothly through every colour, and every block of the stats is static with a
/// hashed grain, so every block joins a cell. `prepare` measures frame 0's block means, pools it as
/// every frame of a full noise window and sums that window, so the levels and fit rows read
/// populated cells.
pub struct ColourBench {
    pub client: Client,
    pub stage: ColourStage,
    /// Whether the pass is the chroma pass rather than the luma pass.
    pub chroma: bool,
}

impl Benchmark for ColourBench {
    type Input = Arc<ColourMeasurement>;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let measurement = ColourMeasurement::new(&self.client, WIDTH, HEIGHT, self.chroma);
        self.sync();

        Arc::new(measurement)
    }

    fn profile_full(&self, args: Self::Input) -> Result<ProfileDuration, String> {
        let profiled = self
            .client
            .profile(|| args.queue_stage(self.stage), "noise_colour_cells");
        let (_, duration) = profiled.map_err(|error| format!("profile failed: {error:?}"))?;

        Ok(duration)
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        args.queue_stage(self.stage);

        Ok(())
    }

    fn name(&self) -> String {
        let plane = match (self.stage, self.chroma) {
            (ColourStage::Means, _) => "yuv420",
            (_, false) => "luma",
            (_, true) => "chroma",
        };

        if self.stage == ColourStage::Fit {
            return format!("noise_colour_fit/1080p_{plane}");
        }

        let stage = match self.stage {
            ColourStage::Means => "means",
            ColourStage::Pool => "pool",
            ColourStage::Window => "window",
            ColourStage::Levels => "levels",
            ColourStage::Fit => unreachable!("the fit row is named above"),
        };

        format!("noise_colour_cells/{stage}/1080p_{plane}")
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        vec![vec![WIDTH as usize, HEIGHT as usize, 3]]
    }
}
