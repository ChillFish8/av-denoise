use std::sync::Arc;

use av_denoise_core::bench_api::noise_colour::{ColourMeasurement, ColourStage};
use av_denoise_core::bench_api::noise_kernels::{noise_select_histogram, noise_select_resolve};
use av_denoise_core::bench_api::noise_reading::{NoiseReading, ReadingOptions, ReadingStage};
use av_denoise_core::bench_api::noise_select::{
    SAMPLE_RUN_ACCEPTED,
    SELECT_CUBE_THREADS,
    SELECT_QUERY_WORDS,
    SELECT_TAG_WORDS,
    SelectQuery,
    TAG_ACCEPTED,
    UNTAGGED,
    histogram_len,
    order_key_host,
    pass_rows,
    query_table,
    read_pass,
    resolve_cube_threads,
    sample_lanes_per_block,
    sample_queries,
    sample_tags,
    state_len,
    tag_table,
};
use av_denoise_core::bench_api::{MAX_GRID_1D, SAMPLE_RUN_RHO, TAG_RHO};
use cubecl::benchmark::{Benchmark, ProfileDuration};
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{HEIGHT, WIDTH, block_sync, make_synthetic_frame};

/// The 16x16 noise blocks of a 1080p plane, counting the partial blocks at the edges.
const BLOCKS: u32 = WIDTH.div_ceil(16) * HEIGHT.div_ceil(16);

/// The channels of a luma plane.
const LUMA_CHANNELS: u32 = 1;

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

/// One launch of the radix select on the 1080p luma sample batch.
///
/// Values are sigma-like, between 2 and 12 out of 255, with rho between 0 and 0.6, so most keys share
/// a few pass-0 bins and same-address contention shows. The histogram and state are refilled from
/// the batch as it stood before the timed launch, outside the timed span.
pub struct SelectBench {
    pub client: Client,
    pub stage: SelectStage,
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
pub struct BatchData {
    /// The order key of each element.
    pub keys: Vec<u32>,
    /// The tag of each element, or `UNTAGGED`.
    pub tags: Vec<u32>,
    /// The tags elements may carry.
    pub tag_count: u32,
    /// The queries the batch answers, grouped by tag.
    pub queries: Vec<SelectQuery>,
}

impl BatchData {
    fn len(&self) -> u32 {
        self.keys.len() as u32
    }

    /// A minimum count of 0 for every tag.
    pub fn min_counts(&self) -> Vec<u32> {
        vec![0; self.tag_count as usize]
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
        let min_counts = self.min_counts();
        let query_words = query_table(&self.queries, self.tag_count);
        let tag_words = tag_table(&self.queries, &min_counts);

        (query_words, tag_words)
    }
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

/// The 1080p luma sample batch in the production layout, with every tenth block rejected.
///
/// Each accepted block tags its sigma, its rho and its accepted flag lane. The second channel's
/// sigma lanes stay untagged, as they do on a luma plane.
pub fn luma_sample() -> BatchData {
    let lanes = sample_lanes_per_block(LUMA_CHANNELS) * BLOCKS;
    let mut keys = vec![0_u32; lanes as usize];
    let mut tags = vec![UNTAGGED; lanes as usize];

    for block in 0..BLOCKS {
        let accepted = block % 10 != 0;
        if !accepted {
            continue;
        }

        let sigma_lane = block as usize;
        let sigma = sigma_like(block);
        keys[sigma_lane] = order_key_host(sigma);
        tags[sigma_lane] = 0;

        let rho_lane = (SAMPLE_RUN_RHO * BLOCKS + block) as usize;
        let rho_unit = hashed_unit(block + BLOCKS);
        let rho = 0.6 * rho_unit;
        keys[rho_lane] = order_key_host(rho);
        tags[rho_lane] = TAG_RHO;

        let accepted_lane = (SAMPLE_RUN_ACCEPTED * BLOCKS + block) as usize;
        tags[accepted_lane] = TAG_ACCEPTED;
    }

    BatchData {
        keys,
        tags,
        tag_count: sample_tags(LUMA_CHANNELS),
        queries: sample_queries(LUMA_CHANNELS),
    }
}

impl SelectBench {
    fn data(&self) -> BatchData {
        luma_sample()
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
        let (query_words, tag_words) = data.tables();
        let histogram_zeros = vec![0u32; data.histogram_len() as usize];
        let state_zeros = vec![0u32; data.state_len() as usize];
        let result_zeros = vec![0u32; data.query_count() as usize];

        let input = SelectInput {
            keys: self.upload_words(&data.keys),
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
        format!("noise_select/{stage}/1080p_luma")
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
/// most blocks are static noise. The launches before the timed one run in `prepare`.
pub struct ReadingBench {
    pub client: Client,
    pub stage: ReadingStage,
    pub chroma: bool,
}

impl ReadingBench {
    /// The width, height and channels of the plane.
    pub fn plane(&self) -> (u32, u32, u32) {
        if self.chroma {
            (WIDTH / 2, HEIGHT / 2, 2)
        } else {
            (WIDTH, HEIGHT, 1)
        }
    }

    /// Two frames, the second with up to 0.02 of hashed noise added to every sample.
    pub fn ring_samples(&self) -> Vec<f32> {
        let (width, height, channels) = self.plane();
        let frame = make_synthetic_frame(width, height, channels);
        let mut ring = frame.clone();

        for (index, &sample) in frame.iter().enumerate() {
            let unit = hashed_unit(index as u32);
            let noisy = sample + 0.04 * (unit - 0.5);
            ring.push(noisy);
        }

        ring
    }

    fn ring(&self) -> Handle {
        let ring = self.ring_samples();
        let bytes = f32::as_bytes(&ring);
        self.client.create_from_slice(bytes)
    }
}

impl Benchmark for ReadingBench {
    type Input = Arc<NoiseReading>;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let (width, height, channels) = self.plane();
        let ring = self.ring();
        let options = ReadingOptions {
            offset_tables: None,
            frame_spectrum: false,
        };
        let reading = NoiseReading::new(&self.client, width, height, channels, &ring, options)
            .expect("the stats queue");
        reading.queue_before(self.stage);

        self.sync();

        Arc::new(reading)
    }

    fn profile_full(&self, args: Self::Input) -> Result<ProfileDuration, String> {
        let profiled = self
            .client
            .profile(|| args.queue_stage(self.stage), "noise_reading");
        let (_, duration) = profiled.map_err(|error| format!("profile failed: {error:?}"))?;

        Ok(duration)
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        args.queue_stage(self.stage);

        Ok(())
    }

    fn name(&self) -> String {
        let stage = match self.stage {
            ReadingStage::BlockDerive => "block_derive",
            ReadingStage::BlockAccept => "block_accept",
            ReadingStage::SampleFinish => "sample_finish",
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
    /// A window fold over a full window of one reading with a sample.
    Window,
    /// A window fold that also writes the offset tables of a radius 2 search window.
    WindowWithTables,
    /// The copy of one reading into the history.
    Record,
}

/// The search radius the offset table fold row writes tables for.
const FOLD_TABLE_RADIUS: u32 = 2;

/// The channel count of the luma plane every fold row folds.
pub const FOLD_CHANNELS: u32 = 1;

/// Times one launch of the stream state on a 1080p luma plane.
///
/// `prepare` measures a reading into slot 1, which has a sample, records it as every frame of a full
/// window and folds that window once.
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
        let source = ReadingBench {
            client: self.client.clone(),
            stage: ReadingStage::SampleFinish,
            chroma: false,
        };
        let ring = source.ring();
        let offset_tables = (self.stage == FoldStage::WindowWithTables).then_some(FOLD_TABLE_RADIUS);
        let options = ReadingOptions {
            offset_tables,
            frame_spectrum: false,
        };
        let reading = NoiseReading::new(&self.client, WIDTH, HEIGHT, FOLD_CHANNELS, &ring, options)
            .expect("the stats queue");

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
