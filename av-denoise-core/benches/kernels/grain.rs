use av_denoise_core::bench_api::nl4d_kernels::{
    grain_measure,
    grain_persist,
    grain_persist_reduce,
    grain_project,
    grain_reduce_partials,
    grain_save_vectors,
};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{HEIGHT, WIDTH, block_sync, make_synthetic_frame};

pub const STEP: u32 = 8;
pub const NEIGHBOURS: u32 = 4;
pub const RING: u32 = 5;
/// The neighbour whose vectors the save row copies.
pub const SAVED_NEIGHBOUR: u32 = 2;
/// The ring entry the save row copies into.
pub const SAVED_ENTRY: u32 = 1;
const SAVE_THREADS: u32 = 256;
const CELL: u32 = 8;
/// Two histograms of 16 luma bins by 64 std buckets.
pub const HIST_TOTAL: usize = 2 * 16 * 64;
/// 46 lag sums and a pixel count, the lanes of one autocovariance record.
const RECORD_LANES: usize = 47;
/// One record and a strength group per cell.
pub const PARTIAL_LANES: usize = RECORD_LANES + 1;
const STRENGTH_GROUPS: usize = 16;
/// One record per strength group.
const GROUPED_RECORD_LANES: usize = STRENGTH_GROUPS * RECORD_LANES;
/// Frames in one grain chunk, each with its own histogram and record slot.
pub const CHUNK_FRAMES: usize = 24;
/// The chunk slot the benched frame writes, the last one.
pub const MEASURED_FRAME: usize = CHUNK_FRAMES - 1;
const REDUCE_THREADS: u32 = 128;
const EDGE_COUNT: usize = 65;
const PROJECTIONS: usize = 8;
/// Two words per projection pattern.
const PATTERN_WORDS: usize = 2 * PROJECTIONS;
/// The projections and the flat flag of one cell in one history frame.
pub const HISTORY_ENTRY_LEN: usize = PROJECTIONS + 1;
pub const HISTORY_FRAMES: u32 = 9;
pub const PERSISTENCE_LAGS: u32 = 8;
/// A cell count, auto sum and cross sum per lag.
pub const FRAME_RECORD_LEN: usize = 3 * PERSISTENCE_LAGS as usize;
const PERSIST_THREADS: u32 = 256;
/// How many luma pixels span one chroma pixel each way in 4:2:0.
const CHROMA_SUBSAMPLING: u32 = 2;
/// The Cb and Cr channels of a chroma frame.
const CHROMA_CHANNELS: u32 = 2;
/// The channel a luma frame is read on.
const LUMA_CHANNEL: u32 = 0;
/// The Cr channel of a chroma frame, after Cb.
const CR_CHANNEL: u32 = 1;
/// Cells one persisting cube adds, four per thread.
const PERSIST_BLOCK_CELLS: u32 = 4 * PERSIST_THREADS;
/// The side length of one colour block.
const COLOUR_BLOCK: u32 = 16;
/// The luma, Cb and Cr means of one colour block.
const COLOUR_MEAN_FIELDS: usize = 3;
/// The colour block luma of a chroma frame, on the 8-bit scale.
const MID_LUMA: f32 = 128.0;

/// A frame size the grain benches run at.
#[derive(Clone, Copy)]
pub struct GrainSize {
    pub width: u32,
    pub height: u32,
    pub label: &'static str,
}

impl GrainSize {
    pub fn pixels(&self) -> usize {
        (self.width * self.height) as usize
    }

    pub fn blocks(&self) -> u32 {
        self.width.div_ceil(STEP) * self.height.div_ceil(STEP)
    }

    pub fn cells(&self) -> usize {
        ((self.width / CELL) * (self.height / CELL)) as usize
    }

    pub fn persist_blocks(&self) -> u32 {
        let cells = self.cells() as u32;
        cells.div_ceil(PERSIST_BLOCK_CELLS)
    }

    pub fn persist_partials_len(&self) -> usize {
        self.persist_blocks() as usize * FRAME_RECORD_LEN
    }
}

pub const GRAIN_SIZES: &[GrainSize] = &[
    GrainSize {
        width: WIDTH,
        height: HEIGHT,
        label: "1080p",
    },
    GrainSize {
        width: 3840,
        height: 2160,
        label: "4k",
    },
];

/// Saves one neighbour's motion field into the grain export's vector ring.
pub struct GrainSaveVectorsBench {
    pub client: Client,
    pub size: GrainSize,
}

#[derive(Clone)]
pub struct GrainSaveVectorsInput {
    pub mv: Handle,
    pub conf: Handle,
    pub saved_mv: Handle,
    pub saved_conf: Handle,
}

/// The host fields a save row uploads.
pub struct SaveHost {
    /// Every neighbour's vectors, two words per block.
    pub mv: Vec<i32>,
    /// Every neighbour's confidence, one word per block.
    pub conf: Vec<f32>,
}

impl GrainSaveVectorsBench {
    /// Every neighbour's vectors and confidence.
    pub fn host_fields(&self) -> SaveHost {
        let blocks = self.size.blocks() as usize;
        let mv = vec![1i32; NEIGHBOURS as usize * blocks * 2];
        let conf = vec![0.9f32; NEIGHBOURS as usize * blocks];

        SaveHost { mv, conf }
    }
}

impl Benchmark for GrainSaveVectorsBench {
    type Input = GrainSaveVectorsInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let blocks = self.size.blocks() as usize;
        let host = self.host_fields();
        let mv_bytes = i32::as_bytes(&host.mv);
        let mv = self.client.create_from_slice(mv_bytes);
        let conf_bytes = f32::as_bytes(&host.conf);
        let conf = self.client.create_from_slice(conf_bytes);
        let saved_mv = self.client.empty(RING as usize * blocks * 2 * size_of::<i32>());
        let saved_conf = self.client.empty(RING as usize * blocks * size_of::<f32>());

        GrainSaveVectorsInput {
            mv,
            conf,
            saved_mv,
            saved_conf,
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let blocks = self.size.blocks();
        let grid = blocks.div_ceil(SAVE_THREADS);

        unsafe {
            grain_save_vectors::launch_unchecked(
                &self.client,
                CubeCount::new_1d(grid),
                CubeDim::new_1d(SAVE_THREADS),
                BufferArg::from_raw_parts(args.mv, (NEIGHBOURS * blocks * 2) as usize),
                BufferArg::from_raw_parts(args.conf, (NEIGHBOURS * blocks) as usize),
                BufferArg::from_raw_parts(args.saved_mv, (RING * blocks * 2) as usize),
                BufferArg::from_raw_parts(args.saved_conf, (RING * blocks) as usize),
                SAVED_NEIGHBOUR * blocks * 2,
                SAVED_NEIGHBOUR * blocks,
                SAVED_ENTRY,
                blocks,
                grid * SAVE_THREADS,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        format!("grain_save_vectors_{}", self.size.label)
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// Measures the source and one-frame grain of one frame.
pub struct GrainMeasureBench {
    pub client: Client,
    /// The size of the luma plane.
    pub size: GrainSize,
    /// Whether the frame is a half-resolution chroma frame of two channels, read on Cr without
    /// the luma band.
    pub chroma: bool,
}

/// The host values a measure row uploads.
pub struct MeasureHost {
    /// Two ring slots, a frame and a copy moved by one pixel.
    pub ring: Vec<f32>,
    /// The frame's denoised output.
    pub out_t: Vec<f32>,
    /// One saved entry's vectors, two words per block.
    pub saved_mv: Vec<i32>,
    /// One saved entry's confidence, one word per block.
    pub saved_conf: Vec<f32>,
    /// The std bucket edges.
    pub edges: Vec<f32>,
    /// The colour block means, one placeholder value for a luma frame.
    pub means: Vec<f32>,
    /// Every chunk frame's zeroed histograms.
    pub hist: Vec<i32>,
}

impl GrainMeasureBench {
    /// The size of the measured plane.
    pub fn plane(&self) -> GrainSize {
        if !self.chroma {
            return self.size;
        }

        GrainSize {
            width: self.size.width / CHROMA_SUBSAMPLING,
            height: self.size.height / CHROMA_SUBSAMPLING,
            label: self.size.label,
        }
    }

    pub fn channels(&self) -> u32 {
        if self.chroma { CHROMA_CHANNELS } else { 1 }
    }

    /// The colour blocks in one row, 0 for a luma frame.
    pub fn means_blocks_x(&self) -> u32 {
        if !self.chroma {
            return 0;
        }

        let plane = self.plane();
        plane.width.div_ceil(COLOUR_BLOCK)
    }

    /// Values in the bound block means, one placeholder value for a luma frame.
    fn means_len(&self) -> usize {
        if !self.chroma {
            return 1;
        }

        let plane = self.plane();
        let blocks_y = plane.height.div_ceil(COLOUR_BLOCK);
        let blocks = self.means_blocks_x() * blocks_y;

        blocks as usize * COLOUR_MEAN_FIELDS
    }

    pub fn host(&self) -> MeasureHost {
        let plane = self.plane();
        let channels = self.channels() as usize;
        let samples = plane.pixels() * channels;
        let blocks = plane.blocks() as usize;

        // Two ring slots, a frame and a copy moved by one pixel, so every cell has per-pixel grain.
        let frame = make_synthetic_frame(plane.width, plane.height, channels as u32);
        let (first_pixel, rest) = frame.split_at(channels);
        let mut ring = frame.clone();
        ring.extend_from_slice(rest);
        ring.extend_from_slice(first_pixel);

        // A flat output with a small per-pixel ripple inside the flat gate.
        let out_t = (0..samples)
            .map(|index| 0.5 + 0.001 * ((index % 7) as f32 - 3.0))
            .collect();

        MeasureHost {
            ring,
            out_t,
            saved_mv: vec![0i32; blocks * 2],
            saved_conf: vec![1.0f32; blocks],
            edges: (0..EDGE_COUNT).map(|index| index as f32 * 0.002).collect(),
            means: vec![MID_LUMA; self.means_len()],
            hist: vec![0i32; CHUNK_FRAMES * HIST_TOTAL],
        }
    }
}

#[derive(Clone)]
pub struct GrainMeasureInput {
    pub input: Handle,
    pub out_t: Handle,
    pub saved_mv: Handle,
    pub saved_conf: Handle,
    pub edges: Handle,
    pub luma_means: Handle,
    pub hist: Handle,
    pub partials: Handle,
}

impl Benchmark for GrainMeasureBench {
    type Input = GrainMeasureInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let cells = self.plane().cells();
        let host = self.host();

        let ring_bytes = f32::as_bytes(&host.ring);
        let input = self.client.create_from_slice(ring_bytes);
        let out_t_bytes = f32::as_bytes(&host.out_t);
        let out_t = self.client.create_from_slice(out_t_bytes);
        let saved_mv_bytes = i32::as_bytes(&host.saved_mv);
        let saved_mv = self.client.create_from_slice(saved_mv_bytes);
        let saved_conf_bytes = f32::as_bytes(&host.saved_conf);
        let saved_conf = self.client.create_from_slice(saved_conf_bytes);
        let edges_bytes = f32::as_bytes(&host.edges);
        let edges = self.client.create_from_slice(edges_bytes);
        let means_bytes = f32::as_bytes(&host.means);
        let luma_means = self.client.create_from_slice(means_bytes);
        let hist_bytes = i32::as_bytes(&host.hist);
        let hist = self.client.create_from_slice(hist_bytes);
        let partials = self.client.empty(cells * PARTIAL_LANES * size_of::<f32>());

        GrainMeasureInput {
            input,
            out_t,
            saved_mv,
            saved_conf,
            edges,
            luma_means,
            hist,
            partials,
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let plane = self.plane();
        let width = plane.width;
        let height = plane.height;
        let channels = self.channels();
        let samples = plane.pixels() * channels as usize;
        let blocks = plane.blocks() as usize;
        let cells = plane.cells();
        let blocks_x = width.div_ceil(STEP);
        let blocks_y = height.div_ceil(STEP);
        let hist_offset = (MEASURED_FRAME * HIST_TOTAL) as u32;
        let channel = if self.chroma { CR_CHANNEL } else { LUMA_CHANNEL };
        let luma_band = !self.chroma;
        let has_luma_means = u32::from(self.chroma);

        unsafe {
            grain_measure::launch_unchecked(
                &self.client,
                CubeCount::new_2d(width / CELL, height / CELL),
                CubeDim::new_2d(CELL, CELL),
                channels as usize,
                BufferArg::from_raw_parts(args.input, 2 * samples),
                BufferArg::from_raw_parts(args.out_t, samples),
                BufferArg::from_raw_parts(args.saved_mv, blocks * 2),
                BufferArg::from_raw_parts(args.saved_conf, blocks),
                BufferArg::from_raw_parts(args.edges, EDGE_COUNT),
                BufferArg::from_raw_parts(args.luma_means, self.means_len()),
                BufferArg::from_raw_parts(args.hist, CHUNK_FRAMES * HIST_TOTAL),
                BufferArg::from_raw_parts(args.partials, cells * PARTIAL_LANES),
                0u32,
                1u32,
                0u32,
                1u32,
                has_luma_means,
                hist_offset,
                width,
                height,
                channels,
                blocks_x,
                blocks_y,
                STEP,
                channel,
                luma_band,
                self.means_blocks_x(),
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        if self.chroma {
            return format!("grain_measure_chroma_{}", self.size.label);
        }

        format!("grain_measure_{}", self.size.label)
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// Adds every cell's partials of one frame into its strength group's chunk record.
pub struct GrainReducePartialsBench {
    pub client: Client,
    pub size: GrainSize,
}

#[derive(Clone)]
pub struct GrainReducePartialsInput {
    pub partials: Handle,
    pub chunk: Handle,
}

/// The host values a reduce row uploads.
pub struct ReduceHost {
    /// Every cell's partial.
    pub partials: Vec<f32>,
    /// The zeroed chunk the partials add into.
    pub chunk: Vec<f32>,
}

impl GrainReducePartialsBench {
    /// Every cell's partial, the cells spread over every strength group, and a zeroed chunk.
    pub fn host(&self) -> ReduceHost {
        let cells = self.size.cells();
        let mut partials = Vec::with_capacity(cells * PARTIAL_LANES);
        for cell in 0..cells {
            partials.extend_from_slice(&[0.5f32; RECORD_LANES]);
            partials.push((cell % STRENGTH_GROUPS) as f32);
        }

        let chunk = vec![0.0f32; CHUNK_FRAMES * GROUPED_RECORD_LANES];

        ReduceHost { partials, chunk }
    }

    /// The first value of the benched frame's records in the chunk.
    pub fn record_offset(&self) -> u32 {
        (MEASURED_FRAME * GROUPED_RECORD_LANES) as u32
    }
}

impl Benchmark for GrainReducePartialsBench {
    type Input = GrainReducePartialsInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let host = self.host();

        let partials_bytes = f32::as_bytes(&host.partials);
        let partials = self.client.create_from_slice(partials_bytes);
        let chunk_bytes = f32::as_bytes(&host.chunk);
        let chunk = self.client.create_from_slice(chunk_bytes);

        GrainReducePartialsInput { partials, chunk }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let cells = self.size.cells();
        let record_offset = self.record_offset();

        unsafe {
            grain_reduce_partials::launch_unchecked(
                &self.client,
                CubeCount::new_1d(RECORD_LANES as u32),
                CubeDim::new_1d(REDUCE_THREADS),
                BufferArg::from_raw_parts(args.partials, cells * PARTIAL_LANES),
                BufferArg::from_raw_parts(args.chunk, CHUNK_FRAMES * GROUPED_RECORD_LANES),
                record_offset,
                cells as u32,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        format!("grain_reduce_partials_{}", self.size.label)
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// Projects every cell of one frame into a persistence history slot.
pub struct GrainProjectBench {
    pub client: Client,
    /// The size of the luma plane.
    pub size: GrainSize,
    /// Whether the frame is a half-resolution chroma frame of two channels, read on Cr without
    /// the luma band.
    pub chroma: bool,
}

/// The host values a project row uploads.
pub struct ProjectHost {
    /// The noisy frame.
    pub input: Vec<f32>,
    /// The frame's denoised output.
    pub output: Vec<f32>,
    /// The projection sign patterns.
    pub patterns: Vec<u32>,
}

impl GrainProjectBench {
    /// The size of the projected plane.
    pub fn plane(&self) -> GrainSize {
        if !self.chroma {
            return self.size;
        }

        GrainSize {
            width: self.size.width / CHROMA_SUBSAMPLING,
            height: self.size.height / CHROMA_SUBSAMPLING,
            label: self.size.label,
        }
    }

    pub fn channels(&self) -> u32 {
        if self.chroma { CHROMA_CHANNELS } else { 1 }
    }

    pub fn host(&self) -> ProjectHost {
        let plane = self.plane();
        let channels = self.channels();
        let samples = plane.pixels() * channels as usize;
        let patterns = (0..PATTERN_WORDS as u32)
            .map(|index| 0x5A5A_5A5Au32.rotate_left(index))
            .collect();

        ProjectHost {
            input: make_synthetic_frame(plane.width, plane.height, channels),
            output: vec![0.5f32; samples],
            patterns,
        }
    }
}

#[derive(Clone)]
pub struct GrainProjectInput {
    pub input: Handle,
    pub output: Handle,
    pub patterns: Handle,
    pub history: Handle,
}

impl Benchmark for GrainProjectBench {
    type Input = GrainProjectInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let plane = self.plane();
        let history_len = HISTORY_FRAMES as usize * plane.cells() * HISTORY_ENTRY_LEN;
        let host = self.host();

        let frame_bytes = f32::as_bytes(&host.input);
        let input = self.client.create_from_slice(frame_bytes);
        let output_bytes = f32::as_bytes(&host.output);
        let output = self.client.create_from_slice(output_bytes);
        let patterns_bytes = u32::as_bytes(&host.patterns);
        let patterns = self.client.create_from_slice(patterns_bytes);
        let history = self.client.empty(history_len * size_of::<f32>());

        GrainProjectInput {
            input,
            output,
            patterns,
            history,
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let plane = self.plane();
        let channels = self.channels();
        let samples = plane.pixels() * channels as usize;
        let history_len = HISTORY_FRAMES as usize * plane.cells() * HISTORY_ENTRY_LEN;
        let channel = if self.chroma { CR_CHANNEL } else { LUMA_CHANNEL };
        let luma_band = !self.chroma;

        unsafe {
            grain_project::launch_unchecked(
                &self.client,
                CubeCount::new_2d(plane.width / CELL, plane.height / CELL),
                CubeDim::new_2d(CELL, CELL),
                channels as usize,
                BufferArg::from_raw_parts(args.input, samples),
                BufferArg::from_raw_parts(args.output, samples),
                BufferArg::from_raw_parts(args.patterns, PATTERN_WORDS),
                BufferArg::from_raw_parts(args.history, history_len),
                0u32,
                1u32,
                plane.width,
                plane.height,
                channels,
                channel,
                luma_band,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        if self.chroma {
            return format!("grain_project_chroma_{}", self.size.label);
        }

        format!("grain_project_{}", self.size.label)
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// Adds every lag's persistence sums of one frame from a full history, block partials then the
/// final reduce.
pub struct GrainPersistBench {
    pub client: Client,
    pub size: GrainSize,
}

#[derive(Clone)]
pub struct GrainPersistInput {
    pub history: Handle,
    pub partials: Handle,
    pub record: Handle,
}

impl GrainPersistBench {
    /// A full history with every cell flagged flat, so each lag sums every cell.
    pub fn host_history(&self) -> Vec<f32> {
        let entries = HISTORY_FRAMES as usize * self.size.cells();
        let mut history_host = Vec::with_capacity(entries * HISTORY_ENTRY_LEN);
        for entry in 0..entries {
            let projections = (0..PROJECTIONS).map(|projection| ((entry + projection) % 5) as f32 * 0.01);
            history_host.extend(projections);
            history_host.push(1.0);
        }

        history_host
    }
}

impl Benchmark for GrainPersistBench {
    type Input = GrainPersistInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let history_host = self.host_history();
        let record_host = vec![0.0f32; FRAME_RECORD_LEN];

        let history_bytes = f32::as_bytes(&history_host);
        let history = self.client.create_from_slice(history_bytes);
        let record_bytes = f32::as_bytes(&record_host);
        let record = self.client.create_from_slice(record_bytes);

        let partials_len = self.size.persist_partials_len();
        let partials = self.client.empty(partials_len * size_of::<f32>());

        GrainPersistInput {
            history,
            partials,
            record,
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let cells = self.size.cells();
        let history_len = HISTORY_FRAMES as usize * cells * HISTORY_ENTRY_LEN;
        let blocks = self.size.persist_blocks();
        let partials_len = self.size.persist_partials_len();

        unsafe {
            grain_persist::launch_unchecked(
                &self.client,
                CubeCount::new_2d(blocks, PERSISTENCE_LAGS),
                CubeDim::new_1d(PERSIST_THREADS),
                BufferArg::from_raw_parts(args.history, history_len),
                BufferArg::from_raw_parts(args.partials.clone(), partials_len),
                HISTORY_FRAMES - 1,
                cells as u32,
                blocks,
            );

            grain_persist_reduce::launch_unchecked(
                &self.client,
                CubeCount::new_1d(PERSISTENCE_LAGS),
                CubeDim::new_1d(REDUCE_THREADS),
                BufferArg::from_raw_parts(args.partials, partials_len),
                BufferArg::from_raw_parts(args.record, FRAME_RECORD_LEN),
                0u32,
                blocks,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        format!("grain_persist_{}", self.size.label)
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// Adds every lag's block partials of one frame into its frame record.
pub struct GrainPersistReduceBench {
    /// The CubeCL client the row runs on.
    pub client: Client,
    /// The frame size the row runs at.
    pub size: GrainSize,
}

#[derive(Clone)]
pub struct GrainPersistReduceInput {
    /// Every lag's sums per block of cells.
    pub partials: Handle,
    /// The frame record the partials add into.
    pub record: Handle,
}

impl GrainPersistReduceBench {
    /// Every lag's sums per block of cells, spread over a small range.
    pub fn host_partials(&self) -> Vec<f32> {
        let partials_len = self.size.persist_partials_len();

        (0..partials_len)
            .map(|index| (index % 11) as f32 * 0.25)
            .collect()
    }
}

impl Benchmark for GrainPersistReduceBench {
    type Input = GrainPersistReduceInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let partials_host = self.host_partials();
        let record_host = vec![0.0f32; FRAME_RECORD_LEN];

        let partials_bytes = f32::as_bytes(&partials_host);
        let partials = self.client.create_from_slice(partials_bytes);
        let record_bytes = f32::as_bytes(&record_host);
        let record = self.client.create_from_slice(record_bytes);

        GrainPersistReduceInput { partials, record }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let blocks = self.size.persist_blocks();
        let partials_len = self.size.persist_partials_len();

        unsafe {
            grain_persist_reduce::launch_unchecked(
                &self.client,
                CubeCount::new_1d(PERSISTENCE_LAGS),
                CubeDim::new_1d(REDUCE_THREADS),
                BufferArg::from_raw_parts(args.partials, partials_len),
                BufferArg::from_raw_parts(args.record, FRAME_RECORD_LEN),
                0u32,
                blocks,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        format!("grain_persist_reduce_{}", self.size.label)
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}
