mod fine;
mod search;

use std::fs;
use std::path::Path;

use anyhow::{Context, ensure};

pub(crate) use self::fine::{FINE_RING_REACH, FINE_ROW_LAG};
pub use self::fine::{FineData, FineRow};
pub use self::search::{LevelSearchData, LevelSearchRow};
use crate::engine::SampleFormat;
use crate::engine::align::StorageAlign;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::front::pass::PassCameras;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::front::{FrontParams, lookahead_depth_for, pass_window, ring_depth};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::GpuClient;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::global::producer::PairModelProducer;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::PassRingBuffers;
pub use crate::motion::pass::constants::{GATHER_WORDS, POOLED_WORDS};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::guide::gaussian_weights;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::run::{MotionPass, WindowFrames};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::shared::ModelRing;
pub const COARSE_SCALE: u32 = crate::motion::pass::params::COARSE_SCALE;
use crate::motion::pass::params::{FINE, LEVELS, PassParams};
use crate::motion::pass::ring::{RingLayout, pass_reach, window_lags};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::nl4d::params::Nl4dParams;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::noise::state::resolve_cube_threads;

/// The words of one lag's pair stats.
pub const PAIR_STATS_WORDS: usize = crate::motion::pass::ring::PAIR_STATS_WORDS as usize;

/// Camera model slots kept beyond one pass window.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const MODEL_MARGIN: u32 = 2;

/// Adjacent pairs in a radius 2 cut-flag window.
const CUT_STEPS: u32 = 4;

/// The grain variance the fixtures report, white grain of 4 code values on the blur 1.0 guide.
const FIXTURE_V: f32 = 2.0e-5;

/// The grain area the fixtures report, white grain on the blur 1.0 guide.
const FIXTURE_AREA: f32 = 60.0;

/// The block size of motion pass level `level_index`, where 0 is the coarsest.
pub fn pass_level_block(level_index: usize) -> u32 {
    LEVELS[level_index].block
}

/// The motion pass levels from coarsest to finest.
pub fn pass_level_count() -> usize {
    LEVELS.len()
}

/// The pixels between neighbouring blocks of motion pass level `level_index`.
pub fn pass_level_step(level_index: usize) -> u32 {
    LEVELS[level_index].step
}

/// The pixels between neighbouring fine blocks.
pub fn pass_fine_step() -> u32 {
    FINE.step
}

/// The quantile of the quick estimate's block variances that becomes `quick_v`.
pub fn pass_guide_quantile() -> f32 {
    PassParams::default().guide_quantile
}

/// The block grid of motion pass level `level_index` over a `width` by `height` frame, as blocks
/// across and down.
pub fn pass_level_grid_dims(level_index: usize, width: u32, height: u32) -> (u32, u32) {
    let grid = PassGrid::for_level(width, height, &LEVELS[level_index]);

    (grid.blocks_x, grid.blocks_y)
}

/// The normalised Gaussian taps of motion pass level `level_index`'s guide blur.
pub fn pass_level_weights(level_index: usize) -> Vec<f32> {
    let level = LEVELS[level_index];
    gaussian_weights(level.blur)
}

/// Which grain measurement a stats bench runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassStatsKind {
    Quick,
    Level3,
}

/// The pair cache words of one cut-flag window.
pub struct CutFlagsWords {
    pub steps: u32,
    pub blocks: u32,
    pub stats: Vec<f32>,
    pub costs: Vec<f32>,
    pub unrelated: Vec<f32>,
    pub parts: Vec<f32>,
}

impl CutFlagsWords {
    /// Synthetic pair cache words for a `width` by `height` frame.
    pub fn synthetic(width: u32, height: u32) -> Self {
        let grid = PassGrid::for_level(width, height, &LEVELS[0]);
        let blocks = grid.blocks() as u32;
        let step_blocks = (CUT_STEPS * blocks) as usize;
        let mut stats = Vec::with_capacity(CUT_STEPS as usize * PAIR_STATS_WORDS);
        for _ in 0..CUT_STEPS {
            let mut row = [0.0_f32; PAIR_STATS_WORDS];
            row[0] = FIXTURE_V;
            row[1] = FIXTURE_AREA;
            row[2] = FIXTURE_V;
            row[3] = FIXTURE_AREA;
            stats.extend_from_slice(&row);
        }

        let costs = vec![FIXTURE_V * 4.0; step_blocks];
        let unrelated = vec![FIXTURE_V * 40.0; step_blocks];
        let parts = vec![FIXTURE_V * 30.0; step_blocks];

        Self {
            steps: CUT_STEPS,
            blocks,
            stats,
            costs,
            unrelated,
            parts,
        }
    }
}

/// The bytes of the motion pass ring a default nl4d front holds for `width` by `height` frames.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub fn pass_ring_bytes(client: &GpuClient, width: u32, height: u32) -> u64 {
    let params = Nl4dParams::default();
    let radius = params.temporal_radius;
    let front_params = FrontParams::new(params.nlm.channels, radius, params.nlm.hq);
    let lookahead = lookahead_depth_for(&front_params) as u32;
    let depth = ring_depth(radius, lookahead);
    let reach = pass_reach(radius);
    let grid = PassGrid::for_level(width, height, &FINE);
    let align = StorageAlign::from_gpu_client(client);
    let layout = RingLayout::new(&grid, reach, depth, align);

    layout.memory_bytes()
}

/// One lag's pass fields for one centre frame, one entry per fine block in row order.
#[derive(Debug, Clone, PartialEq)]
pub struct LagFields {
    pub lag: i32,
    pub vectors: Vec<i32>,
    pub offsets: Vec<f32>,
    pub costs: Vec<f32>,
    pub stats: Vec<f32>,
}

/// One centre frame's pass fields for every lag of its window.
#[derive(Debug, Clone, PartialEq)]
pub struct CentreFields {
    pub centre: u64,
    pub first: u64,
    pub lags: Vec<LagFields>,
}

/// The fine block grid of a `width` by `height` frame, as blocks across and down.
pub fn fine_grid_dims(width: u32, height: u32) -> (u32, u32) {
    let grid = PassGrid::for_level(width, height, &FINE);

    (grid.blocks_x, grid.blocks_y)
}

/// Runs the motion pass over a clip as a front does and reads back every centre's fields.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub fn pass_fields(
    client: &GpuClient,
    width: u32,
    height: u32,
    frames: &[Vec<f32>],
    temporal_radius: u32,
) -> Result<Vec<CentreFields>, anyhow::Error> {
    ensure!(!frames.is_empty(), "the clip holds no frames");

    let reach = pass_reach(temporal_radius);
    let model_depth = 2 * reach + 1 + MODEL_MARGIN;
    let mut producer = PairModelProducer::new(client, width, height, SampleFormat::F32, model_depth)?;

    let params = PassParams::default();
    let cube_threads = resolve_cube_threads(client);
    let mut pass = MotionPass::new(client, width, height, temporal_radius, 1, params, cube_threads)?;
    let cameras = PassCameras::new(client, reach)?;

    let grid = PassGrid::for_level(width, height, &FINE);
    let blocks = grid.blocks() as usize;
    let clip_frames = frames.len() as u64;
    let mut next_frame = 0u64;
    let mut centres = Vec::with_capacity(frames.len());

    for centre in 0..clip_frames {
        let (first, window_frames) = pass_window(centre, u64::from(reach), clip_frames);
        let end = first + u64::from(window_frames);
        while next_frame < end {
            let samples = &frames[next_frame as usize];
            let plane = client.upload(samples)?;
            producer.push(client, &plane, next_frame as u32)?;
            pass.add_frame(client, next_frame, &plane)?;
            next_frame += 1;
        }

        let models = ModelRing {
            buffer: producer.models().clone(),
            depth: model_depth,
        };
        let lag_frames: Vec<u32> = (first..first + u64::from(window_frames))
            .map(|frame| frame as u32)
            .collect();
        let centre_index = (centre - first) as u32;
        cameras.compose_frames(client, &models, &lag_frames, centre_index)?;

        let window = WindowFrames {
            first,
            frames: window_frames,
            lag_cameras: &cameras.lag_cameras,
            step_cameras: &cameras.step_cameras,
        };
        pass.run_centre(client, centre, &window)?;

        let slot = pass.ring_slot(centre);
        let ring = pass.ring();
        let fields = read_centre(client, &ring, slot, blocks, centre, first, window_frames)?;
        centres.push(fields);
    }

    Ok(centres)
}

/// Runs [pass_fields] and writes the fields into `out_dir`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub fn dump_fields(
    client: &GpuClient,
    width: u32,
    height: u32,
    frames: &[Vec<f32>],
    temporal_radius: u32,
    out_dir: &Path,
) -> Result<(), anyhow::Error> {
    let centres = pass_fields(client, width, height, frames, temporal_radius)?;
    let (blocks_x, blocks_y) = fine_grid_dims(width, height);

    let mut vectors = Vec::new();
    let mut offsets = Vec::new();
    let mut costs = Vec::new();
    let mut stats = Vec::new();
    let mut entries = Vec::with_capacity(centres.len());

    for centre in &centres {
        let lags: Vec<i32> = centre.lags.iter().map(|fields| fields.lag).collect();
        for fields in &centre.lags {
            vectors.extend_from_slice(&fields.vectors);
            offsets.extend_from_slice(&fields.offsets);
            costs.extend_from_slice(&fields.costs);
            stats.extend_from_slice(&fields.stats);
        }

        let entry = serde_json::json!({
            "centre": centre.centre,
            "first": centre.first,
            "lags": lags,
        });
        entries.push(entry);
    }

    let header = serde_json::json!({
        "width": width,
        "height": height,
        "blocks_x": blocks_x,
        "blocks_y": blocks_y,
        "block": FINE.block,
        "step": FINE.step,
        "temporal_radius": temporal_radius,
        "stats_words": PAIR_STATS_WORDS,
        "centres": entries,
    });
    let header_text = serde_json::to_string_pretty(&header)?;
    let vector_bytes: &[u8] = bytemuck::cast_slice(&vectors);
    let offset_bytes: &[u8] = bytemuck::cast_slice(&offsets);
    let cost_bytes: &[u8] = bytemuck::cast_slice(&costs);
    let stats_bytes: &[u8] = bytemuck::cast_slice(&stats);

    fs::create_dir_all(out_dir).with_context(|| format!("failed to create {}", out_dir.display()))?;
    write_file(out_dir, "fields.json", header_text.as_bytes())?;
    write_file(out_dir, "vectors.i32", vector_bytes)?;
    write_file(out_dir, "offsets.f32", offset_bytes)?;
    write_file(out_dir, "costs.f32", cost_bytes)?;
    write_file(out_dir, "stats.f32", stats_bytes)?;

    Ok(())
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn write_file(out_dir: &Path, name: &str, bytes: &[u8]) -> Result<(), anyhow::Error> {
    let path = out_dir.join(name);

    fs::write(&path, bytes).with_context(|| format!("failed to write {}", path.display()))
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn read_centre(
    client: &GpuClient,
    ring: &PassRingBuffers<'_>,
    slot: u32,
    blocks: usize,
    centre: u64,
    first: u64,
    frames: u32,
) -> Result<CentreFields, anyhow::Error> {
    let vector_words: Vec<i32> = client.read(ring.vectors)?;
    let offset_words: Vec<f32> = client.read(ring.offsets)?;
    let cost_words: Vec<f32> = client.read(ring.costs)?;
    let stats_words: Vec<f32> = client.read(ring.stats)?;

    let word = size_of::<u32>();
    let centre_index = (centre - first) as u32;
    let lags = window_lags(centre_index, frames);
    let mut lag_fields = Vec::with_capacity(lags.len());

    for lag in lags {
        let vector_start = ring.layout.vector_offset(slot, lag) / word;
        let vector_end = vector_start + 2 * blocks;
        let cost_start = ring.layout.cost_offset(slot, lag) / word;
        let cost_end = cost_start + blocks;
        let stats_start = ring.layout.stats_offset(slot, lag) / word;
        let stats_end = stats_start + PAIR_STATS_WORDS;

        let fields = LagFields {
            lag,
            vectors: vector_words[vector_start..vector_end].to_vec(),
            offsets: offset_words[vector_start..vector_end].to_vec(),
            costs: cost_words[cost_start..cost_end].to_vec(),
            stats: stats_words[stats_start..stats_end].to_vec(),
        };
        lag_fields.push(fields);
    }

    Ok(CentreFields {
        centre,
        first,
        lags: lag_fields,
    })
}
