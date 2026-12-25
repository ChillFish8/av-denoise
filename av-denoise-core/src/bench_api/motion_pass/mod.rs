use std::fs;
use std::path::Path;

use anyhow::{Context, ensure};

use crate::engine::align::StorageAlign;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::front::{FrontParams, lookahead_depth_for, pass_window, ring_depth};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::GpuClient;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::flow::compose::ComposedSceneLags;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::flow::params::FlowParams;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::flow::run::FlowPass;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::PassRingBuffers;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::FINE;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::ring::{pass_reach, window_lags};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::nl4d::params::Nl4dParams;

/// The words of one lag's pair stats.
pub const PAIR_STATS_WORDS: usize = crate::motion::pass::ring::PAIR_STATS_WORDS as usize;

/// Total GPU bytes held by the [FlowPass] of a default nl4d front on a `width` by `height` frame.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub fn pass_ring_bytes(client: &GpuClient, width: u32, height: u32) -> u64 {
    let params = Nl4dParams::default();
    let front_params = FrontParams::new(params.channels, params.temporal_radius, Some(params.hq));
    let radius = params.temporal_radius;
    let lookahead = lookahead_depth_for(&front_params) as u32;
    let depth = ring_depth(radius, lookahead);
    let align = StorageAlign::from_gpu_client(client);

    FlowPass::memory_bytes(width, height, depth, false, align)
}

/// One lag's pass fields for one centre frame, one entry per fine block in row order.
#[derive(Debug, Clone, PartialEq)]
pub struct LagFields {
    pub lag: i32,
    pub vectors: Vec<i32>,
    pub offsets: Vec<f32>,
    pub confidence: Vec<f32>,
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
    let align = StorageAlign::from_gpu_client(client);
    let grid = PassGrid::for_level(width, height, &FINE);
    let ring_depth = (2 * reach + 2).max(4);
    let mut pass = FlowPass::new(
        client,
        width,
        height,
        temporal_radius,
        ring_depth,
        FlowParams::default(),
    )?;
    let composed = ComposedSceneLags::with_reach(client, &grid, reach, align)?;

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
            pass.add_frame(client, next_frame, &plane)?;
            next_frame += 1;
        }

        let centre_index = (centre - first) as u32;
        let lags = window_lags(centre_index, window_frames);
        pass.compose_scene_lags(client, centre, &lags, &composed)?;

        let ring = composed.as_pass_ring();
        let fields = read_centre(client, &ring, 0, blocks, centre, first, window_frames)?;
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
    let mut confidence = Vec::new();
    let mut stats = Vec::new();
    let mut entries = Vec::with_capacity(centres.len());

    for centre in &centres {
        let lags: Vec<i32> = centre.lags.iter().map(|fields| fields.lag).collect();
        for fields in &centre.lags {
            vectors.extend_from_slice(&fields.vectors);
            offsets.extend_from_slice(&fields.offsets);
            confidence.extend_from_slice(&fields.confidence);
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
    let confidence_bytes: &[u8] = bytemuck::cast_slice(&confidence);
    let stats_bytes: &[u8] = bytemuck::cast_slice(&stats);

    fs::create_dir_all(out_dir).with_context(|| format!("failed to create {}", out_dir.display()))?;
    write_file(out_dir, "fields.json", header_text.as_bytes())?;
    write_file(out_dir, "vectors.i32", vector_bytes)?;
    write_file(out_dir, "offsets.f32", offset_bytes)?;
    write_file(out_dir, "confidence.f32", confidence_bytes)?;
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
    let confidence_words: Vec<f32> = client.read(ring.confidence)?;
    let stats_words: Vec<f32> = client.read(ring.stats)?;

    let word = size_of::<u32>();
    let centre_index = (centre - first) as u32;
    let lags = window_lags(centre_index, frames);
    let mut lag_fields = Vec::with_capacity(lags.len());

    for lag in lags {
        let vector_start = ring.layout.vector_offset(slot, lag) / word;
        let vector_end = vector_start + 2 * blocks;
        let confidence_start = ring.layout.confidence_offset(slot, lag) / word;
        let confidence_end = confidence_start + blocks;
        let stats_start = ring.layout.stats_offset(slot, lag) / word;
        let stats_end = stats_start + PAIR_STATS_WORDS;

        let fields = LagFields {
            lag,
            vectors: vector_words[vector_start..vector_end].to_vec(),
            offsets: offset_words[vector_start..vector_end].to_vec(),
            confidence: confidence_words[confidence_start..confidence_end].to_vec(),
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
