use av_denoise_core::bench_api::pass_kernels::{GATHER_WORDS, pass_frame_plane, pass_gather_lags};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{HEIGHT, WIDTH, block_sync, make_synthetic_frame, shapes_with_channels};

/// Threads per cube of the plane average, as the front launches it.
const PLANE_THREADS: u32 = 256;

/// Threads per cube of the lag gather, as the front launches it.
const GATHER_THREADS: u32 = 64;

/// The fine grid's step, in pixels.
const FINE_STEP: u32 = 4;

/// The neighbours of a radius 2 window.
pub const NEIGHBOURS: u32 = 4;

/// The recalculation's margin in grain spreads.
pub const RECALC_K: f32 = 3.0;

/// The neighbour whose lag is not live, as at a scene cut or the stream's start.
const DEAD_NEIGHBOUR: u32 = 2;

/// The `u32` words between two lags' stats.
const STATS_STRIDE: u32 = 8;

/// The stats words holding the grain variance and area.
const STATS_V: usize = 2;
const STATS_AREA: usize = 3;

/// Averages one interleaved 1080p frame into the single plane the motion pass reads.
///
/// The frame is the second of two in its buffer, so the read starts at a non-zero offset.
pub struct PassPlaneBench {
    pub client: Client,
    pub channels: u32,
    pub channel_name: &'static str,
}

#[derive(Clone)]
pub struct PassPlaneInput {
    pub frames: Handle,
    pub plane: Handle,
}

impl PassPlaneBench {
    fn pixels(&self) -> u32 {
        WIDTH * HEIGHT
    }

    fn frames_len(&self) -> usize {
        (2 * self.pixels() * self.channels) as usize
    }
}

impl Benchmark for PassPlaneBench {
    type Input = PassPlaneInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let frame = make_synthetic_frame(WIDTH, HEIGHT, self.channels);
        let frames = [frame.as_slice(), frame.as_slice()].concat();
        let frame_bytes = f32::as_bytes(&frames);
        let plane_bytes = self.pixels() as usize * size_of::<f32>();

        PassPlaneInput {
            frames: self.client.create_from_slice(frame_bytes),
            plane: self.client.empty(plane_bytes),
        }
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let pixels = self.pixels();
        let offset = pixels * self.channels;
        let cube_count = pixels.div_ceil(PLANE_THREADS);
        let cubes = CubeCount::new_1d(cube_count);
        let dim = CubeDim::new_1d(PLANE_THREADS);

        unsafe {
            let frames = BufferArg::from_raw_parts(input.frames.clone(), self.frames_len());
            let plane = BufferArg::from_raw_parts(input.plane.clone(), pixels as usize);

            pass_frame_plane::launch_unchecked(
                &self.client,
                cubes,
                dim,
                frames,
                plane,
                offset,
                pixels,
                self.channels,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        format!("pass_frame_plane_1080p_{}", self.channel_name)
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(self.channels)
    }
}

/// Copies one centre's lags out of a 1080p pass ring into four neighbour fields, with each block's
/// confidence, and one neighbour's lag not live.
pub struct PassGatherBench {
    pub client: Client,
}

#[derive(Clone)]
pub struct PassGatherInput {
    pub vectors: Handle,
    pub costs: Handle,
    pub stats: Handle,
    pub table: Handle,
    pub out_vectors: Handle,
    pub out_confidence: Handle,
}

/// The fine blocks of the 1080p frame.
pub fn fine_blocks() -> u32 {
    let blocks_x = WIDTH.div_ceil(FINE_STEP);
    let blocks_y = HEIGHT.div_ceil(FINE_STEP);

    blocks_x * blocks_y
}

/// One lag's stats words, a grain variance and area and no cut.
fn lag_stats() -> Vec<u32> {
    let v = 2.0e-5f32;
    let area = 60.0f32;
    let mut words = vec![0u32; STATS_STRIDE as usize];
    words[STATS_V] = v.to_bits();
    words[STATS_AREA] = area.to_bits();

    words
}

/// The lag table, neighbour `n` reading ring lag `n` and [DEAD_NEIGHBOUR] reading nothing.
fn lag_table(blocks: u32) -> Vec<u32> {
    (0..NEIGHBOURS)
        .flat_map(|neighbour| {
            if neighbour == DEAD_NEIGHBOUR {
                return [0; GATHER_WORDS as usize];
            }

            let vector_base = neighbour * 2 * blocks;
            let cost_base = neighbour * blocks;
            let stats_base = neighbour * STATS_STRIDE;
            [vector_base, cost_base, stats_base, 1]
        })
        .collect()
}

/// The pass ring and lag table one 1080p gather reads.
pub struct GatherSource {
    /// [NEIGHBOURS] lags of whole-pixel vectors.
    pub vectors: Vec<i32>,
    /// [NEIGHBOURS] lags of match costs.
    pub costs: Vec<f32>,
    /// [NEIGHBOURS] lags of stats, [STATS_STRIDE] words apart.
    pub stats: Vec<u32>,
    /// The lag table of [lag_table].
    pub table: Vec<u32>,
}

/// The ring and table every 1080p gather row reads.
pub fn gather_source() -> GatherSource {
    let blocks = fine_blocks();
    let vector_len = NEIGHBOURS * 2 * blocks;
    let vectors = (0..vector_len)
        .map(|index| (index as i32 * 7919) % 33 - 16)
        .collect();
    let costs = (0..NEIGHBOURS * blocks)
        .map(|index| (index % 97) as f32 * 1.0e-4)
        .collect();
    let stats = (0..NEIGHBOURS).flat_map(|_| lag_stats()).collect();
    let table = lag_table(blocks);

    GatherSource {
        vectors,
        costs,
        stats,
        table,
    }
}

impl Benchmark for PassGatherBench {
    type Input = PassGatherInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let blocks = fine_blocks();
        let source = gather_source();
        let vector_bytes = i32::as_bytes(&source.vectors);
        let cost_bytes = f32::as_bytes(&source.costs);
        let stats_bytes = u32::as_bytes(&source.stats);
        let table_bytes = u32::as_bytes(&source.table);
        let out_vector_bytes = source.vectors.len() * size_of::<i32>();
        let out_confidence_bytes = (NEIGHBOURS * blocks) as usize * size_of::<f32>();

        PassGatherInput {
            vectors: self.client.create_from_slice(vector_bytes),
            costs: self.client.create_from_slice(cost_bytes),
            stats: self.client.create_from_slice(stats_bytes),
            table: self.client.create_from_slice(table_bytes),
            out_vectors: self.client.empty(out_vector_bytes),
            out_confidence: self.client.empty(out_confidence_bytes),
        }
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let blocks = fine_blocks();
        let vector_len = (NEIGHBOURS * 2 * blocks) as usize;
        let block_len = (NEIGHBOURS * blocks) as usize;
        let stats_len = (NEIGHBOURS * STATS_STRIDE) as usize;
        let table_len = (NEIGHBOURS * GATHER_WORDS) as usize;
        let block_cubes = blocks.div_ceil(GATHER_THREADS);
        let cubes = CubeCount::new_2d(block_cubes, NEIGHBOURS);
        let dim = CubeDim::new_1d(GATHER_THREADS);

        unsafe {
            let vectors = BufferArg::from_raw_parts(input.vectors.clone(), vector_len);
            let costs = BufferArg::from_raw_parts(input.costs.clone(), block_len);
            let stats = BufferArg::from_raw_parts(input.stats.clone(), stats_len);
            let table = BufferArg::from_raw_parts(input.table.clone(), table_len);
            let out_vectors = BufferArg::from_raw_parts(input.out_vectors.clone(), vector_len);
            let out_confidence = BufferArg::from_raw_parts(input.out_confidence.clone(), block_len);

            pass_gather_lags::launch_unchecked(
                &self.client,
                cubes,
                dim,
                vectors,
                costs,
                stats,
                table,
                out_vectors,
                out_confidence,
                RECALC_K,
                blocks,
                2 * blocks,
                blocks,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        "pass_gather_lags_1080p_4_neighbours".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(1)
    }
}
