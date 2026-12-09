use av_denoise_core::bench_api::scene_kernels::{
    CELL_FIELDS,
    CELL_UNITS,
    MEMBER_WORDS,
    STACK_MEMBERS,
    scene_cell_readings,
};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{HEIGHT, WIDTH, block_sync, make_synthetic_frame, shapes_with_channels};

/// The side of a grain cell, in pixels.
const CELL_SIZE: u32 = 8;

/// The fine grid's step, in pixels.
const FINE_STEP: u32 = 4;

/// The `u32` words between two lags' stats.
const STATS_STRIDE: u32 = 8;

/// The lags of a centred stack.
pub const LAGS: [i32; STACK_MEMBERS as usize] = [-2, -1, 1, 2];

/// Separates the offsets' hashes from the vectors'.
const OFFSET_SALT: u32 = 0x5BD1_E995;

/// A value from 0 up to but not including 1 from a hash of `index`.
fn hashed_unit(index: u32) -> f32 {
    let mut hash = index.wrapping_mul(0x9E37_79B9);
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x2C1B_3C6D);
    hash ^= hash >> 12;

    (hash >> 8) as f32 / (1u32 << 24) as f32
}

/// Reads every 8x8 cell of a 1080p frame from a five frame stack, every member moved by a
/// whole-pixel vector and a sub-pixel offset.
///
/// The stack reads the centre's 4:2:0 chroma when `chroma` is set.
pub struct SceneCellsBench {
    pub client: Client,
    /// Whether the readings sample the centre's chroma.
    pub chroma: bool,
}

#[derive(Clone)]
pub struct SceneCellsInput {
    pub frames: Vec<Handle>,
    pub chroma: Handle,
    pub vectors: Handle,
    pub offsets: Handle,
    pub stats: Handle,
    pub table: Handle,
    pub out: Handle,
}

fn fine_blocks() -> (u32, u32) {
    let blocks_x = WIDTH.div_ceil(FINE_STEP);
    let blocks_y = HEIGHT.div_ceil(FINE_STEP);

    (blocks_x, blocks_y)
}

fn cells() -> (u32, u32) {
    let cells_x = WIDTH.div_ceil(CELL_SIZE);
    let cells_y = HEIGHT.div_ceil(CELL_SIZE);

    (cells_x, cells_y)
}

fn out_len() -> usize {
    let (cells_x, cells_y) = cells();

    (cells_x * cells_y * CELL_FIELDS) as usize
}

fn chroma_len() -> usize {
    let chroma_pixels = WIDTH.div_ceil(2) * HEIGHT.div_ceil(2);

    (chroma_pixels * 2) as usize
}

/// The lag table, member `m` reading ring slice `m` with no cut.
fn member_table(blocks: u32) -> Vec<u32> {
    LAGS.iter()
        .enumerate()
        .flat_map(|(member, lag)| {
            let member = member as u32;
            let vector_base = member * 2 * blocks;
            let stats_base = member * STATS_STRIDE;
            [*lag as u32, vector_base, stats_base, 1]
        })
        .collect()
}

/// The luma plane every frame of the stack shows.
pub fn stack_plane() -> Vec<f32> {
    make_synthetic_frame(WIDTH, HEIGHT, 1)
}

/// The centre's interleaved 4:2:0 Cb and Cr.
pub fn stack_chroma() -> Vec<f32> {
    let chroma_width = WIDTH.div_ceil(2);
    let chroma_height = HEIGHT.div_ceil(2);

    make_synthetic_frame(chroma_width, chroma_height, 2)
}

/// Each member's whole-pixel vectors, two words per fine block, member after member.
pub fn stack_vectors() -> Vec<i32> {
    let (blocks_x, blocks_y) = fine_blocks();
    let vector_len = STACK_MEMBERS * 2 * blocks_x * blocks_y;

    (0..vector_len)
        .map(|index| {
            let unit = hashed_unit(index);
            (unit * 7.0).floor() as i32 - 3
        })
        .collect()
}

/// Each member's sub-pixel offsets, laid out as [stack_vectors].
pub fn stack_offsets() -> Vec<f32> {
    let (blocks_x, blocks_y) = fine_blocks();
    let vector_len = STACK_MEMBERS * 2 * blocks_x * blocks_y;

    (0..vector_len)
        .map(|index| {
            let unit = hashed_unit(index ^ OFFSET_SALT);
            unit * 3.0 - 1.5
        })
        .collect()
}

impl Benchmark for SceneCellsBench {
    type Input = SceneCellsInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let (blocks_x, blocks_y) = fine_blocks();
        let blocks = blocks_x * blocks_y;
        let frame = stack_plane();
        let frame_bytes = f32::as_bytes(&frame);
        let frames = (0..=STACK_MEMBERS)
            .map(|_| self.client.create_from_slice(frame_bytes))
            .collect();
        let chroma = stack_chroma();
        let vectors = stack_vectors();
        let offsets = stack_offsets();
        let stats = vec![0u32; (STACK_MEMBERS * STATS_STRIDE) as usize];
        let table = member_table(blocks);

        let chroma_bytes = f32::as_bytes(&chroma);
        let vector_bytes = i32::as_bytes(&vectors);
        let offset_bytes = f32::as_bytes(&offsets);
        let stats_bytes = u32::as_bytes(&stats);
        let table_bytes = u32::as_bytes(&table);
        let out_bytes = out_len() * size_of::<f32>();

        SceneCellsInput {
            frames,
            chroma: self.client.create_from_slice(chroma_bytes),
            vectors: self.client.create_from_slice(vector_bytes),
            offsets: self.client.create_from_slice(offset_bytes),
            stats: self.client.create_from_slice(stats_bytes),
            table: self.client.create_from_slice(table_bytes),
            out: self.client.empty(out_bytes),
        }
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let (blocks_x, blocks_y) = fine_blocks();
        let (cells_x, cells_y) = cells();
        let vector_len = (STACK_MEMBERS * 2 * blocks_x * blocks_y) as usize;
        let stats_len = (STACK_MEMBERS * STATS_STRIDE) as usize;
        let table_len = (STACK_MEMBERS * MEMBER_WORDS) as usize;
        let plane_len = (WIDTH * HEIGHT) as usize;
        let cubes = CubeCount::new_2d(cells_x, cells_y);
        let dim = CubeDim::new_1d(CELL_UNITS);
        let chroma_width = WIDTH.div_ceil(2);
        let chroma_height = HEIGHT.div_ceil(2);
        let chroma_shift = u32::from(self.chroma);
        let frames = &input.frames;

        unsafe {
            let centre = BufferArg::from_raw_parts(frames[0].clone(), plane_len);
            let member_0 = BufferArg::from_raw_parts(frames[1].clone(), plane_len);
            let member_1 = BufferArg::from_raw_parts(frames[2].clone(), plane_len);
            let member_2 = BufferArg::from_raw_parts(frames[3].clone(), plane_len);
            let member_3 = BufferArg::from_raw_parts(frames[4].clone(), plane_len);
            let chroma = BufferArg::from_raw_parts(input.chroma.clone(), chroma_len());
            let vectors = BufferArg::from_raw_parts(input.vectors.clone(), vector_len);
            let offsets = BufferArg::from_raw_parts(input.offsets.clone(), vector_len);
            let stats = BufferArg::from_raw_parts(input.stats.clone(), stats_len);
            let table = BufferArg::from_raw_parts(input.table.clone(), table_len);
            let out = BufferArg::from_raw_parts(input.out.clone(), out_len());

            scene_cell_readings::launch_unchecked(
                &self.client,
                cubes,
                dim,
                centre,
                member_0,
                member_1,
                member_2,
                member_3,
                chroma,
                vectors,
                offsets,
                stats,
                table,
                out,
                WIDTH,
                HEIGHT,
                blocks_x,
                blocks_y,
                chroma_width,
                chroma_height,
                chroma_shift,
                chroma_shift,
                self.chroma,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        if self.chroma {
            return "scene_cell_readings/1080p".to_string();
        }

        "scene_cell_readings/1080p_luma".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(1)
    }
}
