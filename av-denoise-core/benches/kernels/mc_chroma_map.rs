use av_denoise_core::bench_api::kernels::motion::{mc_map_luma_confidence, mc_map_luma_fields};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{HEIGHT, WIDTH, block_sync, shapes_with_channels};

pub const STEP: u32 = 8;
pub const BLKSIZE: u32 = 16;
pub const FIELDS: u32 = 8;
const SHIFT: u32 = 1;

/// The benched luma fields, two `i32` per block, each component between -16 and 16.
pub fn chroma_map_vectors() -> Vec<i32> {
    let grid = Grid::new();
    let luma_len = (FIELDS * grid.luma_stride()) as usize;

    (0..luma_len)
        .map(|index| (index as i32 * 7919) % 33 - 16)
        .collect()
}

/// The `i32` words of the mapped chroma fields.
pub fn chroma_field_words() -> usize {
    let grid = Grid::new();

    (FIELDS * grid.chroma_stride()) as usize
}

/// The luma to chroma motion mapping at 1080p 4:2:0, over a full window of eight fields.
///
/// Each chroma block takes the median of a 3x3 luma footprint, so the cost is nine vector reads
/// and a rank count per block.
pub struct ChromaMapBench {
    pub client: Client,
}

#[derive(Clone)]
pub struct ChromaMapInput {
    pub luma_field: Handle,
    pub chroma_field: Handle,
}

struct Grid {
    luma_blocks_x: u32,
    luma_blocks_y: u32,
    chroma_blocks_x: u32,
    chroma_blocks_y: u32,
}

impl Grid {
    fn new() -> Self {
        Self {
            luma_blocks_x: WIDTH.div_ceil(STEP),
            luma_blocks_y: HEIGHT.div_ceil(STEP),
            chroma_blocks_x: WIDTH.div_ceil(2).div_ceil(STEP),
            chroma_blocks_y: HEIGHT.div_ceil(2).div_ceil(STEP),
        }
    }

    fn luma_stride(&self) -> u32 {
        self.luma_blocks_x * self.luma_blocks_y * 2
    }

    fn chroma_stride(&self) -> u32 {
        self.chroma_blocks_x * self.chroma_blocks_y * 2
    }
}

impl Benchmark for ChromaMapBench {
    type Input = ChromaMapInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let vectors = chroma_map_vectors();
        let vector_bytes = i32::as_bytes(&vectors);
        let luma_field = self.client.create_from_slice(vector_bytes);

        let chroma_len = chroma_field_words();
        let chroma_field = self.client.empty(chroma_len * size_of::<i32>());

        ChromaMapInput {
            luma_field,
            chroma_field,
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let grid = Grid::new();
        let luma_len = (FIELDS * grid.luma_stride()) as usize;
        let chroma_len = (FIELDS * grid.chroma_stride()) as usize;
        let covers = ((BLKSIZE << SHIFT) - BLKSIZE) / STEP + 1;

        let cubes_x = grid.chroma_blocks_x.div_ceil(8);
        let cubes_y = grid.chroma_blocks_y.div_ceil(8);
        let cubes = CubeCount::new_3d(cubes_x, cubes_y, FIELDS);
        let dim = CubeDim::new_2d(8, 8);

        unsafe {
            mc_map_luma_fields::launch_unchecked(
                &self.client,
                cubes,
                dim,
                BufferArg::from_raw_parts(args.luma_field.clone(), luma_len),
                BufferArg::from_raw_parts(args.chroma_field.clone(), chroma_len),
                grid.luma_blocks_x,
                grid.luma_blocks_y,
                STEP,
                grid.luma_stride(),
                grid.chroma_blocks_x,
                grid.chroma_blocks_y,
                STEP,
                grid.chroma_stride(),
                SHIFT,
                SHIFT,
                covers,
                covers,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        "mc_chroma_map_1080p_420_8_fields".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(1)
    }
}

/// The fine grid's step and block size, in pixels.
pub const FINE_STEP: u32 = 4;
pub const FINE_BLKSIZE: u32 = 8;

/// The neighbours of a radius 2 window.
pub const NEIGHBOURS: u32 = 4;

/// The benched luma confidence planes, between 0 and 1.
pub fn chroma_map_confidence() -> Vec<f32> {
    let grid = FineGrid::new();
    let luma_len = NEIGHBOURS * grid.luma_stride();

    (0..luma_len).map(|index| (index % 101) as f32 / 100.0).collect()
}

/// The `f32` words of the mapped chroma confidence planes.
pub fn chroma_confidence_words() -> usize {
    let grid = FineGrid::new();

    (NEIGHBOURS * grid.chroma_stride()) as usize
}

/// The luma to chroma confidence mapping at 1080p 4:2:0 on the fine grid, over four neighbours.
///
/// Each chroma block keeps the lowest of a 3x3 luma footprint, so the cost is nine reads per block.
pub struct ConfidenceMapBench {
    pub client: Client,
}

#[derive(Clone)]
pub struct ConfidenceMapInput {
    pub luma_confidence: Handle,
    pub chroma_confidence: Handle,
}

struct FineGrid {
    luma_blocks_x: u32,
    luma_blocks_y: u32,
    chroma_blocks_x: u32,
    chroma_blocks_y: u32,
}

impl FineGrid {
    fn new() -> Self {
        Self {
            luma_blocks_x: WIDTH.div_ceil(FINE_STEP),
            luma_blocks_y: HEIGHT.div_ceil(FINE_STEP),
            chroma_blocks_x: WIDTH.div_ceil(2).div_ceil(FINE_STEP),
            chroma_blocks_y: HEIGHT.div_ceil(2).div_ceil(FINE_STEP),
        }
    }

    fn luma_stride(&self) -> u32 {
        self.luma_blocks_x * self.luma_blocks_y
    }

    fn chroma_stride(&self) -> u32 {
        self.chroma_blocks_x * self.chroma_blocks_y
    }
}

impl Benchmark for ConfidenceMapBench {
    type Input = ConfidenceMapInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let confidence = chroma_map_confidence();
        let confidence_bytes = f32::as_bytes(&confidence);
        let luma_confidence = self.client.create_from_slice(confidence_bytes);

        let chroma_len = chroma_confidence_words();
        let chroma_confidence = self.client.empty(chroma_len * size_of::<f32>());

        ConfidenceMapInput {
            luma_confidence,
            chroma_confidence,
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let grid = FineGrid::new();
        let luma_len = (NEIGHBOURS * grid.luma_stride()) as usize;
        let chroma_len = (NEIGHBOURS * grid.chroma_stride()) as usize;
        let covers = ((FINE_BLKSIZE << SHIFT) - FINE_BLKSIZE) / FINE_STEP + 1;

        let cubes_x = grid.chroma_blocks_x.div_ceil(8);
        let cubes_y = grid.chroma_blocks_y.div_ceil(8);
        let cubes = CubeCount::new_3d(cubes_x, cubes_y, NEIGHBOURS);
        let dim = CubeDim::new_2d(8, 8);

        unsafe {
            let luma = BufferArg::from_raw_parts(args.luma_confidence.clone(), luma_len);
            let chroma = BufferArg::from_raw_parts(args.chroma_confidence.clone(), chroma_len);

            mc_map_luma_confidence::launch_unchecked(
                &self.client,
                cubes,
                dim,
                luma,
                chroma,
                grid.luma_blocks_x,
                grid.luma_blocks_y,
                FINE_STEP,
                grid.luma_stride(),
                grid.chroma_blocks_x,
                grid.chroma_blocks_y,
                FINE_STEP,
                grid.chroma_stride(),
                SHIFT,
                SHIFT,
                covers,
                covers,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        "mc_chroma_confidence_map_1080p_420_4_fields".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(1)
    }
}
