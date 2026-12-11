use crate::engine::{ChromaLayout, ChromaSiting, Geometry, SampleFormat};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError};
use crate::noise::colour::{COLOUR_CELLS, COLOUR_LEVEL_FIELDS, COLOUR_MEAN_FIELDS, ColourGrid};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::noise::colour::{CellFrame, ColourCells, queue_colour_levels as gpu_queue_colour_levels};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::noise::colour_blocks::ColourBlocks;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::noise::colour_fit::ColourFit;
use crate::noise::{
    NOISE_WINDOW_LEN,
    NOISE_WINDOW_RADIUS,
    WindowBounds,
    history_capacity,
    temporal_stats_blocks,
    temporal_stats_record_len,
};

#[cfg(any(feature = "vulkan", feature = "metal"))]
const BENCH_RING_RADIUS: u32 = 2;

/// The words of `channels` log gain tables.
pub fn colour_gain_words(channels: u32) -> usize {
    (channels * COLOUR_CELLS) as usize
}

/// The words of the block means grid over a `width` by `height` plane.
pub fn colour_mean_words(width: u32, height: u32) -> usize {
    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
    let blocks = blocks_x * blocks_y;

    (blocks * COLOUR_MEAN_FIELDS) as usize
}

/// The launches of the colour cell measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColourStage {
    Means,
    Pool,
    Window,
    Levels,
    Fit,
}

/// The rust-gpu colour measurement fixture over a 4:2:0 frame of 8-bit planes.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub struct GpuColourMeasurement {
    planes: [GpuBuffer; 3],
    blocks: ColourBlocks,
    cells: ColourCells,
    grid: ColourGrid,
    width: u32,
    height: u32,
    cell_count: u32,
    records: GpuBuffer,
    ceilings: GpuBuffer,
    levels: GpuBuffer,
    fit: ColourFit,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl GpuColourMeasurement {
    pub fn new(gpu: &GpuClient, width: u32, height: u32, chroma: bool) -> Result<Self, GpuError> {
        let geometry = bench_geometry(width, height);
        let (chroma_width, chroma_height) = geometry.plane_dims(1);
        let luma_plane = hashed_plane(width, height, 1);
        let cb_plane = hashed_plane(chroma_width, chroma_height, 2);
        let cr_plane = hashed_plane(chroma_width, chroma_height, 3);
        let planes = [
            gpu.upload_read_only(&luma_plane)?,
            gpu.upload_read_only(&cb_plane)?,
            gpu.upload_read_only(&cr_plane)?,
        ];

        let blocks = ColourBlocks::new(gpu, geometry, 0)?;
        let Some(blocks) = blocks else {
            let variant = String::from("a frame without chroma");
            return Err(GpuError::MissingVariant {
                name: "noise_colour_means",
                variant,
            });
        };

        let (grid, channels, plane_width, plane_height) = if chroma {
            (ColourGrid::Chroma, 2, chroma_width, chroma_height)
        } else {
            (ColourGrid::Luma, 1, width, height)
        };

        let capacity = history_capacity(BENCH_RING_RADIUS);
        let cells = ColourCells::new(gpu, channels, !chroma, capacity)?;

        let record_values = hashed_records(plane_width, plane_height, channels);
        let records = gpu.upload(&record_values)?;

        let cell_count = channels * COLOUR_CELLS;
        let ceiling_values = vec![1.0f32; cell_count as usize];
        let ceilings = gpu.upload(&ceiling_values)?;
        let levels_bytes = u64::from(cell_count * COLOUR_LEVEL_FIELDS) * size_of::<f32>() as u64;
        let levels = gpu.alloc(levels_bytes)?;

        let fit = ColourFit::new(gpu, channels, !chroma)?;

        let measurement = Self {
            planes,
            blocks,
            cells,
            grid,
            width: plane_width,
            height: plane_height,
            cell_count,
            records,
            ceilings,
            levels,
            fit,
        };
        measurement.queue_means()?;

        for frame in 0..NOISE_WINDOW_LEN {
            measurement.queue_pool_frame(gpu, frame)?;
        }

        measurement.queue_window(gpu)?;

        Ok(measurement)
    }

    pub fn queue_stage(&self, gpu: &GpuClient, stage: ColourStage) -> Result<(), GpuError> {
        match stage {
            ColourStage::Means => self.queue_means(),
            ColourStage::Pool => self.queue_pool_frame(gpu, 0),
            ColourStage::Window => self.queue_window(gpu),
            ColourStage::Levels => self.queue_levels(gpu),
            ColourStage::Fit => self.queue_fit(gpu),
        }
    }

    fn queue_fit(&self, gpu: &GpuClient) -> Result<(), GpuError> {
        let window = self.cells.window();

        self.fit.queue(gpu, window)
    }

    fn queue_means(&self) -> Result<(), GpuError> {
        let [luma, cb, cr] = &self.planes;

        self.blocks.queue([luma, cb, cr], 0)
    }

    fn queue_pool_frame(&self, gpu: &GpuClient, frame: u32) -> Result<(), GpuError> {
        let means = self.blocks.read(self.grid, 0);
        let means = means.expect("frame 0's means are held");
        let input = CellFrame {
            records: self.records.whole(),
            means: &means,
            width: self.width,
            height: self.height,
            grain_scale: 255.0,
        };

        self.cells.queue_frame(gpu, &input, frame)
    }

    fn queue_window(&self, gpu: &GpuClient) -> Result<(), GpuError> {
        let newest = NOISE_WINDOW_LEN - 1;
        let bounds = WindowBounds::around(NOISE_WINDOW_RADIUS, newest);

        self.cells.queue_window(gpu, bounds)
    }

    fn queue_levels(&self, gpu: &GpuClient) -> Result<(), GpuError> {
        let mean_level = self.grid == ColourGrid::Luma;
        let window = self.cells.window();

        gpu_queue_colour_levels(
            gpu,
            window,
            &self.ceilings,
            &self.levels,
            self.cell_count,
            mean_level,
        )
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn bench_geometry(width: u32, height: u32) -> Geometry {
    Geometry {
        width,
        height,
        chroma: ChromaLayout::Yuv420,
        input: SampleFormat::U8,
        output: SampleFormat::U8,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn hashed_unit(seed: u32, index: u32) -> f32 {
    let mut hash = index.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x2C1B_3C6D);
    hash ^= hash >> 12;

    (hash >> 8) as f32 / (1u32 << 24) as f32
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn hashed_plane(width: u32, height: u32, seed: u32) -> Vec<u8> {
    let mut plane = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let phase = (x as f32 * 0.01 + y as f32 * 0.013 + seed as f32).sin();
            let noise = hashed_unit(seed, y * width + x) - 0.5;
            let code = 128.0 + 100.0 * phase + 6.0 * noise;
            plane.push(code.clamp(16.0, 240.0) as u8);
        }
    }

    plane
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn hashed_records(width: u32, height: u32, channels: u32) -> Vec<f32> {
    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
    let record_len = temporal_stats_record_len(channels) as usize;
    let blocks = (blocks_x * blocks_y) as usize;
    let pixels = 256.0f32;
    let mut records = vec![0.0f32; blocks * record_len];

    for block in 0..blocks {
        for channel in 0..channels as usize {
            let unit = hashed_unit(7 + channel as u32, block as u32);
            let sigma = (0.5 + 4.0 * unit) / 255.0;
            let variance = 2.0 * sigma * sigma;
            records[block * record_len + channels as usize + channel] = variance * pixels;
        }
    }

    records
}
