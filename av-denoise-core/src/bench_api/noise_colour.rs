use crate::engine::{ChromaLayout, ChromaSiting, Geometry, SampleFormat};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::noise::colour_blocks::ColourBlocks;

/// The launches of the colour block-mean measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColourStage {
    Means,
}

/// Colour block-mean fixture over a 4:2:0 frame of 8-bit planes.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub struct ColourMeasurement {
    planes: [GpuBuffer; 3],
    blocks: ColourBlocks,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl ColourMeasurement {
    pub fn new(gpu: &GpuClient, width: u32, height: u32) -> Result<Self, GpuError> {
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

        let measurement = Self { planes, blocks };
        measurement.queue_means()?;

        Ok(measurement)
    }

    pub fn queue_stage(&self, stage: ColourStage) -> Result<(), GpuError> {
        match stage {
            ColourStage::Means => self.queue_means(),
        }
    }

    fn queue_means(&self) -> Result<(), GpuError> {
        let [luma, cb, cr] = &self.planes;

        self.blocks.queue([luma, cb, cr], 0)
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
