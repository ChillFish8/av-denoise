use super::temporal::temporal_stats_blocks;
use crate::engine::{Geometry, SampleFormat};

/// The threads of one block-mean cube, each summing a stride of the block's pixels.
pub(crate) const COLOUR_MEAN_THREADS: u32 = 64;

/// The means each block of a grid holds, luma then Cb then Cr.
pub(crate) const COLOUR_MEAN_FIELDS: u32 = 3;

/// The frames the block means are held for beyond the frames the passes hold.
///
/// A motion-compensated stream reads its first frame again on its second push.
pub(crate) const COLOUR_SLOT_MARGIN: usize = 2;

/// Which noise grid a pass reads its block means on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColourGrid {
    /// The 16x16 blocks of the luma plane.
    Luma,
    /// The 16x16 blocks of the chroma planes.
    Chroma,
}

/// The factor that turns a sample in `format` into the 8-bit scale.
///
/// A high bit depth code divides by its extra bits, so the same content lands on the same value. A
/// float sample is normalised, so it scales by 255.
pub(crate) fn eight_bit_scale(format: SampleFormat) -> f32 {
    match format {
        SampleFormat::U8 => 1.0,
        SampleFormat::U16 { depth } => {
            let extra_bits = u32::from(depth) - 8;
            let divisor = (1u32 << extra_bits) as f32;
            1.0 / divisor
        },
        SampleFormat::F32 => 255.0,
    }
}

/// The offset that brings a chroma sample in `format` back onto its unsigned code range.
///
/// Float chroma sits between -0.5 and 0.5, so it gains 0.5.
pub(crate) fn chroma_bias(format: SampleFormat) -> f32 {
    match format {
        SampleFormat::F32 => 0.5,
        SampleFormat::U8 | SampleFormat::U16 { .. } => 0.0,
    }
}

pub(crate) fn plane_words(format: SampleFormat, width: u32, height: u32) -> usize {
    let pixels = u64::from(width) * u64::from(height);
    let bytes = format.plane_bytes(pixels);

    bytes as usize / size_of::<u32>()
}

pub(crate) fn grid_index(grid: ColourGrid) -> usize {
    match grid {
        ColourGrid::Luma => 0,
        ColourGrid::Chroma => 1,
    }
}

/// The noise blocks of `grid` in a frame of `geometry`.
pub(crate) fn grid_blocks(geometry: Geometry, grid: ColourGrid) -> usize {
    let (width, height) = match grid {
        ColourGrid::Luma => (geometry.width, geometry.height),
        ColourGrid::Chroma => geometry.plane_dims(1),
    };
    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);

    (blocks_x * blocks_y) as usize
}
