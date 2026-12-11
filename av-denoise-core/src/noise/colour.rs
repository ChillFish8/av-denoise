use super::temporal::temporal_stats_blocks;
use crate::engine::{Geometry, SampleFormat};

/// The threads of one cube of the per-block, per-word and per-cell colour launches.
pub(crate) const COLOUR_BLOCK_THREADS: u32 = 256;
/// The threads of one block-mean cube, each summing a stride of the block's pixels.
pub(crate) const COLOUR_MEAN_THREADS: u32 = 64;
/// The brightness bins of the cell table.
pub(crate) const COLOUR_BRIGHTNESS_BINS: u32 = 16;
/// The codes one brightness bin spans, on the 8-bit scale.
#[cfg(test)]
pub(crate) const COLOUR_BRIGHTNESS_STEP: f32 = 16.0;
/// The chroma magnitudes that open each saturation level past neutral, on the 8-bit scale.
pub(crate) const COLOUR_SATURATION_EDGES: [f32; 5] = [6.0, 12.0, 20.0, 30.0, 44.0];
/// The equal hue sectors of every saturation level past neutral.
pub(crate) const COLOUR_HUE_BINS: u32 = 12;
/// The cells of one brightness bin, one neutral cell then a hue sector at each saturation level.
pub(crate) const COLOUR_CELLS_PER_BRIGHTNESS: u32 =
    1 + COLOUR_SATURATION_EDGES.as_slice().len() as u32 * COLOUR_HUE_BINS;
/// The colour cells of one plane.
pub(crate) const COLOUR_CELLS: u32 = COLOUR_BRIGHTNESS_BINS * COLOUR_CELLS_PER_BRIGHTNESS;

/// The cell record word of the block count.
#[cfg(test)]
pub(crate) const COLOUR_CELL_COUNT: u32 = 0;
/// The cell record word of the summed log grain.
#[cfg(test)]
pub(crate) const COLOUR_CELL_LOG_SUM: u32 = 1;
/// The cell record word of the summed block luma.
#[cfg(test)]
pub(crate) const COLOUR_CELL_LUMA_SUM: u32 = 2;
/// The cell record word of the summed block Cb, centred on 0.
#[cfg(test)]
pub(crate) const COLOUR_CELL_CB_SUM: u32 = 3;
/// The cell record word of the summed block Cr, centred on 0.
#[cfg(test)]
pub(crate) const COLOUR_CELL_CR_SUM: u32 = 4;
/// The cell record word of the first histogram bin.
pub(crate) const COLOUR_CELL_HISTOGRAM: u32 = 5;
/// The bins of each cell's histogram of log grain.
pub(crate) const COLOUR_HISTOGRAM_BINS: u32 = 64;
/// The log grain at the low edge of the first histogram bin.
///
/// Log grain below it counts in the first bin and above the last edge in the last bin.
#[cfg(test)]
pub(crate) const COLOUR_HISTOGRAM_LOG_MIN: f32 = -3.5;
/// The log grain one histogram bin spans.
#[cfg(test)]
pub(crate) const COLOUR_HISTOGRAM_LOG_STEP: f32 = 0.125;
/// The words of one cell record.
pub(crate) const COLOUR_CELL_WORDS: u32 = COLOUR_CELL_HISTOGRAM + COLOUR_HISTOGRAM_BINS;

/// The means each block of a grid holds, luma then Cb then Cr.
pub(crate) const COLOUR_MEAN_FIELDS: u32 = 3;
/// The values each cell's level holds, its kept block count then its level.
pub(crate) const COLOUR_LEVEL_FIELDS: u32 = 2;

/// The chroma magnitudes the table's saturation centres sit at, on the 8-bit scale.
///
/// The neutral centre reads at magnitude 3, the middle of its level, while its value is fitted at
/// no colour. The open last level reads at 51.
pub(crate) const COLOUR_SATURATION_CENTRES: [f32; 6] = [3.0, 9.0, 16.0, 25.0, 37.0, 51.0];
/// The threads of one cube of the per-plane fit launches.
pub(crate) const COLOUR_FIT_THREADS: u32 = 256;
/// The threads of one cube of the wide-kernel launch.
pub(crate) const COLOUR_FIT_KERNEL_THREADS: u32 = 256;
/// The threads that share one query of the wide-kernel launch, each summing a share of the cells.
pub(crate) const COLOUR_FIT_KERNEL_LANES: u32 = 8;
/// The knots of the brightness base, evenly spaced over luma 0 to 255.
pub(crate) const COLOUR_FIT_KNOTS: u32 = 17;
/// The weight of the brightness base's second-difference penalty.
#[cfg(test)]
pub(crate) const COLOUR_FIT_KNOT_PENALTY: f32 = 2.0;
/// The ridge on the brightness base's scaled normal equations.
///
/// It keeps the fit defined when every populated cell sits at one brightness.
pub(crate) const COLOUR_FIT_RIDGE: f32 = 1.0e-5;
/// The fewest kept blocks a cell needs to join the fit.
#[cfg(test)]
pub(crate) const COLOUR_FIT_MIN_BLOCKS: f32 = 8.0;
/// The bandwidth of the wide-kernel base, in kernel units.
#[cfg(test)]
pub(crate) const COLOUR_FIT_BANDWIDTH: f32 = 1.0;
/// The luma codes of one kernel unit.
#[cfg(test)]
pub(crate) const COLOUR_KERNEL_LUMA_STEP: f32 = 32.0;
/// The chroma codes of one kernel unit.
pub(crate) const COLOUR_KERNEL_CHROMA_STEP: f32 = 12.0;
/// The kernel prior's weight, as a share of the plane's kept blocks.
#[cfg(test)]
pub(crate) const COLOUR_FIT_PRIOR_SHARE: f32 = 0.002;
/// The kept blocks at which a cell sits halfway between the base and its own level.
#[cfg(test)]
pub(crate) const COLOUR_FIT_PULL: f32 = 15.0;
/// The log grain gap the luma table ignores before a cell moves off the base.
#[cfg(test)]
pub(crate) const COLOUR_FIT_LUMA_DEAD_ZONE: f32 = 0.1;
/// The smallest chroma gain.
pub(crate) const COLOUR_CHROMA_GAIN_MIN: f32 = 0.4;
/// The largest chroma gain.
pub(crate) const COLOUR_CHROMA_GAIN_MAX: f32 = 3.0;
/// The kept blocks at which a plane's gains reach half their fitted log size.
#[cfg(test)]
pub(crate) const COLOUR_GAIN_BLOCK_RAMP: f32 = 256.0;

/// The words of one cell's fit record.
pub(crate) const COLOUR_FIT_CELL_FIELDS: u32 = 5;
/// The plane header word of the kernel prior, after the knots.
pub(crate) const COLOUR_FIT_PLANE_PRIOR: u32 = COLOUR_FIT_KNOTS;
/// The plane header word that is 1 when a cell is populated.
pub(crate) const COLOUR_FIT_PLANE_POPULATED: u32 = COLOUR_FIT_PLANE_PRIOR + 1;
/// The plane header word of the blocks every cell keeps.
pub(crate) const COLOUR_FIT_PLANE_BLOCKS: u32 = COLOUR_FIT_PLANE_POPULATED + 1;
/// The plane header word of the lowest mean luma of a populated cell.
pub(crate) const COLOUR_FIT_PLANE_LUMA_LOW: u32 = COLOUR_FIT_PLANE_BLOCKS + 1;
/// The plane header word of the highest mean luma of a populated cell.
pub(crate) const COLOUR_FIT_PLANE_LUMA_HIGH: u32 = COLOUR_FIT_PLANE_LUMA_LOW + 1;
/// The words of one plane's fit header.
pub(crate) const COLOUR_FIT_PLANE_WORDS: u32 = COLOUR_FIT_PLANE_LUMA_HIGH + 1;
/// The base queries of one plane, every cell's mean colour then every cell's centre.
pub(crate) const COLOUR_FIT_QUERIES: u32 = 2 * COLOUR_CELLS;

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

pub(crate) fn record_count(planes: u32, luma: bool) -> u32 {
    let extra = if luma { 0 } else { planes };
    planes * COLOUR_CELLS + extra
}
