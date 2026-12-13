#[cfg(any(feature = "vulkan", feature = "metal"))]
use std::f32::consts::{SQRT_2, TAU};

#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::history::WindowBounds;
use super::temporal::temporal_stats_blocks;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::temporal::temporal_stats_record_len;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::{WORD_BYTES, check_bytes};
use crate::engine::{Geometry, SampleFormat};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::shader_index::{
    NOISE_COLOUR_ACCUMULATE,
    NOISE_COLOUR_CLEAR,
    NOISE_COLOUR_LEVELS,
    NOISE_COLOUR_WINDOW,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, Launch, check_channels};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::nlmeans::zero::zero_words;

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

#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = {
    let entries = [
        (&NOISE_COLOUR_ACCUMULATE, 3),
        (&NOISE_COLOUR_CLEAR, 1),
        (&NOISE_COLOUR_WINDOW, 2),
        (&NOISE_COLOUR_LEVELS, 3),
    ];
    let mut index = 0;
    while index < entries.len() {
        let (entry, bindings) = entries[index];
        assert!(
            entry.workgroup[0] == COLOUR_BLOCK_THREADS,
            "the colour cell kernels run one block, word or cell per thread"
        );
        assert!(
            entry.binds_densely(bindings),
            "the colour cell kernels read every binding"
        );
        index += 1;
    }
};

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

/// One frame's inputs to the cell sums.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub struct CellFrame<'a> {
    /// One slot's temporal-stats records.
    pub records: BufferRange<'a>,
    /// The block means of the same frame, on the records' grid.
    pub means: &'a GpuBuffer,
    /// The width of the plane the records cover.
    pub width: u32,
    /// The height of the plane the records cover.
    pub height: u32,
    /// The factor from a normalised residual to the 8-bit scale.
    pub grain_scale: f32,
}

/// The grain of one pass's planes per colour cell, one ring slot per stream frame, and the sums of
/// the last noise window.
///
/// Each plane holds [COLOUR_CELLS] cell records of [COLOUR_CELL_WORDS] words. Chroma planes also
/// hold one plane record each after every plane's cells. Stream frame `frame` keeps its fixed-point
/// sums in slot `frame % capacity`, and a frame read again replaces them.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub struct ColourCells {
    /// The planes each frame's records hold.
    planes: u32,
    /// Whether the planes are luma, which gates on the luma grain floor and has no plane records.
    luma: bool,
    /// The ring slots, one per stream frame.
    capacity: u32,
    /// Every slot's sums in fixed point.
    frames: GpuBuffer,
    /// The last window's sums, decoded.
    window: GpuBuffer,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl ColourCells {
    /// Cells for `planes` planes, which are luma with `luma` and chroma otherwise, with a ring of
    /// `capacity` frames.
    pub fn new(client: &GpuClient, planes: u32, luma: bool, capacity: u32) -> Result<Self, GpuError> {
        check_channels(&NOISE_COLOUR_ACCUMULATE, planes)?;

        let records = record_count(planes, luma);
        let words = u64::from(records * COLOUR_CELL_WORDS);
        let ring_bytes = words * u64::from(capacity) * WORD_BYTES;
        let window_bytes = words * WORD_BYTES;

        let frames = client.alloc(ring_bytes)?;
        zero_words(client, frames.whole())?;
        let window = client.alloc(window_bytes)?;
        zero_words(client, window.whole())?;

        let cells = ColourCells {
            planes,
            luma,
            capacity,
            frames,
            window,
        };

        Ok(cells)
    }

    /// The words one frame's sums and the window's sums hold.
    pub fn words(&self) -> usize {
        let records = record_count(self.planes, self.luma);
        (records * COLOUR_CELL_WORDS) as usize
    }

    /// The last window's decoded sums.
    pub fn window(&self) -> &GpuBuffer {
        &self.window
    }

    /// The fixed-point sums of every ring slot, slot after slot.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only the parity tests read the ring back")
    )]
    pub fn frames(&self) -> &GpuBuffer {
        &self.frames
    }

    /// The ring slot of stream frame `frame`.
    pub fn slot(&self, frame: u32) -> u32 {
        frame % self.capacity
    }

    /// Queues the sums of stream frame `frame`'s blocks into its slot, in two launches.
    ///
    /// A frame without blocks only clears its slot.
    pub fn queue_frame(&self, client: &GpuClient, input: &CellFrame<'_>, frame: u32) -> Result<(), GpuError> {
        let (blocks_x, blocks_y) = temporal_stats_blocks(input.width, input.height);
        let blocks = blocks_x * blocks_y;

        let name = NOISE_COLOUR_ACCUMULATE.name;
        let record_len = temporal_stats_record_len(self.planes);
        let records_bytes = u64::from(blocks * record_len) * WORD_BYTES;
        check_bytes(name, "records bytes", records_bytes, input.records)?;
        let means_bytes = u64::from(blocks * COLOUR_MEAN_FIELDS) * WORD_BYTES;
        check_bytes(name, "means bytes", means_bytes, input.means.whole())?;

        let words = self.words() as u32;
        let slot = self.slot(frame);
        let slot_base = slot * words;
        let word_groups = words.div_ceil(COLOUR_BLOCK_THREADS);

        let clear_spec = [words];
        let clear_push = [slot_base];
        let clear_bindings = [self.frames.whole()];
        let clear = Launch {
            kernel: &NOISE_COLOUR_CLEAR,
            spec: &clear_spec,
            push: bytemuck::cast_slice(&clear_push),
            bindings: &clear_bindings,
            groups: [word_groups, 1, 1],
        };
        client.dispatch(&clear)?;

        if blocks == 0 {
            return Ok(());
        }

        let accumulate_spec = [
            input.width,
            input.height,
            self.planes,
            u32::from(self.luma),
            SQRT_2.to_bits(),
            TAU.to_bits(),
        ];
        let accumulate_push = [input.grain_scale.to_bits(), slot_base];
        let accumulate_bindings = [
            input.records,
            input.means.range(0, means_bytes),
            self.frames.whole(),
        ];
        let block_groups = blocks.div_ceil(COLOUR_BLOCK_THREADS);
        let accumulate = Launch {
            kernel: &NOISE_COLOUR_ACCUMULATE,
            spec: &accumulate_spec,
            push: bytemuck::cast_slice(&accumulate_push),
            bindings: &accumulate_bindings,
            groups: [block_groups, 1, 1],
        };
        client.dispatch(&accumulate)
    }

    /// Queues the sums of the stream frames `bounds` names into the window's sums, in one launch.
    pub fn queue_window(&self, client: &GpuClient, bounds: WindowBounds) -> Result<(), GpuError> {
        let words = self.words() as u32;
        let word_groups = words.div_ceil(COLOUR_BLOCK_THREADS);

        let spec = [words];
        let push = [bounds.first(), bounds.last(), self.capacity];
        let bindings = [self.frames.whole(), self.window.whole()];
        let launch = Launch {
            kernel: &NOISE_COLOUR_WINDOW,
            spec: &spec,
            push: bytemuck::cast_slice(&push),
            bindings: &bindings,
            groups: [word_groups, 1, 1],
        };
        client.dispatch(&launch)
    }
}

/// Queues every colour cell's kept count and level from the window's sums `window`, leaving out
/// the blocks above `ceilings`, into `levels`.
///
/// `cells` covers every plane's colour cells. The levels are mean log grain with `mean_level` and
/// median log grain otherwise. No cells queue nothing.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub fn queue_colour_levels(
    client: &GpuClient,
    window: &GpuBuffer,
    ceilings: &GpuBuffer,
    levels: &GpuBuffer,
    cells: u32,
    mean_level: bool,
) -> Result<(), GpuError> {
    let name = NOISE_COLOUR_LEVELS.name;
    let window_bytes = u64::from(cells * COLOUR_CELL_WORDS) * WORD_BYTES;
    check_bytes(name, "window bytes", window_bytes, window.whole())?;
    let ceilings_bytes = u64::from(cells) * WORD_BYTES;
    check_bytes(name, "ceilings bytes", ceilings_bytes, ceilings.whole())?;
    let levels_bytes = u64::from(cells * COLOUR_LEVEL_FIELDS) * WORD_BYTES;
    check_bytes(name, "levels bytes", levels_bytes, levels.whole())?;

    if cells == 0 {
        return Ok(());
    }

    let spec = [cells, u32::from(mean_level)];
    let bindings = [
        window.range(0, window_bytes),
        ceilings.range(0, ceilings_bytes),
        levels.range(0, levels_bytes),
    ];
    let groups = cells.div_ceil(COLOUR_BLOCK_THREADS);
    let launch = Launch {
        kernel: &NOISE_COLOUR_LEVELS,
        spec: &spec,
        push: &[],
        bindings: &bindings,
        groups: [groups, 1, 1],
    };
    client.dispatch(&launch)
}
