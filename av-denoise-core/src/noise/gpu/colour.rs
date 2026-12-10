use std::f32::consts::{SQRT_2, TAU};
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::{WORD_BYTES, check_bytes};
use crate::engine::{ChromaLayout, Geometry, SampleFormat};
use crate::gpu::shader_index::{
    NOISE_COLOUR_ACCUMULATE,
    NOISE_COLOUR_CLEAR,
    NOISE_COLOUR_LEVELS,
    NOISE_COLOUR_MEANS,
    NOISE_COLOUR_WINDOW,
};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, Launch, check_channels};
use crate::noise::colour::{
    COLOUR_BLOCK_THREADS,
    COLOUR_CELL_WORDS,
    COLOUR_LEVEL_FIELDS,
    COLOUR_MEAN_FIELDS,
    COLOUR_MEAN_THREADS,
    COLOUR_SLOT_MARGIN,
    ColourGrid,
    chroma_bias,
    eight_bit_scale,
    grid_blocks,
    grid_index,
    plane_words,
    record_count,
};
use crate::noise::history::WindowBounds;
use crate::noise::temporal::{temporal_stats_blocks, temporal_stats_record_len};

const _: () = assert!(
    NOISE_COLOUR_MEANS.workgroup[0] == COLOUR_MEAN_THREADS,
    "noise_colour_means sums each block on one workgroup"
);
const _: () = assert!(
    NOISE_COLOUR_MEANS.binds_densely(5),
    "noise_colour_means reads three planes and writes two grids"
);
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

/// The mean luma, Cb and Cr of every noise block of the newest frames, on both noise grids.
///
/// Each slot is tagged with its frame, so a read never returns another frame's means.
pub struct GpuColourBlocks {
    /// The frame the noise grids cover.
    geometry: Geometry,
    /// Each slot's luma grid means, then its chroma grid means.
    slots: Vec<[GpuBuffer; 2]>,
    /// The stream frame each slot holds.
    tags: Mutex<Vec<Option<u32>>>,
}

impl GpuColourBlocks {
    /// The block means of a stream of `geometry` frames, `None` for gray frames.
    ///
    /// They are held for the `held_frames` frames the passes hold, so a pass still reads the means
    /// of the frame it is centred on.
    pub fn new(client: &GpuClient, geometry: Geometry, held_frames: usize) -> Result<Option<Self>, GpuError> {
        if geometry.chroma == ChromaLayout::Gray {
            return Ok(None);
        }

        let slot_count = held_frames + COLOUR_SLOT_MARGIN;
        let luma_bytes = means_bytes(geometry, ColourGrid::Luma);
        let chroma_bytes = means_bytes(geometry, ColourGrid::Chroma);

        let mut slots = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            let luma_means = client.alloc(luma_bytes)?;
            let chroma_means = client.alloc(chroma_bytes)?;
            slots.push([luma_means, chroma_means]);
        }

        let tags = vec![None; slot_count];
        let blocks = GpuColourBlocks {
            geometry,
            slots,
            tags: Mutex::new(tags),
        };

        Ok(Some(blocks))
    }

    /// The slot that holds stream frame `frame`.
    fn slot_index(&self, frame: u32) -> usize {
        frame as usize % self.slots.len()
    }

    /// Queues the measure of stream frame `frame`'s block means from its `planes`, luma first.
    ///
    /// Each plane holds its samples in the stream's input format, packed into whole words.
    pub fn queue(&self, client: &GpuClient, planes: [&GpuBuffer; 3], frame: u32) -> Result<(), GpuError> {
        let index = self.slot_index(frame);
        let [luma_means, chroma_means] = &self.slots[index];
        let geometry = self.geometry;
        let format = geometry.input;
        let subsampling = geometry.chroma.subsampling();
        let (luma_blocks_x, luma_blocks_y) = temporal_stats_blocks(geometry.width, geometry.height);
        let (chroma_width, chroma_height) = geometry.plane_dims(1);
        let (_, chroma_blocks_y) = temporal_stats_blocks(chroma_width, chroma_height);

        let name = NOISE_COLOUR_MEANS.name;
        let luma_words = plane_words(format, geometry.width, geometry.height);
        let chroma_words = plane_words(format, chroma_width, chroma_height);
        let luma_bytes = luma_words as u64 * WORD_BYTES;
        let chroma_bytes = chroma_words as u64 * WORD_BYTES;
        let [luma, cb, cr] = planes;
        check_bytes(name, "luma plane bytes", luma_bytes, luma.whole())?;
        check_bytes(name, "cb plane bytes", chroma_bytes, cb.whole())?;
        check_bytes(name, "cr plane bytes", chroma_bytes, cr.whole())?;

        let rows = luma_blocks_y + chroma_blocks_y;
        if luma_blocks_x > 0 && rows > 0 {
            let float = u32::from(format == SampleFormat::F32);
            let spec = [
                geometry.width,
                geometry.height,
                subsampling.shift_x,
                subsampling.shift_y,
                format.samples_per_word(),
                float,
            ];
            let scale = eight_bit_scale(format);
            let bias = chroma_bias(format);
            let push = [scale.to_bits(), bias.to_bits()];
            let bindings = [
                luma.range(0, luma_bytes),
                cb.range(0, chroma_bytes),
                cr.range(0, chroma_bytes),
                luma_means.whole(),
                chroma_means.whole(),
            ];
            let launch = Launch {
                kernel: &NOISE_COLOUR_MEANS,
                spec: &spec,
                push: bytemuck::cast_slice(&push),
                bindings: &bindings,
                groups: [luma_blocks_x, rows, 1],
            };
            client.dispatch(&launch)?;
        }

        let mut tags = self.lock_tags();
        tags[index] = Some(frame);

        Ok(())
    }

    /// Stream frame `frame`'s means on `grid`, or `None` if its slot holds another frame.
    pub fn read(&self, grid: ColourGrid, frame: u32) -> Option<&GpuBuffer> {
        let index = self.slot_index(frame);
        let tags = self.lock_tags();
        let holds_frame = tags[index] == Some(frame);
        let means = &self.slots[index][grid_index(grid)];

        holds_frame.then_some(means)
    }

    fn lock_tags(&self) -> MutexGuard<'_, Vec<Option<u32>>> {
        self.tags.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The bytes of one slot's means on `grid`, at least one word so an empty grid still allocates.
fn means_bytes(geometry: Geometry, grid: ColourGrid) -> u64 {
    let blocks = grid_blocks(geometry, grid) as u64;
    let bytes = blocks * u64::from(COLOUR_MEAN_FIELDS) * WORD_BYTES;

    bytes.max(WORD_BYTES)
}

/// One frame's inputs to the cell sums.
pub struct GpuCellFrame<'a> {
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
/// Each plane holds [COLOUR_CELLS](crate::noise::colour::COLOUR_CELLS) cell records of
/// [COLOUR_CELL_WORDS](crate::noise::colour::COLOUR_CELL_WORDS) words. Chroma planes also hold one
/// plane record each after every plane's cells. Stream frame `frame` keeps its fixed-point sums in
/// slot `frame % capacity`, and a frame read again replaces them.
pub struct GpuColourCells {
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

impl GpuColourCells {
    /// Cells for `planes` planes, which are luma with `luma` and chroma otherwise, with a ring of
    /// `capacity` frames.
    pub fn new(client: &GpuClient, planes: u32, luma: bool, capacity: u32) -> Result<Self, GpuError> {
        check_channels(&NOISE_COLOUR_ACCUMULATE, planes)?;

        let records = record_count(planes, luma);
        let words = (records * COLOUR_CELL_WORDS) as usize;
        let ring_words = words * capacity as usize;
        let ring_zeroes = vec![0_i32; ring_words];
        let window_zeroes = vec![0.0_f32; words];

        let cells = GpuColourCells {
            planes,
            luma,
            capacity,
            frames: client.upload(&ring_zeroes)?,
            window: client.upload(&window_zeroes)?,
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
    pub fn queue_frame(
        &self,
        client: &GpuClient,
        input: &GpuCellFrame<'_>,
        frame: u32,
    ) -> Result<(), GpuError> {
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
