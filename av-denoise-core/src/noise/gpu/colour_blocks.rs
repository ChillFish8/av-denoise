#![cfg_attr(
    not(test),
    expect(dead_code, reason = "wired into rust-gpu engines in Wave 2")
)]

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::colour::{GpuCellFrame, GpuColourCells};
use super::colour_fit::GpuColourFit;
use super::state::GpuNoiseState;
use super::{WORD_BYTES, check_bytes};
use crate::engine::{ChromaLayout, Geometry, SampleFormat};
use crate::gpu::shader_index::NOISE_COLOUR_MEANS;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch};
use crate::noise::colour::{
    COLOUR_CELLS,
    COLOUR_MEAN_FIELDS,
    COLOUR_SLOT_MARGIN,
    ColourGrid,
    chroma_bias,
    eight_bit_scale,
    grid_blocks,
    grid_index,
    plane_words,
};
use crate::noise::history::{WindowBounds, history_capacity};
use crate::noise::temporal::temporal_stats_blocks;

/// The mean luma, Cb and Cr of every noise block of the newest frames, on both noise grids.
///
/// The engine measures each frame's means from all three planes before its passes see the frame,
/// so the luma pass reads the chroma of its blocks and the chroma pass the luma of its blocks.
/// Each slot is tagged with its frame, so a read never returns another frame's means.
#[derive(Clone)]
pub(crate) struct GpuColourBlocks {
    client: GpuClient,
    geometry: Geometry,
    /// Each slot's luma grid means, then its chroma grid means.
    slots: Arc<[[GpuBuffer; 2]]>,
    tags: Arc<Mutex<Vec<Option<u32>>>>,
}

impl GpuColourBlocks {
    /// The block means of a stream of `geometry` frames, `None` for gray frames.
    ///
    /// They are held for the `held_frames` frames the passes hold, so a pass still reads the means
    /// of the frame it is centred on.
    pub(crate) fn new(
        client: &GpuClient,
        geometry: Geometry,
        held_frames: usize,
    ) -> Result<Option<Self>, GpuError> {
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
        let blocks = Self {
            client: client.clone(),
            geometry,
            slots: Arc::from(slots),
            tags: Arc::new(Mutex::new(tags)),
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
    pub(crate) fn queue(&self, planes: [&GpuBuffer; 3], frame: u32) -> Result<(), GpuError> {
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
            self.client.dispatch(&launch)?;
        }

        let mut tags = self.lock_tags();
        tags[index] = Some(frame);

        Ok(())
    }

    /// Stream frame `frame`'s means on `grid`, or `None` if its slot holds another frame.
    pub(crate) fn read(&self, grid: ColourGrid, frame: u32) -> Option<GpuBuffer> {
        let index = self.slot_index(frame);
        let tags = self.lock_tags();
        let holds_frame = tags[index] == Some(frame);
        let means = &self.slots[index][grid_index(grid)];

        holds_frame.then(|| means.clone())
    }

    /// Empties every slot.
    pub(crate) fn clear(&self) {
        let mut tags = self.lock_tags();
        tags.fill(None);
    }

    /// The source a pass on `grid` reads its block means from.
    pub(crate) fn source(&self, grid: ColourGrid) -> GpuColourSource {
        GpuColourSource {
            blocks: self.clone(),
            grid,
        }
    }

    fn lock_tags(&self) -> MutexGuard<'_, Vec<Option<u32>>> {
        self.tags.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The block means one pass reads, on its own grid.
#[derive(Clone)]
pub(crate) struct GpuColourSource {
    blocks: GpuColourBlocks,
    grid: ColourGrid,
}

impl GpuColourSource {
    /// Stream frame `frame`'s block means on the source's grid, `None` when its slot holds another
    /// frame.
    pub(crate) fn held(&self, frame: u32) -> Option<GpuBuffer> {
        self.blocks.read(self.grid, frame)
    }

    /// Stream frame `frame`'s block means, or an error when they are no longer held.
    pub(crate) fn held_means(&self, frame: u32) -> Result<GpuBuffer, anyhow::Error> {
        let means = self.held(frame);
        let Some(means) = means else {
            let message = format!("the block colour of stream frame {frame} is not held");
            return Err(anyhow::anyhow!(message));
        };

        Ok(means)
    }

    /// The width and height of the plane the grid covers.
    pub(super) fn plane_dims(&self) -> (u32, u32) {
        let geometry = self.blocks.geometry;
        match self.grid {
            ColourGrid::Luma => (geometry.width, geometry.height),
            ColourGrid::Chroma => geometry.plane_dims(1),
        }
    }

    /// The factor from a normalised residual to the 8-bit scale.
    pub(crate) fn grain_scale(&self) -> f32 {
        let format = self.blocks.geometry.input;
        format.max_value() * eight_bit_scale(format)
    }
}

/// The bytes of one slot's means on `grid`, at least one word so an empty grid still allocates.
fn means_bytes(geometry: Geometry, grid: ColourGrid) -> u64 {
    let blocks = grid_blocks(geometry, grid) as u64;
    let bytes = blocks * u64::from(COLOUR_MEAN_FIELDS) * WORD_BYTES;

    bytes.max(WORD_BYTES)
}

/// A pass's block means, the cells it pools them into and the model fitted from them.
pub(super) struct GpuColourMeasure {
    source: GpuColourSource,
    cells: GpuColourCells,
    fit: GpuColourFit,
}

/// The buffers and scale one collaborative pass reads its colour gains from.
pub(crate) struct GpuColourGainInputs {
    /// One log gain table per channel.
    pub gains: GpuBuffer,
    pub gains_len: usize,
    /// The block means of the pass's centre frame, on the pass's own grid.
    pub means: GpuBuffer,
    pub means_len: usize,
    /// The factor from a normalised sample to the 8-bit scale.
    pub scale: f32,
}

impl GpuColourGainInputs {
    /// Inputs for a pass whose kernel never reads them, every buffer one word of `placeholder`.
    pub(crate) fn unread(placeholder: &GpuBuffer) -> Self {
        Self {
            gains: placeholder.clone(),
            gains_len: 1,
            means: placeholder.clone(),
            means_len: 1,
            scale: 0.0,
        }
    }
}

impl GpuNoiseState {
    /// Pools each reading's blocks into colour cells from the next reading on, with the block
    /// means `source` holds.
    ///
    /// A state that holds fixed values or keeps no temporal stats pools nothing.
    pub(crate) fn measure_colour(&mut self, source: GpuColourSource) -> Result<(), GpuError> {
        let has_stats = self
            .measurement
            .as_ref()
            .is_some_and(|measurement| measurement.stats.is_some());
        if !has_stats {
            return Ok(());
        }

        let plane_dims = source.plane_dims();
        let shape = self.shape;
        let shape_dims = (shape.width, shape.height);
        debug_assert_eq!(plane_dims, shape_dims, "the block means cover the measured plane");

        let luma = source.grid == ColourGrid::Luma;
        let capacity = history_capacity(shape.ring_radius);
        let cells = GpuColourCells::new(&self.client, shape.channels, luma, capacity)?;
        let fit = GpuColourFit::new(&self.client, shape.channels, luma)?;
        let measure = GpuColourMeasure { source, cells, fit };
        self.colour = Some(measure);

        Ok(())
    }

    /// Queues the pooling of the stats in `slot`, read as stream frame `frame`, into that frame's
    /// colour cells.
    ///
    /// A state that pools no colour cells queues nothing.
    ///
    /// # Errors
    ///
    /// Returns an error when the block means of `frame` are not held.
    pub(crate) fn queue_colour_cells(&self, slot: u32, frame: u32) -> Result<(), anyhow::Error> {
        let Some(colour) = self.colour.as_ref() else {
            return Ok(());
        };

        let source = &colour.source;
        let means = source.held_means(frame)?;
        let records = self
            .records_range(slot)
            .expect("colour cells imply temporal stats");
        let shape = self.shape;

        let input = GpuCellFrame {
            records,
            means: &means,
            width: shape.width,
            height: shape.height,
            grain_scale: source.grain_scale(),
        };
        colour.cells.queue_frame(&self.client, &input, frame)?;

        Ok(())
    }

    /// Queues the sums of the colour cells of the stream frames `bounds` names, and the grain
    /// model fitted from them.
    ///
    /// A state that pools no colour cells queues nothing.
    pub(super) fn queue_colour_window(&self, bounds: WindowBounds) -> Result<(), GpuError> {
        let Some(colour) = self.colour.as_ref() else {
            return Ok(());
        };

        colour.cells.queue_window(&self.client, bounds)?;

        let window = colour.cells.window();
        colour.fit.queue(&self.client, window)
    }

    /// The colour cells, `None` for a state that pools none.
    #[cfg(test)]
    pub(crate) fn colour_cells(&self) -> Option<&GpuColourCells> {
        self.colour.as_ref().map(|colour| &colour.cells)
    }

    /// The grain model fitted from the last window, `None` for a state that pools no colour cells.
    pub(crate) fn colour_fit(&self) -> Option<&GpuColourFit> {
        self.colour.as_ref().map(|colour| &colour.fit)
    }

    /// Each plane's log gain table from the last window, `None` for a state that pools no colour
    /// cells.
    #[cfg(test)]
    pub(crate) fn colour_gains(&self) -> Option<&GpuBuffer> {
        self.colour.as_ref().map(|colour| colour.fit.gains())
    }

    /// The gain tables and stream frame `frame`'s block means, which the collaborative filter
    /// scales its thresholds by, `None` for a state that pools no colour cells.
    ///
    /// # Errors
    ///
    /// Returns an error when the block means of `frame` are not held.
    pub(crate) fn colour_gain_inputs(
        &self,
        frame: u32,
    ) -> Result<Option<GpuColourGainInputs>, anyhow::Error> {
        let Some(colour) = self.colour.as_ref() else {
            return Ok(None);
        };

        let gains = colour.fit.gains();
        let source = &colour.source;
        let means = source.held_means(frame)?;
        let geometry = source.blocks.geometry;
        let blocks = grid_blocks(geometry, source.grid);
        let channels = self.shape.channels;

        let inputs = GpuColourGainInputs {
            gains: gains.clone(),
            gains_len: (channels * COLOUR_CELLS) as usize,
            means,
            means_len: blocks * COLOUR_MEAN_FIELDS as usize,
            scale: source.grain_scale(),
        };

        Ok(Some(inputs))
    }
}
