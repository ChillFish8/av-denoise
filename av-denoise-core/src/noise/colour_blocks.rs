use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

#[cfg(test)]
use super::colour::COLOUR_CELLS;
use super::colour::{
    COLOUR_MEAN_FIELDS,
    COLOUR_MEAN_THREADS,
    COLOUR_SLOT_MARGIN,
    CellFrame,
    ColourCells,
    ColourGrid,
    chroma_bias,
    eight_bit_scale,
    grid_blocks,
    grid_index,
    plane_words,
};
use super::colour_fit::ColourFit;
use super::history::{WindowBounds, history_capacity};
use super::state::NoiseState;
use super::temporal::temporal_stats_blocks;
use super::{WORD_BYTES, check_bytes};
use crate::engine::{ChromaLayout, Geometry, SampleFormat};
use crate::gpu::shader_index::NOISE_COLOUR_MEANS;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch};

const _: () = assert!(
    NOISE_COLOUR_MEANS.workgroup[0] == COLOUR_MEAN_THREADS,
    "noise_colour_means sums each block on one workgroup"
);
const _: () = assert!(
    NOISE_COLOUR_MEANS.binds_densely(5),
    "noise_colour_means reads three planes and writes two grids"
);

/// The mean luma, Cb and Cr of every noise block of the newest frames, on both noise grids.
///
/// The engine measures each frame's means from all three planes before its passes see the frame,
/// so the luma pass reads the chroma of its blocks and the chroma pass the luma of its blocks.
/// Each slot is tagged with its frame, so a read never returns another frame's means.
#[derive(Clone)]
pub(crate) struct ColourBlocks {
    client: GpuClient,
    geometry: Geometry,
    /// Each slot's luma grid means, then its chroma grid means.
    slots: Arc<[[GpuBuffer; 2]]>,
    tags: Arc<Mutex<Vec<Option<u32>>>>,
}

impl ColourBlocks {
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
    pub(crate) fn source(&self, grid: ColourGrid) -> ColourSource {
        ColourSource {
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
pub(crate) struct ColourSource {
    blocks: ColourBlocks,
    grid: ColourGrid,
}

impl ColourSource {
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
pub(super) struct ColourMeasure {
    source: ColourSource,
    cells: ColourCells,
    fit: ColourFit,
}

/// The buffers and scale one collaborative pass reads its colour gains from.
pub(crate) struct ColourGainInputs {
    /// One log gain table per channel.
    pub gains: GpuBuffer,
    #[cfg(test)]
    pub gains_len: usize,
    /// The block means of the pass's centre frame, on the pass's own grid.
    pub means: GpuBuffer,
    #[cfg(test)]
    pub means_len: usize,
    /// The factor from a normalised sample to the 8-bit scale.
    pub scale: f32,
}

#[cfg(test)]
impl ColourGainInputs {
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

impl NoiseState {
    /// Pools each reading's blocks into colour cells from the next reading on, with the block
    /// means `source` holds.
    ///
    /// A state that holds fixed values or keeps no temporal stats pools nothing.
    pub(crate) fn measure_colour(&mut self, source: ColourSource) -> Result<(), GpuError> {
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
        let cells = ColourCells::new(&self.client, shape.channels, luma, capacity)?;
        let fit = ColourFit::new(&self.client, shape.channels, luma)?;
        let measure = ColourMeasure { source, cells, fit };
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

        let input = CellFrame {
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
    pub(crate) fn colour_cells(&self) -> Option<&ColourCells> {
        self.colour.as_ref().map(|colour| &colour.cells)
    }

    /// The grain model fitted from the last window, `None` for a state that pools no colour cells.
    pub(crate) fn colour_fit(&self) -> Option<&ColourFit> {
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
    pub(crate) fn colour_gain_inputs(&self, frame: u32) -> Result<Option<ColourGainInputs>, anyhow::Error> {
        let Some(colour) = self.colour.as_ref() else {
            return Ok(None);
        };

        let gains = colour.fit.gains();
        let source = &colour.source;
        let means = source.held_means(frame)?;
        #[cfg(test)]
        let geometry = source.blocks.geometry;
        #[cfg(test)]
        let blocks = grid_blocks(geometry, source.grid);
        #[cfg(test)]
        let channels = self.shape.channels;

        let inputs = ColourGainInputs {
            gains: gains.clone(),
            #[cfg(test)]
            gains_len: (channels * COLOUR_CELLS) as usize,
            means,
            #[cfg(test)]
            means_len: blocks * COLOUR_MEAN_FIELDS as usize,
            scale: source.grain_scale(),
        };

        Ok(Some(inputs))
    }
}
