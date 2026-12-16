use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::colour::{
    COLOUR_MEAN_FIELDS,
    COLOUR_MEAN_THREADS,
    COLOUR_SLOT_MARGIN,
    ColourGrid,
    chroma_bias,
    eight_bit_scale,
    grid_blocks,
    grid_index,
    plane_words,
};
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
}

/// The bytes of one slot's means on `grid`, at least one word so an empty grid still allocates.
fn means_bytes(geometry: Geometry, grid: ColourGrid) -> u64 {
    let blocks = grid_blocks(geometry, grid) as u64;
    let bytes = blocks * u64::from(COLOUR_MEAN_FIELDS) * WORD_BYTES;

    bytes.max(WORD_BYTES)
}
