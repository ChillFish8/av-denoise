use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::nl4d::grain::consts::CHUNK_FRAMES;
use crate::nlmeans::gpu::zero::zero_words;
use crate::noise::colour::{COLOUR_CELLS, COLOUR_FIT_PLANE_WORDS};
use crate::noise::gpu::colour_fit::GpuColourFit;
use crate::noise::gpu::history::GpuReadingHistory;
use crate::noise::{READING_AVDS_WORDS, READING_SIGMA, READING_SIGMA_LOW, READING_WORDS};

/// Words a colour fit snapshot holds per frame for `planes` planes.
pub(crate) fn colour_frame_len(planes: u32) -> usize {
    let plane_len = 2 * COLOUR_CELLS as usize + COLOUR_FIT_PLANE_WORDS as usize;
    planes as usize * plane_len
}

/// What one pass filtered its centre frame with.
pub(crate) struct GpuPassSources<'a> {
    /// Readings of the latest stream frames, or `None` when noise is not measured.
    pub history: Option<&'a GpuReadingHistory>,
    /// Stream frame the pass is centred on.
    pub centre_frame: u32,
    /// Grain model the pass scaled its thresholds by, or `None` without the colour model.
    pub colour: Option<&'a GpuColourFit>,
    /// Scene reading's luma sigma for the centre frame in one word, or `None` without a scene
    /// reading.
    pub scene_sigma: Option<&'a GpuBuffer>,
}

/// One chunk's snapshot buffers, one slot per frame.
#[derive(Clone)]
pub(super) struct GpuSnapshotChunk {
    /// Each frame's noise reading, present when the reading is kept.
    pub noise: Option<GpuBuffer>,
    /// Each frame's colour fit, present when the colour fit is kept.
    pub colour: Option<GpuBuffer>,
}

/// The noise reading and colour fit each frame was filtered with.
pub(super) struct GpuSnapshotMeasure {
    /// Frames in the ring, one staging slot each.
    ring_frames: u32,
    /// [READING_AVDS_WORDS] values per ring slot, present when the reading is kept.
    noise: Option<GpuBuffer>,
    /// One colour fit per ring slot, present once the colour fit is kept.
    colour: Option<GpuColourSlots>,
}

/// The staged colour fit of each ring slot.
struct GpuColourSlots {
    planes: u32,
    /// [colour_frame_len] values per ring slot.
    slots: GpuBuffer,
}

/// A buffer slice measured in 32-bit words from `offset`.
struct GpuSpan<'a> {
    buffer: &'a GpuBuffer,
    offset: usize,
}

impl GpuSnapshotMeasure {
    /// Allocates slots for a ring of `ring_frames` frames, keeping noise readings when
    /// `keeps_noise` is set.
    pub(super) fn new(client: &GpuClient, ring_frames: u32, keeps_noise: bool) -> Result<Self, GpuError> {
        let noise_len = ring_frames as usize * READING_AVDS_WORDS as usize;
        let noise = if keeps_noise {
            let buffer = zeroed_words(client, noise_len)?;
            Some(buffer)
        } else {
            None
        };

        Ok(Self {
            ring_frames,
            noise,
            colour: None,
        })
    }

    /// Keeps the colour fit of `planes` planes from the next pass on.
    pub(super) fn keep_colour(&mut self, client: &GpuClient, planes: u32) -> Result<(), GpuError> {
        let slots_len = self.ring_frames as usize * colour_frame_len(planes);
        let slots = zeroed_words(client, slots_len)?;

        self.colour = Some(GpuColourSlots { planes, slots });
        Ok(())
    }

    /// Values in one frame's noise reading, or 0 when the reading is not kept.
    pub(super) fn noise_len(&self) -> usize {
        if self.noise.is_some() {
            READING_AVDS_WORDS as usize
        } else {
            0
        }
    }

    /// Values in one frame's colour fit, or 0 when the colour fit is not kept.
    pub(super) fn colour_len(&self) -> usize {
        self.colour
            .as_ref()
            .map_or(0, |colour| colour_frame_len(colour.planes))
    }

    /// Copies what the pass filtered with into the ring slot `ring_slot` of its centre frame.
    pub(super) fn keep(
        &self,
        client: &GpuClient,
        sources: &GpuPassSources<'_>,
        ring_slot: u32,
    ) -> Result<(), GpuError> {
        let ring_slot = ring_slot as usize;

        if let (Some(noise), Some(history)) = (self.noise.as_ref(), sources.history) {
            let reading_words = READING_WORDS as usize;
            let words = READING_AVDS_WORDS as usize;
            let capacity = history.capacity();
            let history_slot = (sources.centre_frame % capacity) as usize;
            let source = GpuSpan {
                buffer: history.records(),
                offset: history_slot * reading_words,
            };
            let target = GpuSpan {
                buffer: noise,
                offset: ring_slot * words,
            };
            copy_values(client, &source, &target, words)?;
        }

        if let (Some(noise), Some(sigma)) = (self.noise.as_ref(), sources.scene_sigma) {
            self.keep_scene_sigma(client, noise, sigma, ring_slot)?;
        }

        if let (Some(colour), Some(fit)) = (self.colour.as_ref(), sources.colour) {
            self.keep_colour_fit(client, colour, fit, ring_slot)?;
        }

        Ok(())
    }

    /// Writes the scene reading's luma `sigma` over the luma sigma and low sigma of ring slot
    /// `ring_slot`.
    fn keep_scene_sigma(
        &self,
        client: &GpuClient,
        noise: &GpuBuffer,
        sigma: &GpuBuffer,
        ring_slot: usize,
    ) -> Result<(), GpuError> {
        let words = READING_AVDS_WORDS as usize;
        let slot_start = ring_slot * words;

        for word in [READING_SIGMA, READING_SIGMA_LOW] {
            let source = GpuSpan {
                buffer: sigma,
                offset: 0,
            };
            let target = GpuSpan {
                buffer: noise,
                offset: slot_start + word as usize,
            };
            copy_values(client, &source, &target, 1)?;
        }

        Ok(())
    }

    /// Copies each plane's table, gains, and header into ring slot `ring_slot`.
    fn keep_colour_fit(
        &self,
        client: &GpuClient,
        colour: &GpuColourSlots,
        fit: &GpuColourFit,
        ring_slot: usize,
    ) -> Result<(), GpuError> {
        let expected_table_bytes = u64::from(colour.planes * COLOUR_CELLS) * WORD_BYTES;
        debug_assert_eq!(
            expected_table_bytes,
            fit.table().bytes(),
            "the slots match the fit's planes"
        );

        let cells = COLOUR_CELLS as usize;
        let header_len = COLOUR_FIT_PLANE_WORDS as usize;
        let planes = colour.planes as usize;
        let frame_len = colour_frame_len(colour.planes);
        let plane_len = 2 * cells + header_len;

        for plane in 0..planes {
            let plane_start = ring_slot * frame_len + plane * plane_len;
            let parts = [
                (fit.table(), plane * cells, cells),
                (fit.gains(), plane * cells, cells),
                (fit.fit_planes(), plane * header_len, header_len),
            ];

            let mut target_offset = plane_start;
            for (buffer, offset, len) in parts {
                let source = GpuSpan { buffer, offset };
                let target = GpuSpan {
                    buffer: &colour.slots,
                    offset: target_offset,
                };
                copy_values(client, &source, &target, len)?;
                target_offset += len;
            }
        }

        Ok(())
    }

    /// Allocates a chunk with every frame slot zeroed.
    pub(super) fn open_chunk(&self, client: &GpuClient) -> Result<GpuSnapshotChunk, GpuError> {
        let frames = CHUNK_FRAMES as usize;
        let noise_len = frames * self.noise_len();
        let colour_len = frames * self.colour_len();

        let noise = if self.noise.is_some() {
            let buffer = zeroed_words(client, noise_len)?;
            Some(buffer)
        } else {
            None
        };

        let colour = if self.colour.is_some() {
            let buffer = zeroed_words(client, colour_len)?;
            Some(buffer)
        } else {
            None
        };

        Ok(GpuSnapshotChunk { noise, colour })
    }

    /// Copies ring slot `ring_slot` into frame slot `chunk_frames` of `chunk`.
    pub(super) fn measure(
        &self,
        client: &GpuClient,
        ring_slot: u32,
        chunk: &GpuSnapshotChunk,
        chunk_frames: u32,
    ) -> Result<(), GpuError> {
        debug_assert!(chunk_frames < CHUNK_FRAMES, "the chunk has a slot for the frame");

        let ring_slot = ring_slot as usize;
        let frame_slot = chunk_frames as usize;

        if let (Some(noise), Some(chunk_noise)) = (self.noise.as_ref(), chunk.noise.as_ref()) {
            let len = self.noise_len();
            copy_slot(client, noise, chunk_noise, ring_slot, frame_slot, len)?;
        }

        let colour = self.colour.as_ref();
        if let (Some(colour), Some(chunk_colour)) = (colour, chunk.colour.as_ref()) {
            let len = self.colour_len();
            copy_slot(client, &colour.slots, chunk_colour, ring_slot, frame_slot, len)?;
        }

        Ok(())
    }
}

/// Allocates a buffer of `len` zeroed 32-bit words on `client`.
fn zeroed_words(client: &GpuClient, len: usize) -> Result<GpuBuffer, GpuError> {
    let bytes = len.max(1) as u64 * WORD_BYTES;
    let buffer = client.alloc(bytes)?;
    let whole = buffer.whole();
    zero_words(client, whole)?;

    Ok(buffer)
}

/// Copies slot `ring_slot` of `ring`, `len` values per slot, into slot `frame_slot` of `chunk`.
fn copy_slot(
    client: &GpuClient,
    ring: &GpuBuffer,
    chunk: &GpuBuffer,
    ring_slot: usize,
    frame_slot: usize,
    len: usize,
) -> Result<(), GpuError> {
    let source = GpuSpan {
        buffer: ring,
        offset: ring_slot * len,
    };
    let target = GpuSpan {
        buffer: chunk,
        offset: frame_slot * len,
    };

    copy_values(client, &source, &target, len)
}

/// Copies `len` 32-bit words from `source` into `target` on the device.
fn copy_values(
    client: &GpuClient,
    source: &GpuSpan<'_>,
    target: &GpuSpan<'_>,
    len: usize,
) -> Result<(), GpuError> {
    if len == 0 {
        return Ok(());
    }

    let bytes = len as u64 * WORD_BYTES;
    let src_offset = source.offset as u64 * WORD_BYTES;
    let dst_offset = target.offset as u64 * WORD_BYTES;
    let src_range = source.buffer.range(src_offset, bytes);
    let dst_range = target.buffer.range(dst_offset, bytes);

    client.copy_range(src_range, dst_range)
}
