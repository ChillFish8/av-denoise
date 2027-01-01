use std::collections::VecDeque;

use super::fields::SavedFieldRing;
use super::kernels::{BLOCK_PIXELS, MAX_NEIGHBOURS, WienerBindings, WienerGeometry, launch_wiener_at};
use super::{WienerPreset, WienerStrength};
use crate::engine::BufferSize;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::MotionCtx;

/// Computes the element counts of every geometry-sized GPU buffer [WienerStage] allocates.
///
/// When `has_downstream_stage` is true (chained directly into [StabiliserCore]), the standalone
/// ping-pong output buffers are omitted because `nl4d_wiener_overlap` writes directly into the
/// downstream ring.
pub(crate) fn wiener_buffer_sizes_for(
    width: u32,
    height: u32,
    channels: u32,
    temporal_radius: u32,
    grid: &MotionCtx,
    has_downstream_stage: bool,
) -> Vec<BufferSize> {
    let ring_frames = 2 * u64::from(temporal_radius) + 1;
    let frame_elems = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(u64::from(channels)));
    let ring_elems = frame_elems.and_then(|elems| elems.checked_mul(ring_frames));
    let filtered_blocks = if temporal_radius == 0 {
        Some(1)
    } else {
        u64::from(grid.blocks_x)
            .checked_mul(u64::from(grid.blocks_y))
            .and_then(|blocks| blocks.checked_mul(BLOCK_PIXELS))
            .and_then(|pixels| pixels.checked_mul(u64::from(channels)))
    };

    let mut sizes = vec![
        ("wiener denoised ring", ring_elems),
        ("wiener filtered blocks", filtered_blocks),
    ];
    if !has_downstream_stage {
        sizes.push(("wiener output", frame_elems));
    }

    sizes
}

/// Computes the element counts of a standalone [WienerStage::new] allocation.
#[cfg(test)]
pub(crate) fn wiener_buffer_sizes(
    width: u32,
    height: u32,
    channels: u32,
    temporal_radius: u32,
    grid: &MotionCtx,
) -> Vec<BufferSize> {
    wiener_buffer_sizes_for(width, height, channels, temporal_radius, grid, false)
}

/// Manages the `2R + 1` denoised-frame ring and scratch buffers for frequency-domain Wiener filtering.
pub(crate) struct WienerStage {
    geom: WienerGeometry,
    preset: WienerPreset,
    temporal_radius: u32,
    frame_bytes: u64,
    filtered_blocks_bytes: u64,
    frames: GpuBuffer,
    filtered_blocks: GpuBuffer,
    outputs: Option<[GpuBuffer; 2]>,
    next_output_slot: usize,
    ready_frames: VecDeque<u32>,
    resident_range: Option<(u32, u32)>,
}

impl WienerStage {
    /// Allocates the `2R + 1` denoised ring, filtered-block scratch buffer, and ping-pong outputs.
    pub(crate) fn new(
        client: &GpuClient,
        strength: WienerStrength,
        width: u32,
        height: u32,
        channels: u32,
        temporal_radius: u32,
        grid: &MotionCtx,
    ) -> Result<Self, GpuError> {
        Self::new_with_outputs(
            client,
            strength,
            width,
            height,
            channels,
            temporal_radius,
            grid,
            true,
        )
    }

    /// Allocates a chained [WienerStage] without standalone ping-pong outputs for direct emission
    /// into a downstream ring buffer via [Self::wiener_next_into].
    pub(crate) fn new_chained(
        client: &GpuClient,
        strength: WienerStrength,
        width: u32,
        height: u32,
        channels: u32,
        temporal_radius: u32,
        grid: &MotionCtx,
    ) -> Result<Self, GpuError> {
        Self::new_with_outputs(
            client,
            strength,
            width,
            height,
            channels,
            temporal_radius,
            grid,
            false,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "takes GPU client, Wiener strength, plane geometry, motion grid, and output allocation flag"
    )]
    fn new_with_outputs(
        client: &GpuClient,
        strength: WienerStrength,
        width: u32,
        height: u32,
        channels: u32,
        temporal_radius: u32,
        grid: &MotionCtx,
        allocate_outputs: bool,
    ) -> Result<Self, GpuError> {
        let neighbours = 2 * temporal_radius;
        let ring_frames = 2 * temporal_radius + 1;
        let mv_stride = grid.mv_stride();
        let conf_stride = grid.conf_stride();

        let geom = WienerGeometry {
            width,
            height,
            channels,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
            neighbours,
            mv_stride,
            conf_stride,
            ring_frames,
        };
        let preset = strength.preset();

        let frame_bytes = u64::from(width) * u64::from(height) * u64::from(channels) * WORD_BYTES;
        let filtered_blocks_bytes = if neighbours > 0 {
            u64::from(grid.blocks_x)
                * u64::from(grid.blocks_y)
                * BLOCK_PIXELS
                * u64::from(channels)
                * WORD_BYTES
        } else {
            WORD_BYTES
        };

        let frames = client.alloc((u64::from(ring_frames) * frame_bytes).max(WORD_BYTES))?;
        let filtered_blocks = client.alloc(filtered_blocks_bytes.max(WORD_BYTES))?;
        let outputs = if allocate_outputs {
            let output_0 = client.alloc(frame_bytes.max(WORD_BYTES))?;
            let output_1 = client.alloc(frame_bytes.max(WORD_BYTES))?;
            Some([output_0, output_1])
        } else {
            None
        };

        Ok(Self {
            geom,
            preset,
            temporal_radius,
            frame_bytes,
            filtered_blocks_bytes,
            frames,
            filtered_blocks,
            outputs,
            next_output_slot: 0,
            ready_frames: VecDeque::with_capacity(ring_frames as usize),
            resident_range: None,
        })
    }

    /// The `2R + 1` denoised-frame ring buffer, for zero-copy writes via `output_offset_elems`.
    pub(crate) fn frames_buffer(&self) -> &GpuBuffer {
        &self.frames
    }

    /// Starting `f32` element offset inside [Self::frames_buffer] for `stream_frame`.
    pub(crate) fn slot_offset_elems(&self, stream_frame: u32) -> u32 {
        let slot = stream_frame % self.geom.ring_frames;
        slot * self.geom.width * self.geom.height * self.geom.channels
    }

    /// Records that `stream_frame` has been written directly into its ring slot and optionally
    /// queues it for Wiener emission.
    pub(crate) fn mark_resident(&mut self, stream_frame: u32, enqueue: bool) {
        #[cfg(debug_assertions)]
        for &queued in &self.ready_frames {
            let win_lo = queued.saturating_sub(self.temporal_radius);
            let win_hi = queued.saturating_add(self.temporal_radius);
            if stream_frame > win_hi {
                let overwritten = stream_frame.saturating_sub(self.geom.ring_frames);
                debug_assert!(
                    overwritten < win_lo,
                    "wiener ring slot collision: frame {stream_frame} overwrites {overwritten} inside queued frame {queued}'s window [{win_lo}..={win_hi}]"
                );
            }
        }

        let ring_span = self.geom.ring_frames - 1;
        self.resident_range = Some(match self.resident_range {
            None => (stream_frame, stream_frame),
            Some((old_min, old_max)) => {
                let new_max = old_max.max(stream_frame);
                let new_min = old_min.max(new_max.saturating_sub(ring_span));
                (new_min, new_max)
            },
        });

        if enqueue {
            self.ready_frames.push_back(stream_frame);
        }
    }

    /// Copies one denoised frame into the `2R + 1` ring and queues it for Wiener emission.
    pub(crate) fn push_denoised(
        &mut self,
        client: &GpuClient,
        stream_frame: u32,
        frame: &GpuBuffer,
    ) -> Result<(), GpuError> {
        self.store_denoised(client, stream_frame, frame, true)
    }

    /// Copies one priming denoised frame into the `2R + 1` ring without queueing it for emission.
    #[cfg(test)]
    pub(crate) fn push_priming_denoised(
        &mut self,
        client: &GpuClient,
        stream_frame: u32,
        frame: &GpuBuffer,
    ) -> Result<(), GpuError> {
        self.store_denoised(client, stream_frame, frame, false)
    }

    fn store_denoised(
        &mut self,
        client: &GpuClient,
        stream_frame: u32,
        frame: &GpuBuffer,
        enqueue: bool,
    ) -> Result<(), GpuError> {
        let slot = u64::from(stream_frame % self.geom.ring_frames);
        let src = frame.range(0, self.frame_bytes);
        let dst = self.frames.range(slot * self.frame_bytes, self.frame_bytes);
        client.copy_range(src, dst)?;
        self.mark_resident(stream_frame, enqueue);

        Ok(())
    }

    /// Whether the oldest queued frame has all `R` future denoised neighbours resident.
    pub(crate) fn can_emit(&self) -> bool {
        self.ready_frames.len() > self.temporal_radius as usize
    }

    /// Number of denoised frames currently queued for Wiener emission.
    pub(crate) fn pending_len(&self) -> usize {
        self.ready_frames.len()
    }

    /// Stream frame ID of the oldest queued frame without dequeuing it.
    pub(crate) fn peek_next_frame(&self) -> Option<u32> {
        self.ready_frames.front().copied()
    }

    /// Runs the two-pass Wiener filter for the oldest queued frame, writing directly into `output`
    /// starting at `output_offset_elems` `f32` elements.
    pub(crate) fn wiener_next_into(
        &mut self,
        client: &GpuClient,
        fields: &SavedFieldRing,
        output: &GpuBuffer,
        output_offset_elems: u32,
    ) -> Result<Option<u32>, GpuError> {
        let Some(stream_frame) = self.ready_frames.pop_front() else {
            return Ok(None);
        };

        let centre_slot = stream_frame % self.geom.ring_frames;
        let neighbours = self.geom.neighbours as usize;
        let mut slots = [u32::MAX; MAX_NEIGHBOURS as usize];

        if let Some((min_res, max_res)) = self.resident_range {
            for (nb_idx, entry) in fields
                .neighbour_frames(stream_frame)
                .iter()
                .take(neighbours)
                .enumerate()
            {
                if let Some(nb_frame) = *entry
                    && nb_frame >= min_res
                    && nb_frame <= max_res
                {
                    slots[nb_idx] = nb_frame % self.geom.ring_frames;
                }
            }
        }

        let filtered_range = self.filtered_blocks.range(0, self.filtered_blocks_bytes);

        launch_wiener_at(
            client,
            &self.geom,
            self.preset,
            centre_slot,
            &slots[..neighbours],
            output_offset_elems,
            WienerBindings {
                frames: self.frames.whole(),
                subpixel_mv: fields.mv_range(stream_frame),
                confidence: fields.conf_range(stream_frame),
                filtered_blocks: filtered_range,
                output: output.whole(),
            },
        )?;

        Ok(Some(stream_frame))
    }

    /// Runs the two-pass Wiener filter for the oldest queued frame and returns its stream frame ID
    /// and standalone output buffer.
    pub(crate) fn wiener_next(
        &mut self,
        client: &GpuClient,
        fields: &SavedFieldRing,
    ) -> Result<Option<(u32, GpuBuffer)>, GpuError> {
        if self.ready_frames.is_empty() {
            return Ok(None);
        }

        let out_slot = self.next_output_slot;
        self.next_output_slot = 1 - out_slot;
        let out_buf = self
            .outputs
            .as_ref()
            .expect("wiener_next requires standalone output buffers")[out_slot]
            .clone();

        let Some(stream_frame) = self.wiener_next_into(client, fields, &out_buf, 0)? else {
            return Ok(None);
        };

        Ok(Some((stream_frame, out_buf)))
    }

    /// Drops stream state while keeping all GPU buffer allocations.
    pub(crate) fn reset(&mut self) {
        self.ready_frames.clear();
        self.resident_range = None;
        self.next_output_slot = 0;
    }
}
