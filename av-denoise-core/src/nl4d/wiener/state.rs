use std::collections::VecDeque;

use super::fields::SavedFieldRing;
use super::kernels::{BLOCK_PIXELS, MAX_NEIGHBOURS, WienerBindings, WienerGeometry, launch_wiener};
use super::{WienerPreset, WienerStrength};
use crate::engine::BufferSize;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::MotionCtx;

/// Computes the element counts of every geometry-sized GPU buffer [WienerStage::new] allocates.
pub(crate) fn wiener_buffer_sizes(
    width: u32,
    height: u32,
    channels: u32,
    temporal_radius: u32,
    grid: &MotionCtx,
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

    vec![
        ("wiener denoised ring", ring_elems),
        ("wiener filtered blocks", filtered_blocks),
        ("wiener output", frame_elems),
    ]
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
    neighbour_slots: GpuBuffer,
    outputs: [GpuBuffer; 2],
    next_output_slot: usize,
    ready_frames: VecDeque<u32>,
    resident_range: Option<(u32, u32)>,
}

impl WienerStage {
    /// Allocates the `2R + 1` denoised ring, filtered-block scratch buffer, neighbour slot buffer,
    /// and ping-pong outputs.
    pub(crate) fn new(
        client: &GpuClient,
        strength: WienerStrength,
        width: u32,
        height: u32,
        channels: u32,
        temporal_radius: u32,
        grid: &MotionCtx,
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
        let slots_bytes = (u64::from(neighbours) * WORD_BYTES).max(WORD_BYTES);

        let frames = client.alloc((u64::from(ring_frames) * frame_bytes).max(WORD_BYTES))?;
        let filtered_blocks = client.alloc(filtered_blocks_bytes.max(WORD_BYTES))?;
        let neighbour_slots = client.alloc(slots_bytes)?;
        let output_0 = client.alloc(frame_bytes.max(WORD_BYTES))?;
        let output_1 = client.alloc(frame_bytes.max(WORD_BYTES))?;

        Ok(Self {
            geom,
            preset,
            temporal_radius,
            frame_bytes,
            filtered_blocks_bytes,
            frames,
            filtered_blocks,
            neighbour_slots,
            outputs: [output_0, output_1],
            next_output_slot: 0,
            ready_frames: VecDeque::with_capacity(ring_frames as usize),
            resident_range: None,
        })
    }

    /// Copies one denoised frame into the `2R + 1` ring and queues it for Wiener emission.
    pub(crate) fn push_denoised(
        &mut self,
        client: &GpuClient,
        stream_frame: u32,
        frame: &GpuBuffer,
    ) -> Result<(), GpuError> {
        self.store_denoised(client, stream_frame, frame)?;
        self.ready_frames.push_back(stream_frame);
        Ok(())
    }

    /// Copies one priming denoised frame into the `2R + 1` ring without queueing it for emission.
    pub(crate) fn push_priming_denoised(
        &mut self,
        client: &GpuClient,
        stream_frame: u32,
        frame: &GpuBuffer,
    ) -> Result<(), GpuError> {
        self.store_denoised(client, stream_frame, frame)
    }

    fn store_denoised(
        &mut self,
        client: &GpuClient,
        stream_frame: u32,
        frame: &GpuBuffer,
    ) -> Result<(), GpuError> {
        let slot = u64::from(stream_frame % self.geom.ring_frames);
        let src = frame.range(0, self.frame_bytes);
        let dst = self.frames.range(slot * self.frame_bytes, self.frame_bytes);
        client.copy_range(src, dst)?;

        let ring_span = self.geom.ring_frames - 1;
        self.resident_range = Some(match self.resident_range {
            None => (stream_frame, stream_frame),
            Some((old_min, old_max)) => {
                let new_max = old_max.max(stream_frame);
                let new_min = old_min.max(new_max.saturating_sub(ring_span));
                (new_min, new_max)
            },
        });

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

    /// Runs the two-pass Wiener filter for the oldest queued frame and returns its stream frame ID
    /// and output buffer.
    pub(crate) fn wiener_next(
        &mut self,
        client: &GpuClient,
        fields: &SavedFieldRing,
    ) -> Result<Option<(u32, GpuBuffer)>, GpuError> {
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

        if neighbours > 0 {
            client.write_small(&self.neighbour_slots, &slots[..neighbours])?;
        }

        let out_slot = self.next_output_slot;
        self.next_output_slot = 1 - out_slot;

        let slots_range = if self.geom.neighbours > 0 {
            self.neighbour_slots
                .range(0, u64::from(self.geom.neighbours) * WORD_BYTES)
        } else {
            self.neighbour_slots.range(0, WORD_BYTES)
        };

        let filtered_range = self.filtered_blocks.range(0, self.filtered_blocks_bytes);

        launch_wiener(
            client,
            &self.geom,
            self.preset,
            centre_slot,
            WienerBindings {
                frames: self.frames.whole(),
                subpixel_mv: fields.mv_range(stream_frame),
                confidence: fields.conf_range(stream_frame),
                neighbour_slots: slots_range,
                filtered_blocks: filtered_range,
                output: self.outputs[out_slot].whole(),
            },
        )?;

        Ok(Some((stream_frame, self.outputs[out_slot].clone())))
    }

    /// Drops stream state while keeping all GPU buffer allocations.
    pub(crate) fn reset(&mut self) {
        self.ready_frames.clear();
        self.resident_range = None;
        self.next_output_slot = 0;
    }
}
