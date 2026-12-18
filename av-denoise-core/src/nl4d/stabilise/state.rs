use std::collections::VecDeque;

use super::kernels::{
    MAX_NEIGHBOURS,
    StabiliseBlendBindings,
    StabiliseGeometry,
    StabiliseWeightsBindings,
    launch_stabilise_blend,
    launch_stabilise_weights,
    pack_neighbour_slots,
};
use super::{StabilisePreset, StabilizeStrength};
use crate::engine::BufferSize;
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::MotionCtx;

/// Computes the element counts of every geometry-sized GPU buffer [Stabiliser::new] allocates.
pub(crate) fn stabilise_buffer_sizes(
    width: u32,
    height: u32,
    channels: u32,
    temporal_radius: u32,
    grid: &MotionCtx,
) -> Vec<BufferSize> {
    let ring_frames = 2 * u64::from(temporal_radius) + 1;
    let neighbours = 2 * u64::from(temporal_radius);
    let frame_elems = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(u64::from(channels)));
    let frames_ring = frame_elems.and_then(|elems| elems.checked_mul(ring_frames));
    let mv_frame = neighbours.checked_mul(u64::from(grid.mv_stride()));
    let saved_mv = mv_frame.and_then(|elems| elems.checked_mul(ring_frames));
    let conf_frame = neighbours.checked_mul(u64::from(grid.conf_stride()));
    let saved_conf = conf_frame.and_then(|elems| elems.checked_mul(ring_frames));
    let blocks = u64::from(grid.blocks_x).checked_mul(u64::from(grid.blocks_y));
    let block_weights = blocks.and_then(|count| count.checked_mul(neighbours));

    vec![
        ("stabiliser denoised ring", frames_ring),
        ("stabiliser saved vectors", saved_mv),
        ("stabiliser saved confidence", saved_conf),
        ("stabiliser block weights", block_weights),
        ("stabiliser output", frame_elems),
    ]
}

/// Manages the denoised-frame ring, saved motion-field rings, and temporal stabilisation passes.
pub(crate) struct Stabiliser {
    geom: StabiliseGeometry,
    preset: StabilisePreset,
    temporal_radius: u32,
    storage_align: u64,
    frame_bytes: u64,
    mv_frame_bytes: u64,
    conf_frame_bytes: u64,
    frames: GpuBuffer,
    vectors: GpuBuffer,
    confidence: GpuBuffer,
    block_weights: GpuBuffer,
    outputs: [GpuBuffer; 2],
    next_output_slot: usize,
    ready_frames: VecDeque<u32>,
    resident_range: Option<(u32, u32)>,
}

impl Stabiliser {
    /// Allocates the denoised ring, saved field rings, weight scratch, and alternating outputs.
    pub(crate) fn new(
        client: &GpuClient,
        strength: StabilizeStrength,
        width: u32,
        height: u32,
        channels: u32,
        temporal_radius: u32,
        grid: &MotionCtx,
    ) -> Result<Self, GpuError> {
        let neighbours = 2 * temporal_radius;
        if neighbours > MAX_NEIGHBOURS {
            return Err(GpuError::LaunchMismatch {
                name: "nl4d_stabilise",
                what: "neighbours",
                expected: MAX_NEIGHBOURS as usize,
                got: neighbours as usize,
            });
        }

        let ring_frames = 2 * temporal_radius + 1;
        let geom = StabiliseGeometry {
            width,
            height,
            channels,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
            neighbours,
            mv_stride: grid.mv_stride(),
            conf_stride: grid.conf_stride(),
            ring_frames,
        };
        let preset = strength.preset();
        let storage_align = client.properties().storage_offset_alignment.max(1);

        let frame_elems = u64::from(width) * u64::from(height) * u64::from(channels);
        let frame_bytes = frame_elems * WORD_BYTES;
        let frames_bytes = u64::from(ring_frames) * frame_bytes;
        let mv_frame_bytes = u64::from(neighbours) * u64::from(geom.mv_stride) * WORD_BYTES;
        let conf_frame_bytes = u64::from(neighbours) * u64::from(geom.conf_stride) * WORD_BYTES;
        let vectors_bytes = (u64::from(ring_frames) * mv_frame_bytes).max(WORD_BYTES);
        let confidence_bytes = (u64::from(ring_frames) * conf_frame_bytes).max(WORD_BYTES);
        let blocks = u64::from(grid.blocks_x) * u64::from(grid.blocks_y);
        let block_weights_bytes = (u64::from(neighbours) * blocks * WORD_BYTES).max(WORD_BYTES);

        let frames = client.alloc(frames_bytes.max(WORD_BYTES))?;
        let vectors = client.alloc(vectors_bytes)?;
        let confidence = client.alloc(confidence_bytes)?;
        let block_weights = client.alloc(block_weights_bytes)?;
        let output_0 = client.alloc(frame_bytes.max(WORD_BYTES))?;
        let output_1 = client.alloc(frame_bytes.max(WORD_BYTES))?;

        Ok(Self {
            geom,
            preset,
            temporal_radius,
            storage_align,
            frame_bytes,
            mv_frame_bytes,
            conf_frame_bytes,
            frames,
            vectors,
            confidence,
            block_weights,
            outputs: [output_0, output_1],
            next_output_slot: 0,
            ready_frames: VecDeque::with_capacity(ring_frames as usize),
            resident_range: None,
        })
    }

    /// Saves the gathered subpixel motion vectors and confidences for `stream_frame`.
    pub(crate) fn save_fields(
        &self,
        client: &GpuClient,
        stream_frame: u32,
        subpixel_mv: &GpuBuffer,
        confidence: &GpuBuffer,
    ) -> Result<(), GpuError> {
        if self.geom.neighbours == 0 {
            return Ok(());
        }

        let slot = u64::from(stream_frame % self.geom.ring_frames);
        let mv_src = subpixel_mv.range(0, self.mv_frame_bytes);
        let mv_dst = self
            .vectors
            .range(slot * self.mv_frame_bytes, self.mv_frame_bytes);
        client.copy_range(mv_src, mv_dst)?;

        let conf_src = confidence.range(0, self.conf_frame_bytes);
        let conf_dst = self
            .confidence
            .range(slot * self.conf_frame_bytes, self.conf_frame_bytes);
        client.copy_range(conf_src, conf_dst)
    }

    /// Returns the ring slice for `stream_frame` when its byte offset meets device storage alignment.
    pub(crate) fn slot_range(&self, stream_frame: u32) -> Option<BufferRange<'_>> {
        let slot = u64::from(stream_frame % self.geom.ring_frames);
        let offset = slot * self.frame_bytes;
        if !offset.is_multiple_of(self.storage_align) {
            return None;
        }

        let range = self.frames.range(offset, self.frame_bytes);
        Some(range)
    }

    fn record_resident(&mut self, stream_frame: u32) {
        self.resident_range = match self.resident_range {
            None => Some((stream_frame, stream_frame)),
            Some((min_f, max_f)) => {
                let new_max = max_f.max(stream_frame);
                let oldest_valid = new_max.saturating_sub(self.geom.ring_frames - 1);
                let new_min = min_f.min(stream_frame).max(oldest_valid);
                Some((new_min, new_max))
            },
        };
    }

    fn copy_into_ring(
        &mut self,
        client: &GpuClient,
        stream_frame: u32,
        frame: &GpuBuffer,
    ) -> Result<(), GpuError> {
        let slot = u64::from(stream_frame % self.geom.ring_frames);
        let src = frame.range(0, self.frame_bytes);
        let dst = self.frames.range(slot * self.frame_bytes, self.frame_bytes);
        client.copy_range(src, dst)?;
        self.record_resident(stream_frame);

        Ok(())
    }

    /// Marks a frame written directly into [Self::slot_range] as resident and queues it for emission.
    pub(crate) fn record_denoised(&mut self, stream_frame: u32) {
        self.record_resident(stream_frame);
        self.ready_frames.push_back(stream_frame);
    }

    /// Marks a priming frame written directly into [Self::slot_range] as resident without queueing it.
    pub(crate) fn record_priming_denoised(&mut self, stream_frame: u32) {
        self.record_resident(stream_frame);
    }

    /// Copies a denoised frame into the ring and queues it for stabilisation.
    pub(crate) fn push_denoised(
        &mut self,
        client: &GpuClient,
        stream_frame: u32,
        frame: &GpuBuffer,
    ) -> Result<(), GpuError> {
        self.copy_into_ring(client, stream_frame, frame)?;
        self.ready_frames.push_back(stream_frame);
        Ok(())
    }

    /// Copies a priming context frame into the ring without queueing it for emission.
    pub(crate) fn push_priming_denoised(
        &mut self,
        client: &GpuClient,
        stream_frame: u32,
        frame: &GpuBuffer,
    ) -> Result<(), GpuError> {
        self.copy_into_ring(client, stream_frame, frame)
    }

    /// Returns whether enough future denoised frames are resident to emit the oldest ready frame.
    pub(crate) fn can_emit(&self) -> bool {
        self.ready_frames.len() > self.temporal_radius as usize
    }

    /// Returns the number of denoised frames still waiting to be stabilised.
    pub(crate) fn pending_len(&self) -> usize {
        self.ready_frames.len()
    }

    /// Stabilises and emits the oldest ready frame, or returns `Ok(None)` when none are queued.
    pub(crate) fn stabilise_next(
        &mut self,
        client: &GpuClient,
    ) -> Result<Option<(u32, GpuBuffer)>, GpuError> {
        let Some(stream_frame) = self.ready_frames.pop_front() else {
            return Ok(None);
        };

        let centre_slot = stream_frame % self.geom.ring_frames;
        let radius = i64::from(self.temporal_radius);
        let neighbours = self.geom.neighbours as usize;
        let mut slots = [u32::MAX; MAX_NEIGHBOURS as usize];

        if let Some((min_f, max_f)) = self.resident_range {
            let min_res = i64::from(min_f);
            let max_res = i64::from(max_f);
            for (k, slot_out) in slots.iter_mut().enumerate().take(neighbours) {
                let k_i64 = k as i64;
                let lag = if k_i64 < radius {
                    k_i64 - radius
                } else {
                    k_i64 - radius + 1
                };
                let target = i64::from(stream_frame) + lag;
                if target >= min_res && target <= max_res {
                    *slot_out = (target as u32) % self.geom.ring_frames;
                }
            }
        }

        let packed_slots = pack_neighbour_slots(&slots[..neighbours]);

        let mv_range = if self.geom.neighbours > 0 {
            let offset = u64::from(centre_slot) * self.mv_frame_bytes;
            self.vectors.range(offset, self.mv_frame_bytes)
        } else {
            self.vectors.whole()
        };
        let conf_range = if self.geom.neighbours > 0 {
            let offset = u64::from(centre_slot) * self.conf_frame_bytes;
            self.confidence.range(offset, self.conf_frame_bytes)
        } else {
            self.confidence.whole()
        };

        let out_slot = self.next_output_slot;
        self.next_output_slot = (out_slot + 1) % self.outputs.len();
        let output = &self.outputs[out_slot];

        launch_stabilise_weights(
            client,
            &self.geom,
            self.preset,
            centre_slot,
            packed_slots,
            StabiliseWeightsBindings {
                frames: self.frames.whole(),
                subpixel_mv: mv_range,
                confidence: conf_range,
                block_weights: self.block_weights.whole(),
            },
        )?;

        launch_stabilise_blend(
            client,
            &self.geom,
            centre_slot,
            packed_slots,
            StabiliseBlendBindings {
                frames: self.frames.whole(),
                subpixel_mv: mv_range,
                block_weights: self.block_weights.whole(),
                output: output.whole(),
            },
        )?;

        Ok(Some((stream_frame, output.clone())))
    }

    /// Drops stream state while keeping all GPU buffer allocations.
    pub(crate) fn reset(&mut self) {
        self.ready_frames.clear();
        self.resident_range = None;
        self.next_output_slot = 0;
    }
}
