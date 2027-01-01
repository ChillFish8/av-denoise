use std::collections::VecDeque;

use super::kernels::{MAX_NEIGHBOURS, StabiliseBindings, StabiliseGeometry, launch_stabilise};
use super::{StabilisePreset, StabilizeSmoothing, StabilizeStrength};
use crate::engine::BufferSize;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::MotionCtx;
use crate::nl4d::wiener::SavedFieldRing;

/// Computes the element counts of every geometry-sized GPU buffer [StabiliserCore::new] allocates.
pub(crate) fn stabiliser_core_buffer_sizes(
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
    let ring_elems = frame_elems.and_then(|elems| elems.checked_mul(ring_frames));
    let conf_words = neighbours.checked_mul(u64::from(grid.conf_stride()));

    vec![
        ("stabiliser denoised ring", ring_elems),
        ("stabiliser block weights", conf_words),
        ("stabiliser output", frame_elems),
    ]
}

/// Manages the `2R + 1` denoised-frame ring and scratch buffers for MDegrain stabilisation while
/// borrowing immutable flow fields from a shared [SavedFieldRing].
pub(crate) struct StabiliserCore {
    geom: StabiliseGeometry,
    preset: StabilisePreset,
    smoothing: StabilizeSmoothing,
    temporal_radius: u32,
    frame_bytes: u64,
    conf_set_bytes: u64,
    frames: GpuBuffer,
    block_weights: GpuBuffer,
    outputs: [GpuBuffer; 2],
    next_output_slot: usize,
    ready_frames: VecDeque<u32>,
    resident_range: Option<(u32, u32)>,
}

impl StabiliserCore {
    /// Allocates the `2R + 1` denoised ring, block-weights scratch buffer, and ping-pong outputs.
    #[expect(
        clippy::too_many_arguments,
        reason = "takes GPU client, stabilisation strength/smoothing, plane geometry, and motion grid"
    )]
    pub(crate) fn new(
        client: &GpuClient,
        strength: StabilizeStrength,
        smoothing: StabilizeSmoothing,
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

        let geom = StabiliseGeometry {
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
        let conf_set_bytes = u64::from(neighbours) * u64::from(conf_stride) * WORD_BYTES;

        let frames = client.alloc((u64::from(ring_frames) * frame_bytes).max(WORD_BYTES))?;
        let block_weights = client.alloc(conf_set_bytes.max(WORD_BYTES))?;
        let output_0 = client.alloc(frame_bytes.max(WORD_BYTES))?;
        let output_1 = client.alloc(frame_bytes.max(WORD_BYTES))?;

        Ok(Self {
            geom,
            preset,
            smoothing,
            temporal_radius,
            frame_bytes,
            conf_set_bytes,
            frames,
            block_weights,
            outputs: [output_0, output_1],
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
    /// queues it for stabilised emission.
    pub(crate) fn mark_resident(&mut self, stream_frame: u32, enqueue: bool) {
        #[cfg(debug_assertions)]
        for &queued in &self.ready_frames {
            let win_lo = queued.saturating_sub(self.temporal_radius);
            let win_hi = queued.saturating_add(self.temporal_radius);
            if stream_frame > win_hi {
                let overwritten = stream_frame.saturating_sub(self.geom.ring_frames);
                debug_assert!(
                    overwritten < win_lo,
                    "stabiliser ring slot collision: frame {stream_frame} overwrites {overwritten} inside queued frame {queued}'s window [{win_lo}..={win_hi}]"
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

    /// Copies one denoised frame into the `2R + 1` ring and queues it for stabilised emission.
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

    /// Number of denoised frames currently queued for stabilised emission.
    pub(crate) fn pending_len(&self) -> usize {
        self.ready_frames.len()
    }

    /// Runs the two-pass MDegrain temporal stabiliser for the oldest queued frame and returns its
    /// stream frame ID and output buffer.
    pub(crate) fn stabilise_next(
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

        let out_slot = self.next_output_slot;
        self.next_output_slot = 1 - out_slot;

        let weights_range = if self.geom.neighbours > 0 {
            self.block_weights.range(0, self.conf_set_bytes)
        } else {
            self.block_weights.range(0, WORD_BYTES)
        };

        let scene_sigma = fields.scene_sigma(stream_frame);

        launch_stabilise(
            client,
            &self.geom,
            self.preset,
            self.smoothing,
            scene_sigma,
            centre_slot,
            &slots[..neighbours],
            StabiliseBindings {
                frames: self.frames.whole(),
                subpixel_mv: fields.mv_range(stream_frame),
                confidence: fields.conf_range(stream_frame),
                block_weights: weights_range,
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

#[cfg(test)]
pub(crate) fn stabilise_buffer_sizes(
    width: u32,
    height: u32,
    channels: u32,
    temporal_radius: u32,
    grid: &MotionCtx,
) -> Vec<BufferSize> {
    let field_ring_frames = 2 * temporal_radius + 1;
    let core = stabiliser_core_buffer_sizes(width, height, channels, temporal_radius, grid);
    let fields = crate::nl4d::wiener::saved_field_ring_buffer_sizes(
        temporal_radius,
        field_ring_frames,
        grid,
        "stabiliser saved vectors",
        "stabiliser saved confidence",
    );

    vec![core[0], fields[0], fields[1], core[1], core[2]]
}

#[cfg(test)]
pub(crate) struct Stabiliser {
    core: StabiliserCore,
    fields: SavedFieldRing,
}

#[cfg(test)]
impl Stabiliser {
    #[expect(
        clippy::too_many_arguments,
        reason = "takes GPU client, stabilisation strength/smoothing, plane geometry, and motion grid"
    )]
    pub(crate) fn new(
        client: &GpuClient,
        strength: StabilizeStrength,
        smoothing: StabilizeSmoothing,
        width: u32,
        height: u32,
        channels: u32,
        temporal_radius: u32,
        grid: &MotionCtx,
    ) -> Result<Self, GpuError> {
        let field_ring_frames = 2 * temporal_radius + 1;
        let core = StabiliserCore::new(
            client,
            strength,
            smoothing,
            width,
            height,
            channels,
            temporal_radius,
            grid,
        )?;
        let fields = SavedFieldRing::new(client, temporal_radius, field_ring_frames, grid)?;

        Ok(Self { core, fields })
    }

    pub(crate) fn save_fields(
        &mut self,
        client: &GpuClient,
        stream_frame: u32,
        subpixel_mv: &GpuBuffer,
        confidence: &GpuBuffer,
        neighbour_frames: &[u32],
        scene_sigma: f32,
    ) -> Result<(), GpuError> {
        self.fields.save_fields(
            client,
            stream_frame,
            subpixel_mv,
            confidence,
            neighbour_frames,
            scene_sigma,
        )
    }

    pub(crate) fn push_denoised(
        &mut self,
        client: &GpuClient,
        stream_frame: u32,
        frame: &GpuBuffer,
    ) -> Result<(), GpuError> {
        self.core.push_denoised(client, stream_frame, frame)
    }

    pub(crate) fn push_priming_denoised(
        &mut self,
        client: &GpuClient,
        stream_frame: u32,
        frame: &GpuBuffer,
    ) -> Result<(), GpuError> {
        self.core.push_priming_denoised(client, stream_frame, frame)
    }

    pub(crate) fn can_emit(&self) -> bool {
        self.core.can_emit()
    }

    pub(crate) fn pending_len(&self) -> usize {
        self.core.pending_len()
    }

    pub(crate) fn stabilise_next(
        &mut self,
        client: &GpuClient,
    ) -> Result<Option<(u32, GpuBuffer)>, GpuError> {
        self.core.stabilise_next(client, &self.fields)
    }

    pub(crate) fn reset(&mut self) {
        self.core.reset();
        self.fields.reset();
    }
}
