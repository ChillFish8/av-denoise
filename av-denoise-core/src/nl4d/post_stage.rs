use std::collections::VecDeque;

use super::params::Nl4dParams;
use super::stabilise::{
    DenoisedDelayRing,
    StabiliserCore,
    delay_ring_buffer_sizes,
    stabiliser_core_buffer_sizes,
};
use super::wiener::{SavedFieldRing, WienerStage, saved_field_ring_buffer_sizes, wiener_buffer_sizes_for};
use crate::engine::BufferSize;
use crate::front::FrameFront;
use crate::gpu::{GpuBuffer, GpuClient, GpuError};
use crate::motion::MotionCtx;

/// First active post-denoising stage consuming normalised NL4D frames `D(T)`.
pub(crate) enum FirstStage {
    Wiener(Box<WienerStage>),
    Stabilise(Box<StabiliserCore>),
}

impl FirstStage {
    fn frames_buffer(&self) -> &GpuBuffer {
        match self {
            Self::Wiener(stage) => stage.frames_buffer(),
            Self::Stabilise(stage) => stage.frames_buffer(),
        }
    }

    fn slot_offset_elems(&self, stream_frame: u32) -> u32 {
        match self {
            Self::Wiener(stage) => stage.slot_offset_elems(stream_frame),
            Self::Stabilise(stage) => stage.slot_offset_elems(stream_frame),
        }
    }

    fn mark_resident(&mut self, stream_frame: u32, enqueue: bool) {
        match self {
            Self::Wiener(stage) => stage.mark_resident(stream_frame, enqueue),
            Self::Stabilise(stage) => stage.mark_resident(stream_frame, enqueue),
        }
    }

    fn push_denoised(
        &mut self,
        client: &GpuClient,
        stream_frame: u32,
        frame: &GpuBuffer,
    ) -> Result<(), GpuError> {
        match self {
            Self::Wiener(stage) => stage.push_denoised(client, stream_frame, frame),
            Self::Stabilise(stage) => stage.push_denoised(client, stream_frame, frame),
        }
    }

    fn can_emit(&self) -> bool {
        match self {
            Self::Wiener(stage) => stage.can_emit(),
            Self::Stabilise(stage) => stage.can_emit(),
        }
    }

    fn pending_len(&self) -> usize {
        match self {
            Self::Wiener(stage) => stage.pending_len(),
            Self::Stabilise(stage) => stage.pending_len(),
        }
    }

    fn emit_next(
        &mut self,
        client: &GpuClient,
        fields: &SavedFieldRing,
    ) -> Result<Option<(u32, GpuBuffer)>, GpuError> {
        match self {
            Self::Wiener(stage) => stage.wiener_next(client, fields),
            Self::Stabilise(stage) => stage.stabilise_next(client, fields),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Wiener(stage) => stage.reset(),
            Self::Stabilise(stage) => stage.reset(),
        }
    }
}

/// Optional second post-denoising stage consuming Stage 1 outputs.
pub(crate) enum SecondStage {
    Stabilise(Box<StabiliserCore>),
    Delay(DenoisedDelayRing),
}

impl SecondStage {
    fn push(&mut self, client: &GpuClient, stream_frame: u32, frame: &GpuBuffer) -> Result<(), GpuError> {
        match self {
            Self::Stabilise(stage) => stage.push_denoised(client, stream_frame, frame),
            Self::Delay(delay) => delay.push(client, stream_frame, frame),
        }
    }

    fn can_emit(&self) -> bool {
        match self {
            Self::Stabilise(stage) => stage.can_emit(),
            Self::Delay(delay) => delay.can_emit(),
        }
    }

    fn pending_len(&self) -> usize {
        match self {
            Self::Stabilise(stage) => stage.pending_len(),
            Self::Delay(delay) => delay.pending_len(),
        }
    }

    fn emit_next(
        &mut self,
        client: &GpuClient,
        fields: &SavedFieldRing,
    ) -> Result<Option<(u32, GpuBuffer)>, GpuError> {
        match self {
            Self::Stabilise(stage) => stage.stabilise_next(client, fields),
            Self::Delay(delay) => Ok(delay.pop_next()),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Stabilise(stage) => stage.reset(),
            Self::Delay(delay) => delay.reset(),
        }
    }
}

/// Active 1-stage or 2-stage post-denoising pipeline sharing a single immutable [SavedFieldRing].
pub(crate) struct ActivePostPipeline {
    fields: SavedFieldRing,
    stage1: FirstStage,
    stage2: Option<SecondStage>,
}

impl ActivePostPipeline {
    /// Saves one frame's immutable flow fields into the shared field ring.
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

    /// Stage 1's denoised-frame ring buffer, for zero-copy writes from `collab_normalise`.
    pub(crate) fn stage1_frames_buffer(&self) -> &GpuBuffer {
        self.stage1.frames_buffer()
    }

    /// Starting `f32` element offset inside [Self::stage1_frames_buffer] for `stream_frame`.
    pub(crate) fn stage1_slot_offset_elems(&self, stream_frame: u32) -> u32 {
        self.stage1.slot_offset_elems(stream_frame)
    }

    /// Records that `stream_frame` was written directly into Stage 1's ring slot.
    pub(crate) fn mark_stage1_resident(&mut self, stream_frame: u32, enqueue: bool) {
        self.stage1.mark_resident(stream_frame, enqueue);
    }

    /// Pushes one normalised NL4D frame into Stage 1 (used when grain measurement requires
    /// normalising into `self.outputs` first).
    pub(crate) fn push_denoised_stage1(
        &mut self,
        client: &GpuClient,
        stream_frame: u32,
        frame: &GpuBuffer,
    ) -> Result<(), GpuError> {
        self.stage1.push_denoised(client, stream_frame, frame)
    }

    /// Whether Stage 1 has a ready frame that should be pumped into Stage 2 during streaming.
    pub(crate) fn needs_stage1_to_stage2_pump(&self) -> bool {
        self.stage2.is_some() && self.stage1.can_emit()
    }

    /// Whether Stage 1 still has queued tail frames to pump into Stage 2 during flush.
    pub(crate) fn has_stage1_tail_for_stage2(&self) -> bool {
        self.stage2.is_some() && self.stage1.pending_len() > 0
    }

    /// Runs Stage 1 for its oldest queued frame and pushes the output into Stage 2.
    ///
    /// When Stage 1 is [FirstStage::Wiener] and Stage 2 is [SecondStage::Stabilise],
    /// `nl4d_wiener_overlap` writes directly into Stage 2's ring slot with zero frame copies.
    pub(crate) fn pump_stage1_to_stage2(&mut self, client: &GpuClient) -> Result<(), GpuError> {
        match (&mut self.stage1, self.stage2.as_mut()) {
            (FirstStage::Wiener(wiener), Some(SecondStage::Stabilise(stab))) => {
                let Some(frame_id) = wiener.peek_next_frame() else {
                    return Ok(());
                };
                let offset_elems = stab.slot_offset_elems(frame_id);
                let emitted =
                    wiener.wiener_next_into(client, &self.fields, stab.frames_buffer(), offset_elems)?;
                debug_assert_eq!(emitted, Some(frame_id));
                stab.mark_resident(frame_id, true);
                Ok(())
            },
            (_, Some(stage2)) => {
                let Some((frame_id, output)) = self.stage1.emit_next(client, &self.fields)? else {
                    return Ok(());
                };
                stage2.push(client, frame_id, &output)
            },
            (_, None) => unreachable!("pump_stage1_to_stage2 requires stage2"),
        }
    }

    /// Whether the final stage can emit a frame during streaming.
    pub(crate) fn can_emit(&self) -> bool {
        match self.stage2.as_ref() {
            Some(stage2) => stage2.can_emit(),
            None => self.stage1.can_emit(),
        }
    }

    /// Total queued frames across Stage 1 and Stage 2.
    pub(crate) fn pending_len(&self) -> usize {
        self.stage1.pending_len() + self.stage2.as_ref().map_or(0, SecondStage::pending_len)
    }

    /// Emits the oldest frame from the final stage.
    pub(crate) fn emit_next(&mut self, client: &GpuClient) -> Result<Option<(u32, GpuBuffer)>, GpuError> {
        match self.stage2.as_mut() {
            Some(stage2) => stage2.emit_next(client, &self.fields),
            None => self.stage1.emit_next(client, &self.fields),
        }
    }

    /// Drops stream state across the field ring and all active stages while keeping allocations.
    pub(crate) fn reset(&mut self) {
        self.fields.reset();
        self.stage1.reset();
        if let Some(stage2) = self.stage2.as_mut() {
            stage2.reset();
        }
    }
}

/// Unified post-denoising pipeline supporting 0, 1, or 2 post-NL4D stages and lockstep delays.
pub(crate) enum PostPipeline {
    /// One or two active post-NL4D stages sharing a `SavedFieldRing`.
    Active(ActivePostPipeline),
    /// Delays unstabilised denoised frames by `+R` or `+2R` for lockstep with a sibling pass.
    Delay(DenoisedDelayRing),
    /// Delays stream frame IDs by `+R` or `+2R` for a `guides_only` pass without GPU frame storage.
    GuidesDelay { queue: VecDeque<u32>, delay_frames: u32 },
}

/// Computes geometry-sized GPU buffer counts for the post-denoising pipeline.
pub(crate) fn post_stage_buffer_sizes(
    params: &Nl4dParams,
    width: u32,
    height: u32,
    guides_only: bool,
    lockstep_post_stages: u8,
    grid: &MotionCtx,
) -> Vec<BufferSize> {
    let own_stages = params.post_stage_count();
    let total_stages = own_stages.max(lockstep_post_stages);
    if guides_only || total_stages == 0 {
        return Vec::new();
    }

    let channel_count = params.channels.count();
    if own_stages == 0 {
        return delay_ring_buffer_sizes(width, height, channel_count);
    }

    let radius = params.temporal_radius;
    let both = params.wiener.is_some() && params.stabilize.is_some();
    let field_ring_frames = if both { 3 * radius + 1 } else { 2 * radius + 1 };
    let (vectors_label, confidence_label) = if params.wiener.is_some() {
        ("post-stage saved vectors", "post-stage saved confidence")
    } else {
        ("stabiliser saved vectors", "stabiliser saved confidence")
    };

    let mut buffers = Vec::new();
    buffers.extend(saved_field_ring_buffer_sizes(
        radius,
        field_ring_frames,
        grid,
        vectors_label,
        confidence_label,
    ));

    if params.wiener.is_some() {
        buffers.extend(wiener_buffer_sizes_for(
            width,
            height,
            channel_count,
            radius,
            grid,
            both,
        ));
    }

    if params.stabilize.is_some() {
        buffers.extend(stabiliser_core_buffer_sizes(
            width,
            height,
            channel_count,
            radius,
            grid,
        ));
    }

    if own_stages == 1 && total_stages == 2 {
        buffers.extend(delay_ring_buffer_sizes(width, height, channel_count));
    }

    buffers
}

/// Allocates the post-denoising pipeline matching `(own_stages, lockstep_post_stages, guides_only)`.
pub(crate) fn build_post_pipeline(
    front: &FrameFront,
    params: &Nl4dParams,
    width: u32,
    height: u32,
    guides_only: bool,
    lockstep_post_stages: u8,
) -> Result<Option<PostPipeline>, GpuError> {
    let own_stages = params.post_stage_count();
    let total_stages = own_stages.max(lockstep_post_stages);
    if total_stages == 0 {
        return Ok(None);
    }

    let radius = params.temporal_radius;
    let delay_frames = u32::from(total_stages) * radius;

    if guides_only {
        let queue = VecDeque::with_capacity(delay_frames as usize + 1);
        return Ok(Some(PostPipeline::GuidesDelay { queue, delay_frames }));
    }

    let client = front.client();
    let channel_count = params.channels.count();
    if own_stages == 0 {
        let delay = DenoisedDelayRing::new(client, width, height, channel_count, delay_frames)?;
        return Ok(Some(PostPipeline::Delay(delay)));
    }

    let motion_ctx = front.grouping_ctx();
    let both = params.wiener.is_some() && params.stabilize.is_some();
    let field_ring_frames = if both { 3 * radius + 1 } else { 2 * radius + 1 };
    let fields = SavedFieldRing::new(client, radius, field_ring_frames, motion_ctx)?;

    let (stage1, stage2) = match (params.wiener, params.stabilize) {
        (Some(wiener_strength), None) => {
            let wiener = WienerStage::new(
                client,
                wiener_strength,
                width,
                height,
                channel_count,
                radius,
                motion_ctx,
            )?;
            let second = if total_stages == 2 {
                let delay = DenoisedDelayRing::new(client, width, height, channel_count, radius)?;
                Some(SecondStage::Delay(delay))
            } else {
                None
            };
            (FirstStage::Wiener(Box::new(wiener)), second)
        },
        (None, Some(stab_strength)) => {
            let stabiliser = StabiliserCore::new(
                client,
                stab_strength,
                params.stabilize_smoothing,
                width,
                height,
                channel_count,
                radius,
                motion_ctx,
            )?;
            let second = if total_stages == 2 {
                let delay = DenoisedDelayRing::new(client, width, height, channel_count, radius)?;
                Some(SecondStage::Delay(delay))
            } else {
                None
            };
            (FirstStage::Stabilise(Box::new(stabiliser)), second)
        },
        (Some(wiener_strength), Some(stab_strength)) => {
            let wiener = WienerStage::new_chained(
                client,
                wiener_strength,
                width,
                height,
                channel_count,
                radius,
                motion_ctx,
            )?;
            let stabiliser = StabiliserCore::new(
                client,
                stab_strength,
                params.stabilize_smoothing,
                width,
                height,
                channel_count,
                radius,
                motion_ctx,
            )?;
            (
                FirstStage::Wiener(Box::new(wiener)),
                Some(SecondStage::Stabilise(Box::new(stabiliser))),
            )
        },
        (None, None) => unreachable!("own_stages > 0 guarantees wiener or stabilize is Some"),
    };

    Ok(Some(PostPipeline::Active(ActivePostPipeline {
        fields,
        stage1,
        stage2,
    })))
}

#[cfg(test)]
impl ActivePostPipeline {
    pub(crate) fn new(fields: SavedFieldRing, stage1: FirstStage, stage2: Option<SecondStage>) -> Self {
        Self {
            fields,
            stage1,
            stage2,
        }
    }
}
