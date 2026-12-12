use anyhow::Context;

use super::FrameFront;
use crate::engine::timing::timed;
use crate::gpu::{GpuBuffer, GpuError, WORD_BYTES};
use crate::motion::pyramid::run_pyramid_build;
use crate::nlmeans::cast::cast_slot_f16;

/// Per-slot callbacks for a denoiser that maintains extra per-frame rings alongside [FrameFront].
pub(crate) trait RingHooks {
    fn before_slot_stage(&mut self, front: &mut FrameFront) -> Result<(), anyhow::Error>;
    fn run_slot_stage(&mut self, front: &FrameFront, slot: usize) -> Result<(), anyhow::Error>;
    fn after_input_pyramid(&mut self, front: &FrameFront, slot: usize) -> Result<(), anyhow::Error>;
    fn copy_duplicated_slot(
        &mut self,
        front: &FrameFront,
        last_slot: usize,
        next_slot: usize,
    ) -> Result<(), GpuError>;
    fn refresh_duplicated_slot(&mut self, front: &FrameFront, slot: usize) -> Result<(), anyhow::Error>;
}

/// No-op hooks for front-ends that maintain no extra per-frame rings beyond [FrameFront].
pub(super) struct NoopRingHooks;

impl RingHooks for NoopRingHooks {
    fn before_slot_stage(&mut self, _front: &mut FrameFront) -> Result<(), anyhow::Error> {
        Ok(())
    }

    fn run_slot_stage(&mut self, _front: &FrameFront, _slot: usize) -> Result<(), anyhow::Error> {
        Ok(())
    }

    fn after_input_pyramid(&mut self, _front: &FrameFront, _slot: usize) -> Result<(), anyhow::Error> {
        Ok(())
    }

    fn copy_duplicated_slot(
        &mut self,
        _front: &FrameFront,
        _last_slot: usize,
        _next_slot: usize,
    ) -> Result<(), GpuError> {
        Ok(())
    }

    fn refresh_duplicated_slot(&mut self, _front: &FrameFront, _slot: usize) -> Result<(), anyhow::Error> {
        Ok(())
    }
}

impl FrameFront {
    pub(super) fn advance_ring(&mut self) {
        let total_frames = self.params.total_frames() as usize;
        self.ring_head += 1;
        if self.frames_loaded < total_frames {
            self.frames_loaded += 1;
        }

        self.real_pushes += 1;
    }

    /// Runs every per-frame stage on the frame just written to ring `slot`, through to the ring
    /// advance.
    pub(super) fn run_post_upload_stages(
        &mut self,
        slot: usize,
        hooks: &mut impl RingHooks,
    ) -> Result<(), anyhow::Error> {
        let client = self.client.clone();
        let frame = self.real_pushes as u32;

        self.slot_frames[slot] = frame;
        self.slot_pass_frames[slot] = self.ring_pass_frame(frame);
        hooks.before_slot_stage(self)?;

        timed(&client, self, |front| {
            hooks.run_slot_stage(front, slot)?;
            if front.reads_pass_fields() {
                front.build_input_pyramid_for_slot(slot as u32)?;
                hooks.after_input_pyramid(front, slot)?;
            }

            Ok::<(), anyhow::Error>(())
        })?;

        self.advance_ring();
        self.prime_leading_edge_if_first(hooks)
    }

    /// The motion pass frame of stream frame `frame` as it enters the ring.
    fn ring_pass_frame(&self, frame: u32) -> u64 {
        let Some(pass) = self.frame_pass.as_ref() else {
            return u64::from(frame);
        };

        if frame == 0 {
            return 0;
        }

        pass.pass_frame(frame)
    }

    /// Builds the refine pyramid for `slot` on the input ring.
    pub(super) fn build_input_pyramid_for_slot(&self, slot: u32) -> Result<(), anyhow::Error> {
        let Some(input_pyramid) = self.pyramid_input.as_ref() else {
            return Ok(());
        };

        let refine_ctx = self.mapped_refine_ctx();
        let channels = self.params.channels.count();
        let frame_count = self.params.total_frames();

        run_pyramid_build(
            &self.client,
            &refine_ctx,
            self.width,
            self.height,
            frame_count,
            slot,
            &self.input_buf,
            input_pyramid,
            channels,
        )
        .context("input pyramid build dispatch failed")
    }

    /// Copies frame `src_slot` of `src` into `slot` of `dst` on the GPU.
    pub(crate) fn copy_frame_into_slot(
        &self,
        dst: &GpuBuffer,
        slot: usize,
        src: &GpuBuffer,
        src_slot: usize,
    ) -> Result<(), GpuError> {
        let channels = u64::from(self.params.channels.count());
        let pixels = u64::from(self.width) * u64::from(self.height);
        let frame_bytes = pixels * channels * WORD_BYTES;
        let src_offset = src_slot as u64 * frame_bytes;
        let dst_offset = slot as u64 * frame_bytes;
        let source_range = src.range(src_offset, frame_bytes);
        let target_range = dst.range(dst_offset, frame_bytes);

        self.client.copy_range(source_range, target_range)
    }

    /// Allocates the f16 search ring, a slot-for-slot f16 copy of the input ring.
    pub(crate) fn enable_search_ring(&mut self) -> Result<(), GpuError> {
        debug_assert_eq!(
            self.frames_loaded, 0,
            "the search ring must be enabled before the first push"
        );

        let total_frames = u64::from(self.params.total_frames());
        let channels = u64::from(self.params.channels.count());
        let frame_len = u64::from(self.width) * u64::from(self.height) * channels;
        let half_bytes = size_of::<half::f16>() as u64;
        let bytes = frame_len * total_frames * half_bytes;
        let search_buf = self.client.alloc(bytes)?;
        self.search_buf = Some(search_buf);

        Ok(())
    }

    /// Copies input slot `slot` into the search ring as f16, when the search ring exists.
    pub(super) fn mirror_search_slot(&self, slot: usize) -> Result<(), GpuError> {
        let Some(search_buf) = self.search_buf.as_ref() else {
            return Ok(());
        };

        let channels = self.params.channels.count();
        let frame_len = self.width * self.height * channels;
        let offset = slot as u32 * frame_len;

        cast_slot_f16(&self.client, &self.input_buf, search_buf, offset, frame_len)
    }

    /// Copies the first pushed frame into the leading ring slots so the window starts balanced.
    fn prime_leading_edge_if_first(&mut self, hooks: &mut impl RingHooks) -> Result<(), anyhow::Error> {
        if self.shifted_edges {
            return Ok(());
        }

        let temporal_radius = self.params.temporal_radius as usize;
        if temporal_radius == 0 || self.frames_loaded != 1 {
            return Ok(());
        }

        for _ in 0..temporal_radius {
            self.duplicate_last_frame_with(hooks)?;
            self.frames_loaded += 1;
        }

        Ok(())
    }

    /// Copies the last pushed frame into the next ring slot and refreshes that slot's state.
    pub(crate) fn duplicate_last_frame_with(
        &mut self,
        hooks: &mut impl RingHooks,
    ) -> Result<(), anyhow::Error> {
        let total_frames = self.params.total_frames() as usize;
        let last_slot = (self.ring_head - 1) % total_frames;
        let next_slot = self.ring_head % total_frames;
        let client = self.client.clone();

        timed(&client, self, |front| {
            front.copy_frame_into_slot(&front.input_buf, next_slot, &front.input_buf, last_slot)?;
            front.mirror_search_slot(next_slot)?;
            hooks.copy_duplicated_slot(front, last_slot, next_slot)
        })?;

        timed(&client, self, |front| {
            hooks.refresh_duplicated_slot(front, next_slot)?;
            if front.reads_pass_fields() {
                front.build_input_pyramid_for_slot(next_slot as u32)?;
                hooks.after_input_pyramid(front, next_slot)?;
            }

            Ok::<(), anyhow::Error>(())
        })?;

        self.slot_frames[next_slot] = self.slot_frames[last_slot];

        let last_pass_frame = self.slot_pass_frames[last_slot];
        let copy_step = u64::from(!self.shifted_edges);
        self.slot_pass_frames[next_slot] = last_pass_frame + copy_step;
        self.ring_head += 1;

        Ok(())
    }

    /// The physical slot holding the oldest frame in the window.
    pub(super) fn ring_start(&self) -> u32 {
        let total_frames = self.params.total_frames() as usize;
        (self.ring_head % total_frames) as u32
    }

    /// The physical `input_buf` slot of a logical frame index within the window.
    pub(crate) fn phys_frame(&self, logical: i32) -> u32 {
        let total_frames = self.params.total_frames() as i32;
        let wrapped = logical.rem_euclid(total_frames);
        let start = self.ring_start() as i32;
        ((start + wrapped).rem_euclid(total_frames)) as u32
    }

    /// Each neighbour's physical slot for a pass centred on `center_t`, in logical order skipping
    /// the centre.
    pub(crate) fn window_neighbour_slots(&self, center_t: u32) -> Vec<u32> {
        let frame_count = self.params.total_frames();
        let mut slots = Vec::with_capacity((frame_count - 1) as usize);

        for logical in 0..frame_count {
            if logical == center_t {
                continue;
            }

            let slot = self.ring_slot(logical);
            slots.push(slot);
        }

        slots
    }
}
