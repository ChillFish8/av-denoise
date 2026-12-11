use anyhow::Context;

use super::GpuNlmDenoiser;
use crate::engine::gpu_timing::gpu_timed;
use crate::gpu::{GpuBuffer, GpuError, WORD_BYTES};
use crate::nlmeans::gpu::cast::cast_slot_f16;
use crate::nlmeans::prefilter::PrefilterMode;

impl GpuNlmDenoiser {
    pub(super) fn advance_ring(&mut self) {
        let total_frames = self.params.total_frames() as usize;
        self.ring_head += 1;
        if self.frames_loaded < total_frames {
            self.frames_loaded += 1;
        }

        self.real_pushes += 1;
    }

    /// Copies frame `src_slot` of `src` into `slot` of `dst` on the GPU.
    pub(super) fn copy_frame_into_slot(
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
    pub(in crate::nlmeans) fn mirror_search_slot(&self, slot: usize) -> Result<(), GpuError> {
        let Some(search_buf) = self.search_buf.as_ref() else {
            return Ok(());
        };

        let channels = self.params.channels.count();
        let frame_len = self.width * self.height * channels;
        let offset = slot as u32 * frame_len;

        cast_slot_f16(&self.client, &self.input_buf, search_buf, offset, frame_len)
    }

    /// Copies the first pushed frame into the leading ring slots so the window starts balanced.
    pub(super) fn prime_leading_edge_if_first(&mut self) -> Result<(), anyhow::Error> {
        if self.shifted_edges {
            return Ok(());
        }

        let temporal_radius = self.params.temporal_radius as usize;
        if temporal_radius == 0 || self.frames_loaded != 1 {
            return Ok(());
        }

        for _ in 0..temporal_radius {
            self.duplicate_last_frame()?;
            self.frames_loaded += 1;
        }

        Ok(())
    }

    /// Copies the last pushed frame into the next ring slot and refreshes that slot's state.
    pub(in crate::nlmeans) fn duplicate_last_frame(&mut self) -> Result<(), anyhow::Error> {
        let total_frames = self.params.total_frames() as usize;
        let last_slot = (self.ring_head - 1) % total_frames;
        let next_slot = self.ring_head % total_frames;
        let client = self.client.clone();

        gpu_timed(&client, self, move |front| {
            front.copy_last_frame(last_slot, next_slot)
        })?;

        gpu_timed(&client, self, move |front| {
            front.refresh_duplicated_slot(next_slot)
        })?;

        self.slot_frames[next_slot] = self.slot_frames[last_slot];

        let last_pass_frame = self.slot_pass_frames[last_slot];
        let copy_step = u64::from(!self.shifted_edges);
        self.slot_pass_frames[next_slot] = last_pass_frame + copy_step;
        self.ring_head += 1;

        Ok(())
    }

    /// Copies ring slot `last_slot` into `next_slot` on the input, search and reference rings.
    fn copy_last_frame(&self, last_slot: usize, next_slot: usize) -> Result<(), GpuError> {
        self.copy_frame_into_slot(&self.input_buf, next_slot, &self.input_buf, last_slot)?;
        self.mirror_search_slot(next_slot)?;

        if !matches!(self.params.prefilter, PrefilterMode::NlmSpatial { .. })
            && let Some(reference_buf) = self.reference_buf.as_ref()
        {
            self.copy_frame_into_slot(reference_buf, next_slot, reference_buf, last_slot)?;
        }

        Ok(())
    }

    /// Refreshes every per-slot buffer of the duplicated `slot`.
    fn refresh_duplicated_slot(&self, slot: usize) -> Result<(), anyhow::Error> {
        if let PrefilterMode::NlmSpatial { .. } = self.params.prefilter {
            self.run_nlm_spatial_pilot(slot as u32)
                .context("nlm spatial pilot dispatch failed")?;
        }

        if self.reads_pass_fields() {
            self.build_pyramids_for_slot(slot as u32)?;
        }

        Ok(())
    }

    /// The physical slot holding the oldest frame in the window.
    pub(super) fn ring_start(&self) -> u32 {
        let total_frames = self.params.total_frames() as usize;
        (self.ring_head % total_frames) as u32
    }

    /// The physical `input_buf` slot of a logical frame index within the window.
    pub(in crate::nlmeans) fn phys_frame(&self, logical: i32) -> u32 {
        let total_frames = self.params.total_frames() as i32;
        let wrapped = logical.rem_euclid(total_frames);
        let start = self.ring_start() as i32;
        ((start + wrapped).rem_euclid(total_frames)) as u32
    }
}
