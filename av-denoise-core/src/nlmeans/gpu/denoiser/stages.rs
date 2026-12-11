use anyhow::Context;

use super::GpuNlmDenoiser;
use crate::engine::gpu_timing::gpu_timed;
use crate::motion::gpu::pyramid::run_pyramid_build;
use crate::nlmeans::gpu::bilateral::run_bilateral;
use crate::nlmeans::prefilter::PrefilterMode;

impl GpuNlmDenoiser {
    /// Runs every per-frame stage on the frame just written to ring `slot`, through to the ring
    /// advance.
    pub(super) fn run_post_upload_stages(&mut self, slot: usize) -> Result<(), anyhow::Error> {
        let client = self.client.clone();
        let frame = self.real_pushes as u32;

        self.slot_frames[slot] = frame;
        self.slot_pass_frames[slot] = self.ring_pass_frame(frame);
        self.seed_noise_estimate_if_first_frame()?;

        gpu_timed(&client, self, move |front| front.run_reference_stages(slot))?;

        self.advance_ring();
        self.prime_leading_edge_if_first()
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

    /// Queues the prefilter for `slot`, and its pyramids on a front refining the luma pass's
    /// motion.
    fn run_reference_stages(&mut self, slot: usize) -> Result<(), anyhow::Error> {
        if let PrefilterMode::NlmSpatial { .. } = self.params.prefilter {
            self.run_nlm_spatial_pilot(slot as u32)
                .context("nlm spatial pilot dispatch failed")?;
        } else if self.params.prefilter.is_gpu_internal() {
            self.run_prefilter_for_slot(slot)?;
        }

        if self.reads_pass_fields() {
            self.build_pyramids_for_slot(slot as u32)?;
        }

        Ok(())
    }

    fn run_prefilter_for_slot(&self, slot: usize) -> Result<(), anyhow::Error> {
        let PrefilterMode::Bilateral { sigma_s, sigma_r } = self.params.prefilter else {
            return Ok(());
        };

        let reference_buf = self
            .reference_buf
            .as_ref()
            .expect("reference buffer must exist for GPU prefilter");
        let geometry = self.geometry();

        run_bilateral(
            &self.client,
            geometry,
            &self.input_buf,
            reference_buf,
            slot as u32,
            sigma_s,
            sigma_r,
        )
        .context("bilateral prefilter dispatch failed")
    }

    /// Builds the refine pyramids for `slot` on the input ring and, when present, the reference
    /// ring.
    pub(super) fn build_pyramids_for_slot(&self, slot: u32) -> Result<(), anyhow::Error> {
        let refine_ctx = self.mapped_refine_ctx();
        let channels = self.params.channels.count();
        let frame_count = self.params.total_frames();

        if let Some(input_pyramid) = self.pyramid_input.as_ref() {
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
            .context("input pyramid build dispatch failed")?;
        }

        if let (Some(reference_pyramid), Some(reference_buf)) =
            (self.pyramid_reference.as_ref(), self.reference_buf.as_ref())
        {
            run_pyramid_build(
                &self.client,
                &refine_ctx,
                self.width,
                self.height,
                frame_count,
                slot,
                reference_buf,
                reference_pyramid,
                channels,
            )
            .context("reference pyramid build dispatch failed")?;
        }

        Ok(())
    }
}
