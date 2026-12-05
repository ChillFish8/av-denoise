use anyhow::Context;

use super::NlmDenoiser;
use crate::engine::timing::timed;
use crate::motion::run_pyramid_build;
use crate::nlmeans::prefilter::{PrefilterCtx, PrefilterMode, run_prefilter};

impl NlmDenoiser {
    /// Runs every per-frame stage on the frame just written to ring `slot`, through to the ring
    /// advance.
    ///
    /// The GPU stages run in a device span when the frame is sampled. The stream's first frame
    /// seeds the noise estimate before them.
    pub(super) fn run_post_upload_stages(&mut self, slot: usize) -> Result<(), anyhow::Error> {
        let client = self.client.clone();
        let frame = self.real_pushes as u32;

        self.slot_frames[slot] = frame;
        self.slot_pass_frames[slot] = self.ring_pass_frame(frame);
        self.seed_noise_estimate_if_first_frame()?;

        timed(&client, self, move |front| front.run_reference_stages(slot))?;

        self.advance_ring();
        self.prime_leading_edge_if_first()
    }

    /// The motion pass frame of stream frame `frame` as it enters the ring.
    ///
    /// The stream's first frame takes the first pass frame, and the ring copies that follow it
    /// take the copies the pass added with it.
    fn ring_pass_frame(&self, frame: u32) -> u64 {
        let Some(pass) = self.frame_pass.as_ref() else {
            return u64::from(frame);
        };

        if frame == 0 {
            return 0;
        }

        pass.pass_frame(frame)
    }

    /// Queues the prefilter for `slot`, and its pyramids on a front refining the luma pass's motion.
    fn run_reference_stages(&mut self, slot: usize) -> Result<(), anyhow::Error> {
        if let PrefilterMode::NlmSpatial { .. } = self.params.prefilter {
            self.run_nlm_spatial_pilot(slot as u32)
                .context("nlm spatial pilot dispatch failed")?;
        } else if self.params.prefilter.is_gpu_internal() {
            self.run_prefilter_for_slot(slot)?;
        }

        // A front that reads the luma pass's fields refines them on its own pyramids.
        if self.reads_pass_fields() {
            self.build_pyramids_for_slot(slot as u32)?;
        }

        Ok(())
    }

    fn run_prefilter_for_slot(&self, slot: usize) -> Result<(), anyhow::Error> {
        let reference_buf = self
            .reference_buf
            .as_ref()
            .expect("reference buffer must exist for GPU prefilter");

        let prefilter_ctx = PrefilterCtx {
            width: self.width,
            height: self.height,
            channels: self.params.channels.count(),
            frame_count: self.params.total_frames(),
            frame: slot as u32,
            input_buf: &self.input_buf,
            reference_buf,
        };

        run_prefilter(self.params.prefilter, &self.client, &prefilter_ctx)
            .context("prefilter dispatch failed")
    }

    /// Builds the refine pyramids for `slot` on the input ring and, when present, the reference ring.
    pub(super) fn build_pyramids_for_slot(&self, slot: u32) -> Result<(), anyhow::Error> {
        let refine_ctx = self.mapped_refine_ctx();
        let motion_ctx = &refine_ctx;

        let channels = self.params.channels.count();
        let frame_count = self.params.total_frames();

        if let Some(input_pyramid) = self.pyramid_input.as_ref() {
            run_pyramid_build(
                &self.client,
                motion_ctx,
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
                motion_ctx,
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
