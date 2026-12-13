use anyhow::Context;

use crate::front::{FrameFront, RingHooks};
use crate::gpu::{GpuBuffer, GpuError};
use crate::motion::pyramid::run_pyramid_build;
use crate::nlmeans::bilateral::run_bilateral;
use crate::nlmeans::params::NlmParams;
use crate::nlmeans::prefilter::PrefilterMode;
use crate::nlmeans::window::{WindowLaunch, WindowRadii, WindowWriteMode};
use crate::nlmeans::{AccumBuffers, NlmGeometry};
use crate::noise::DERIVED_PILOT_H2_INV_NORM;
use crate::tune::sites::{WindowPass, WindowSite};

/// NLM-specific per-slot hooks for prefiltering and reference pyramids.
pub(super) struct NlmRingHooks<'a> {
    pub params: &'a NlmParams,
    pub reference_buf: Option<&'a GpuBuffer>,
    pub accum: &'a GpuBuffer,
    pub weight_sum: &'a GpuBuffer,
    pub max_weight: &'a GpuBuffer,
    pub pyramid_reference: Option<&'a GpuBuffer>,
}

impl NlmRingHooks<'_> {
    fn geometry(&self, front: &FrameFront) -> NlmGeometry {
        NlmGeometry {
            width: front.width,
            height: front.height,
            channels: self.params.channels.count(),
        }
    }

    fn run_prefilter_for_slot(&self, front: &FrameFront, slot: usize) -> Result<(), anyhow::Error> {
        let PrefilterMode::Bilateral { sigma_s, sigma_r } = self.params.prefilter else {
            return Ok(());
        };

        let reference_buf = self
            .reference_buf
            .expect("reference buffer must exist for GPU prefilter");
        let geometry = self.geometry(front);

        run_bilateral(
            &front.client,
            geometry,
            &front.input_buf,
            reference_buf,
            slot as u32,
            sigma_s,
            sigma_r,
        )
        .context("bilateral prefilter dispatch failed")
    }

    /// Denoises a pushed frame with the fused windowed spatial kernel into its reference-ring slot.
    fn run_nlm_spatial_pilot(&self, front: &FrameFront, slot: u32) -> Result<(), anyhow::Error> {
        let offsets = front.pilot_offsets_buffer();
        let pass = WindowPass::Single {
            offsets: offsets.clone(),
        };
        let outputs = AccumBuffers {
            accum: self.accum.clone(),
            weight_sum: self.weight_sum.clone(),
            max_weight: self.max_weight.clone(),
        };
        let noise = front.derived_buffer();
        let geometry = self.geometry(front);
        let radii = WindowRadii {
            patch_radius: self.params.patch_radius,
            search_radius: self.params.search_radius,
        };
        let site = WindowSite::new(
            front.client.clone(),
            pass,
            front.input_buf.clone(),
            None,
            outputs,
            slot,
            noise.clone(),
            DERIVED_PILOT_H2_INV_NORM,
            geometry,
            radii,
        )?
        .with_write_mode(WindowWriteMode::Overwrite);
        let reference_ring = self
            .reference_buf
            .expect("reference buffer must exist for the nlm spatial pilot");
        let wref = self.params.self_weight;

        front.kernels.run_with(&site, |candidate| {
            let launch = WindowLaunch {
                candidate,
                geometry,
                radii,
                input: &front.input_buf,
                reference: None,
                noise: &noise,
                frame_t: slot,
                h2_field: DERIVED_PILOT_H2_INV_NORM,
            };
            launch.single_finish(&front.client, &offsets, reference_ring, slot, wref)
        })
    }

    fn build_reference_pyramid_for_slot(&self, front: &FrameFront, slot: u32) -> Result<(), anyhow::Error> {
        let (Some(reference_pyramid), Some(reference_buf)) = (self.pyramid_reference, self.reference_buf)
        else {
            return Ok(());
        };

        let refine_ctx = front.mapped_refine_ctx();
        let channels = self.params.channels.count();
        let frame_count = self.params.total_frames();

        run_pyramid_build(
            &front.client,
            &refine_ctx,
            front.width,
            front.height,
            frame_count,
            slot,
            reference_buf,
            reference_pyramid,
            channels,
        )
        .context("reference pyramid build dispatch failed")
    }
}

impl RingHooks for NlmRingHooks<'_> {
    fn before_slot_stage(&mut self, front: &mut FrameFront) -> Result<(), anyhow::Error> {
        let runs_pilot = matches!(self.params.prefilter, PrefilterMode::NlmSpatial { .. });
        if runs_pilot {
            front.seed_noise_estimate_if_first_frame()?;
        }

        Ok(())
    }

    fn run_slot_stage(&mut self, front: &FrameFront, slot: usize) -> Result<(), anyhow::Error> {
        if let PrefilterMode::NlmSpatial { .. } = self.params.prefilter {
            self.run_nlm_spatial_pilot(front, slot as u32)
                .context("nlm spatial pilot dispatch failed")?;
        } else if self.params.prefilter.is_gpu_internal() {
            self.run_prefilter_for_slot(front, slot)?;
        }

        Ok(())
    }

    fn after_input_pyramid(&mut self, front: &FrameFront, slot: usize) -> Result<(), anyhow::Error> {
        self.build_reference_pyramid_for_slot(front, slot as u32)
    }

    fn copy_duplicated_slot(
        &mut self,
        front: &FrameFront,
        last_slot: usize,
        next_slot: usize,
    ) -> Result<(), GpuError> {
        if !matches!(self.params.prefilter, PrefilterMode::NlmSpatial { .. })
            && let Some(reference_buf) = self.reference_buf
        {
            front.copy_frame_into_slot(reference_buf, next_slot, reference_buf, last_slot)?;
        }

        Ok(())
    }

    fn refresh_duplicated_slot(&mut self, front: &FrameFront, slot: usize) -> Result<(), anyhow::Error> {
        if let PrefilterMode::NlmSpatial { .. } = self.params.prefilter {
            self.run_nlm_spatial_pilot(front, slot as u32)
                .context("nlm spatial pilot dispatch failed")?;
        }

        Ok(())
    }
}
