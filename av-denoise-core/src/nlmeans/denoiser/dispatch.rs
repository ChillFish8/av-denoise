use super::NlmDenoiser;
use crate::engine::timing::timed;
use crate::gpu::{GpuBuffer, WORD_BYTES};
use crate::motion::{confidence_byte_offset, neighbour_idx_for_k};
use crate::nlmeans::distance::{run_distance, run_distance_pair};
use crate::nlmeans::pixel::run_finish;
use crate::nlmeans::separable::{
    run_horizontal_sum,
    run_horizontal_sum_pair,
    run_vertical_weight,
    run_vweight_pair_accumulate,
};
use crate::nlmeans::window::{WindowLaunch, WindowRadii, WindowWriteMode};
use crate::nlmeans::zero::zero_accumulators;
use crate::nlmeans::{AccumBuffers, ConfidenceViews, NlmGeometry};
use crate::noise::{DERIVED_H2_INV_NORM, DERIVED_PILOT_H2_INV_NORM, spatial_offset_index};
use crate::tune::sites::{AccumulateSite, ConfidenceBinding, WindowPass, WindowSite};

/// The NLM pilot's `h2_inv_norm`, the main pass's strength scaled by `strength_scale`.
pub(in crate::nlmeans) fn pilot_h2_inv_norm(h2_inv_norm: f32, strength_scale: f32) -> f32 {
    h2_inv_norm / (strength_scale * strength_scale)
}

impl NlmDenoiser {
    pub(super) fn geometry(&self) -> NlmGeometry {
        NlmGeometry {
            width: self.width,
            height: self.height,
            channels: self.params.channels.count(),
        }
    }

    fn accum_buffers(&self) -> AccumBuffers {
        AccumBuffers {
            accum: self.accum.clone(),
            weight_sum: self.weight_sum.clone(),
            max_weight: self.max_weight.clone(),
        }
    }

    /// The input ring the temporal kernels read, which is the compensated one under motion
    /// compensation.
    fn temporal_input(&self) -> GpuBuffer {
        let compensated = self.compensated_input_buf.as_ref();
        compensated.unwrap_or(&self.input_buf).clone()
    }

    /// The reference ring the frame-against-itself kernels read, when the pipeline has one.
    fn plain_reference(&self) -> Option<GpuBuffer> {
        if !self.use_reference {
            return None;
        }

        let reference = self
            .reference_buf
            .as_ref()
            .expect("reference buffer must exist when use_reference is set");
        Some(reference.clone())
    }

    /// The reference ring the temporal kernels read, which is the compensated one under motion
    /// compensation.
    fn temporal_reference(&self) -> Option<GpuBuffer> {
        if !self.use_reference {
            return None;
        }

        let compensated = self.compensated_reference_buf.as_ref();
        let reference = compensated.or(self.reference_buf.as_ref());
        let reference = reference.expect("reference buffer must exist when use_reference is set");
        Some(reference.clone())
    }

    /// Whether the temporal kernels weigh each neighbour by the motion pass's confidence.
    pub(in crate::nlmeans) fn weighs_confidence(&self) -> bool {
        let enabled = self.params.hq.is_some_and(|hq| hq.temporal_confidence);

        enabled && self.mc_ctx.is_some()
    }

    /// Builds the confidence binding for the temporal pair at nonzero offset `q_k`.
    fn confidence_binding(&self, q_k: i32) -> Option<ConfidenceBinding> {
        let weighs = self.weighs_confidence();
        let fields = self.window_fields.as_ref().filter(|_| weighs)?;
        let geometry = self.mc_ctx.as_ref()?;

        let confidence_buf = &fields.confidence;
        let radius = self.params.temporal_radius;
        let forward_idx = neighbour_idx_for_k(radius, q_k);
        let backward_idx = neighbour_idx_for_k(radius, -q_k);
        let forward_offset = confidence_byte_offset(geometry, forward_idx);
        let backward_offset = confidence_byte_offset(geometry, backward_idx);
        let bytes = u64::from(geometry.blocks_x) * u64::from(geometry.blocks_y) * WORD_BYTES;

        Some(ConfidenceBinding {
            forward: confidence_buf.clone(),
            forward_offset,
            backward: confidence_buf.clone(),
            backward_offset,
            bytes,
            step: geometry.step,
            blocks_x: geometry.blocks_x,
            blocks_y: geometry.blocks_y,
        })
    }

    /// Builds borrowed confidence views for a separable temporal pair at nonzero offset `q_k`.
    fn confidence_views(&self, q_k: i32) -> Option<ConfidenceViews<'_>> {
        let weighs = self.weighs_confidence();
        let fields = self.window_fields.as_ref().filter(|_| weighs)?;
        let geometry = self.mc_ctx.as_ref()?;

        let confidence_buf = &fields.confidence;
        let radius = self.params.temporal_radius;
        let forward_idx = neighbour_idx_for_k(radius, q_k);
        let backward_idx = neighbour_idx_for_k(radius, -q_k);
        let forward_offset = confidence_byte_offset(geometry, forward_idx);
        let backward_offset = confidence_byte_offset(geometry, backward_idx);
        let bytes = u64::from(geometry.blocks_x) * u64::from(geometry.blocks_y) * WORD_BYTES;

        Some(ConfidenceViews {
            forward: confidence_buf.range(forward_offset, bytes),
            backward: confidence_buf.range(backward_offset, bytes),
            step: geometry.step,
            blocks_x: geometry.blocks_x,
            blocks_y: geometry.blocks_y,
        })
    }

    /// Builds a windowed launch site over `input` that writes into the frame accumulators.
    fn window_site(
        &self,
        pass: WindowPass,
        input: GpuBuffer,
        reference: Option<GpuBuffer>,
        frame_t: u32,
        h2_field: u32,
        write_mode: WindowWriteMode,
    ) -> Result<WindowSite, anyhow::Error> {
        let outputs = self.accum_buffers();
        let noise = self.derived_buffer();
        let geometry = self.geometry();
        let radii = WindowRadii {
            patch_radius: self.params.patch_radius,
            search_radius: self.params.search_radius,
        };
        let site = WindowSite::new(
            self.client.clone(),
            pass,
            input,
            reference,
            outputs,
            frame_t,
            noise,
            h2_field,
            geometry,
            radii,
        )?
        .with_write_mode(write_mode);

        Ok(site)
    }

    /// The windowed fused step for a temporal neighbour.
    fn dispatch_fused_window_iter(
        &self,
        center_t: u32,
        q_k: i32,
        write_mode: WindowWriteMode,
    ) -> Result<(), anyhow::Error> {
        let frame_t = self.phys_frame(center_t as i32);
        let frame_fwd = self.phys_frame(center_t as i32 + q_k);
        let frame_bwd = self.phys_frame(center_t as i32 - q_k);
        let confidence = self.confidence_binding(q_k);
        let pass = WindowPass::Pair {
            frame_fwd,
            frame_bwd,
            confidence,
        };
        let input = self.temporal_input();
        let reference = self.temporal_reference();
        let site = self.window_site(pass, input, reference, frame_t, DERIVED_H2_INV_NORM, write_mode)?;

        self.kernels.run(&site)
    }

    /// The windowed fused step for the frame against itself.
    fn dispatch_fused_single_window_iter(
        &self,
        center_t: u32,
        write_mode: WindowWriteMode,
    ) -> Result<(), anyhow::Error> {
        let frame_t = self.phys_frame(center_t as i32);
        let pass = WindowPass::Single {
            offsets: self.spatial_offsets_buffer(),
        };
        let input = self.input_buf.clone();
        let reference = self.plain_reference();
        let site = self.window_site(pass, input, reference, frame_t, DERIVED_H2_INV_NORM, write_mode)?;

        self.kernels.run(&site)
    }

    /// The separable step for a temporal neighbour.
    fn dispatch_separable_iter(
        &self,
        center_t: u32,
        q_x: i32,
        q_y: i32,
        q_k: i32,
    ) -> Result<(), anyhow::Error> {
        let geometry = self.geometry();
        let patch_radius = self.params.patch_radius;
        let frame_t = self.phys_frame(center_t as i32);
        let frame_fwd = self.phys_frame(center_t as i32 + q_k);
        let frame_bwd = self.phys_frame(center_t as i32 - q_k);
        let temporal_input = self.temporal_input();
        let frames = if self.use_reference {
            self.temporal_reference()
                .expect("reference ring must exist when this kernel runs")
        } else {
            temporal_input.clone()
        };

        run_distance_pair(
            &self.client,
            geometry,
            &frames,
            &self.raw_fwd,
            &self.raw_bwd,
            frame_t,
            frame_fwd,
            frame_bwd,
            (q_x, q_y),
        )?;

        run_horizontal_sum_pair(
            &self.client,
            geometry,
            patch_radius,
            &self.raw_fwd,
            &self.raw_bwd,
            &self.tmp_hsum,
            &self.tmp_hsum_bwd,
        )?;

        let accum = self.accum_buffers();
        let confidence = self.confidence_views(q_k);
        let noise = self.derived_buffer();

        run_vweight_pair_accumulate(
            &self.client,
            geometry,
            patch_radius,
            &self.tmp_hsum,
            &self.tmp_hsum_bwd,
            &temporal_input,
            &accum,
            confidence,
            &noise,
            (frame_fwd, frame_bwd),
            (q_x, q_y),
        )?;

        Ok(())
    }

    /// The separable step for the frame against itself.
    fn dispatch_separable_iter_k0(&self, center_t: u32, q_x: i32, q_y: i32) -> Result<(), anyhow::Error> {
        let geometry = self.geometry();
        let patch_radius = self.params.patch_radius;
        let frame_t = self.phys_frame(center_t as i32);
        let frames = if self.use_reference {
            self.plain_reference()
                .expect("reference ring must exist when this kernel runs")
        } else {
            self.input_buf.clone()
        };

        run_distance(
            &self.client,
            geometry,
            &frames,
            &self.raw_fwd,
            frame_t,
            (q_x, q_y),
        )?;

        run_horizontal_sum(
            &self.client,
            geometry,
            patch_radius,
            &self.raw_fwd,
            &self.tmp_hsum,
        )?;

        let noise = self.derived_buffer();
        let offsets = self.spatial_offsets_buffer();
        let offset_index = spatial_offset_index(self.params.search_radius, q_x, q_y);

        run_vertical_weight(
            &self.client,
            geometry,
            patch_radius,
            &self.tmp_hsum,
            &self.weight_buf,
            &noise,
            &offsets,
            offset_index,
        )?;

        let outputs = self.accum_buffers();
        let site = AccumulateSite {
            client: self.client.clone(),
            input: self.input_buf.clone(),
            weights: self.weight_buf.clone(),
            outputs,
            frame: frame_t,
            q_x,
            q_y,
            geometry,
        };

        self.kernels.run(&site)
    }

    fn zero_accumulators(&self) -> Result<(), anyhow::Error> {
        let accum = self.accum_buffers();
        zero_accumulators(&self.client, &accum)?;

        Ok(())
    }

    /// Launches `nlm_finish` into a destination the caller picks.
    fn run_finish_to(
        &self,
        center_frame: u32,
        output_frame: u32,
        output: &GpuBuffer,
    ) -> Result<(), anyhow::Error> {
        let geometry = self.geometry();
        let accum = self.accum_buffers();
        run_finish(
            &self.client,
            geometry,
            &self.input_buf,
            output,
            &accum,
            center_frame,
            output_frame,
            self.params.self_weight,
        )?;

        Ok(())
    }

    fn run_finish_slot(&self, center_t: u32, output_slot: usize) -> Result<(), anyhow::Error> {
        let center_frame = self.phys_frame(center_t as i32);
        let output = &self.outputs[output_slot];

        self.run_finish_to(center_frame, 0, output)
    }

    /// Denoises a pushed frame with the fused windowed spatial kernel into its reference-ring slot.
    pub(super) fn run_nlm_spatial_pilot(&self, slot: u32) -> Result<(), anyhow::Error> {
        let offsets = self.pilot_offsets_buffer();
        let pass = WindowPass::Single {
            offsets: offsets.clone(),
        };
        let input = self.input_buf.clone();
        let site = self.window_site(
            pass,
            input,
            None,
            slot,
            DERIVED_PILOT_H2_INV_NORM,
            WindowWriteMode::Overwrite,
        )?;
        let reference_ring = self
            .reference_buf
            .as_ref()
            .expect("reference buffer must exist for the nlm spatial pilot");
        let geometry = self.geometry();
        let radii = WindowRadii {
            patch_radius: self.params.patch_radius,
            search_radius: self.params.search_radius,
        };
        let noise = self.derived_buffer();
        let wref = self.params.self_weight;

        self.kernels.run_with(&site, |candidate| {
            let launch = WindowLaunch {
                candidate,
                geometry,
                radii,
                input: &self.input_buf,
                reference: None,
                noise: &noise,
                frame_t: slot,
                h2_field: DERIVED_PILOT_H2_INV_NORM,
            };
            launch.single_finish(&self.client, &offsets, reference_ring, slot, wref)
        })
    }

    /// Queues every denoise kernel for the current window, in device spans when sampled.
    pub(super) fn run_denoise_kernels(&mut self, output_slot: usize) -> Result<(), anyhow::Error> {
        let center_t = self.params.temporal_radius;
        let client = self.client.clone();

        if self.mc_ctx.is_some() {
            let neighbour_slots = self.window_neighbour_slots(center_t);
            self.update_neighbour_slots(&neighbour_slots)?;
        }

        if self.noise.is_measured() {
            self.update_noise_estimate(center_t)?;
        }

        if self.guides_only {
            return self.gather_window_fields(center_t);
        }

        self.run_motion_compensation(center_t)?;

        if self.use_separable {
            return self.run_separable_kernels(output_slot);
        }

        timed(&client, self, move |front| {
            front.run_windowed_kernels(output_slot)
        })
    }

    /// Queues the windowed path, which makes one launch per temporal offset.
    pub(in crate::nlmeans) fn run_windowed_kernels(&self, output_slot: usize) -> Result<(), anyhow::Error> {
        let temporal_radius = self.params.temporal_radius;
        let center_t = temporal_radius;
        let mut write_mode = WindowWriteMode::Overwrite;

        let k_start = -(temporal_radius as i32);
        for q_k in k_start..0 {
            self.dispatch_fused_window_iter(center_t, q_k, write_mode)?;
            write_mode = WindowWriteMode::Accumulate;
        }

        self.dispatch_fused_single_window_iter(center_t, write_mode)?;
        self.run_finish_slot(center_t, output_slot)
    }

    /// Queues the separable path, which launches per search offset.
    pub(in crate::nlmeans) fn run_separable_kernels(
        &mut self,
        output_slot: usize,
    ) -> Result<(), anyhow::Error> {
        let center_t = self.params.temporal_radius;
        let client = self.client.clone();
        let offsets = self.separable_offsets();

        timed(&client, self, move |front| {
            front.zero_accumulators()?;
            front.dispatch_separable_offsets(center_t, &offsets)?;
            front.run_finish_slot(center_t, output_slot)
        })
    }

    /// Every `(q_k, q_y, q_x)` search offset the separable path visits, in launch order.
    fn separable_offsets(&self) -> Vec<(i32, i32, i32)> {
        let temporal_radius = self.params.temporal_radius;
        let search_radius = self.params.search_radius as i32;
        let window_side = 2 * search_radius + 1;
        let window_area = window_side * window_side;
        let k_start = -(temporal_radius as i32);

        let mut offsets = Vec::new();
        for q_k in k_start..=0 {
            for q_y in -search_radius..=search_radius {
                for q_x in -search_radius..=search_radius {
                    let linear = q_k * window_area + q_y * window_side + q_x;
                    if linear < 0 {
                        offsets.push((q_k, q_y, q_x));
                    }
                }
            }
        }

        offsets
    }

    fn dispatch_separable_offsets(
        &self,
        center_t: u32,
        offsets: &[(i32, i32, i32)],
    ) -> Result<(), anyhow::Error> {
        for &(q_k, q_y, q_x) in offsets {
            if q_k == 0 {
                self.dispatch_separable_iter_k0(center_t, q_x, q_y)?;
            } else {
                self.dispatch_separable_iter(center_t, q_x, q_y, q_k)?;
            }
        }

        Ok(())
    }
}
