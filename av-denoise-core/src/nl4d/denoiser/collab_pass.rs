use std::ops::Range;

use super::{AccumClear, Nl4dDenoiser, accumulator_lens};
use crate::collab::aggregate::CollabAccumulators;
use crate::collab::geometry::{ref_count, refs_along};
use crate::collab::{CollabClientExt, grid_frames};
use crate::engine::timing::timed;
use crate::front::{FrameFront, RingView};
use crate::gpu::GpuBuffer;
use crate::grain::export::LastFields;
use crate::nl4d::nl4d_pool_ratio;
use crate::nl4d::post_stage::PostPipeline;
use crate::nl4d::wiener::fields::sanitize_sigma;
use crate::noise::grain_autocov::launch_grain_autocov;
use crate::noise::history::ReadingHistory;
use crate::options::ChannelMode;
use crate::tune::sites::{
    CollabFilterSite,
    CollabInputs,
    CollabOutputs,
    CollabSearchSite,
    CollabShape,
    CollabSite,
    CollabValues,
    SearchOutputs,
};

/// The per-pass buffers and values a collaborative pass reads beside the denoiser's own state.
struct FusedPass {
    mv_field: GpuBuffer,
    confidence: GpuBuffer,
    neighbour_slots: GpuBuffer,
    noise_map: GpuBuffer,
    channels: u32,
    accum_ring_len: usize,
    wsum_ring_len: usize,
    /// Whether the centre search reads the grain table the pass queued.
    grain_matching: bool,
}

/// Whether a pass over `channels` channels corrects its centre distances for grain.
fn grain_matching(channels: u32, history: Option<&ReadingHistory>) -> bool {
    channels == 1 && history.is_some()
}

fn pass_scene_sigma(front: &FrameFront, channels: ChannelMode) -> f32 {
    let Some([ch0, ch1]) = front.scene().and_then(|scene| scene.last_persist_sigmas()) else {
        return sanitize_sigma(front.pinned_sigma().unwrap_or(0.0));
    };

    match channels {
        ChannelMode::Luma => sanitize_sigma(ch0),
        ChannelMode::Chroma => sanitize_sigma(ch0).max(sanitize_sigma(ch1)),
    }
}

impl Nl4dDenoiser {
    /// Runs the grouping, filtering, and aggregation kernels for one pass centred on `view`.
    pub(super) fn run_pass(&mut self, view: &RingView, clear: AccumClear) -> Result<(), anyhow::Error> {
        if self.guides_only {
            self.passes_run += 1;
            return Ok(());
        }

        let centre_slot = view.centre_slot;
        let client = self.front.client().clone();

        let channels = self.channels.count();
        let pixels = (self.width * self.height) as usize;
        let total_frames = 1 + 2 * self.temporal_radius;
        let (accum_ring_len, wsum_ring_len) = accumulator_lens(pixels, channels, total_frames);
        let neighbours = 2 * self.temporal_radius;

        let neighbour_slots = view.neighbour_slots_buf.clone();

        let centre_frame = self.front.slot_frame(centre_slot);
        if let Some(PostPipeline::Active(pipeline)) = self.post_pipeline.as_mut() {
            let neighbour_frames: Vec<u32> = view
                .neighbour_slots
                .iter()
                .map(|&slot| self.front.slot_frame(slot))
                .collect();
            let subpixel_mv = view
                .subpixel_mv
                .as_ref()
                .expect("active post-stage enables subpixel motion fields");
            let scene_sigma = pass_scene_sigma(&self.front, self.channels);
            pipeline.save_fields(
                &client,
                centre_frame,
                subpixel_mv,
                &view.confidence,
                &neighbour_frames,
                scene_sigma,
            )?;
        }

        let history = self.front.reading_history();
        let grain_on = grain_matching(channels, history);
        if let Some(history) = history
            && grain_on
        {
            let derived = self.front.derived_buffer();
            launch_grain_autocov(
                &client,
                history,
                &derived,
                &self.grain_weights_buf,
                &self.grain_table_buf,
                centre_frame,
            )?;
        }

        let cleared_slots = match clear {
            AccumClear::WholeRing => 0..total_frames,
            AccumClear::NewestRegion => {
                let newest_slot = (centre_slot + self.temporal_radius) % total_frames;
                let already_zeroed = self.zeroed_regions[newest_slot as usize];
                if already_zeroed {
                    newest_slot..newest_slot
                } else {
                    newest_slot..newest_slot + 1
                }
            },
            AccumClear::Nothing => 0..0,
        };

        self.zeroed_regions.fill(false);

        #[cfg(test)]
        {
            self.region_clears += cleared_slots.len() as u64;
        }

        self.passes_run += 1;

        let noise_map = self.luma_map_buffer();
        let mv_field = view.mv_field.clone();
        let confidence = view.confidence.clone();

        self.last_fields = Some(LastFields {
            #[cfg(test)]
            centre_slot,
            #[cfg(any(test, feature = "bench-api"))]
            mv_field: mv_field.clone(),
            subpixel_mv: view.subpixel_mv.clone(),
            confidence: confidence.clone(),
            mv_stride: view.mv_stride,
            conf_stride: view.conf_stride,
            neighbours,
        });

        let pass = FusedPass {
            mv_field,
            confidence,
            neighbour_slots,
            noise_map,
            channels,
            accum_ring_len,
            wsum_ring_len,
            grain_matching: grain_on,
        };

        timed(&client, self, move |denoiser| {
            denoiser.scatter_pass(view, cleared_slots, pass)
        })
    }

    /// Zeroes the accumulator regions in `cleared_slots`, then groups, filters, and scatters one
    /// pass.
    fn scatter_pass(
        &self,
        view: &RingView,
        cleared_slots: Range<u32>,
        pass: FusedPass,
    ) -> Result<(), anyhow::Error> {
        let client = self.front.client();
        let pixels = self.width * self.height;
        let accumulators = CollabAccumulators {
            accum: &self.accum,
            wsum: &self.wsum,
        };

        for slot in cleared_slots {
            let frame_offset = slot * pixels;
            client.run_collab_zero_accum(&accumulators, frame_offset, pixels, pass.channels)?;
        }

        self.launch_collab(view, pass)
    }

    /// Launches either `collab_fused` or split `collab_search` and `collab_filter` for one pass.
    fn launch_collab(&self, view: &RingView, pass: FusedPass) -> Result<(), anyhow::Error> {
        let client = self.front.client();
        let refs_x = refs_along(self.width);
        let refs_y = refs_along(self.height);
        let refs = ref_count(self.width, self.height);
        let motion_ctx = self.front.grouping_ctx();
        let frames_per_volume = grid_frames(self.temporal_radius);
        let pool_ratio = nl4d_pool_ratio(self.channels);

        let search_ring = if self.f16_search {
            let ring = view
                .search_input
                .clone()
                .expect("the f16 search enables the search ring");
            Some(ring)
        } else {
            None
        };

        let grain_autocov = pass.grain_matching.then(|| self.grain_table_buf.clone());

        let inputs = CollabInputs {
            ring: view.input.clone(),
            search_ring,
            mv_field: pass.mv_field,
            confidence: pass.confidence,
            neighbour_slots: pass.neighbour_slots,
            noise: self.front.derived_buffer(),
            noise_map: Some(pass.noise_map),
            dct_profile: self.dct_profile_buf.clone(),
            kaiser: self.kaiser_buf.clone(),
            grain_autocov,
        };
        let values = CollabValues {
            centre_slot: view.centre_slot,
            c_min: self.c_min,
            lambda_ht: self.lambda_ht,
            accum_scale: self.accum_scale,
            pool_ratio,
        };
        let shape = CollabShape {
            f16_search: self.f16_search,
            radius: self.temporal_radius,
            grid_frames: frames_per_volume,
            mv_stride: view.mv_stride,
            conf_stride: view.conf_stride,
            blk_step: motion_ctx.step,
            blksize: motion_ctx.blksize,
            blocks_x: motion_ctx.blocks_x,
            blocks_y: motion_ctx.blocks_y,
            width: self.width,
            height: self.height,
            channels: pass.channels,
            spatial_radius: self.spatial_radius,
            refs_x,
            refs_y,
            pooled: self.pooled_threshold,
            grain_matching: pass.grain_matching,
            uniform_walk_only: self.uniform_walk_only,
            write_group_weight: false,
        };
        let outputs = CollabOutputs {
            accum: self.accum.clone(),
            wsum: self.wsum.clone(),
            group_weight: self.group_weight.clone(),
            accum_len: pass.accum_ring_len,
            wsum_len: pass.wsum_ring_len,
            refs,
        };

        if let Some(members) = &self.members {
            let search_outputs = SearchOutputs {
                members: members.clone(),
                refs,
            };
            let search_site =
                CollabSearchSite::new(client.clone(), inputs.clone(), values, shape, search_outputs)?;
            let filter_site = CollabFilterSite {
                client: client.clone(),
                inputs,
                members: members.clone(),
                values,
                shape,
                outputs,
            };

            self.kernels.run(&search_site)?;
            self.kernels.run(&filter_site)
        } else {
            let site = CollabSite::new(client.clone(), inputs, values, shape, outputs)?;

            self.kernels.run(&site)
        }
    }
}
