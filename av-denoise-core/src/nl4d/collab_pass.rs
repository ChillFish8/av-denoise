use std::marker::PhantomData;
use std::ops::Range;

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::cell_map::CellMap;
use super::denoiser::{AccumClear, LumaNoiseMap, Nl4dDenoiser, accumulator_lens};
use super::nl4d_pool_ratio;
use super::snapshot::LastFields;
use crate::collab::geometry::{cell_map_len, ref_count, refs_along};
use crate::collab::grid_frames;
use crate::collab::kernels::aggregate::collab_zero_accum;
use crate::engine::timing::timed;
use crate::nlmeans::{MAX_GRID_1D, NlmDenoiser, RingView};
use crate::noise::colour::ColourGainInputs;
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

/// The per-pass buffers and values `collab_fused` reads beside the denoiser's own state.
struct FusedPass {
    mv_field: Handle,
    confidence: Handle,
    neighbour_slots: Handle,
    noise_curve: Handle,
    noise_map: Handle,
    /// The colour gain tables and the centre frame's block means, when the thresholds scale by them.
    colour: Option<ColourGainInputs>,
    channels: u32,
    /// Values in the frame ring, which the f16 search ring matches.
    ring_len: usize,
    accum_ring_len: usize,
    wsum_ring_len: usize,
    neighbours: u32,
}

impl Nl4dDenoiser {
    /// Runs the grouping, filtering and aggregation kernels for one pass centred on `view`.
    ///
    /// Each filtered member scatters into the accumulator region of the frame it came from, so one
    /// pass adds to every region in the ring. `clear` picks which regions are zeroed first. The
    /// newest region is the slot `temporal_radius` ahead of the centre, which the newest frame has
    /// just taken over. A denoiser that only guides counts the pass and launches nothing.
    pub(super) fn run_pass(&mut self, view: &RingView, clear: AccumClear) -> Result<(), anyhow::Error> {
        if self.guides_only {
            self.passes_run += 1;
            return Ok(());
        }

        let centre_slot = view.centre_slot;
        let client = self.front.compute_client().clone();

        let channels = self.channels.count();
        let pixels = (self.width * self.height) as usize;
        let frame_len = pixels * channels as usize;
        let total_frames = 1 + 2 * self.temporal_radius;
        let ring_len = frame_len * total_frames as usize;
        let (accum_ring_len, wsum_ring_len) = accumulator_lens(pixels, channels, total_frames);
        let neighbours = 2 * self.temporal_radius;

        let neighbour_slots_buf = view.neighbour_slots_buf.clone();
        let noise_curve_buf = self.front.noise_curve_handle();

        let centre_frame = self.front.slot_frame(centre_slot);
        let colour = if self.colour_gains {
            self.front.colour_gain_inputs(centre_frame)?
        } else {
            None
        };

        let cleared_slots = match clear {
            AccumClear::WholeRing => 0..total_frames,
            AccumClear::NewestRegion => {
                let newest_slot = (centre_slot + self.temporal_radius) % total_frames;

                // A region normalise zeroed since the last scatter is already empty.
                let already_zeroed = self.zeroed_regions[newest_slot as usize];
                if already_zeroed {
                    newest_slot..newest_slot
                } else {
                    newest_slot..newest_slot + 1
                }
            },
            AccumClear::Nothing => 0..0,
        };

        // The pass scatters into every region, so none stays zeroed past it.
        self.zeroed_regions.fill(false);

        #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
        {
            self.region_clears += cleared_slots.len() as u64;
        }

        self.passes_run += 1;

        let guard_lambda = self.texture_guard.then_some(self.lambda_ht);
        let noise_map = match &self.luma_map {
            LumaNoiseMap::Cells(cell_map) => {
                let colour = colour.as_ref();
                queue_cell_map(&client, &mut self.front, cell_map, view, colour, guard_lambda)
            },
            LumaNoiseMap::Empty(empty) => empty.clone(),
        };

        let mv_field = view.mv_field.clone();
        let confidence = view.confidence.clone();

        self.last_fields = Some(LastFields {
            #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
            centre_slot,
            mv_field: mv_field.clone(),
            confidence: confidence.clone(),
            mv_stride: view.mv_stride,
            conf_stride: view.conf_stride,
            neighbours,
        });

        let pass = FusedPass {
            mv_field,
            confidence,
            neighbour_slots: neighbour_slots_buf,
            noise_curve: noise_curve_buf,
            noise_map,
            colour,
            channels,
            ring_len,
            accum_ring_len,
            wsum_ring_len,
            neighbours,
        };

        timed(&client, self, move |denoiser| {
            denoiser.scatter_pass(view, cleared_slots, pass)
        })
    }

    /// Zeroes the accumulator regions in `cleared_slots`, then groups, filters and scatters one pass.
    fn scatter_pass(
        &self,
        view: &RingView,
        cleared_slots: Range<u32>,
        pass: FusedPass,
    ) -> Result<(), anyhow::Error> {
        let client = self.front.compute_client().clone();
        let pixels = (self.width * self.height) as usize;
        let frame_len = pixels * pass.channels as usize;
        let accum_ring_len = pass.accum_ring_len;

        let zero_dim = 256u32;
        // Clamped to the 65,535 workgroup limit, which an 8K luma plane exceeds.
        // `collab_zero_accum` strides, so a clamped launch still reaches every slot.
        let zero_workgroups_one_frame = (frame_len as u32).div_ceil(zero_dim).min(MAX_GRID_1D);
        let zero_grid_one_frame = CubeCount::new_1d(zero_workgroups_one_frame);
        let zero_total_threads_one_frame = zero_workgroups_one_frame * zero_dim;
        let zero_cube_dim = CubeDim::new_1d(zero_dim);

        unsafe {
            // One dispatch over the whole ring exceeds the 65,535 workgroup limit at
            // `temporal_radius = 4` for a 1080p luma plane. A rejected dispatch leaves undefined
            // memory that a fresh stream would aggregate as real, so each region gets its own.
            for slot in cleared_slots {
                let accum = self.accum.clone();
                let wsum = self.wsum.clone();
                let accum_arg = BufferArg::from_raw_parts(accum, accum_ring_len);
                let wsum_arg = BufferArg::from_raw_parts(wsum, pass.wsum_ring_len);

                collab_zero_accum::launch_unchecked(
                    &client,
                    zero_grid_one_frame.clone(),
                    zero_cube_dim,
                    accum_arg,
                    wsum_arg,
                    slot * pixels as u32,
                    pixels as u32,
                    pass.channels,
                    zero_total_threads_one_frame,
                );
            }
        }

        // The f32 search binds the f32 ring as its placeholder, so its kernel declares no f16 type.
        if self.f16_search {
            let search_handle = view
                .search_input
                .clone()
                .expect("the f16 search enables the search ring");
            let search_len = pass.ring_len;
            self.launch_collab_fused::<half::f16>(&client, view, search_handle, search_len, pass)?;
        } else {
            let placeholder = view.input.clone();
            let search_len = pass.channels as usize;
            self.launch_collab_fused::<f32>(&client, view, placeholder, search_len, pass)?;
        }

        Ok(())
    }

    /// Launches `collab_fused` for one pass, with its search ring read as `S`.
    ///
    /// With a member buffer, the pass runs `collab_search` then `collab_filter` in its place.
    fn launch_collab_fused<S: Float>(
        &self,
        client: &Client,
        view: &RingView,
        search_ring: Handle,
        search_len: usize,
        pass: FusedPass,
    ) -> Result<(), anyhow::Error> {
        let neighbours = pass.neighbours;
        let mv_len = (neighbours * view.mv_stride) as usize;
        let conf_len = (neighbours * view.conf_stride) as usize;
        let neighbour_slots_len = view.neighbour_slots.len();
        let refs_x = refs_along(self.width);
        let refs_y = refs_along(self.height);
        let refs = ref_count(self.width, self.height);
        let motion_ctx = self.front.grouping_ctx();
        let frames_per_volume = grid_frames(self.temporal_radius);
        let pool_ratio = nl4d_pool_ratio(self.channels);

        let colour_on = pass.colour.is_some();
        let placeholder = self.front.placeholder();
        let colour = pass
            .colour
            .unwrap_or_else(|| ColourGainInputs::unread(placeholder));

        let inputs = CollabInputs {
            ring: view.input.clone(),
            ring_len: pass.ring_len,
            search_ring,
            search_len,
            mv_field: pass.mv_field,
            mv_len: mv_len.max(1),
            confidence: pass.confidence,
            conf_len: conf_len.max(1),
            neighbour_slots: pass.neighbour_slots,
            neighbour_slots_len: neighbour_slots_len.max(1),
            noise: self.front.derived_handle(),
            noise_curve: pass.noise_curve,
            colour_gains: colour.gains,
            colour_gains_len: colour.gains_len,
            colour_means: colour.means,
            colour_means_len: colour.means_len,
            noise_map: pass.noise_map,
            noise_map_len: cell_map_len(self.width, self.height),
            dct_profile: self.dct_profile_buf.clone(),
            kaiser: self.kaiser_buf.clone(),
        };

        // The kernel's centre slot must be the ring view's centre, or a member is grouped against
        // one frame and scattered into another.
        let values = CollabValues {
            centre_slot: view.centre_slot,
            c_min: self.c_min,
            lambda_ht: self.lambda_ht,
            accum_scale: self.accum_scale,
            pool_ratio,
            colour_scale: colour.scale,
            colour_on,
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
            k_max: self.k_max,
            spatial_radius: self.spatial_radius,
            refs_x,
            refs_y,
            pooled: self.pooled_threshold,
            uniform_walk_only: self.uniform_walk_only,
        };
        let outputs = CollabOutputs {
            accum: self.accum.clone(),
            wsum: self.wsum.clone(),
            group_weight: self.group_weight.clone(),
            accum_len: pass.accum_ring_len,
            wsum_len: pass.wsum_ring_len,
            refs,
        };
        // Both split launches queue on one client, so the filter sees the search's writes.
        if let Some(members) = &self.members {
            let search_outputs = SearchOutputs {
                members: members.clone(),
                refs,
            };
            let search_site = CollabSearchSite::<S> {
                client: client.clone(),
                inputs: inputs.clone(),
                values,
                shape,
                outputs: search_outputs,
                search: PhantomData,
            };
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
            let site = CollabSite::<S> {
                client: client.clone(),
                inputs,
                values,
                shape,
                outputs,
                search: PhantomData,
            };

            self.kernels.run(&site)
        }
    }
}

/// Queues `cell_map` for the pass centred on `view`, timed on `front`, and returns its map.
///
/// `guard_lambda` is the luma lambda the texture cap divides by, or `None` with the guard off.
fn queue_cell_map(
    client: &Client,
    front: &mut NlmDenoiser,
    cell_map: &CellMap,
    view: &RingView,
    colour: Option<&ColourGainInputs>,
    guard_lambda: Option<f32>,
) -> Handle {
    timed(client, front, |front| {
        cell_map.queue(client, view, front, colour, guard_lambda);
    });

    cell_map.map_handle().clone()
}
