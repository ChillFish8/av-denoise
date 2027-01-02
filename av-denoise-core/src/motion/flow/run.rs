use super::compose::{
    ComposeLagEntry,
    ComposeScratch,
    ComposedSceneLags,
    MAX_COMPOSE_STEPS,
    OffsetMode,
    compose_lags,
};
use super::consistency::run_fb_consistency_and_cut;
#[cfg(test)]
use super::constants::PAIR_FLAG_CUT;
use super::constants::PAIR_FLAG_REPEAT;
use super::guide::{ChromaInput, GuideFrame, GuideLayout, GuideRing, build_guide_frame_with_offset};
use super::params::FlowParams;
use super::patchmatch::{FlowSoaBuffers, PatchMatchScratch, run_patchmatch_with_selector};
use super::repeat::{PlannedFlowGroups, RepeatScratch, run_repeat_check_with_groups};
use super::ring::{FlowRing, FlowRingBuffers, FlowRingLayout};
use super::smooth::run_edge_aware_smooth;
use super::subpixel::{run_ic_subpixel_direct, run_ic_subpixel_indirect};
use crate::engine::align::StorageAlign;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::MotionCtx;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::motion::pass::ring::lag_slice;
use crate::tune::sites::{
    FlowIcSubpixelCandidate,
    FlowIcSubpixelSite,
    FlowL0RefineCandidate,
    FlowPmL1Candidate,
    FlowPmRefineCandidate,
    flow_ic_subpixel_key,
    flow_l0_refine_key,
    flow_pm_l1_key,
    flow_pm_refine_key,
};
use crate::tune::{KernelSelector, TunePhase};

/// Returns whether Stages 2 and 3 should skip autotuner census/tuning for `pair_slot`.
///
/// Outside `TunePhase::Census` and `TunePhase::Tune` this performs zero GPU-to-host readbacks
/// and returns `false`. During active tuning it reads `ring.flags` and returns `true` for held
/// repeat pairs so indirect-skipped stages never record bogus zero-workgroup timings.
pub(crate) fn pair_skips_indirect_tuning(
    client: &GpuClient,
    kernels: &KernelSelector,
    ring: &FlowRing,
    pair_slot: u32,
) -> Result<bool, GpuError> {
    if kernels
        .ledger()
        .is_none_or(|ledger| ledger.phase() == TunePhase::Idle)
    {
        return Ok(false);
    }

    let word_idx = (pair_slot * ring.layout.flags_stride_words()) as usize;
    let flag = client.read_with(&ring.flags, |bytes| {
        bytemuck::cast_slice::<u8, u32>(bytes)[word_idx]
    })?;

    Ok((flag & PAIR_FLAG_REPEAT) != 0)
}

/// Adjacent-pair bidirectional optical flow engine with on-demand multi-lag composition.
pub(crate) struct FlowPass {
    guide_layout: GuideLayout,
    guides: GuideRing,
    repeat_scratch: RepeatScratch,
    pm_scratch: PatchMatchScratch,
    #[cfg(test)]
    last_ic_active_is_ping: bool,
    flow_ring: FlowRing,
    compose_scratch: ComposeScratch,
    params: FlowParams,
    has_chroma: bool,
    subpixel_enabled: bool,
    last_frame: Option<u64>,
    pair_frames: Vec<Option<u64>>,
    placeholder: GpuBuffer,
}

impl FlowPass {
    /// Allocates GPU buffers for a `width x height` luma-only frame stream with `ring_depth` pair slots.
    #[cfg(any(test, feature = "bench-api"))]
    pub(crate) fn new(
        client: &GpuClient,
        width: u32,
        height: u32,
        temporal_radius: u32,
        ring_depth: u32,
        params: FlowParams,
    ) -> Result<Self, GpuError> {
        Self::new_with_chroma(client, width, height, temporal_radius, ring_depth, params, false)
    }

    /// Allocates GPU buffers for a `width x height` frame stream with optional coarse chroma support.
    pub(crate) fn new_with_chroma(
        client: &GpuClient,
        width: u32,
        height: u32,
        temporal_radius: u32,
        ring_depth: u32,
        params: FlowParams,
        has_chroma: bool,
    ) -> Result<Self, GpuError> {
        let align = StorageAlign::from_gpu_client(client);
        let guide_layout = GuideLayout::new(width, height);
        let grid = fine_motion_ctx(width, height, temporal_radius.max(1), align);
        let ring_depth = ring_depth.max(2);
        let ring_layout = FlowRingLayout::new(&grid, ring_depth, align);

        let guides = GuideRing::new(client, &guide_layout, has_chroma)?;
        let repeat_scratch = RepeatScratch::new(client, &guide_layout)?;
        repeat_scratch.reset(client)?;
        let pm_scratch = PatchMatchScratch::new(client, &guide_layout)?;
        let flow_ring = FlowRing::new(client, ring_layout)?;
        let max_lags = (2 * temporal_radius.max(2)) as usize;
        let compose_scratch = ComposeScratch::new(client, max_lags)?;
        let placeholder = client.alloc(WORD_BYTES)?;

        Ok(Self {
            guide_layout,
            guides,
            repeat_scratch,
            pm_scratch,
            #[cfg(test)]
            last_ic_active_is_ping: false,
            flow_ring,
            compose_scratch,
            params,
            has_chroma,
            subpixel_enabled: true,
            last_frame: None,
            pair_frames: vec![None; ring_depth as usize],
            placeholder,
        })
    }

    /// Enables or disables Stage 3 IC sub-pixel polish.
    pub(crate) fn set_subpixel(&mut self, enabled: bool) {
        self.subpixel_enabled = enabled;
    }

    /// Returns the guide pyramid layout.
    #[cfg(test)]
    pub(crate) fn guide_layout(&self) -> &GuideLayout {
        &self.guide_layout
    }

    #[cfg(test)]
    pub(crate) fn has_chroma_for_test(&self) -> bool {
        self.has_chroma
    }

    #[cfg(test)]
    pub(crate) fn cut_count_for_test(&self, client: &GpuClient) -> usize {
        let all_flags: Vec<u32> = client.read(&self.flow_ring.flags).expect("read flow ring flags");
        let stride = self.flow_ring.layout.flags_stride_words() as usize;
        self.pair_frames
            .iter()
            .enumerate()
            .filter(|(slot, frame)| frame.is_some() && (all_flags[slot * stride] & PAIR_FLAG_CUT) != 0)
            .count()
    }

    #[cfg(test)]
    pub(crate) fn ic_active_fraction_for_test(&self, client: &GpuClient) -> f32 {
        let ic_buf = if self.last_ic_active_is_ping {
            &self.pm_scratch.ping.cost
        } else {
            &self.pm_scratch.pong.cost
        };
        let values: Vec<f32> = client.read(ic_buf).expect("read ic_active");
        if values.is_empty() {
            return 0.0;
        }

        let active = values.iter().filter(|&&flag| flag > 0.5).count();
        active as f32 / values.len() as f32
    }

    /// Allocates a depth-1, span-4 scratch buffer set for `compose_scene_lags`.
    #[cfg(test)]
    pub(crate) fn alloc_scene_lags(&self, client: &GpuClient) -> Result<ComposedSceneLags, GpuError> {
        let grid = crate::motion::pass::grid::PassGrid::for_level(
            self.guide_layout.width,
            self.guide_layout.height,
            &crate::motion::pass::params::FINE,
        );
        let align = StorageAlign::from_gpu_client(client);
        ComposedSceneLags::new(client, &grid, align)
    }

    /// Ingests frame `frame`'s luma plane using the baseline kernel selector, building its Stage 0
    /// guide and solving Stages 1 to 5 for adjacent pair `(frame - 1, frame)` when `frame > 0`.
    #[cfg(any(test, feature = "bench-api"))]
    pub(crate) fn add_frame(
        &mut self,
        client: &GpuClient,
        frame: u64,
        plane: &GpuBuffer,
    ) -> Result<(), anyhow::Error> {
        self.add_frame_with_selector(client, &KernelSelector::baseline(client), frame, plane)
    }

    /// Ingests frame `frame`'s luma plane using `kernels`, building its Stage 0 guide and solving
    /// Stages 1 to 5 for adjacent pair `(frame - 1, frame)` when `frame > 0`.
    #[cfg(any(test, feature = "bench-api"))]
    pub(crate) fn add_frame_with_selector(
        &mut self,
        client: &GpuClient,
        kernels: &KernelSelector,
        frame: u64,
        plane: &GpuBuffer,
    ) -> Result<(), anyhow::Error> {
        self.add_frame_with_chroma(client, kernels, frame, plane, ChromaInput::None)
    }

    /// Ingests frame `frame`'s luma plane and optional native chroma planes, building its Stage 0
    /// guide and solving Stages 1 to 5 for adjacent pair `(frame - 1, frame)` when `frame > 0`.
    #[cfg(any(test, feature = "bench-api"))]
    pub(crate) fn add_frame_with_chroma(
        &mut self,
        client: &GpuClient,
        kernels: &KernelSelector,
        frame: u64,
        plane: &GpuBuffer,
        chroma: ChromaInput<'_>,
    ) -> Result<(), anyhow::Error> {
        self.add_frame_with_chroma_offset(client, kernels, frame, plane, 0, chroma)
    }

    /// Ingests frame `frame`'s luma plane at `input_offset` elements in `plane` alongside optional
    /// native chroma planes, building its Stage 0 guide and solving Stages 1 to 5 when `frame > 0`.
    pub(crate) fn add_frame_with_chroma_offset(
        &mut self,
        client: &GpuClient,
        kernels: &KernelSelector,
        frame: u64,
        plane: &GpuBuffer,
        input_offset: u32,
        chroma: ChromaInput<'_>,
    ) -> Result<(), anyhow::Error> {
        debug_assert_eq!(
            self.has_chroma,
            !matches!(chroma, ChromaInput::None),
            "FlowPass has_chroma={} disagrees with ChromaInput variant",
            self.has_chroma
        );

        let curr_slot = (frame as usize) & 1;
        let prev_slot_opt = self.last_frame.map(|prev| (prev as usize) & 1);
        build_guide_frame_with_offset(
            client,
            kernels,
            plane,
            input_offset,
            curr_slot,
            prev_slot_opt,
            &self.guide_layout,
            &self.guides,
            chroma,
            &self.placeholder,
            self.params.census_tau_min,
            self.params.census_tau_scale,
        )?;

        if self.last_frame.is_some_and(|prev| prev + 1 == frame) {
            let prev_slot = ((frame - 1) as usize) & 1;
            let pair_slot = (frame % u64::from(self.flow_ring.layout.depth)) as u32;
            let prev_guide = self.guides.slot(prev_slot);
            let curr_guide = self.guides.slot(curr_slot);
            let l1 = self.guide_layout.l1();
            let ic_key = flow_ic_subpixel_key(
                self.guide_layout.width,
                self.guide_layout.height,
                self.params.ic_iters,
            );
            let planned_ic = kernels
                .resolve_candidate::<FlowIcSubpixelCandidate>(&ic_key, FlowIcSubpixelCandidate::fits_device);
            let ic_groups = planned_ic.groups(l1.width, l1.height);
            let l0_key = flow_l0_refine_key(self.guide_layout.width, self.guide_layout.height);
            let planned_l0 = kernels
                .resolve_candidate::<FlowL0RefineCandidate>(&l0_key, FlowL0RefineCandidate::fits_device);
            let l0_groups = planned_l0.groups(l1.width, l1.height);
            let pm_l1_key = flow_pm_l1_key(l1.width, l1.height, self.has_chroma);
            let planned_pm_l1 =
                kernels.resolve_candidate::<FlowPmL1Candidate>(&pm_l1_key, FlowPmL1Candidate::fits_device);
            let pm_l1_groups = planned_pm_l1.groups(l1.width, l1.height);
            let pm_refine_key = flow_pm_refine_key(l1.width, l1.height, self.has_chroma);
            let planned_pm_refine = kernels.resolve_candidate::<FlowPmRefineCandidate>(
                &pm_refine_key,
                FlowPmRefineCandidate::fits_device,
            );
            let pm_refine_groups = planned_pm_refine.groups(l1.width, l1.height);
            let mut planned = PlannedFlowGroups::baseline(&self.guide_layout);
            planned.ic = [ic_groups[0], ic_groups[1]];
            planned.l0_refine = [l0_groups[0], l0_groups[1]];
            planned.pm_l1 = [pm_l1_groups[0], pm_l1_groups[1]];
            planned.pm_refine = [pm_refine_groups[0], pm_refine_groups[1]];

            run_repeat_check_with_groups(
                client,
                prev_guide,
                curr_guide,
                &self.guide_layout,
                pair_slot,
                self.subpixel_enabled,
                planned,
                &self.flow_ring,
                &self.repeat_scratch,
                self.has_chroma,
                &self.placeholder,
            )?;

            let skip_indirect_tuning =
                pair_skips_indirect_tuning(client, kernels, &self.flow_ring, pair_slot)?;

            let pm_out = run_patchmatch_with_selector(
                client,
                prev_guide,
                curr_guide,
                &self.guide_layout,
                &self.flow_ring,
                &self.repeat_scratch,
                &self.pm_scratch,
                frame as u32,
                &self.params,
                self.has_chroma,
                &self.placeholder,
                kernels,
                skip_indirect_tuning,
                planned_l0,
                planned_pm_l1,
                planned_pm_refine,
            )?;

            let smooth_in = self.maybe_run_ic_subpixel(
                client,
                kernels,
                planned_ic,
                skip_indirect_tuning,
                prev_guide,
                curr_guide,
                pm_out,
            )?;
            #[cfg(test)]
            let smooth_in_is_ping = std::ptr::eq(smooth_in, &self.pm_scratch.ping);

            run_edge_aware_smooth(
                client,
                prev_guide,
                curr_guide,
                &self.guide_layout,
                &smooth_in.xy,
                &smooth_in.cost,
                self.pm_scratch.dir_stride_words(),
                self.subpixel_enabled,
                &self.flow_ring,
                pair_slot,
                &self.repeat_scratch,
                self.has_chroma,
                &self.placeholder,
            )?;

            #[cfg(test)]
            {
                self.last_ic_active_is_ping = smooth_in_is_ping;
            }

            run_fb_consistency_and_cut(
                client,
                prev_guide,
                curr_guide,
                &self.guide_layout,
                &self.flow_ring,
                pair_slot,
                &self.repeat_scratch,
                &self.params,
                self.has_chroma,
                &self.placeholder,
            )?;

            self.pair_frames[pair_slot as usize] = Some(frame);
        }

        self.last_frame = Some(frame);
        Ok(())
    }

    /// Returns the ring slot holding adjacent pair `(frame - 1, frame)`, if still resident.
    pub(crate) fn pair_slot(&self, frame: u64) -> Option<u32> {
        let slot = (frame % u64::from(self.flow_ring.layout.depth)) as usize;
        (self.pair_frames[slot] == Some(frame)).then_some(slot as u32)
    }

    /// Whether adjacent pair `(frame - 1, frame)` is resident in the flow ring.
    pub(crate) fn holds_pair(&self, frame: u64) -> bool {
        self.pair_slot(frame).is_some()
    }

    /// Borrowed view of the underlying adjacent-pair [FlowRing].
    pub(crate) fn pair_ring(&self) -> FlowRingBuffers<'_> {
        self.flow_ring.buffers()
    }

    /// Builds a [ComposeLagEntry] chaining adjacent pairs from `centre` to `centre + lag`.
    fn build_lag_entry(
        &self,
        centre: u64,
        lag: i32,
        out_vec_base: u32,
        out_conf_base: u32,
        out_stats_base: u32,
    ) -> ComposeLagEntry {
        let steps = lag.unsigned_abs() as usize;
        if steps == 0 || steps > MAX_COMPOSE_STEPS {
            return ComposeLagEntry::missing(lag, out_vec_base, out_conf_base, out_stats_base);
        }

        let mut slots = Vec::with_capacity(steps);
        if lag > 0 {
            for s in 1..=(steps as u64) {
                let Some(pair_frame) = centre.checked_add(s) else {
                    return ComposeLagEntry::missing(lag, out_vec_base, out_conf_base, out_stats_base);
                };
                let Some(slot) = self.pair_slot(pair_frame) else {
                    return ComposeLagEntry::missing(lag, out_vec_base, out_conf_base, out_stats_base);
                };
                slots.push(slot);
            }
        } else {
            for s in 0..(steps as u64) {
                let Some(pair_frame) = centre.checked_sub(s) else {
                    return ComposeLagEntry::missing(lag, out_vec_base, out_conf_base, out_stats_base);
                };

                if pair_frame == 0 {
                    return ComposeLagEntry::missing(lag, out_vec_base, out_conf_base, out_stats_base);
                }

                let Some(slot) = self.pair_slot(pair_frame) else {
                    return ComposeLagEntry::missing(lag, out_vec_base, out_conf_base, out_stats_base);
                };
                slots.push(slot);
            }
        }

        ComposeLagEntry::present(lag, &slots, out_vec_base, out_conf_base, out_stats_base)
    }

    /// Composes a denoise window (`neighbours` relative to `centre`) directly into gathered
    /// consumer buffers (`vectors`, `confidence`, and optional total `subpixel` offsets).
    #[expect(
        clippy::too_many_arguments,
        reason = "takes centre, neighbour list, grid, and output buffers"
    )]
    pub(crate) fn compose_window(
        &mut self,
        client: &GpuClient,
        centre: u64,
        neighbours: &[u64],
        grid: &MotionCtx,
        out_vectors: &GpuBuffer,
        out_confidence: &GpuBuffer,
        out_subpixel: Option<&GpuBuffer>,
    ) -> Result<(), GpuError> {
        let mv_stride = grid.mv_stride();
        let conf_stride = grid.conf_stride();
        let mut entries = Vec::with_capacity(neighbours.len());

        for (idx, &nb_frame) in neighbours.iter().enumerate() {
            let lag = (nb_frame as i64 - centre as i64) as i32;
            let vec_base = idx as u32 * mv_stride;
            let conf_base = idx as u32 * conf_stride;
            entries.push(self.build_lag_entry(centre, lag, vec_base, conf_base, 0));
        }

        let offset_mode = if out_subpixel.is_some() {
            OffsetMode::Total
        } else {
            OffsetMode::None
        };

        compose_lags(
            client,
            self.flow_ring.buffers(),
            &entries,
            &self.compose_scratch,
            out_vectors,
            out_subpixel,
            out_confidence,
            None,
            offset_mode,
        )
    }

    /// Composes a single reading lag (`neighbour - centre`) directly into `out_vectors`,
    /// `out_confidence`, and `out_stats` in one dispatch.
    pub(crate) fn compose_reading(
        &mut self,
        client: &GpuClient,
        centre: u64,
        neighbour: u64,
        out_vectors: &GpuBuffer,
        out_confidence: &GpuBuffer,
        out_stats: &GpuBuffer,
    ) -> Result<(), GpuError> {
        let lag = (neighbour as i64 - centre as i64) as i32;
        let entry = self.build_lag_entry(centre, lag, 0, 0, 0);

        compose_lags(
            client,
            self.flow_ring.buffers(),
            &[entry],
            &self.compose_scratch,
            out_vectors,
            None,
            out_confidence,
            Some(out_stats),
            OffsetMode::None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "coordinates selector, planned candidate, guides, and flow buffers"
    )]
    fn maybe_run_ic_subpixel<'a>(
        &'a self,
        client: &GpuClient,
        kernels: &KernelSelector,
        planned_ic: FlowIcSubpixelCandidate,
        skip_indirect_tuning: bool,
        prev_guide: &GuideFrame,
        curr_guide: &GuideFrame,
        pm_out: &'a FlowSoaBuffers,
    ) -> Result<&'a FlowSoaBuffers, anyhow::Error> {
        if !self.subpixel_enabled {
            return Ok(pm_out);
        }

        let ic_out = if std::ptr::eq(pm_out, &self.pm_scratch.ping) {
            &self.pm_scratch.pong
        } else {
            &self.pm_scratch.ping
        };
        let dir_stride_words = self.pm_scratch.dir_stride_words();

        if skip_indirect_tuning {
            run_ic_subpixel_indirect(
                client,
                planned_ic,
                prev_guide,
                curr_guide,
                &self.guide_layout,
                &pm_out.xy,
                &ic_out.xy,
                &ic_out.cost,
                dir_stride_words,
                &self.repeat_scratch,
                &self.params,
            )?;
            return Ok(ic_out);
        }

        let site = FlowIcSubpixelSite {
            client,
            prev_guide,
            curr_guide,
            layout: &self.guide_layout,
            in_flows: &pm_out.xy,
            out_flows: &ic_out.xy,
            out_ic_active: &ic_out.cost,
            dir_stride_words,
            params: self.params,
        };

        kernels.run_with(&site, |candidate| {
            if candidate == planned_ic {
                run_ic_subpixel_indirect(
                    client,
                    candidate,
                    prev_guide,
                    curr_guide,
                    &self.guide_layout,
                    &pm_out.xy,
                    &ic_out.xy,
                    &ic_out.cost,
                    dir_stride_words,
                    &self.repeat_scratch,
                    &self.params,
                )
            } else {
                run_ic_subpixel_direct(
                    client,
                    candidate,
                    prev_guide,
                    curr_guide,
                    &self.guide_layout,
                    &pm_out.xy,
                    &ic_out.xy,
                    &ic_out.cost,
                    dir_stride_words,
                    &self.params,
                )
            }
        })?;

        Ok(ic_out)
    }

    /// Composes scene-reading lags (typically `[-2, -1, 1, 2]`) into a depth-1 [ComposedSceneLags].
    pub(crate) fn compose_scene_lags(
        &mut self,
        client: &GpuClient,
        centre: u64,
        lags: &[i32],
        out: &ComposedSceneLags,
    ) -> Result<(), GpuError> {
        let vec_stride = out.layout.vector_stride();
        let conf_stride = out.layout.confidence_stride();
        let stats_stride = (out.layout.stats_stride_bytes / WORD_BYTES) as u32;
        let span = out.layout.span();

        let mut entries = Vec::with_capacity(lags.len());
        for &lag in lags {
            let slice = lag_slice(lag, span);
            let vec_base = slice * vec_stride;
            let conf_base = slice * conf_stride;
            let stats_base = slice * stats_stride;
            entries.push(self.build_lag_entry(centre, lag, vec_base, conf_base, stats_base));
        }

        compose_lags(
            client,
            self.flow_ring.buffers(),
            &entries,
            &self.compose_scratch,
            &out.vectors,
            Some(&out.offsets),
            &out.confidence,
            Some(&out.stats),
            OffsetMode::Fractional,
        )
    }

    /// Clears stream state, rolling repeat history, and resident pair tags.
    pub(crate) fn reset(&mut self, client: &GpuClient) -> Result<(), GpuError> {
        self.repeat_scratch.reset(client)?;
        self.last_frame = None;
        self.pair_frames.fill(None);

        Ok(())
    }

    /// Total GPU memory in bytes held by a [FlowPass] of `width x height` and `ring_depth`.
    pub(crate) fn memory_bytes(
        width: u32,
        height: u32,
        ring_depth: u32,
        has_chroma: bool,
        align: StorageAlign,
    ) -> u64 {
        let guide_layout = GuideLayout::new(width, height);
        let grid = fine_motion_ctx(width, height, 2, align);
        let ring_layout = FlowRingLayout::new(&grid, ring_depth.max(2), align);

        2 * guide_layout.slot_bytes(has_chroma)
            + RepeatScratch::memory_bytes(&guide_layout)
            + PatchMatchScratch::memory_bytes(&guide_layout)
            + ring_layout.total_bytes()
            + ComposeScratch::memory_bytes(MAX_COMPOSE_STEPS)
    }
}
