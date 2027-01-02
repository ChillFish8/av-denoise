use super::{AccumClear, CompletedRegion, Nl4dDenoiser};
use crate::engine::timing::{DeviceTimed, timed};
use crate::gpu::GpuBuffer;
use crate::nl4d::post_stage::PostPipeline;

/// Incremental tail state used when draining a post-staged stream without overwriting live ring slots.
pub(super) struct PostTail {
    last_real: u32,
    next_pass: u32,
    next_region: u32,
    clear_first: AccumClear,
}

impl Nl4dDenoiser {
    /// Normalises a completed region (measuring grain on the pre-Wiener, unstabilised output) and
    /// pushes it into the post-denoising pipeline, or records its stream frame for `guides_only`.
    ///
    /// When grain measurement is inactive and Stage 1 is active, `collab_normalise` writes
    /// directly into Stage 1's ring slot with zero intermediate frame copy.
    pub(crate) fn ingest_post_region(&mut self, region: CompletedRegion) -> Result<(), anyhow::Error> {
        let stream_frame = self.front.slot_frame(region.slot);
        if let Some(PostPipeline::GuidesDelay { queue, .. }) = self.post_pipeline.as_mut() {
            queue.push_back(stream_frame);
            return Ok(());
        }

        let client = self.front.client().clone();

        if self.grain.is_none()
            && let Some(PostPipeline::Active(pipeline)) = self.post_pipeline.as_ref()
        {
            let target_buf = pipeline.stage1_frames_buffer().clone();
            let offset_elems = pipeline.stage1_slot_offset_elems(stream_frame);

            timed(&client, self, move |denoiser| {
                denoiser.normalise_region_into(region.slot, &target_buf, offset_elems)
            })?;

            let Some(PostPipeline::Active(pipeline)) = self.post_pipeline.as_mut() else {
                unreachable!("active post-pipeline checked above");
            };
            pipeline.mark_stage1_resident(stream_frame, true);

            if pipeline.needs_stage1_to_stage2_pump() {
                let pump_client = client.clone();
                timed(&client, self, move |denoiser| {
                    let Some(PostPipeline::Active(active)) = denoiser.post_pipeline.as_mut() else {
                        unreachable!("active post-pipeline checked above");
                    };
                    active.pump_stage1_to_stage2(&pump_client)
                })?;
            }

            return Ok(());
        }

        let frame = self.read_region(region)?;

        match self.post_pipeline.as_mut() {
            Some(PostPipeline::Active(pipeline)) => {
                pipeline.push_denoised_stage1(&client, stream_frame, &frame)?;
                if pipeline.needs_stage1_to_stage2_pump() {
                    let pump_client = client.clone();
                    timed(&client, self, move |denoiser| {
                        let Some(PostPipeline::Active(active)) = denoiser.post_pipeline.as_mut() else {
                            unreachable!("active post-pipeline checked above");
                        };
                        active.pump_stage1_to_stage2(&pump_client)
                    })?;
                }
            },
            Some(PostPipeline::Delay(delay)) => {
                delay.push(&client, stream_frame, &frame)?;
            },
            Some(PostPipeline::GuidesDelay { .. }) | None => {
                unreachable!("post-stage latency allocates Active or Delay on real passes")
            },
        }

        Ok(())
    }

    /// Runs a priming pass during context ingestion and populates Stage 1's ring directly without
    /// measuring grain, touching Stage 2, or queueing an emission.
    pub(crate) fn prime_post_pass(&mut self) -> Result<(), anyhow::Error> {
        let Some(region) = self.submit_passes()? else {
            return Ok(());
        };

        if let Some(PostPipeline::Active(pipeline)) = self.post_pipeline.as_ref() {
            let stream_frame = self.front.slot_frame(region.slot);
            let client = self.front.client().clone();
            let target_buf = pipeline.stage1_frames_buffer().clone();
            let offset_elems = pipeline.stage1_slot_offset_elems(stream_frame);

            timed(&client, self, move |denoiser| {
                denoiser.normalise_region_into(region.slot, &target_buf, offset_elems)
            })?;

            let Some(PostPipeline::Active(pipeline)) = self.post_pipeline.as_mut() else {
                unreachable!("active post-pipeline checked above");
            };
            pipeline.mark_stage1_resident(stream_frame, false);
        }

        Ok(())
    }

    /// Whether the oldest queued post-staged frame has all future neighbours resident.
    pub(crate) fn can_emit_post(&self) -> bool {
        match self.post_pipeline.as_ref() {
            Some(PostPipeline::Active(pipeline)) => pipeline.can_emit(),
            Some(PostPipeline::Delay(delay)) => delay.can_emit(),
            Some(PostPipeline::GuidesDelay { queue, delay_frames }) => queue.len() > *delay_frames as usize,
            None => false,
        }
    }

    /// Number of denoised frames currently queued across the post-denoising pipeline.
    pub(crate) fn post_pending_len(&self) -> usize {
        match self.post_pipeline.as_ref() {
            Some(PostPipeline::Active(pipeline)) => pipeline.pending_len(),
            Some(PostPipeline::Delay(delay)) => delay.pending_len(),
            Some(PostPipeline::GuidesDelay { queue, .. }) => queue.len(),
            None => 0,
        }
    }

    /// Emits the oldest queued post-staged frame (`None` buffer for `guides_only`).
    pub(crate) fn emit_post_next(&mut self) -> Result<Option<(u32, Option<GpuBuffer>)>, anyhow::Error> {
        match self.post_pipeline.as_mut() {
            Some(PostPipeline::GuidesDelay { queue, .. }) => {
                let next = queue.pop_front().map(|frame_id| (frame_id, None));
                Ok(next)
            },
            Some(PostPipeline::Delay(delay)) => {
                let next = delay
                    .pop_next()
                    .map(|(frame_id, buffer)| (frame_id, Some(buffer)));
                Ok(next)
            },
            Some(PostPipeline::Active(_)) => {
                let client = self.front.client().clone();
                let emit_client = client.clone();
                let emitted = timed(&client, self, move |denoiser| {
                    let Some(PostPipeline::Active(pipeline)) = denoiser.post_pipeline.as_mut() else {
                        unreachable!("active post-pipeline checked above");
                    };
                    pipeline.emit_next(&emit_client)
                })?;

                Ok(emitted.map(|(frame_id, buffer)| (frame_id, Some(buffer))))
            },
            None => Ok(None),
        }
    }

    /// Lazily initializes the incremental tail state once the front's lookahead is empty.
    fn init_post_tail(&mut self) -> Result<(), anyhow::Error> {
        if self.post_tail.is_some() {
            return Ok(());
        }

        self.front.device_timer().stop_sampling();
        let held = self.front.held_frames();
        debug_assert_eq!(held, 0, "the look-ahead is drained before the tail passes");

        let emit = self.flush_target() as u32;
        if emit == 0 {
            self.post_tail = Some(PostTail {
                last_real: 0,
                next_pass: 1,
                next_region: 1,
                clear_first: AccumClear::Nothing,
            });
            return Ok(());
        }

        let radius = self.temporal_radius;
        let total_frames = 1 + 2 * radius;
        let short_stream = self.front.real_pushes() < total_frames as usize;
        if short_stream {
            self.front.fill_ring_with_last_frame()?;
        }

        let last_real = if short_stream { emit - 1 } else { 2 * radius };
        let first_region = last_real + 1 - emit;
        let first_centre = if short_stream || self.passes_run == 0 {
            first_region
        } else {
            radius + 1
        };

        let clear_first = if short_stream || self.passes_run == 0 {
            AccumClear::WholeRing
        } else {
            AccumClear::Nothing
        };

        self.post_tail = Some(PostTail {
            last_real,
            next_pass: first_centre,
            next_region: first_region,
            clear_first,
        });

        Ok(())
    }

    /// Advances lookahead, NL4D tail passes, and Stage 1 -> Stage 2 tail pumping only as far as
    /// needed to emit the next post-staged frame.
    pub(crate) fn step_post_tail(&mut self) -> Result<Option<(u32, Option<GpuBuffer>)>, anyhow::Error> {
        while !self.can_emit_post() {
            let Some(region) = self.drain_lookahead()? else {
                break;
            };
            self.ingest_post_region(region)?;
        }

        if self.can_emit_post() {
            return self.emit_post_next();
        }

        self.init_post_tail()?;

        while !self.can_emit_post() {
            let (next_region, last_real) = {
                let tail = self.post_tail.as_ref().expect("tail initialized");
                (tail.next_region, tail.last_real)
            };

            if next_region > last_real {
                break;
            }

            let target_centre = (next_region + self.temporal_radius).min(last_real);
            loop {
                let step = {
                    let tail = self.post_tail.as_mut().expect("tail initialized");
                    if tail.next_pass > target_centre {
                        None
                    } else {
                        let centre = tail.next_pass;
                        let clear = tail.clear_first;
                        tail.next_pass += 1;
                        tail.clear_first = AccumClear::Nothing;
                        Some((centre, clear))
                    }
                };

                let Some((centre, clear)) = step else {
                    break;
                };

                let view = self.machinery_at(centre)?;
                self.run_pass(&view, clear)?;
                self.keep_pass_grain(view.centre_slot, centre, last_real)?;
            }

            {
                let tail = self.post_tail.as_mut().expect("tail initialized");
                tail.next_region += 1;
            }

            let slot = self.front.ring_slot(next_region);
            let next = (next_region < last_real).then(|| self.front.ring_slot(next_region + 1));
            self.ingest_post_region(CompletedRegion { slot, next })?;
        }

        // Phase 3: pump remaining Stage 1 tail frames into Stage 2 for 2-stage pipelines and short streams.
        while !self.can_emit_post() {
            let has_stage1_tail = matches!(
                self.post_pipeline.as_ref(),
                Some(PostPipeline::Active(pipeline)) if pipeline.has_stage1_tail_for_stage2()
            );
            if !has_stage1_tail {
                break;
            }

            let client = self.front.client().clone();
            let pump_client = client.clone();
            timed(&client, self, move |denoiser| {
                let Some(PostPipeline::Active(pipeline)) = denoiser.post_pipeline.as_mut() else {
                    unreachable!("active post-pipeline checked above");
                };
                pipeline.pump_stage1_to_stage2(&pump_client)
            })?;
        }

        self.emit_post_next()
    }
}
