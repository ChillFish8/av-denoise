use super::{AccumClear, CompletedRegion, Nl4dDenoiser, StabiliseStage};
use crate::engine::timing::{DeviceTimed, timed};
use crate::gpu::GpuBuffer;

/// Incremental tail state used when draining a stabilised stream without overwriting live ring slots.
pub(super) struct StabilisedTail {
    last_real: u32,
    next_pass: u32,
    next_region: u32,
    clear_first: AccumClear,
}

impl Nl4dDenoiser {
    /// Normalises a completed region (measuring grain on the unstabilised output) and pushes it
    /// into the active temporal stage, or records its stream frame for `guides_only` lockstep.
    pub(crate) fn ingest_stabilised_region(&mut self, region: CompletedRegion) -> Result<(), anyhow::Error> {
        let stream_frame = self.front.slot_frame(region.slot);
        if let Some(StabiliseStage::GuidesDelay(delay)) = self.stabilise_stage.as_mut() {
            delay.push_back(stream_frame);
            return Ok(());
        }

        let frame = self.read_region(region)?;
        let client = self.front.client().clone();

        match self.stabilise_stage.as_mut() {
            Some(StabiliseStage::Active(stabiliser)) => {
                stabiliser.push_denoised(&client, stream_frame, &frame)?;
            },
            Some(StabiliseStage::Delay(delay)) => {
                delay.push(&client, stream_frame, &frame)?;
            },
            Some(StabiliseStage::GuidesDelay(_)) | None => {
                unreachable!("stabilised latency allocates Active or Delay on real passes")
            },
        }

        Ok(())
    }

    /// Runs a priming pass during context ingestion and populates the temporal stabiliser ring
    /// without measuring grain or queueing an emission.
    pub(crate) fn prime_stabiliser_pass(&mut self) -> Result<(), anyhow::Error> {
        let Some(region) = self.submit_passes()? else {
            return Ok(());
        };

        if matches!(self.stabilise_stage, Some(StabiliseStage::Active(_))) {
            let stream_frame = self.front.slot_frame(region.slot);
            let client = self.front.client().clone();
            let (buffer, _) = timed(&client, self, move |denoiser| {
                denoiser.normalise_region(region.slot)
            })?;
            let Some(StabiliseStage::Active(stabiliser)) = self.stabilise_stage.as_mut() else {
                unreachable!("active stabiliser checked above");
            };
            stabiliser.push_priming_denoised(&client, stream_frame, &buffer)?;
        }

        Ok(())
    }

    /// Whether the oldest queued stabilised frame has all future neighbours resident.
    pub(crate) fn can_emit_stabilised(&self) -> bool {
        match self.stabilise_stage.as_ref() {
            Some(StabiliseStage::Active(stabiliser)) => stabiliser.can_emit(),
            Some(StabiliseStage::Delay(delay)) => delay.can_emit(),
            Some(StabiliseStage::GuidesDelay(delay)) => delay.len() > self.temporal_radius as usize,
            None => false,
        }
    }

    /// Number of denoised frames currently queued in the stabiliser ring or delay queue.
    pub(crate) fn stabiliser_pending_len(&self) -> usize {
        match self.stabilise_stage.as_ref() {
            Some(StabiliseStage::Active(stabiliser)) => stabiliser.pending_len(),
            Some(StabiliseStage::Delay(delay)) => delay.pending_len(),
            Some(StabiliseStage::GuidesDelay(delay)) => delay.len(),
            None => 0,
        }
    }

    /// Emits the oldest queued stabilised frame (`None` buffer for `guides_only`).
    pub(crate) fn emit_stabilised_next(&mut self) -> Result<Option<(u32, Option<GpuBuffer>)>, anyhow::Error> {
        match self.stabilise_stage.as_mut() {
            Some(StabiliseStage::GuidesDelay(delay)) => {
                let next = delay.pop_front().map(|frame_id| (frame_id, None));
                Ok(next)
            },
            Some(StabiliseStage::Delay(delay)) => {
                let next = delay
                    .pop_next()
                    .map(|(frame_id, buffer)| (frame_id, Some(buffer)));
                Ok(next)
            },
            Some(StabiliseStage::Active(_)) => {
                let client = self.front.client().clone();
                let emit_client = client.clone();
                let emitted = timed(&client, self, move |denoiser| {
                    let Some(StabiliseStage::Active(stabiliser)) = denoiser.stabilise_stage.as_mut() else {
                        unreachable!("active stabiliser checked above");
                    };
                    stabiliser.stabilise_next(&emit_client)
                })?;

                Ok(emitted.map(|(frame_id, buffer)| (frame_id, Some(buffer))))
            },
            None => Ok(None),
        }
    }

    /// Lazily initializes the incremental tail state once the front's lookahead is empty.
    fn init_stabilised_tail(&mut self) -> Result<(), anyhow::Error> {
        if self.stabilised_tail.is_some() {
            return Ok(());
        }

        self.front.device_timer().stop_sampling();
        let held = self.front.held_frames();
        debug_assert_eq!(held, 0, "the look-ahead is drained before the tail passes");

        let emit = self.flush_target() as u32;
        if emit == 0 {
            self.stabilised_tail = Some(StabilisedTail {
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

        self.stabilised_tail = Some(StabilisedTail {
            last_real,
            next_pass: first_centre,
            next_region: first_region,
            clear_first,
        });

        Ok(())
    }

    /// Advances lookahead or tail passes only as far as needed to emit the next stabilised frame.
    pub(crate) fn step_stabilised_tail(&mut self) -> Result<Option<(u32, Option<GpuBuffer>)>, anyhow::Error> {
        while !self.can_emit_stabilised() {
            let Some(region) = self.drain_lookahead()? else {
                break;
            };
            self.ingest_stabilised_region(region)?;
        }

        if self.can_emit_stabilised() {
            return self.emit_stabilised_next();
        }

        self.init_stabilised_tail()?;

        while !self.can_emit_stabilised() {
            let (next_region, last_real) = {
                let tail = self.stabilised_tail.as_ref().expect("tail initialized");
                (tail.next_region, tail.last_real)
            };

            if next_region > last_real {
                break;
            }

            let target_centre = (next_region + self.temporal_radius).min(last_real);
            loop {
                let step = {
                    let tail = self.stabilised_tail.as_mut().expect("tail initialized");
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
                let tail = self.stabilised_tail.as_mut().expect("tail initialized");
                tail.next_region += 1;
            }

            let slot = self.front.ring_slot(next_region);
            let next = (next_region < last_real).then(|| self.front.ring_slot(next_region + 1));
            self.ingest_stabilised_region(CompletedRegion { slot, next })?;
        }

        self.emit_stabilised_next()
    }
}
