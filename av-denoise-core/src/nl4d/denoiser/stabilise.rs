use super::{AccumClear, CompletedRegion, Nl4dDenoiser};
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
    /// into the FIR stabiliser ring, or records its stream frame for `guides_only` lockstep.
    pub(crate) fn ingest_stabilised_region(&mut self, region: CompletedRegion) -> Result<(), anyhow::Error> {
        let stream_frame = self.front.slot_frame(region.slot);
        if self.guides_only {
            let delay = self
                .guides_stabilise_delay
                .as_mut()
                .expect("guides_only with stabilise allocates guides_stabilise_delay");
            delay.push_back(stream_frame);
            return Ok(());
        }

        let frame = self.read_region(region)?;
        let client = self.front.client().clone();
        let stabiliser = self
            .stabiliser
            .as_mut()
            .expect("stabilisation enabled on real pass allocates stabiliser");
        stabiliser.push_denoised(&client, stream_frame, &frame)?;

        Ok(())
    }

    /// Runs a priming pass during context ingestion and populates the FIR stabiliser ring
    /// without measuring grain or queueing an emission.
    pub(crate) fn prime_stabiliser_pass(&mut self) -> Result<(), anyhow::Error> {
        let Some(region) = self.submit_passes()? else {
            return Ok(());
        };

        if self.stabiliser.is_some() {
            let stream_frame = self.front.slot_frame(region.slot);
            let client = self.front.client().clone();
            let (buffer, _) = timed(&client, self, move |denoiser| {
                denoiser.normalise_region(region.slot)
            })?;
            let stabiliser = self.stabiliser.as_mut().expect("stabiliser present");
            stabiliser.push_priming_denoised(&client, stream_frame, &buffer)?;
        }

        Ok(())
    }

    /// Whether the oldest queued stabilised frame has all future neighbours resident.
    pub(crate) fn can_emit_stabilised(&self) -> bool {
        if let Some(stabiliser) = self.stabiliser.as_ref() {
            stabiliser.can_emit()
        } else if let Some(delay) = self.guides_stabilise_delay.as_ref() {
            delay.len() > self.temporal_radius as usize
        } else {
            false
        }
    }

    /// Number of denoised frames currently queued in the stabiliser ring or guides delay queue.
    pub(crate) fn stabiliser_pending_len(&self) -> usize {
        if let Some(stabiliser) = self.stabiliser.as_ref() {
            stabiliser.pending_len()
        } else if let Some(delay) = self.guides_stabilise_delay.as_ref() {
            delay.len()
        } else {
            0
        }
    }

    /// Emits the oldest queued stabilised frame (`None` buffer for `guides_only`).
    pub(crate) fn emit_stabilised_next(&mut self) -> Result<Option<(u32, Option<GpuBuffer>)>, anyhow::Error> {
        if self.guides_only {
            let next = self
                .guides_stabilise_delay
                .as_mut()
                .and_then(|delay| delay.pop_front())
                .map(|frame_id| (frame_id, None));
            return Ok(next);
        }

        let client = self.front.client().clone();
        let emit_client = client.clone();
        let emitted = timed(&client, self, move |denoiser| {
            let stabiliser = denoiser.stabiliser.as_mut().expect("stabiliser present");
            stabiliser.stabilise_next(&emit_client)
        })?;

        Ok(emitted.map(|(frame_id, buffer)| (frame_id, Some(buffer))))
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
