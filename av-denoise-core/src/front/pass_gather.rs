use super::pass::FramePass;
use super::{FrameFront, MotionChroma};
use crate::engine::io::copy as copy_words_into;
use crate::engine::timing::timed;
use crate::gpu::{GpuBuffer, GpuError, WORD_BYTES};
use crate::motion::block_match::{MatchTargets, run_seeded_refine};
use crate::motion::flow::guide::ChromaInput;
use crate::motion::luma_ring::RingRole;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::FINE;
use crate::motion::pass::plane::run_frame_plane;
use crate::motion::shared::SharedMotion;
use crate::motion::{MotionCtx, pyramid_pixels_per_frame};

/// How far a front that reads luma motion searches around each mapped luma vector.
pub(super) const MAPPED_REFINE_RADIUS: u32 = 1;

/// The fields a window reads from the shared motion pass.
pub(crate) struct PassFields {
    pub vectors: GpuBuffer,
    pub confidence: GpuBuffer,
    pub subpixel: Option<GpuBuffer>,
    pub backward_flow: Option<crate::motion::flow::ring::BackwardFlow>,
}

impl FrameFront {
    pub(super) fn groups_on_motion_pass(&self) -> bool {
        self.frame_pass.is_some()
    }

    /// Whether the front reads the luma pass's fields from its ring instead of running a pass.
    pub(crate) fn reads_pass_fields(&self) -> bool {
        self.frame_pass.as_ref().is_some_and(|pass| pass.reads_ring)
    }

    /// Adds the stream frame `offset` values into `frames` to the motion pass and runs the centres
    /// it completes.
    pub(super) fn feed_motion_pass(
        &mut self,
        frames: &GpuBuffer,
        offset: u32,
        chroma: Option<MotionChroma<'_>>,
    ) -> anyhow::Result<()> {
        let Some(pass) = self.frame_pass.as_mut() else {
            return Ok(());
        };

        if pass.reads_ring {
            return Ok(());
        }

        let first = pass.added == 0;
        if first && !self.shifted_edges {
            pass.lead = pass.radius;
        }

        pass.real += 1;

        let chroma_input = match (pass.chroma_assisted, chroma) {
            (true, Some(motion_chroma)) => ChromaInput::Planes {
                cb: motion_chroma.cb,
                cr: motion_chroma.cr,
                format: motion_chroma.format,
                subsampling: motion_chroma.subsampling,
            },
            _ => ChromaInput::None,
        };

        let copies = if first { pass.lead + 1 } else { 1 };
        for _ in 0..copies {
            self.add_pass_frame(frames, offset, chroma_input)?;
        }

        Ok(())
    }

    /// Adds the copy in ring slot `slot` to the motion pass, as the stream's end copies its last
    /// frame forward.
    pub(super) fn feed_end_copy(&mut self, slot: usize) -> anyhow::Result<()> {
        let runs_own_pass = self.frame_pass.as_ref().is_some_and(|pass| !pass.reads_ring);
        if !runs_own_pass || self.shifted_edges {
            return Ok(());
        }

        let chroma_assisted = self.frame_pass.as_ref().is_some_and(|pass| pass.chroma_assisted);
        let chroma_input = if chroma_assisted {
            ChromaInput::DuplicateLast
        } else {
            ChromaInput::None
        };

        let channels = self.params.channels.count();
        let frame_len = self.width * self.height * channels;
        let offset = slot as u32 * frame_len;
        let input_buf = self.input_buf.clone();

        self.add_pass_frame(&input_buf, offset, chroma_input)
    }

    /// Adds one frame, at `offset` values into `frames`, to the front's own motion pass and runs
    /// the centres it completes.
    fn add_pass_frame(
        &mut self,
        frames: &GpuBuffer,
        offset: u32,
        chroma: ChromaInput<'_>,
    ) -> anyhow::Result<()> {
        let channels = self.params.channels.count();
        if !matches!(channels, 1 | 2) {
            anyhow::bail!("the motion pass reads frames of 1 or 2 channels, got {channels}");
        }

        let pass = self
            .frame_pass
            .as_mut()
            .expect("only a front on the motion pass adds to it");
        if pass.own.is_none() {
            pass.start(&self.client)?;
        }

        let plane = pass.own().plane.clone();
        let pixels = self.width * self.height;
        run_frame_plane(&self.client, frames, &plane, offset, pixels, channels)?;

        let frame = pass.added;
        let client = self.client.clone();
        timed(&client, self, move |front| {
            let pass = front
                .frame_pass
                .as_mut()
                .expect("only a front on the motion pass adds to it");
            pass.own_mut()
                .pass
                .add_frame_with_chroma(&front.client, frame, &plane, chroma)?;
            pass.added += 1;
            Ok::<(), GpuError>(())
        })?;

        self.record_ready_centres();

        Ok(())
    }

    /// Records every newly ready centre into `LumaMotionRing` when acting as `Writer`.
    pub(super) fn record_ready_centres(&mut self) {
        while let Some(centre) = self.frame_pass().next_ready_to_record() {
            self.record_centre_into_ring(centre);
        }
    }

    /// Records every pending centre up to `last` into `LumaMotionRing` (on flush / release).
    pub(super) fn record_centres_through(&mut self, last: u64) {
        while let Some(centre) = self.frame_pass().next_pending_to_record(last) {
            self.record_centre_into_ring(centre);
        }
    }

    fn record_centre_into_ring(&mut self, centre: u64) {
        if let Some(RingRole::Writer(ring)) = self.luma_motion.as_ref() {
            let pass = self.frame_pass();
            if centre >= pass.lead && centre - pass.lead < pass.real {
                let stream_frame = centre - pass.lead;
                let held = pass.held_lags(centre);
                let (flow_ring, pair_slots) = pass.scene_pair_slots(centre);
                let vector_grid = PassGrid::for_level(self.width, self.height, &FINE);
                ring.record_flow_frame(stream_frame, centre, flow_ring, pair_slots, vector_grid, held);
            }
        }
        self.frame_pass
            .as_mut()
            .expect("only a front on the motion pass records centres")
            .mark_recorded(centre);
    }

    pub(super) fn frame_pass(&self) -> &FramePass {
        self.frame_pass
            .as_ref()
            .expect("only a front on the motion pass reads along it")
    }

    /// Composes the motion pass's camera models from `motion`, and joins its luma motion ring.
    pub(crate) fn set_shared_motion(&mut self, motion: SharedMotion) -> Result<(), GpuError> {
        if self.frame_pass.is_none() {
            return Ok(());
        }

        if motion.reads_luma_motion() {
            self.read_luma_pass()?;
        }

        if let Some(RingRole::Reader(ring)) = motion.luma_motion.as_ref()
            && let Some(scene) = self.scene.as_mut()
        {
            scene.set_subsampling(ring.subsampling());
        }

        self.luma_motion = motion.luma_motion;
        self.sync_subpixel_fields()?;

        Ok(())
    }

    /// Enables or disables gathering `2R`-neighbour sub-pixel motion fields on this front.
    pub(crate) fn set_subpixel_fields(&mut self, enabled: bool) -> Result<(), GpuError> {
        self.subpixel_fields = enabled;
        self.sync_subpixel_fields()
    }

    /// Enables or disables direct 1-step [BackwardFlow](crate::motion::flow::ring::BackwardFlow)
    /// output on [RingView](super::RingView), decoupled from `2R`-neighbour `subpixel_fields`.
    pub(crate) fn set_backward_flow(&mut self, enabled: bool) -> Result<(), GpuError> {
        self.backward_flow = enabled;
        self.sync_subpixel_fields()
    }

    fn sync_subpixel_fields(&mut self) -> Result<(), GpuError> {
        let writer_needs_subpixel = matches!(
            self.luma_motion.as_ref(),
            Some(RingRole::Writer(ring)) if ring.has_subpixel()
        );
        let writer_needs_bwd = matches!(
            self.luma_motion.as_ref(),
            Some(RingRole::Writer(ring)) if ring.has_backward_flow()
        );
        let reads_ring = self.reads_pass_fields();
        let needs_own_subpixel = !reads_ring && (self.subpixel_fields || writer_needs_subpixel);
        let needs_own_bwd = !reads_ring && (self.backward_flow || writer_needs_bwd);
        let is_writer = matches!(self.luma_motion.as_ref(), Some(RingRole::Writer(_)));
        let needs_ic = needs_own_subpixel || needs_own_bwd || self.scene.is_some() || is_writer;

        if let Some(pass) = self.frame_pass.as_mut() {
            pass.set_subpixel(&self.client, needs_own_subpixel)?;
            pass.set_backward_flow(&self.client, needs_own_bwd)?;
            pass.set_ic_subpixel(needs_ic);
        }

        Ok(())
    }

    /// Allocates a single-level pyramid ring matching the front's window size.
    pub(crate) fn alloc_pyramid_ring(&self) -> Result<GpuBuffer, GpuError> {
        let align = self.mapped_refine_ctx().align;
        let pyramid_pixels = pyramid_pixels_per_frame(self.width, self.height, 1, align) as u64;
        let frames = u64::from(self.params.total_frames());
        let pyramid_bytes = pyramid_pixels * frames * WORD_BYTES;

        self.client.alloc(pyramid_bytes)
    }

    /// Reads the luma pass's fields from its ring instead of running a pass, and builds the
    /// single-level pyramids the refine of those fields matches on.
    fn read_luma_pass(&mut self) -> Result<(), GpuError> {
        if let Some(pass) = self.frame_pass.as_mut() {
            pass.reads_ring = true;
            pass.own = None;
        }

        if self.mc_ctx.is_none() {
            return Ok(());
        }

        let input_pyramid = self.alloc_pyramid_ring()?;
        self.pyramid_input = Some(input_pyramid);

        let align = self.mapped_refine_ctx().align;
        if let Some(lookahead) = self.lookahead.as_mut() {
            lookahead.keep_one_pyramid_level(&self.client, self.width, self.height, align)?;
        }

        Ok(())
    }

    /// Gathers the window's fields from the shared motion pass into `window_fields`, when the
    /// front compensates motion.
    pub(crate) fn gather_window_fields_with(
        &mut self,
        center_t: u32,
        refine_pyramid: Option<&GpuBuffer>,
    ) -> Result<(), anyhow::Error> {
        if self.mc_ctx.is_none() {
            return Ok(());
        }

        let fields = self.gather_pass_fields_with(center_t, refine_pyramid)?;
        self.window_fields = Some(fields);

        Ok(())
    }

    /// Gathers the pass fields of the window centred on logical position `center_t`.
    pub(crate) fn gather_pass_fields_with(
        &mut self,
        center_t: u32,
        refine_pyramid: Option<&GpuBuffer>,
    ) -> Result<PassFields, anyhow::Error> {
        let centre_slot = self.phys_frame(center_t as i32);
        let centre_frame = self.slot_frame(centre_slot);

        let reads_ring = self.reads_pass_fields();
        if let (true, Some(RingRole::Reader(ring))) = (reads_ring, self.luma_motion.as_ref()) {
            let Some(mapped) = ring.read_window(centre_frame) else {
                anyhow::bail!("the luma pass has not shared the motion of stream frame {centre_frame}");
            };

            let confidence = ring.confidence_slot(centre_frame);
            let subpixel = ring.subpixel_slot(centre_frame);
            let backward_flow = if self.backward_flow {
                ring.read_backward_flow(centre_frame)
            } else {
                None
            };
            let client = self.client.clone();
            let vectors = timed(&client, self, |front| {
                front.refine_mapped_fields(centre_slot, &mapped, refine_pyramid)
            })?;

            return Ok(PassFields {
                vectors,
                confidence,
                subpixel,
                backward_flow,
            });
        }

        let centre = self.slot_pass_frames[centre_slot as usize];
        let neighbours: Vec<u64> = self
            .window_neighbour_slots(center_t)
            .into_iter()
            .map(|slot| self.slot_pass_frames[slot as usize])
            .collect();

        let client = self.client.clone();
        let pass = self
            .frame_pass
            .as_mut()
            .expect("only a front on the motion pass gathers its fields");
        pass.gather(&client, centre, &neighbours)?;

        let own_backward_flow = if let Some(bwd) = pass.own().backward_flow.as_ref() {
            let is_stream_start = centre_frame == 0;
            pass.own()
                .pass
                .copy_backward_flow(&client, centre, is_stream_start, bwd)?;
            Some(bwd.clone())
        } else {
            None
        };

        let fields = PassFields {
            vectors: pass.gathered_vectors().clone(),
            confidence: pass.gathered_confidence().clone(),
            subpixel: pass.gathered_subpixel().cloned(),
            backward_flow: if self.backward_flow {
                own_backward_flow.clone()
            } else {
                None
            },
        };

        if let Some(RingRole::Writer(ring)) = self.luma_motion.as_ref() {
            let count = neighbours.len() as u32;
            ring.share_window(
                &client,
                &fields.vectors,
                &fields.confidence,
                fields.subpixel.as_ref(),
                &pass.grid,
                centre_frame,
                count,
            )?;
            if let Some(bwd) = own_backward_flow.as_ref() {
                ring.share_backward_flow(&client, bwd, &pass.grid, centre_frame)?;
            }
        }

        Ok(fields)
    }

    /// Refines the luma pass's `mapped` fields by one sample around each vector on the front's
    /// own frames, and returns the refined fields.
    fn refine_mapped_fields(
        &self,
        centre_slot: u32,
        mapped: &GpuBuffer,
        refine_pyramid: Option<&GpuBuffer>,
    ) -> Result<GpuBuffer, anyhow::Error> {
        let pass = self
            .frame_pass
            .as_ref()
            .expect("only a front on the motion pass reads its fields");
        let refine_ctx = self.mapped_refine_ctx();

        let frame_count = self.params.total_frames();
        let neighbours = frame_count - 1;
        let mv_len = neighbours as usize * refine_ctx.mv_stride() as usize;
        let vectors = pass.gathered_vectors();
        copy_words_into(&self.client, mapped, vectors, mv_len)?;

        let pyramid = refine_pyramid.unwrap_or_else(|| {
            self.pyramid_input
                .as_ref()
                .expect("a front reading the luma pass has a pyramid")
        });
        let neighbour_slots = self.neighbour_slots_buffer();
        let targets = MatchTargets {
            pyramid,
            frame_count,
            centre_slot,
            neighbour_slots: &neighbour_slots,
            neighbours,
            mv_field: vectors,
            mv_len,
            predictions: None,
            sad: None,
        };

        run_seeded_refine(
            &self.client,
            &refine_ctx,
            self.width,
            self.height,
            &targets,
            MAPPED_REFINE_RADIUS,
        )?;

        Ok(vectors.clone())
    }

    /// The motion pass's fine block grid the window's motion fields use.
    pub(crate) fn grouping_ctx(&self) -> &MotionCtx {
        let pass = self
            .frame_pass
            .as_ref()
            .expect("only a front on the motion pass has a block grid");

        &pass.grid
    }

    pub(super) fn reset_motion_pass(&mut self) {
        let client = self.client.clone();
        if let Some(pass) = self.frame_pass.as_mut() {
            pass.reset(&client);
        }
    }
}
